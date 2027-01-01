/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Generation loop, stop conditions and private outputs. It knows no model, tokenizer or network. */

#include <common/snr/generation.h>
#include <common/snr/ffn.h>
#include <common/sp_fs.h>
#include <common/sp_str.h>

#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <random>
#include <exception>

namespace snr::generation {

const char *const usage =
	"--prompt-file FILE --sampling greedy|harness [--temperature 0..2] [--seed N] --max-new-tokens 1..4096 --context 1..1048576\n"
	"    [--parse-special] [--output-text FILE] [--output-tokens FILE] [--output-logits FILE]\n"
	"    [--progress-file FILE] [--prefill-progress-file FILE]";

int Options::parse(int argc, char **argv, int index)
{
	const struct {
		const char *name;
		const char **value;
	} texts[] = {
		{"--prompt-file", &prompt},
		{"--sampling", &sampling},
		{"--temperature", &temperature},
		{"--seed", &seed},
		{"--output-text", &text},
		{"--output-tokens", &tokens},
		{"--output-logits", &logits},
		{"--progress-file", &progress},
		{"--prefill-progress-file", &prefill_progress}
	};
	const struct {
		const char *name;
		unsigned *value;
	} numbers[] = {
		{"--max-new-tokens", &max_new_tokens},
		{"--context", &context}
	};
	const char *const name = argv[index];
	const char *const value = index + 1 < argc ? argv[index + 1] : NULL;

	if (!strcmp(name, "--parse-special")) {
		parse_special = true;
		return 1;
	}

	for (const auto &option : texts) {
		if (strcmp(name, option.name))
			continue;
		if (*option.value)
			return SP_RAISE_INT(&ValueError, "repeated option: %s", name);
		if (!value || !*value)
			return SP_RAISE_INT(&ValueError, "missing value of %s", name);
		*option.value = value;
		return 2;
	}

	/* No valid number is 0, so 0 means that the option was not given. */

	for (const auto &option : numbers) {
		if (strcmp(name, option.name))
			continue;
		if (*option.value)
			return SP_RAISE_INT(&ValueError, "repeated option: %s", name);
		if (ffn::FfnProtocol::number(value, 1, option.value == &context ? max_context :
					     max_generated_tokens, option.value) < 0)
			return -1;
		return 2;
	}

	return 0;
}

int Options::check(bool session) const
{
	struct stat st;
	double temp;
	int64_t number;

	if ((!session && !prompt) || !sampling || !max_new_tokens || !context)
		return SP_RAISE_INT(&ValueError, "--prompt-file, --sampling, --max-new-tokens and --context "
				    "are required");
	if (strcmp(sampling, "greedy") && strcmp(sampling, "harness"))
		return SP_RAISE_INT(&ValueError, "sampling must be greedy or harness");
	if (!strcmp(sampling, "greedy") && (temperature || seed))
		return SP_RAISE_INT(&ValueError, "temperature and seed need harness sampling");
	if (!strcmp(sampling, "harness") &&
	    (!temperature || !sp_parse_float(temperature, &temp) || !std::isfinite(temp) ||
	     temp < 0.0 || temp > 2.0))
		return SP_RAISE_INT(&ValueError, "harness sampling needs a temperature from 0 to 2");
	if (seed && (!sp_parse_int(seed, &number) || number < 0 || number > UINT32_MAX))
		return SP_RAISE_INT(&ValueError, "seed must be an unsigned 32-bit integer");
	if (!session && !text && !tokens && !logits)
		return SP_RAISE_INT(&ValueError, "give at least one output file");

	/* Early refusal only: link() is what prevents overwriting. */

	for (const char *path : {text, tokens, logits, prefill_progress})
		if (path && progress && !strcmp(path, progress))
			return SP_RAISE_INT(&ValueError, "the progress file needs its own name");

	for (const char *path : {text, tokens, logits})
		if (path && prefill_progress && !strcmp(path, prefill_progress))
			return SP_RAISE_INT(&ValueError, "the prefill progress file needs its own name");

	for (const char *path : {text, tokens, logits, progress, prefill_progress})
		if (path && (!lstat(path, &st) || errno != ENOENT))
			return SP_RAISE_INT(&OSError, "an output exists or its path is not usable");

	return 0;
}

/** @brief Gives the name of a stop reason. */

static const char *stop_name(Stop stop)
{
	switch (stop) {

	case Stop::EOG:
		return "eog";

	case Stop::MAX_TOKENS:
		return "max_tokens";

	case Stop::CONTEXT:
		return "context";

	default:
		return "none";
	}
}

void Report::print(const char *program) const
{
	fprintf(stderr, "%s generation prompt_tokens=%zu generated_tokens=%zu stop=%s positions=%zu "
		"vocabulary=%zu prefill_ms=%.6g decode_ms=%.6g\n", program, prompt_tokens,
		generated_tokens, stop_name(stop), positions, vocabulary, prefill_ms, decode_ms);
}

/**
 * @brief A new file of mode 0600, which gets its name only when it is complete.
 *
 * Without a name, every call does nothing and succeeds.
 */

class PrivateFile
{
	std::string path;
	std::string temporary;
	int fd = -1;
	bool published = false;

public:
	/** @brief Creates the temporary file. The errors are those of sp_fs_mkstemp(). */

	int open(const char *name);

	/** @brief Writes more bytes. @return 0, or -1 with pending OSError. */

	int append(const void *data, size_t size);

	/** @brief Puts the content on disk. @return 0, or -1 with pending OSError. */

	int seal(void);

	/** @brief Gives the file its name. @return 0, or -1 with pending OSError if the name exists. */

	int publish(void);

	/** @brief Removes the published name. */

	void withdraw(void);

	/** @brief Removes the temporary file. Call it in all cases. */

	void discard(void);
};

int PrivateFile::open(const char *name)
{
	const char *dir;
	char *created;

	if (!name)
		return 0;

	dir = sp_path_dirname(name);
	fd = sp_fs_mkstemp(".snr-generation-", NULL, *dir ? dir : ".", &created);
	if (fd < 0)
		return -1;
	temporary = created;
	path = name;

	return 0;
}

int PrivateFile::append(const void *data, size_t size)
{
	return fd < 0 ? 0 : sp_fd_write_all(fd, data, size);
}

int PrivateFile::seal(void)
{
	int rc;

	if (fd < 0)
		return 0;

	rc = sp_fd_fsync(fd);
	if (sp_fd_close(fd) < 0)
		rc = -1;
	fd = -1;

	return rc;
}

int PrivateFile::publish(void)
{
	if (path.empty())
		return 0;

	/* Unlike rename(), link() refuses an existing name. */

	if (link(temporary.c_str(), path.c_str())) {
		sp_raise_errno(errno, path.c_str());
		return -1;
	}
	published = true;

	return 0;
}

void PrivateFile::withdraw(void)
{
	if (published)
		unlink(path.c_str());
	published = false;
}

void PrivateFile::discard(void)
{
	if (fd >= 0)
		close(fd);
	if (!temporary.empty())
		unlink(temporary.c_str());

	fd = -1;
	temporary.clear();
}

/** @brief The three outputs of a generation. */

struct Outputs {
	PrivateFile text;
	PrivateFile tokens;
	PrivateFile logits;
	PrivateFile progress;
	PrivateFile prefill_progress;
};

/** @brief Publishes all the outputs, or none. @return 0, or -1 with pending OSError. */

static int generation_publish(Outputs *out)
{
	PrivateFile *const files[] = {&out->text, &out->tokens, &out->logits};

	for (PrivateFile *file : files)
		if (file->seal() < 0)
			return -1;

	for (PrivateFile *file : files) {
		if (!file->publish())
			continue;
		for (PrivateFile *done : files)
			done->withdraw();
		return -1;
	}

	return 0;
}

/**
 * @brief Reads the prompt. The errors never quote its text.
 * @return 0, or -1 with pending error.
 * @exception ValueError if it is not 1 to max_prompt_bytes bytes of UTF-8 without a NUL.
 * @exception OSError if the file cannot be read.
 */

int read_prompt(const char *path, std::string *text)
{
	const int64_t size = sp_fs_getsize(path);
	const char *content;

	if (size < 0)
		return -1;
	if (!sp_fs_is_file(path) || !size || size > static_cast<int64_t>(max_prompt_bytes))
		return SP_RAISE_INT(&ValueError, "the prompt must be a file of 1 to %zu bytes",
				    max_prompt_bytes);

	/* Newlines are part of the prompt: they are kept as they are. */

	content = sp_fs_read_text_ex(path, SP_DECODE_STRICT, true);
	if (!content)
		return -1;
	*text = content;
	if (text->size() != static_cast<size_t>(size))
		return SP_RAISE_INT(&ValueError, "the prompt holds a NUL byte or changed while reading");

	return 0;
}

int greedy(const std::vector<float> &logits, int32_t *token)
{
	if (logits.empty() || logits.size() > INT32_MAX)
		return SP_RAISE_INT(&ValueError, "no logits to choose a token from");
	for (float value : logits)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite logits");

	*token = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());

	return 0;
}

int harness_sample(const std::vector<float> &logits, const std::vector<int32_t> &history,
		   double temperature, double uniform, int32_t *token)
{
	std::vector<float> scores = logits;
	std::vector<int32_t> order;
	std::vector<double> weights;
	double total = 0.0, cumulative = 0.0;
	int32_t largest;
	size_t keep;

	if (!std::isfinite(temperature) || temperature < 0.0 || temperature > 2.0 ||
	    !std::isfinite(uniform) || uniform < 0.0 || uniform >= 1.0)
		return SP_RAISE_INT(&ValueError, "invalid sampling parameters");
	if (greedy(scores, &largest) < 0)
		return -1;

	/* Apply the penalty once per distinct recent token, including the prompt. */

	std::vector<bool> seen(scores.size(), false);
	for (size_t i = history.size() > 64 ? history.size() - 64 : 0; i < history.size(); i++) {
		const int32_t id = history[i];

		if (id < 0 || static_cast<size_t>(id) >= scores.size())
			return SP_RAISE_INT(&ValueError, "invalid token in sampling history");
		if (!seen[id]) {
			scores[id] = scores[id] < 0 ? scores[id] * 1.05f : scores[id] / 1.05f;
			seen[id] = true;
		}
	}

	if (greedy(scores, &largest) < 0)
		return -1;
	if (temperature == 0.0) {
		*token = largest;
		return 0;
	}

	/* Stable token-ID tie break, top-k, then nucleus on untempered logits. */

	order.reserve(scores.size());
	for (size_t i = 0; i < scores.size(); i++)
		order.push_back(static_cast<int32_t>(i));
	keep = std::min<size_t>(20, order.size());
	std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int32_t a, int32_t b) {
		return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
	});
	order.resize(keep);

	for (int32_t id : order) {
		weights.push_back(std::exp(static_cast<double>(scores[id]) - scores[largest]));
		total += weights.back();
	}
	for (keep = 0; keep < order.size(); keep++) {
		cumulative += weights[keep];
		if (cumulative >= 0.8 * total) {
			++keep;
			break;
		}
	}
	order.resize(keep);

	/* Re-normalize the retained logits at the requested temperature. */

	total = cumulative = 0.0;
	for (size_t i = 0; i < order.size(); i++) {
		weights[i] = std::exp((static_cast<double>(scores[order[i]]) - scores[largest]) /
				      temperature);
		total += weights[i];
	}
	for (size_t i = 0; i < order.size(); i++) {
		cumulative += weights[i];
		if (uniform * total < cumulative || i + 1 == order.size()) {
			*token = order[i];
			return 0;
		}
	}

	return SP_RAISE_INT(&ValueError, "sampling selected no token");
}

/** @brief Writes the tokens as lines "prompt ID" and "generated ID", then "stop REASON". */

static std::string generation_tokens(const std::vector<int32_t> &tokens, const Report &report)
{
	std::string lines;
	size_t i;

	for (i = 0; i < tokens.size(); i++)
		lines += (i < report.prompt_tokens ? "prompt " : "generated ") +
			 std::to_string(tokens[i]) + "\n";

	return lines + "stop " + stop_name(report.stop) + "\n";
}

static double generation_now(void)
{
	const std::chrono::duration<double, std::milli> time =
		std::chrono::steady_clock::now().time_since_epoch();

	return time.count();
}

int Engine::prefill(const std::vector<int32_t> &tokens, uint32_t position, bool all, bool last,
		    std::vector<std::vector<float>> *logits)
{
	/* Other engines keep their previous per-position computation. */
	(void) all;
	(void) last;
	logits->assign(tokens.size(), {});
	for (size_t i = 0; i < tokens.size(); i++)
		if (step(tokens[i], position + static_cast<uint32_t>(i), &(*logits)[i]) < 0)
			return -1;

	return 0;
}

/** @brief Decodes and generates into the open outputs. The errors are those of generate(). */

static int generation_run(const Options &opts, Engine *engine, Report *report, Outputs *out)
{
	std::vector<int32_t> tokens;
	std::vector<float> logits;
	std::vector<std::vector<float>> prefill_logits;
	std::string prompt, text, lines;
	uint32_t position;
	int32_t next;
	double start, decoding, temperature = 0.0;
	int64_t seed = 0;
	std::mt19937 random;
	const bool sampled = !strcmp(opts.sampling, "harness");

	if (sampled) {
		sp_parse_float(opts.temperature, &temperature);
		if (opts.seed) {
			sp_parse_int(opts.seed, &seed);
			random.seed(static_cast<uint32_t>(seed));
		} else if (temperature > 0.0) {
			try {
				random.seed(std::random_device{}());
			} catch (const std::exception &) {
				return SP_RAISE_INT(&OSError, "could not seed local sampling");
			}
		}
	}

	if (read_prompt(opts.prompt, &prompt) < 0 ||
	    engine->tokenize(prompt, opts.parse_special, &tokens) < 0)
		return -1;
	if (tokens.empty() || tokens.size() > opts.context)
		return SP_RAISE_INT(&ValueError, "the prompt has %zu tokens, the context allows 1 to %u",
				    tokens.size(), opts.context);
	report->prompt_tokens = tokens.size();
	if (engine->begin() < 0)
		return -1;

	start = generation_now();
	decoding = start;
	for (position = 0; report->stop == Stop::NONE; position++) {
		const bool is_prefill = position < report->prompt_tokens;
		const size_t count = is_prefill ? std::min(static_cast<size_t>(engine->prefill_limit(static_cast<uint32_t>(position))),
							 report->prompt_tokens - position) : 1;
		const bool last = !is_prefill || position + count == report->prompt_tokens;

		if (!count)
			return SP_RAISE_INT(&ValueError, "invalid prefill capacity");
		if (is_prefill) {
			const std::vector<int32_t> batch(tokens.begin() + position,
							tokens.begin() + position + count);

			if (engine->prefill(batch, position, opts.logits != NULL, last, &prefill_logits) < 0)
				return -1;
		} else {
			prefill_logits.assign(1, {});
			if (engine->step(tokens[position], position, &prefill_logits[0]) < 0)
				return -1;
		}
		if (prefill_logits.size() != count)
			return SP_RAISE_INT(&ValueError, "wrong number of prefill results");
		for (size_t i = 0; i < count; i++) {
			const auto &row = prefill_logits[i];
			const bool required = opts.logits || (last && i + 1 == count);

			if (row.empty() && !required)
				continue;
			if (row.empty() || (report->vocabulary && row.size() != report->vocabulary))
				return SP_RAISE_INT(&ValueError, "the number of logits changed");
			report->vocabulary = row.size();
			if (out->logits.append(row.data(), row.size() * sizeof(float)) < 0)
				return -1;
		}
		report->positions += count;

		/* Report only completed input positions, after the batch was checked. */

		if (is_prefill && opts.prefill_progress &&
		    out->prefill_progress.append(std::string(count, '.').data(), count) < 0)
			return -1;
		position += static_cast<uint32_t>(count - 1);
		if (!last)
			continue;
		logits.swap(prefill_logits.back());
		if (position + 1 == report->prompt_tokens)
			decoding = generation_now();

		if (sampled) {
			const double uniform = (static_cast<double>(random()) + 0.5) / 4294967296.0;

			if (harness_sample(logits, tokens, temperature, uniform, &next) < 0)
				return -1;
		} else if (greedy(logits, &next) < 0) {
			return -1;
		}
		tokens.push_back(next);
		report->generated_tokens++;

		/* A local liveness tick, never a token ID or a piece of text. */

		if (out->progress.append(".", 1) < 0)
			return -1;

		if (engine->is_eog(next)) {
			report->stop = Stop::EOG;
			continue;
		}
		if (engine->piece(next, &text) < 0)
			return -1;
		if (report->generated_tokens == opts.max_new_tokens)
			report->stop = Stop::MAX_TOKENS;
		else if (position + 1 == opts.context)
			report->stop = Stop::CONTEXT;
	}
	report->prefill_ms = decoding - start;
	report->decode_ms = generation_now() - decoding;

	if (engine->end() < 0 || out->progress.seal() < 0 || out->prefill_progress.seal() < 0)
		return -1;

	lines = generation_tokens(tokens, *report);
	if (out->text.append(text.data(), text.size()) < 0 ||
	    out->tokens.append(lines.data(), lines.size()) < 0)
		return -1;

	return generation_publish(out);
}

size_t common_prefix(const std::vector<int32_t> &kept, const std::vector<int32_t> &fresh)
{
	size_t i = 0;

	while (i < kept.size() && i < fresh.size() && kept[i] == fresh[i])
		i++;

	return i;
}

/** @brief Copy continuations of the longest recent suffix, entirely on the client.
 * Include the pending token in the verification batch. Never draft an EOG. */
static std::vector<int32_t> lookup(Engine *engine, const std::vector<int32_t> &history, size_t limit)
{
	const size_t n = history.size();
	for (size_t k = std::min<size_t>(12, n / 2); k >= 5; --k) {
		for (size_t end = n - 1; end >= k; --end) {
			if (!std::equal(history.end() - k, history.end(), history.begin() + (end - k)))
				continue;
			std::vector<int32_t> draft = {history.back()};
			for (size_t i = end; i < n && draft.size() <= limit; i++) {
				if (engine->is_eog(history[i]))
					break;
				draft.push_back(history[i]);
			}
			if (draft.size() > 1)
				return draft;
		}
	}
	return {};
}

/** @brief Only commit a draft when every prediction agrees with normal sampling.
 * On rejection restore both peers after the first evaluated input, including
 * the local random generator, and emit just the target's first selection. */
static int verify_draft(const std::vector<int32_t> &draft, Engine *engine, size_t position,
			std::vector<int32_t> &history, ResumeResult *result,
			bool sampled, double temperature, std::mt19937 &random)
{
	std::vector<std::vector<float>> rows;
	if (engine->verify(draft, static_cast<uint32_t>(position), &rows) < 0)
		return -1;
	if (rows.size() != draft.size())
		return SP_RAISE_INT(&ValueError, "invalid verification batch size");
	std::mt19937 after_first;
	const size_t initial = history.size();
	for (size_t i = 0; i < rows.size(); i++) {
		int32_t next;
		if (sampled) {
			const double uniform = (static_cast<double>(random()) + 0.5) / 4294967296.0;
			if (harness_sample(rows[i], history, temperature, uniform, &next) < 0)
				return -1;
			if (!i)
				after_first = random;
		} else if (greedy(rows[i], &next) < 0) {
			return -1;
		}
		history.push_back(next);
		if (i + 1 < rows.size() && next != draft[i + 1]) {
			if (engine->rollback(static_cast<uint32_t>(position + 1)) < 0)
				return -1;
			history.resize(initial + 1);
			if (sampled)
				random = after_first;
			break;
		}
	}
	const size_t count = history.size() - initial;
	result->chosen.insert(result->chosen.end(), history.begin() + initial, history.end());
	result->last_logits.swap(rows[count - 1]);
	return static_cast<int>(count);
}

int resume(const Options &opts, Engine *engine, const std::vector<int32_t> &kept,
           const std::vector<int32_t> &fresh, ResumeResult *result, int progress)
{
	std::vector<int32_t> history = fresh;
	std::vector<std::vector<float>> rows;
	double temperature = 0.0;
	int64_t seed = 0;
	std::mt19937 random;
	const bool sampled = !strcmp(opts.sampling, "harness");
	const double start = generation_now();
	double decoding = start;
	size_t position = kept.size();

	*result = {};
	result->shared = common_prefix(kept, fresh);

	/* Only the positions actually evaluated may be reused. The final selection
	 * of the previous request has not been decoded. No rewind is performed. */

	if (result->shared != kept.size() || fresh.size() <= kept.size())
		return 0;
	if (!opts.context || !opts.max_new_tokens || fresh.size() > opts.context)
		return SP_RAISE_INT(&ValueError, "the prompt has %zu tokens, the context allows 1 to %u",
				    fresh.size(), opts.context);

	if (sampled) {
		sp_parse_float(opts.temperature, &temperature);
		if (opts.seed) {
			sp_parse_int(opts.seed, &seed);
			random.seed(static_cast<uint32_t>(seed));
		} else if (temperature > 0.0) {
			try {
				random.seed(std::random_device{}());
			} catch (const std::exception &) {
				return SP_RAISE_INT(&OSError, "could not seed local sampling");
			}
		}
	}

	size_t cooldown = 0, trials = 0, proposed = 0, accepted = 0;
	while (result->stop == Stop::NONE) {
		const bool prefill = position < fresh.size();
		const size_t count = prefill ? std::min(static_cast<size_t>(engine->prefill_limit(static_cast<uint32_t>(position))),
						       fresh.size() - position) : 1;
		const bool last = !prefill || position + count == fresh.size();
		int32_t next;

		if (!count || position >= opts.context || count > opts.context - position ||
		    position + count > history.size())
			return SP_RAISE_INT(&ValueError, "invalid resumed position");

		if (!prefill && engine->draft_limit() && position >= cooldown) {
			const size_t capacity = std::min<size_t>(opts.context - position,
							       opts.max_new_tokens - result->chosen.size());
			const size_t limit = std::min<size_t>(capacity - 1, engine->draft_limit());
			const auto draft = lookup(engine, history, limit);
			if (!draft.empty()) {
				const int verified = verify_draft(draft, engine, position, history, result,
								  sampled, temperature, random);
				if (verified < 0)
					return -1;
				trials++;
				proposed += draft.size() - 1;
				accepted += static_cast<size_t>(verified - 1);
				position += static_cast<size_t>(verified);
				result->evaluated = position;
				if (verified == 1)
					cooldown = position + 8;
				if (progress >= 0 && sp_fd_write_all(progress, std::string(verified, '.').data(), verified) < 0)
					return -1;
				if (engine->is_eog(history.back()))
					result->stop = Stop::EOG;
				else if (result->chosen.size() == opts.max_new_tokens)
					result->stop = Stop::MAX_TOKENS;
				else if (position == opts.context)
					result->stop = Stop::CONTEXT;
				continue;
			}
		}

		if (prefill) {
			const std::vector<int32_t> batch(history.begin() + position,
							history.begin() + position + count);

			if (engine->prefill(batch, static_cast<uint32_t>(position), false, last, &rows) < 0)
				return -1;
		} else {
			rows.assign(1, {});

			if (engine->step(history[position], static_cast<uint32_t>(position), &rows[0]) < 0)
				return -1;
		}

		if (rows.size() != count)
			return SP_RAISE_INT(&ValueError, "wrong number of prefill results");

		position += count;
		result->evaluated = position;

		if (progress >= 0 && sp_fd_write_all(progress, std::string(count, '.').data(), count) < 0)
			return -1;
		if (!last)
			continue;

		if (rows.back().empty())
			return SP_RAISE_INT(&ValueError, "no logits for the next token");
		if (position == fresh.size())
			decoding = generation_now();

		if (sampled) {
			const double uniform = (static_cast<double>(random()) + 0.5) / 4294967296.0;

			if (harness_sample(rows.back(), history, temperature, uniform, &next) < 0)
				return -1;
		} else if (greedy(rows.back(), &next) < 0) {
			return -1;
		}

		result->last_logits.swap(rows.back());
		history.push_back(next);
		result->chosen.push_back(next);

		if (engine->is_eog(next))
			result->stop = Stop::EOG;
		else if (result->chosen.size() == opts.max_new_tokens)
			result->stop = Stop::MAX_TOKENS;
		else if (position == opts.context)
			result->stop = Stop::CONTEXT;
	}

	result->resumed = true;
	result->prefill_ms = decoding - start;
	result->decode_ms = generation_now() - decoding;
	if (engine->draft_limit())
		fprintf(stderr, "SNR lookup trials=%zu proposed=%zu accepted=%zu\n", trials, proposed, accepted);

	return 0;
}

int generate(const Options &opts, Engine *engine, Report *report)
{
	Outputs out;
	int rc = -1;

	*report = {};
	if (!out.text.open(opts.text) && !out.tokens.open(opts.tokens) && !out.logits.open(opts.logits) &&
	    !out.progress.open(opts.progress) && !out.prefill_progress.open(opts.prefill_progress) &&
	    !out.progress.publish() && !out.prefill_progress.publish())
		rc = generation_run(opts, engine, report, &out);

	if (rc < 0) {
		out.progress.withdraw();
		out.prefill_progress.withdraw();
	}
	out.progress.discard();
	out.prefill_progress.discard();
	out.text.discard();
	out.tokens.discard();
	out.logits.discard();

	return rc;
}

}
