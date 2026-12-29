/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Generation loop, stop conditions and private outputs. It knows no model, tokenizer or network. */

#include <common/snr/generation.h>
#include <common/snr/ffn.h>
#include <common/sp_fs.h>

#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>

namespace snr::generation {

const char *const usage =
	"--prompt-file FILE --sampling greedy --max-new-tokens 1..4096 --context 1..4096\n"
	"    [--parse-special] [--output-text FILE] [--output-tokens FILE] [--output-logits FILE]";

int Options::parse(int argc, char **argv, int index)
{
	const struct {
		const char *name;
		const char **value;
	} texts[] = {
		{"--prompt-file", &prompt},
		{"--sampling", &sampling},
		{"--output-text", &text},
		{"--output-tokens", &tokens},
		{"--output-logits", &logits}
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
		if (ffn::FfnProtocol::number(value, 1, max_context, option.value) < 0)
			return -1;
		return 2;
	}

	return 0;
}

int Options::check(void) const
{
	struct stat st;

	if (!prompt || !sampling || !max_new_tokens || !context)
		return SP_RAISE_INT(&ValueError, "--prompt-file, --sampling, --max-new-tokens and --context "
				    "are required");
	if (strcmp(sampling, "greedy"))
		return SP_RAISE_INT(&ValueError, "the only sampling mode is greedy");
	if (!text && !tokens && !logits)
		return SP_RAISE_INT(&ValueError, "give at least one output file");

	/* Early refusal only: link() is what prevents overwriting. */

	for (const char *path : {text, tokens, logits})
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

static int generation_prompt(const char *path, std::string *text)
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

/** @brief Decodes and generates into the open outputs. The errors are those of generate(). */

static int generation_run(const Options &opts, Engine *engine, Report *report, Outputs *out)
{
	std::vector<int32_t> tokens;
	std::vector<float> logits;
	std::string prompt, text, lines;
	uint32_t position;
	int32_t next;
	double start, decoding;

	if (generation_prompt(opts.prompt, &prompt) < 0 ||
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
		if (engine->step(tokens[position], position, &logits) < 0 ||
		    out->logits.append(logits.data(), logits.size() * sizeof(float)) < 0)
			return -1;
		if (position && logits.size() != report->vocabulary)
			return SP_RAISE_INT(&ValueError, "the number of logits changed");
		report->vocabulary = logits.size();
		report->positions++;

		if (position + 1 < report->prompt_tokens)
			continue;
		if (position + 1 == report->prompt_tokens)
			decoding = generation_now();

		if (greedy(logits, &next) < 0)
			return -1;
		tokens.push_back(next);
		report->generated_tokens++;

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

	if (engine->end() < 0)
		return -1;

	lines = generation_tokens(tokens, *report);
	if (out->text.append(text.data(), text.size()) < 0 ||
	    out->tokens.append(lines.data(), lines.size()) < 0)
		return -1;

	return generation_publish(out);
}

int generate(const Options &opts, Engine *engine, Report *report)
{
	Outputs out;
	int rc = -1;

	*report = {};
	if (!out.text.open(opts.text) && !out.tokens.open(opts.tokens) && !out.logits.open(opts.logits))
		rc = generation_run(opts, engine, report, &out);

	out.text.discard();
	out.tokens.discard();
	out.logits.discard();

	return rc;
}

}
