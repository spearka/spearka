/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Greedy text generation with all the main blocks: tokenizer, embedding, hyper-connections, PLE and
 * output head here, attention and MoE on the worker. The frames hold activations, never a text, a
 * token id or a logit.
 */

#include <client/snr/conversation.h>
#include <client/snr/head.h>
#include <client/snr/model.h>
#include <client/snr/text.h>
#include <common/snr/generation.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <common/sp_fs.h>

#include <sys/stat.h>
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

namespace snr {

typedef std::vector<float> floats;

/* As the reference and the worker, so that all split the work in the same way. */

constexpr int head_threads = 2;

/** @brief Parsed client options. */

struct ClientOptions {
	generation::Options run;
	block::Packages packages;
	const char *client = NULL;
	const char *head = NULL;
	const char *worker_backend = NULL;
	const char *head_backend = NULL;
	const char *head_device = NULL;
	const char *head_memory_limit = NULL;
	const char *prewarm = NULL; /* Local prefix candidates. */
	const char *session = NULL;	/* Private session directory, with --session. */
	bool hc_cuda = false;
	bool speculative = false;
	bool checkpoints = false; /* Explicit persistent session negotiation. */
	bool session_live = false; /* Frames carry a per-request reply cap. */
	int session_control = -1;	/* The descriptor of the requests, with --session. */
	const char *session_progress = NULL; /* One liveness byte per selected token. */
	head::Placement placement;
	unsigned batch = 1;
	bool stdio = false;
	bool chat = false;		/* The prompt file is a conversation, not a raw text. */
};

/** @brief One request of a session: the result and what the session file holds. */

struct SessionResult {
	std::vector<int32_t> tokens;	/* Prompt then selected tokens, including EOG. */
	std::vector<float> last_logits;
	size_t reused = 0;
	size_t evaluated = 0;
	double prefill_ms = 0;
	double decode_ms = 0;
	size_t prompt = 0;		/* Tokens of the prompt only. */
	std::string text;
	generation::Stop stop = generation::Stop::NONE;
};

/** @brief The split model. Its state is here and on the worker, for one sequence. */

class SplitEngine final : public generation::Engine
{
	text::TextModel vocabulary = {};
	block::ModelRunner runner;
	block::TrialState trial;
	head::OutputHead output = {};
	std::optional<block::BlockClient> client;
	block::Mode mode;
	const char *worker_backend = NULL;
	uint32_t backend = 0;
	bool chat = false;
	unsigned batch = 1;
	double hello_ms = 0;
	double prefill_embedding_ms = 0;
	double prefill_head_ms = 0;

	struct Prefix {
		std::vector<int32_t> tokens;
		ple::SequenceState ple = {};
		linear::RecurrentState local = {};
	};
	std::array<Prefix, block::checkpoint_slots> prefixes;
	Prefix rolling;
	/* Live Qwen4 uses four independent snapshots and a branch-local KV cursor.
	 * Keep the total number of copied KV rows bounded, including the warmup. */
	static constexpr uint32_t stable_limit = 8192;

	/* Two stable prefixes of this total length, the exchange and the recurrent
	 * states fit the checkpoint budget of the worker, which refuses more. */

	static constexpr size_t stable_total = 13824;
	uint32_t recent_stable = 2;

	/* Slot 2 first holds the start common to all phases, until a second phase
	 * needs it. */

	static constexpr size_t default_shared = 1024;
	bool slot_shared = true;
	static constexpr uint32_t exchange_limit = 17408;
	bool adaptive = false, auxiliary = false, main_live = false;
	size_t shared = default_shared, stable = 0;
	int save_prefix(uint32_t slot, const std::vector<int32_t> &tokens);
	int save_stable(const std::vector<int32_t> &tokens);
	int save_shared(const std::vector<int32_t> &tokens);
	std::vector<int32_t> observed;
	int checkpoint_prefill(const std::vector<int32_t> &tokens, uint32_t position);

	int check_model(void) const;

public:
	/**
	 * @brief Loads the local packages. Call close() even on failure.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a package is invalid, or not of the same model as the others.
	 * @exception OSError if a package cannot be opened.
	 * @exception RuntimeError, MemoryError if the output projection cannot run on its device.
	 */

	int create(const ClientOptions &opts);

	/** @brief Uses the two descriptors of the connection. No frame is sent before begin(). */

	void connect(int in, int out);

	/** @brief Releases the packages. */

	void close(void);

	/** @brief Prints the durations of the steps and the size of the frames. */

	void report(void);

	int tokenize(const std::string &text, bool parse_special, std::vector<int32_t> *tokens) override;
	/** @brief Chooses the longest exact available prefix and restores both sides. */
	int prepare(const std::vector<int32_t> &fresh, std::vector<int32_t> *kept);
	void set_auxiliary(bool value) { auxiliary = adaptive && value; }
	void warmed() { main_live = true; }

	/** @brief Keeps the start read before the first request, for every phase. */

	int keep_warm(const std::vector<int32_t> &tokens)
	{
		return adaptive && !tokens.empty() ? save_shared(tokens) : 0;
	}

	int begin(void) override;
	int step(int32_t token, uint32_t position, floats *logits) override;
	unsigned draft_limit() const override
	{
		return mode.version == block::speculative_version && backend == block::backend_cuda ?
			2u : 0;
	}
	int verify(const std::vector<int32_t> &draft, uint32_t position, std::vector<floats> *logits) override;
	int rollback(uint32_t position) override;
	unsigned prefill_batch(void) const override { return batch; }
	unsigned prefill_limit(uint32_t position) const override
	{
		if (adaptive) {
			if (auxiliary)
				return position < 64 ? std::min(batch, 64u - position) : batch;
			for (uint32_t boundary : {static_cast<uint32_t>(shared), static_cast<uint32_t>(stable)})
				if (position < boundary)
					return std::min(batch, boundary - position);
			return batch;
		}
		if (mode.version == block::large_checkpoint_version || block::grouped_version(mode.version)) {
			for (uint32_t boundary : {64u, 256u, 1024u, 4096u})
				if (position < boundary)
					return std::min(batch, boundary - position);
		}
		return batch;
	}
	int prefill(const std::vector<int32_t> &tokens, uint32_t position, bool all, bool last,
		    std::vector<floats> *logits) override;
	int end(void) override;
	bool is_eog(int32_t token) const override;
	int piece(int32_t token, std::string *text) const override;
};

/**
 * @brief Checks that the packages fit together.
 *
 * The head has a meaning only after the last main block: a shorter prefix is refused.
 */

int SplitEngine::check_model(void) const
{
	uint32_t blocks = 0, nextn = 0, eos = 0;

	if (vocabulary.number("qwen4exp.block_count", false, &blocks) < 0 ||
	    vocabulary.number("qwen4exp.nextn_predict_layers", true, &nextn) < 0 ||
	    vocabulary.number("qwen4exp.ple.eos_token_id", false, &eos) < 0)
		return -1;

	if (nextn >= blocks || blocks - nextn != mode.blocks)
		return SP_RAISE_INT(&ValueError, "the model has %u blocks, %u of them for MTP: %u HC packages "
				    "are not all the main blocks", blocks, nextn, mode.blocks);
	if (static_cast<int64_t>(eos) != runner.ple_eos())
		return SP_RAISE_INT(&ValueError, "the client and PLE packages have different EOS tokens");
	if (output.hidden != static_cast<int64_t>(block::hidden) ||
	    output.streams != static_cast<int64_t>(block::streams) ||
	    output.vocabulary != vocabulary.vocabulary())
		return SP_RAISE_INT(&ValueError, "the client and head packages have different dimensions");

	return 0;
}

int SplitEngine::create(const ClientOptions &opts)
{
	batch = opts.batch;
	mode = {opts.packages.vectorized_prefill && opts.packages.local_block ? block::vector_prefill_version : opts.speculative ? block::speculative_version : opts.packages.local_block ? block::local_first_version : opts.packages.grouped ? block::grouped_checkpoint_version : opts.checkpoints ? (batch > block::max_wide_batch_rows ? block::large_checkpoint_version :
		(batch > block::max_batch_rows ? block::wide_checkpoint_version : block::checkpoint_version)) :
		(batch > 1 ? block::batch_version : block::prefix_version),
		static_cast<uint32_t>(opts.packages.hc.size()),
		opts.run.context};
	chat = opts.chat;
	worker_backend = opts.worker_backend;

	block::Packages packages = opts.packages;
	packages.hc_device = -1;

	/* Without an embedding, the head refuses a model with a tied output. */

	if (block::BlockProtocol::check_mode(mode) < 0 ||
	    text::TextModel::create(&vocabulary, opts.client) < 0 ||
	    runner.create(packages) < 0 ||
	    head::OutputHead::create(&output, opts.head, NULL) < 0 || check_model() < 0)
		return -1;

	uint32_t kv = 0, width = 0;
	if (opts.session_live && chat && mode.version == block::vector_prefill_version &&
	    mode.blocks == 40 && vocabulary.number("qwen4exp.attention.head_count_kv", true, &kv) == 0 &&
	    vocabulary.number("qwen4exp.attention.key_length", true, &width) == 0)
		adaptive = kv == 2 && width == 256;
	if (sp_err())
		return -1;

	/* Only placement itself can trigger auto fallback. Model/package errors above stay fatal. */
	int rc = 0;
	if (opts.packages.hc_device >= 0)
		rc = runner.place_hc(opts.packages.hc_device);
	if (!rc && opts.placement.cuda) {
		const char *unified = std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
		if (unified && *unified && strcmp(unified, "0"))
			rc = SP_RAISE_INT(&RuntimeError, "unset GGML_CUDA_ENABLE_UNIFIED_MEMORY for the head");
		else
			rc = output.place(opts.placement);
	}
	if (!rc)
		rc = runner.place_local();
	if (opts.head_backend && !strcmp(opts.head_backend, "auto")) {
		if (rc < 0 && (sp_err_is(&MemoryError) || sp_err_is(&RuntimeError))) {
			fprintf(stderr, "SNR local auto fallback to CPU: %s\n", sp_err_msg());
			runner.unplace_hc();
			output.unplace();
			sp_err_clear();
			rc = runner.place_local();
		}
		if (!rc)
			fprintf(stderr, "SNR local auto selected %s\n", output.device_bytes() ? "cuda" : "cpu");
	}
	return rc;
}

void SplitEngine::connect(int in, int out)
{
	client.emplace(in, out, mode);
}

void SplitEngine::close(void)
{
	vocabulary.close();
	runner.close();
	output.close();
}

void SplitEngine::report(void)
{
	runner.report();
	fprintf(stderr, "SNR hello_ms=%.6g prefill_embedding_ms=%.6g prefill_head_ms=%.6g\n",
		hello_ms, prefill_embedding_ms, prefill_head_ms);
	fprintf(stderr, "SNBK backend=%s sent_bytes=%" PRIu64 " received_bytes=%" PRIu64 "\n",
		block::backend_name(backend), client->sent, client->received);
	fprintf(stderr, "SNR head backend=%s device_bytes=%zu\n", output.device_bytes() ? "cuda" : "cpu",
		output.device_bytes());
}

int SplitEngine::tokenize(const std::string &text, bool parse_special,
			  std::vector<int32_t> *tokens)
{
	stable = 0;
	if (chat) {
		conversation::Boundaries found;
		int rc = conversation::tokenize(vocabulary, text, tokens,
						adaptive && !auxiliary ? &found : nullptr);
		stable = std::min<size_t>(found.stable, stable_limit);
		shared = found.shared ? std::min(found.shared, stable) : default_shared;
		return rc;
	}

	return vocabulary.tokenize(text, true, parse_special, tokens);
}

int SplitEngine::begin(void)
{
	const double start = block::now_ms();
	const int rc = block::hello_backend(&*client, worker_backend, &backend);

	hello_ms = block::now_ms() - start;
	return rc;
}

int SplitEngine::step(int32_t token, uint32_t position, floats *logits)
{
	floats row, residual;

	if (vocabulary.embed(token, &row) < 0 ||
	    runner.run(&*client, position, token, row, &residual) < 0)
		return -1;

	return output.run(residual, head_threads, NULL, logits);
}

int SplitEngine::verify(const std::vector<int32_t> &draft, uint32_t position,
			std::vector<floats> *logits)
{
	std::vector<floats> rows(draft.size()), residuals;
	for (size_t i = 0; i < draft.size(); i++)
		if (vocabulary.embed(draft[i], &rows[i]) < 0)
			return -1;
	if (runner.run_batch(&*client, position, draft, rows, &residuals, &trial) < 0)
		return -1;
	logits->assign(draft.size(), {});
	for (size_t i = 0; i < draft.size(); i++)
		if (output.run(residuals[i], head_threads, NULL, &(*logits)[i]) < 0)
			return -1;
	return 0;
}

int SplitEngine::rollback(uint32_t position)
{
	if (client->control(block::restore_op, block::trial_slot, position) < 0)
		return -1;
	runner.restore(&trial.history, &trial.local);
	return 0;
}

int SplitEngine::prepare(const std::vector<int32_t> &fresh, std::vector<int32_t> *kept)
{
	if (!block::checkpointed_version(mode.version))
		return 0;
	/* A short classifier or peer probe uses a private branch. Park the main
	 * cursor once, even across consecutive probes. Never snapshot an
	 * unbounded attention cache on the host. */
	if (adaptive && auxiliary && main_live && !kept->empty() &&
	    kept->size() <= exchange_limit && save_prefix(4, *kept) < 0)
		return -1;
	const bool same_lane = !adaptive || main_live == !auxiliary;
	main_live = !auxiliary;
	size_t best = same_lane && generation::common_prefix(*kept, fresh) == kept->size() &&
		kept->size() < fresh.size() ? kept->size() : 0;
	bool reuse_current = best == kept->size() && kept->size() < fresh.size();
	uint32_t slot = 0;
	for (size_t i = 0; i < prefixes.size(); i++) {
		if (adaptive && (auxiliary != (i == 0)))
			continue;
		const auto &tokens = prefixes[i].tokens;
		const bool matches = !tokens.empty() && tokens.size() < fresh.size() &&
			generation::common_prefix(tokens, fresh) == tokens.size();

		/* A view stays recent even when a longer snapshot of it is restored. */

		if (adaptive && matches && (i == 2 || (i == 1 && !slot_shared)))
			recent_stable = static_cast<uint32_t>(i + 1);
		if (matches && tokens.size() > best) {
			best = tokens.size();
			slot = static_cast<uint32_t>(i + 1);
			reuse_current = false;
		}
	}
	if (!auxiliary && rolling.tokens.size() > best && rolling.tokens.size() < fresh.size() &&
	    generation::common_prefix(rolling.tokens, fresh) == rolling.tokens.size()) {
		best = rolling.tokens.size();
		slot = block::rolling_slot;
		reuse_current = false;
	}
	if (!reuse_current) {
		if (client->control(block::restore_op, slot, static_cast<uint32_t>(best)) < 0)
			return -1;
		const Prefix *chosen = slot == block::rolling_slot ? &rolling :
			(slot ? &prefixes[slot - 1] : nullptr);
		if (chosen != &rolling)
			rolling.tokens.clear();
		runner.restore(chosen ? &chosen->ple : nullptr, chosen ? &chosen->local : nullptr);
		if (chosen)
			*kept = chosen->tokens;
		else
			kept->clear();
	}
	observed = *kept;
	return 0;
}

/** @brief Save matching PLE, local block and remote state at a complete token. */
int SplitEngine::save_prefix(uint32_t slot, const std::vector<int32_t> &tokens)
{
	Prefix &entry = slot == block::rolling_slot ? rolling : prefixes.at(slot - 1);
	if (entry.tokens == tokens)
		return 0;
	if (client->control(block::checkpoint_op, slot, static_cast<uint32_t>(tokens.size())) < 0)
		return -1;
	entry = {tokens, runner.sequence(), {}};
	return runner.save_local(&entry.local);
}

/**
 * @brief Keep the stable prefixes of the two latest prompt views in slots 2 and 3.
 *
 * The phase of a turn changes the instructions near the start of the prompt.
 * With a single slot, alternating phases would recompute it every time.
 */

int SplitEngine::save_stable(const std::vector<int32_t> &tokens)
{
	for (uint32_t slot : {5 - recent_stable, recent_stable}) {
		if (prefixes[5 - slot - 1].tokens.size() + tokens.size() > stable_total)
			continue;
		recent_stable = slot;
		if (slot == 2)
			slot_shared = false;
		return save_prefix(slot, tokens);
	}

	return 0;
}

/** @brief Keep the start common to all phases while slot 2 is free for it. */

int SplitEngine::save_shared(const std::vector<int32_t> &tokens)
{
	if (!slot_shared || prefixes[2].tokens.size() + tokens.size() > stable_total)
		return 0;

	return save_prefix(2, tokens);
}

/** @brief Save prefix checkpoints after complete prefill batches. */

int SplitEngine::checkpoint_prefill(const std::vector<int32_t> &tokens, uint32_t position)
{
	if (!block::checkpointed_version(mode.version))
		return 0;
	if (observed.size() != position)
		return SP_RAISE_INT(&ValueError, "misaligned local checkpoint tokens");
	observed.insert(observed.end(), tokens.begin(), tokens.end());
	if (adaptive) {
		if (auxiliary)
			return observed.size() == 64 ? save_prefix(1, observed) : 0;
		if (observed.size() == stable)
			return save_stable(observed);
		return observed.size() == shared ? save_shared(observed) : 0;
	}
	constexpr size_t thresholds[] = {64, 256, 1024, 4096};
	for (size_t i = 0; i < prefixes.size(); i++) {
		if (position >= thresholds[i] || observed.size() < thresholds[i])
			continue;
		if (prefixes[i].tokens == observed)
			continue;
		if (client->control(block::checkpoint_op, static_cast<uint32_t>(i + 1),
				    static_cast<uint32_t>(observed.size())) < 0)
			return -1;
		prefixes[i] = {observed, runner.sequence(), {}};
		if (runner.save_local(&prefixes[i].local) < 0)
			return -1;
	}
	return 0;
}

int SplitEngine::prefill(const std::vector<int32_t> &tokens, uint32_t position, bool all, bool last,
			 std::vector<floats> *logits)
{
	std::vector<floats> rows(tokens.size()), residuals;
	const size_t n = tokens.size();
	double start = block::now_ms();

	for (size_t i = 0; i < n; i++)
		if (vocabulary.embed(tokens[i], &rows[i]) < 0)
			return -1;
	prefill_embedding_ms += block::now_ms() - start;
	/* Keep one complete batch boundary before the changing tail. A restore to
	 * a different branch invalidates this slot on both peers. */
	if (!adaptive && last && block::checkpointed_version(mode.version) && position >= block::max_batch_context &&
	    observed.size() == position && rolling.tokens != observed) {
		if (client->control(block::checkpoint_op, block::rolling_slot, position) < 0)
			return -1;
		rolling = {observed, runner.sequence(), {}};
		if (runner.save_local(&rolling.local) < 0)
			return -1;
	}
	if (n == 1) {
		residuals.resize(1);
		if (runner.run(&*client, position, tokens[0], rows[0], &residuals[0]) < 0)
			return -1;
	} else if (runner.run_batch(&*client, position, tokens, rows, &residuals, nullptr, all) < 0) {
		return -1;
	}
	if (checkpoint_prefill(tokens, position) < 0)
		return -1;
	if (adaptive && !auxiliary && last && observed.size() < mode.context &&
	    save_prefix(observed.size() >= block::max_batch_context ? block::rolling_slot : 4,
			observed) < 0)
		return -1;
	start = block::now_ms();
	logits->assign(n, {});
	for (size_t i = 0; i < n; i++)
		if ((all || (last && i + 1 == n)) &&
		    output.run(residuals[i], head_threads, NULL, &(*logits)[i]) < 0)
			return -1;
	prefill_head_ms += block::now_ms() - start;

	return 0;
}

int SplitEngine::end(void)
{
	return client->finish();
}

bool SplitEngine::is_eog(int32_t token) const
{
	return vocabulary.is_eog(token);
}

int SplitEngine::piece(int32_t token, std::string *text) const
{
	return vocabulary.piece(token, text);
}

/**
 * @brief Reads one request from the control pipe: a 32-bit length, then that many bytes.
 *
 * The pipe carries the text of the prompt only, never a token ID. The end of the stream ends
 * the session; so does a zero length.
 *
 * @return 1 with the text, 0 at the end of the session, -1 with pending error.
 * @exception ValueError if the length is invalid or the request is truncated.
 */

static int session_request_text(int control, std::string *text, uint32_t *cap = nullptr)
{
	uint8_t length[4];
	size_t have = 0;

	text->clear();
	while (have < sizeof(length)) {
		const ssize_t got = read(control, length + have, sizeof(length) - have);

		if (got == 0)
			return have ? SP_RAISE_INT(&ValueError, "truncated session request") : 0;
		if (got < 0) {
			if (errno == EINTR)
				continue;
			return SP_RAISE_INT(&OSError, "could not read session request");
		}
		have += static_cast<size_t>(got);
	}

	const uint32_t size = (static_cast<uint32_t>(length[0]) << 24) |
			      (static_cast<uint32_t>(length[1]) << 16) |
			      (static_cast<uint32_t>(length[2]) << 8) | length[3];

	if (!size)
		return 0;
	if (size > generation::max_prompt_bytes)
		return SP_RAISE_INT(&ValueError, "the session request is 1 to %zu bytes",
				    generation::max_prompt_bytes);

	if (cap) {
		have = 0;
		while (have < sizeof(length)) {
			const ssize_t got = read(control, length + have, sizeof(length) - have);

			if (got < 0 && errno == EINTR)
				continue;
			if (got <= 0)
				return SP_RAISE_INT(&ValueError, "truncated request cap");
			have += static_cast<size_t>(got);
		}
		*cap = (static_cast<uint32_t>(length[0]) << 24) |
		       (static_cast<uint32_t>(length[1]) << 16) |
		       (static_cast<uint32_t>(length[2]) << 8) | length[3];
	}

	text->resize(size);
	have = 0;
	while (have < text->size()) {
		const ssize_t got = read(control, &(*text)[have], text->size() - have);

		if (got == 0)
			return SP_RAISE_INT(&ValueError, "truncated session request");
		if (got < 0) {
			if (errno == EINTR)
				continue;
			return -1;
		}
		have += static_cast<size_t>(got);
	}

	return 1;
}

/**
 * @brief Reads the prompt of a session: the prompt file, or the first request of the pipe.
 * @return 0, or -1 with pending error. The errors never quote the text.
 */

static int session_prompt(const ClientOptions &opts, int control, std::string *prompt,
			  uint32_t *cap)
{
	if (opts.run.prompt)
		return generation::read_prompt(opts.run.prompt, prompt);

	const int got = session_request_text(control, prompt, opts.session_live ? cap : nullptr);

	if (got < 0)
		return -1;
	if (!got)
		return SP_RAISE_INT(&ValueError, "the session has no prompt");

	return 0;
}

/**
 * @brief Writes the text and the token file of one request, as new private files.
 *
 * The files are request-N/text and request-N/tokens in the session directory; the directory
 * must exist and hold nothing of the same name. A file is complete only after the request
 * succeeded, so a failed request leaves no output. The private marker is committed last,
 * only after all other files are complete.
 *
 * @param result     The request: its tokens, its text and its stop reason.
 * @param directory  The session directory.
 * @param number     The request number, from 1.
 * @return 0, or -1 with pending error.
 */

static int session_publish(const SessionResult &result, const char *directory, unsigned number)
{
	const char *name = sp_path_join(directory, sp_fmt("request-%u", number), NULL);
	const char *text_path = NULL, *tokens_path = NULL, *logits_path = NULL, *marker_path = NULL;
	std::string lines;
	const char *report = NULL;
	int rc = -1;

	if (!name || mkdir(name, 0700) < 0)
		goto out;
	text_path = sp_path_join(name, "text", NULL);
	tokens_path = sp_path_join(name, "tokens", NULL);
	logits_path = sp_path_join(name, "last-logits.f32", NULL);
	marker_path = sp_path_join(name, ".complete", NULL);
	for (size_t i = 0; i < result.tokens.size(); i++)
		lines += (i < result.prompt ? "prompt " : "generated ") +
			 std::to_string(result.tokens[i]) + "\n";
	lines += "stop ";
	lines += result.stop == generation::Stop::EOG ? "eog" :
		 result.stop == generation::Stop::MAX_TOKENS ? "max_tokens" :
		 result.stop == generation::Stop::CONTEXT ? "context" : "none";
	lines += "\n";

	/* Write all data files first, then the marker last to signal completion. */

	if (!text_path || !tokens_path || !logits_path || !marker_path ||
	    sp_fs_write_file(text_path, result.text.data(), result.text.size(),
			     O_WRONLY | O_CREAT | O_EXCL, 0600) < 0 ||
	    sp_fs_write_file(tokens_path, lines.data(), lines.size(),
			     O_WRONLY | O_CREAT | O_EXCL, 0600) < 0 ||
	    sp_fs_write_file(logits_path, reinterpret_cast<const char *>(result.last_logits.data()),
			     result.last_logits.size() * sizeof(float), O_WRONLY | O_CREAT | O_EXCL, 0600) < 0)
		goto out;

	report = sp_fmt("%zu %zu %zu %zu %.9g %.9g %s\n",
				     result.prompt, result.tokens.size() - result.prompt,
				     result.reused, result.evaluated, result.prefill_ms,
				     result.decode_ms, result.stop == generation::Stop::EOG ? "eog" :
				     result.stop == generation::Stop::MAX_TOKENS ? "max_tokens" : "context");

	if (sp_fs_write_file(sp_path_join(name, "report", NULL), report, strlen(report),
			     O_WRONLY | O_CREAT | O_EXCL, 0600) < 0)
		goto out;

	/* Commit the private marker last - its presence signals complete request. */

	if (sp_fs_write_file(marker_path, "", 0, O_WRONLY | O_CREAT | O_EXCL, 0600) < 0)
		goto out;

	rc = 0;
out:
	/* The names come from the collected heap: no free() here. */

	return rc;
}

/**
 * @brief Runs one request of a session on the kept state, and appends it to the history.
 *
 * A persistent session restores the longest matching prefix and evaluates
 * the rest at the original positions. Append-only sessions reject divergence.
 *
 * @param engine   The engine, already connected, with the state of the session.
 * @param opts     The options whose sampling and context apply.
 * @param prompt   The text of the request; it is tokenized here, and never sent.
 * @param kept     Receives the tokens evaluated so far, prompt and selections, from 0.
 * @param result   Receives the tokens, the text and the stop reason of the request.
 * @return 0, or -1 with pending error.
 */

static int session_request(SplitEngine *engine, const ClientOptions &opts,
			   const std::string &prompt, std::vector<int32_t> *kept,
			   SessionResult *result, int progress, uint32_t cap)
{
	std::vector<int32_t> fresh;
	generation::ResumeResult resumed;

	if (engine->tokenize(prompt, opts.run.parse_special, &fresh) < 0 || fresh.empty())
		return -1;
	generation::Options run = opts.run;
	run.max_new_tokens = cap;
	const double prepare_start = block::now_ms();
	if (engine->prepare(fresh, kept) < 0)
		return -1;
	const double prepare_ms = block::now_ms() - prepare_start;
	if (generation::resume(run, engine, *kept, fresh, &resumed, progress) < 0)
		return -1;
	if (!resumed.resumed) {
		SP_RAISE_INT(&ValueError, "the session prompt must extend the kept state with a new "
			     "token: start a new session");
		return -2; /* Exact prefix divergence, before changing the worker state. */
	}

	result->prompt = fresh.size();
	result->tokens = fresh;
	for (int32_t token : resumed.chosen) {
		std::string piece;

		if (!engine->is_eog(token) && engine->piece(token, &piece) < 0)
			return -1;
		result->text += piece;
		result->tokens.push_back(token);
	}
	result->stop = resumed.stop;
	result->reused = resumed.shared;
	result->evaluated = resumed.evaluated;
	result->prefill_ms = resumed.prefill_ms + prepare_ms;
	result->decode_ms = resumed.decode_ms;
	result->last_logits.swap(resumed.last_logits);
	kept->assign(result->tokens.begin(), result->tokens.begin() + resumed.evaluated);

	return 0;
}

/** @brief Evaluate only complete batches of an unambiguous candidate prefix.
 *
 * The first real request interrupts startup at the next batch boundary.
 * prepare() subsequently verifies exact tokens and restores both peers.
 */
static int session_prewarm(const ClientOptions &opts, SplitEngine *engine, int control,
                           std::vector<int32_t> *kept)
{
	const double start = block::now_ms();
	const char *file = sp_fs_read_text(opts.prewarm);
	if (!file)
		return -1;
	const std::string pair(file);
	const size_t split = pair.find('\n');
	std::vector<int32_t> left, right;

	if (split == std::string::npos ||
	    engine->tokenize(pair.substr(0, split), false, &left) < 0 ||
	    engine->tokenize(pair.substr(split + 1), false, &right) < 0)
		return SP_RAISE_INT(&ValueError, "invalid background prefill candidate");

	const size_t limit = std::min<size_t>(generation::common_prefix(left, right),
					     std::min<size_t>(8192, opts.run.context - 1));
	while (kept->size() < limit) {
		struct pollfd pending = {control, POLLIN, 0};
		if (poll(&pending, 1, 0) != 0)
			break;
		const uint32_t position = static_cast<uint32_t>(kept->size());
		const unsigned count = engine->prefill_limit(position);
		if (position + count > limit)
			break;
		std::vector<int32_t> tokens(left.begin() + position, left.begin() + position + count);
		std::vector<floats> logits;
		if (engine->prefill(tokens, position, false, false, &logits) < 0)
			return -1;
		kept->insert(kept->end(), tokens.begin(), tokens.end());
	}
	fprintf(stderr, "SNR background prefill tokens=%zu candidate=%zu ms=%.6g\n",
		kept->size(), limit, block::now_ms() - start);
	return engine->keep_warm(*kept);
}

/**
 * @brief Serves one session: the first prompt, then the control pipe, until its end.
 *
 * The SNBK stream stays open between the requests, so the worker keeps the weights, the
 * attention caches and the recurrent state. The session ends at the first request that cannot
 * run on the kept state, or at the end of the control pipe; the stream is then closed and the
 * worker releases its state. No token ID and no text goes to the worker.
 *
 * Each request writes its text and its tokens as new private files in the session directory,
 * as request-N/text and request-N/tokens, next to a liveness byte per selected token.
 * A per-request cap is enforced: if one request exceeds the maximum new tokens, the session
 * ends and the request does not complete.
 *
 * @param opts      The options; the session directory holds the outputs.
 * @param engine    The engine, already created and connected.
 * @param control   The pipe of the requests, or -1 when only the prompt file applies.
 * @param progress  The liveness file descriptor, or -1.
 * @return 0, or -1 with pending error.
 */

static int client_session(const ClientOptions &opts, SplitEngine *engine, int control,
			  int progress)
{
	std::vector<int32_t> kept;
	std::string prompt;
	unsigned number = 0;
	int rc = -1;
	uint32_t max_tokens = opts.run.max_new_tokens;

	/* The session keeps its state: the hello opens it, and only the end closes it. */

	if (engine->begin() < 0)
		return -1;
	if (sp_fs_makedirs(opts.session, 0700, false) < 0)
		goto out;
	if (opts.prewarm && session_prewarm(opts, engine, control, &kept) < 0)
		goto out;
	engine->warmed();
	if (session_prompt(opts, control, &prompt, &max_tokens) < 0)
		goto out;

	for (;;) {
		SessionResult result = {};
		int status;

		if (number) {
			const int got = session_request_text(control, &prompt, opts.session_live ? &max_tokens : nullptr);

			if (got <= 0) {
				rc = got;
				goto out;
			}
		}
		if (!max_tokens || max_tokens > opts.run.max_new_tokens) {
			SP_RAISE_INT(&ValueError, "invalid request reply cap");
			goto out;
		}
		const std::string marker = std::string(opts.session) + "/../request-" +
					   std::to_string(number + 1) + ".aux";
		const bool auxiliary = opts.session_live && unlink(marker.c_str()) == 0;
		engine->set_auxiliary(auxiliary);
		status = session_request(engine, opts, prompt, &kept, &result, progress, max_tokens);
		if (status < 0) {
			if (status == -2 && opts.session_live) {
				const char *reset = sp_path_join(opts.session,
								 sp_fmt("request-%u.reset", number + 1), NULL);
				if (reset)
					sp_fs_write_file(reset, "", 0, O_WRONLY | O_CREAT | O_EXCL, 0600);
			}
			goto out;
		}

		number++;
		if (session_publish(result, opts.session, number) < 0)
			goto out;
		fprintf(stderr, "SNR session request=%u prompt_tokens=%zu generated_tokens=%zu "
			"reused=%zu new_prefill=%zu evaluated=%zu prefill_ms=%.6g decode_ms=%.6g "
			"stop=%s lane=%s\n", number, result.prompt, result.tokens.size() - result.prompt,
			result.reused, result.prompt - result.reused, result.evaluated,
			result.prefill_ms, result.decode_ms,
			result.stop == generation::Stop::EOG ? "eog" :
			result.stop == generation::Stop::MAX_TOKENS ? "max_tokens" :
			result.stop == generation::Stop::CONTEXT ? "context" : "none",
			auxiliary ? "auxiliary" : "main");
	}

out:
	/* The session ends: the stream closes, and the worker releases its state. */

	if (engine->end() < 0 && rc >= 0)
		return -1;
	if (!rc)
		engine->report();

	return rc;
}

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int client_options(int argc, char **argv, ClientOptions *opts)
{
	const char **value;
	int i = 1, used;

	while (i < argc) {
		used = opts->run.parse(argc, argv, i);
		if (used < 0)
			return -1;
		if (used) {
			i += used;
			continue;
		}

		if (!strcmp(argv[i], "--prefill-batch")) {
			if (opts->batch != 1 || i + 1 >= argc ||
			    ffn::FfnProtocol::number(argv[i + 1], 2, block::max_vector_batch_rows, &opts->batch) < 0)
				return SP_RAISE_INT(&ValueError, "--prefill-batch is 2 to 512 (over 128 requires vectorized prefill)");
			i += 2;
			continue;
		}

		if (!strcmp(argv[i], "--stdio")) {
			opts->stdio = true;
			i++;
			continue;
		}

		if (!strcmp(argv[i], "--chat")) {
			opts->chat = true;
			i++;
			continue;
		}

		if (!strcmp(argv[i], "--session")) {
			if (opts->session || i + 1 >= argc)
				return SP_RAISE_INT(&ValueError, "--session takes one directory");
			opts->session = argv[i + 1];
			i += 2;
			continue;
		}

		if (!strcmp(argv[i], "--speculative")) {
			opts->speculative = true;
			i++;
			continue;
		}
		if (!strcmp(argv[i], "--vectorized-prefill")) {
			opts->packages.vectorized_prefill = true;
			i++;
			continue;
		}
		if (!strcmp(argv[i], "--grouped")) {
			opts->packages.grouped = true;
			i++;
			continue;
		}
		if (!strcmp(argv[i], "--checkpoints")) {
			opts->checkpoints = true;
			i++;
			continue;
		}
		if (!strcmp(argv[i], "--session-live")) {
			opts->session_live = true;
			i++;
			continue;
		}

		if (!strcmp(argv[i], "--session-control")) {
			unsigned fd = 0;

			if (opts->session_control >= 0 || i + 1 >= argc ||
			    ffn::FfnProtocol::number(argv[i + 1], 3, 1023, &fd) < 0)
				return SP_RAISE_INT(&ValueError,
						    "--session-control takes a descriptor of 3 to 1023");
			opts->session_control = static_cast<int>(fd);
			i += 2;
			continue;
		}

		if (!strcmp(argv[i], "--prewarm-file")) {
			if (opts->prewarm || i + 1 >= argc)
				return SP_RAISE_INT(&ValueError, "--prewarm-file takes one file");
			opts->prewarm = argv[i + 1];
			i += 2;
			continue;
		}

		if (!strcmp(argv[i], "--session-progress")) {
			if (opts->session_progress || i + 1 >= argc)
				return SP_RAISE_INT(&ValueError,
						    "--session-progress takes one file");
			opts->session_progress = argv[i + 1];
			i += 2;
			continue;
		}

		if (!strcmp(argv[i], "--hc-cuda")) {
			opts->hc_cuda = true;
			i++;
			continue;
		}

		if (!strcmp(argv[i], "--hc-package"))
			value = &opts->packages.hc.emplace_back(nullptr);
		else if (!strcmp(argv[i], "--local-block"))
			value = &opts->packages.local_block;
		else if (!strcmp(argv[i], "--ple-package"))
			value = &opts->packages.ple;
		else if (!strcmp(argv[i], "--client-package"))
			value = &opts->client;
		else if (!strcmp(argv[i], "--head-package"))
			value = &opts->head;
		else if (!strcmp(argv[i], "--worker-backend"))
			value = &opts->worker_backend;
		else if (!strcmp(argv[i], "--head-backend"))
			value = &opts->head_backend;
		else if (!strcmp(argv[i], "--head-device"))
			value = &opts->head_device;
		else if (!strcmp(argv[i], "--head-memory-limit"))
			value = &opts->head_memory_limit;
		else
			return SP_RAISE_INT(&ValueError, "invalid client option");

		if (*value)
			return SP_RAISE_INT(&ValueError, "repeated option: %s", argv[i]);
		if (i + 1 >= argc)
			return SP_RAISE_INT(&ValueError, "missing value of %s", argv[i]);
		*value = argv[i + 1];
		i += 2;
	}

	if (!opts->stdio || !opts->client || !opts->head || !opts->packages.ple ||
	    opts->packages.hc.empty())
		return SP_RAISE_INT(&ValueError, "--stdio, --client-package, --head-package, --ple-package and "
				    "one --hc-package for each block are required");
	if (opts->chat && opts->run.parse_special)
		return SP_RAISE_INT(&ValueError, "--chat and --parse-special are incompatible");
	if (opts->packages.vectorized_prefill && (!opts->packages.grouped || opts->speculative))
		return SP_RAISE_INT(&ValueError, "vectorized prefill requires non-speculative grouped mode");
	if (opts->batch > block::max_large_batch_rows &&
	    (!opts->packages.vectorized_prefill || !opts->packages.local_block))
		return SP_RAISE_INT(&ValueError, "prefill batches above 128 require vectorized prefill with local block 0");
	if (opts->speculative && !opts->packages.local_block)
		return SP_RAISE_INT(&ValueError, "--speculative needs --local-block");
	if (opts->packages.local_block && !opts->packages.grouped)
		return SP_RAISE_INT(&ValueError, "--local-block requires --grouped");
	if (opts->packages.grouped && (!opts->checkpoints || opts->packages.hc.size() != block::main_blocks))
		return SP_RAISE_INT(&ValueError, "--grouped requires checkpoints and all 40 blocks");
	if (opts->batch > block::max_batch_rows && !opts->checkpoints)
		return SP_RAISE_INT(&ValueError, "prefill batches above 8 need --checkpoints (SNBK v6/v7)");
	if (opts->checkpoints && !opts->session)
		return SP_RAISE_INT(&ValueError, "--checkpoints needs a generation session");
	if (opts->batch > 1 && opts->worker_backend && !strcmp(opts->worker_backend, "cuda") &&
	    !opts->checkpoints)
		return SP_RAISE_INT(&ValueError, "CUDA batched prefill needs --checkpoints");
	if (opts->session && (opts->run.text || opts->run.tokens || opts->run.logits ||
	    opts->run.progress || opts->run.prefill_progress))
		return SP_RAISE_INT(&ValueError, "--session writes its own outputs; give no --output-*");
	if (opts->prewarm && (!opts->session_live || !opts->checkpoints || !opts->chat))
		return SP_RAISE_INT(&ValueError, "--prewarm-file requires live checkpointed chat");
	if (opts->session_live && (!opts->session || opts->run.prompt))
		return SP_RAISE_INT(&ValueError, "--session-live requires session control, no prompt file");
	if (opts->session_control >= 0 && !opts->session)
		return SP_RAISE_INT(&ValueError, "--session-control needs --session");
	if (opts->session_progress && !opts->session)
		return SP_RAISE_INT(&ValueError, "--session-progress needs --session");
	const char *placement_backend = opts->head_backend && !strcmp(opts->head_backend, "auto") ?
		"cuda" : opts->head_backend;
	if (opts->placement.parse(placement_backend, opts->head_device, opts->head_memory_limit) < 0)
		return -1;
	if (opts->hc_cuda) {
		if (!opts->placement.cuda)
			return SP_RAISE_INT(&ValueError, "--hc-cuda needs --head-backend cuda or auto");
		opts->packages.hc_device = static_cast<int>(opts->placement.device);
	}

	if (opts->session && opts->session_control < 0)
		return SP_RAISE_INT(&ValueError, "--session needs a control descriptor");

	return opts->run.check(opts->session != NULL);
}

/** @brief Loads the packages, then generates. @return 0, or -1 with pending error and no output. */

static int client_run(const ClientOptions &opts, SplitEngine *engine)
{
	generation::Report report;
	int out, control = -1, progress = -1;

	/* Before any library can print there. */

	out = block::claim_stdout();
	if (out < 0 || engine->create(opts) < 0)
		return -1;

	engine->connect(STDIN_FILENO, out);

	if (opts.session) {
		int rc;

		control = opts.session_control;
		if (opts.session_progress &&
		    (progress = open(opts.session_progress, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC,
				     0600)) < 0)
			return -1;

		rc = client_session(opts, engine, control, progress);
		if (progress >= 0)
			close(progress);

		return rc;
	}

	if (generation::generate(opts.run, engine, &report) < 0)
		return -1;

	engine->report();
	report.print("SNR");

	return 0;
}

}

/** @brief Runs the laptop side of a generation. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::ClientOptions opts;
	snr::SplitEngine engine;
	int rc;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-generate-client --stdio --client-package FILE --ple-package FILE "
		       "--head-package FILE\n    --hc-package FILE (once for each main block, in order)\n"
		       "    [--chat] [--grouped] [--prefill-batch 2..512] [--vectorized-prefill] [--worker-backend cpu|cuda|auto]\n"
		       "    [--head-backend cpu|cuda|auto [--head-device N] [--head-memory-limit MIB]] %s\n"
		       "--chat: the prompt file is a JSON conversation, for the chat template of the model\n"
		       "--worker-backend: the client stops if the worker runs on another one (default: cpu)\n"
		       "--head-backend cuda: the output projection runs on a local device (default: cpu)\n"
		       "--session DIR: keep the worker state between requests; DIR holds the outputs\n"
		       "    of each request, as request-N/text and request-N/tokens\n"
		       "--session-control 3: the requests of the session come from fd 3, one length\n"
		       "    prefixed text per request; its end ends the session\n"
		       "--session-progress FILE: one liveness byte per selected token of the session\n"
		       "--prewarm-file FILE: local prefix candidates before a live chat request\n",
		       snr::generation::usage);
		return 0;
	}

	rc = snr::client_options(argc, argv, &opts);
	if (!rc)
		rc = snr::client_run(opts, &engine);

	engine.close();
	if (rc < 0)
		fprintf(stderr, "SNR: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
