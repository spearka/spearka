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

#include <unistd.h>
#include <cinttypes>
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
	head::Placement placement;
	unsigned batch = 1;
	bool stdio = false;
	bool chat = false;		/* The prompt file is a conversation, not a raw text. */
};

/** @brief The split model. Its state is here and on the worker, for one sequence. */

class SplitEngine final : public generation::Engine
{
	text::TextModel vocabulary = {};
	block::ModelRunner runner;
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
	int begin(void) override;
	int step(int32_t token, uint32_t position, floats *logits) override;
	unsigned prefill_batch(void) const override { return batch; }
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
	mode = {batch > 1 ? block::batch_version : block::prefix_version,
		static_cast<uint32_t>(opts.packages.hc.size()),
		opts.run.context};
	chat = opts.chat;
	worker_backend = opts.worker_backend;

	/* Without an embedding, the head refuses a model with a tied output. */

	if (block::BlockProtocol::check_mode(mode) < 0 ||
	    text::TextModel::create(&vocabulary, opts.client) < 0 ||
	    runner.create(opts.packages) < 0 ||
	    head::OutputHead::create(&output, opts.head, NULL) < 0 || check_model() < 0)
		return -1;

	return output.place(opts.placement);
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
	if (chat)
		return conversation::tokenize(vocabulary, text, tokens);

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
	if (n == 1) {
		residuals.resize(1);
		if (runner.run(&*client, position, tokens[0], rows[0], &residuals[0]) < 0)
			return -1;
	} else if (runner.run_batch(&*client, position, tokens, rows, &residuals) < 0) {
		return -1;
	}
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
			    ffn::FfnProtocol::number(argv[i + 1], 2, block::max_batch_rows, &opts->batch) < 0)
				return SP_RAISE_INT(&ValueError, "--prefill-batch is 2 to 8");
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

		if (!strcmp(argv[i], "--hc-package"))
			value = &opts->packages.hc.emplace_back(nullptr);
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
	if (opts->placement.parse(opts->head_backend, opts->head_device, opts->head_memory_limit) < 0)
		return -1;

	return opts->run.check();
}

/** @brief Loads the packages, then generates. @return 0, or -1 with pending error and no output. */

static int client_run(const ClientOptions &opts, SplitEngine *engine)
{
	generation::Report report;
	int out;

	/* Before any library can print there. */

	out = block::claim_stdout();
	if (out < 0 || engine->create(opts) < 0)
		return -1;

	engine->connect(STDIN_FILENO, out);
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
		       "    [--chat] [--prefill-batch 2..8] [--worker-backend cpu|cuda]\n"
		       "    [--head-backend cpu|cuda [--head-device N] [--head-memory-limit MIB]] %s\n"
		       "--chat: the prompt file is a JSON conversation, for the chat template of the model\n"
		       "--worker-backend: the client stops if the worker runs on another one (default: cpu)\n"
		       "--head-backend cuda: the output projection runs on a local device (default: cpu)\n",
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
