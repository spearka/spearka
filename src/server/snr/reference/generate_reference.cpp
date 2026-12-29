/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Reference for the greedy generation: the original model, tokenizer and logits of libllama. It
 * shares with the SNR client only the generation loop, its options and its file formats.
 */

#include <common/snr/ffn.h>
#include <common/snr/generation.h>
#include <common/sp_app.h>
#include <common/sp_core.h>

#include <ggml-backend.h>
#include <llama.h>

#include <algorithm>
#include <string>
#include <vector>

namespace generation = snr::generation;

/* As snr-block-reference, whose streams and logits were compared. */

constexpr unsigned max_threads = 8;
constexpr unsigned default_threads = 2;
constexpr uint32_t batch_tokens = 8;

/* libllama pads a smaller context to this size. */

constexpr unsigned min_cells = 256;

/** @brief Parsed options. */

struct ReferenceOptions {
	generation::Options run;
	const char *model = NULL;
	unsigned threads = 0;
};

/** @brief The complete model in libllama, on the CPU, without any callback in its graph. */

class LlamaEngine final : public generation::Engine
{
	llama_model *model = NULL;
	llama_context *context = NULL;
	llama_batch_ext *batch = NULL;

	const llama_vocab *vocabulary(void) const;

public:
	/**
	 * @brief Maps the model and creates a context. Call close() even on failure.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if this is not a qwen4exp model.
	 * @exception RuntimeError if libllama cannot load it.
	 */

	int create(const ReferenceOptions &opts);

	/** @brief Releases the libllama objects. */

	void close(void);

	int tokenize(const std::string &text, bool parse_special, std::vector<int32_t> *tokens) override;
	int begin(void) override;
	int step(int32_t token, uint32_t position, std::vector<float> *logits) override;
	int end(void) override;
	bool is_eog(int32_t token) const override;
	int piece(int32_t token, std::string *text) const override;
};

const llama_vocab *LlamaEngine::vocabulary(void) const
{
	return llama_model_get_vocab(model);
}

int LlamaEngine::create(const ReferenceOptions &opts)
{
	static ggml_backend_dev_t no_device[1] = {NULL};
	llama_model_params model_params = llama_model_default_params();
	llama_context_params params = llama_context_default_params();
	char architecture[32];

	/*
	 * An empty device list also keeps a CUDA build of libllama on the CPU. Without
	 * the extra buffer types, the mapped weights are used as stored, not repacked.
	 */

	model_params.devices = no_device;
	model_params.n_gpu_layers = 0;
	model_params.load_mode = LLAMA_LOAD_MODE_MMAP;
	model_params.lazy_mode = LLAMA_LAZY_MODE_ON;
	model_params.use_extra_bufts = false;

	model = llama_model_load_from_file(opts.model, model_params);
	if (!model)
		return SP_RAISE_INT(&RuntimeError, "libllama cannot load the model: give the first shard");
	if (llama_model_meta_val_str(model, "general.architecture", architecture,
				     sizeof(architecture)) < 0 ||
	    strcmp(architecture, "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "the model architecture is not qwen4exp");

	params.n_ctx = std::max(opts.run.context, min_cells);
	params.n_batch = batch_tokens;
	params.n_ubatch = batch_tokens;
	params.n_seq_max = 1;
	params.n_rs_seq = 0;
	params.n_threads = static_cast<int32_t>(opts.threads);
	params.n_threads_batch = static_cast<int32_t>(opts.threads);
	params.embeddings = false;
	params.offload_kqv = false;
	params.op_offload = false;

	context = llama_init_from_model(model, params);
	if (!context)
		return SP_RAISE_INT(&RuntimeError, "libllama cannot create the context");
	batch = llama_batch_ext_init(context);
	if (!batch)
		return SP_RAISE_INT(&RuntimeError, "libllama cannot create the batch");

	return 0;
}

void LlamaEngine::close(void)
{
	if (batch)
		llama_batch_ext_free(batch);
	if (context)
		llama_free(context);
	if (model)
		llama_model_free(model);

	batch = NULL;
	context = NULL;
	model = NULL;
}

int LlamaEngine::tokenize(const std::string &text, bool parse_special,
			  std::vector<int32_t> *tokens)
{
	const int32_t length = static_cast<int32_t>(text.size());
	int32_t count;

	/* The first call only counts, as a negative number. The model metadata decide of BOS and EOS. */

	count = -llama_tokenize(vocabulary(), text.data(), length, NULL, 0, true, parse_special);
	if (count <= 0)
		return SP_RAISE_INT(&ValueError, "the prompt has no token");
	tokens->resize(static_cast<size_t>(count));
	if (llama_tokenize(vocabulary(), text.data(), length, tokens->data(), count, true,
			   parse_special) != count)
		return SP_RAISE_INT(&RuntimeError, "libllama gave another number of tokens");

	return 0;
}

int LlamaEngine::begin(void)
{
	return 0;
}

int LlamaEngine::step(int32_t token, uint32_t position, std::vector<float> *logits)
{
	const llama_pos time = static_cast<llama_pos>(position);
	const float *values;
	int32_t index, status;

	/* One token per decode, prompt included, as the split client does. */

	llama_batch_ext_clear(batch);
	index = llama_batch_ext_add_token(batch, 0, token);
	if (index != 0 || !llama_batch_ext_set_pos(batch, index, &time) ||
	    !llama_batch_ext_set_output_logits(batch, index, true))
		return SP_RAISE_INT(&RuntimeError, "libllama refused position %u", position);

	/* What the deprecated llama_decode() does, for this kind of batch. */

	status = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
	if (status)
		return SP_RAISE_INT(&RuntimeError, "decode at position %u failed with status %d", position,
				    static_cast<int>(status));

	values = llama_get_logits_ith(context, 0);
	if (!values)
		return SP_RAISE_INT(&RuntimeError, "libllama has no logits at position %u", position);
	logits->assign(values, values + llama_vocab_n_tokens(vocabulary()));

	return 0;
}

int LlamaEngine::end(void)
{
	return 0;
}

bool LlamaEngine::is_eog(int32_t token) const
{
	return llama_vocab_is_eog(vocabulary(), token);
}

int LlamaEngine::piece(int32_t token, std::string *text) const
{
	std::string bytes(64, '\0');
	int32_t size;

	size = llama_token_to_piece(vocabulary(), token, bytes.data(),
				    static_cast<int32_t>(bytes.size()), 0, false);
	if (size < 0) {
		bytes.resize(static_cast<size_t>(-size));
		size = llama_token_to_piece(vocabulary(), token, bytes.data(),
					    static_cast<int32_t>(bytes.size()), 0, false);
	}
	if (size < 0)
		return SP_RAISE_INT(&RuntimeError, "libllama cannot render a token");

	text->append(bytes, 0, static_cast<size_t>(size));

	return 0;
}

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int parse_options(int argc, char **argv, ReferenceOptions *opts)
{
	int i = 1, used;

	while (i < argc) {
		used = opts->run.parse(argc, argv, i);
		if (used < 0)
			return -1;
		if (used) {
			i += used;
			continue;
		}

		if (i + 1 >= argc)
			return SP_RAISE_INT(&ValueError, "invalid option, or missing value");
		if (!strcmp(argv[i], "--model") && !opts->model) {
			opts->model = argv[i + 1];
		} else if (!strcmp(argv[i], "--threads") && !opts->threads) {
			if (snr::ffn::FfnProtocol::number(argv[i + 1], 1, max_threads, &opts->threads) < 0)
				return -1;
		} else {
			return SP_RAISE_INT(&ValueError, "invalid or repeated option");
		}
		i += 2;
	}
	if (!opts->model)
		return SP_RAISE_INT(&ValueError, "--model is required");
	if (!opts->threads)
		opts->threads = default_threads;

	return opts->run.check();
}

/** @brief Generates with the original model, from a local synthetic prompt. */

SP_PROGRAM int main(int argc, char **argv)
{
	ReferenceOptions opts;
	LlamaEngine engine;
	generation::Report report;
	int rc;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-generate-reference --model FIRST_SHARD [--threads 1..%u]\n    %s\n",
		       max_threads, generation::usage);
		return 0;
	}

	rc = parse_options(argc, argv, &opts);
	if (!rc) {
		llama_backend_init();
		rc = engine.create(opts);
		if (!rc)
			rc = generation::generate(opts.run, &engine, &report);
		engine.close();
		llama_backend_free();
	}

	if (rc < 0) {
		fprintf(stderr, "SNR reference: %s\n", sp_err_format());
		return 1;
	}

	report.print("SNR reference");
	fprintf(stderr, "SNR reference threads=%u backend=cpu llama=%s\n", opts.threads,
		llama_version());

	return 0;
}
