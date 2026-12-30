/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Reference for the main blocks and for the PLE of block 1, captured in the llama.cpp graph, and
 * for the logits, given by libllama.
 */

#include <common/sp_core.h>
#include <common/sp_app.h>
#include <common/sp_fs.h>
#include <common/snr/ple_fixture.h>

#include <ggml.h>
#include <ggml-backend.h>
#include <llama.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <string>
#include <vector>

typedef std::vector<float> floats;

constexpr size_t hidden = 2048;
constexpr size_t streams = 4;
constexpr size_t residual_values = hidden * streams;
constexpr size_t max_rows = 8;
constexpr int max_threads = 8;

/* Only block 0's attention and MoE weights may be placed on CUDA. The
 * conservative 4 GiB budget includes weights and compute buffers; the extra
 * 2 GiB is left to the other users. This is a preflight, not a reservation.
 */

constexpr uint64_t cuda_budget = 4ULL * 1024 * 1024 * 1024;
constexpr uint64_t cuda_margin = 2ULL * 1024 * 1024 * 1024;

/* The main blocks of the reference model. */

constexpr size_t captured_blocks = 40;

/* The qwen4exp graph names the residual streams after block N l_last-N. */

static const char *const residual_prefix = "l_last-";
static const char *const first_residual = "l_last-0";

/* The two terms that build_ple() adds to these streams at the start of block 1. */

static const char *const gated_name = "ple_gated_value-1";
static const char *const conv_name = "ple_conv_out-1";

/** @brief Parsed options: the block-0 files, or the PLE files and optionally the next blocks. */

struct Options {
	const char *model = NULL;
	const char *input = NULL;
	const char *output = NULL;
	const char *ple_before = NULL;
	const char *ple_after = NULL;
	const char *blocks[captured_blocks] = {};
	const char *logits = NULL;
	int threads = 4;
	int cuda_block0 = -1;
};

/**
 * @brief What the evaluation callback saw of one tensor during one decode.
 *
 * The scheduler reports success even if the callback returns false, and the
 * callback runs inside libllama. It therefore only records a problem here.
 */

struct Capture {
	floats values;
	unsigned count = 0;
	const char *problem = NULL;
};

/** @brief The tensors to observe: block 0 always, the PLE in its mode, the others on request. */

struct Observer {
	Capture blocks[captured_blocks];
	Capture ple;
	bool with_block[captured_blocks] = {true};
	bool with_ple = false;
	ggml_backend_dev_t cuda_device = NULL;
	unsigned cuda_mm = 0;
	unsigned cuda_moe_mm = 0;
};

/** @brief Owns the libllama objects. */

class ReferenceModel
{
	llama_model *model = NULL;
	llama_context *context = NULL;
	llama_batch_ext *batch = NULL;
	Observer observer;

	int check_ple(void);
	int decode(int32_t index, const llama_pos *positions, size_t position, floats *residual);

public:
	/**
	 * @brief Maps the model and creates the original graph. CPU is the default.
	 * Call close() even on failure.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if this is not the expected model.
	 * @exception RuntimeError if libllama cannot load it.
	 */

	int create(const Options &opts);

	/** @brief Releases the libllama objects. */

	void close(void);

	/**
	 * @brief Decodes one embedding through the whole model and appends its capture.
	 *
	 * @param row       Input embedding, hidden values.
	 * @param position  Position in the sequence, from 0. The context keeps the state.
	 * @param residual  Receives residual_values more values, stream after stream.
	 * @return 0, or -1 with pending error.
	 * @exception RuntimeError if the decode or the capture is not complete.
	 */

	int run(const float *row, size_t position, floats *residual);

	/**
	 * @brief Decodes one token and appends the streams around the PLE module.
	 *
	 * Unlike an embedding, a token is stored in the cells that the n-gram hash reads.
	 *
	 * @param token     Token id.
	 * @param position  Position in the sequence, from 0. The context keeps the state.
	 * @param after     Receives residual_values more values: the output of the module.
	 * @param residual  One vector for each of the captured_blocks. Each receives
	 *                  residual_values more values: the streams after its block. Those of
	 *                  block 0 are the input of the module. A block that the options did not
	 *                  ask for is unchanged.
	 * @return 0, or -1 with pending error.
	 * @exception RuntimeError if the decode or a capture is not complete.
	 */

	int run_token(int32_t token, size_t position, floats *after, floats *residual);

	/** @brief Gives the number of logits of one token. */

	size_t vocabulary(void) const;

	/**
	 * @brief Appends the logits of the token that run_token() has just decoded.
	 *
	 * They come from the public API, not from the evaluation callback.
	 *
	 * @param position  Position of this token, for the error messages.
	 * @param logits    Receives vocabulary() more values.
	 * @return 0, or -1 with pending error.
	 * @exception RuntimeError if libllama has no logits, or one is not finite.
	 */

	int take_logits(size_t position, floats *logits);
};

/** @brief Gives the name of the residual streams after a block. */

static std::string residual_name(size_t block)
{
	return residual_prefix + std::to_string(block);
}

/**
 * @brief Reads the block in a text made of a prefix, its number and a suffix.
 * @return The block, or captured_blocks if the text is anything else.
 */

static size_t parse_block(const char *text, const char *prefix, const char *suffix)
{
	const size_t length = strlen(prefix);
	const char *digits = text + length;
	std::from_chars_result result;
	size_t block = 0;

	if (strncmp(text, prefix, length))
		return captured_blocks;

	/* A leading zero would give a block two names. */

	result = std::from_chars(digits, text + strlen(text), block);
	if (result.ec != std::errc() || strcmp(result.ptr, suffix) || block >= captured_blocks ||
	    (*digits == '0' && block))
		return captured_blocks;

	return block;
}

/** @brief Copies the captured tensor after checking its exact layout. */

static void capture_tensor(const ggml_tensor *tensor, Capture *capture,
			   ggml_backend_dev_t cuda_device)
{
	capture->count++;
	if (capture->count > 1) {
		capture->problem = "captured more than once in a decode";
		return;
	}

	if (tensor->type != GGML_TYPE_F32) {
		capture->problem = "not FP32";
		return;
	}
	if (tensor->ne[0] != static_cast<int64_t>(hidden) ||
	    tensor->ne[1] != static_cast<int64_t>(streams) ||
	    tensor->ne[2] != 1 || tensor->ne[3] != 1) {
		capture->problem = "unexpected shape";
		return;
	}
	if (!ggml_is_contiguous(tensor) || tensor->nb[0] != sizeof(float) ||
	    tensor->nb[1] != hidden * sizeof(float) ||
	    tensor->nb[2] != residual_values * sizeof(float) ||
	    ggml_nbytes(tensor) != residual_values * sizeof(float)) {
		capture->problem = "unexpected strides";
		return;
	}
	if (!tensor->buffer || (!ggml_backend_buffer_is_host(tensor->buffer) &&
	    (!cuda_device || ggml_backend_buft_get_device(
			ggml_backend_buffer_get_type(tensor->buffer)) != cuda_device))) {
		capture->problem = "not in expected host or selected CUDA memory";
		return;
	}

	capture->values.resize(residual_values);
	ggml_backend_tensor_get(tensor, capture->values.data(), 0, residual_values * sizeof(float));
	for (float value : capture->values) {
		if (!std::isfinite(value)) {
			capture->problem = "non-finite value";
			return;
		}
	}
}

/**
 * @brief Tells whether a tensor is the value returned by build_ple() for block 1.
 *
 * The graph gives it no name, so its operands identify it:
 * l_last-0 + (ple_gated_value-1 + ple_conv_out-1).
 */

static bool is_ple_output(const ggml_tensor *tensor)
{
	const ggml_tensor *sum;

	if (tensor->op != GGML_OP_ADD || strcmp(tensor->src[0]->name, first_residual))
		return false;
	sum = tensor->src[1];

	return sum->op == GGML_OP_ADD && !strcmp(sum->src[0]->name, gated_name) &&
	       !strcmp(sum->src[1]->name, conv_name);
}

/** @brief Gives the capture that a tensor belongs to, or NULL. */

static Capture *capture_target(const ggml_tensor *tensor, Observer *observer)
{
	const size_t block = parse_block(tensor->name, residual_prefix, "");

	if (block < captured_blocks && observer->with_block[block])
		return &observer->blocks[block];
	if (observer->with_ple && is_ple_output(tensor))
		return &observer->ple;

	return NULL;
}

/**
 * @brief Recognizes a product using one of the remote stages' block-0 weights.
 *
 * The original graph, not SNR, creates the operation. Match the tensor name
 * of the weight, not only a name of a derived output. HC remains on the CPU.
 */

static bool block0_product(const ggml_tensor *tensor)
{
	const ggml_tensor *weight = tensor->src[0];

	if (!weight || (tensor->op != GGML_OP_MUL_MAT && tensor->op != GGML_OP_MUL_MAT_ID))
		return false;

	return !strncmp(weight->name, "blk.0.attn_", 11) ||
	       !strncmp(weight->name, "blk.0.ssm_", 10) ||
	       !strncmp(weight->name, "blk.0.ffn_", 10);
}

/**
 * @brief Evaluation callback of the scheduler.
 *
 * With ask, it selects the tensor to observe. Without, the tensor has just been
 * computed and no later node has run, so its memory is not reused yet.
 *
 * @return With ask, whether to observe the tensor; otherwise true, to continue.
 */

static bool capture_callback(ggml_tensor *tensor, bool ask, void *data)
{
	Observer *observer = static_cast<Observer *>(data);
	Capture *capture = capture_target(tensor, observer);
	const bool product = observer->cuda_device && block0_product(tensor);

	if (ask)
		return capture != NULL || product;
	if (capture)
		capture_tensor(tensor, capture, observer->cuda_device);
	if (product && tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer) &&
	    ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer)) ==
		observer->cuda_device) {
		if (tensor->op == GGML_OP_MUL_MAT_ID)
			observer->cuda_moe_mm++;
		else
			observer->cuda_mm++;
	}

	return true;
}

/** @brief Checks that the EOS of the fixture is that of the model. @exception ValueError if not. */

int ReferenceModel::check_ple(void)
{
	char expected[16], value[32];

	snprintf(expected, sizeof(expected), "%d", static_cast<int>(snr::ple_fixture::eos));
	if (llama_model_meta_val_str(model, "qwen4exp.ple.eos_token_id", value, sizeof(value)) < 0 ||
	    strcmp(value, expected))
		return SP_RAISE_INT(&ValueError, "the PLE EOS token of the model is not that of the fixture");

	return 0;
}

/**
 * @brief Checks an explicit CUDA device before the reference allocates model buffers.
 *
 * Refuses host-backed or unknown devices and unified memory, as does the worker.
 * @return Device, or NULL with pending error.
 */

static ggml_backend_dev_t reference_cuda_device(int device)
{
	const char *unified = sp_env_get("GGML_CUDA_ENABLE_UNIFIED_MEMORY", "");
	const std::string name = "CUDA" + std::to_string(device);
	ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
	size_t available = 0, total = 0;

	if (unified && *unified && strcmp(unified, "0")) {
		sp_raise(&ValueError, "unset GGML_CUDA_ENABLE_UNIFIED_MEMORY for the reference");
		return NULL;
	}
	if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
		sp_raise(&RuntimeError, "no dedicated CUDA device %d for the reference", device);
		return NULL;
	}
	ggml_backend_dev_memory(dev, &available, &total);
	fprintf(stderr, "SNR reference CUDA device=%d free_bytes=%zu total_bytes=%zu "
		"budget_bytes=%llu margin_bytes=%llu\n", device, available, total,
		static_cast<unsigned long long>(cuda_budget),
		static_cast<unsigned long long>(cuda_margin));
	if (!total || available > total || available < cuda_budget + cuda_margin) {
		sp_raise(&MemoryError, "CUDA reference needs at least 6 GiB free");
		return NULL;
	}

	return dev;
}

int ReferenceModel::create(const Options &opts)
{
	llama_model_params model_params = llama_model_default_params();
	llama_context_params params = llama_context_default_params();
	static ggml_backend_dev_t devices[2] = {NULL, NULL};
	static llama_model_tensor_buft_override overrides[2] = {};
	char architecture[32];
	size_t i;

	/* An empty device list keeps a CUDA build of libllama on the CPU by default.
	 * In the opt-in mixed reference, only block 0's remote weights are overridden.
	 * Without extra CPU buffer types, the mapped weights remain as stored.
	 */

	if (opts.cuda_block0 >= 0) {
		observer.cuda_device = reference_cuda_device(opts.cuda_block0);
		if (!observer.cuda_device)
			return -1;
		devices[0] = observer.cuda_device;
		/* An anchored prefix never matches HC, other blocks or the head. */
		overrides[0] = {"^blk[.]0[.](attn_|ssm_|ffn_)",
				ggml_backend_dev_buffer_type(observer.cuda_device)};
		model_params.tensor_buft_overrides = overrides;
	}
	model_params.devices = devices;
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
	if (llama_model_n_embd(model) != static_cast<int32_t>(hidden) ||
	    llama_model_n_embd_inp(model) != static_cast<int32_t>(hidden) ||
	    llama_model_n_embd_out(model) != static_cast<int32_t>(residual_values))
		return SP_RAISE_INT(&ValueError, "the model needs %zu streams of %zu values", streams,
				    hidden);

	/* run() gives the four positions of this RoPE type. */

	if (llama_model_rope_type(model) != LLAMA_ROPE_TYPE_IMROPE)
		return SP_RAISE_INT(&ValueError, "unexpected RoPE type");

	observer.with_ple = opts.ple_before != NULL;
	for (i = 1; i < captured_blocks; i++)
		observer.with_block[i] = opts.blocks[i] != NULL;
	if (observer.with_ple && check_ple() < 0)
		return -1;

	/* libllama pads the context to 256 cells. */

	params.n_ctx = 256;
	params.n_batch = max_rows;
	params.n_ubatch = max_rows;
	params.n_seq_max = 1;
	params.n_rs_seq = 0;
	params.n_threads = opts.threads;
	params.n_threads_batch = opts.threads;
	params.cb_eval = capture_callback;
	params.cb_eval_user_data = &observer;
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

void ReferenceModel::close(void)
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

/** @brief Appends a complete capture. @exception RuntimeError if it is not one. */

static int take_capture(const Capture &capture, const char *name, size_t position, floats *values)
{
	if (capture.problem)
		return SP_RAISE_INT(&RuntimeError, "%s of input %zu: %s", name, position, capture.problem);
	if (capture.count != 1 || capture.values.size() != residual_values)
		return SP_RAISE_INT(&RuntimeError, "%s of input %zu was not computed", name, position);

	values->insert(values->end(), capture.values.begin(), capture.values.end());

	return 0;
}

/**
 * @brief Decodes the only entry of the batch and appends the streams after block 0.
 * @param index  Result of llama_batch_ext_add_embd() or llama_batch_ext_add_token().
 * @return 0, or -1 with pending error.
 * @exception RuntimeError if the entry is refused or the decode is not complete.
 */

int ReferenceModel::decode(int32_t index, const llama_pos *positions, size_t position,
			   floats *residual)
{
	int32_t status;

	observer.ple = {};
	observer.cuda_mm = 0;
	observer.cuda_moe_mm = 0;
	for (Capture &capture : observer.blocks)
		capture = {};

	if (index != 0 || !llama_batch_ext_set_pos(batch, index, positions) ||
	    !llama_batch_ext_set_output_logits(batch, index, true))
		return SP_RAISE_INT(&RuntimeError, "libllama refused input %zu", position);

	status = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
	if (status)
		return SP_RAISE_INT(&RuntimeError, "decode of input %zu failed with status %d",
				    position, static_cast<int>(status));

	/* Wait for the end of the graph: success covers all the blocks. */

	llama_synchronize(context);
	if (observer.cuda_device) {
		fprintf(stderr, "SNR reference position=%zu CUDA block0 mm=%u expert_mm=%u\n",
			position, observer.cuda_mm, observer.cuda_moe_mm);
		if (!observer.cuda_mm || !observer.cuda_moe_mm)
			return SP_RAISE_INT(&RuntimeError, "no observed CUDA ordinary and expert "
					    "products for this block-0 position");
	}

	return take_capture(observer.blocks[0], first_residual, position, residual);
}

int ReferenceModel::run(const float *row, size_t position, floats *residual)
{
	const llama_embd embedding = {row, 1, hidden};
	const llama_pos time = static_cast<llama_pos>(position);

	/* The positions libllama gives to a text token. Block 0 does not use them, but
	 * an embedding entry must have all four.
	 */

	const llama_pos positions[4] = {time, time, time, 0};

	llama_batch_ext_clear(batch);

	return decode(llama_batch_ext_add_embd(batch, 0, embedding), positions, position, residual);
}

int ReferenceModel::run_token(int32_t token, size_t position, floats *after, floats *residual)
{
	/* A token entry has a single position. */

	const llama_pos time = static_cast<llama_pos>(position);
	size_t i;

	llama_batch_ext_clear(batch);
	if (decode(llama_batch_ext_add_token(batch, 0, token), &time, position, &residual[0]) < 0)
		return -1;

	if (take_capture(observer.ple, "PLE output", position, after) < 0)
		return -1;

	for (i = 1; i < captured_blocks; i++)
		if (observer.with_block[i] &&
		    take_capture(observer.blocks[i], residual_name(i).c_str(), position,
				 &residual[i]) < 0)
			return -1;

	return 0;
}

size_t ReferenceModel::vocabulary(void) const
{
	return static_cast<size_t>(llama_vocab_n_tokens(llama_model_get_vocab(model)));
}

int ReferenceModel::take_logits(size_t position, floats *logits)
{
	/* The batch has a single entry, and decode() asked for its output. */

	const float *values = llama_get_logits_ith(context, 0);
	const size_t count = vocabulary();
	size_t i;

	if (!values || !count)
		return SP_RAISE_INT(&RuntimeError, "libllama has no logits for input %zu", position);
	for (i = 0; i < count; i++)
		if (!std::isfinite(values[i]))
			return SP_RAISE_INT(&RuntimeError, "non-finite logits for input %zu", position);

	logits->insert(logits->end(), values, values + count);

	return 0;
}

/**
 * @brief Reads all the native FP32 embeddings.
 * @return 0, or -1 with pending error.
 * @exception OSError if the file cannot be read.
 * @exception ValueError if it is not 1 to max_rows complete finite rows.
 */

static int load_rows(const char *path, floats *rows)
{
	const size_t row_bytes = hidden * sizeof(float);
	FILE *file;
	struct stat st;
	size_t got;

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open the input rows");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0 ||
	    static_cast<size_t>(st.st_size) % row_bytes ||
	    static_cast<size_t>(st.st_size) / row_bytes > max_rows) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "the input must be a file of 1 to %zu rows of %zu FP32",
				    max_rows, hidden);
	}

	rows->resize(static_cast<size_t>(st.st_size) / sizeof(float));
	got = fread(rows->data(), sizeof(float), rows->size(), file);
	fclose(file);
	if (got != rows->size())
		return SP_RAISE_INT(&OSError, "cannot read the input rows");

	for (float value : *rows)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite FP32 input");

	return 0;
}

/**
 * @brief Publishes the complete result as a new file of mode 0600.
 *
 * link() makes the name appear once the content is on disk, and refuses an
 * existing name, which rename() would replace.
 *
 * @return 0, or -1 with pending error; the final name is then not created.
 * @exception OSError if the output exists or cannot be written.
 */

static int save_rows(const char *path, const floats &rows)
{
	const char *dir = sp_path_dirname(path);
	char *temporary;
	int fd, rc;

	fd = sp_fs_mkstemp(".snr-reference-", NULL, *dir ? dir : ".", &temporary);
	if (fd < 0)
		return -1;

	rc = sp_fd_write_all(fd, rows.data(), rows.size() * sizeof(float));
	if (!rc)
		rc = sp_fd_fsync(fd);
	if (sp_fd_close(fd) < 0)
		rc = -1;
	if (!rc && link(temporary, path)) {
		sp_raise_errno(errno, path);
		rc = -1;
	}

	unlink(temporary);

	return rc;
}

/**
 * @brief Gives the block, from 1, of an option --blockN-f32, or 0 for another option.
 *
 * Block 0 has no such option: its file is --output-f32 or --ple-before-f32.
 */

static size_t block_option(const char *name)
{
	const size_t block = parse_block(name, "--block", "-f32");

	return block < captured_blocks ? block : 0;
}

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int parse_options(int argc, char **argv, Options *opts)
{
	const char *value;
	bool later = false;
	int i;

	for (i = 1; i < argc; i += 2) {
		if (i + 1 >= argc)
			return SP_RAISE_INT(&ValueError, "missing option value");
		value = argv[i + 1];

		if (!strcmp(argv[i], "--model")) {
			opts->model = value;
		} else if (!strcmp(argv[i], "--input-f32")) {
			opts->input = value;
		} else if (!strcmp(argv[i], "--output-f32")) {
			opts->output = value;
		} else if (!strcmp(argv[i], "--ple-before-f32")) {
			opts->ple_before = value;
		} else if (!strcmp(argv[i], "--ple-after-f32")) {
			opts->ple_after = value;
		} else if (block_option(argv[i])) {
			opts->blocks[block_option(argv[i])] = value;
			later = true;
		} else if (!strcmp(argv[i], "--logits-f32")) {
			opts->logits = value;
			later = true;
		} else if (!strcmp(argv[i], "--cuda-block0")) {
			int device = -1;
			const auto parsed = std::from_chars(value, value + strlen(value), device);

			if (opts->cuda_block0 >= 0 || parsed.ec != std::errc() || *parsed.ptr ||
			    device < 0 || device > 63)
				return SP_RAISE_INT(&ValueError, "--cuda-block0 requires one device 0..63");
			opts->cuda_block0 = device;
		} else if (!strcmp(argv[i], "--threads")) {
			if (strlen(value) != 1 || value[0] < '1' || value[0] > '0' + max_threads)
				return SP_RAISE_INT(&ValueError, "--threads must be 1 to %d", max_threads);
			opts->threads = value[0] - '0';
		} else {
			return SP_RAISE_INT(&ValueError, "invalid option");
		}
	}

	/*
	 * From block 1 on, the streams need real tokens, hence the PLE mode: an embedding
	 * would hash a placeholder.
	 */

	if (opts->ple_before || opts->ple_after || later) {
		if (opts->cuda_block0 >= 0)
			return SP_RAISE_INT(&ValueError, "CUDA reference is limited to block-0 embeddings");
		if (!opts->model || !opts->ple_before || !opts->ple_after || opts->input || opts->output)
			return SP_RAISE_INT(&ValueError, "the PLE mode needs --model, --ple-before-f32 and "
					    "--ple-after-f32, without the block-0 files");
		return 0;
	}
	if (!opts->model || !opts->input || !opts->output)
		return SP_RAISE_INT(&ValueError, "--model, --input-f32 and --output-f32 are required");

	return 0;
}

/** @brief Refuses an existing output early: link() is what prevents overwriting. */

static int check_output(const char *path)
{
	struct stat st;

	if (!lstat(path, &st) || errno != ENOENT)
		return SP_RAISE_INT(&OSError, "the output exists or its path is not usable");

	return 0;
}

/** @brief Runs every row in order, then publishes. @return 0, or -1 with pending error. */

static int run_reference(const Options &opts, ReferenceModel *reference)
{
	floats rows, residual;
	size_t i, count;

	if (check_output(opts.output) < 0 || load_rows(opts.input, &rows) < 0 ||
	    reference->create(opts) < 0)
		return -1;

	count = rows.size() / hidden;
	for (i = 0; i < count; i++)
		if (reference->run(rows.data() + i * hidden, i, &residual) < 0)
			return -1;

	if (residual.size() != count * residual_values)
		return SP_RAISE_INT(&RuntimeError, "incomplete capture");
	if (save_rows(opts.output, residual) < 0)
		return -1;

	fprintf(stderr, "SNR reference tensor=%s rows=%zu shape=%zux%zu threads=%d backend=%s "
		"llama=%s bytes=%zu\n", first_residual, count, hidden, streams, opts.threads,
		opts.cuda_block0 >= 0 ? "mixed-cuda-block0" : "cpu", llama_version(),
		residual.size() * sizeof(float));

	return 0;
}

/** @brief One file to publish. */

struct Output {
	const char *path;
	const floats *values;
};

/** @brief Publishes all the files, or none. @return 0, or -1 with pending error. */

static int save_all(const std::vector<Output> &outputs)
{
	size_t i;

	for (i = 0; i < outputs.size(); i++) {
		if (!save_rows(outputs[i].path, *outputs[i].values))
			continue;

		while (i--)
			unlink(outputs[i].path);

		return -1;
	}

	return 0;
}

/**
 * @brief Runs the fixture tokens in order, then publishes the streams around the PLE module.
 *
 * It also publishes the streams after the blocks that the options ask for, and the logits, from
 * the same decodes.
 *
 * @return 0, or -1 with pending error and no output.
 */

static int run_ple_reference(const Options &opts, ReferenceModel *reference)
{
	floats after, residual[captured_blocks], logits;
	std::vector<Output> outputs = {{opts.ple_before, &residual[0]}, {opts.ple_after, &after}};
	std::string names = "ple-1";
	size_t i, captures;

	for (i = 1; i < captured_blocks; i++) {
		if (!opts.blocks[i])
			continue;
		outputs.push_back({opts.blocks[i], &residual[i]});
		names += "," + residual_name(i);
	}
	captures = outputs.size();
	if (opts.logits)
		outputs.push_back({opts.logits, &logits});

	for (const Output &output : outputs)
		if (check_output(output.path) < 0)
			return -1;
	if (reference->create(opts) < 0)
		return -1;

	for (i = 0; i < snr::ple_fixture::count; i++) {
		if (reference->run_token(snr::ple_fixture::tokens[i], i, &after, residual) < 0)
			return -1;
		if (opts.logits && reference->take_logits(i, &logits) < 0)
			return -1;
	}

	if (save_all(outputs) < 0)
		return -1;

	fprintf(stderr, "SNR reference tensor=%s tokens=%zu shape=%zux%zu threads=%d backend=cpu "
		"llama=%s bytes=%zux%zu\n", names.c_str(), snr::ple_fixture::count, hidden, streams,
		opts.threads, llama_version(), captures, after.size() * sizeof(float));
	if (opts.logits)
		fprintf(stderr, "SNR reference logits tokens=%zu vocabulary=%zu bytes=%zu\n",
			snr::ple_fixture::count, reference->vocabulary(), logits.size() * sizeof(float));

	return 0;
}

/** @brief Writes the reference streams of block 0, or those around the PLE and after later blocks. */

SP_PROGRAM int main(int argc, char **argv)
{
	Options opts;
	ReferenceModel reference;
	int rc;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-block-reference --model FIRST_SHARD --input-f32 FILE --output-f32 FILE "
		       "[--threads 1..%d] [--cuda-block0 DEVICE]\n"
		       "snr-block-reference --model FIRST_SHARD --ple-before-f32 FILE "
		       "--ple-after-f32 FILE [--blockN-f32 FILE ...] [--logits-f32 FILE] "
		       "[--threads 1..%d]\n"
		       "N is a main block, 1 to %zu.\n",
		       max_threads, max_threads, captured_blocks - 1);
		return 0;
	}

	rc = parse_options(argc, argv, &opts);
	if (!rc) {
		llama_backend_init();
		rc = opts.ple_before ? run_ple_reference(opts, &reference) :
				       run_reference(opts, &reference);
		reference.close();
		llama_backend_free();
	}

	if (rc < 0)
		fprintf(stderr, "SNR reference: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
