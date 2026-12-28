/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Reference for block 0: runs the llama.cpp graph of the whole model and captures l_last-0. */

#include <common/sp_core.h>
#include <common/sp_app.h>
#include <common/sp_fs.h>

#include <ggml.h>
#include <ggml-backend.h>
#include <llama.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>
#include <vector>

typedef std::vector<float> floats;

constexpr size_t hidden = 2048;
constexpr size_t streams = 4;
constexpr size_t residual_values = hidden * streams;
constexpr size_t max_rows = 8;
constexpr int max_threads = 8;

/* Name given by the qwen4exp graph to the residual streams after block 0. */

static const char *const captured_name = "l_last-0";

/** @brief Parsed options. */

struct Options {
	const char *model = NULL;
	const char *input = NULL;
	const char *output = NULL;
	int threads = 4;
};

/**
 * @brief What the evaluation callback saw during one decode.
 *
 * The scheduler reports success even if the callback returns false, and the
 * callback runs inside libllama. It therefore only records a problem here.
 */

struct Capture {
	floats values;
	unsigned count = 0;
	const char *problem = NULL;
};

/** @brief Owns the libllama objects. */

class ReferenceModel
{
	llama_model *model = NULL;
	llama_context *context = NULL;
	llama_batch_ext *batch = NULL;
	Capture capture;

public:
	/**
	 * @brief Maps the model and creates a CPU context. Call close() even on failure.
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
};

/** @brief Copies the captured tensor after checking its exact layout. */

static void capture_tensor(const ggml_tensor *tensor, Capture *capture)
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
	if (!tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer)) {
		capture->problem = "not in host memory";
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
 * @brief Evaluation callback of the scheduler.
 *
 * With ask, it selects the tensor to observe. Without, the tensor has just been
 * computed and no later node has run, so its memory is not reused yet.
 *
 * @return With ask, whether to observe the tensor; otherwise true, to continue.
 */

static bool capture_callback(ggml_tensor *tensor, bool ask, void *data)
{
	const bool wanted = !strcmp(tensor->name, captured_name);

	if (ask)
		return wanted;
	if (wanted)
		capture_tensor(tensor, static_cast<Capture *>(data));

	return true;
}

int ReferenceModel::create(const Options &opts)
{
	llama_model_params model_params = llama_model_default_params();
	llama_context_params params = llama_context_default_params();
	static ggml_backend_dev_t no_device[1] = {NULL};
	char architecture[32];

	/* An empty device list also keeps a CUDA build of libllama on the CPU. Without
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
	if (llama_model_n_embd(model) != static_cast<int32_t>(hidden) ||
	    llama_model_n_embd_inp(model) != static_cast<int32_t>(hidden) ||
	    llama_model_n_embd_out(model) != static_cast<int32_t>(residual_values))
		return SP_RAISE_INT(&ValueError, "the model needs %zu streams of %zu values", streams,
				    hidden);

	/* run() gives the four positions of this RoPE type. */

	if (llama_model_rope_type(model) != LLAMA_ROPE_TYPE_IMROPE)
		return SP_RAISE_INT(&ValueError, "unexpected RoPE type");

	/* libllama pads the context to 256 cells. */

	params.n_ctx = 256;
	params.n_batch = max_rows;
	params.n_ubatch = max_rows;
	params.n_seq_max = 1;
	params.n_rs_seq = 0;
	params.n_threads = opts.threads;
	params.n_threads_batch = opts.threads;
	params.cb_eval = capture_callback;
	params.cb_eval_user_data = &capture;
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

int ReferenceModel::run(const float *row, size_t position, floats *residual)
{
	const llama_embd embedding = {row, 1, hidden};
	const llama_pos time = static_cast<llama_pos>(position);
	int32_t index, status;

	/* The positions libllama gives to a text token. Block 0 does not use them, but
	 * an embedding entry must have all four.
	 */

	const llama_pos positions[4] = {time, time, time, 0};

	capture.values.clear();
	capture.count = 0;
	capture.problem = NULL;

	llama_batch_ext_clear(batch);
	index = llama_batch_ext_add_embd(batch, 0, embedding);
	if (index != 0 || !llama_batch_ext_set_pos(batch, index, positions) ||
	    !llama_batch_ext_set_output_logits(batch, index, true))
		return SP_RAISE_INT(&RuntimeError, "libllama refused embedding %zu", position);

	status = llama_process(context, LLAMA_PROCESS_TYPE_DECODE, batch);
	if (status)
		return SP_RAISE_INT(&RuntimeError, "decode of embedding %zu failed with status %d",
				    position, static_cast<int>(status));

	/* Wait for the end of the graph: success covers all the blocks. */

	llama_synchronize(context);

	if (capture.problem)
		return SP_RAISE_INT(&RuntimeError, "%s of embedding %zu: %s", captured_name, position,
				    capture.problem);
	if (capture.count != 1 || capture.values.size() != residual_values)
		return SP_RAISE_INT(&RuntimeError, "%s of embedding %zu was not computed",
				    captured_name, position);

	residual->insert(residual->end(), capture.values.begin(), capture.values.end());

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

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int parse_options(int argc, char **argv, Options *opts)
{
	const char *value;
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
		} else if (!strcmp(argv[i], "--threads")) {
			if (strlen(value) != 1 || value[0] < '1' || value[0] > '0' + max_threads)
				return SP_RAISE_INT(&ValueError, "--threads must be 1 to %d", max_threads);
			opts->threads = value[0] - '0';
		} else {
			return SP_RAISE_INT(&ValueError, "invalid option");
		}
	}
	if (!opts->model || !opts->input || !opts->output)
		return SP_RAISE_INT(&ValueError, "--model, --input-f32 and --output-f32 are required");

	return 0;
}

/** @brief Runs every row in order, then publishes. @return 0, or -1 with pending error. */

static int run_reference(const Options &opts, ReferenceModel *reference)
{
	floats rows, residual;
	struct stat st;
	size_t i, count;

	/* Early refusal only: link() is what prevents overwriting. */

	if (!lstat(opts.output, &st) || errno != ENOENT)
		return SP_RAISE_INT(&OSError, "the output exists or its path is not usable");
	if (load_rows(opts.input, &rows) < 0 || reference->create(opts) < 0)
		return -1;

	count = rows.size() / hidden;
	for (i = 0; i < count; i++)
		if (reference->run(rows.data() + i * hidden, i, &residual) < 0)
			return -1;

	if (residual.size() != count * residual_values)
		return SP_RAISE_INT(&RuntimeError, "incomplete capture");
	if (save_rows(opts.output, residual) < 0)
		return -1;

	fprintf(stderr, "SNR reference tensor=%s rows=%zu shape=%zux%zu threads=%d backend=cpu "
		"llama=%s bytes=%zu\n", captured_name, count, hidden, streams, opts.threads,
		llama_version(), residual.size() * sizeof(float));

	return 0;
}

/** @brief Writes the reference residual streams of block 0. */

SP_PROGRAM int main(int argc, char **argv)
{
	Options opts;
	ReferenceModel reference;
	int rc;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-block-reference --model FIRST_SHARD --input-f32 FILE --output-f32 FILE "
		       "[--threads 1..%d]\n", max_threads);
		return 0;
	}

	rc = parse_options(argc, argv, &opts);
	if (!rc) {
		llama_backend_init();
		rc = run_reference(opts, &reference);
		reference.close();
		llama_backend_free();
	}

	if (rc < 0)
		fprintf(stderr, "SNR reference: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
