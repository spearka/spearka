/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Local Qwen vocabulary and embedding lookup. Text and token ids stay in this process. */

#include <common/sp_core.h>
#include <common/sp_app.h>

#include <ggml.h>
#include <gguf.h>
#include <llama.h>

#include <unistd.h>
#include <sys/stat.h>
#include <cmath>
#include <vector>
#include <cerrno>

/** @brief Local-only tokenizer and quantized embedding row reader. */

class TokenModel
{
	FILE *file;
	gguf_context *meta;
	ggml_context *metadata;
	llama_model *model;
	ggml_tensor *embedding;
	uint64_t offset;
	size_t row_bytes;

public:
	/**
	 * @brief Opens the exact client package using a compatible tokenizer library.
	 * @return 0 on success or -1 with pending error.
	 * @exception ValueError if package identity or vocabulary differs.
	 * @exception OSError on file access failure.
	 */

	static int create(TokenModel *self, const char *path);

	/** @brief Releases handles owned by the external libraries. */

	void close(void);

	/**
	 * @brief Tokenizes locally and resolves the corresponding embedding rows.
	 * @return 0 on success, -1 with pending error.
	 * @exception ValueError if text, token or embedding is invalid.
	 * @exception OSError on read or write failure.
	 */

	int encode(const char *text, size_t length);
};

/** @brief Loads only the tokenizer metadata plus the embedding descriptor. */

int TokenModel::create(TokenModel *self, const char *path)
{
	gguf_init_params params;
	llama_model_params model_params;
	int64_t field, tensor;
	struct stat st;
	uint64_t bytes, start, offset;

	self->file = fopen(path, "rb");
	if (!self->file || fstat(fileno(self->file), &st) || !S_ISREG(st.st_mode) || st.st_size < 0)
		return SP_RAISE_INT(&OSError, "cannot open client model");

	params = {true, &self->metadata};
	self->meta = gguf_init_from_file_ptr(self->file, params);
	if (!self->meta || gguf_get_version(self->meta) != 3 ||
	    gguf_get_n_tensors(self->meta) != 1 || !self->metadata)
		return SP_RAISE_INT(&ValueError, "invalid client-only GGUF");

	field = gguf_find_key(self->meta, "snr.client_package.version");
	if (field < 0 || gguf_get_kv_type(self->meta, field) != GGUF_TYPE_UINT32 ||
	    gguf_get_val_u32(self->meta, field) != 1)
		return SP_RAISE_INT(&ValueError, "not an SNR client model");

	field = gguf_find_key(self->meta, "general.architecture");
	if (field < 0 || gguf_get_kv_type(self->meta, field) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(self->meta, field), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "unexpected tokenizer architecture");

	tensor = gguf_find_tensor(self->meta, "token_embd.weight");
	self->embedding = ggml_get_tensor(self->metadata, "token_embd.weight");
	if (tensor < 0 || !self->embedding || ggml_n_dims(self->embedding) != 2 ||
	    self->embedding->type != GGML_TYPE_Q8_0 || self->embedding->ne[0] != 2048 ||
	    self->embedding->ne[1] != 248320)
		return SP_RAISE_INT(&ValueError, "invalid token embedding");

	start = gguf_get_data_offset(self->meta);
	offset = gguf_get_tensor_offset(self->meta, tensor);
	bytes = ggml_nbytes(self->embedding);
	if (start > static_cast<uint64_t>(st.st_size) ||
	    offset > static_cast<uint64_t>(st.st_size) - start ||
	    bytes > static_cast<uint64_t>(st.st_size) - start - offset ||
	    bytes != gguf_get_tensor_size(self->meta, tensor))
		return SP_RAISE_INT(&ValueError, "truncated token embedding");

	self->offset = start + offset;
	self->row_bytes = ggml_row_size(GGML_TYPE_Q8_0, 2048);

	/* The tokenizer library is a temporary client-side dependency only.
	 * Do not substitute another architecture if this version cannot read it.
	 */

	model_params = llama_model_default_params();
	model_params.vocab_only = true;
	model_params.n_gpu_layers = 0;
	self->model = llama_model_load_from_file(path, model_params);
	if (!self->model || llama_vocab_n_tokens(llama_model_get_vocab(self->model)) != 248320)
		return SP_RAISE_INT(&ValueError, "incompatible tokenizer: use the exact Qwen4 build");

	return 0;
}

/** @brief Releases the vocabulary and metadata, not the process-wide collector. */

void TokenModel::close(void)
{
	if (model)
		llama_model_free(model);
	if (meta)
		gguf_free(meta);
	if (metadata)
		ggml_free(metadata);
	if (file)
		fclose(file);
}

/** @brief Outputs local FP32 embedding rows in token order without exporting token ids. */

int TokenModel::encode(const char *text, size_t length)
{
	const llama_vocab *vocab;
	const ggml_type_traits *traits;
	int32_t count, token;
	size_t i, j, got;
	ssize_t n;
	std::vector<llama_token> tokens;
	std::vector<uint8_t> row(row_bytes);
	float values[2048];

	if (!length || length > 65536)
		return SP_RAISE_INT(&ValueError, "invalid local text length");

	vocab = llama_model_get_vocab(model);
	count = llama_tokenize(vocab, text, static_cast<int32_t>(length), NULL, 0, false, false);
	if (count >= 0 || count < -4096)
		return SP_RAISE_INT(&ValueError, "token count outside PoC bound");

	tokens.resize(static_cast<size_t>(-count));
	count = llama_tokenize(vocab, text, static_cast<int32_t>(length), tokens.data(),
			       static_cast<int32_t>(tokens.size()), false, false);
	if (count <= 0 || static_cast<size_t>(count) != tokens.size())
		return SP_RAISE_INT(&ValueError, "tokenizer returned inconsistent count");

	traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
	if (!traits || !traits->to_float)
		return SP_RAISE_INT(&RuntimeError, "missing Q8_0 dequantization kernel");

	for (j = 0; j < tokens.size(); j++) {
		token = tokens[j];
		if (token < 0 || token >= 248320)
			return SP_RAISE_INT(&ValueError, "token out of vocabulary");

		got = 0;
		while (got < row_bytes) {
			n = pread(fileno(file), row.data() + got, row_bytes - got,
				  static_cast<off_t>(offset + token * row_bytes + got));
			if (n < 0 && errno == EINTR)
				continue;
			if (n <= 0)
				return SP_RAISE_INT(&OSError, "cannot read embedding row");

			got += static_cast<size_t>(n);
		}

		traits->to_float(row.data(), values, 2048);
		for (i = 0; i < 2048; i++)
			if (!std::isfinite(values[i]))
				return SP_RAISE_INT(&ValueError, "non-finite embedding");

		if (fwrite(values, sizeof(float), 2048, stdout) != 2048)
			return SP_RAISE_INT(&OSError, "cannot write local embedding");
	}
	fprintf(stderr, "SNR local tokens=%d embedding_width=2048\n", count);

	return 0;
}

/** @brief Reads local text from stdin; stdout contains only native FP32 rows. */

SP_PROGRAM int main(int argc, char **argv)
{
	TokenModel model = {};
	char text[65537];
	size_t length;
	int rc = -1;

	sp_init();
	if (argc != 2) {
		fprintf(stderr, "usage: snr-token-client CLIENT_GGUF < local_text > local_embeddings\n");
		return 1;
	}

	length = fread(text, 1, sizeof(text), stdin);
	if (ferror(stdin) || length > 65536)
		sp_raise(&ValueError, "cannot read bounded local text");
	else if (!TokenModel::create(&model, argv[1]))
		rc = model.encode(text, length);

	model.close();
	if (rc < 0)
		fprintf(stderr, "SNR: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
