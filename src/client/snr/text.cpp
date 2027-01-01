/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Local vocabulary and embedding lookup, with the tokenizer of the qwen4exp llama.cpp tree. */

#include <client/snr/text.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <cmath>

namespace snr::text {

int TextModel::number(const char *key, bool optional, uint32_t *value) const
{
	const int64_t field = gguf_find_key(meta, key);

	if (field < 0 && optional)
		return 0;
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT32)
		return SP_RAISE_INT(&ValueError, "missing or mistyped client metadata: %s", key);

	*value = gguf_get_val_u32(meta, field);

	return 0;
}

int TextModel::string(const char *key, std::string *value) const
{
	const int64_t field = gguf_find_key(meta, key);

	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_STRING)
		return SP_RAISE_INT(&ValueError, "missing or mistyped client metadata: %s", key);

	*value = gguf_get_val_str(meta, field);
	if (value->empty())
		return SP_RAISE_INT(&ValueError, "empty client metadata: %s", key);

	return 0;
}

const llama_vocab *TextModel::vocab(void) const
{
	return llama_model_get_vocab(model);
}

/** @brief Finds the embedding rows in the file. @exception ValueError if they are invalid. */

int TextModel::bind(void)
{
	const int64_t tensor = gguf_find_tensor(meta, "token_embd.weight");
	struct stat st;
	uint64_t size, start, relative, bytes;

	embedding = ggml_get_tensor(descriptors, "token_embd.weight");
	if (tensor < 0 || !embedding || ggml_n_dims(embedding) != 2 ||
	    embedding->type != GGML_TYPE_Q8_0 || embedding->ne[0] != hidden ||
	    embedding->ne[1] > INT32_MAX)
		return SP_RAISE_INT(&ValueError, "invalid token embedding");
	if (fstat(fileno(file), &st))
		return SP_RAISE_INT(&OSError, "cannot examine the client model");

	size = static_cast<uint64_t>(st.st_size);
	start = gguf_get_data_offset(meta);
	relative = gguf_get_tensor_offset(meta, tensor);
	bytes = ggml_nbytes(embedding);
	if (start > size || relative > size - start || bytes > size - start - relative ||
	    bytes != gguf_get_tensor_size(meta, tensor))
		return SP_RAISE_INT(&ValueError, "truncated token embedding");

	offset = start + relative;
	row_bytes = ggml_row_size(GGML_TYPE_Q8_0, hidden);

	return 0;
}

int TextModel::create(TextModel *self, const char *path)
{
	const gguf_init_params params = {true, &self->descriptors};
	llama_model_params model_params;
	struct stat st;
	int64_t field;
	uint32_t version = 0;

	self->file = fopen(path, "rb");
	if (!self->file || fstat(fileno(self->file), &st) || !S_ISREG(st.st_mode))
		return SP_RAISE_INT(&OSError, "cannot open client model");

	self->meta = gguf_init_from_file_ptr(self->file, params);
	if (!self->meta || !self->descriptors || gguf_get_version(self->meta) != 3 ||
	    gguf_get_n_tensors(self->meta) != 1)
		return SP_RAISE_INT(&ValueError, "invalid client-only GGUF");

	if (self->number("snr.client_package.version", false, &version) < 0)
		return -1;
	if (version != 1)
		return SP_RAISE_INT(&ValueError, "not an SNR client model");

	field = gguf_find_key(self->meta, "general.architecture");
	if (field < 0 || gguf_get_kv_type(self->meta, field) != GGUF_TYPE_STRING ||
	    strcmp(gguf_get_val_str(self->meta, field), "qwen4exp"))
		return SP_RAISE_INT(&ValueError, "unexpected tokenizer architecture");

	if (self->bind() < 0)
		return -1;

	/*
	 * The tokenizer library is a temporary client-side dependency only.
	 * Do not substitute another architecture if this version cannot read it.
	 */

	model_params = llama_model_default_params();
	model_params.vocab_only = true;
	model_params.n_gpu_layers = 0;
	self->model = llama_model_load_from_file(path, model_params);
	if (!self->model || llama_vocab_n_tokens(llama_model_get_vocab(self->model)) !=
				    self->vocabulary())
		return SP_RAISE_INT(&ValueError, "incompatible tokenizer: use the exact Qwen4 build");

	return 0;
}

void TextModel::close(void)
{
	if (model)
		llama_model_free(model);
	if (meta)
		gguf_free(meta);
	if (descriptors)
		ggml_free(descriptors);
	if (file)
		fclose(file);

	*this = {};
}

int64_t TextModel::vocabulary(void) const
{
	return embedding->ne[1];
}

int TextModel::tokenize(const std::string &text, bool add_special, bool parse_special,
			std::vector<int32_t> *tokens) const
{
	const llama_vocab *vocab = llama_model_get_vocab(model);
	const int32_t length = static_cast<int32_t>(text.size());
	int32_t count;

	if (text.empty() || text.size() > max_bytes)
		return SP_RAISE_INT(&ValueError, "invalid local text length");

	count = llama_tokenize(vocab, text.data(), length, NULL, 0, add_special, parse_special);
	if (count >= 0)
		return SP_RAISE_INT(&ValueError, "invalid tokenizer count");
	if (count < -max_tokens)
		return SP_RAISE_INT(&ValueError, "local prompt has %lld tokens; tokenizer limit is %d",
				    -static_cast<long long>(count), max_tokens);

	tokens->resize(static_cast<size_t>(-count));
	if (llama_tokenize(vocab, text.data(), length, tokens->data(), -count, add_special,
			   parse_special) != -count)
		return SP_RAISE_INT(&ValueError, "tokenizer returned inconsistent count");

	return 0;
}

int TextModel::embed(int32_t token, std::vector<float> *row) const
{
	const ggml_type_traits *traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
	std::vector<uint8_t> encoded(row_bytes);
	size_t got = 0;
	ssize_t n;

	if (!traits || !traits->to_float)
		return SP_RAISE_INT(&RuntimeError, "missing Q8_0 dequantization kernel");
	if (token < 0 || token >= vocabulary())
		return SP_RAISE_INT(&ValueError, "token out of vocabulary");

	while (got < row_bytes) {
		n = pread(fileno(file), encoded.data() + got, row_bytes - got,
			  static_cast<off_t>(offset + static_cast<uint64_t>(token) * row_bytes + got));
		if (n < 0 && errno == EINTR)
			continue;
		if (n <= 0)
			return SP_RAISE_INT(&OSError, "cannot read embedding row");

		got += static_cast<size_t>(n);
	}

	row->resize(static_cast<size_t>(hidden));
	traits->to_float(encoded.data(), row->data(), hidden);
	for (float value : *row)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite embedding");

	return 0;
}

bool TextModel::is_eog(int32_t token) const
{
	return llama_vocab_is_eog(llama_model_get_vocab(model), token);
}

int TextModel::piece(int32_t token, std::string *text) const
{
	const llama_vocab *vocab = llama_model_get_vocab(model);
	std::string bytes(64, '\0');
	int32_t size;

	if (token < 0 || token >= vocabulary())
		return SP_RAISE_INT(&ValueError, "token out of vocabulary");

	/*
	 * Qwen marks the XML call delimiters as control tokens. Preserve only
	 * these two: the harness must see the complete, strictly parsed call.
	 * Other control tokens (role delimiters, for example) stay hidden.
	 */
	const char *name = llama_vocab_get_text(vocab, token);
	const bool tool_marker = name && (!strcmp(name, "<tool_call>") ||
					  !strcmp(name, "</tool_call>"));

	/* A negative result is the size that the buffer needs. */

	size = llama_token_to_piece(vocab, token, bytes.data(), static_cast<int32_t>(bytes.size()), 0,
				    tool_marker);
	if (size < 0) {
		bytes.resize(static_cast<size_t>(-size));
		size = llama_token_to_piece(vocab, token, bytes.data(),
					    static_cast<int32_t>(bytes.size()), 0, tool_marker);
	}
	if (size < 0)
		return SP_RAISE_INT(&ValueError, "the tokenizer cannot render a token");

	text->append(bytes, 0, static_cast<size_t>(size));

	return 0;
}

}
