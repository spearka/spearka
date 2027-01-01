/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Local vocabulary and token embedding of a client package. Nothing leaves the process. */

#ifndef SNR_TEXT_H
#define SNR_TEXT_H

#include <common/sp_core.h>

#include <ggml.h>
#include <gguf.h>
#include <llama.h>

#include <string>
#include <vector>

namespace snr::text {

constexpr int64_t hidden = 2048;
constexpr size_t max_bytes = 8 * 1024 * 1024;
constexpr int32_t max_tokens = 1048576;

/** @brief Tokenizer of the original library, and reader of single quantized embedding rows. */

class TextModel
{
	FILE *file;
	gguf_context *meta;
	ggml_context *descriptors;
	llama_model *model;
	ggml_tensor *embedding;
	uint64_t offset;
	size_t row_bytes;

	int bind(void);

public:
	/**
	 * @brief Opens a client package with a compatible tokenizer library.
	 * @param self  Zeroed object; call close() even on failure.
	 * @return 0 on success, or -1 with pending error.
	 * @exception ValueError if this is not a client package, or the library cannot read it.
	 * @exception OSError on file access failure.
	 */

	static int create(TextModel *self, const char *path);

	/** @brief Releases handles owned by the external libraries. */

	void close(void);

	/** @brief Gives the number of tokens, which is also that of the embedding rows. */

	int64_t vocabulary(void) const;

	/**
	 * @brief Reads a uint32 field that the package copies from the model.
	 * @param optional  Accept a missing field; the value is then unchanged.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the field is mistyped, or missing and not optional.
	 */

	int number(const char *key, bool optional, uint32_t *value) const;

	/**
	 * @brief Reads a string field that the package copies from the model.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the field is missing, mistyped or empty.
	 */

	int string(const char *key, std::string *value) const;

	/** @brief Gives the vocabulary of the original library. It lives until close(). */

	const llama_vocab *vocab(void) const;

	/**
	 * @brief Tokenizes a text.
	 * @param add_special    Add the BOS and EOS tokens that the model metadata ask for.
	 * @param parse_special  Read the text of a control token as this token.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if there are not 1 to max_bytes bytes, or 1 to max_tokens tokens.
	 */

	int tokenize(const std::string &text, bool add_special, bool parse_special,
		     std::vector<int32_t> *tokens) const;

	/**
	 * @brief Reads the FP32 embedding of a token.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the token is out of the vocabulary, or a value is not finite.
	 * @exception OSError on read failure.
	 */

	int embed(int32_t token, std::vector<float> *row) const;

	/** @brief Tells whether the model metadata say that a token ends the generation. */

	bool is_eog(int32_t token) const;

	/**
	 * @brief Appends a token piece, including the two tool-call delimiters but no other control tokens.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if the token is out of the vocabulary.
	 */

	int piece(int32_t token, std::string *text) const;
};

}

#endif
