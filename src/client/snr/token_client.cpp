/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Local Qwen vocabulary and embedding lookup. Text and token ids stay in this process. */

#include <common/sp_core.h>
#include <common/sp_app.h>
#include <client/snr/text.h>

#include <string>
#include <vector>

using snr::text::TextModel;

/* The vocabulary of the reference model. */

constexpr int64_t vocabulary = 248320;

/**
 * @brief Outputs local FP32 embedding rows in token order without exporting token ids.
 * @return 0 on success, -1 with pending error.
 * @exception ValueError if the model, the text, a token or an embedding is invalid.
 * @exception OSError on read or write failure.
 */

static int token_encode(TextModel *model, const char *package, const std::string &text)
{
	std::vector<int32_t> tokens;
	std::vector<float> row;

	if (TextModel::create(model, package) < 0)
		return -1;
	if (model->vocabulary() != vocabulary)
		return SP_RAISE_INT(&ValueError, "invalid token embedding");
	if (model->tokenize(text, false, false, &tokens) < 0)
		return -1;

	for (int32_t token : tokens) {
		if (model->embed(token, &row) < 0)
			return -1;
		if (fwrite(row.data(), sizeof(float), row.size(), stdout) != row.size())
			return SP_RAISE_INT(&OSError, "cannot write local embedding");
	}
	if (fflush(stdout))
		return SP_RAISE_INT(&OSError, "cannot write local embedding");
	fprintf(stderr, "SNR local tokens=%zu embedding_width=2048\n", tokens.size());

	return 0;
}

/** @brief Reads local text from stdin; stdout contains only native FP32 rows. */

SP_PROGRAM int main(int argc, char **argv)
{
	TextModel model = {};
	std::string text(snr::text::max_bytes + 1, '\0');
	int rc = -1;

	sp_init();
	if (argc != 2) {
		fprintf(stderr, "usage: snr-token-client CLIENT_GGUF < local_text > local_embeddings\n");
		return 1;
	}

	text.resize(fread(text.data(), 1, text.size(), stdin));
	if (ferror(stdin) || text.size() > snr::text::max_bytes)
		sp_raise(&ValueError, "cannot read bounded local text");
	else
		rc = token_encode(&model, argv[1], text);

	model.close();
	if (rc < 0)
		fprintf(stderr, "SNR: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
