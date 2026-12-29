/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Local half of the PLE validation: fixture embeddings, then the PLE stage on real weights. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <common/sp_fs.h>
#include <common/snr/ple_fixture.h>
#include <client/snr/ple.h>

#include <sys/stat.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <vector>

using snr::ple::PleStage;
using snr::ple::SequenceState;

namespace fixture = snr::ple_fixture;

typedef std::vector<float> floats;

constexpr size_t hidden = 2048;
constexpr size_t streams = 4;
constexpr size_t residual_values = hidden * streams;

/** @brief Reads single rows of the token embedding of a client package. */

class EmbeddingTable
{
	FILE *file = NULL;
	gguf_context *meta = NULL;
	ggml_context *descriptors = NULL;
	ggml_tensor *tensor = NULL;
	uint64_t start = 0;

public:
	/**
	 * @brief Opens the package without reading its weights. Call close() even on failure.
	 * @return 0, or -1 with pending error.
	 * @exception OSError if the file cannot be opened.
	 * @exception ValueError if it is not a complete SNR client package.
	 */

	int create(const char *path);

	/** @brief Closes the package. */

	void close(void);

	/**
	 * @brief Reads one row and appends its hidden FP32 values.
	 * @return 0, or -1 with pending error.
	 * @exception OSError if the row cannot be read.
	 * @exception ValueError if the token is out of range or a value is not finite.
	 */

	int append(int32_t token, floats *rows);
};

int EmbeddingTable::create(const char *path)
{
	const gguf_init_params params = {true, &descriptors};
	struct stat st;
	int64_t field, index;
	uint64_t size, data, offset, bytes;

	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open the client package");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) || st.st_size <= 0)
		return SP_RAISE_INT(&ValueError, "the client package is not a regular file");

	meta = gguf_init_from_file_ptr(file, params);
	if (!meta || !descriptors)
		return SP_RAISE_INT(&ValueError, "invalid client package");
	field = gguf_find_key(meta, "snr.client_package.version");
	if (field < 0 || gguf_get_kv_type(meta, field) != GGUF_TYPE_UINT32 ||
	    gguf_get_val_u32(meta, field) != 1)
		return SP_RAISE_INT(&ValueError, "not an SNR client package");

	index = gguf_find_tensor(meta, "token_embd.weight");
	tensor = ggml_get_tensor(descriptors, "token_embd.weight");
	if (index < 0 || !tensor || tensor->type != GGML_TYPE_Q8_0 || ggml_n_dims(tensor) != 2 ||
	    tensor->ne[0] != static_cast<int64_t>(hidden))
		return SP_RAISE_INT(&ValueError, "invalid token embedding");

	size = static_cast<uint64_t>(st.st_size);
	data = gguf_get_data_offset(meta);
	offset = gguf_get_tensor_offset(meta, index);
	bytes = ggml_nbytes(tensor);
	if (data > size || offset > size - data || bytes > size - data - offset)
		return SP_RAISE_INT(&ValueError, "truncated token embedding");
	start = data + offset;

	return 0;
}

void EmbeddingTable::close(void)
{
	if (meta)
		gguf_free(meta);
	if (descriptors)
		ggml_free(descriptors);
	if (file)
		fclose(file);

	meta = NULL;
	descriptors = NULL;
	file = NULL;
}

int EmbeddingTable::append(int32_t token, floats *rows)
{
	const ggml_type_traits *traits = ggml_get_type_traits(tensor->type);
	std::vector<uint8_t> encoded(tensor->nb[1]);
	floats values(hidden);

	if (token < 0 || token >= tensor->ne[1])
		return SP_RAISE_INT(&ValueError, "fixture token out of the vocabulary");
	if (fseeko(file, static_cast<off_t>(start + static_cast<uint64_t>(token) * encoded.size()),
		   SEEK_SET) ||
	    fread(encoded.data(), 1, encoded.size(), file) != encoded.size())
		return SP_RAISE_INT(&OSError, "cannot read an embedding row");

	traits->to_float(encoded.data(), values.data(), static_cast<int64_t>(hidden));
	for (float value : values)
		if (!std::isfinite(value))
			return SP_RAISE_INT(&ValueError, "non-finite embedding");
	rows->insert(rows->end(), values.begin(), values.end());

	return 0;
}

/**
 * @brief Reads the residual streams of all the fixture tokens.
 * @return 0, or -1 with pending error.
 * @exception OSError if the file cannot be read.
 * @exception ValueError if it does not hold exactly one entry per fixture token.
 */

static int load_streams(const char *path, floats *values)
{
	FILE *file;
	struct stat st;
	size_t got;

	values->resize(fixture::count * residual_values);
	file = fopen(path, "rb");
	if (!file)
		return SP_RAISE_INT(&OSError, "cannot open the residual streams");
	if (fstat(fileno(file), &st) || !S_ISREG(st.st_mode) ||
	    st.st_size != static_cast<off_t>(values->size() * sizeof(float))) {
		fclose(file);
		return SP_RAISE_INT(&ValueError, "expected the streams of the %zu fixture tokens, %zu bytes",
				    fixture::count, values->size() * sizeof(float));
	}

	got = fread(values->data(), sizeof(float), values->size(), file);
	fclose(file);
	if (got != values->size())
		return SP_RAISE_INT(&OSError, "cannot read the residual streams");

	return 0;
}

/**
 * @brief Publishes a complete result as a new file of mode 0600.
 * @return 0, or -1 with pending error; the final name is then not created.
 * @exception OSError if the output exists or cannot be written.
 */

static int save_values(const char *path, const floats &values)
{
	const char *dir = sp_path_dirname(path);
	char *temporary;
	int fd, rc;

	fd = sp_fs_mkstemp(".snr-ple-", NULL, *dir ? dir : ".", &temporary);
	if (fd < 0)
		return -1;

	rc = sp_fd_write_all(fd, values.data(), values.size() * sizeof(float));
	if (!rc)
		rc = sp_fd_fsync(fd);
	if (sp_fd_close(fd) < 0)
		rc = -1;

	/* Unlike rename(), link() refuses an existing name. */

	if (!rc && link(temporary, path)) {
		sp_raise_errno(errno, path);
		rc = -1;
	}

	unlink(temporary);

	return rc;
}

/** @brief Writes the embeddings of the fixture tokens. @return 0, or -1 with pending error. */

static int run_embed(EmbeddingTable *table, const char *package, const char *output)
{
	floats rows;

	if (table->create(package) < 0)
		return -1;
	for (int32_t token : fixture::tokens)
		if (table->append(token, &rows) < 0)
			return -1;
	if (save_values(output, rows) < 0)
		return -1;

	fprintf(stderr, "SNR PLE verify: embeddings rows=%zu width=%zu\n", fixture::count, hidden);

	return 0;
}

/**
 * @brief Runs the stage on the fixture, one token at a time as the reference does.
 * @return 0, or -1 with pending error and no output file.
 */

static int run_stage(PleStage *stage, const char *package, const char *input, const char *output)
{
	SequenceState state;
	floats streams_in, x, out, result;
	size_t i;

	if (load_streams(input, &streams_in) < 0 || PleStage::create(stage, package) < 0)
		return -1;
	if (stage->hidden != static_cast<int64_t>(hidden) ||
	    stage->streams != static_cast<int64_t>(streams))
		return SP_RAISE_INT(&ValueError, "the PLE package needs %zu streams of %zu values", streams,
				    hidden);
	if (stage->eos_token() != fixture::eos)
		return SP_RAISE_INT(&ValueError, "the EOS token of the package is not that of the fixture");

	const auto start = std::chrono::steady_clock::now();

	stage->reset(&state);
	for (i = 0; i < fixture::count; i++) {
		x.assign(streams_in.data() + i * residual_values,
			 streams_in.data() + (i + 1) * residual_values);
		if (stage->run({fixture::tokens[i]}, static_cast<int64_t>(i), x, &state, &out) < 0)
			return -1;
		result.insert(result.end(), out.begin(), out.end());
	}

	const std::chrono::duration<double, std::milli> elapsed =
		std::chrono::steady_clock::now() - start;

	if (save_values(output, result) < 0)
		return -1;

	fprintf(stderr, "SNR PLE verify: tokens=%zu shape=%zux%zu history=%d total_ms=%.3f\n",
		fixture::count, hidden, streams, static_cast<int>(stage->history()), elapsed.count());

	return 0;
}

/** @brief Runs one half of the local validation. It opens no connection. */

SP_PROGRAM int main(int argc, char **argv)
{
	EmbeddingTable table;
	PleStage stage = {};
	int rc;

	sp_init();
	if (argc == 4 && !strcmp(argv[1], "embed")) {
		rc = run_embed(&table, argv[2], argv[3]);
	} else if (argc == 5 && !strcmp(argv[1], "run")) {
		rc = run_stage(&stage, argv[2], argv[3], argv[4]);
	} else {
		fprintf(stderr, "usage: snr-ple-verify embed CLIENT_GGUF EMBEDDINGS_F32\n"
			"       snr-ple-verify run PLE_GGUF BLOCK0_F32 OUTPUT_F32\n");
		return 2;
	}

	table.close();
	stage.close();
	if (rc < 0)
		fprintf(stderr, "SNR PLE verify: %s\n", sp_err_format());

	return rc < 0 ? 1 : 0;
}
