/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Runs snr-ple-export on small synthetic shards, then loads the package with the client. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <client/snr/ple.h>

#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using snr::ple::PleStage;
using snr::ple::SequenceState;

/* Quantized rows hold whole blocks of 32 values, so a head has at least 32. */

constexpr int64_t D = 32;
constexpr int64_t G = 3;
constexpr int64_t P = 2;
constexpr int64_t N = (G - 1) * P;
constexpr int64_t H = D * N;
constexpr int64_t S = 2;
constexpr int64_t HS = H * S;
constexpr int64_t K = 4;

constexpr uint64_t multipliers[G] = {23703573157769, 20109073645365, 8052911324071};
constexpr uint64_t vocab_sizes[N] = {7, 11, 13, 5};
constexpr uint64_t offsets[N] = {0, 7, 18, 31};

/* The head ranges end at row 36: the other rows are padding, as in the real table. */

constexpr int64_t used_rows = 36;
constexpr int64_t table_rows = 40;

/* An IQ4_NL row takes 18 bytes, so this table does not fit in the 1 MiB buffer. */

constexpr int64_t long_rows = 60000;

/* The row count of the real table. No fixture has its bytes. */

constexpr uint64_t real_rows = 160003584;

constexpr int shard_count = 3;

constexpr const char *table_name = "per_layer_token_embd.weight";

/** @brief One tensor of the synthetic model and the shard that holds it. */

struct Entry {
	std::string name;
	ggml_type type;
	int64_t ne0;
	int64_t ne1;
	int shard;
	int64_t ne2 = 1;
	bool bad = false;		/* Makes its last value invalid. */
};

typedef std::vector<Entry> Entries;
typedef void (*Edit)(gguf_context *meta);

/** @brief What a test changes in the metadata of a valid model. */

struct Header {
	Edit first = NULL;		/* Applied to the first shard. */
	Edit later = NULL;		/* Applied to the last shard. */
	int undeclared = 0;		/* Tensors missing from the shards. */
	bool unsplit = false;		/* Writes one file without the split fields. */
};

static int failures;
static std::string exporter;
static std::string root;

/** @brief Counts and prints a failed condition. */

static void check(bool ok, const std::string &what)
{
	if (ok)
		return;

	failures++;
	fprintf(stderr, "FAIL %s%s%s\n", what.c_str(), sp_err() ? ": " : "", sp_err_format());
	sp_err_clear();
}

/** @brief A valid model with the types and the placement of the real one. */

static Entries valid_model(int64_t rows = table_rows)
{
	return {
		{"token_embd.weight", GGML_TYPE_F32, H, 3, 0},
		{table_name, GGML_TYPE_IQ4_NL, D, rows, 1},
		{"blk.0.hc_attn_norm.weight", GGML_TYPE_F32, HS, 1, 2},
		{"blk.1.ple_conv1d.weight", GGML_TYPE_BF16, K, HS, 2},
		{"blk.1.ple_key.weight", GGML_TYPE_Q8_0, H, HS, 2},
		{"blk.1.ple_norm_conv.weight", GGML_TYPE_F32, HS, 1, 2},
		{"blk.1.ple_norm_key.weight", GGML_TYPE_F32, HS, 1, 2},
		{"blk.1.ple_norm_query.weight", GGML_TYPE_F32, HS, 1, 2},
		{"blk.1.ple_value.weight", GGML_TYPE_Q8_0, H, H, 2},
		{"output_norm.weight", GGML_TYPE_F32, H, 1, 2},
	};
}

/** @brief The other accepted types and shapes, with the optional scale. */

static Entries variant_model(void)
{
	return {
		{"token_embd.weight", GGML_TYPE_F32, H, 3, 0},
		{"per_layer_token_embd.scale", GGML_TYPE_F32, 1, 1, 0},
		{table_name, GGML_TYPE_F32, D, used_rows, 1},
		{"blk.1.ple_conv1d.weight", GGML_TYPE_F32, K, 1, 2, HS},
		{"blk.1.ple_key.weight", GGML_TYPE_BF16, H, HS, 2},
		{"blk.1.ple_norm_conv.weight", GGML_TYPE_F32, H, S, 2},
		{"blk.1.ple_norm_key.weight", GGML_TYPE_F32, H, S, 2},
		{"blk.1.ple_norm_query.weight", GGML_TYPE_F32, H, S, 2},
		{"blk.1.ple_value.weight", GGML_TYPE_F32, H, H, 2},
	};
}

/** @brief Finds an entry of a model that has it. */

static Entry *find_entry(Entries *model, const std::string &name)
{
	for (Entry &entry : *model)
		if (entry.name == name)
			return &entry;

	fprintf(stderr, "no fixture tensor %s\n", name.c_str());
	abort();
}

static bool is_ple(const std::string &name)
{
	return name.starts_with("per_layer_token_embd.") || name.starts_with("blk.1.ple_");
}

static std::string shard_path(int shard)
{
	return root + "/shard" + std::to_string(shard) + ".gguf";
}

static std::vector<std::string> all_shards(void)
{
	return {shard_path(0), shard_path(1), shard_path(2)};
}

/** @brief Writes the metadata of the first shard. */

static void set_metadata(gguf_context *meta)
{
	const int32_t layer = 1;

	gguf_set_val_str(meta, "general.architecture", "qwen4exp");
	gguf_set_val_str(meta, "general.name", "synthetic");
	gguf_set_val_u32(meta, "qwen4exp.block_count", 4);
	gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
	gguf_set_val_u32(meta, "qwen4exp.embedding_length_per_layer_input", D);
	gguf_set_val_u32(meta, "qwen4exp.hyper_connection.count", S);
	gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", 0.25f);
	gguf_set_arr_data(meta, "qwen4exp.ple.layers", GGUF_TYPE_INT32, &layer, 1);
	gguf_set_val_u32(meta, "qwen4exp.ple.ngram_size", G);
	gguf_set_val_u32(meta, "qwen4exp.ple.heads_per_ngram", P);
	gguf_set_val_u32(meta, "qwen4exp.ple.conv_kernel", K);
	gguf_set_val_u32(meta, "qwen4exp.ple.eos_token_id", 248044);
	gguf_set_val_u32(meta, "qwen4exp.ple.image_token_id", 248056);
	gguf_set_arr_data(meta, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64, multipliers, G);
	gguf_set_arr_data(meta, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, offsets, N);
	gguf_set_arr_data(meta, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, vocab_sizes, N);
}

/** @brief Fills a tensor with deterministic values, different in each tensor. */

static void fill_tensor(ggml_tensor *tensor, size_t seed, bool bad)
{
	uint8_t *data = static_cast<uint8_t *>(tensor->data);
	const size_t size = ggml_nbytes(tensor);
	const float invalid = NAN;
	std::vector<float> values;
	size_t i;

	if (tensor->type == GGML_TYPE_IQ4_NL) {

		/* Blocks of 18 bytes: an FP16 scale of 2^-8, then the codes. */

		for (i = 0; i < size; i++)
			data[i] = static_cast<uint8_t>(i * 7 + i / 18 * 5 + i / 4096 + seed);
		for (i = 0; i < size; i += 18) {
			data[i] = 0x00;
			data[i + 1] = 0x1c;
		}

		/* An infinite scale. */

		if (bad)
			data[size - 17] = 0x7c;
		return;
	}

	values.resize(static_cast<size_t>(ggml_nelements(tensor)));
	for (i = 0; i < values.size(); i++)
		values[i] = (static_cast<float>((i * 7 + i * i * 3 + seed * 5) % 23) - 11.0f) / 8.0f;
	ggml_quantize_chunk(tensor->type, values.data(), data, 0, ggml_nrows(tensor), tensor->ne[0], NULL);
	if (bad)
		memcpy(data + size - sizeof(invalid), &invalid, sizeof(invalid));
}

static bool write_shard(const Entries &model, int shard, const Header &header)
{
	ggml_init_params params = {8 * 1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	ggml_tensor *tensor;
	size_t t;
	bool ok;

	if (!header.unsplit) {
		gguf_set_val_u16(meta, "split.no", static_cast<uint16_t>(shard));
		gguf_set_val_u16(meta, "split.count", shard_count);
		gguf_set_val_i32(meta, "split.tensors.count",
				 static_cast<int32_t>(model.size()) + header.undeclared);
	}
	if (!shard)
		set_metadata(meta);
	if (!shard && header.first)
		header.first(meta);
	if (shard == shard_count - 1 && header.later)
		header.later(meta);

	for (t = 0; t < model.size(); t++) {
		if (!header.unsplit && model[t].shard != shard)
			continue;

		tensor = ggml_new_tensor_3d(ctx, model[t].type, model[t].ne0, model[t].ne1, model[t].ne2);
		ggml_set_name(tensor, model[t].name.c_str());
		fill_tensor(tensor, t, model[t].bad);
		gguf_add_tensor(meta, tensor);
	}

	ok = gguf_write_to_file(meta, shard_path(shard).c_str(), false);
	gguf_free(meta);
	ggml_free(ctx);

	return ok;
}

static void write_model(const Entries &model, const Header &header = {})
{
	int shard;

	for (shard = 0; shard < (header.unsplit ? 1 : shard_count); shard++)
		check(write_shard(model, shard, header), "write shard");
}

/** @brief Runs the exporter. @return Its exit status, or -1 if it did not end normally. */

static int run_export(const std::string &output, const std::vector<std::string> &shards,
		      std::string *log)
{
	std::string command = "'" + exporter + "' '" + output + "'";
	char line[512];
	FILE *pipe;
	int status;

	for (const std::string &shard : shards)
		command += " '" + shard + "'";
	command += " 2>&1";

	log->clear();
	pipe = popen(command.c_str(), "r");
	if (!pipe)
		return -1;
	while (fgets(line, sizeof(line), pipe))
		*log += line;
	status = pclose(pipe);

	return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

/** @brief Checks that the export fails for the expected reason and leaves no file. */

static void check_refused(const std::string &what, const std::vector<std::string> &shards,
			  const std::string &reason)
{
	const std::string directory = root + "/refused";
	std::string log;
	std::error_code error;
	int status;

	std::filesystem::create_directory(directory, error);
	status = run_export(directory + "/ple.gguf", shards, &log);
	check(status == 1 && log.find(reason) != std::string::npos, what + ": " + log);
	check(std::filesystem::is_empty(directory, error) && !error, what + " leaves a file");
	std::filesystem::remove_all(directory, error);
}

/** @brief Writes a model, then checks that its export is refused. */

static void check_refused_model(const std::string &what, const Entries &model,
				const std::string &reason, const Header &header = {})
{
	write_model(model, header);
	check_refused(what, all_shards(), reason);
}

/** @brief Opens a GGUF file with its data. */

static gguf_context *open_gguf(const std::string &path, ggml_context **weights)
{
	gguf_init_params params = {false, weights};

	return gguf_init_from_file(path.c_str(), params);
}

/** @brief Checks the identity of the package, and that the other fields are those of the model. */

static void check_metadata(const gguf_context *package, const gguf_context *model)
{
	int64_t id, own;
	std::string key;
	gguf_type type;
	bool same;

	/* Two identity fields and fourteen copied ones: no vocabulary and no split field. */

	check(gguf_get_n_kv(package) == 16, "only the PLE metadata");
	for (own = 0; own < gguf_get_n_kv(package); own++) {
		key = gguf_get_key(package, own);
		type = gguf_get_kv_type(package, own);
		if (key.starts_with("snr.ple_package.")) {
			check(type == GGUF_TYPE_UINT32 && gguf_get_val_u32(package, own) == 1, key);
			continue;
		}

		id = gguf_find_key(model, key.c_str());
		same = id >= 0 && gguf_get_kv_type(model, id) == type;
		if (same && type == GGUF_TYPE_STRING)
			same = !strcmp(gguf_get_val_str(model, id), gguf_get_val_str(package, own));
		else if (same && type == GGUF_TYPE_ARRAY)
			same = gguf_get_arr_type(model, id) == gguf_get_arr_type(package, own) &&
			       gguf_get_arr_n(model, id) == gguf_get_arr_n(package, own) &&
			       !memcmp(gguf_get_arr_data(model, id), gguf_get_arr_data(package, own),
				       gguf_get_arr_n(package, own) *
				       (gguf_get_arr_type(package, own) == GGUF_TYPE_UINT64 ? 8 : 4));
		else if (same)
			same = !memcmp(gguf_get_val_data(model, id), gguf_get_val_data(package, own), 4);
		check(same, "copied field " + key);
	}
}

/** @brief Compares the package with the shards: metadata, types, dimensions and bytes. */

static void check_package(const std::string &path, const Entries &model)
{
	gguf_context *meta[shard_count + 1] = {};
	ggml_context *ctx[shard_count + 1] = {};
	const ggml_tensor *got, *want;
	int64_t expected = 0;
	bool opened = true;
	int i;

	for (i = 0; i <= shard_count; i++) {
		meta[i] = open_gguf(i < shard_count ? shard_path(i) : path, &ctx[i]);
		opened = opened && meta[i];
	}
	check(opened, "open shards and package");

	if (opened) {
		for (const Entry &entry : model) {
			if (!is_ple(entry.name))
				continue;

			expected++;
			want = ggml_get_tensor(ctx[entry.shard], entry.name.c_str());
			got = ggml_get_tensor(ctx[shard_count], entry.name.c_str());
			check(want && got && got->type == want->type &&
			      !memcmp(got->ne, want->ne, sizeof(got->ne)) &&
			      !memcmp(got->data, want->data, ggml_nbytes(want)), entry.name);
		}
		check(gguf_get_n_tensors(meta[shard_count]) == expected, "only the PLE tensors");
		check_metadata(meta[shard_count], meta[0]);
	}

	for (i = 0; i <= shard_count; i++) {
		if (meta[i])
			gguf_free(meta[i]);
		if (ctx[i])
			ggml_free(ctx[i]);
	}
}

/** @brief Loads the package with the client code, runs it, then asks for another block. */

static void check_client(const std::string &path)
{
	const std::vector<int32_t> tokens = {5, 248319, 17};
	const std::vector<float> x(tokens.size() * HS, 0.5f);
	PleStage stage = {}, other = {};
	SequenceState state;
	std::vector<float> out;

	if (PleStage::create(&stage, path.c_str()) < 0) {
		check(false, "client create");
	} else {
		check(stage.hidden == H && stage.streams == S && stage.heads == N && stage.kernel == K &&
		      stage.layer == 1, "client dimensions");
		stage.reset(&state);
		check(!stage.run(tokens, 0, x, &state, &out) && out.size() == x.size(), "client run");
	}
	stage.close();

	check(PleStage::create(&other, path.c_str(), 2) == -1 && sp_err_is(&ValueError),
	      "client accepts another block");
	sp_err_clear();
	other.close();
}

static void test_round_trip(const char *name, const Entries &model)
{
	const std::string path = root + "/ple-" + name + ".gguf";
	std::string log;
	struct stat before, after;
	int status;

	write_model(model);
	status = run_export(path, all_shards(), &log);
	check(!status, "export: " + log);
	if (stat(path.c_str(), &before)) {
		check(false, "package not written");
		return;
	}
	check((before.st_mode & 0777) == 0600 && before.st_nlink == 1, "package is not private");
	check_package(path, model);
	check_client(path);

	status = run_export(path, all_shards(), &log);
	check(status == 1 && log.find("destination must not exist") != std::string::npos,
	      "overwrite: " + log);
	check(!stat(path.c_str(), &after) && after.st_ino == before.st_ino &&
	      after.st_size == before.st_size, "existing package changed");
}

/** @brief Exports a single file without split fields, and without the optional image token. */

static void test_unsplit(void)
{
	const std::string path = root + "/ple-unsplit.gguf";
	Header header;
	std::string log;
	int status;

	header.unsplit = true;
	header.first = [](gguf_context *meta) {
		gguf_remove_key(meta, "qwen4exp.ple.image_token_id");
	};
	write_model(valid_model(), header);
	status = run_export(path, {shard_path(0)}, &log);
	check(!status, "export unsplit: " + log);
	check_client(path);
}

/** @brief Checks the refused lists and counts of shards, and the truncated files. */

static void test_shards(void)
{
	const Entries model = valid_model();
	const std::vector<std::string> s = all_shards();
	Header header;

	write_model(model);
	check_refused("reordered shards", {s[0], s[2], s[1]}, "incorrect split order");
	check_refused("repeated shard", {s[0], s[1], s[1]}, "incorrect split order");
	check_refused("missing shard", {s[0], s[1]}, "incorrect split count");
	check_refused("extra shard", {s[0], s[1], s[2], s[2]}, "incorrect split count");
	check_refused("absent shard", {s[0], s[1], root + "/absent"}, "cannot open model shard");
	check_refused("directory", {s[0], s[1], root}, "not a regular file");

	header.undeclared = 1;
	check_refused_model("missing shard tensor", model, "incomplete GGUF split", header);

	/* Padding takes less than 32 bytes, so this removes data of the last PLE tensor. */

	write_model(model);
	check(!truncate(s[1].c_str(), static_cast<off_t>(std::filesystem::file_size(s[1])) - 100),
	      "truncate table");
	check_refused("truncated table", s, std::string("truncated PLE tensor: ") + table_name);
	write_model(model);
	check(!truncate(s[2].c_str(), static_cast<off_t>(std::filesystem::file_size(s[2])) - H * 4 - 100),
	      "truncate weights");
	check_refused("truncated weight", s, "truncated PLE tensor: blk.1.ple_value.weight");
	write_model(model);
	check(!truncate(s[2].c_str(), 100), "truncate header");
	check_refused("truncated header", s, "invalid GGUF shard");
}

/** @brief Checks the refused sets, shapes, types and values of tensors. */

static void test_tensors(void)
{
	const struct {
		const char *name;
		ggml_type type;
		int64_t ne0;
		int64_t ne1;
	} mismatches[] = {
		{"blk.1.ple_key.weight", GGML_TYPE_Q8_0, HS, H},
		{"blk.1.ple_key.weight", GGML_TYPE_F16, H, HS},
		{"blk.1.ple_value.weight", GGML_TYPE_Q8_0, H, HS},
		{"blk.1.ple_norm_key.weight", GGML_TYPE_BF16, HS, 1},
		{"blk.1.ple_norm_query.weight", GGML_TYPE_F32, H, 1},
		{"blk.1.ple_conv1d.weight", GGML_TYPE_BF16, HS, K},
		{"blk.1.ple_conv1d.weight", GGML_TYPE_F16, K, HS},
		{table_name, GGML_TYPE_IQ4_NL, 2 * D, table_rows},
		{table_name, GGML_TYPE_Q8_0, D, table_rows},
	};
	Entries model;
	Entry *entry;

	for (const Entry &required : valid_model()) {
		if (!is_ple(required.name))
			continue;

		model = valid_model();
		find_entry(&model, required.name)->name = "unrelated.weight";
		check_refused_model("missing " + required.name, model, "missing PLE weight: " + required.name);
	}

	for (const auto &mismatch : mismatches) {
		model = valid_model();
		entry = find_entry(&model, mismatch.name);
		entry->type = mismatch.type;
		entry->ne0 = mismatch.ne0;
		entry->ne1 = mismatch.ne1;
		check_refused_model(std::string("incompatible ") + mismatch.name, model,
				    std::string("shape/type mismatch: ") + mismatch.name);
	}
	check_refused_model("short table", valid_model(used_rows - 1), "shorter than its head ranges");

	model = valid_model();
	model.push_back({table_name, GGML_TYPE_IQ4_NL, D, table_rows, 2});
	check_refused_model("duplicate table", model, "duplicate PLE tensor");

	for (const char *name : {"blk.1.ple_gate.weight", "blk.2.ple_key.weight",
				 "per_layer_token_embd.bias"}) {
		model = valid_model();
		model.push_back({name, GGML_TYPE_F32, H, 1, 2});
		check_refused_model(std::string("unknown ") + name, model, "unknown PLE tensor");
	}

	/* These two are found during the copy, when the temporary file already exists. */

	for (const char *name : {"blk.1.ple_norm_conv.weight", table_name}) {
		model = valid_model();
		find_entry(&model, name)->bad = true;
		check_refused_model(std::string("invalid ") + name, model,
				    std::string("invalid values in ") + name);
	}
}

/** @brief Changes one metadata field at a time. */

static void test_metadata(void)
{
	const struct {
		Edit edit;
		const char *reason;
	} refused[] = {
		{[](gguf_context *meta) { gguf_set_val_str(meta, "general.architecture", "qwen3"); },
		 "expected qwen4exp"},
		{[](gguf_context *meta) { gguf_remove_key(meta, "qwen4exp.block_count"); },
		 "metadata: qwen4exp.block_count"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.block_count", 1); },
		 "out of range"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.nextn_predict_layers", 3); },
		 "out of range"},
		{[](gguf_context *meta) { gguf_remove_key(meta, "qwen4exp.ple.layers"); },
		 "array: qwen4exp.ple.layers"},
		{[](gguf_context *meta) {
			const int32_t layers[2] = {1, 2};

			gguf_set_arr_data(meta, "qwen4exp.ple.layers", GGUF_TYPE_INT32, layers, 2);
		 }, "wrong length"},
		{[](gguf_context *meta) {
			const int32_t layer = -1;

			gguf_set_arr_data(meta, "qwen4exp.ple.layers", GGUF_TYPE_INT32, &layer, 1);
		 }, "out of range"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.ple.heads_per_ngram", 64); },
		 "too many PLE heads"},
		{[](gguf_context *meta) { gguf_set_val_i32(meta, "qwen4exp.ple.eos_token_id", 1); },
		 "metadata: qwen4exp.ple.eos_token_id"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.ple.conv_kernel", 1); },
		 "value: qwen4exp.ple.conv_kernel"},
		{[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.embedding_length", H * 2); },
		 "do not fill"},
		{[](gguf_context *meta) {
			gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", 0.0f);
		 }, "invalid RMSNorm epsilon"},
		{[](gguf_context *meta) {
			gguf_set_arr_data(meta, "qwen4exp.ple.layer_multipliers", GGUF_TYPE_UINT64,
					  multipliers, G - 1);
		 }, "wrong length"},
		{[](gguf_context *meta) {
			const uint32_t narrow[N] = {0, 7, 18, 31};

			gguf_set_arr_data(meta, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT32, narrow, N);
		 }, "array: qwen4exp.ple.head_offsets"},
		{[](gguf_context *meta) {
			const uint64_t starts[N] = {0, 7, 18, UINT64_MAX};

			gguf_set_arr_data(meta, "qwen4exp.ple.head_offsets", GGUF_TYPE_UINT64, starts, N);
		 }, "invalid row range"},
	};
	const Edit conflicts[] = {
		[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.block_count", 5); },
		[](gguf_context *meta) { gguf_set_val_u32(meta, "qwen4exp.ple.conv_kernel", K + 1); },
		[](gguf_context *meta) {
			const uint64_t sizes[N] = {7, 11, 13, 4};

			gguf_set_arr_data(meta, "qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_UINT64, sizes, N);
		},
	};
	Header header;

	for (const auto &test : refused) {
		header.first = test.edit;
		check_refused_model(std::string("metadata, ") + test.reason, valid_model(), test.reason, header);
	}

	header.first = NULL;
	for (Edit edit : conflicts) {
		header.later = edit;
		check_refused_model("later metadata", valid_model(), "conflicting metadata", header);
	}
}

/**
 * @brief Changes a 64-bit field of the table descriptor in its shard.
 *
 * After the name, a descriptor holds the dimension count (32 bits), the two
 * dimensions, the type (32 bits) and the offset.
 *
 * @param skip  Bytes between the end of the name and the field.
 */

static void patch_table(size_t skip, uint64_t value)
{
	std::ifstream input(shard_path(1), std::ios::binary);
	std::string content((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
	const size_t at = content.find(table_name);
	std::ofstream output;

	input.close();
	if (at == std::string::npos) {
		check(false, "find the table descriptor");
		return;
	}
	memcpy(content.data() + at + strlen(table_name) + skip, &value, sizeof(value));
	output.open(shard_path(1), std::ios::binary | std::ios::trunc);
	output.write(content.data(), static_cast<std::streamsize>(content.size()));
	output.close();
	check(output.good(), "patch the table descriptor");
}

/** @brief Declares tables far larger than their file, without creating one. */

static void test_spans(void)
{
	constexpr size_t rows_field = 4 + 8;
	constexpr size_t offset_field = 4 + 8 + 8 + 4;

	/* 2.9 GB here: a span computed on 32 bits would be wrong. */

	write_model(valid_model());
	patch_table(rows_field, real_rows);
	check_refused("absent rows", all_shards(), "truncated PLE tensor");

	write_model(valid_model());
	patch_table(rows_field, static_cast<uint64_t>(INT32_MAX) + 1);
	check_refused("rows beyond an int32 index", all_shards(), "shape/type mismatch");

	write_model(valid_model());
	patch_table(rows_field, 1ull << 62);
	check_refused("overflowing dimensions", all_shards(), "invalid GGUF shard");

	write_model(valid_model());
	patch_table(offset_field, 8);
	check_refused("misaligned offset", all_shards(), "invalid GGUF shard");

	write_model(valid_model());
	patch_table(offset_field, UINT64_MAX - 31);
	check_refused("overflowing offset", all_shards(), "invalid GGUF shard");
}

SP_PROGRAM int main(int argc, char **argv)
{
	char directory[] = "/tmp/snr-ple-export-XXXXXX";
	std::error_code error;

	sp_init();
	if (argc != 2) {
		fprintf(stderr, "usage: snr-ple-export-test EXPORTER\n");
		return 1;
	}
	if (!mkdtemp(directory)) {
		perror("mkdtemp");
		return 1;
	}
	exporter = argv[1];
	root = directory;

	test_round_trip("quantized", valid_model());
	test_round_trip("chunks", valid_model(long_rows));
	test_round_trip("variant", variant_model());
	test_unsplit();
	test_shards();
	test_tensors();
	test_metadata();
	test_spans();

	for (const auto &file : std::filesystem::directory_iterator(root, error))
		check(file.path().string().find(".tmp.") == std::string::npos, "temporary file left");

	std::filesystem::remove_all(root, error);
	fprintf(stderr, "SNR PLE export: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
