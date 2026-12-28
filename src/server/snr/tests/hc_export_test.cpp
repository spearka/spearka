/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Runs snr-hc-export on small synthetic shards, then loads the package with the client. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <client/snr/hc.h>

#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <filesystem>
#include <string>
#include <vector>

using snr::hc::HyperConnection;

/* Q8_0 needs rows of a multiple of 32 values. */

constexpr int64_t H = 32;
constexpr int64_t S = 2;
constexpr int64_t R = 32;
constexpr int64_t HS = H * S;

constexpr float eps = 0.25f;

/** @brief One tensor of the synthetic model and the shard that holds it. */

struct Entry {
	const char *name;
	ggml_type type;
	int64_t ne0;
	int64_t ne1;
	int shard;
};

typedef std::vector<Entry> Entries;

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

/** @brief A valid model: separate F32 attn weights, merged ffn ones of a type, and other tensors. */

static Entries valid_model(ggml_type ffn_type = GGML_TYPE_Q8_0)
{
	return {
		{"token_embd.weight", GGML_TYPE_F32, H, 3, 0},
		{"blk.0.hc_attn_norm.weight", GGML_TYPE_F32, HS, 1, 0},
		{"blk.0.hc_attn_up.weight", GGML_TYPE_F32, R, HS, 0},
		{"blk.0.hc_attn_down.weight", GGML_TYPE_F32, HS, R, 0},
		{"blk.0.hc_attn_inject.weight", GGML_TYPE_F32, HS, S, 1},
		{"blk.1.hc_attn_norm.weight", GGML_TYPE_F32, HS, 1, 1},
		{"blk.0.hc_ffn_norm.weight", GGML_TYPE_F32, H, S, 1},
		{"blk.0.hc_ffn_up.weight", ffn_type, R, HS, 1},
		{"blk.0.hc_ffn_down_inject.weight", ffn_type, HS, R + S, 1},
	};
}

/** @brief Finds an entry of a model by name. */

static Entry *find_entry(Entries *model, const char *name)
{
	for (Entry &entry : *model)
		if (!strcmp(entry.name, name))
			return &entry;

	return NULL;
}

static std::string shard_path(int shard)
{
	return root + "/shard" + std::to_string(shard) + ".gguf";
}

/**
 * @brief Writes one of the two shards, with different values in each tensor.
 *
 * @param rank           Low rank in the metadata of the first shard; 0 omits it.
 * @param later_streams  Stream count repeated in the second shard; 0 omits it.
 */

static bool write_shard(const Entries &model, int shard, uint32_t rank, uint32_t later_streams)
{
	ggml_init_params params = {1024 * 1024, NULL, false};
	ggml_context *ctx = ggml_init(params);
	gguf_context *meta = gguf_init_empty();
	ggml_tensor *tensor;
	std::vector<float> values;
	size_t t, i;
	bool ok;

	gguf_set_val_u16(meta, "split.no", static_cast<uint16_t>(shard));
	gguf_set_val_u16(meta, "split.count", 2);
	gguf_set_val_i32(meta, "split.tensors.count", static_cast<int32_t>(model.size()));
	if (!shard) {
		gguf_set_val_str(meta, "general.architecture", "qwen4exp");
		gguf_set_val_str(meta, "general.name", "synthetic");
		gguf_set_val_u32(meta, "qwen4exp.embedding_length", H);
		gguf_set_val_u32(meta, "qwen4exp.hyper_connection.count", S);
		if (rank)
			gguf_set_val_u32(meta, "qwen4exp.hyper_connection.low_rank", rank);
		gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", eps);
	} else if (later_streams) {
		gguf_set_val_u32(meta, "qwen4exp.hyper_connection.count", later_streams);
	}

	for (t = 0; t < model.size(); t++) {
		if (model[t].shard != shard)
			continue;

		values.resize(static_cast<size_t>(model[t].ne0 * model[t].ne1));
		for (i = 0; i < values.size(); i++)
			values[i] = (static_cast<float>((i * 7 + i * i * 3 + t * 5) % 23) - 11.0f) / 8.0f;

		tensor = ggml_new_tensor_2d(ctx, model[t].type, model[t].ne0, model[t].ne1);
		ggml_set_name(tensor, model[t].name);
		ggml_quantize_chunk(model[t].type, values.data(), tensor->data, 0, model[t].ne1,
				    model[t].ne0, NULL);
		gguf_add_tensor(meta, tensor);
	}

	ok = gguf_write_to_file(meta, shard_path(shard).c_str(), false);
	gguf_free(meta);
	ggml_free(ctx);

	return ok;
}

static void write_model(const Entries &model, uint32_t rank, uint32_t later_streams)
{
	check(write_shard(model, 0, rank, later_streams) &&
	      write_shard(model, 1, rank, later_streams), "write shards");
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

static void check_refused(const char *what, const std::vector<std::string> &shards,
			  const char *reason)
{
	const std::string directory = root + "/refused";
	std::string log;
	std::error_code error;
	int status;

	std::filesystem::create_directory(directory, error);
	status = run_export(directory + "/hc.gguf", shards, &log);
	check(status == 1 && log.find(reason) != std::string::npos,
	      std::string(what) + ": " + log);
	check(std::filesystem::is_empty(directory, error) && !error,
	      std::string(what) + " leaves a file");
	std::filesystem::remove_all(directory, error);
}

/** @brief Opens a GGUF file with its data. */

static gguf_context *open_gguf(const std::string &path, ggml_context **weights)
{
	gguf_init_params params = {false, weights};

	return gguf_init_from_file(path.c_str(), params);
}

/** @brief Compares the package tensors with the shard ones: type, dimensions and bytes. */

static void check_tensors(const std::string &path, const Entries &model)
{
	gguf_context *meta[3] = {};
	ggml_context *ctx[3] = {};
	const ggml_tensor *got, *want;
	int64_t expected = 0;
	size_t i;

	meta[0] = open_gguf(shard_path(0), &ctx[0]);
	meta[1] = open_gguf(shard_path(1), &ctx[1]);
	meta[2] = open_gguf(path, &ctx[2]);
	if (meta[0] && meta[1] && meta[2]) {
		for (const Entry &entry : model) {
			if (strncmp(entry.name, "blk.0.hc_", 9))
				continue;

			expected++;
			want = ggml_get_tensor(ctx[entry.shard], entry.name);
			got = ggml_get_tensor(ctx[2], entry.name);
			check(want && got && got->type == want->type &&
			      !memcmp(got->ne, want->ne, sizeof(got->ne)) &&
			      !memcmp(got->data, want->data, ggml_nbytes(want)), entry.name);
		}
		check(gguf_get_n_tensors(meta[2]) == expected, "only the block-0 HC tensors");

		/* The five model fields and the package version. */

		check(gguf_get_n_kv(meta[2]) == 6, "only the HC metadata");
	} else {
		check(false, "open shards and package");
	}

	for (i = 0; i < 3; i++) {
		if (meta[i])
			gguf_free(meta[i]);
		if (ctx[i])
			ggml_free(ctx[i]);
	}
}

/** @brief Loads one module with the client code and runs its pre-mixer. */

static void check_client(const std::string &path, const char *module)
{
	HyperConnection hc = {};
	const std::vector<float> x(HS, 0.5f);
	std::vector<float> mixed, inject;

	if (HyperConnection::create(&hc, path.c_str(), module) < 0) {
		check(false, std::string("client create ") + module);
	} else {
		check(hc.hidden == H && hc.streams == S && hc.rank == R,
		      std::string("client dimensions ") + module);
		check(!hc.pre(x, &mixed, &inject) && mixed.size() == H && inject.size() == S,
		      std::string("client pre ") + module);
	}
	hc.close();
}

static void test_round_trip(const std::vector<std::string> &shards, ggml_type ffn_type)
{
	const Entries model = valid_model(ffn_type);
	const std::string path = root + "/hc-" + ggml_type_name(ffn_type) + ".gguf";
	std::string log;
	struct stat before, after;
	int status;

	write_model(model, R, 0);
	status = run_export(path, shards, &log);
	check(!status, "export: " + log);
	if (stat(path.c_str(), &before)) {
		check(false, "package not written");
		return;
	}
	check((before.st_mode & 0777) == 0600, "package is not private");
	check_tensors(path, model);
	check_client(path, "attn");
	check_client(path, "ffn");

	status = run_export(path, shards, &log);
	check(status == 1 && log.find("destination must not exist") != std::string::npos,
	      "overwrite: " + log);
	check(!stat(path.c_str(), &after) && after.st_ino == before.st_ino &&
	      after.st_size == before.st_size, "existing package changed");
}

static void test_refusals(const std::vector<std::string> &shards)
{
	Entries model = valid_model();

	write_model(model, R, 0);
	check_refused("reordered shards", {shards[1], shards[0]}, "incorrect split order");
	check_refused("missing shard", {shards[0]}, "incorrect split count");
	check(!truncate(shards[1].c_str(),
			static_cast<off_t>(std::filesystem::file_size(shards[1])) - 100), "truncate");
	check_refused("truncated shard", shards, "truncated HC tensor");

	write_model(model, 0, 0);
	check_refused("missing metadata", shards, "missing or mistyped HC metadata");
	write_model(model, R, S + 1);
	check_refused("conflicting metadata", shards, "conflicting metadata");

	model.push_back({"blk.0.hc_attn_up.weight", GGML_TYPE_F32, R, HS, 1});
	write_model(model, R, 0);
	check_refused("duplicate tensor", shards, "duplicate HC tensor");

	model = valid_model();
	model.push_back({"blk.0.hc_ffn_down.weight", GGML_TYPE_F32, HS, R, 1});
	write_model(model, R, 0);
	check_refused("merged and separate", shards, "both merged and separate");

	model = valid_model();
	model.push_back({"blk.0.hc_ffn_mix.weight", GGML_TYPE_F32, HS, R, 1});
	write_model(model, R, 0);
	check_refused("unknown tensor", shards, "unknown HC tensor");

	model = valid_model();
	find_entry(&model, "blk.0.hc_attn_inject.weight")->name = "blk.1.hc_attn_inject.weight";
	write_model(model, R, 0);
	check_refused("missing tensor", shards, "missing HC weight");

	model = valid_model();
	find_entry(&model, "blk.0.hc_attn_up.weight")->ne0 = HS;
	find_entry(&model, "blk.0.hc_attn_up.weight")->ne1 = R;
	write_model(model, R, 0);
	check_refused("transposed tensor", shards, "shape/type mismatch");

	model = valid_model();
	find_entry(&model, "blk.0.hc_attn_up.weight")->type = GGML_TYPE_F16;
	write_model(model, R, 0);
	check_refused("F16 tensor", shards, "shape/type mismatch");

	write_model(valid_model(GGML_TYPE_F16), R, 0);
	check_refused("merged F16 tensors", shards, "shape/type mismatch");

	model = valid_model(GGML_TYPE_BF16);
	find_entry(&model, "blk.0.hc_ffn_norm.weight")->type = GGML_TYPE_BF16;
	write_model(model, R, 0);
	check_refused("BF16 gamma", shards, "shape/type mismatch");
}

SP_PROGRAM int main(int argc, char **argv)
{
	char directory[] = "/tmp/snr-hc-export-XXXXXX";
	std::error_code error;

	sp_init();
	if (argc != 2) {
		fprintf(stderr, "usage: snr-hc-export-test EXPORTER\n");
		return 1;
	}
	if (!mkdtemp(directory)) {
		perror("mkdtemp");
		return 1;
	}
	exporter = argv[1];
	root = directory;

	test_round_trip({shard_path(0), shard_path(1)}, GGML_TYPE_Q8_0);
	test_round_trip({shard_path(0), shard_path(1)}, GGML_TYPE_BF16);
	test_refusals({shard_path(0), shard_path(1)});

	std::filesystem::remove_all(root, error);
	fprintf(stderr, "SNR HC export: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
