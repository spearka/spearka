/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Runs snr-hc-export on small synthetic shards, then loads the package with the client. */

#include <common/sp_app.h>
#include <common/sp_core.h>
#include <client/snr/hc.h>
#include <client/snr/head.h>

#include <stdlib.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using snr::hc::HyperConnection;
using snr::head::OutputHead;

/* Q8_0 needs rows of a multiple of 32 values. */

constexpr int64_t H = 32;
constexpr int64_t S = 2;
constexpr int64_t R = 32;
constexpr int64_t HS = H * S;

constexpr float eps = 0.25f;

/** @brief One tensor of the synthetic model and the shard that holds it. */

struct Entry {
	std::string name;
	ggml_type type;
	int64_t ne0;
	int64_t ne1;
	int shard;
};

typedef std::vector<Entry> Entries;

/** @brief Metadata that a test can change. A value of 0 omits the field, except the MTP count. */

struct Header {
	uint32_t rank = R;
	uint32_t later_streams = 0;	/* Repeated in the second shard. */
	uint32_t blocks = 12;
	uint32_t later_blocks = 0;	/* Repeated in the second shard. */
	int nextn = -1;			/* MTP blocks included in blocks; -1 omits the field. */
	const char *later_key = NULL;	/* A uint32 field added to the second shard. */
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

/** @brief Adds a block with separate F32 weights in one module and merged Q8_0 ones in the other. */

static void add_block(Entries *model, uint32_t layer, const char *separate, const char *merged)
{
	const std::string prefix = "blk." + std::to_string(layer) + ".hc_";
	const std::string first = prefix + separate;
	const std::string second = prefix + merged;

	model->push_back({first + "_norm.weight", GGML_TYPE_F32, HS, 1, 0});
	model->push_back({first + "_up.weight", GGML_TYPE_F32, R, HS, 0});
	model->push_back({first + "_down.weight", GGML_TYPE_F32, HS, R, 0});
	model->push_back({first + "_inject.weight", GGML_TYPE_F32, HS, S, 1});
	model->push_back({second + "_norm.weight", GGML_TYPE_F32, H, S, 1});
	model->push_back({second + "_up.weight", GGML_TYPE_Q8_0, R, HS, 1});
	model->push_back({second + "_down_inject.weight", GGML_TYPE_Q8_0, HS, R + S, 1});
}

/** @brief Blocks 0, 1, 10 and 11, with different values and schemes. "blk.1" also starts "blk.10". */

static Entries layered_model(void)
{
	Entries model = {{"token_embd.weight", GGML_TYPE_F32, H, 3, 0}};

	add_block(&model, 0, "attn", "ffn");
	add_block(&model, 1, "ffn", "attn");
	add_block(&model, 10, "attn", "ffn");
	add_block(&model, 11, "ffn", "attn");

	return model;
}

/** @brief Finds an entry of a model by name. */

static Entry *find_entry(Entries *model, const char *name)
{
	for (Entry &entry : *model)
		if (entry.name == name)
			return &entry;

	return NULL;
}

static std::string shard_path(int shard)
{
	return root + "/shard" + std::to_string(shard) + ".gguf";
}

/** @brief Writes one of the two shards, with different values in each tensor. */

static bool write_shard(const Entries &model, int shard, const Header &header)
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
		if (header.rank)
			gguf_set_val_u32(meta, "qwen4exp.hyper_connection.low_rank", header.rank);
		gguf_set_val_f32(meta, "qwen4exp.attention.layer_norm_rms_epsilon", eps);
		if (header.blocks)
			gguf_set_val_u32(meta, "qwen4exp.block_count", header.blocks);
		if (header.nextn >= 0)
			gguf_set_val_u32(meta, "qwen4exp.nextn_predict_layers",
					 static_cast<uint32_t>(header.nextn));
	} else {
		if (header.later_streams)
			gguf_set_val_u32(meta, "qwen4exp.hyper_connection.count", header.later_streams);
		if (header.later_blocks)
			gguf_set_val_u32(meta, "qwen4exp.block_count", header.later_blocks);
		if (header.later_key)
			gguf_set_val_u32(meta, header.later_key, 1);
	}

	for (t = 0; t < model.size(); t++) {
		if (model[t].shard != shard)
			continue;

		values.resize(static_cast<size_t>(model[t].ne0 * model[t].ne1));
		for (i = 0; i < values.size(); i++)
			values[i] = (static_cast<float>((i * 7 + i * i * 3 + t * 5) % 23) - 11.0f) / 8.0f;

		tensor = ggml_new_tensor_2d(ctx, model[t].type, model[t].ne0, model[t].ne1);
		ggml_set_name(tensor, model[t].name.c_str());
		ggml_quantize_chunk(model[t].type, values.data(), tensor->data, 0, model[t].ne1,
				    model[t].ne0, NULL);
		gguf_add_tensor(meta, tensor);
	}

	ok = gguf_write_to_file(meta, shard_path(shard).c_str(), false);
	gguf_free(meta);
	ggml_free(ctx);

	return ok;
}

static void write_model(const Entries &model, const Header &header = {})
{
	check(write_shard(model, 0, header) && write_shard(model, 1, header), "write shards");
}

/** @brief Runs the exporter. @return Its exit status, or -1 if it did not end normally. */

static int run_export(const std::string &output, const std::vector<std::string> &shards,
		      std::string *log, const std::string &options = "")
{
	std::string command = "'" + exporter + "' " + options + " '" + output + "'";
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
			  const char *reason, const std::string &options = "")
{
	const std::string directory = root + "/refused";
	std::string log;
	std::error_code error;
	int status;

	std::filesystem::create_directory(directory, error);
	status = run_export(directory + "/hc.gguf", shards, &log, options);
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

/** @brief Checks the package version, and the layer field that only version 2 has. */

static void check_identity(const gguf_context *meta, uint32_t layer)
{
	const int64_t version = gguf_find_key(meta, "snr.hc_package.version");
	const int64_t field = gguf_find_key(meta, "snr.hc_package.layer");

	check(version >= 0 && gguf_get_val_u32(meta, version) == (layer ? 2 : 1), "package version");
	if (layer)
		check(field >= 0 && gguf_get_val_u32(meta, field) == layer, "package layer");
	else
		check(field < 0, "no layer in version 1");

	/* The five model fields, the version, and the layer. */

	check(gguf_get_n_kv(meta) == (layer ? 7 : 6), "only the HC metadata");
}

/** @brief Compares the package tensors with the shard ones: type, dimensions and bytes. */

static void check_tensors(const std::string &path, const Entries &model, uint32_t layer)
{
	const std::string prefix = "blk." + std::to_string(layer) + ".hc_";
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
			if (!entry.name.starts_with(prefix))
				continue;

			expected++;
			want = ggml_get_tensor(ctx[entry.shard], entry.name.c_str());
			got = ggml_get_tensor(ctx[2], entry.name.c_str());
			check(want && got && got->type == want->type &&
			      !memcmp(got->ne, want->ne, sizeof(got->ne)) &&
			      !memcmp(got->data, want->data, ggml_nbytes(want)), entry.name);
		}
		check(gguf_get_n_tensors(meta[2]) == expected, "only the HC tensors of the block");
		check_identity(meta[2], layer);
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

/** @brief Loads one module with the client code, runs its pre-mixer, then asks for another block. */

static void check_client(const std::string &path, const char *module, uint32_t layer)
{
	HyperConnection hc = {}, other = {};
	const std::vector<float> x(HS, 0.5f);
	std::vector<float> mixed, inject;

	if (HyperConnection::create(&hc, path.c_str(), module, layer) < 0) {
		check(false, std::string("client create ") + module);
	} else {
		check(hc.hidden == H && hc.streams == S && hc.rank == R,
		      std::string("client dimensions ") + module);
		check(!hc.pre(x, &mixed, &inject) && mixed.size() == H && inject.size() == S,
		      std::string("client pre ") + module);
	}
	hc.close();

	check(HyperConnection::create(&other, path.c_str(), module, layer + 1) == -1 &&
	      sp_err_is(&ValueError), std::string("client accepts another block ") + module);
	sp_err_clear();
	other.close();
}

static void test_round_trip(const std::vector<std::string> &shards, ggml_type ffn_type)
{
	const Entries model = valid_model(ffn_type);
	const std::string path = root + "/hc-" + ggml_type_name(ffn_type) + ".gguf";
	std::string log;
	struct stat before, after;
	int status;

	write_model(model);
	status = run_export(path, shards, &log);
	check(!status, "export: " + log);
	if (stat(path.c_str(), &before)) {
		check(false, "package not written");
		return;
	}
	check((before.st_mode & 0777) == 0600, "package is not private");
	check_tensors(path, model, 0);
	check_client(path, "attn", 0);
	check_client(path, "ffn", 0);

	status = run_export(path, shards, &log);
	check(status == 1 && log.find("destination must not exist") != std::string::npos,
	      "overwrite: " + log);
	check(!stat(path.c_str(), &after) && after.st_ino == before.st_ino &&
	      after.st_size == before.st_size, "existing package changed");
}

/** @brief Reads a whole file. */

static std::string read_file(const std::string &path)
{
	std::ifstream file(path, std::ios::binary);

	return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/** @brief Exports several blocks of one model. Block 11 is the last one, before an MTP block. */

static void test_layers(const std::vector<std::string> &shards)
{
	const Entries model = layered_model();
	const std::string implicit = root + "/implicit.gguf";
	std::string path, log;
	int status;

	write_model(model, {.blocks = 13, .nextn = 1});
	for (uint32_t layer : {0, 1, 10, 11}) {
		path = root + "/layer-" + std::to_string(layer) + ".gguf";
		status = run_export(path, shards, &log, "--layer " + std::to_string(layer));
		check(!status, "export layer: " + log);
		check_tensors(path, model, layer);
		check_client(path, "attn", layer);
		check_client(path, "ffn", layer);
	}

	status = run_export(implicit, shards, &log);
	check(!status, "export without a layer: " + log);
	check(!read_file(implicit).empty() && read_file(implicit) == read_file(root + "/layer-0.gguf"),
	      "layer 0 is not the default package");
}

/** @brief Checks the refused layers, counts and weights of blocks other than 0. */

static void test_layer_refusals(const std::vector<std::string> &shards)
{
	Entries model = layered_model();

	write_model(model);
	check_refused("layer without tensors", shards, "missing HC weight", "--layer 2");
	check_refused("layer out of range", shards, "out of range", "--layer 12");
	for (const char *number : {"x", "-1", "+1", "1x", "''", "4294967296"})
		check_refused("malformed layer", shards, "usage:", std::string("--layer ") + number);

	/* Block 11 exists, but it is an MTP block or outside the declared count. */

	write_model(model, {.nextn = 1});
	check_refused("MTP layer", shards, "out of range", "--layer 11");
	write_model(model, {.blocks = 11});
	check_refused("undeclared layer", shards, "out of range", "--layer 11");
	write_model(model, {.nextn = 12});
	check_refused("only MTP blocks", shards, "invalid block count");
	write_model(model, {.blocks = 0});
	check_refused("missing block count", shards, "missing or mistyped HC metadata", "--layer 1");
	write_model(model, {.later_blocks = 11});
	check_refused("conflicting block count", shards, "conflicting metadata", "--layer 1");

	find_entry(&model, "blk.10.hc_attn_up.weight")->ne0 = HS;
	find_entry(&model, "blk.10.hc_attn_up.weight")->ne1 = R;
	write_model(model);
	check_refused("transposed tensor in block 10", shards, "shape/type mismatch", "--layer 10");

	model = layered_model();
	model.push_back({"blk.10.hc_ffn_down.weight", GGML_TYPE_F32, HS, R, 1});
	write_model(model);
	check_refused("merged and separate in block 10", shards, "both merged and separate",
		      "--layer 10");
}

static void test_refusals(const std::vector<std::string> &shards)
{
	Entries model = valid_model();

	write_model(model);
	check_refused("reordered shards", {shards[1], shards[0]}, "incorrect split order");
	check_refused("missing shard", {shards[0]}, "incorrect split count");
	check(!truncate(shards[1].c_str(),
			static_cast<off_t>(std::filesystem::file_size(shards[1])) - 100), "truncate");
	check_refused("truncated shard", shards, "truncated HC tensor");

	write_model(model, {.rank = 0});
	check_refused("missing metadata", shards, "missing or mistyped HC metadata");
	write_model(model, {.later_streams = S + 1});
	check_refused("conflicting metadata", shards, "conflicting metadata");

	model.push_back({"blk.0.hc_attn_up.weight", GGML_TYPE_F32, R, HS, 1});
	write_model(model);
	check_refused("duplicate tensor", shards, "duplicate HC tensor");

	model = valid_model();
	model.push_back({"blk.0.hc_ffn_down.weight", GGML_TYPE_F32, HS, R, 1});
	write_model(model);
	check_refused("merged and separate", shards, "both merged and separate");

	model = valid_model();
	model.push_back({"blk.0.hc_ffn_mix.weight", GGML_TYPE_F32, HS, R, 1});
	write_model(model);
	check_refused("unknown tensor", shards, "unknown HC tensor");

	model = valid_model();
	find_entry(&model, "blk.0.hc_attn_inject.weight")->name = "blk.1.hc_attn_inject.weight";
	write_model(model);
	check_refused("missing tensor", shards, "missing HC weight");

	model = valid_model();
	find_entry(&model, "blk.0.hc_attn_up.weight")->ne0 = HS;
	find_entry(&model, "blk.0.hc_attn_up.weight")->ne1 = R;
	write_model(model);
	check_refused("transposed tensor", shards, "shape/type mismatch");

	model = valid_model();
	find_entry(&model, "blk.0.hc_attn_up.weight")->type = GGML_TYPE_F16;
	write_model(model);
	check_refused("F16 tensor", shards, "shape/type mismatch");

	write_model(valid_model(GGML_TYPE_F16));
	check_refused("merged F16 tensors", shards, "shape/type mismatch");

	model = valid_model(GGML_TYPE_BF16);
	find_entry(&model, "blk.0.hc_ffn_norm.weight")->type = GGML_TYPE_BF16;
	write_model(model);
	check_refused("BF16 gamma", shards, "shape/type mismatch");
}

/** @brief The valid model with an output head: BF16 mixer, Q8_0 projection, in both shards. */

static Entries head_model(bool tied)
{
	Entries model = valid_model();

	find_entry(&model, "token_embd.weight")->type = GGML_TYPE_Q8_0;
	model.push_back({"output_hc_norm.weight", GGML_TYPE_F32, HS, 1, 1});
	model.push_back({"output_hc_down.weight", GGML_TYPE_BF16, HS, R, 0});
	model.push_back({"output_hc_up.weight", GGML_TYPE_BF16, R, HS, 1});
	if (!tied)
		model.push_back({"output.weight", GGML_TYPE_Q8_0, H, 3, 1});

	return model;
}

/** @brief Writes the embedding of the first shard as snr-client-model-export does. */

static void write_client_package(const std::string &path)
{
	ggml_context *ctx = NULL;
	gguf_context *shard = open_gguf(shard_path(0), &ctx);
	gguf_context *package = gguf_init_empty();

	if (shard && ctx) {
		gguf_set_val_str(package, "general.architecture", "qwen4exp");
		gguf_set_val_u32(package, "snr.client_package.version", 1);
		gguf_add_tensor(package, ggml_get_tensor(ctx, "token_embd.weight"));
		check(gguf_write_to_file(package, path.c_str(), false), "write client package");
	} else {
		check(false, "open the first shard");
	}

	gguf_free(package);
	if (shard)
		gguf_free(shard);
	if (ctx)
		ggml_free(ctx);
}

/** @brief Compares the bytes of the head tensors with those of the shards. */

static void check_head_tensors(const std::string &path, const Entries &model, bool tied)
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
			if (!entry.name.starts_with("output"))
				continue;

			expected++;
			want = ggml_get_tensor(ctx[entry.shard], entry.name.c_str());
			got = ggml_get_tensor(ctx[2], entry.name.c_str());
			check(want && got && got->type == want->type &&
			      !memcmp(got->ne, want->ne, sizeof(got->ne)) &&
			      !memcmp(got->data, want->data, ggml_nbytes(want)), entry.name);
		}
		check(gguf_get_n_tensors(meta[2]) == expected, "only the head tensors");

		/* The five model fields, the version, the vocabulary, tied, and the digest. */

		check(gguf_get_n_kv(meta[2]) == (tied ? 9 : 8), "only the head metadata");
	} else {
		check(false, "open shards and head package");
	}

	for (i = 0; i < 3; i++) {
		if (meta[i])
			gguf_free(meta[i]);
		if (ctx[i])
			ggml_free(ctx[i]);
	}
}

/** @brief Exports a head, compares it with the shards and runs it with the client code. */

static void test_head(const std::vector<std::string> &shards, bool tied)
{
	const std::string what = tied ? "tied head" : "untied head";
	const std::string path = root + (tied ? "/head-tied.gguf" : "/head.gguf");
	const std::string client = root + "/client.gguf";
	const Entries model = head_model(tied);
	const std::vector<float> x(HS, 0.5f);
	std::vector<float> logits;
	OutputHead head = {};
	std::string log;
	struct stat st;
	int status;

	write_model(model);
	write_client_package(client);
	status = run_export(path, shards, &log, "--head");
	check(!status, what + " export: " + log);
	check(log.find(tied ? "tied=1 projection=token_embd.weight type=q8_0 rows=3" :
			      "tied=0 projection=output.weight type=q8_0 rows=3") != std::string::npos,
	      what + " report: " + log);
	check(!stat(path.c_str(), &st) && (st.st_mode & 0777) == 0600, what + " is not private");
	check_head_tensors(path, model, tied);

	if (OutputHead::create(&head, path.c_str(), tied ? client.c_str() : NULL) < 0)
		check(false, what + " client create");
	else
		check(head.tied == tied && head.vocabulary == 3 &&
		      !head.run(x, 1, NULL, &logits) && logits.size() == 3, what + " client run");
	head.close();

	status = run_export(path, shards, &log, "--head");
	check(status == 1 && log.find("destination must not exist") != std::string::npos,
	      what + " overwrite: " + log);
}

/** @brief Checks the models whose head the client cannot compute. */

static void test_head_refusals(const std::vector<std::string> &shards)
{
	Entries model;

	for (const char *name : {"output.scale", "token_embd.input_scale", "output_norm.weight"}) {
		model = head_model(true);
		model.push_back({name, GGML_TYPE_F32, 1, 1, 1});
		write_model(model);
		check_refused(name, shards, "unknown HC tensor", "--head");
	}

	for (const char *key : {"prism.hadamard.version", "general.tensor_extra.name"}) {
		write_model(head_model(false), {.later_key = key});
		check_refused(key, shards, "unsupported metadata for the head", "--head");
	}

	write_model(valid_model());
	check_refused("model without a head", shards, "missing HC weight", "--head");

	model = head_model(true);
	model.erase(model.begin());
	write_model(model);
	check_refused("model without an embedding", shards, "missing HC weight: token_embd", "--head");

	model = head_model(false);
	find_entry(&model, "output.weight")->ne1 = 4;
	write_model(model);
	check_refused("two vocabularies", shards, "different vocabularies", "--head");

	model = head_model(false);
	find_entry(&model, "output_hc_up.weight")->type = GGML_TYPE_F16;
	write_model(model);
	check_refused("F16 head", shards, "shape/type mismatch", "--head");

	model = head_model(false);
	find_entry(&model, "output_hc_down.weight")->ne0 = R;
	find_entry(&model, "output_hc_down.weight")->ne1 = HS;
	write_model(model);
	check_refused("transposed head", shards, "shape/type mismatch", "--head");

	model = head_model(false);
	model.push_back({"output.weight", GGML_TYPE_Q8_0, H, 3, 0});
	write_model(model);
	check_refused("duplicate output", shards, "duplicate HC tensor", "--head");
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
	test_layers({shard_path(0), shard_path(1)});
	test_refusals({shard_path(0), shard_path(1)});
	test_layer_refusals({shard_path(0), shard_path(1)});
	test_head({shard_path(0), shard_path(1)}, false);
	test_head({shard_path(0), shard_path(1)}, true);
	test_head_refusals({shard_path(0), shard_path(1)});

	std::filesystem::remove_all(root, error);
	fprintf(stderr, "SNR HC export: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
