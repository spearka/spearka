/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Checks the QSA selection of one real block beyond its budget, on the CPU.
 *
 * Only the attention weights of the block are read. The input rows are generated here: no
 * text, token ID or recorded activation. The program writes no file and has no network code.
 */

#include <common/snr/ffn.h>
#include <common/sp_app.h>
#include <server/snr/full_attn.h>
#include <server/snr/selection_oracle.h>

#include <ggml-cpu.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace snr::attention {

/** @brief Parsed options. The first full-attention block of the REDS model is block 3. */

struct Options {
	unsigned layer = 3;
	unsigned tokens = 2063;
	unsigned seed = 1;
	unsigned threads = 2;
	std::vector<std::string> paths;
};

/** @brief Parses the arguments. @exception ValueError on invalid options. */

static int check_options(int argc, char **argv, Options *opts)
{
	const char *key, *value;
	int i, rc;

	for (i = 1; i < argc; i += 2) {
		key = argv[i];
		if (i + 1 >= argc)
			return SP_RAISE_INT(&ValueError, "missing option value");

		value = argv[i + 1];
		rc = 0;
		if (!strcmp(key, "--shard"))
			opts->paths.emplace_back(value);
		else if (!strcmp(key, "--layer"))
			rc = ffn::FfnProtocol::number(value, 0, 1023, &opts->layer);
		else if (!strcmp(key, "--tokens"))
			rc = ffn::FfnProtocol::number(value, 1, 4096, &opts->tokens);
		else if (!strcmp(key, "--seed"))
			rc = ffn::FfnProtocol::number(value, 0, 1000000, &opts->seed);
		else if (!strcmp(key, "--threads"))
			rc = ffn::FfnProtocol::number(value, 1, 32, &opts->threads);
		else
			rc = SP_RAISE_INT(&ValueError, "unknown option: %s", key);
		if (rc < 0)
			return -1;
	}
	if (opts->paths.empty())
		return SP_RAISE_INT(&ValueError, "provide the ordered GGUF shards");

	return 0;
}

/** @brief Gives reproducible rows in [-1, 1], whose values are exact in BF16. */

static std::vector<float> check_rows(size_t size, uint64_t seed)
{
	uint64_t state = seed * 0x9e3779b97f4a7c15u + 1;
	std::vector<float> rows(size);

	for (float &value : rows) {
		state = state * 6364136223846793005u + 1442695040888963407u;
		value = (static_cast<float>((state >> 40) % 257) - 128.0f) / 128.0f;
	}

	return rows;
}

/** @brief The results of a whole sequence. */

struct Trace {
	std::vector<float> out;

	/* For each token, the cells up to its position. Empty for a dense sequence. */

	std::vector<std::vector<uint8_t>> kept;
	SelectionReport report;
};

/**
 * @brief Runs the rows as one sequence, in the given chunks.
 *
 * @param oracle  Checks each selection, or NULL for a dense stage.
 * @return 0, or -1 with pending error.
 */

static int check_sequence(const Stage &stage, const std::vector<float> &rows,
			  const std::vector<int64_t> &chunks, const SelectionOracle *oracle,
			  Trace *trace)
{
	std::vector<float> part, out;
	Selection selection;
	Sequence sequence;
	const float *at = rows.data();
	int64_t t;
	int rc;

	rc = stage.open(&sequence, static_cast<int64_t>(rows.size()) / stage.hidden);
	for (int64_t count : chunks) {
		if (rc < 0)
			break;

		part.assign(at, at + count * stage.hidden);
		at += count * stage.hidden;
		rc = stage.run(part, &sequence, &out, oracle ? &selection : NULL);
		if (rc < 0)
			break;
		trace->out.insert(trace->out.end(), out.begin(), out.end());
		if (!oracle)
			continue;

		rc = oracle->check(selection, &trace->report);
		for (t = 0; t < count; t++) {
			const uint8_t *cells = selection.kept.data() + t * selection.cells;

			trace->kept.emplace_back(cells, cells + selection.first + t + 1);
		}
	}
	sequence.close();

	return rc;
}

/** @brief Cuts the sequence in the largest chunks. */

static std::vector<int64_t> check_large_chunks(int64_t tokens)
{
	std::vector<int64_t> chunks;

	for (; tokens > 0; tokens -= chunks.back())
		chunks.push_back(std::min(tokens, max_tokens));

	return chunks;
}

/** @brief Cuts it inside the pools, then token by token around the first rejection. */

static std::vector<int64_t> check_uneven_chunks(int64_t tokens, int64_t budget, int64_t ratio)
{
	const int64_t slow = std::max<int64_t>(budget - 5, 0), fast = budget + 2 * ratio;
	std::vector<int64_t> chunks;
	int64_t at, count;

	for (at = 0; at < tokens; at += count) {
		count = at < slow ? std::min<int64_t>(slow - at, 509) :
			at < fast ? 1 : std::min<int64_t>(tokens - at, 511);
		count = std::min(count, tokens - at);
		chunks.push_back(count);
	}

	return chunks;
}

/** @brief Gives the largest difference in the rows of [first, last). */

static double check_difference(const std::vector<float> &a, const std::vector<float> &b,
			       int64_t first, int64_t last, int64_t hidden)
{
	double worst = 0;
	int64_t i;

	for (i = first * hidden; i < last * hidden; i++)
		worst = std::fmax(worst, std::fabs(static_cast<double>(a[static_cast<size_t>(i)]) -
						   b[static_cast<size_t>(i)]));

	return worst;
}

/** @brief Prints the counts of a sequence. No score, value or pool number is printed. */

static void check_print(const char *name, const SelectionReport &report)
{
	printf("QSA selection chunks=%s tokens=%lld pruned=%lld decided=%lld selected=%lld "
	       "rejected=%lld worst_error=%.3g worst_ratio=%.3g margin=%.3g\n", name,
	       static_cast<long long>(report.tokens), static_cast<long long>(report.pruned),
	       static_cast<long long>(report.decided), static_cast<long long>(report.selected),
	       static_cast<long long>(report.rejected), report.worst_error, report.worst_ratio,
	       report.margin);
}

/**
 * @brief Compares the pruned sequences with the dense one, and prints the tokens at the boundary.
 *
 * @param start  First position that rejects a pool.
 * @return 0, or -1 with pending ValueError if an earlier token differs from the dense result.
 */

static int check_boundary(const Stage &stage, const Trace &large, const Trace &uneven,
			  const Trace &dense, int64_t start)
{
	const int64_t hidden = stage.hidden, tokens = static_cast<int64_t>(large.kept.size());
	int64_t t, sets = 0;

	for (t = std::max<int64_t>(start - 4, 0); t < std::min(start + 12, tokens); t++) {
		const std::vector<uint8_t> &kept = large.kept[static_cast<size_t>(t)];
		const int64_t rejected = std::count(kept.begin(), kept.end(), 0) / stage.ratio;
		const int64_t pools = (t + 1) / stage.ratio;

		printf("QSA position=%lld pools=%lld selected=%lld rejected=%lld tail=%lld "
		       "dense_difference=%.3g\n", static_cast<long long>(t),
		       static_cast<long long>(pools), static_cast<long long>(pools - rejected),
		       static_cast<long long>(rejected), static_cast<long long>((t + 1) % stage.ratio),
		       check_difference(large.out, dense.out, t, t + 1, hidden));
	}
	for (t = 0; t < tokens; t++)
		sets += large.kept[static_cast<size_t>(t)] != uneven.kept[static_cast<size_t>(t)];

	printf("QSA chunks different_sets=%lld output_difference=%.3g\n", static_cast<long long>(sets),
	       check_difference(large.out, uneven.out, 0, tokens, hidden));
	printf("QSA dense before_boundary=%.3g after_boundary=%.3g\n",
	       check_difference(large.out, dense.out, 0, start, hidden),
	       check_difference(large.out, dense.out, start, tokens, hidden));

	/* Same graph shapes, kernels and mask: not even a rounding may differ. */

	if (check_difference(large.out, dense.out, 0, start, hidden) > 0)
		return SP_RAISE_INT(&ValueError, "a token without rejection differs from dense attention");

	return 0;
}

/** @brief Runs all the checks on loaded stages. @return 0, or -1 with pending error. */

static int check_stages(const Options &opts, const Stage &sparse, const Stage &dense)
{
	const int64_t tokens = opts.tokens, start = sparse.budget + sparse.ratio - 1;
	std::vector<float> rows;
	SelectionOracle oracle;
	Trace large, uneven, full;

	if (tokens <= start)
		return SP_RAISE_INT(&ValueError, "nothing is rejected before %lld tokens",
				    static_cast<long long>(start + 1));

	printf("QSA block=%u ratio=%lld budget=%lld hidden=%lld index=%lldx%lld tokens=%lld seed=%u\n",
	       opts.layer, static_cast<long long>(sparse.ratio), static_cast<long long>(sparse.budget),
	       static_cast<long long>(sparse.hidden), static_cast<long long>(sparse.index_heads),
	       static_cast<long long>(sparse.index_dim), static_cast<long long>(tokens), opts.seed);

	rows = check_rows(static_cast<size_t>(tokens * sparse.hidden), opts.seed);
	if (SelectionOracle::create(&oracle, sparse, opts.paths) < 0 || oracle.add(rows) < 0)
		return -1;

	if (check_sequence(sparse, rows, check_large_chunks(tokens), &oracle, &large) < 0)
		return -1;
	check_print("large", large.report);
	if (check_sequence(sparse, rows, check_uneven_chunks(tokens, sparse.budget, sparse.ratio),
			   &oracle, &uneven) < 0)
		return -1;
	check_print("uneven", uneven.report);
	if (check_sequence(dense, rows, check_large_chunks(tokens), NULL, &full) < 0)
		return -1;

	return check_boundary(sparse, large, uneven, full, start);
}

/** @brief Loads the block and checks it. @return 0, or -1 with pending error. */

static int check_run(const Options &opts)
{
	Stage sparse = {}, dense = {};
	ggml_backend_t backend;
	int rc;

	backend = ggml_backend_cpu_init();
	if (!backend)
		return SP_RAISE_INT(&RuntimeError, "cannot start the CPU backend");
	ggml_backend_cpu_set_n_threads(backend, static_cast<int>(opts.threads));

	rc = Stage::create(&sparse, backend, opts.paths, opts.layer);
	if (!rc)
		rc = Stage::create(&dense, backend, opts.paths, opts.layer);
	if (!rc && !sparse.ratio)
		rc = SP_RAISE_INT(&ValueError, "block %u has dense attention", opts.layer);
	if (!rc) {
		/* A ratio of 0 is the dense attention of the same weights. */

		dense.ratio = 0;
		rc = check_stages(opts, sparse, dense);
	}

	sparse.close();
	dense.close();
	ggml_backend_free(backend);

	return rc;
}

}

/** @brief Checks the selection. The status is 0 if it is right, 1 otherwise. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::attention::Options opts;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-qsa-check --shard FILE ... [--layer N] [--tokens N] [--seed N] [--threads N]\n");
		return 0;
	}
	if (snr::attention::check_options(argc, argv, &opts) < 0 || snr::attention::check_run(opts) < 0) {
		fprintf(stderr, "SNR: %s\n", sp_err_format());
		return 1;
	}
	printf("QSA verdict=PASS scope=selection oracle=scalar\n");

	return 0;
}
