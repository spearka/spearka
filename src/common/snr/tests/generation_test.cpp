/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Checks the generation loop, its stop conditions and its files, with a scripted model. */

#include <common/snr/generation.h>
#include <common/sp_app.h>
#include <common/sp_core.h>

#include <stdlib.h>
#include <sys/stat.h>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>

using snr::generation::Engine;
using snr::generation::generate;
using snr::generation::greedy;
using snr::generation::harness_sample;
using snr::generation::Options;
using snr::generation::Report;
using snr::generation::Stop;

typedef std::vector<float> floats;
typedef std::vector<int32_t> ints;

/* Each letter is a token, from "a" = 0. The last one ends the generation. */

constexpr int32_t vocabulary = 8;
constexpr int32_t eog = 7;

static int failures;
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

/** @brief A model whose next token after each position is given in advance. */

class FakeEngine final : public Engine
{
public:
	ints script;
	ints seen;
	int begun = 0;
	int ended = 0;
	int failing = -1;	/* Position whose step fails. */
	int spoiled = -1;	/* Position whose logits hold a NaN. */
	int resized = -1;	/* Position with one more logit. */
	bool bad_end = false;

	int tokenize(const std::string &text, bool parse_special, ints *tokens) override
	{
		for (char letter : text)
			tokens->push_back(letter - 'a');
		if (parse_special)
			tokens->push_back(eog);

		return 0;
	}

	int begin(void) override
	{
		begun++;
		return 0;
	}

	int step(int32_t token, uint32_t position, floats *logits) override
	{
		const int at = static_cast<int>(position);

		check(position == seen.size(), "a position is skipped or repeated");
		seen.push_back(token);
		if (at == failing)
			return SP_RAISE_INT(&RuntimeError, "scripted failure");

		logits->assign(vocabulary, -1.0f);
		if (position < script.size())
			(*logits)[static_cast<size_t>(script[position])] = 1.0f;
		if (at == spoiled)
			logits->back() = NAN;
		if (at == resized)
			logits->push_back(0);

		return 0;
	}

	int end(void) override
	{
		ended++;
		return bad_end ? SP_RAISE_INT(&OSError, "scripted end") : 0;
	}

	bool is_eog(int32_t token) const override
	{
		return token == eog;
	}

	int piece(int32_t token, std::string *text) const override
	{
		text->push_back(static_cast<char>('a' + token));
		return 0;
	}
};

static std::string path(const char *name)
{
	return root + "/" + name;
}

static std::string read_file(const std::string &name)
{
	std::ifstream file(name, std::ios::binary);

	return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

/** @brief The files of a run. The directory of the outputs holds nothing else. */

struct Files {
	std::string prompt = path("prompt");
	std::string text = path("out/text");
	std::string tokens = path("out/tokens");
	std::string logits = path("out/logits");
	std::string progress = path("out/progress");

	Options options(const std::string &content, unsigned max_new_tokens, unsigned context) const
	{
		Options opts;

		std::ofstream(prompt, std::ios::binary) << content;
		opts.prompt = prompt.c_str();
		opts.sampling = "greedy";
		opts.text = text.c_str();
		opts.tokens = tokens.c_str();
		opts.logits = logits.c_str();
		opts.progress = progress.c_str();
		opts.max_new_tokens = max_new_tokens;
		opts.context = context;

		return opts;
	}
};

static bool outputs_empty(void)
{
	return std::filesystem::is_empty(path("out"));
}

static void outputs_clear(void)
{
	std::filesystem::remove_all(path("out"));
	std::filesystem::create_directory(path("out"));
}

/** @brief Checks a complete run: what the model saw, the three files and the report. */

static void check_run(const std::string &what, const ints &script, unsigned max_new_tokens,
		      unsigned context, const ints &seen, const std::string &text,
		      const std::string &tokens, Stop stop)
{
	const Files files;
	const Options opts = files.options("abc", max_new_tokens, context);
	FakeEngine engine;
	Report report;
	struct stat st;

	engine.script = script;
	check(!opts.check() && !generate(opts, &engine, &report), what);
	check(engine.seen == seen, what + ": wrong tokens decoded");
	check(engine.begun == 1 && engine.ended == 1, what + ": not one sequence");
	check(report.stop == stop && report.prompt_tokens == 3 && report.positions == seen.size() &&
	      report.generated_tokens == seen.size() - 2 && report.vocabulary == vocabulary,
	      what + ": wrong report");

	check(read_file(files.text) == text, what + ": wrong text");
	check(read_file(files.tokens) == tokens, what + ": wrong token file");
	check(read_file(files.logits).size() == seen.size() * vocabulary * sizeof(float),
	      what + ": wrong number of logits");
	check(read_file(files.progress) == std::string(report.generated_tokens, '.'),
	      what + ": wrong liveness ticks");
	for (const std::string &name : {files.text, files.tokens, files.logits, files.progress})
		check(!stat(name.c_str(), &st) && (st.st_mode & 0777) == 0600, what + ": not private");
	check(std::distance(std::filesystem::directory_iterator(path("out")),
			    std::filesystem::directory_iterator()) == 4, what + ": extra files");
	outputs_clear();
}

static void test_stops(void)
{
	const std::string prompt = "prompt 0\nprompt 1\nprompt 2\n";

	/* The script of the positions 0 and 1 must have no effect. */

	check_run("max tokens", {6, 6, 3, 4, 5}, 2, 16, {0, 1, 2, 3}, "de",
		  prompt + "generated 3\ngenerated 4\nstop max_tokens\n", Stop::MAX_TOKENS);
	check_run("end of generation", {eog, eog, 3, eog}, 9, 16, {0, 1, 2, 3}, "d",
		  prompt + "generated 3\ngenerated 7\nstop eog\n", Stop::EOG);
	check_run("context", {6, 6, 3, 4, 5}, 9, 4, {0, 1, 2, 3}, "de",
		  prompt + "generated 3\ngenerated 4\nstop context\n", Stop::CONTEXT);
	check_run("full prompt", {6, 6, 3}, 9, 3, {0, 1, 2}, "d",
		  prompt + "generated 3\nstop context\n", Stop::CONTEXT);
	check_run("end first", {6, 6, eog}, 1, 3, {0, 1, 2}, "",
		  prompt + "generated 7\nstop eog\n", Stop::EOG);
}

static void test_greedy(void)
{
	int32_t token = -1;

	check(!greedy({-3, -1, -2, -1}, &token) && token == 1, "a tie does not give the first token");
	check(greedy({}, &token) == -1 && sp_err_is(&ValueError), "greedy accepts no logits");
	sp_err_clear();
	check(greedy({1, NAN}, &token) == -1 && sp_err_is(&ValueError), "greedy accepts a NaN");
	sp_err_clear();
	check(greedy({1, INFINITY}, &token) == -1 && sp_err_is(&ValueError), "greedy accepts infinity");
	sp_err_clear();
	check(token == 1, "a refused choice changes the token");
}

/** @brief Checks the local sampling stages and a fixed seed end to end. */

static void test_harness_sample(void)
{
	int32_t token = -1;
	const Files files;
	Options opts = files.options("abc", 4, 16);
	FakeEngine engine;
	Report report;
	std::string first;

	check(!harness_sample({2.0f, 1.95f}, {0, 0}, 0.0, 0.0, &token) && token == 1,
	      "repeat penalty before greedy, once per ID");
	check(!harness_sample({-2.0f, -2.05f}, {0}, 0.0, 0.0, &token) && token == 1,
	      "negative repeat penalty");
	check(!harness_sample({0.0f, 0.0f}, {}, 1.0, 0.49, &token) && token == 0,
	      "two equal probabilities, first interval");
	check(!harness_sample({0.0f, 0.0f}, {}, 1.0, 0.5, &token) && token == 1,
	      "two equal probabilities, second interval");
	check(!harness_sample(floats(25, 0.0f), {}, 1.0, 0.999, &token) && token == 15,
	      "top-k 20 then top-p retains 16 equal scores");
	check(!harness_sample({10.0f, 0.0f}, {}, 2.0, 0.999, &token) && token == 0,
	      "top-p before temperature");
	check(harness_sample({1.0f}, {}, NAN, 0.0, &token) < 0 && sp_err_is(&ValueError),
	      "nonfinite temperature accepted");
	sp_err_clear();
	check(harness_sample({1.0f}, {1}, 1.0, 0.0, &token) < 0 && sp_err_is(&ValueError),
	      "invalid history accepted");
	sp_err_clear();
	check(harness_sample({1.0f}, {}, 1.0, 1.0, &token) < 0 && sp_err_is(&ValueError),
	      "invalid random draw accepted");
	sp_err_clear();

	opts.sampling = "harness";
	opts.temperature = "1";
	opts.seed = "42";
	engine.script = {1, 1, 3, 4, 5, 6};
	check(!opts.check() && !generate(opts, &engine, &report), "seeded generation");
	first = read_file(files.tokens);
	check(!first.empty(), "seeded generation gave no tokens");
	outputs_clear();
	engine = FakeEngine();
	engine.script = {1, 1, 3, 4, 5, 6};
	check(!opts.check() && !generate(opts, &engine, &report), "repeat seeded generation");
	check(read_file(files.tokens) == first, "fixed seed is not reproducible");
	outputs_clear();
}

/** @brief Checks that a run fails and leaves no file. */

static void check_failed(const std::string &what, const std::string &prompt, FakeEngine engine,
			 int begun)
{
	const Files files;
	const Options opts = files.options(prompt, 4, 6);
	Report report;

	engine.script = {1, 1, 1, 1, 1, 1};
	check(generate(opts, &engine, &report) == -1 && sp_err(), what + " is accepted");
	sp_err_clear();
	check(engine.begun == begun, what + ": wrong start");
	check(outputs_empty(), what + ": a file was left");
	outputs_clear();
}

static void test_failures(void)
{
	FakeEngine engine;

	check_failed("an empty prompt", "", engine, 0);
	check_failed("a prompt longer than the context", "abcdefg", engine, 0);
	check_failed("a NUL byte", std::string("a\0b", 3), engine, 0);
	check_failed("invalid UTF-8", "a\xff", engine, 0);
	check_failed("a prompt that is too large", std::string(snr::generation::max_prompt_bytes + 1, 'a'), engine, 0);

	engine.failing = 1;
	check_failed("a failed prompt token", "abc", engine, 1);
	engine.failing = 4;
	check_failed("a failed generated token", "abc", engine, 1);
	engine.failing = -1;
	engine.spoiled = 3;
	check_failed("a NaN", "abc", engine, 1);
	engine.spoiled = -1;
	engine.resized = 3;
	check_failed("another vocabulary", "abc", engine, 1);
	engine.resized = -1;
	engine.bad_end = true;
	check_failed("a failed end", "abc", engine, 1);
}

/** @brief Checks that a name that appears during the run is kept, and that nothing is published. */

static void test_occupied(void)
{
	const Files files;
	const Options opts = files.options("abc", 2, 16);
	FakeEngine engine;
	Report report;

	std::ofstream(files.logits) << "keep";
	check(opts.check() == -1 && sp_err_is(&OSError), "an existing output is accepted");
	sp_err_clear();
	check(generate(opts, &engine, &report) == -1 && sp_err_is(&OSError), "a file is overwritten");
	sp_err_clear();
	check(read_file(files.logits) == "keep", "an existing file changed");
	std::filesystem::remove(files.logits);
	check(outputs_empty(), "a part of the outputs was published");
	outputs_clear();
}

/** @brief Parses a command line, then checks it. @return 0, or -1 with pending error. */

static int parse(std::vector<const char *> arguments)
{
	Options opts;
	int used, i = 0;
	const int count = static_cast<int>(arguments.size());

	while (i < count) {
		used = opts.parse(count, const_cast<char **>(arguments.data()), i);
		if (used <= 0)
			return used < 0 ? -1 : SP_RAISE_INT(&ValueError, "unknown option");
		i += used;
	}

	return opts.check();
}

static void test_options(void)
{
	const std::string output = path("out/text");
	const char *const out = output.c_str();
	const std::vector<std::vector<const char *>> refused = {
		{"--prompt-file", "p", "--max-new-tokens", "1", "--context", "1", "--output-text", out},
		{"--prompt-file", "p", "--sampling", "random", "--max-new-tokens", "1", "--context", "1",
		 "--output-text", out},
		{"--prompt-file", "p", "--sampling", "greedy", "--max-new-tokens", "1", "--context", "1"},
		{"--max-new-tokens", "0"},
		{"--max-new-tokens"},
		{"--context", "1048577"},
		{"--max-new-tokens", "4097"},
		{"--context", "4", "--context", "4"},
		{"--prompt-file"},
		{"--prompt-file", "p", "--prompt-file", "p"},
		{"--seed", "1"}
	};
	size_t i;

	check(!parse({"--prompt-file", "p", "--sampling", "harness", "--temperature", "0.25",
		      "--seed", "4294967295", "--max-new-tokens", "1", "--context", "1",
		      "--output-text", out}), "valid harness sampling");
	check(!parse({"--prompt-file", "p", "--sampling", "greedy", "--max-new-tokens", "4096",
		      "--context", "1048576", "--parse-special", "--output-text", out}), "valid options");
	for (i = 0; i < refused.size(); i++) {
		check(parse(refused[i]) == -1 && sp_err_is(&ValueError),
		      "refused options " + std::to_string(i));
		sp_err_clear();
	}
}

SP_PROGRAM int main(void)
{
	char directory[] = "/tmp/snr-generation-test-XXXXXX";
	std::error_code error;

	sp_init();
	if (!mkdtemp(directory)) {
		perror("mkdtemp");
		return 1;
	}
	root = directory;
	outputs_clear();

	test_greedy();
	test_harness_sample();
	test_stops();
	test_failures();
	test_occupied();
	test_options();

	std::filesystem::remove_all(root, error);
	fprintf(stderr, "SNR generation: %d failure(s)\n", failures);

	return failures ? 1 : 0;
}
