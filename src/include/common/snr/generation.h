/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Local generation of one sequence, one token at a time, whatever computes the logits. */

#ifndef SNR_GENERATION_H
#define SNR_GENERATION_H

#include <common/sp_core.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace snr::generation {

/* The largest supported generation context and independent output cap. */

constexpr unsigned max_context = 8192;
constexpr unsigned max_generated_tokens = 4096;
constexpr size_t max_prompt_bytes = 65536;

/** @brief Why a generation ended. */

enum class Stop {
	NONE,
	EOG,
	MAX_TOKENS,
	CONTEXT
};

/**
 * @brief The options that the client and the reference share.
 *
 * All the files are local. The outputs are new files of mode 0600, and each one is optional.
 */

struct Options {
	const char *prompt = NULL;	/* UTF-8 text. */
	const char *sampling = NULL;	/* "greedy" or "harness". */
	const char *temperature = NULL;	/* Harness temperature, 0 to 2. */
	const char *seed = NULL;	/* Optional unsigned 32-bit seed. */
	const char *text = NULL;	/* Generated text. */
	const char *tokens = NULL;	/* Token ids and stop reason. */
	const char *logits = NULL;	/* FP32 logits of every decoded position. */
	const char *progress = NULL;	/* Local opaque byte per selected token. */
	const char *prefill_progress = NULL;	/* Local opaque byte per completed input position. */
	unsigned max_new_tokens = 0;
	unsigned context = 0;
	bool parse_special = false;

	/**
	 * @brief Parses one option.
	 * @param index  Its place in argv.
	 * @return The number of arguments used, 0 if the option is unknown, or -1 with pending error.
	 * @exception ValueError if the option is repeated, or its value missing or invalid.
	 */

	int parse(int argc, char **argv, int index);

	/**
	 * @brief Checks that the options are complete and the output names free.
	 * @return 0, or -1 with pending error.
	 * @exception ValueError if a required option is missing.
	 * @exception OSError if an output exists.
	 */

	int check(void) const;
};

/** @brief The options above, for a usage message. */

extern const char *const usage;

/** @brief The tokenizer and the model behind a generation. They hold the state of the sequence. */

class Engine
{
protected:
	~Engine() = default;

public:
	/** @brief Gives the tokens of the prompt. @return 0, or -1 with pending error. */

	virtual int tokenize(const std::string &text, bool parse_special,
			     std::vector<int32_t> *tokens) = 0;

	/** @brief Starts the sequence, once the prompt is accepted. @return 0, or -1 with pending error. */

	virtual int begin(void) = 0;

	/**
	 * @brief Decodes one token and gives the logits after it.
	 * @param position  Position of the token, from 0, without a gap.
	 * @return 0, or -1 with pending error. The sequence cannot go on after an error.
	 */

	virtual int step(int32_t token, uint32_t position, std::vector<float> *logits) = 0;

	/** @brief Largest prefill batch supported by this engine (one by default). */

	virtual unsigned prefill_batch(void) const { return 1; }

	/**
	 * @brief Decodes contiguous prompt tokens. Only requested logits are required.
	 * @param all  Every position needs logits for an independent comparison.
	 * @param last The final position needs logits for sampling.
	 */

	virtual int prefill(const std::vector<int32_t> &tokens, uint32_t position, bool all, bool last,
			    std::vector<std::vector<float>> *logits);

	/** @brief Ends the sequence. The outputs exist only if it succeeds. @return 0, or -1 with pending error. */

	virtual int end(void) = 0;

	/** @brief Tells whether the model metadata say that a token ends the generation. */

	virtual bool is_eog(int32_t token) const = 0;

	/** @brief Appends the bytes of a token, none for a control token. @return 0, or -1 with pending error. */

	virtual int piece(int32_t token, std::string *text) const = 0;
};

/** @brief What a generation did, without any token or text. */

struct Report {
	size_t prompt_tokens = 0;
	size_t generated_tokens = 0;
	size_t positions = 0;		/* Decoded tokens. The last generated one is not decoded. */
	size_t vocabulary = 0;
	Stop stop = Stop::NONE;
	double prefill_ms = 0;
	double decode_ms = 0;

	/** @brief Prints one line to stderr. */

	void print(const char *program) const;
};

/**
 * @brief Gives the index of the largest logit, the first one in case of a tie.
 * @return 0, or -1 with pending error.
 * @exception ValueError if there is no logit, or one is not finite.
 */

int greedy(const std::vector<float> &logits, int32_t *token);

/**
 * @brief Local harness sampling: last 64 tokens, repeat penalty 1.05,
 * top-k 20, top-p 0.8, and temperature. A temperature of zero selects
 * the largest penalized logit. No token or random state leaves the client.
 * @param uniform  One random draw in [0, 1), independent of the logits.
 * @return 0, or -1 with pending ValueError for invalid inputs.
 */

int harness_sample(const std::vector<float> &logits, const std::vector<int32_t> &history,
		   double temperature, double uniform, int32_t *token);

/**
 * @brief Decodes the prompt, then generates until the first stop condition.
 *
 * In this order: an end-of-generation token, max_new_tokens, a full context. The outputs appear
 * together, after Engine::end(), or not at all. The optional progress file is
 * separate from the results: it carries only the count of selected tokens.
 * A separate optional prefill progress file counts completed input positions.
 *
 * @param opts  Options accepted by Options::check().
 * @return 0, or -1 with pending error and no output.
 * @exception ValueError if the prompt or a result is invalid.
 * @exception OSError if a file cannot be read or written, or an output exists.
 */

int generate(const Options &opts, Engine *engine, Report *report);

}

#endif
