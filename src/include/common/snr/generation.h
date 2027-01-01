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

constexpr unsigned max_context = 1048576;
constexpr unsigned max_generated_tokens = 4096;
constexpr size_t max_prompt_bytes = 8 * 1024 * 1024;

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

	int check(bool session = false) const;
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

	/** @brief Maximum draft length. A trial verifies the pending token plus
	 * proposed successors. Rollback keeps only the pending token evaluated. */
	virtual unsigned draft_limit() const { return 0; }
	virtual int verify(const std::vector<int32_t> &, uint32_t, std::vector<std::vector<float>> *)
	{
		return SP_RAISE_INT(&ValueError, "this engine cannot verify a draft");
	}
	virtual int rollback(uint32_t)
	{
		return SP_RAISE_INT(&ValueError, "this engine cannot roll back a draft");
	}

	/** @brief Largest prefill batch supported by this engine (one by default). */

	virtual unsigned prefill_batch(void) const { return 1; }
	/** @brief Capacity at a position; stateful engines may preserve checkpoint boundaries. */
	virtual unsigned prefill_limit(uint32_t position) const { (void) position; return prefill_batch(); }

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

/**
 * @brief Gives the first position where the tokens differ, or tokens.size() when they share a
 * prefix.
 */

size_t common_prefix(const std::vector<int32_t> &kept, const std::vector<int32_t> &fresh);

/** @brief Result of one resumed generation, without any text. */

struct ResumeResult {
	size_t shared = 0;	/* Positions where the kept and the new tokens agree. */
	size_t evaluated = 0;	/* Absolute end of the evaluated prefix. */
	double prefill_ms = 0;
	double decode_ms = 0;
	std::vector<float> last_logits; /* The last selection row, for local comparison. */
	bool resumed = false;	/* False when nothing ran: the caller must start a new session. */
	std::vector<int32_t> chosen;	/* Tokens selected from the first new position on. */
	Stop stop = Stop::NONE;
};

/**
 * @brief Generates the continuation of a prompt on a session that keeps its state.
 *
 * The session evaluated the positions 0 to kept.size() - 1 with the tokens of kept, and its
 * history stops at the last selected non-EOG token: kept therefore holds only the tokens that
 * were actually evaluated. The new prompt is fresh; the two share a prefix of shared positions.
 * The state can be reused only when shared equals kept.size() and fresh is longer: the engine
 * then runs exactly the positions that generation_run() would run, starting at position
 * kept.size(), and only the new suffix in batches. In every other case nothing runs, resumed
 * stays false, and the caller must start a new session.
 *
 * Each sampled position is the last prefill row and every decode row, as in generation_run().
 * A token that ends the generation is selected but never evaluated, so it is among chosen when
 * it stopped the generation and not evaluated again: the caller appends chosen to its history.
 *
 * @param opts    Options whose sampling and context apply; no output file is written.
 * @param engine  The engine, already connected, with the state of the session.
 * @param kept    Tokens evaluated so far, from position 0; empty for the first request.
 * @param fresh   Tokens of the new prompt, from position 0.
 * @param result  Receives the shared prefix, the chosen tokens and the stop reason.
 * @return 0, or -1 with pending error.
 */

int resume(const Options &opts, Engine *engine, const std::vector<int32_t> &kept,
	   const std::vector<int32_t> &fresh, ResumeResult *result, int progress = -1);

/**
 * @brief Reads a prompt file: 1 to max_prompt_bytes bytes of UTF-8 without a NUL.
 * @return 0, or -1 with pending error. The errors never quote its text.
 * @exception ValueError if it is not a regular file of a valid size.
 * @exception OSError if it cannot be read.
 */

int read_prompt(const char *path, std::string *text);

}

#endif
