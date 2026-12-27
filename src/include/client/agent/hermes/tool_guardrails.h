/* SPDX-License-Identifier: MIT */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Ported from Hermes Agent (https://github.com/NousResearch/hermes-agent),
 * agent/tool_guardrails.py at commit 0cbc6e37 (v0.21.0). Copyright (c) 2025 Nous Research.
 * MIT License: see THIRD_PARTY_NOTICES.md at the repository root.
 *
 * Tool-call loop guardrails.
 *
 * The controller has no side effect: it tracks the tool calls of one turn
 * and returns decisions. The runtime decides whether a decision becomes
 * warning guidance, a synthetic tool result or a controlled halt of the turn.
 *
 * Ported from Hermes Agent (https://github.com/NousResearch/hermes-agent),
 * its agent/tool_guardrails module at commit 0cbc6e37 (v0.21.0), behaviour
 * unchanged; safe_json_loads, a helper of its utils module, lives here too.
 * Copyright (c) 2025 Nous Research. MIT License -- see THIRD_PARTY_NOTICES.md
 * at the repository root.
 */

#ifndef AGENT_HERMES_TOOL_GUARDRAILS_H
#define AGENT_HERMES_TOOL_GUARDRAILS_H

#include <common/sp.h>

class IdenticalCallObservation;
class LoopCapConfig;
class ToolCallGuardrailConfig;
class ToolCallGuardrailController;
class ToolCallSignature;
class ToolGuardrailDecision;
class ValidationObservation;
class ToolRecord;

/**
 * @brief Consecutive identical calls after which the loop notice is added.
 *
 * Same tool, same canonical arguments, same result. Three tolerates one
 * legitimate double check.
 */

#define TOOL_GUARDRAILS_STALL_GUARD_IDENTICAL_CALL_THRESHOLD 3

/**
 * @brief Identical read_file windows in a row that block further reads.
 *
 * Same path, same offset, same limit, unchanged file (mtime and size), and
 * the same successful result. A new window, a changed file or a different
 * path resets the count. Read once from SPEARKA_READ_REPEAT_LIMIT; 5 when
 * the variable is unset, and at least 2.
 */

#define TOOL_GUARDRAILS_READ_BLOCK_AFTER_DEFAULT 5

/**
 * @brief Smallest result, in characters, a reference stub may replace.
 *
 * Below it the stub saves nothing worth the lost locality.
 */

#define TOOL_GUARDRAILS_IDENTICAL_RESULT_STUB_MIN_CHARS 512

/**
 * @brief Identical validation failures without a success that halt the turn.
 *
 * A validation run is an identified check command whose normalized
 * diagnostic (without timestamps, PIDs, elapsed times) repeats despite the
 * mutations made and the other failures seen in between. Every repeat below
 * this count warns; the run that reaches it halts the turn. Read once from
 * SPEARKA_VALIDATION_REPEAT_LIMIT; 5 when the variable is unset, at least 2.
 */

#define TOOL_GUARDRAILS_VALIDATION_HALT_AFTER_DEFAULT 5

/** @brief Distinct recent diagnostics remembered for one validation scope. */

#define TOOL_GUARDRAILS_VALIDATION_MAX_DIAGNOSTICS 8

/** @brief Recent validation scopes remembered within one turn. */

#define TOOL_GUARDRAILS_VALIDATION_MAX_SCOPES 32

/**
 * @brief Caps on the calls of runaway-prone tools within one turn.
 *
 * A ceiling on the total count of a tool in the turn, whatever the calls
 * are and whether hard stops are enabled or not. 0 disables a cap.
 */

class LoopCapConfig {
public:
	int64_t max_web_searches; /**< web_search calls; 50 by default. */
	int64_t max_subagents;    /**< Subagents spawned by delegate_task; 50 by default. */

	/**
	 * @brief Creates the caps with their defaults.
	 *
	 * @return The caps.
	 */

	static LoopCapConfig *create();

	/**
	 * @brief Builds the caps from the "loop_caps" section of the configuration.
	 *
	 * A key that is absent, negative or not a number keeps its default; 0 is
	 * valid and disables the cap.
	 *
	 * @param data  The section; anything but a dict gives the defaults.
	 * @return The caps.
	 */

	static LoopCapConfig *from_mapping(const sp_val *data);
};

/**
 * @brief Thresholds of the per-turn tool-call loop detection.
 *
 * Warnings never prevent a tool from running. Hard stops are opt-in for the
 * interactive platforms and on by default for the unattended ones, where
 * nobody can interrupt a model that ignores the warnings.
 */

class ToolCallGuardrailConfig {
public:
	bool warnings_enabled;                  /**< true by default. */
	bool hard_stop_enabled;                 /**< false by default. */
	bool non_interactive_hard_stop_enabled; /**< true by default. */
	int64_t exact_failure_warn_after;       /**< 2 by default. */
	int64_t exact_failure_block_after;      /**< 5 by default. */
	int64_t same_tool_failure_warn_after;   /**< 3 by default. */
	int64_t same_tool_failure_halt_after;   /**< 8 by default. */
	int64_t no_progress_warn_after;         /**< 2 by default. */
	int64_t no_progress_block_after;        /**< 5 by default. */
	const Set *idempotent_tools;  /**< tool_guardrails_idempotent_tool_names(). */
	const Set *mutating_tools;    /**< tool_guardrails_mutating_tool_names(). */
	LoopCapConfig *loop_caps;      /**< Never NULL. */

	/**
	 * @brief Creates the thresholds with their defaults.
	 *
	 * @return The configuration.
	 */

	static ToolCallGuardrailConfig *create();

	/**
	 * @brief Builds the thresholds from the "tool_loop_guardrails" configuration section.
	 *
	 * Thresholds are read from the "warn_after" and "hard_stop_after" sub-dicts
	 * (keys "exact_failure", "same_tool_failure", "idempotent_no_progress"), then
	 * from the flat keys named as the fields; a value below 1 keeps the default.
	 * On a platform that is neither interactive ("cli", "tui", "desktop", "acp")
	 * nor a supervised task loop ("subagent", "api_server"), hard stops are
	 * forced on unless non_interactive_hard_stop_enabled is false.
	 *
	 * @param data      The section; anything but a dict gives the defaults.
	 * @param platform  Name of the platform the session runs on; may be NULL.
	 * @return The configuration.
	 */

	static ToolCallGuardrailConfig *from_mapping(const sp_val *data,
							       const char *platform);
};

/**
 * @brief What observing one completed call gives the stall guards.
 *
 * Both may be set for the same call: the stub replaces the result and the
 * notice is appended after it.
 */

class IdenticalCallObservation {
public:
	const char *notice; /**< Loop notice to append after the result; NULL for none. */
	const char *stub;   /**< Reference that replaces a duplicate result; NULL for none. */
	bool blocked;       /**< true when a read_file call was blocked, never a success. */
	sp_val *observation; /**< Structured next_offset/next_action of a blocked or advised read;
			      *  NULL for none. */

	/**
	 * @brief Creates an observation with neither notice nor stub.
	 *
	 * @return The observation.
	 */

	static IdenticalCallObservation *create();
};

/**
 * @brief What one observed call gave the validation guard.
 *
 * The status distinguishes a real execution from a refusal or a run that
 * never completed, so neither is counted as a failure of the check. The exit
 * code and the diagnostic are the real ones, on the run that halts too.
 */

class ValidationObservation {
public:
	bool tracked;           /**< true when the call is a validation run. */
	bool executed;          /**< true when the command actually ran and exited. */
	bool success;           /**< true when it exited 0 and the status is its own. */
	int64_t count;          /**< Failures of this scope with this diagnostic since its
				 *   last success, as far as the history goes. */
	int64_t exit_code;      /**< Real exit code, or -1 when nothing was executed. */
	const char *status;     /**< "untracked", "refused", "not_executed", "executed" or
				 *   "inconclusive" (a possibly masked exit 0). */
	const char *diagnostic; /**< Normalized diagnostic, or NULL. */
	ToolGuardrailDecision *decision; /**< A "warn" or a "halt"; NULL for none. */

	/**
	 * @brief Creates an observation with nothing observed.
	 *
	 * @return The observation.
	 */

	static ValidationObservation *create();
};

/** @brief Stable, non-reversible identity of a tool name and its canonical arguments. */

class ToolCallSignature {
public:
	const char *tool_name;
	const char *args_hash; /**< SHA-256 of the canonical arguments, in hexadecimal. */

	/**
	 * @brief Creates a signature from its two fields.
	 *
	 * @param tool_name  Name of the tool.
	 * @param args_hash  Hash of its canonical arguments.
	 * @return The signature.
	 */

	static ToolCallSignature *create(const char *tool_name, const char *args_hash);

	/**
	 * @brief Computes the signature of a call.
	 *
	 * @param tool_name  Name of the tool.
	 * @param args       Parsed arguments; None reads as an empty dict.
	 * @return The signature; NULL with a pending error on failure.
	 * @exception TypeError when args is neither None, an empty value nor a dict.
	 */

	static ToolCallSignature *from_call(const char *tool_name, const sp_val *args);

	/**
	 * @brief The signature as public metadata, without the argument values.
	 *
	 * @return A dict with "tool_name" and "args_hash".
	 */

	sp_val *to_metadata() const;

	/**
	 * @brief Whether two signatures name the same call.
	 *
	 * @param a  A signature, or NULL.
	 * @param b  A signature, or NULL.
	 * @return true when both fields are equal, or both signatures are NULL.
	 */

	static bool eq(const ToolCallSignature *a, const ToolCallSignature *b);
};

/** @brief Decision of the guardrail controller about one tool call. */

class ToolGuardrailDecision {
public:
	const char *action;    /**< "allow", "warn", "block" or "halt"; "allow" by default. */
	const char *code;      /**< Reason, e.g. "same_tool_failure_halt"; "allow" by default. */
	const char *message;   /**< Guidance for the model; "" by default. */
	const char *tool_name; /**< "" by default. */
	int64_t count;         /**< Occurrences that led to the decision. */
	ToolCallSignature *signature; /**< NULL when none. */

	/**
	 * @brief Creates a decision that allows the call, with the default fields.
	 *
	 * @return The decision.
	 */

	static ToolGuardrailDecision *create();

	/**
	 * @brief Whether the tool may run: the action is "allow" or "warn".
	 *
	 * @return true when the call is not refused.
	 */

	bool allows_execution() const;

	/**
	 * @brief Whether the turn must stop: the action is "block" or "halt".
	 *
	 * @return true for a hard stop.
	 */

	bool should_halt() const;

	/**
	 * @brief The decision as metadata.
	 *
	 * @return A dict with "action", "code", "message", "tool_name", "count" and,
	 *         when there is a signature, "signature".
	 */

	sp_val *to_metadata() const;
};

/**
 * @brief Controller of the repeated failed or non-progressing calls of a turn.
 *
 * Only config is meant to be read from outside; the rest is the state that
 * ToolCallGuardrailController::reset_for_turn() clears. The dicts keyed by
 * signature use a string made of the tool name and the arguments hash.
 */

class ToolCallGuardrailController {
public:
	ToolCallGuardrailConfig *config;
	sp_val *exact_failure_counts;     /**< Signature to its count of failures. */
	sp_val *same_tool_failure_counts; /**< Tool name to its count of failures. */
	sp_val *progress_since_failure;   /**< Signature to "a mutation landed since". */
	sp_val *no_progress;              /**< Signature to [result hash, repeat count]. */
	ToolGuardrailDecision *halt_decision; /**< Blocking decision of the turn. */
	ToolCallSignature *identical_streak_sig; /**< Call of the current streak. */
	const char *identical_streak_result_hash;
	int64_t identical_streak_count;
	const char *identical_streak_first_call_id; /**< Call that carries the full result. */

	/*
	 * The read_file window streak: the resolved path, offset and limit of the
	 * window being repeated, the identity of the file it was read from, and
	 * how many identical windows have come back in a row.
	 */

	char *read_window_path;
	int64_t read_window_offset;
	int64_t read_window_limit;
	char *read_window_identity; /**< mtime and size of the file, or its own signature. */
	int64_t read_window_count;
	const char *read_window_result_hash; /**< Result hash of the window being repeated. */
	int64_t turn_web_search_count;
	int64_t turn_subagent_count;

	/*
	 * The validation guard: for each check and scope, a dict from the hash
	 * of a recent diagnostic to its count of failures, both levels bounded
	 * and oldest first. Neither a mutation nor another diagnostic resets a
	 * count; only a real success of the scope or a new turn does.
	 */

	sp_val *validation_checks;

	/**
	 * @brief Forgets everything observed: counts, streak, halt decision and caps.
	 *
	 * Called at the start of every turn, which is what makes the limits apply
	 * within one turn rather than over the session.
	 *
	 */

	void reset_for_turn();

	/**
	 * @brief The blocking decision reached in this turn.
	 *
	 * @return The last block or halt decision; NULL when there is none.
	 */

	ToolGuardrailDecision *halt() const;

	/**
	 * @brief Decides whether a call may run.
	 *
	 * The per-turn caps on web_search and on the subagents spawned by
	 * delegate_task come first and count the call when they let it through.
	 * With hard stops enabled, a call is then blocked when it already failed
	 * exact_failure_block_after times with these arguments and nothing landed
	 * since, or when an idempotent call already returned the same result
	 * no_progress_block_after times.
	 *
	 * @param tool_name  Name of the tool about to run.
	 * @param args       Its parsed arguments; anything but a dict reads as {}.
	 * @return An "allow" or a "block" decision, never NULL.
	 */

	ToolGuardrailDecision *before_call(const char *tool_name, const sp_val *args);

	/**
	 * @brief Records the outcome of a call and decides what to tell the model.
	 *
	 * A failure counts for its exact arguments and for its tool; a mutation that
	 * landed in between restarts the exact count, the retry being a new attempt.
	 * A success clears the counts of the call, and an idempotent call that
	 * returns the same result again counts as no progress. Gives a "halt" when
	 * hard stops are enabled and a tool that is not failure tolerant failed
	 * same_tool_failure_halt_after times, a "warn" from the warning thresholds
	 * on, "allow" otherwise.
	 *
	 * @param tool_name  Name of the tool that ran.
	 * @param args       Its parsed arguments; anything but a dict reads as {}.
	 * @param result     Its result text; may be NULL.
	 * @param failed     Whether the call failed, as a bool value; None lets
	 *                   tool_guardrails_classify_tool_failure() decide.
	 * @return The decision, never NULL.
	 */

	ToolGuardrailDecision *after_call(const char *tool_name, const sp_val *args,
					  const char *result, const sp_val *failed);

	/**
	 * @brief Tracks the consecutive identical calls: loop notice and duplicate stub.
	 *
	 * The streak is the run of calls with the same tool, the same canonical
	 * arguments and the same result; any other call or a changed result restarts
	 * it. From TOOL_GUARDRAILS_STALL_GUARD_IDENTICAL_CALL_THRESHOLD on, a tool
	 * that is not repeatable gets the notice, and with hard stops enabled a
	 * streak of no_progress_block_after sets the halt decision. From the second
	 * call on, a result of TOOL_GUARDRAILS_IDENTICAL_RESULT_STUB_MIN_CHARS or
	 * more that did not fail gets a stub that refers to the first one; pollers
	 * are stubbed too. The call itself always ran: only what enters the context
	 * is deduplicated.
	 *
	 * @param tool_name     Name of the tool that ran.
	 * @param args          Its parsed arguments; anything but a dict reads as {}.
	 * @param result        Its result text; NULL (a result that is not a plain
	 *                      string) never forms a streak.
	 * @param tool_call_id  Identifier of the call; "" or NULL when unknown.
	 * @param failed        Whether the call failed: a failure is never stubbed.
	 * @return The observation, never NULL.
	 */

	IdenticalCallObservation *observe_call(const char *tool_name, const sp_val *args,
					       const char *result, const char *tool_call_id,
					       bool failed);

	/**
	 * @brief Tracks the consecutive identical read_file windows: block when they repeat.
	 *
	 * A read_file window is (path, offset, limit, file identity). The identity is the
	 * mtime and size of the resolved path when known, and the file's own signature
	 * otherwise; an unknown identity never counts toward the block, so a read whose
	 * stat failed is always allowed. The first repeat of an identical window advises
	 * with the structured next_offset when the result was truncated; from
	 * tool_guardrails_read_block_after() the call is blocked with a structured
	 * observation that distinguishes the block from a success. Any change of window,
	 * file or result resets the count; a failed or refused read never counts.
	 *
	 * @param tool_name  Name of the tool that ran; only "read_file" is tracked.
	 * @param args       Its parsed arguments; anything but a dict reads as {}.
	 * @param result     Its result text; NULL (a result that is not a plain
	 *                   string) never forms a streak.
	 * @param resolved   The resolved path the read used; NULL when refused.
	 * @param ok         Whether the call succeeded and was not refused.
	 * @param block_after  Identical windows in a row that block the read.
	 * @return The observation, never NULL; its blocked flag is true only for a
	 *         blocked read_file call.
	 */

	IdenticalCallObservation *observe_read(const char *tool_name, const sp_val *args,
					       const char *result, const char *resolved, bool ok,
					       int64_t block_after);

	/**
	 * @brief Tracks the validation runs: warn, then halt a sterile repetition.
	 *
	 * A validation run is a terminal call that
	 * tool_guardrails_is_validation_command() identifies. A run that failed
	 * with the same normalized diagnostic as a recent one of the same scope
	 * keeps counting, whatever mutation or other failure came in between; a
	 * new diagnostic counts 1. A real success clears its own scope only. A
	 * refused call, one that never completed and a possibly masked exit 0
	 * leave the history as it is.
	 *
	 * The scope is the effective directory and the command, without a known
	 * time limit, degree of parallelism or directory stamp. An ambiguous
	 * compound command is its exact text.
	 *
	 * @param record  Record of the call, as the host left it; not modified.
	 * @return The observation, never NULL.
	 */

	ValidationObservation *observe_validation(const ToolRecord *record);

	/**
	 * @brief Creates a controller, ready for a turn.
	 *
	 * @param config  Thresholds; NULL takes the defaults.
	 * @return The controller.
	 */

	static ToolCallGuardrailController *create(ToolCallGuardrailConfig *config);
};

/**
 * @brief Identical successful read_file windows in a row that block the read.
 *
 * Read once from SPEARKA_READ_REPEAT_LIMIT; TOOL_GUARDRAILS_READ_BLOCK_AFTER_DEFAULT
 * when the variable is unset, and at least 2.
 *
 * @return The limit.
 */

int64_t tool_guardrails_read_block_after();

/**
 * @brief Identical validation failures without a success that halt the turn.
 *
 * Read once from SPEARKA_VALIDATION_REPEAT_LIMIT;
 * TOOL_GUARDRAILS_VALIDATION_HALT_AFTER_DEFAULT when the variable is unset,
 * and at least 2.
 *
 * @return The limit.
 */

int64_t tool_guardrails_validation_halt_after();

/**
 * @brief Replaces the stamp of a dated build or validation directory.
 *
 * Only a name that starts with "build" or "validate" and carries a date and a
 * time is recognized. The rest of the name is kept, since it may name a
 * configuration.
 *
 * @param path  A path, or a text holding some; may be NULL.
 * @return The text with each stamp replaced; NULL gives NULL.
 */

char *tool_guardrails_normalize_dated_dir(const char *path);

/**
 * @brief Normalizes the volatile metadata of a diagnostic.
 *
 * Only the recognized volatile forms are replaced, and never the rest of
 * the text: a dated build or validation directory
 * (validate-maintenance-YYYYMMDD-HHMMSS-PID), an ISO-8601 timestamp, a
 * labelled process id and an elapsed time in fractional seconds. Two
 * diagnostics that differ only by these are the same diagnostic; a different
 * error, phase or scope stays different.
 *
 * @param text  The diagnostic text; may be NULL.
 * @return The normalized text; NULL gives NULL.
 */

char *tool_guardrails_normalize_diagnostic(const char *text);

/**
 * @brief Whether a terminal command identifies a validation run.
 *
 * Conservative: only a test runner, a build or a validation script in command
 * position. Any other command, one that merely names them included, is left
 * to the ordinary failure guards.
 *
 * @param command  The shell command text; may be NULL.
 * @return true when the command is one of these checks.
 */

bool tool_guardrails_is_validation_command(const char *command);

/**
 * @brief Parses JSON without failing.
 *
 * @param text  JSON text; may be NULL.
 * @param dflt  Value returned when the text does not parse.
 * @return The parsed value (a JSON null gives None), or dflt.
 */

sp_val *tool_guardrails_safe_json_loads(const char *text, sp_val *dflt);

/**
 * @brief The read-only tools whose repeated identical result is no progress.
 *
 * @return The set, which must not be modified.
 */

const Set *tool_guardrails_idempotent_tool_names(void);

/**
 * @brief The tools that change state; never treated as idempotent.
 *
 * @return The set, which must not be modified.
 */

const Set *tool_guardrails_mutating_tool_names(void);

/**
 * @brief The tools that are legitimately called again with the same arguments.
 *
 * Background-process management: an unchanged answer is a normal poll.
 *
 * @return The set, which must not be modified.
 */

const Set *tool_guardrails_stall_guard_repeatable_tools(void);

/**
 * @brief The tools whose failure is an ordinary outcome of legitimate work.
 *
 * A red test run, a failing build during a fix loop, a page that times out.
 * The count of failures of different commands never halts them.
 *
 * @return The set, which must not be modified.
 */

const Set *tool_guardrails_failure_tolerant_tool_names(void);

/**
 * @brief The tools whose success makes the next identical retry a new attempt.
 *
 * @return The set, which must not be modified.
 */

const Set *tool_guardrails_progress_reset_tool_names(void);

/**
 * @brief Whether a tool is exempt from the identical-call loop notice.
 *
 * The tools of tool_guardrails_stall_guard_repeatable_tools() and the pollers
 * named by convention, whose name ends with "_get_result" or "_poll".
 *
 * @param tool_name  Name of the tool.
 * @return true for a tool that may be repeated unchanged.
 */

bool tool_guardrails_is_stall_guard_repeatable(const char *tool_name);

/**
 * @brief The canonical JSON of parsed tool arguments: sorted keys, compact.
 *
 * @param args  Parsed arguments.
 * @return The JSON text; NULL with a pending error on failure.
 * @exception TypeError when args is not a dict.
 */

char *tool_guardrails_canonical_tool_args(const sp_val *args);

/**
 * @brief Classifies a tool result as a failure, as the user-visible error tag does.
 *
 * A fallback for the callers that were not told whether the call failed. A
 * file mutation that landed is a success. For "terminal" only a non-zero
 * "exit_code" fails; "memory" fails when full; otherwise a result that
 * starts with "Error", or whose first 500 characters hold an "error" or
 * "failed" JSON key, fails.
 *
 * @param tool_name  Name of the tool that ran.
 * @param result     Its result text; NULL gives a success.
 * @param suffix     Receives the tag (" [exit 2]", " [full]", " [error]") or
 *                   "" for a success; may be NULL.
 * @return true when the result is a failure.
 */

bool tool_guardrails_classify_tool_failure(const char *tool_name, const char *result,
					    const char **suffix);

/**
 * @brief The tool message content that stands for a blocked call.
 *
 * @param decision  The blocking decision.
 * @return JSON text with "error" (the message) and "guardrail" (the metadata).
 */

char *tool_guardrails_toolguard_synthetic_result(const ToolGuardrailDecision *decision);

/**
 * @brief Appends the guidance of a decision to a tool result.
 *
 * Only for a "warn" or a "halt" that carries a message.
 *
 * @param result    Content of the tool result; NULL reads as "".
 * @param decision  The decision.
 * @return The result followed by the bracketed guidance, or result itself.
 */

const char *
tool_guardrails_append_toolguard_guidance(const char *result,
					  const ToolGuardrailDecision *decision);

#endif
