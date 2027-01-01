/* SPDX-License-Identifier: GPL-2.0 */
/* Copyright (C) 2026 heig-vd */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Native SNR review and bounded repair of attributed turn evidence. */
#ifndef SUPERVISOR_LOCAL_SUPERVISOR_REVIEW_H
#define SUPERVISOR_LOCAL_SUPERVISOR_REVIEW_H
#include <common/sp.h>
class ModelInference;

/** @brief The configured native inference is not usable. */
SP_EXC_DECLARE(ReviewConfigError);
/**
 * @brief Bounds of one review, in characters.
 *
 * The prompt is cut from the front (evidence first, objective last, so the
 * objective survives), and every tool result shown to the model is cut to
 * RESULT_CHARS with the cut said out loud.
 */

#define LOCAL_SUPERVISOR_REVIEW_MAX_PROMPT_CHARS 24000
#define LOCAL_SUPERVISOR_REVIEW_RESULT_CHARS 6000
#define LOCAL_SUPERVISOR_REVIEW_MAX_CITATIONS 8
#define LOCAL_SUPERVISOR_REVIEW_MAX_CITATION_CHARS 200
#define LOCAL_SUPERVISOR_REVIEW_MAX_RATIONALE_CHARS 2000

/**
 * @brief The three verdicts a reviewer may return.
 *
 * @return "pass", "fail", "ambiguous", in that order.
 */

const Strv *local_supervisor_review_verdicts(void);

/**
 * @brief The endpoint did not give a usable answer.
 *
 * Down, timed out, or answered something unusable. Never retried and never
 * sent elsewhere: the caller treats it as "no verdict".
 */

SP_EXC_DECLARE(ReviewUnavailable);

/**
 * @brief Bound, in characters, of one corrective instruction an architect returns.
 */

#define LOCAL_SUPERVISOR_REVIEW_MAX_REPAIR_INSTRUCTION_CHARS 2000

/**
 * @brief The two actions an architect may decide.
 *
 * @return "retry", "stop", in that order.
 */

const Strv *local_supervisor_review_repair_actions(void);

/**
 * @brief Judges one finished turn: what the supervisor's reviewer calls.
 *
 * @param ctx       The pointer returned with the function.
 * @param plan      The operator's plan.
 * @param item      The plan entry of the item under review.
 * @param evidence  The attributed evidence of the turn, as a dict.
 * @return The verdict dict ("verdict", "reviewer", then "rationale", "citations" or "reason");
 *         NULL with a pending error when no verdict could be had. A NULL without a pending
 *         error is a malformed verdict: test sp_err().
 * @exception ReviewUnavailable when the endpoint gave no usable answer.
 */

typedef sp_val *(*local_supervisor_review_evaluate_fn)(void *ctx, const sp_val *plan,
							const sp_val *item,
							const sp_val *evidence);

/**
 * @brief Decides one bounded recovery: what the supervisor's repair step calls.
 *
 * @param ctx       The pointer returned with the function.
 * @param plan      The operator's plan.
 * @param item      The plan entry of the failed item.
 * @param evidence  The attributed evidence of the failed turn, as a dict.
 * @param attempt   Number of the attempt this decision would authorize.
 * @return The corrective instruction; NULL without a pending error to decline (test
 *         sp_err()), NULL with one when the architect is unavailable.
 * @exception ReviewUnavailable when the endpoint gave no usable decision.
 */

typedef const char *(*local_supervisor_review_repair_fn)(void *ctx, const sp_val *plan,
							  const sp_val *item,
							  const sp_val *evidence, int64_t attempt);

/**
 * @brief Builds the review prompt: the turn's evidence, then the objective.
 *
 * The evidence comes first because a prompt over the bound is cut from the
 * front: the objective and the acceptance criteria always survive. Every
 * part is labelled as data that carries no authority.
 *
 * @param item      The plan entry: "message", "accepts".
 * @param evidence  Evidence dict of the turn.
 * @return The prompt, of at most LOCAL_SUPERVISOR_REVIEW_MAX_PROMPT_CHARS characters.
 */

char *local_supervisor_review_build_prompt(const sp_val *item, const sp_val *evidence);

/**
 * @brief Validates the model's answer as a structured verdict.
 *
 * A fenced JSON block is accepted, as is one object surrounded by prose. A
 * verdict outside the three values, a pass that cites nothing and a pass
 * citing a tool the turn never recorded are downgraded to "ambiguous".
 *
 * @param text            The model's answer.
 * @param recorded_tools  Names of the tools the turn recorded; NULL for none.
 * @return The verdict dict, "reviewer" being "model"; NULL with a pending error.
 * @exception ReviewUnavailable when the answer carries no JSON object.
 */

sp_val *local_supervisor_review_parse_verdict(const char *text,
					      const Strv *recorded_tools);
/**
 * @brief Replaces obvious credential formats by "[redacted]", best effort.
 *
 * What survives is not declared safe: the text may still carry confidential
 * data no pattern recognises.
 *
 * @param text  The text; NULL reads as "".
 * @return The redacted text.
 */

char *local_supervisor_review_redact_secrets(const char *text);

/**
 * @brief Builds the architect's prompt: the failure, bounded evidence, the objective.
 *
 * The projection is minimal: why the attempt ended, which attempt failed
 * and which one the decision authorizes, the failed turn's evidence with
 * obvious credentials redacted, then the operator's own item, acceptance
 * criteria and tool budget.
 *
 * @param item      The plan entry of the failed item.
 * @param evidence  Evidence dict of the failed turn.
 * @param attempt   Number of the attempt the decision would authorize.
 * @return The prompt, of at most LOCAL_SUPERVISOR_REVIEW_MAX_PROMPT_CHARS characters.
 */

char *local_supervisor_review_build_repair_prompt(const sp_val *item, const sp_val *evidence,
						  int64_t attempt);

/**
 * @brief Validates the architect's answer as a decision; fails closed.
 *
 * The decision is one object: "retry" with a non-empty instruction, itself
 * redacted and cut to the bound, or "stop".
 *
 * @param text  The architect's answer.
 * @return A dict with "action", "reason" and, for a retry, "instruction"; NULL with a pending
 *         error.
 * @exception ReviewUnavailable when the answer is not such a decision.
 */

sp_val *local_supervisor_review_parse_repair(const char *text);

/**
 * @brief Wires native SNR review and/or repair to an existing inference instance.
 * @param inference Configured ModelInference, used as callback context.
 * @param evaluate Receives reviewer, or NULL for no model review.
 * @param repair Receives repair architect, or NULL for no repair.
 * @return 0, or -1 when inference is missing.
 */
int local_supervisor_review_native_judges(ModelInference *inference,
	local_supervisor_review_evaluate_fn *evaluate, local_supervisor_review_repair_fn *repair);
#endif
