/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Small, dependency-free safety primitives for tool execution: execution
 * modes, capabilities and the policy that grants them, the canonical tool
 * result, path-policy errors and the shell a complex command runs in.
 */

#include <client/harness/tool_primitives.h>

#include <unistd.h>

#include <common/sp.h>
#include <common/sp_re.h>

static const char *const execution_mode_values[] = { "safe", "ask", "auto" };

static const char *const command_classification_values[] = {
	"read_only", "workspace_mutating", "shell_complex", "dangerous",
};

static const char *const capability_values[] = {
	"filesystem:read",
	"host:read",
	"workspace:write",
	"shell:complex",
	"network",
	"gpu",
	"ssh",
	"remote:write",
	"gitlab:merge",
	"github:merge",
	"browser",
	"container-runtime",
	"secrets",
};

/**
 * @brief The mode's value: "safe", "ask" or "auto".
 *
 * @param mode  Mode to name.
 * @return A static string.
 */

const char *execution_mode_str(enum execution_mode mode)
{
	return execution_mode_values[mode];
}

/**
 * @brief The classification's value: "read_only", "workspace_mutating",
 *        "shell_complex" or "dangerous".
 *
 * @param classification  Classification to name.
 * @return A static string.
 */

const char *command_classification_str(enum command_classification classification)
{
	return command_classification_values[classification];
}

/**
 * @brief The capability's value.
 *
 * In declaration order: "filesystem:read", "host:read", "workspace:write",
 * "shell:complex", "network", "gpu", "ssh", "remote:write", "gitlab:merge",
 * "github:merge", "browser", "container-runtime", "secrets".
 *
 * @param capability  Capability to name.
 * @return A static string.
 */

const char *tool_primitives_capability_str(enum tool_primitives_capability capability)
{
	return capability_values[capability];
}

/**
 * @brief Gives the capabilities a mode grants.
 *
 * @param mode  Mode asked about.
 * @return The policy's own set for that mode: do not modify it.
 */

Set *CapabilityPolicy::for_mode(enum execution_mode mode) const
{
	if (mode == EXECUTION_MODE_SAFE)
		return this->safe;

	if (mode == EXECUTION_MODE_ASK)
		return this->ask;

	return this->auto_;
}

/**
 * @brief The same policy with the network taken out of every mode.
 *
 * ssh, remote:write, gitlab:merge, github:merge and browser go with the network
 * they work over: a session with no network must not push a change or merge
 * either.
 *
 * @return A new policy; @p self is left as it was.
 */

CapabilityPolicy *CapabilityPolicy::without_network() const
{
	const Set *dropped = Set::of(
		tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_NETWORK),
		tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_REMOTE_WRITE),
		tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_SSH),
		tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_GITLAB_MERGE),
		tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_GITHUB_MERGE),
		tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_BROWSER), NULL);
	CapabilityPolicy *out = SP_NEW(CapabilityPolicy);

	out->safe = this->safe->difference(dropped);
	out->ask = this->ask->difference(dropped);
	out->auto_ = this->auto_->difference(dropped);
	out->ssh_targets = Strv::create();
	out->ssh_unattended = Strv::create();

	return out;
}

/**
 * @brief Adds direct SSH access to literal destinations supplied by the operator.
 *
 * Malformed configuration fails closed. Network and remote:write must already
 * be granted, so this cannot restore network access to an offline policy.
 *
 * @param targets  Literal user@hostname destinations.
 * @return A new policy with SSH limited to those destinations.
 */

CapabilityPolicy *CapabilityPolicy::with_ssh_targets(const Strv *targets) const
{
	CapabilityPolicy *out = SP_NEW(CapabilityPolicy);
	const char *ssh = tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_SSH);
	const char *net = tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_NETWORK);
	const char *write = tool_primitives_capability_str(TOOL_PRIMITIVES_CAPABILITY_REMOTE_WRITE);
	size_t i;

	out->safe = this->safe->copy();
	out->ask = this->ask->copy();
	out->auto_ = this->auto_->copy();
	out->ssh_targets = Strv::create();
	out->ssh_unattended = Strv::create();

	Set::del(out->safe, ssh);
	Set::del(out->ask, ssh);
	Set::del(out->auto_, ssh);

	for (i = 0; targets && i < targets->len; i++) {
		if (!Re::fullmatch_p("[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9]"
		                     "[A-Za-z0-9.-]*", 0, targets->items[i]))
			return out;
	}

	if (!targets || !targets->len)
		return out;

	if (Set::has(out->ask, net) && Set::has(out->ask, write))
		Set::add(out->ask, ssh);

	if (Set::has(out->auto_, net) && Set::has(out->auto_, write))
		Set::add(out->auto_, ssh);

	if (Set::has(out->ask, ssh) || Set::has(out->auto_, ssh))
		out->ssh_targets = targets->copy();

	return out;
}

/**
 * @brief Lets AUTO run commands on SSH destinations without a question.
 *
 * A destination the policy does not grant already makes the whole list void:
 * every command is then confirmed.
 *
 * @param targets  Literal user@hostname destinations, copied.
 * @return A new policy; this policy is unchanged.
 */

CapabilityPolicy *CapabilityPolicy::with_ssh_unattended(const Strv *targets) const
{
	CapabilityPolicy *out = SP_NEW(CapabilityPolicy);

	*out = *this;
	out->ssh_unattended = Strv::create();

	for (size_t i = 0; targets && i < targets->len; i++) {
		if (!this->ssh_targets->contains(targets->items[i]))
			return out;
	}

	if (targets)
		out->ssh_unattended = targets->copy();

	return out;
}

/**
 * @brief Gives the policy a session starts from.
 *
 * SAFE grants filesystem:read, host:read and shell:complex. ASK and AUTO add
 * workspace:write, network, remote:write, gitlab:merge, github:merge and
 * browser; AUTO is ASK without the prompt, so it never grants less.
 *
 * @return The shared default policy: do not modify it.
 */

const CapabilityPolicy *tool_primitives_default_capability_policy(void)
{
	static const CapabilityPolicy *policy;

	if (!policy) {
		CapabilityPolicy *built = SP_NEW(CapabilityPolicy);

		built->safe = Set::of("filesystem:read", "host:read", "shell:complex", NULL);
		built->ask = Set::of("filesystem:read", "host:read", "workspace:write",
				       "shell:complex", "network", "remote:write",
				       "gitlab:merge",
				       "github:merge", "browser", NULL);

		/* AUTO is ASK without the prompt, so it cannot grant less than ASK. */

		built->auto_ = Set::of("filesystem:read", "host:read", "workspace:write",
					 "shell:complex", "network", "remote:write",
					 "gitlab:merge",
					 "github:merge", "browser", NULL);
		built->ssh_targets = Strv::create();
		built->ssh_unattended = Strv::create();
		policy = built;
	}

	return policy;
}

/**
 * @brief Builds a result with its required fields.
 *
 * The other fields start as: empty stdout and stderr, no exit code, no
 * changed path. Set them directly.
 *
 * @param status   One of the statuses of ToolResult.
 * @param summary  One-line account of the outcome; NULL reads as "".
 * @return The result.
 */

ToolResult *ToolResult::create(const char *status, const char *summary)
{
	ToolResult *self = SP_NEW(ToolResult);

	self->status = status;
	self->summary = sp_or(summary, "");
	self->stdout = "";
	self->stderr = "";
	self->exit_code = NULL;
	self->changed_paths = Strv::create();

	return self;
}

/**
 * @brief Tells whether the operation succeeded.
 *
 * @return true when the status is "ok".
 */

bool ToolResult::ok() const
{
	return sp_streq(this->status, "ok");
}

/**
 * @brief Renders the string protocol used at the terminal and model boundary.
 *
 * "CANCELLED" alone for a cancelled result; otherwise "OK: summary" or
 * "ERROR: summary", then stdout, stderr and "(exit N)" for a non-zero exit
 * code, each on its own line when present.
 *
 * @return The text.
 */

char *ToolResult::to_legacy_text() const
{
	Strv *pieces = Strv::create();
	const char *prefix;

	if (sp_streq(this->status, "ok"))
		prefix = "OK";
	else if (sp_streq(this->status, "cancelled"))
		return sp_strdup("CANCELLED");
	else
		prefix = "ERROR";

	pieces->push(sp_fmt("%s: %s", prefix, this->summary));

	if (!sp_empty(this->stdout))
		pieces->push(this->stdout);

	if (!sp_empty(this->stderr))
		pieces->push(this->stderr);

	if (this->exit_code && !spv_eq(this->exit_code, spv_int(0)))
		pieces->push(sp_fmt("(exit %s)", spv_to_str(this->exit_code)));

	return sp_join("\n", pieces);
}

SP_EXC_DEFINE(PathPolicyError, ValueError);
SP_EXC_DEFINE(PathNotFoundError, PathPolicyError);

/**
 * @brief Gives the shell a complex command runs in.
 *
 * bash when /bin/bash is executable, because it has `set -o pipefail`: without
 * it `make 2>&1 | tail -20` exits 0 on a failed build. /bin/sh otherwise.
 *
 * @return "/bin/bash" or "/bin/sh", decided once.
 */

const char *tool_primitives_shell_binary(void)
{
	static const char *binary;

	if (!binary)
		binary = access("/bin/bash", X_OK) == 0 ? "/bin/bash" : "/bin/sh";

	return binary;
}

/**
 * @brief Decodes a command's output as the model reads it.
 *
 * UTF-8 with invalid bytes replaced, and line endings exactly as emitted:
 * no carriage return is translated.
 *
 * @param data  Raw bytes; NULL reads as no output.
 * @param len   Number of bytes.
 * @return The text; "" when @p data is NULL.
 */

char *tool_primitives_decode_command_output(const uint8_t *data, size_t len)
{
	if (!data)
		return sp_strdup("");

	return sp_utf8_replace((const char *)data, len);
}

/**
 * @brief Builds the argv that runs a command in a shell, with pipeline failures visible.
 *
 * @param command  Command line as written.
 * @param login    true for a login shell ("-lc"), false for "-c".
 * @return The shell binary, the flag, and the pipefail prelude followed by
 *         the command.
 */

Strv *tool_primitives_shell_argv(const char *command, bool login)
{
	return Strv::of(tool_primitives_shell_binary(), login ? "-lc" : "-c",
			  sp_cat(TOOL_PRIMITIVES_PIPEFAIL_PRELUDE, command, NULL), NULL);
}
