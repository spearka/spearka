/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The model backend, the context window and one chat completion request.
 */

#include <client/cli/model_io.h>

#include <common/sp_fs.h>

#include <client/cli/chat_settings.h>
#include <client/completion/agent_finalization.h>
#include <client/completion/verdict.h>
#include <client/models/model_inference.h>
#include <client/state/session_replay.h>

static bool ctx_limit_ready;
static int64_t ctx_limit;
static const char *ctx_source;
static const char *tool_guide_file;
static const char *tool_guide;

/**
 * @brief Reads the provider named on the command line.
 *
 * Understands `--provider X` and `--provider=X`; the last occurrence wins and
 * everything else is ignored. SPEARKA_CHAT_PROVIDER counts when no flag names
 * a provider. SNR is the only inference mechanism of SPEARKA: `snr` and no
 * provider at all are the selection; anything else is refused. A server flag
 * (--local, --remote, --pod, --reds), `--model` and SPEARKA_CHAT_MODEL name a
 * provider that no longer exists and are refused with them.
 *
 * @param argv      The arguments after the program name.
 * @param provider  Receives "snr".
 * @param model     Receives NULL.
 * @return 1 when the provider was named, 0 when it is the default, or -1 with
 *         a pending error.
 * @exception ModelInferenceConfigurationError when anything but "snr" is asked.
 */

int model_io_model_provider_from_argv(const Strv *argv, const char **provider,
				      const char **model)
{
	const char *chosen = sp_strip(sp_env_get("SPEARKA_CHAT_PROVIDER", ""));
	size_t index = 0;

	while (argv && index < argv->len) {
		const char *arg = argv->items[index];

		if (sp_streq(arg, "--provider") && index + 1 < argv->len) {
			chosen = argv->items[++index];
		} else if (sp_startswith(arg, "--provider=")) {
			chosen = arg + strlen("--provider=");
		} else if (sp_streq(arg, "--model") || sp_startswith(arg, "--model=") ||
			   sp_streq(arg, "--local") || sp_streq(arg, "--remote") ||
			   sp_streq(arg, "--pod") || sp_streq(arg, "--reds")) {
			return SP_RAISE_INT(&ModelInferenceConfigurationError,
					    "SPEARKA uses native SNR inference; server and model selection are obsolete");
		}

		index++;
	}

	/* The legacy SNR spelling is accepted during launcher migration only.
	 * It cannot select anything: SNR is the only inference mechanism. */

	if (!sp_empty(chosen) && !sp_streq(chosen, SNR_BACKEND_PROVIDER))
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
				    "SPEARKA uses native SNR inference; other providers are not supported");

	*provider = SNR_BACKEND_PROVIDER;
	*model = NULL;

	return 0;
}



/**
 * @brief Builds the model backend the command line and the environment ask for.
 *
 * Provider construction only; tools and security stay outside this boundary.
 *
 * @param argv      The arguments after the program name.
 * @param provider  Receives the provider name.
 * @return The backend; NULL with a pending error.
 * @exception ModelInferenceConfigurationError on a bad provider, a failed sign-in,
 *            an incomplete SNR configuration, or an endpoint without a provider.
 * @exception ReplayConditionsError when a recording of the agent core states no conditions.
 */

ModelInference *model_io_create_model_inference(const Strv *argv,
						    const char **provider)
{
	ModelInference *native;
	const char *model;

	if (model_io_model_provider_from_argv(argv, provider, &model) < 0)
		return NULL;

	/*
	 * A replayed session needs no provider at all: no login is offered, no
	 * server is contacted, no key is read, so a replay costs nothing and can
	 * run offline.
	 *
	 * The replay is classified by what it holds: turns of raw core calls
	 * mark a session that ran the agent core, and such a recording is
	 * refused unless its conditions are stated, since they configure the
	 * runtime before the first call. A recording older than conditions
	 * opens as before.
	 */

	if (!sp_empty(sp_strip(sp_env_get(SESSION_REPLAY_REPLAY_ENV, "")))) {
		ModelInference *backend = session_replay_wrap(NULL, false);
		ReplayBackend *replay;

		if (!backend)
			return NULL;

		replay = ReplayBackend::cast(backend);

		if (replay) {
			bool stated = spv_truthy(replay->conditions);

			if (replay->raw_turns && replay->raw_turns->len && !stated) {
				session_replay_refuse_without_conditions(replay);

				return NULL;
			}

			if (stated)
				replay->apply_runtime_conditions();
		}

		return backend;
	}

	/* Native inference only; an error is not grounds for another provider. */

	native = ModelInference::create();

	if (!native)
		return NULL;

	native->chat = true;

	return session_replay_wrap(native, false);
}

/**
 * @brief Makes a text history strictly alternate between user and assistant.
 *
 * Without this, an orphan turn (an unsaved empty response) malformed the
 * prompt, the model emitted its end token at once, and empty replies
 * cascaded.
 *
 * @param history  A list of {"role", "content"} dicts.
 * @return A new list of new {"role", "content"} dicts.
 */

sp_val *model_io_sanitize_history(const sp_val *history)
{
	sp_val *clean = spv_list();
	size_t i;

	for (i = 0; i < spv_len(history); i++) {
		const sp_val *m = spv_at(history, (int64_t)i);
		const char *content = sp_strip(spv_str_or(spv_get(m, "content"), ""));
		const sp_val *role = spv_get(m, "role");
		size_t count = spv_len(clean);

		if (sp_empty(content))
			continue;

		/* Keep turn boundaries without teaching the model to imitate the fallback. */
		if (sp_streq(spv_str_or(role, ""), "assistant") &&
		    agent_finalization_is_no_conclusion_note(Verdict::strip_header(content)))
			content = AGENT_NOTE_OMITTED;

		if (count && spv_eq(spv_get(spv_at(clean, (int64_t)count - 1), "role"), role)) {
			sp_val *last = spv_at(clean, (int64_t)count - 1);

			spv_set_str(last, "content",
				    sp_cat(spv_str_or(spv_get(last, "content"), ""), "\n\n", content, NULL));
		} else {
			sp_val *item = spv_dict();

			spv_set(item, "role", spv_copy(role));
			spv_set_str(item, "content", content);
			spv_append(clean, item);
		}
	}

	return clean;
}

/**
 * @brief Settles the initial context window and its source from the environment.
 *
 * @return 0, or -1 with a pending error.
 * @exception ValueError when SPEARKA_CTX is not an integer.
 */

static int ctx_init(void)
{
	char *fallback;
	int64_t value;

	if (ctx_limit_ready)
		return 0;

	fallback = sp_fmt("%d", MODEL_IO_DEFAULT_CTX);
	value = sp_to_int(sp_env_get("SPEARKA_CTX", fallback));
	SP_PROPAGATE(-1);
	ctx_limit = value;

	if (!ctx_source)
		ctx_source = !sp_empty(sp_env_get("SPEARKA_CTX", NULL)) ? "SPEARKA_CTX" : "default";

	ctx_limit_ready = true;

	return 0;
}

/**
 * @brief Gives the context window the session plans against, in tokens.
 *
 * @return The window; 0 with a pending error when SPEARKA_CTX is not an integer.
 * @exception ValueError when SPEARKA_CTX is not an integer.
 */

int64_t model_io_ctx_limit(void)
{
	if (ctx_init() < 0)
		return 0;

	return ctx_limit;
}

/**
 * @brief Sets the context window the session plans against.
 *
 * @param tokens  The window, in tokens.
 */

void model_io_set_ctx_limit(int64_t tokens)
{
	ctx_limit = tokens;
	ctx_limit_ready = true;
}

/**
 * @brief Says where the context window came from.
 *
 * @return The source.
 */

const char *model_io_ctx_source(void)
{
	if (!ctx_source)
		ctx_source = !sp_empty(sp_env_get("SPEARKA_CTX", NULL)) ? "SPEARKA_CTX" : "default";

	return ctx_source;
}

/**
 * @brief Sets where the context window came from.
 *
 * @param source  The source, as it is to be shown.
 */

void model_io_set_ctx_source(const char *source)
{
	ctx_source = source;
}

/**
 * @brief Settles the context window: the worker's, from its environment.
 *
 * SNR is the only inference mechanism: the worker allocates the context, so
 * SPEARKA_CTX cannot widen it and no server is ever asked.
 *
 * @param source  Receives "SPEARKA_SNR_CONTEXT".
 * @return The window in tokens; 0 with a pending error.
 * @exception ModelInferenceConfigurationError when SPEARKA_SNR_CONTEXT has no valid value.
 */

int64_t model_io_resolve_context_window(const char **source)
{
	int64_t value;

	if (snr_backend_context_from_env(&value) < 0)
		return 0;

	*source = "SPEARKA_SNR_CONTEXT";

	return value;
}

/**
 * @brief Turns a persisted text history into typed conversation messages.
 *
 * The persisted text history is kept unchanged.
 *
 * @param history  A list of {"role", "content"} dicts.
 * @return A vector of ConversationMessage *; NULL with a pending error.
 */

Vec *model_io_canonical_history(const sp_val *history)
{
	Vec *messages = Vec::create();
	size_t i;

	for (i = 0; i < spv_len(history); i++) {
		const sp_val *message = spv_at(history, (int64_t)i);
		const sp_val *role = spv_get(message, "role");
		ConversationMessage *item;
		const char *content;

		if (!role)
			return static_cast<Vec*>(sp_raise(&KeyError, "'role'"));

		content = spv_str_or(spv_get(message, "content"), "");

		if (sp_streq(spv_str_or(role, ""), "assistant"))
			content = Verdict::strip_header(content);

		item = ConversationMessage::of(spv_str_or(role, ""), NULL,
					       TextBlock::create(content), NULL);

		if (!item)
			return NULL;

		messages->push(item);
	}

	return messages;
}

/**
 * @brief Gives the path of the editable tool-usage rules.
 *
 * Tuning the model's tool behaviour is an edit of that file, not of the code.
 *
 * @return `tool-guide.md` in the application directory.
 */

const char *model_io_tool_guide_file(void)
{
	if (!tool_guide_file)
		tool_guide_file = sp_fmt("%s/tool-guide.md", chat_settings_app_dir());

	return tool_guide_file;
}

/**
 * @brief Reads the tool-usage rules from the guide file.
 *
 * @return The file's stripped content after two newlines, or the fallback;
 *         NULL with a pending error when the file is not valid text.
 */

char *model_io_load_tool_guide(void)
{
	char *content = sp_fs_read_text(model_io_tool_guide_file());

	if (!content) {
		if (!sp_err_is(&OSError))
			return NULL;

		sp_err_clear();

		return MODEL_IO_TOOL_GUIDE_FALLBACK;
	}

	content = sp_strip(content);

	return !sp_empty(content) ? sp_cat("\n\n", content, NULL) : MODEL_IO_TOOL_GUIDE_FALLBACK;
}

/**
 * @brief Gives the session's tool-usage rules, loaded once on first use.
 *
 * @return The rules.
 */

const char *model_io_tool_guide(void)
{
	if (!tool_guide)
		tool_guide = model_io_load_tool_guide();

	return tool_guide;
}
