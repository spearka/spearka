/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * The text-only chat of the SNR backend. The conversation lives in this
 * process, and in the private files of one turn while it runs.
 */

#include <client/cli/snr_chat.h>

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <string.h>

#include <common/sp_fs.h>
#include <common/sp_proc.h>
#include <common/sp_term.h>

#include <client/cli/model_io.h>
#include <client/models/model_backend.h>
#include <client/models/snr_backend.h>
#include <client/state/session_replay.h>

#define REPLACEMENT 0xfffd

/** One conversation. */

struct snr_chat {
	SnrBackend *backend;
	const char *system; /**< "" for none; kept by /reset. */
	Vec *history;       /**< Of ConversationMessage *: answered turns only. */
};

/* The signal that ends the chat, 0 for none, and the thread it interrupts. */

static volatile sig_atomic_t ending;
static pthread_t reader;

/**
 * @brief Notes that the chat must end, then interrupts it as Ctrl-C does.
 *
 * Ctrl-C alone only cancels a turn, so the two need to be told apart.
 *
 * @param sig  Signal number.
 */

static void on_end(int sig)
{
	int saved = errno;

	ending = sig;
	pthread_kill(reader, SIGINT);
	errno = saved;
}

/**
 * @brief Makes Ctrl-C cancel a turn, and SIGTERM and SIGHUP end the chat.
 *
 * All of them go through the clean-up of the running turn. A SIGHUP ignored by
 * the caller, as nohup does, stays ignored.
 */

static void catch_signals(void)
{
	struct sigaction hangup;
	struct sigaction action;

	ending = 0;
	reader = pthread_self();
	sp_sigint_install();

	memset(&action, 0, sizeof(action));
	action.sa_handler = on_end;
	sigemptyset(&action.sa_mask);
	sigaction(SIGTERM, &action, NULL);

	if (sigaction(SIGHUP, NULL, &hangup) == 0 && hangup.sa_handler == SIG_IGN)
		return;

	sigaction(SIGHUP, &action, NULL);
}

/**
 * @brief Makes a text safe to show on a terminal.
 *
 * The model must not move the cursor, change the title or reorder what is
 * read: control and bidirectional formatting characters are replaced.
 *
 * @param text  The text.
 * @return The text to show.
 */

static const char *printable(const char *text)
{
	Buf *shown = Buf::create();
	const char *p = text;

	while (*p) {
		uint32_t cp = sp_utf8_next(&p);
		bool control = (cp < 0x20 && cp != '\n' && cp != '\t') || (cp >= 0x7f && cp < 0xa0);
		bool reorders = (cp >= 0x202a && cp <= 0x202e) || (cp >= 0x2066 && cp <= 0x2069);
		bool invalid = cp >= 0xdc00 && cp <= 0xdfff;

		shown->addcp(control || reorders || invalid ? REPLACEMENT : cp);
	}

	return shown->str();
}

/**
 * @brief Reads the system text, exactly as the file holds it.
 *
 * @param path    The file.
 * @param system  Receives the text.
 * @return 0, or -1 with a pending error.
 * @exception OSError when the file cannot be read.
 * @exception ValueError when it is empty, too large, or not UTF-8 text.
 */

static int read_system(const char *path, const char **system)
{
	struct sp_bytes *bytes = sp_fs_read_bytes_limit(path, SNR_BACKEND_MAX_PROMPT + 1);
	const char *data;

	if (!bytes)
		return -1;

	data = (const char *)bytes->data;

	if (!bytes->len || bytes->len > SNR_BACKEND_MAX_PROMPT || memchr(data, 0, bytes->len) ||
	    !sp_utf8_valid(data, bytes->len))
		return SP_RAISE_INT(&ValueError, "the system file must hold 1 to %d bytes of UTF-8 text, "
				    "without a NUL", SNR_BACKEND_MAX_PROMPT);

	*system = sp_strndup(data, bytes->len);

	return 0;
}

/**
 * @brief Reads the command line.
 *
 * @param argc  Number of arguments, program name included.
 * @param argv  The arguments.
 * @param path  Receives the system file, or NULL.
 * @return 0, or -1 with a pending error.
 * @exception ValueError on an argument that this chat does not support.
 */

static int parse_arguments(int argc, char **argv, const char **path)
{
	static const char option[] = "--system-file";
	int i;

	*path = NULL;

	for (i = 1; i < argc; i++) {
		const char *value = NULL;

		if (sp_startswith(argv[i], "--provider="))
			continue;

		if (sp_streq(argv[i], "--provider")) {
			i++;
			continue;
		}

		if (sp_streq(argv[i], option))
			value = i + 1 < argc ? argv[++i] : "";
		else if (sp_startswith(argv[i], sp_cat(option, "=", NULL)))
			value = argv[i] + sizeof(option);

		/* The name only: a value may be private. */

		if (!value)
			return SP_RAISE_INT(&ValueError, "--provider snr is a text-only chat: it does not "
					    "support %s", argv[i][0] == '-' ?
					    sp_strndup(argv[i], strcspn(argv[i], "=")) :
					    "an argument that is not an option");

		if (!*value || *path)
			return SP_RAISE_INT(&ValueError, "%s takes one file, once", option);

		*path = value;
	}

	return 0;
}

/**
 * @brief Builds the backend, through the provider selection of the chat.
 *
 * @return The backend, in chat mode; NULL with a pending error.
 * @exception RuntimeError when a recording is configured.
 * @exception ModelBackendConfigurationError when the configuration is incomplete.
 */

static SnrBackend *create_backend(void)
{
	const char *provider;
	ModelBackend *backend;
	SnrBackend *snr;

	/* A replay would answer without SNR, and a recording would copy the text. */

	if (!sp_empty(sp_strip(sp_env_get(SESSION_REPLAY_REPLAY_ENV, ""))) ||
	    !sp_empty(sp_strip(sp_env_get(SESSION_REPLAY_RECORD_ENV, ""))))
		return static_cast<SnrBackend *>(sp_raise(&RuntimeError, "unset %s and %s: this chat "
							  "neither replays nor records a turn",
							  SESSION_REPLAY_REPLAY_ENV,
							  SESSION_REPLAY_RECORD_ENV));

	backend = model_io_create_model_backend(Strv::of("--provider", SNR_BACKEND_PROVIDER, NULL),
						&provider);

	if (!backend)
		return NULL;

	if (!sp_streq(backend->kind(), "snr_backend"))
		return static_cast<SnrBackend *>(sp_raise(&RuntimeError, "the selected backend is not SNR"));

	snr = static_cast<SnrBackend *>(backend);
	snr->chat = true;

	return snr;
}

/**
 * @brief Runs one turn. Only an answered message enters the history.
 *
 * @param chat  The conversation.
 * @param text  The user's text.
 * @return 0 when the chat goes on, or -1 with a pending error.
 * @exception KeyboardInterrupt when the chat must end.
 */

static int run_turn(struct snr_chat *chat, const char *text)
{
	Vec *conversation = chat->history->copy();
	ModelTurn *turn;

	conversation->push(ConversationMessage::of("user", NULL, TextBlock::create(text), NULL));
	sp_eprint("SNR: generating; Ctrl-C cancels this turn.");
	turn = chat->backend->complete(chat->system, conversation, NULL, false, NULL, NULL);

	if (!turn) {
		if (ending)
			return -1;

		if (sp_err_is(&KeyboardInterrupt))
			sp_eprint("\nSNR: interrupted. The message was not kept.");
		else if (sp_err_is(&OSError))
			sp_eprint("SNR: %s. The message was not kept.", sp_err_msg());
		else
			return -1;

		sp_err_clear();
		sp_sigint_clear();

		return 0;
	}

	if (turn->stop_reason == STOP_REASON_ERROR) {
		sp_eprint("SNR: %s", printable(turn->error));
		sp_eprint("SNR: the message was not kept, and nothing was shortened. /reset starts a new "
			  "conversation.");

		return 0;
	}

	conversation->push(ConversationMessage::of("assistant", NULL, TextBlock::create(turn->text), NULL));
	chat->history = conversation;
	sp_print("%s", printable(turn->text));

	if (turn->stop_reason == STOP_REASON_MAX_TOKENS)
		sp_eprint("SNR: the answer was cut by SPEARKA_SNR_MAX_NEW_TOKENS or by the context.");

	sp_eprint("SNR: input_tokens=%lld output_tokens=%lld context=%lld",
		  (long long)spv_as_int(spv_get(turn->usage, "input_tokens"), 0),
		  (long long)spv_as_int(spv_get(turn->usage, "output_tokens"), 0),
		  (long long)chat->backend->context);

	return 0;
}

/**
 * @brief Runs a command of the chat. Nothing is sent to the model.
 *
 * @param chat     The conversation.
 * @param command  The line, which starts with '/' or '!'.
 * @return false when the chat must end.
 */

static bool run_command(struct snr_chat *chat, const char *command)
{
	if (sp_streq(command, "/exit") || sp_streq(command, "/quit"))
		return false;

	if (sp_streq(command, "/reset")) {
		chat->history = Vec::create();
		sp_print("New conversation%s.", sp_empty(chat->system) ? "" : ", with the same system text");
	} else if (sp_streq(command, "/help")) {
		sp_print("/reset  forget the conversation and keep the system text\n"
			 "/exit   leave, as Ctrl-D does\n"
			 "Ctrl-C  cancel the running turn\n"
			 "A message that starts with / or ! needs a space before it.");
	} else {
		sp_eprint("SNR: unknown command. Nothing was sent or run; see /help.");
	}

	return true;
}

/**
 * @brief Reads and answers the lines until the end of the input.
 *
 * @param chat  The conversation.
 * @return 0, or -1 with a pending error.
 * @exception KeyboardInterrupt when a signal ended the chat.
 */

static int chat_loop(struct snr_chat *chat)
{
	for (;;) {
		const char *line = sp_term_input("snr> ");

		if (!line) {
			if (sp_err_is(&EOFError)) {
				sp_err_clear();
				sp_print("%s", "");

				return 0;
			}

			if (ending || !sp_err_is(&KeyboardInterrupt))
				return -1;

			sp_err_clear();
			sp_sigint_clear();
			sp_print("\nCtrl-D or /exit leaves the chat.");
			continue;
		}

		if (sp_empty(sp_strip(line)))
			continue;

		if (*line == '/' || *line == '!') {
			if (!run_command(chat, sp_strip(line)))
				return 0;
		} else if (run_turn(chat, line) < 0) {
			return -1;
		}
	}
}

bool snr_chat_selected(int argc, char **argv)
{
	Strv *arguments = Strv::create();
	const char *provider;
	const char *model;
	int i;

	for (i = 1; i < argc; i++)
		arguments->push(argv[i]);

	if (arguments->contains("--help") || arguments->contains("-h"))
		return false;

	/* The session reports a wrong name itself. */

	if (model_io_model_provider_from_argv(arguments, &provider, &model) < 0) {
		sp_err_clear();

		return false;
	}

	return sp_streq(provider, SNR_BACKEND_PROVIDER);
}

int snr_chat_main(int argc, char **argv)
{
	struct snr_chat chat = { NULL, "", NULL };
	const char *path;

	if (parse_arguments(argc, argv, &path) < 0) {
		sp_eprint("spearka-chat: %s", sp_err_msg());
		sp_err_clear();

		return 2;
	}

	catch_signals();
	chat.history = Vec::create();

	if (!path || read_system(path, &chat.system) == 0)
		chat.backend = create_backend();

	if (chat.backend) {
		sp_print("SNR chat, experimental: text only. No tools, retrieval, corpus or saved history.\n"
			 "The worker receives activations in clear: use synthetic text only. /help lists the "
			 "commands.");

		if (chat_loop(&chat) == 0)
			return 0;
	}

	if (sp_err_is(&KeyboardInterrupt)) {
		sp_err_clear();
		sp_eprint("SNR: interrupted");

		return 130;
	}

	sp_eprint("SNR: %s", sp_err_msg());
	sp_err_clear();

	return 1;
}
