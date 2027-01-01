/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * One model turn on the SNR backend: a prompt file in, a text file out.
 */

#include <client/cli/snr_turn.h>

#include <fcntl.h>
#include <signal.h>
#include <string.h>

#include <common/sp_args.h>
#include <common/sp_fs.h>
#include <common/sp_proc.h>

#include <client/cli/model_io.h>
#include <client/models/model_inference.h>
#include <client/state/session_replay.h>

/**
 * @brief Reads the prompt, exactly as the file holds it.
 *
 * @param path  The file.
 * @return The text; NULL with a pending error.
 * @exception OSError when the file cannot be read.
 * @exception ValueError when it is empty, too large, or not text.
 */

static const char *read_prompt(const char *path)
{
	struct sp_bytes *bytes = sp_fs_read_bytes_limit(path, SNR_BACKEND_MAX_PROMPT + 1);

	if (!bytes)
		return NULL;

	if (!bytes->len || bytes->len > SNR_BACKEND_MAX_PROMPT || memchr(bytes->data, 0, bytes->len))
		return static_cast<const char *>(sp_raise(&ValueError,
							  "the prompt file must hold 1 to %d bytes "
							  "of text, without a NUL",
							  SNR_BACKEND_MAX_PROMPT));

	return sp_strndup((const char *)bytes->data, bytes->len);
}

/**
 * @brief Runs the turn and writes its text.
 *
 * @param prompt_path  File of the prompt.
 * @param output_path  File to create.
 * @return 0, or -1 with a pending error.
 * @exception RuntimeError when the turn failed or a recording is configured.
 * @exception FileExistsError when the output exists.
 * @exception ModelInferenceConfigurationError, OSError, ValueError, KeyboardInterrupt.
 */

static int run_turn(const char *prompt_path, const char *output_path)
{
	const char *provider;
	const char *prompt;
	ModelInference *backend;
	Vec *conversation;
	ModelTurn *turn;

	/* A replay would answer without SNR, and a recording would copy the text. */

	if (!sp_empty(sp_strip(sp_env_get(SESSION_REPLAY_REPLAY_ENV, ""))) ||
	    !sp_empty(sp_strip(sp_env_get(SESSION_REPLAY_RECORD_ENV, ""))))
		return SP_RAISE_INT(&RuntimeError, "unset %s and %s: this command neither replays "
				    "nor records a turn", SESSION_REPLAY_REPLAY_ENV,
				    SESSION_REPLAY_RECORD_ENV);

	/* Checked again when the file is created; here, it saves a useless run. */

	if (sp_fs_exists(output_path))
		return SP_RAISE_INT(&FileExistsError, "the output already exists: %s", output_path);

	prompt = read_prompt(prompt_path);

	if (!prompt)
		return -1;

	backend = model_io_create_model_inference(Strv::of("--provider", SNR_BACKEND_PROVIDER, NULL),
						&provider);

	if (!backend)
		return -1;

	/* This command measures the model on its raw prompt, without a template. */

	static_cast<ModelInference *>(backend)->chat = false;

	conversation = Vec::create();
	conversation->push(ConversationMessage::of("user", NULL, TextBlock::create(prompt), NULL));
	turn = backend->complete("", conversation, NULL, false, NULL, NULL);
	backend->close_session();

	if (!turn)
		return -1;

	if (turn->stop_reason == STOP_REASON_ERROR)
		return SP_RAISE_INT(&RuntimeError, "%s", turn->error);

	if (sp_fs_write_file(output_path, turn->text, strlen(turn->text),
			     O_WRONLY | O_CREAT | O_EXCL, 0600) < 0)
		return -1;

	sp_print("SNR turn backend=%s input_tokens=%lld output_tokens=%lld stop=%s", backend->kind(),
		 (long long)spv_as_int(spv_get(turn->usage, "input_tokens"), 0),
		 (long long)spv_as_int(spv_get(turn->usage, "output_tokens"), 0),
		 stop_reason_str(turn->stop_reason));

	return 0;
}

/**
 * @brief Makes Ctrl-C, SIGTERM and SIGHUP end the run through its clean-up.
 *
 * The transport has its own session, so none of them reaches it, and the
 * default action would leave it running with the prompt on the disk. A SIGHUP
 * ignored by the caller, as nohup does, stays ignored.
 *
 * @return 0, or -1 with a pending error.
 * @exception OSError, ValueError.
 */

static int catch_signals(void)
{
	struct sigaction hangup;

	sp_sigint_install();

	if (!sp_signal_interrupt(SIGTERM))
		return -1;

	if (sigaction(SIGHUP, NULL, &hangup) == 0 && hangup.sa_handler == SIG_IGN)
		return 0;

	return sp_signal_interrupt(SIGHUP) ? 0 : -1;
}

int snr_turn_main(int argc, char **argv)
{
	Args *parser = Args::create(SP_TEMP(struct sp_args_parser_opt, {
		.description = "One greedy turn on the SNR backend, configured by the "
			       "SPEARKA_SNR_* variables. The prompt is used as it is, without a "
			       "chat template." }));
	sp_val *args;

	parser->add("--prompt-file", SP_TEMP(struct sp_args_opt, {
		.required = true, .help = "local UTF-8 text; only its activations are sent" }));
	parser->add("--output-text", SP_TEMP(struct sp_args_opt, {
		.required = true, .help = "new local file, of mode 0600" }));
	args = parser->parse_argv(argc, argv);

	if (!args)
		return Args::exit_code();

	if (catch_signals() < 0 ||
	    run_turn(Args::get_str(args, "prompt_file"), Args::get_str(args, "output_text")) < 0) {
		bool interrupted = sp_err_is(&KeyboardInterrupt);

		sp_eprint("snr-turn: %s", interrupted ? "interrupted" : sp_err_msg());
		sp_err_clear();

		return interrupted ? 130 : 1;
	}

	return 0;
}
