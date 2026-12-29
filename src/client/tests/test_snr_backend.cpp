/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Tests of the SNR backend and its selection: the real snr_ssh.py, with a mock
 * ssh and a mock client. No network, no weights and no model are used.
 */

#include <common/sp_test.h>

#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <common/sp_fs.h>
#include <common/sp_proc.h>
#include <common/sp_time.h>

#include <client/cli/model_io.h>
#include <client/cli/snr_turn.h>
#include <client/models/model_backend.h>
#include <client/models/snr_backend.h>
#include <client/spearka-chat/chat.h>
#include <client/state/state_paths.h>

/* Text that a shell would act upon, if one ever read it. */

#define PROMPT "Synthetic $(touch pwned); 'quoted' `id` \"text\""

static const char *root;
static const char *temporary;

/* Records its arguments, then reads until the client closes the connection. */

static const char mock_ssh[] =
	"#!/bin/sh\n"
	"printf '%s\\n' \"$@\" > \"$SNR_TEST_ROOT/ssh.args\"\n"
	"exec cat > /dev/null\n";

/* Records its arguments and the prompt, then behaves as SNR_TEST_MODE says. */

static const char mock_client[] =
	"#!/bin/sh\n"
	"printf '%s\\n' \"$@\" > \"$SNR_TEST_ROOT/client.args\"\n"
	"while [ $# -gt 0 ]; do\n"
	"	case \"$1\" in\n"
	"	--prompt-file) prompt=$2 ;;\n"
	"	--output-text) output=$2 ;;\n"
	"	esac\n"
	"	shift\n"
	"done\n"
	"cat \"$prompt\" > \"$SNR_TEST_ROOT/prompt.seen\"\n"
	"stat -c %a \"$prompt\" \"$(dirname \"$prompt\")\" > \"$SNR_TEST_ROOT/prompt.mode\"\n"
	"case \"$SNR_TEST_MODE\" in\n"
	"fail)\n"
	"	echo 'SNR: mock failure' >&2\n"
	"	echo 'later line' >&2\n"
	"	exit 3 ;;\n"
	"hang)\n"
	"	exec sleep 60 ;;\n"
	"silent)\n"
	"	printf 'text' > \"$output\"\n"
	"	exit 0 ;;\n"
	"partial)\n"
	"	printf 'cut \\303' > \"$output\" ;;\n"
	"*)\n"
	"	printf 'mock text' > \"$output\" ;;\n"
	"esac\n"
	"echo 'loader line' >&2\n"
	"echo \"SNR generation prompt_tokens=5 generated_tokens=3 stop=${SNR_TEST_STOP:-eog}\" \\\n"
	"	\"positions=7 vocabulary=16 prefill_ms=1.5 decode_ms=2.5\" >&2\n";

/**
 * @brief Path of a file of the test.
 *
 * @param name  Its name.
 * @return The absolute path.
 */

static const char *in_root(const char *name)
{
	return sp_path_join(root, name, NULL);
}

/**
 * @brief Creates a file of the test.
 *
 * @param name  Its name.
 * @param text  Its content.
 * @param mode  Its permissions.
 */

static void put(const char *name, const char *text, int mode)
{
	SP_EXPECT_INT(sp_fs_write_file(in_root(name), text, strlen(text),
				       O_WRONLY | O_CREAT | O_TRUNC, mode), 0);
}

/**
 * @brief Reads a file of the test.
 *
 * @param name  Its name.
 * @return Its content; "" when it is missing.
 */

static const char *text_of(const char *name)
{
	const char *text = sp_fs_read_text(in_root(name));

	sp_err_clear();

	return text ? text : "";
}

/**
 * @brief Tells whether a file of the test has a line.
 *
 * @param name  Its name.
 * @param line  The line.
 * @return true when it does.
 */

static bool has_line(const char *name, const char *line)
{
	return sp_splitlines(text_of(name), false)->contains(line);
}

/**
 * @brief Sets a complete configuration, on the mock programs.
 */

static void configure(void)
{
	sp_env_set("SPEARKA_SNR_HOST", "operator@worker.example");
	sp_env_set("SPEARKA_SNR_WORKER", "/remote/snr block server");
	sp_env_set("SPEARKA_SNR_SHARDS", "/remote/one.gguf:/remote/two.gguf");
	sp_env_set("SPEARKA_SNR_MEMORY_LIMIT", "40000");
	sp_env_set("SPEARKA_SNR_CLIENT", in_root("client"));
	sp_env_set("SPEARKA_SNR_CLIENT_PACKAGE", in_root("client.gguf"));
	sp_env_set("SPEARKA_SNR_HEAD_PACKAGE", in_root("head.gguf"));
	sp_env_set("SPEARKA_SNR_PLE_PACKAGE", in_root("ple.gguf"));
	sp_env_set("SPEARKA_SNR_HC_DIR", root);
	sp_env_set("SPEARKA_SNR_BLOCKS", "2");
	sp_env_set("SPEARKA_SNR_CONTEXT", "64");
	sp_env_set("SPEARKA_SNR_MAX_NEW_TOKENS", "12");
	sp_env_set("SPEARKA_SNR_SAMPLING", "greedy");
	sp_env_unset("SPEARKA_SNR_TIMEOUT");
	sp_env_unset("SPEARKA_SNR_TRANSPORT");
	sp_env_unset("SNR_TEST_MODE");
	sp_env_unset("SNR_TEST_STOP");
}

/**
 * @brief Builds the backend as the command line selects it.
 *
 * @return The backend; NULL with a pending error.
 */

static ModelBackend *selected(void)
{
	const char *provider = NULL;
	ModelBackend *backend;

	backend = model_io_create_model_backend(Strv::of("--provider", "snr", NULL), &provider);
	SP_EXPECT_STR(provider, "snr");

	return backend;
}

/**
 * @brief Runs one canonical turn on a prompt.
 *
 * @param prompt  The user's text.
 * @return The turn.
 */

static ModelTurn *turn_on(const char *prompt)
{
	Vec *conversation = Vec::create();
	ModelBackend *backend = selected();

	SP_EXPECT(backend != NULL);

	if (!backend)
		return ModelTurn::create(NULL, NULL, STOP_REASON_ERROR, NULL, sp_err_msg());

	conversation->push(ConversationMessage::of("user", NULL, TextBlock::create(prompt), NULL));

	return backend->complete("", conversation, NULL, false, NULL, NULL);
}

/**
 * @brief Checks that a file does not hold the prompt.
 *
 * @param path  The file.
 */

static void expect_no_prompt(const char *path)
{
	struct sp_bytes *bytes = sp_fs_read_bytes(path);

	SP_EXPECT(bytes != NULL);

	if (bytes && bytes->len)
		SP_EXPECT(!memmem(bytes->data, bytes->len, PROMPT, strlen(PROMPT)));
}

/**
 * @brief Checks that a call left none of its private files.
 *
 * The session settings give every test program a temporary state root, kept
 * until it exits. That exact directory is the only entry accepted, and it must
 * not hold the prompt.
 */

static void expect_clean(void)
{
	const char *state = state_paths_test_state_root();
	Strv *names = sp_fs_listdir(temporary);
	Vec *directories;
	size_t i;
	size_t j;

	SP_EXPECT(state != NULL);
	SP_EXPECT(names != NULL);

	for (i = 0; names && i < names->len; i++)
		SP_EXPECT_STR(sp_path_join(temporary, names->items[i], NULL), state);

	directories = sp_fs_walk(temporary, false);
	SP_EXPECT(directories != NULL);

	for (i = 0; directories && i < directories->len; i++) {
		const struct sp_walk_entry *entry = SP_VEC_AT(struct sp_walk_entry, directories, i);

		for (j = 0; j < entry->filenames->len; j++)
			expect_no_prompt(sp_path_join(entry->dirpath, entry->filenames->items[j], NULL));
	}
}

/**
 * @brief The default stays the OpenAI-compatible backend; "snr" is explicit.
 */

static void test_selection(void)
{
	const char *provider = NULL;
	const char *source = NULL;
	ModelBackend *backend;

	configure();
	backend = model_io_create_model_backend(Strv::create(), &provider);
	SP_EXPECT(backend != NULL);
	SP_EXPECT_STR(provider, "openai-compatible");
	SP_EXPECT_STR(backend ? backend->kind() : NULL, "openai_compatible_backend");

	backend = selected();
	SP_EXPECT(backend != NULL);
	SP_EXPECT_STR(backend ? backend->kind() : NULL, "snr_backend");

	backend = model_io_create_model_backend(Strv::of("--provider=snr", "--model=x", NULL),
						&provider);
	SP_EXPECT(backend == NULL);
	SP_EXPECT(sp_err_is(&ModelBackendConfigurationError));
	sp_err_clear();

	/* The window is the worker's, not SPEARKA_CTX, and no server is asked. */

	SP_EXPECT_INT(model_io_resolve_context_window(
			      spv_dict_of("SPEARKA_CTX", spv_str("32768"), NULL), "http://127.0.0.1:9/v1",
			      "snr", NULL, NULL, &source),
		      64);
	SP_EXPECT_STR(source, "SPEARKA_SNR_CONTEXT");
}

/**
 * @brief Expects the selection to fail for one value of one setting.
 *
 * @param name   Name of the variable, expected in the message.
 * @param value  Its value; NULL to unset it.
 */

static void refuse_setting(const char *name, const char *value)
{
	configure();

	if (value)
		sp_env_set(name, value);
	else
		sp_env_unset(name);

	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_err_is(&ModelBackendConfigurationError));
	SP_EXPECT(sp_contains(sp_err_msg(), name));
	sp_err_clear();
}

/**
 * @brief A missing or invalid setting stops the selection, with its name.
 */

static void test_configuration(void)
{
	static const char *const mandatory[] = {
		"SPEARKA_SNR_HOST", "SPEARKA_SNR_WORKER", "SPEARKA_SNR_SHARDS",
		"SPEARKA_SNR_MEMORY_LIMIT", "SPEARKA_SNR_CLIENT", "SPEARKA_SNR_CLIENT_PACKAGE",
		"SPEARKA_SNR_HEAD_PACKAGE", "SPEARKA_SNR_PLE_PACKAGE", "SPEARKA_SNR_HC_DIR",
		"SPEARKA_SNR_BLOCKS", "SPEARKA_SNR_CONTEXT", "SPEARKA_SNR_MAX_NEW_TOKENS",
		"SPEARKA_SNR_SAMPLING",
	};
	size_t i;

	for (i = 0; i < SP_ARRAY_LEN(mandatory); i++)
		refuse_setting(mandatory[i], NULL);

	refuse_setting("SPEARKA_SNR_SAMPLING", "top_p");
	refuse_setting("SPEARKA_SNR_HOST", "-oProxyCommand=x@y");
	refuse_setting("SPEARKA_SNR_HOST", "worker.example");
	refuse_setting("SPEARKA_SNR_WORKER", "snr-block-server");
	refuse_setting("SPEARKA_SNR_SHARDS", "/remote/one.gguf:");
	refuse_setting("SPEARKA_SNR_CLIENT", "client");
	refuse_setting("SPEARKA_SNR_TRANSPORT", in_root("missing.py"));
	refuse_setting("SPEARKA_SNR_BLOCKS", "1");
	refuse_setting("SPEARKA_SNR_BLOCKS", "41");
	refuse_setting("SPEARKA_SNR_CONTEXT", "0");
	refuse_setting("SPEARKA_SNR_CONTEXT", "4097");
	refuse_setting("SPEARKA_SNR_MAX_NEW_TOKENS", "many");
	refuse_setting("SPEARKA_SNR_TIMEOUT", "0");

	/* One block more than there are packages. */

	configure();
	sp_env_set("SPEARKA_SNR_BLOCKS", "3");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), in_root("2.gguf")));
	sp_err_clear();
}

/**
 * @brief A turn reaches both programs with the configured arguments, and the
 *        prompt only through its private file.
 */

static void test_turn(void)
{
	const char *remote;
	ModelTurn *turn;

	configure();
	turn = turn_on(PROMPT);
	SP_EXPECT(turn != NULL);

	if (!turn)
		return;

	SP_EXPECT_STR(turn->error, NULL);
	SP_EXPECT_STR(turn->text, "mock text");
	SP_EXPECT_INT(turn->stop_reason, STOP_REASON_END_TURN);
	SP_EXPECT_INT(turn->tool_calls->len, 0);
	SP_EXPECT_INT(spv_as_int(spv_get(turn->usage, "input_tokens"), -1), 5);
	SP_EXPECT_INT(spv_as_int(spv_get(turn->usage, "output_tokens"), -1), 3);

	SP_EXPECT_STR(text_of("prompt.seen"), PROMPT);
	SP_EXPECT_STR(text_of("prompt.mode"), "600\n700\n");
	SP_EXPECT(!sp_fs_exists("pwned"));

	remote = text_of("ssh.args");
	SP_EXPECT(has_line("ssh.args", "operator@worker.example"));
	SP_EXPECT(has_line("ssh.args", "StrictHostKeyChecking=yes"));
	SP_EXPECT(has_line("ssh.args", "'/remote/snr block server' --backend cpu --blocks 2 "
				       "--context 64 --memory-limit 40000 --shard /remote/one.gguf "
				       "--shard /remote/two.gguf"));
	SP_EXPECT(!sp_contains(remote, "Synthetic"));
	SP_EXPECT(!sp_contains(remote, "prompt"));

	SP_EXPECT(!sp_contains(text_of("client.args"), "Synthetic"));
	SP_EXPECT(has_line("client.args", "greedy"));
	SP_EXPECT(has_line("client.args", "12"));
	SP_EXPECT(has_line("client.args", in_root("client.gguf")));
	SP_EXPECT(has_line("client.args", in_root("head.gguf")));
	SP_EXPECT(has_line("client.args", in_root("ple.gguf")));
	SP_EXPECT(has_line("client.args", in_root("0.gguf")));
	SP_EXPECT(has_line("client.args", in_root("1.gguf")));
	SP_EXPECT(!has_line("client.args", "--output-tokens"));
	SP_EXPECT(!has_line("client.args", "--output-logits"));
	expect_clean();
}

/**
 * @brief Both limits are reported as a cut answer; a cut character is replaced.
 */

static void test_stop_reasons(void)
{
	ModelTurn *turn;

	configure();
	sp_env_set("SNR_TEST_STOP", "max_tokens");
	turn = turn_on(PROMPT);
	SP_EXPECT_INT(turn ? (int)turn->stop_reason : -1, STOP_REASON_MAX_TOKENS);

	sp_env_set("SNR_TEST_STOP", "context");
	sp_env_set("SNR_TEST_MODE", "partial");
	turn = turn_on(PROMPT);
	SP_EXPECT_INT(turn ? (int)turn->stop_reason : -1, STOP_REASON_MAX_TOKENS);
	SP_EXPECT_STR(turn ? turn->text : NULL, "cut \xef\xbf\xbd");
	expect_clean();
}

/**
 * @brief Expects an error turn, before or after the transport ran.
 *
 * @param turn     The turn.
 * @param message  Expected part of its error.
 */

static void expect_error(const ModelTurn *turn, const char *message)
{
	SP_EXPECT(turn != NULL);

	if (!turn)
		return;

	SP_EXPECT_INT(turn->stop_reason, STOP_REASON_ERROR);
	SP_EXPECT_STR(turn->text, "");
	SP_EXPECT(sp_contains(turn->error ? turn->error : "", message));
	expect_clean();
}

/**
 * @brief A failed run gives its cause, and no text.
 */

static void test_failures(void)
{
	configure();
	sp_env_set("SNR_TEST_MODE", "fail");
	expect_error(turn_on(PROMPT), "status 3: SNR: mock failure");

	sp_env_set("SNR_TEST_MODE", "silent");
	expect_error(turn_on(PROMPT), "without a valid report");

	sp_env_set("SNR_TEST_MODE", "hang");
	sp_env_set("SPEARKA_SNR_TIMEOUT", "1");
	expect_error(turn_on(PROMPT), "SPEARKA_SNR_TIMEOUT");
}

/**
 * @brief What the backend cannot honour is refused, without starting anything.
 */

static void test_unsupported(void)
{
	ConversationMessage *user;
	Vec *conversation = Vec::create();
	Vec *tools = Vec::create();
	ModelBackend *backend;

	configure();
	unlink(in_root("client.args"));
	backend = selected();
	SP_EXPECT(backend != NULL);

	if (!backend)
		return;

	user = ConversationMessage::of("user", NULL, TextBlock::create(PROMPT), NULL);
	conversation->push(user);
	tools->push(ToolDefinition::create("read", "reads", spv_dict()));
	expect_error(backend->complete("Be brief.", conversation, NULL, false, NULL, NULL),
		     "system text");
	expect_error(backend->complete("", conversation, tools, true, NULL, NULL), "tools");
	expect_error(turn_on(""), "1 to 65536 bytes");
	expect_error(turn_on("\xff"), "UTF-8");
	conversation->push(user);
	expect_error(backend->complete("", conversation, NULL, false, NULL, NULL), "history");
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));
}

/**
 * @brief Asks for a cancellation at its second call.
 *
 * @param ctx  Number of calls so far, an int.
 * @return true from the second call on.
 */

static bool stop_soon(void *ctx)
{
	return ++*(int *)ctx > 1;
}

/**
 * @brief The raw entry applies the caller's cap and stops when asked.
 */

static void test_raw_turn(void)
{
	sp_val *message = spv_dict_of("role", spv_str("user"), "content", spv_str(PROMPT), NULL);
	ModelBackend *backend;
	double started;
	int calls = 0;
	RawTurn *turn;

	configure();
	backend = selected();
	SP_EXPECT(backend != NULL);

	if (!backend)
		return;

	turn = backend->complete_messages(spv_list_of(1, message), NULL, 7, NULL, NULL, NULL, NULL);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT_STR(turn ? turn->text : NULL, "mock text");
	SP_EXPECT_STR(turn ? turn->finish_reason : NULL, "stop");
	SP_EXPECT(has_line("client.args", "7"));

	turn = backend->complete_messages(spv_list_of(2, message, message), NULL, 7, NULL, NULL,
					  NULL, NULL);
	SP_EXPECT(turn && sp_contains(turn->error ? turn->error : "", "history"));

	sp_env_set("SNR_TEST_MODE", "hang");
	started = sp_time_monotonic();
	turn = backend->complete_messages(spv_list_of(1, message), NULL, 7, NULL, NULL, stop_soon,
					  &calls);
	SP_EXPECT_STR(turn ? turn->error : NULL, MODEL_BACKEND_CANCELLED_WHILE_STREAMING);
	SP_EXPECT(sp_time_monotonic() - started < 30);
	expect_clean();
}

/**
 * @brief Runs the one-turn command.
 *
 * @param output  Name of its output file.
 * @return Its exit status.
 */

static int run_command(const char *output)
{
	char *argv[] = {
		(char *)"snr-turn", (char *)"--prompt-file", (char *)in_root("prompt.txt"),
		(char *)"--output-text", (char *)in_root(output), NULL,
	};

	return snr_turn_main(5, argv);
}

/**
 * @brief The command writes a private file, never over another one.
 */

static void test_command(void)
{
	struct stat status = {};

	configure();
	put("prompt.txt", PROMPT, 0600);
	SP_EXPECT_INT(run_command("answer.txt"), 0);
	SP_EXPECT_STR(text_of("answer.txt"), "mock text");
	SP_EXPECT_INT(stat(in_root("answer.txt"), &status), 0);
	SP_EXPECT_INT(status.st_mode & 0777, 0600);

	unlink(in_root("client.args"));
	SP_EXPECT_INT(run_command("answer.txt"), 1);
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));

	sp_env_set("SNR_TEST_MODE", "fail");
	SP_EXPECT_INT(run_command("failed.txt"), 1);
	SP_EXPECT(!sp_fs_exists(in_root("failed.txt")));
	expect_clean();
}

/**
 * @brief Sends a signal to this program once the mock client runs.
 *
 * @param name  Name of the signal, without SIG.
 */

static void interrupt_command(const char *name)
{
	static const char script[] =
		"n=0\n"
		"while [ ! -s \"$SNR_TEST_ROOT/prompt.mode\" ] && [ $n -lt 100 ]; do\n"
		"	sleep 0.1\n"
		"	n=$((n + 1))\n"
		"done\n"
		"kill -s \"$1\" \"$2\"\n";
	double started = sp_time_monotonic();
	Popen *sender;

	unlink(in_root("prompt.mode"));
	sender = Popen::create(Strv::of("sh", "-c", script, "sh", name,
					sp_fmt("%lld", (long long)getpid()), NULL), NULL);
	SP_EXPECT(sender != NULL);

	if (!sender)
		return;

	SP_EXPECT_INT(run_command("interrupted.txt"), 130);
	SP_EXPECT(sp_time_monotonic() - started < 25);
	SP_EXPECT(!sp_fs_exists(in_root("interrupted.txt")));
	SP_EXPECT(sender->wait(20));
	expect_clean();
}

/**
 * @brief SIGTERM and a closed terminal end the run and remove its files.
 */

static void test_signals(void)
{
	configure();
	put("prompt.txt", PROMPT, 0600);
	sp_env_set("SNR_TEST_MODE", "hang");
	sp_env_set("SPEARKA_SNR_TIMEOUT", "30");

	/* The test may itself run under nohup, whose choice the command respects. */

	signal(SIGHUP, SIG_DFL);
	interrupt_command("TERM");
	interrupt_command("HUP");
}

/**
 * @brief The interactive chat refuses the provider and starts nothing.
 */

static void test_chat_refusal(void)
{
	char *argv[] = { (char *)"spearka-chat", (char *)"--provider", (char *)"snr", NULL };

	configure();
	unlink(in_root("client.args"));
	SP_EXPECT_INT(chat_main(3, argv), 1);
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));
}

/**
 * @brief Creates the mock programs, and puts them first in the PATH.
 *
 * @return false when the directory cannot be created.
 */

static bool prepare(void)
{
	static const char *const packages[] = {
		"client.gguf", "head.gguf", "ple.gguf", "0.gguf", "1.gguf",
	};
	char path[] = "/tmp/spearka-test-snr-XXXXXX";
	size_t i;

	if (!mkdtemp(path))
		return false;

	root = sp_strdup(path);
	temporary = in_root("tmp");
	SP_EXPECT_INT(sp_fs_mkdir(temporary, 0700, false, false), 0);
	SP_EXPECT_INT(sp_fs_mkdir(in_root("bin"), 0700, false, false), 0);
	put("bin/ssh", mock_ssh, 0700);
	put("client", mock_client, 0700);

	for (i = 0; i < SP_ARRAY_LEN(packages); i++)
		put(packages[i], "synthetic", 0600);

	/* An address nobody listens on: a request to a server would fail. */

	sp_env_set("SPEARKA_API_BASE", "http://127.0.0.1:9/v1");
	sp_env_set("SNR_TEST_ROOT", root);
	sp_env_set("TMPDIR", temporary);
	sp_env_set("PATH", sp_fmt("%s:%s", in_root("bin"), sp_env_get("PATH", "/usr/bin:/bin")));
	sp_env_unset("SPEARKA_REPLAY_TURNS");
	sp_env_unset("SPEARKA_RECORD_TURNS");

	return true;
}

/**
 * @brief Runs every test.
 *
 * @return 0 when every check passed, 1 otherwise.
 */

int main(void)
{
	sp_init();

	if (sp_empty(sp_fs_which("python3", NULL))) {
		fprintf(stderr, "SKIPPED: python3 is not installed, and the SNR transport needs it\n");

		return 0;
	}

	if (!prepare()) {
		fprintf(stderr, "cannot create the directory of the test\n");

		return 1;
	}

	/*
	 * First: the program's arguments are read once, by the first test that
	 * needs a setting, and this one gives its own.
	 */

	SP_RUN(test_chat_refusal);
	SP_RUN(test_selection);
	SP_RUN(test_configuration);
	SP_RUN(test_turn);
	SP_RUN(test_stop_reasons);
	SP_RUN(test_failures);
	SP_RUN(test_unsupported);
	SP_RUN(test_raw_turn);
	SP_RUN(test_command);
	SP_RUN(test_signals);
	sp_err_clear();
	sp_fs_rmtree(root, true);

	return sp_test_report();
}
