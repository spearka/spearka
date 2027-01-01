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
#include <common/sp_term.h>
#include <common/sp_time.h>

#include <client/cli/model_io.h>
#include <client/cli/snr_chat.h>
#include <client/cli/snr_turn.h>
#include <client/models/model_inference.h>
#include <client/spearka-chat/chat.h>
#include <client/state/state_paths.h>

/* Text that a shell would act upon, if one ever read it. */

#define PROMPT "Synthetic $(touch pwned); 'quoted' `id` \"text\""

/* An address nobody listens on: a request to a server would fail. */

#define UNUSED_SERVER "http://127.0.0.1:9/v1"

static const char *root;
static const char *temporary;

/* Records its arguments, then reads until the client closes the connection. */

static const char mock_ssh[] =
	"#!/bin/sh\n"
	"printf '%s\\n' \"$@\" > \"$SNR_TEST_ROOT/ssh.args\"\n"
	"printf R\n"
	"exec cat > /dev/null\n";

/* The live mock consumes real request frames and publishes private results. */
static const char mock_live_client[] = R"PY(#!/usr/bin/env python3
import os, pathlib, struct, sys, tempfile, time

args = sys.argv[1:]
root = pathlib.Path(os.environ["SNR_TEST_ROOT"])
session = pathlib.Path(args[args.index("--session")+1])
progress = pathlib.Path(args[args.index("--session-progress")+1])
control = int(args[args.index("--session-control")+1])
os.umask(0o077)
session.mkdir(mode=0o700)
(root/"client.args").write_text("\n".join(args)+"\n")
number = evaluated = 0
with os.fdopen(control, "rb") as requests, progress.open("wb", buffering=0) as ticks:
 while True:
  header = requests.read(8)
  if not header: break
  size, cap = struct.unpack("!II", header)
  prompt = requests.read(size)
  if len(prompt) != size: sys.exit(2)
  number += 1
  (root/"request.cap").write_text(str(cap)+"\n")
  with tempfile.TemporaryDirectory(dir=session) as work:
   path = pathlib.Path(work)/"prompt"
   path.write_bytes(prompt)
   (root/"prompt.seen").write_bytes(prompt)
   with (root/"prompts.all").open("ab") as f: f.write(prompt)
   (root/"prompt.mode").write_text(f"{path.stat().st_mode&0o777:o}\n{path.parent.stat().st_mode&0o777:o}\n")
  mode_file = root/"live.mode"
  mode = mode_file.read_text() if mode_file.exists() else os.environ.get("SNR_TEST_MODE","")
  if mode == "fail":
   print("SNR: mock failure", file=sys.stderr); sys.exit(3)
  if mode == "overflow":
   print("SNR: the prompt has 70 tokens, the context allows 1 to 64", file=sys.stderr); sys.exit(1)
  if number == 1:
   os.write(1, b"S")
   if os.read(0, 1) != b"R": sys.exit(2)
  if mode == "hang":
   ticks.write(b"."); time.sleep(60); sys.exit(1)
  out = session/f"request-{number}"
  out.mkdir(mode=0o700)
  if mode == "silent":
   (out/"text").write_bytes(b"text"); sys.exit(0)
  reply = b"mock text"
  if mode == "unicode": reply = b"r\xc3\xa9ponse \x1b[2J\n$(touch pwned)"
  if mode == "partial": reply = b"cut \xc3"
  if mode == "answer": reply = (root/"answer").read_bytes()
  n = min(3, cap)
  reuse = 2 if mode == "branch" and number > 1 else evaluated
  prompt_count = reuse+5
  evaluated = prompt_count+n-1
  ticks.write(b"."*(evaluated-reuse-(mode in ("mismatch","prefill_mismatch"))))
  stop = os.environ.get("SNR_TEST_STOP","eog")
  (out/"text").write_bytes(reply)
  (out/"report").write_text(f"{prompt_count} {n} {reuse} {evaluated} 1.5 2.5 {stop}\n")
  (out/".complete").touch()
)PY";

/* Records its arguments and the prompt, then behaves as SNR_TEST_MODE says. */

static const char mock_client[] =
	"#!/bin/sh\n"
	"for arg in \"$@\"; do if [ \"$arg\" = --session-live ]; then exec python3 \"$SNR_TEST_ROOT/live-client\" \"$@\"; fi; done\n"
	"printf '%s\\n' \"$@\" > \"$SNR_TEST_ROOT/client.args\"\n"
	"while [ $# -gt 0 ]; do\n"
	"	case \"$1\" in\n"
	"	--prompt-file) prompt=$2 ;;\n"
	"	--output-text) output=$2 ;;\n"
	"	--progress-file) progress=$2 ;;\n"
	"	--prefill-progress-file) prefill=$2 ;;\n"
	"	esac\n"
	"	shift\n"
	"done\n"
	"cat \"$prompt\" > \"$SNR_TEST_ROOT/prompt.seen\"\n"
	"cat \"$prompt\" >> \"$SNR_TEST_ROOT/prompts.all\"\n"
	"stat -c %a \"$prompt\" \"$(dirname \"$prompt\")\" > \"$SNR_TEST_ROOT/prompt.mode\"\n"
	"case \"$SNR_TEST_MODE\" in fail|overflow) ;; *) printf S ;; esac\n"
	"case \"$SNR_TEST_MODE\" in\n"
	"fail)\n"
	"	echo 'SNR: mock failure' >&2\n"
	"	echo 'later line' >&2\n"
	"	exit 3 ;;\n"
	"overflow)\n"
	"	echo 'SNR: the prompt has 70 tokens, the context allows 1 to 64' >&2\n"
	"	exit 1 ;;\n"
	"unicode)\n"
	"	printf 'r\\303\\251ponse \\033[2J\\n$(touch pwned)' > \"$output\" ;;\n"
	"hang)\n"
	"	if [ -n \"$prefill\" ]; then (umask 077; printf . > \"$prefill\"); fi\n"
	"	exec sleep 60 ;;\n"
	"silent)\n"
	"	printf 'text' > \"$output\"\n"
	"	exit 0 ;;\n"
	"answer)\n"
	"	cat \"$SNR_TEST_ROOT/answer\" > \"$output\" ;;\n"
	"partial)\n"
	"	printf 'cut \\303' > \"$output\" ;;\n"
	"*)\n"
	"	printf 'mock text' > \"$output\" ;;\n"
	"esac\n"
	"if [ -n \"$prefill\" ]; then\n"
	"	(umask 077; if [ \"$SNR_TEST_MODE\" = prefill_mismatch ]; then printf ....; else printf .....; fi > \"$prefill\")\n"
	"fi\n"
	"if [ -n \"$progress\" ]; then\n"
	"	(umask 077; if [ \"$SNR_TEST_MODE\" = mismatch ]; then printf ..; else printf ...; fi > \"$progress\")\n"
	"fi\n"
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

static void set_mode(const char *mode)
{
	sp_env_set("SNR_TEST_MODE", mode);
	put("live.mode", mode, 0600);
}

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
	sp_env_unset("SPEARKA_SNR_SEED");
	sp_env_unset("SPEARKA_SNR_PREFILL_BATCH");
	sp_env_unset("SPEARKA_SNR_CHECKPOINTS");
	sp_env_unset("SPEARKA_SNR_WORKER_THREADS");
	sp_env_unset("SPEARKA_TEMP");
	sp_env_unset("SPEARKA_SNR_BACKEND");
	sp_env_unset("SPEARKA_SNR_DEVICE");
	sp_env_unset("SPEARKA_SNR_HEAD_BACKEND");
	sp_env_unset("SPEARKA_SNR_HC_CUDA");
	sp_env_unset("SPEARKA_SNR_HEAD_DEVICE");
	sp_env_unset("SPEARKA_SNR_HEAD_MEMORY_LIMIT");
	sp_env_unset("SPEARKA_SNR_TIMEOUT");
	sp_env_unset("SPEARKA_SNR_TRANSPORT");
	sp_env_unset("SNR_TEST_MODE");
	unlink(in_root("live.mode"));
	sp_env_unset("SNR_TEST_STOP");
}

/**
 * @brief Builds the backend as the command line selects it.
 *
 * @return The backend; NULL with a pending error.
 */

static ModelInference *selected(void)
{
	const char *provider = NULL;
	ModelInference *backend;

	backend = model_io_create_model_inference(Strv::of("--provider", "snr", NULL), &provider);
	SP_EXPECT_STR(provider, "snr");

	return backend;
}

/**
 * @brief Builds the backend as the one-turn command uses it, without a template.
 *
 * @return The backend; NULL with a pending error.
 */

static ModelInference *selected_raw(void)
{
	ModelInference *backend = selected();

	if (backend)
		static_cast<ModelInference *>(backend)->chat = false;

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
	ModelInference *backend = selected_raw();

	SP_EXPECT(backend != NULL);

	if (!backend)
		return ModelTurn::create(NULL, NULL, STOP_REASON_ERROR, NULL, sp_err_msg());

	conversation->push(ConversationMessage::of("user", NULL, TextBlock::create(prompt), NULL));

	ModelTurn *turn = backend->complete("", conversation, NULL, false, NULL, NULL);
	backend->close_session();
	return turn;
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
 * @brief Expects a command line to select a backend.
 *
 * @param arguments  The arguments after the program name.
 * @param kind       The kind of the backend.
 */

static void expect_kind(const Strv *arguments, const char *kind)
{
	const char *provider = NULL;
	ModelInference *backend = model_io_create_model_inference(arguments, &provider);

	SP_EXPECT_STR(backend ? backend->kind() : sp_err_msg(), kind);
	sp_err_clear();
}

/**
 * @brief SNR is the only inference mechanism; a server provider is refused.
 */

static void test_selection(void)
{
	const char *provider = NULL;
	const char *source = NULL;
	ModelInference *backend;

	configure();
	expect_kind(Strv::of("--provider", "snr", NULL), "snr");

	/* A server provider no longer exists, on the command line or in the environment. */

	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::of("--provider", "openai-compatible", NULL),
							&provider, NULL),
		      -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	sp_err_clear();

	sp_env_set("SPEARKA_CHAT_PROVIDER", "openai-compatible");
	SP_EXPECT_INT(model_io_model_provider_from_argv(Strv::create(), &provider, NULL), -1);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	sp_err_clear();
	sp_env_unset("SPEARKA_CHAT_PROVIDER");

	/* No provider named: the native backend is the selection. */

	sp_env_unset("SPEARKA_API_BASE");
	expect_kind(Strv::create(), "snr");

	/* An incomplete configuration is an error: no server is used instead. */

	sp_env_unset("SPEARKA_SNR_HOST");
	backend = model_io_create_model_inference(Strv::create(), &provider);
	SP_EXPECT(backend == NULL);
	SP_EXPECT_STR(provider, "snr");
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_SNR_HOST"));
	sp_err_clear();
	configure();
	sp_env_set("SPEARKA_API_BASE", UNUSED_SERVER);

	backend = model_io_create_model_inference(Strv::of("--provider=snr", "--model=x", NULL),
						&provider);
	SP_EXPECT(backend == NULL);
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
	sp_err_clear();

	/* The window is the worker's, not SPEARKA_CTX, and no server is asked. */

	SP_EXPECT_INT(model_io_resolve_context_window(&source), 64);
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
	SP_EXPECT(sp_err_is(&ModelInferenceConfigurationError));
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
	refuse_setting("SPEARKA_SNR_SEED", "42");
	configure();
	sp_env_set("SPEARKA_SNR_SAMPLING", "harness");
	sp_env_set("SPEARKA_TEMP", "nan");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_TEMP"));
	sp_err_clear();
	sp_env_set("SPEARKA_TEMP", "0.25");
	sp_env_set("SPEARKA_SNR_SEED", "4294967296");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_SNR_SEED"));
	sp_err_clear();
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
	refuse_setting("SPEARKA_SNR_PREFILL_BATCH", "1");
	refuse_setting("SPEARKA_SNR_PREFILL_BATCH", "9");
	refuse_setting("SPEARKA_SNR_WORKER_THREADS", "0");
	refuse_setting("SPEARKA_SNR_WORKER_THREADS", "9");
	refuse_setting("SPEARKA_SNR_WORKER_THREADS", "many");
	configure();
	sp_env_set("SPEARKA_SNR_BACKEND", "cuda");
	sp_env_set("SPEARKA_SNR_WORKER_THREADS", "8");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_SNR_WORKER_THREADS"));
	sp_err_clear();
	configure();
	sp_env_set("SPEARKA_SNR_PREFILL_BATCH", "8");
	sp_env_set("SPEARKA_SNR_CONTEXT", "8192");
	SP_EXPECT(selected() != NULL);
	sp_env_set("SPEARKA_SNR_CONTEXT", "8193");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_SNR_CONTEXT"));
	sp_err_clear();
	sp_env_set("SPEARKA_SNR_CHECKPOINTS", "1");
	sp_env_set("SPEARKA_SNR_CONTEXT", "1048576");
	SP_EXPECT(selected() != NULL);
	sp_env_set("SPEARKA_SNR_CONTEXT", "1048577");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_SNR_CONTEXT"));
	sp_err_clear();
	configure();
	sp_env_set("SPEARKA_SNR_BACKEND", "cuda");
	sp_env_set("SPEARKA_SNR_PREFILL_BATCH", "8");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_SNR_PREFILL_BATCH"));
	sp_err_clear();
	refuse_setting("SPEARKA_SNR_MAX_NEW_TOKENS", "many");
	refuse_setting("SPEARKA_SNR_TIMEOUT", "0");
	refuse_setting("SPEARKA_SNR_BACKEND", "gpu");
	refuse_setting("SPEARKA_SNR_HEAD_BACKEND", "gpu");
	refuse_setting("SPEARKA_SNR_HC_CUDA", "2");
	refuse_setting("SPEARKA_SNR_HC_CUDA", "1");

	/* With the CPU, the default, these settings would have no effect. */

	refuse_setting("SPEARKA_SNR_DEVICE", "0");
	refuse_setting("SPEARKA_SNR_HEAD_DEVICE", "0");
	refuse_setting("SPEARKA_SNR_HEAD_MEMORY_LIMIT", "1024");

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
	SP_EXPECT(has_line("client.args", "--head-backend"));
	SP_EXPECT(!has_line("client.args", "cuda"));
	SP_EXPECT(!has_line("client.args", "--head-device"));
	SP_EXPECT(!has_line("client.args", "--head-memory-limit"));
	SP_EXPECT(!has_line("client.args", "--prefill-batch"));
	expect_clean();

	configure();
	sp_env_set("SPEARKA_SNR_PREFILL_BATCH", "8");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(sp_contains(text_of("client.args"), "--prefill-batch\n8\n"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--protocol 4"));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "--threads"));
	expect_clean();

	configure();
	sp_env_set("SPEARKA_SNR_WORKER_THREADS", "8");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--threads 8"));
	SP_EXPECT(!has_line("client.args", "--threads"));
	SP_EXPECT(!has_line("client.args", "--worker-threads"));
	expect_clean();

	configure();
	sp_env_set("SPEARKA_SNR_SAMPLING", "harness");
	sp_env_set("SPEARKA_TEMP", "0.75");
	sp_env_set("SPEARKA_SNR_SEED", "42");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(has_line("client.args", "harness"));
	SP_EXPECT(has_line("client.args", "--temperature"));
	SP_EXPECT(has_line("client.args", "0.75"));
	SP_EXPECT(has_line("client.args", "--seed"));
	SP_EXPECT(has_line("client.args", "42"));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "--temperature"));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "--seed"));
	expect_clean();
}

/**
 * @brief The worker and the local head take their backend from separate settings.
 */

static void test_backends(void)
{
	ModelTurn *turn;

	configure();
	sp_env_set("SPEARKA_SNR_HEAD_BACKEND", "cuda");
	sp_env_set("SPEARKA_SNR_HEAD_DEVICE", "1");
	sp_env_set("SPEARKA_SNR_HEAD_MEMORY_LIMIT", "1536");
	sp_env_set("SPEARKA_SNR_HC_CUDA", "1");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(sp_contains(text_of("client.args"), "--worker-backend\ncpu\n"));
	SP_EXPECT(sp_contains(text_of("client.args"),
			      "--head-backend\ncuda\n--head-device\n1\n--head-memory-limit\n1536\n"));
	SP_EXPECT(sp_contains(text_of("client.args"), "--hc-cuda\n"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--backend cpu --blocks 2"));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "cuda"));

	configure();
	sp_env_set("SPEARKA_SNR_BACKEND", "cuda");
	sp_env_set("SPEARKA_SNR_DEVICE", "2");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(sp_contains(text_of("client.args"), "--worker-backend\ncuda\n"));
	SP_EXPECT(sp_contains(text_of("client.args"), "--head-backend\ncpu\n"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--backend cuda --device 2 --blocks 2"));
	expect_clean();

	/* GPU worker with native persistence uses the same protocol and forwarder. */

	sp_env_set("SPEARKA_SNR_CHECKPOINTS", "1");
	sp_env_set("SPEARKA_SNR_PREFILL_BATCH", "8");
	sp_env_set("SPEARKA_SNR_CONTEXT", "8192");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(has_line("client.args", "--checkpoints"));
	SP_EXPECT(sp_contains(text_of("client.args"), "--prefill-batch\n8\n"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--protocol 5"));
	expect_clean();
	sp_env_set("SPEARKA_SNR_PREFILL_BATCH", "32");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(sp_contains(text_of("client.args"), "--prefill-batch\n32\n"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--protocol 6"));
	expect_clean();

	configure();
	sp_env_set("SPEARKA_SNR_BACKEND", "auto");
	sp_env_set("SPEARKA_SNR_HEAD_BACKEND", "auto");
	sp_env_set("SPEARKA_SNR_HC_CUDA", "1");
	sp_env_set("SPEARKA_SNR_DEVICE", "0");
	sp_env_set("SPEARKA_SNR_HEAD_DEVICE", "0");
	sp_env_set("SPEARKA_SNR_HEAD_MEMORY_LIMIT", "64");
	sp_env_set("SPEARKA_SNR_WORKER_THREADS", "8");
	sp_env_set("SPEARKA_SNR_CHECKPOINTS", "1");
	sp_env_set("SPEARKA_SNR_PREFILL_BATCH", "32");
	sp_env_set("SPEARKA_SNR_CONTEXT", "8192");
	turn = turn_on(PROMPT);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT(sp_contains(text_of("client.args"), "--worker-backend\nauto\n"));
	SP_EXPECT(sp_contains(text_of("client.args"), "--head-backend\nauto\n"));
	SP_EXPECT(sp_contains(text_of("client.args"), "--hc-cuda\n"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--backend auto --device 0 --threads 8"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--protocol 6"));
	expect_clean();

	/* The backend is right here: only the number is refused. */

	sp_env_set("SPEARKA_SNR_DEVICE", "64");
	SP_EXPECT(selected() == NULL);
	SP_EXPECT(sp_contains(sp_err_msg(), "SPEARKA_SNR_DEVICE must be 0 to 63"));
	sp_err_clear();
	configure();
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
	set_mode("partial");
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
	set_mode("fail");
	expect_error(turn_on(PROMPT), "status 3): SNR: mock failure");

	set_mode("silent");
	expect_error(turn_on(PROMPT), "without a valid report");

	set_mode("hang");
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
	ModelInference *backend;

	configure();
	unlink(in_root("client.args"));
	backend = selected_raw();
	SP_EXPECT(backend != NULL);

	if (!backend)
		return;

	user =ConversationMessage::of("user", NULL, TextBlock::create(PROMPT), NULL);
	conversation->push(user);
	tools->push(ToolDefinition::create("read", "reads", spv_dict()));
	expect_error(backend->complete("Be brief.", conversation, NULL, false, NULL, NULL),
		     "system text");
	expect_error(backend->complete("", conversation, tools, true, NULL, NULL), "tools");
	expect_error(turn_on(""), "1 to 8388608 bytes");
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

/** @brief Counts liveness ticks, not final text. */

static void count_tick(void *ctx)
{
	++*(int *)ctx;
}

/** @brief Branch restore can evaluate more tokens cumulatively than the context. */
static void test_checkpoint_progress(void)
{
	configure();
	sp_env_set("SPEARKA_SNR_CHECKPOINTS", "1");
	set_mode("branch");
	ModelInference *inference = selected_raw();
	SP_EXPECT(inference != NULL);
	if (!inference)
		return;
	for (int i = 0; i < 12; i++) {
		int ticks = 0;
		sp_val *messages = spv_list_of(1,
			spv_dict_of("role", spv_str("user"), "content", spv_str(PROMPT), NULL));
		RawTurn *turn = inference->complete_messages(messages, NULL, 7, count_tick, &ticks,
							    NULL, NULL);
		SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
		SP_EXPECT_INT(ticks, 7);
		SP_EXPECT_INT(turn ? spv_get_int(turn->metrics, "cached_prompt_tokens", -1) : -1,
			      i ? 2 : 0);
	}
	SP_EXPECT(has_line("client.args", "--checkpoints"));
	SP_EXPECT(sp_contains(text_of("ssh.args"), "--protocol 5"));
	inference->close_session();
	configure();
}

/** @brief Stops only after a tick is delivered. */

static bool stop_after_tick(void *ctx)
{
	return *(int *)ctx > 0;
}

/**
 * @brief The raw entry applies the caller's cap and stops when asked.
 */

static void test_raw_turn(void)
{
	sp_val *message = spv_dict_of("role", spv_str("user"), "content", spv_str(PROMPT), NULL);
	ModelInference *backend;
	double started;
	int calls = 0;
	int ticks = 0;
	RawTurn *turn;

	configure();
	backend = selected_raw();
	SP_EXPECT(backend != NULL);

	if (!backend)
		return;

	turn =backend->complete_messages(spv_list_of(1, message), NULL, 7, NULL, NULL, NULL, NULL);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT_STR(turn ? turn->text : NULL, "mock text");
	SP_EXPECT_STR(turn ? turn->finish_reason : NULL, "stop");
	SP_EXPECT_STR(text_of("request.cap"), "7\n");

	turn = backend->complete_messages(spv_list_of(1, message), NULL, 7, count_tick, &ticks,
					  NULL, NULL);
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT_INT(ticks, 7);
	SP_EXPECT(has_line("client.args", "--session-progress"));
	SP_EXPECT(!has_line("ssh.args", "--progress-file"));
	SP_EXPECT(!has_line("client.args", "--prefill-progress-file"));
	SP_EXPECT(!has_line("ssh.args", "--prefill-progress-file"));
	SP_EXPECT(!has_line("ssh.args", "--parent-pid"));
	SP_EXPECT(!has_line("client.args", "--parent-pid"));

	set_mode("mismatch");
	ticks = 0;
	turn = backend->complete_messages(spv_list_of(1, message), NULL, 7, count_tick, &ticks,
					  NULL, NULL);
	SP_EXPECT(turn && sp_contains(turn->error ? turn->error : "", "progress"));
	SP_EXPECT_INT(ticks, 6);
	expect_clean();

	set_mode("prefill_mismatch");
	ticks = 0;
	turn = backend->complete_messages(spv_list_of(1, message), NULL, 7, count_tick, &ticks,
					  NULL, NULL);
	SP_EXPECT(turn && sp_contains(turn->error ? turn->error : "", "progress"));
	SP_EXPECT_INT(ticks, 6);
	expect_clean();

	turn = backend->complete_messages(spv_list_of(2, message, message), NULL, 7, NULL, NULL,
					  NULL, NULL);
	SP_EXPECT(turn && sp_contains(turn->error ? turn->error : "", "history"));

	set_mode("hang");
	started = sp_time_monotonic();
	turn = backend->complete_messages(spv_list_of(1, message), NULL, 7, NULL, NULL, stop_soon,
					  &calls);
	SP_EXPECT_STR(turn ? turn->error : NULL, MODEL_BACKEND_CANCELLED_WHILE_STREAMING);
	SP_EXPECT(sp_time_monotonic() - started < 30);
	expect_clean();

	ticks = 0;
	started = sp_time_monotonic();
	turn = backend->complete_messages(spv_list_of(1, message), NULL, 7, count_tick, &ticks,
					  stop_after_tick, &ticks);
	SP_EXPECT_STR(turn ? turn->error : NULL, MODEL_BACKEND_CANCELLED_WHILE_STREAMING);
	SP_EXPECT_INT(ticks, 1);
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

	set_mode("fail");
	SP_EXPECT_INT(run_command("failed.txt"), 1);
	SP_EXPECT(!sp_fs_exists(in_root("failed.txt")));
	expect_clean();
}

/**
 * @brief Prepares a signal for this program, sent once the mock client runs.
 *
 * @param name  Name of the signal, without SIG.
 * @return The process that sends it; NULL when it did not start.
 */

static Popen *send_when_running(const char *name)
{
	static const char script[] =
		"n=0\n"
		"while [ ! -s \"$SNR_TEST_ROOT/prompt.mode\" ] && [ $n -lt 100 ]; do\n"
		"	sleep 0.1\n"
		"	n=$((n + 1))\n"
		"done\n"
		"kill -s \"$1\" \"$2\"\n";
	Popen *sender;

	unlink(in_root("prompt.mode"));
	sender = Popen::create(Strv::of("sh", "-c", script, "sh", name,
					sp_fmt("%lld", (long long)getpid()), NULL), NULL);
	SP_EXPECT(sender != NULL);

	return sender;
}

/**
 * @brief Expects a signal to end the one-turn command.
 *
 * @param name  Name of the signal, without SIG.
 */

static void interrupt_command(const char *name)
{
	double started = sp_time_monotonic();
	Popen *sender = send_when_running(name);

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
	set_mode("hang");
	sp_env_set("SPEARKA_SNR_TIMEOUT", "30");

	/* The test may itself run under nohup, whose choice the command respects. */

	signal(SIGHUP, SIG_DFL);
	interrupt_command("TERM");
	interrupt_command("HUP");
}

/* The lines typed in a chat, and the prompt file that each one left behind. */

static const Strv *typed;
static size_t next_line;
static Strv *prompts;

/**
 * @brief Types the next line of the test.
 *
 * "^C" is Ctrl-C at the prompt, and "mode:NAME" first changes what the mock
 * client does.
 *
 * @param prompt  Unused.
 * @return The line; NULL with a pending error at the end, or for Ctrl-C.
 */

static char *type_line(const char *prompt)
{
	const char *line;

	(void)prompt;

	if (sp_fs_exists(in_root("prompt.seen"))) {
		prompts->push(text_of("prompt.seen"));
		unlink(in_root("prompt.seen"));
	}

	while (next_line < typed->len) {
		line = typed->items[next_line++];

		if (sp_startswith(line, "mode:")) {
			set_mode(line + strlen("mode:"));
			continue;
		}

		if (sp_streq(line, "^C"))
			return static_cast<char *>(sp_raise(&KeyboardInterrupt, "%s", ""));

		return sp_strdup(line);
	}

	return static_cast<char *>(sp_raise(&EOFError, "%s", ""));
}

/**
 * @brief Runs a command that reads lines, its output kept in two files.
 *
 * @param command  Its entry point.
 * @param options  Its arguments; NULL for none.
 * @param lines    The lines to type.
 * @return Its exit status.
 */

static int run_typed(int (*command)(int, char **), const Strv *options, const Strv *lines)
{
	Strv *arguments = Strv::of("spearka-chat", NULL);
	int saved[2] = { dup(STDOUT_FILENO), dup(STDERR_FILENO) };
	int files[2];
	int status;

	if (options)
		arguments->extend(options);

	typed = lines;
	next_line = 0;
	prompts = Strv::create();
	unlink(in_root("prompt.seen"));
	unlink(in_root("client.args"));
	files[0] = open(in_root("out"), O_WRONLY | O_CREAT | O_TRUNC, 0600);
	files[1] = open(in_root("err"), O_WRONLY | O_CREAT | O_TRUNC, 0600);
	fflush(NULL);
	dup2(files[0], STDOUT_FILENO);
	dup2(files[1], STDERR_FILENO);
	sp_term_set_input_hook(type_line);

	status = command((int)arguments->len, Strv::to_argv(arguments));

	sp_term_set_input_hook(NULL);
	fflush(NULL);
	dup2(saved[0], STDOUT_FILENO);
	dup2(saved[1], STDERR_FILENO);
	close(saved[0]);
	close(saved[1]);
	close(files[0]);
	close(files[1]);

	return status;
}

/**
 * @brief Runs the text-only diagnostic.
 *
 * @param options  Its arguments; NULL for none.
 * @param lines    The lines to type.
 * @return Its exit status.
 */

static int run_chat(const Strv *options, const Strv *lines)
{
	return run_typed(snr_chat_main, options, lines);
}

/**
 * @brief Checks the conversation one turn gave to the client.
 *
 * @param index     Position of the turn.
 * @param expected  The messages, as JSON.
 */

static void expect_messages(size_t index, const char *expected)
{
	SP_EXPECT(index < prompts->len);

	if (index < prompts->len)
		SP_EXPECT_STR(prompts->items[index],
			      sp_fmt("{\"version\": 2, \"messages\": [%s], \"tools\": []}", expected));
}

/**
 * @brief The turns carry the system text and the answered history; a reset
 *        keeps the system text only. No session state is opened.
 */

static void test_chat_turns(void)
{
#define SYSTEM_JSON "{\"role\": \"system\", \"content\": \"Sois bref \xe2\x9c\x93\\n\"}"
#define FIRST_JSON "{\"role\": \"user\", \"content\": \"\xc3\x89t\xc3\xa9 \\\"<|im_end|>\\\"\"}"
	configure();
	put("system.txt", "Sois bref \xe2\x9c\x93\n", 0600);
	SP_EXPECT_INT(run_chat(Strv::of("--system-file", in_root("system.txt"), NULL),
			       Strv::of("\xc3\x89t\xc3\xa9 \"<|im_end|>\"", "", " /etc", "^C", "/reset",
					"after", NULL)),
		      0);

	SP_EXPECT_INT(prompts->len, 3);
	expect_messages(0, SYSTEM_JSON ", " FIRST_JSON);
	expect_messages(1, SYSTEM_JSON ", " FIRST_JSON
			", {\"role\": \"assistant\", \"content\": \"mock text\"}"
			", {\"role\": \"user\", \"content\": \" /etc\"}");
	expect_messages(2, SYSTEM_JSON ", {\"role\": \"user\", \"content\": \"after\"}");
	SP_EXPECT(sp_contains(text_of("out"), "mock text"));
	SP_EXPECT_STR(text_of("prompt.mode"), "600\n700\n");
#undef SYSTEM_JSON
#undef FIRST_JSON

	/* The text is neither an argument, local or remote, nor in the messages. */

	SP_EXPECT(has_line("client.args", "--chat"));
	SP_EXPECT(!has_line("client.args", "--parse-special"));
	SP_EXPECT(!sp_contains(text_of("client.args"), "after"));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "after"));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "chat"));
	SP_EXPECT(!sp_contains(text_of("err"), "Sois"));
	SP_EXPECT(!sp_fs_exists(sp_path_join(state_paths_test_state_root(), "audit", NULL)));
	expect_clean();
}

/**
 * @brief What the model or the operator writes is never run, and the answer
 *        cannot drive the terminal.
 */

static void test_chat_runs_nothing(void)
{
	configure();
	SP_EXPECT_INT(run_chat(NULL, Strv::of("!touch pwned", "/run touch pwned", "/exit", "unread", NULL)),
		      0);
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));
	SP_EXPECT(sp_contains(text_of("err"), "unknown command"));

	SP_EXPECT_INT(run_chat(NULL, Strv::of("mode:unicode", "question", NULL)), 0);
	SP_EXPECT(sp_contains(text_of("out"), "r\xc3\xa9ponse \xef\xbf\xbd[2J\n$(touch pwned)"));
	SP_EXPECT(!sp_contains(text_of("out"), "\033"));
	SP_EXPECT(!sp_fs_exists("pwned"));
	expect_clean();
}

/**
 * @brief A turn that fails is reported and leaves the history as it was.
 */

static void test_chat_failures(void)
{
	configure();
	SP_EXPECT_INT(run_chat(NULL, Strv::of("first", "mode:overflow", "too long", "mode:ok", "next",
					      NULL)),
		      0);
	SP_EXPECT(sp_contains(text_of("err"), "the prompt has 70 tokens, the context allows 1 to 64"));
	SP_EXPECT(sp_contains(text_of("err"), "/reset"));
	SP_EXPECT_INT(prompts->len, 3);
	expect_messages(2, "{\"role\": \"user\", \"content\": \"first\"}"
			", {\"role\": \"assistant\", \"content\": \"mock text\"}"
			", {\"role\": \"user\", \"content\": \"next\"}");
	expect_clean();

	/* Too long for the prompt file itself: refused before anything starts. */

	SP_EXPECT_INT(run_chat(NULL, Strv::of(sp_repeat("a", SNR_BACKEND_MAX_PROMPT), NULL)), 0);
	SP_EXPECT(sp_contains(text_of("err"), "the conversation is too long"));
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));
}

/**
 * @brief Ctrl-C cancels the turn only; SIGTERM and SIGHUP end the chat.
 */

static void test_chat_signals(void)
{
	static const char *const final[] = { "TERM", "HUP" };
	Popen *sender;
	size_t i;

	configure();
	sp_env_set("SPEARKA_SNR_TIMEOUT", "30");
	sender = send_when_running("INT");
	SP_EXPECT_INT(run_chat(NULL, Strv::of("mode:hang", "cancelled", "mode:ok", "again", NULL)), 0);
	SP_EXPECT(sp_contains(text_of("err"), "interrupted"));
	SP_EXPECT_INT(prompts->len, 2);
	expect_messages(1, "{\"role\": \"user\", \"content\": \"again\"}");
	SP_EXPECT(sender && sender->wait(20));
	expect_clean();

	signal(SIGHUP, SIG_DFL);

	for (i = 0; i < SP_ARRAY_LEN(final); i++) {
		sender = send_when_running(final[i]);
		SP_EXPECT_INT(run_chat(NULL, Strv::of("mode:hang", PROMPT, "mode:ok", "unread", NULL)), 130);
		SP_EXPECT_INT(next_line, 2);
		SP_EXPECT(sender && sender->wait(20));
		expect_clean();
	}
}

/**
 * @brief Expects the chat to refuse one option, without quoting its value.
 *
 * @param option  The argument.
 * @param name    What the message must name.
 */

static void refuse_option(const char *option, const char *name)
{
	SP_EXPECT_INT(run_chat(Strv::of(option, NULL), Strv::of("unread", NULL)), 2);
	SP_EXPECT(sp_contains(text_of("err"), name));
	SP_EXPECT(!sp_contains(text_of("err"), "private"));
	SP_EXPECT_INT(next_line, 0);
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));
}

/**
 * @brief The chat starts only with what it supports.
 */

static void test_chat_refusals(void)
{
	static const char *const options[] = {
		"--auto", "--ask", "--safe", "--here", "--events", "--thinking", "--ctx", "--reds",
	};
	size_t i;

	configure();

	for (i = 0; i < SP_ARRAY_LEN(options); i++)
		refuse_option(options[i], options[i]);

	refuse_option("--corpus=private", "--corpus");
	refuse_option("--model=private", "--model");
	refuse_option("private", "not an option");
	refuse_option("--system-file", "--system-file takes one file");

	SP_EXPECT_INT(run_chat(Strv::of("--system-file", in_root("missing.txt"), NULL), Strv::create()), 1);
	put("system.txt", "\xff", 0600);
	SP_EXPECT_INT(run_chat(Strv::of("--system-file", in_root("system.txt"), NULL), Strv::create()), 1);

	sp_env_set("SPEARKA_RECORD_TURNS", in_root("record"));
	SP_EXPECT_INT(run_chat(NULL, Strv::of("unread", NULL)), 1);
	SP_EXPECT_INT(next_line, 0);
	sp_env_unset("SPEARKA_RECORD_TURNS");

	/* An incomplete configuration is an error, not a reason to use a server. */

	sp_env_unset("SPEARKA_SNR_HOST");
	SP_EXPECT_INT(run_chat(NULL, Strv::of("unread", NULL)), 1);
	SP_EXPECT(sp_contains(text_of("err"), "SPEARKA_SNR_HOST"));
	SP_EXPECT_INT(next_line, 0);
}

/**
 * @brief Runs the session of the harness in an empty project.
 *
 * @param lines  The lines to type.
 * @return Its exit status.
 */

static int run_session(const Strv *lines)
{
	const char *before = sp_fs_getcwd();
	int status;

	/* Settings settle once in this test process; mirror the --fresh switch. */
	sp_env_set("SPEARKA_FRESH", "1");
	unlink(in_root("prompts.all"));
	SP_EXPECT_INT(chdir(in_root("project")), 0);
	status = run_typed(chat_main, Strv::of("--here", "--fresh", "--safe", NULL), lines);
	SP_EXPECT_INT(chdir(before), 0);

	return status;
}

/**
 * @brief A launch that names no provider runs the harness on SNR, or is refused.
 */

static void test_session(void)
{
	const char *seen;

	configure();
	sp_env_set("SPEARKA_SNR_CONTEXT", "4096");
	sp_env_unset("SPEARKA_API_BASE");
	SP_EXPECT_INT(run_session(Strv::of("What does this project do?", NULL)), 0);

	/* The prompt is the harness's: its instructions and tools, not the text alone. */

	seen = text_of("prompts.all");
	SP_EXPECT(sp_contains(seen, "You are SPEARKA, a coding agent."));
	SP_EXPECT(sp_contains(seen, "\"tools\": ["));
	SP_EXPECT(sp_contains(seen, "What does this project do?"));
	SP_EXPECT(sp_contains(text_of("out"), "mock text"));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "project do"));
	SP_EXPECT(!sp_contains(text_of("client.args"), "project do"));

	sp_env_unset("SPEARKA_SNR_HOST");
	SP_EXPECT_INT(run_session(Strv::of("unread", NULL)), 1);
	SP_EXPECT(sp_contains(text_of("out"), "SPEARKA_SNR_HOST"));
	SP_EXPECT_INT(next_line, 0);
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));

	configure();
	sp_env_set("SPEARKA_API_BASE", UNUSED_SERVER);
	SP_EXPECT_INT(run_session(Strv::of("What does this project do?", NULL)), 0);
	SP_EXPECT(sp_contains(text_of("prompts.all"), "What does this project do?"));
}

#define CALL(name, value)                                                                       \
	"<tool_call>\n<function=" name ">\n<parameter=path>\n" value "\n</parameter>\n"         \
	"<parameter=limit>\n20\n</parameter>\n</function>\n</tool_call>"

/**
 * @brief Gives the declaration of the one tool these tests offer.
 *
 * @return The parameters of "read_file".
 */

static sp_val *read_file_schema(void)
{
	return spv_dict_of(
		"type", spv_str("object"), "properties",
		spv_dict_of("path", spv_dict_of("type", spv_str("string"), NULL), "limit",
			    spv_dict_of("type", spv_str("integer"), NULL), NULL),
		NULL);
}

/**
 * @brief Runs one turn of the coding core's form, with an answer of the test.
 *
 * @param messages  The messages.
 * @param offered   Whether "read_file" is offered.
 * @param answer    What the model writes.
 * @return The turn; NULL with a pending error.
 */

static RawTurn *answered(const sp_val *messages, bool offered, const char *answer)
{
	ModelInference *backend = selected();
	sp_val *function = spv_dict_of("name", spv_str("read_file"), "description", spv_str("reads"),
				       "parameters", read_file_schema(), NULL);
	sp_val *tools = spv_list();

	if (offered)
		spv_append(tools, spv_dict_of("type", spv_str("function"), "function", function, NULL));

	put("answer", answer, 0600);
	set_mode("answer");
	SP_EXPECT(backend != NULL);

	RawTurn *turn = backend ? backend->complete_messages(messages, tools, 7, NULL, NULL, NULL, NULL) : NULL;
	if (backend)
		backend->close_session();
	return turn;
}

/**
 * @brief What the harness composed reaches the client whole, and only there.
 */

static void test_composed_context(void)
{
	sp_val *function = spv_dict_of("name", spv_str("read_file"), "arguments",
				       spv_str("{\"path\": \"a.c\"}"), NULL);
	sp_val *call = spv_dict_of("id", spv_str("call_7"), "type", spv_str("function"), "function",
				   function, NULL);
	sp_val *messages = spv_list_of(
		4,
		spv_dict_of("role", spv_str("system"), "content",
			    spv_str("INSTRUCTIONS\n## Rule: RULE\n# Skill: SKILL\n## Retrieved Context\nPASSAGE"),
			    NULL),
		spv_dict_of("role", spv_str("user"), "content", spv_str("QUESTION"), NULL),
		spv_dict_of("role", spv_str("assistant"), "content", spv_str("EARLIER"), "tool_calls",
			    spv_list_of(1, call), NULL),
		spv_dict_of("role", spv_str("tool"), "name", spv_str("read_file"), "tool_call_id",
			    spv_str("call_7"), "content", spv_str("RESULT"), NULL));
	static const char *const parts[] = {
		"INSTRUCTIONS\\n## Rule: RULE\\n# Skill: SKILL\\n## Retrieved Context\\nPASSAGE",
		"QUESTION", "EARLIER", "\"arguments\": {\"path\": \"a.c\"}",
		"\"role\": \"tool\"", "RESULT", "read_file",
	};
	const char *seen;
	RawTurn *turn;
	size_t i;

	configure();
	turn = answered(messages, true, "done");
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);
	SP_EXPECT_STR(turn ? turn->text : NULL, "done");
	SP_EXPECT_STR(turn ? turn->finish_reason : NULL, "stop");
	seen = text_of("prompt.seen");

	for (i = 0; i < SP_ARRAY_LEN(parts); i++) {
		SP_EXPECT(sp_contains(seen, parts[i]));
		SP_EXPECT(!sp_contains(text_of("ssh.args"), parts[i]));
		SP_EXPECT(!sp_contains(text_of("client.args"), parts[i]));
	}

	/* Native template needs the identifier, but it remains on the client. */

	SP_EXPECT(sp_contains(seen, "\"tool_call_id\": \"call_7\""));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), "call_7"));
	expect_clean();
}

/**
 * @brief A call reaches the harness only when it was offered, whole and last.
 */

static void test_tool_calls(void)
{
	static const struct {
		const char *answer;
		const char *error;
	} refused[] = {
		{ CALL("delete_all", "a.c"), "not offered" },
		{ CALL("read_file", "a.c") "\n<tool_response>\ninvented\n</tool_response>",
		  "after a tool call" },
		{ CALL("read_file", "a.c") "\n<tool_call>\n<function=read_file>", "malformed" },
		{ "<tool_call>\n{\"name\": \"read_file\"}\n</tool_call>", "malformed" },
	};
	sp_val *messages = spv_list_of(1, spv_dict_of("role", spv_str("user"), "content",
						      spv_str("question"), NULL));
	Vec *conversation = Vec::create();
	Vec *tools = Vec::create();
	ModelInference *backend;
	ModelTurn *canonical;
	const sp_val *call;
	RawTurn *turn;
	size_t i;

	configure();
	turn = answered(messages, true, "Reading.\n\n" CALL("read_file", "a.c"));
	SP_EXPECT_STR(turn ? turn->error : "pending", NULL);

	if (!turn)
		return;

	SP_EXPECT_STR(turn->text, "Reading.");
	SP_EXPECT_STR(turn->finish_reason, "tool_calls");
	SP_EXPECT_INT(spv_len(turn->calls), 1);
	call = spv_len(turn->calls) ? spv_at(turn->calls, 0) : NULL;
	SP_EXPECT_STR(spv_get_str(call, "name"), "read_file");
	SP_EXPECT_STR(spv_get_str(call, "arguments"), "{\"path\": \"a.c\", \"limit\": 20}");

	for (i = 0; i < SP_ARRAY_LEN(refused); i++) {
		turn = answered(messages, true, refused[i].answer);
		SP_EXPECT(turn && sp_contains(turn->error ? turn->error : "", refused[i].error));
		SP_EXPECT_INT(turn ? (int)spv_len(turn->calls) : -1, 0);
	}

	/* Not offered at all, or cut by a limit: a text, which nothing runs. */

	turn = answered(messages, false, CALL("read_file", "a.c"));
	SP_EXPECT_STR(turn ? turn->text : NULL, CALL("read_file", "a.c"));
	SP_EXPECT_INT(turn ? (int)spv_len(turn->calls) : -1, 0);
	sp_env_set("SNR_TEST_STOP", "max_tokens");
	turn = answered(messages, true, CALL("read_file", "a.c"));
	SP_EXPECT_STR(turn ? turn->finish_reason : NULL, "length");
	SP_EXPECT_INT(turn ? (int)spv_len(turn->calls) : -1, 0);
	sp_env_unset("SNR_TEST_STOP");

	/* The other runtime reads the same call in its own form. */

	put("answer", CALL("read_file", "a.c"), 0600);
	backend = selected();
	conversation->push(ConversationMessage::of("user", NULL, TextBlock::create("question"), NULL));
	/* The schema has names that are also annotation keywords, and guidance
	 * that is meaningful to a model. Compact JSON must preserve every value. */
	sp_val *schema = read_file_schema();
	sp_val *properties = spv_get(schema, "properties");
	spv_set(properties, "description", spv_dict_of("type", spv_str("string"), "description",
						       spv_str("Describe the file"), NULL));
	spv_set(properties, "default", spv_dict_of("type", spv_str("integer"), "default",
						   spv_int(17), NULL));
	spv_set(properties, "title", spv_dict_of("type", spv_str("string"), "examples",
						 spv_list_of(1, spv_str("example title")), NULL));
	spv_set(schema, "additionalProperties", spv_bool(false));
	const char *description = "Read only; do not edit the file";
	sp_val *function = spv_dict_of("name", spv_str("read_file"), "description", spv_str(description),
				       "parameters", schema, NULL);
	sp_val *declaration = spv_dict_of("type", spv_str("function"), "function", function, NULL);
	const char *compact = sp_json_dumps_ex(declaration, SP_JSON_UNICODE | SP_JSON_COMPACT, -1);
	const char *spaced = sp_json_dumps_ex(declaration, SP_JSON_UNICODE, -1);
	SP_EXPECT(strlen(compact) < strlen(spaced));
	tools->push(ToolDefinition::create("read_file", description, schema));
	canonical = backend ? backend->complete("", conversation, tools, true, NULL, NULL) : NULL;
	if (backend)
		backend->close_session();
	SP_EXPECT_INT(canonical ? (int)canonical->stop_reason : -1, STOP_REASON_TOOL_USE);
	SP_EXPECT_INT(canonical ? (int)canonical->tool_calls->len : -1, 1);

	const sp_val *prompt = sp_json_loads(text_of("prompt.seen"));
	const sp_val *native_tools = spv_get(prompt, "tools");
	SP_EXPECT_INT(spv_len(native_tools), 1);
	SP_EXPECT(spv_eq(spv_at(native_tools, 0), declaration));
	SP_EXPECT(!sp_contains(text_of("ssh.args"), description));
	SP_EXPECT(!sp_contains(text_of("client.args"), description));

	if (canonical && canonical->tool_calls->len) {
		const ModelToolCall *read = SP_VEC_AT(ModelToolCall, canonical->tool_calls, 0);

		SP_EXPECT_STR(read->name, "read_file");
		SP_EXPECT_STR(spv_get_str(read->arguments, "path"), "a.c");
	}

	expect_clean();
}

#undef CALL

/**
 * @brief A session's backend refuses what the client cannot be given.
 */

static void test_chat_backend(void)
{
	sp_val *user = spv_dict_of("role", spv_str("user"), "content", spv_str("question"), NULL);
	sp_val *parts = spv_dict_of("role", spv_str("user"), "content", spv_list(), NULL);
	Vec *conversation = Vec::create();
	ModelInference *backend;
	RawTurn *turn;

	configure();
	unlink(in_root("client.args"));
	backend = static_cast<ModelInference *>(selected());
	SP_EXPECT(backend != NULL);

	if (!backend)
		return;

	SP_EXPECT(backend->chat);
	conversation->push(ConversationMessage::of("user", NULL, TextBlock::create("question"), NULL));
	expect_error(backend->complete("\xff", conversation, NULL, false, NULL, NULL), "UTF-8");
	expect_error(backend->complete("system", Vec::create(), NULL, false, NULL, NULL), "end with a user or tool");

	turn = backend->complete_messages(spv_list_of(1, parts), NULL, 7, NULL, NULL, NULL, NULL);
	SP_EXPECT(turn && sp_contains(turn->error ? turn->error : "", "one text in each message"));
	SP_EXPECT(!sp_fs_exists(in_root("client.args")));

	turn = backend->complete_messages(spv_list_of(1, user), NULL, 7, NULL, NULL, NULL, NULL);
	SP_EXPECT_STR(turn ? turn->text : NULL, "mock text");
	SP_EXPECT(has_line("client.args", "--chat"));

	/*
	 * The threshold the coding core settles from: the worker's real cap,
	 * less one SNR_BACKEND_CONTEXT_SHARE-th reserved for the reply. The
	 * core honours it only up to what its own reservation leaves, so a
	 * statement can never widen the guard beyond the derived threshold.
	 */

	SP_EXPECT_INT(spv_as_int(ModelInference::get_attr(backend, "context_compress_at"), -1),
		      backend->context - backend->context / SNR_BACKEND_CONTEXT_SHARE);
	SP_EXPECT_INT(spv_as_int(ModelInference::get_attr(backend, "context_compress_at"), -1), 56);
	backend->close_session();
	expect_clean();
}

/** @brief The candidate stays on the client and never becomes a real request. */
static void test_background_prefill(void)
{
	configure();
	sp_env_set("SPEARKA_SNR_CHECKPOINTS", "1");
	ModelInference *backend = selected();
	SP_EXPECT(backend && backend->prewarm("stable system", NULL));
	if (!backend)
		return;
	SP_EXPECT(backend->session_process != NULL);
	SP_EXPECT_INT(backend->session_request, 0);
	if (backend->session_directory) {
		const char *file = sp_path_join(backend->session_directory, "prewarm", NULL);
		struct stat st = {};
		SP_EXPECT(stat(file, &st) == 0 && (st.st_mode & 0777) == 0600);
		const char *candidate = sp_fs_read_text(file);
		SP_EXPECT(candidate && sp_contains(candidate, "stable system"));
	}
	sp_val *user = spv_dict_of("role", spv_str("user"), "content", spv_str("real question"), NULL);
	RawTurn *turn = backend->complete_messages(spv_list_of(1, user), NULL, 7,
						  NULL, NULL, NULL, NULL);
	SP_EXPECT_STR(turn ? turn->text : NULL, "mock text");
	SP_EXPECT(has_line("client.args", "--prewarm-file"));
	SP_EXPECT(!has_line("ssh.args", "--prewarm-file"));
	SP_EXPECT(sp_contains(text_of("prompt.seen"), "real question"));
	SP_EXPECT(!sp_contains(text_of("prompt.seen"), "Startup prefix candidate"));
	SP_EXPECT_INT(backend->session_request, 1);
	backend->close_session();
	expect_clean();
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
	put("live-client", mock_live_client, 0700);

	for (i = 0; i < SP_ARRAY_LEN(packages); i++)
		put(packages[i], "synthetic", 0600);

	SP_EXPECT_INT(sp_fs_mkdir(in_root("config"), 0700, false, false), 0);
	SP_EXPECT_INT(sp_fs_mkdir(in_root("project"), 0700, false, false), 0);
	sp_env_set("SPEARKA_CONFIG_DIR", in_root("config"));
	sp_env_set("SPEARKA_API_BASE", UNUSED_SERVER);
	sp_env_unset("SPEARKA_CHAT_PROVIDER");
	sp_env_unset("SPEARKA_CHAT_MODEL");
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

	/* First, as it checks that the settings of a session are not even opened. */

	SP_RUN(test_chat_turns);
	SP_RUN(test_chat_runs_nothing);
	SP_RUN(test_chat_failures);
	SP_RUN(test_chat_signals);
	SP_RUN(test_chat_refusals);
	SP_RUN(test_chat_backend);
	SP_RUN(test_background_prefill);
	SP_RUN(test_composed_context);
	SP_RUN(test_tool_calls);
	SP_RUN(test_selection);
	SP_RUN(test_configuration);
	SP_RUN(test_turn);
	SP_RUN(test_backends);
	SP_RUN(test_stop_reasons);
	SP_RUN(test_failures);
	SP_RUN(test_unsupported);
	SP_RUN(test_raw_turn);
	SP_RUN(test_checkpoint_progress);
	SP_RUN(test_command);
	SP_RUN(test_signals);

	/* Last: a session leaves its state, which the other tests expect empty. */

	SP_RUN(test_session);
	sp_err_clear();
	sp_fs_rmtree(root, true);

	return sp_test_report();
}
