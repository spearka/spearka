/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Native model inference: runs split generation through the SSH
 * transport, and reads its text from a private file.
 */

#include <client/models/model_backend.h>

#include <cerrno>
#include <cmath>
#include <fcntl.h>
#include <signal.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <common/sp_app.h>
#include <common/sp_fs.h>
#include <common/sp_proc.h>
#include <common/sp_re.h>
#include <common/sp_time.h>

#include <client/models/snr_tools.h>

#define MIN_BLOCKS 2
#define MAX_BLOCKS 40
#define MAX_SHARDS 32
#define MAX_MEMORY_MIB 16777216
#define MAX_DEVICE 63
#define MAX_HEAD_MEMORY_MIB 1048576
#define MAX_TIMEOUT 86400
#define DEFAULT_TIMEOUT "3600"

/*
 * How often a running call looks at its stop function and its deadline, and
 * how long its processes have to end after SIGTERM, in seconds.
 */

#define POLL_SECONDS 0.2
#define GRACE_SECONDS 5.0

/* Longest excerpt of the programs' error output in a message, in characters. */

#define MAX_REASON 300

#define HOST_PATTERN "[A-Za-z0-9_][A-Za-z0-9_.-]*@[A-Za-z0-9][A-Za-z0-9.-]*"
#define REPORT_PATTERN                                                        \
	"SNR generation prompt_tokens=([0-9]+) generated_tokens=([0-9]+) "    \
	"stop=(eog|max_tokens|context) positions=[0-9]+ .*"

/** What one run of the transport gave. */

struct snr_result {
	const char *text;
	const char *stop;   /**< "eog", "max_tokens" or "context". */
	int64_t prompt_tokens;
	int64_t generated_tokens;
	const char *error;  /**< Why there is no text, or NULL. */
};

/** What one call asks for, besides the configuration. */

struct snr_request {
	const char *prompt;
	int64_t max_new_tokens;
	model_backend_token_fn on_token;
	void *on_token_ctx;
	model_backend_stop_fn stop;
	void *stop_ctx;
};

/**
 * @brief Reads a mandatory setting.
 *
 * @param name   Name of the variable.
 * @param value  Receives its value, without surrounding blanks.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError when it is not set.
 */

static int required(const char *name, const char **value)
{
	*value = sp_strip(sp_env_get(name, ""));

	if (sp_empty(*value))
		return SP_RAISE_INT(&ModelBackendConfigurationError,
				    "SNR needs %s", name);

	return 0;
}

/**
 * @brief Checks that a setting is an integer within bounds.
 *
 * @param name   Name of the variable, for the message.
 * @param text   Its value.
 * @param min    Smallest accepted value.
 * @param max    Largest accepted value.
 * @param value  Receives the number.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError when it is not.
 */

static int bounded(const char *name, const char *text, int64_t min, int64_t max, int64_t *value)
{
	if (!sp_parse_int(text, value) || *value < min || *value > max)
		return SP_RAISE_INT(&ModelBackendConfigurationError, "%s must be %lld to %lld", name,
				    (long long)min, (long long)max);

	return 0;
}

/**
 * @brief Reads a mandatory integer setting.
 *
 * @param name   Name of the variable.
 * @param min    Smallest accepted value.
 * @param max    Largest accepted value.
 * @param value  Receives the number.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError when it is missing or out of bounds.
 */

static int required_number(const char *name, int64_t min, int64_t max, int64_t *value)
{
	const char *text;

	if (required(name, &text) < 0)
		return -1;

	return bounded(name, text, min, max, value);
}

/**
 * @brief Adds an option and the local file it names to the command.
 *
 * An absolute path cannot be taken for an option, and does not depend on the
 * directory the session was started in.
 *
 * @param command  The command to extend.
 * @param option   The option.
 * @param path     The file.
 * @param name     Name of the setting it comes from, for the message.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError when it is not an absolute path to a file.
 */

static int add_file(Strv *command, const char *option, const char *path, const char *name)
{
	if (!sp_path_isabs(path) || !sp_fs_is_file(path))
		return SP_RAISE_INT(&ModelBackendConfigurationError,
				    "%s must give the absolute path of a file: %s", name, path);

	command->push(option);
	command->push(path);

	return 0;
}

/**
 * @brief Adds an option and the local file a mandatory setting names.
 *
 * @param command  The command to extend.
 * @param option   The option.
 * @param name     Name of the variable.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError as required() and add_file().
 */

static int add_file_setting(Strv *command, const char *option, const char *name)
{
	const char *path;

	if (required(name, &path) < 0)
		return -1;

	return add_file(command, option, path, name);
}

/**
 * @brief Reads an optional backend setting.
 *
 * @param name     Name of the variable.
 * @param backend  Receives "cpu", the default, or "cuda".
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError on another value.
 */

static int backend_setting(const char *name, const char **backend)
{
	*backend = sp_strip(sp_env_get(name, ""));

	if (sp_empty(*backend))
		*backend = "cpu";

	if (!sp_streq(*backend, "cpu") && !sp_streq(*backend, "cuda"))
		return SP_RAISE_INT(&ModelBackendConfigurationError, "%s must be cpu or cuda", name);

	return 0;
}

/**
 * @brief Adds an option and the number of an optional setting that only cuda has.
 *
 * @param command  The command to extend; unchanged when the setting is not set.
 * @param option   The option.
 * @param name     Name of the variable.
 * @param backend  The backend the setting belongs to.
 * @param min      Smallest accepted value.
 * @param max      Largest accepted value.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError when it is out of bounds, or set for the CPU.
 */

static int add_cuda_number(Strv *command, const char *option, const char *name, const char *backend,
			   int64_t min, int64_t max)
{
	const char *text = sp_strip(sp_env_get(name, ""));
	int64_t value;

	if (sp_empty(text))
		return 0;

	if (!sp_streq(backend, "cuda"))
		return SP_RAISE_INT(&ModelBackendConfigurationError, "%s needs the cuda backend", name);

	if (bounded(name, text, min, max, &value) < 0)
		return -1;

	command->push(option);
	command->push(sp_fmt("%lld", (long long)value));

	return 0;
}

/**
 * @brief Adds the remote side: the host, the worker, its shards and its limits.
 *
 * @param command  The command to extend.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError on a missing or invalid setting.
 */

static int add_remote(Strv *command)
{
	const char *host;
	const char *worker;
	const char *list;
	const char *backend;
	int64_t memory, threads;
	const char *thread_setting = sp_strip(sp_env_get("SPEARKA_SNR_WORKER_THREADS", ""));
	Strv *shards;
	size_t i;

	if (required("SPEARKA_SNR_HOST", &host) < 0 ||
	    required("SPEARKA_SNR_WORKER", &worker) < 0 ||
	    required("SPEARKA_SNR_SHARDS", &list) < 0 ||
	    required_number("SPEARKA_SNR_MEMORY_LIMIT", 1, MAX_MEMORY_MIB, &memory) < 0 ||
	    backend_setting("SPEARKA_SNR_BACKEND", &backend) < 0)
		return -1;

	if (!Re::fullmatch_p(HOST_PATTERN, 0, host))
		return SP_RAISE_INT(&ModelBackendConfigurationError,
				    "SPEARKA_SNR_HOST must be USER@HOST");

	if (!sp_path_isabs(worker))
		return SP_RAISE_INT(&ModelBackendConfigurationError,
				    "SPEARKA_SNR_WORKER must be an absolute remote path");

	command->extend(Strv::of("--host", host, "--worker", worker, "--backend", backend,
				 "--memory-limit", sp_fmt("%lld", (long long)memory), NULL));

	if (add_cuda_number(command, "--device", "SPEARKA_SNR_DEVICE", backend, 0, MAX_DEVICE) < 0)
		return -1;

	if (!sp_empty(thread_setting)) {
		if (!sp_streq(backend, "cpu"))
			return SP_RAISE_INT(&ModelBackendConfigurationError,
					    "SPEARKA_SNR_WORKER_THREADS needs a CPU worker");
		if (bounded("SPEARKA_SNR_WORKER_THREADS", thread_setting, 1, 8, &threads) < 0)
			return -1;
		command->extend(Strv::of("--worker-threads", sp_fmt("%lld", (long long)threads), NULL));
	}

	shards = sp_split(list, ":");

	if (shards->len > MAX_SHARDS)
		return SP_RAISE_INT(&ModelBackendConfigurationError,
				    "SPEARKA_SNR_SHARDS holds at most %d paths", MAX_SHARDS);

	for (i = 0; i < shards->len; i++) {
		if (!sp_path_isabs(shards->items[i]))
			return SP_RAISE_INT(&ModelBackendConfigurationError,
					    "SPEARKA_SNR_SHARDS must list absolute remote paths, "
					    "separated by ':'");

		command->push("--shard");
		command->push(shards->items[i]);
	}

	return 0;
}

/**
 * @brief Adds the local side: the client program, its weight packages and where its head runs.
 *
 * @param command  The command to extend.
 * @return 0, or -1 with a pending error.
 * @exception ModelBackendConfigurationError on a missing or invalid setting.
 */

static int add_local(Strv *command)
{
	const char *directory;
	const char *head;
	int64_t blocks;
	int64_t i;

	if (add_file_setting(command, "--client", "SPEARKA_SNR_CLIENT") < 0 ||
	    add_file_setting(command, "--client-package", "SPEARKA_SNR_CLIENT_PACKAGE") < 0 ||
	    add_file_setting(command, "--head-package", "SPEARKA_SNR_HEAD_PACKAGE") < 0 ||
	    add_file_setting(command, "--ple-package", "SPEARKA_SNR_PLE_PACKAGE") < 0 ||
	    required("SPEARKA_SNR_HC_DIR", &directory) < 0 ||
	    required_number("SPEARKA_SNR_BLOCKS", MIN_BLOCKS, MAX_BLOCKS, &blocks) < 0 ||
	    backend_setting("SPEARKA_SNR_HEAD_BACKEND", &head) < 0)
		return -1;

	command->push("--head-backend");
	command->push(head);

	if (add_cuda_number(command, "--head-device", "SPEARKA_SNR_HEAD_DEVICE", head, 0,
			    MAX_DEVICE) < 0 ||
	    add_cuda_number(command, "--head-memory-limit", "SPEARKA_SNR_HEAD_MEMORY_LIMIT", head, 1,
			    MAX_HEAD_MEMORY_MIB) < 0)
		return -1;

	for (i = 0; i < blocks; i++) {
		const char *path = sp_path_join(directory, sp_fmt("%lld.gguf", (long long)i), NULL);

		if (add_file(command, "--hc-package", path, "SPEARKA_SNR_HC_DIR") < 0)
			return -1;
	}

	return 0;
}

/** @brief Selects the bounded CPU prefill protocol only on explicit request. */

static int add_prefill(Strv *command)
{
	const char *setting = sp_strip(sp_env_get("SPEARKA_SNR_PREFILL_BATCH", ""));
	const char *backend;
	int64_t number;

	if (sp_empty(setting))
		return 0;
	if (bounded("SPEARKA_SNR_PREFILL_BATCH", setting, 2, 8, &number) < 0 ||
	    backend_setting("SPEARKA_SNR_BACKEND", &backend) < 0)
		return -1;
	if (!sp_streq(backend, "cpu"))
		return SP_RAISE_INT(&ModelBackendConfigurationError,
				    "SPEARKA_SNR_PREFILL_BATCH currently needs a CPU worker");
	command->extend(Strv::of("--prefill-batch", sp_fmt("%lld", (long long)number), NULL));

	return 0;
}

int snr_backend_context_from_env(int64_t *context)
{
	const char *batch = sp_strip(sp_env_get("SPEARKA_SNR_PREFILL_BATCH", ""));
	int64_t number;

	if (!sp_empty(batch) && bounded("SPEARKA_SNR_PREFILL_BATCH", batch, 2, 8, &number) < 0)
		return -1;

	return required_number("SPEARKA_SNR_CONTEXT", 1, sp_empty(batch) ? SNR_BACKEND_MAX_CONTEXT :
			       SNR_BACKEND_MAX_BATCH_CONTEXT, context);
}

/** @brief Adds the explicitly selected local sampling parameters. */

static int add_sampling(Strv *command)
{
	const char *sampling;
	const char *temperature;
	const char *seed = sp_strip(sp_env_get("SPEARKA_SNR_SEED", ""));
	double value;
	int64_t number;

	if (required("SPEARKA_SNR_SAMPLING", &sampling) < 0)
		return -1;
	if (!sp_streq(sampling, "greedy") && !sp_streq(sampling, "harness"))
		return SP_RAISE_INT(&ModelBackendConfigurationError,
				    "SPEARKA_SNR_SAMPLING must be greedy or harness");

	command->extend(Strv::of("--mode", "generate", "--sampling", sampling, NULL));
	if (sp_streq(sampling, "greedy")) {
		if (!sp_empty(seed))
			return SP_RAISE_INT(&ModelBackendConfigurationError,
					    "SPEARKA_SNR_SEED needs harness sampling");
		return 0;
	}

	temperature = sp_strip(sp_env_get("SPEARKA_TEMP", "0.25"));
	if (!sp_parse_float(temperature, &value) || !std::isfinite(value) || value < 0.0 || value > 2.0)
		return SP_RAISE_INT(&ModelBackendConfigurationError, "SPEARKA_TEMP must be 0 to 2");
	command->extend(Strv::of("--temperature", temperature, NULL));

	if (!sp_empty(seed)) {
		if (bounded("SPEARKA_SNR_SEED", seed, 0, UINT32_MAX, &number) < 0)
			return -1;
		command->extend(Strv::of("--seed", sp_fmt("%lld", (long long)number), NULL));
	}

	return 0;
}

ModelBackend *ModelBackend::create()
{
	ModelBackend *backend = new ModelBackend();
	const char *python = sp_fs_which("python3", NULL);
	const char *transport;
	int64_t seconds;

	if (sp_empty(python))
		return static_cast<ModelBackend *>(sp_raise(&ModelBackendConfigurationError,
							  "SNR needs python3"));

	transport = sp_strip(sp_env_get("SPEARKA_SNR_TRANSPORT", ""));

	if (sp_empty(transport))
		transport = sp_path_join(sp_app_root(), "src/client/snr/snr_ssh.py", NULL);

	/* -I: neither the environment nor the current directory adds a module. */

	backend->command = Strv::of(python, NULL);

	if (add_file(backend->command, "-I", transport, "SPEARKA_SNR_TRANSPORT") < 0 ||
	    add_sampling(backend->command) < 0)
		return NULL;

	if (add_remote(backend->command) < 0 || add_local(backend->command) < 0 ||
	    add_prefill(backend->command) < 0 ||
	    snr_backend_context_from_env(&backend->context) < 0 ||
	    required_number("SPEARKA_SNR_MAX_NEW_TOKENS", 1, SNR_BACKEND_MAX_CONTEXT,
			    &backend->max_new_tokens) < 0 ||
	    bounded("SPEARKA_SNR_TIMEOUT",
		    sp_strip(sp_env_get("SPEARKA_SNR_TIMEOUT", DEFAULT_TIMEOUT)), 1, MAX_TIMEOUT,
		    &seconds) < 0)
		return NULL;

	backend->command->extend(Strv::of("--context",
					  sp_fmt("%lld", (long long)backend->context), NULL));
	backend->timeout = (double)seconds;

	return backend;
}

/**
 * @brief Ends the transport, its client and its ssh, and reaps the transport.
 *
 * The three share one process group and one error pipe, whose end tells that
 * all of them are gone. The remote worker ends with its SSH session. A pending
 * error is kept.
 *
 * @param proc  The transport.
 */

static void end_processes(Popen *proc)
{
	struct sp_err_state *saved = sp_err_fetch();
	struct sp_proc_result *result;

	proc->killpg(SIGTERM);
	sp_err_clear();
	result = Popen::communicate(proc, NULL, 0, GRACE_SECONDS);
	sp_err_clear();

	if (!result || result->timed_out) {
		proc->killpg(SIGKILL);
		sp_err_clear();
		Popen::communicate(proc, NULL, 0, GRACE_SECONDS);
		sp_err_clear();
	}

	sp_err_restore(saved);
}

/**
 * @brief Chooses the line that explains a failure.
 *
 * The first message of the client or the worker is the cause: the other side
 * then only reports a closed connection. These programs never quote the text
 * of the prompt in a message.
 *
 * @param lines  Lines of the error output.
 * @return The line, shortened; "no message" when there is none.
 */

static const char *failure_reason(const Strv *lines)
{
	const char *reason = "no message";
	size_t i;

	for (i = 0; i < lines->len; i++) {
		const char *line = sp_strip(lines->items[i]);

		if (sp_startswith(line, "SNR: "))
			return sp_slice(line, 0, MAX_REASON);

		if (!sp_empty(line))
			reason = line;
	}

	return sp_slice(reason, 0, MAX_REASON);
}

/**
 * @brief Reads the counts and the stop reason of the client's report.
 *
 * @param lines   Lines of the error output.
 * @param result  Receives the fields.
 * @return false when there is not exactly one report.
 */

static bool parse_report(const Strv *lines, struct snr_result *result)
{
	size_t found = 0;
	size_t i;

	for (i = 0; i < lines->len; i++) {
		Match *match = Re::fullmatch_p(REPORT_PATTERN, 0, lines->items[i]);

		if (!match)
			continue;

		found++;
		result->stop = Match::group(match, 3);

		if (!sp_parse_int(Match::group(match, 1), &result->prompt_tokens) ||
		    !sp_parse_int(Match::group(match, 2), &result->generated_tokens))
			return false;
	}

	return found == 1;
}

/**
 * @brief Reads the generated text.
 *
 * The generation may stop inside a character: the incomplete one is replaced.
 *
 * @param path    The output file.
 * @param result  Receives the text, or the error.
 * @return 0, or -1 with a pending error.
 * @exception OSError when the file cannot be read.
 */

static int read_text(const char *path, struct snr_result *result)
{
	struct sp_bytes *bytes = sp_fs_read_bytes(path);

	if (!bytes)
		return -1;

	if (memchr(bytes->data, 0, bytes->len)) {
		result->error = "SNR generated a NUL character, which a turn cannot hold";

		return 0;
	}

	result->text = sp_utf8_replace((const char *)bytes->data, bytes->len);

	return 0;
}

/** @brief Separate private counts for completed input positions and selected tokens. */

struct snr_progress {
	const char *prefill;
	const char *generated;
	int64_t prefill_count;
	int64_t generated_count;
};

/**
 * @brief Delivers the new liveness ticks of the local generation.
 * @param path     Private progress file; NULL when no callback was requested.
 * @param request  The call, including the callback.
 * @param limit    Maximum count for this file.
 * @param count    Number of ticks already delivered.
 * @param ended    Whether the client has successfully exited.
 * @return 0, or -1 with a pending error.
 */

static int read_progress(const char *path, const struct snr_request *request,
			 int64_t limit, int64_t *count, bool ended)
{
	struct stat st;

	if (!path)
		return 0;
	if (lstat(path, &st) < 0) {
		if (errno == ENOENT && !ended)
			return 0;
		sp_raise_errno(errno, path);
		return -1;
	}
	if (!S_ISREG(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0777) != 0600 ||
	    st.st_size < *count || st.st_size > limit)
		return SP_RAISE_INT(&ValueError, "invalid local SNR progress");

	while (*count < st.st_size) {
		++*count;
		request->on_token(request->on_token_ctx);
		SP_PROPAGATE(-1);
	}

	return 0;
}

/**
 * @brief Runs the transport to its end, unless it is stopped before.
 *
 * @param argv     The command.
 * @param timeout  Seconds allowed.
 * @param request  The call, for its stop function.
 * @param progress Separate local progress files and their delivered counts.
 * @param context  Upper bound on completed input positions.
 * @param result   Receives the error when the call did not succeed.
 * @return The lines of the error output; NULL with result->error set or with a
 *         pending error.
 * @exception KeyboardInterrupt when interrupted.
 */

static const Strv *run_transport(const Strv *argv, double timeout,
				 const struct snr_request *request, struct snr_progress *progress,
				 int64_t context, struct snr_result *result)
{
	struct sp_proc_opts opts = { 0 };
	struct sp_proc_result *done;
	const Strv *lines;
	double deadline;
	Popen *proc;

	opts.stdin_mode = SP_PROC_DEVNULL;
	opts.stdout_mode = SP_PROC_DEVNULL;
	opts.stderr_mode = SP_PROC_PIPE;
	opts.start_new_session = true;
	/* A detached transport must still end if its owning harness disappears. */
	Strv *owned = argv->copy();
	owned->extend(Strv::of("--parent-pid", sp_fmt("%lld", (long long)getpid()), NULL));
	proc = Popen::create(owned, &opts);

	if (!proc) {
		if (sp_err_is(&OSError)) {
			result->error = sp_fmt("the SNR transport did not start: %s", sp_err_msg());
			sp_err_clear();
		}

		return NULL;
	}

	deadline = sp_time_monotonic() + timeout;

	for (;;) {
		done = Popen::communicate(proc, NULL, 0, POLL_SECONDS);

		if (!done) {
			end_processes(proc);

			return NULL;
		}

		if ((done->timed_out || !done->returncode) &&
		    (read_progress(progress->prefill, request, context, &progress->prefill_count,
				   !done->timed_out) < 0 ||
		     read_progress(progress->generated, request, request->max_new_tokens,
				   &progress->generated_count, !done->timed_out) < 0)) {
			end_processes(proc);
			return NULL;
		}

		if (!done->timed_out)
			break;

		if (request->stop && request->stop(request->stop_ctx)) {
			end_processes(proc);
			result->error = MODEL_BACKEND_CANCELLED_WHILE_STREAMING;

			return NULL;
		}

		if (sp_time_monotonic() >= deadline) {
			end_processes(proc);
			result->error = sp_fmt("SNR did not finish within %.0f s "
					       "(SPEARKA_SNR_TIMEOUT)", timeout);

			return NULL;
		}
	}

	lines = sp_splitlines(sp_utf8_replace(done->err, done->err_len), false);

	if (done->returncode) {
		result->error = sp_fmt("SNR failed with status %d: %s", done->returncode,
				       failure_reason(lines));

		return NULL;
	}

	return lines;
}

/**
 * @brief Runs one generation with its files in a private directory.
 *
 * @param backend    The backend.
 * @param directory  The directory, of mode 0700.
 * @param request    The call.
 * @param result     Receives the text, or the error.
 * @return 0, or -1 with a pending error.
 * @exception KeyboardInterrupt, OSError.
 */

static int generate_in(const ModelBackend *backend, const char *directory,
		       const struct snr_request *request, struct snr_result *result)
{
	const char *prompt_path = sp_path_join(directory, "prompt", NULL);
	const char *text_path = sp_path_join(directory, "text", NULL);
	struct snr_progress progress = {};
	Strv *argv = backend->command->copy();
	const Strv *lines;

	if (request->on_token) {
		progress.prefill = sp_path_join(directory, "prefill-progress", NULL);
		progress.generated = sp_path_join(directory, "progress", NULL);
	}

	if (sp_fs_write_file(prompt_path, request->prompt, strlen(request->prompt),
			     O_WRONLY | O_CREAT | O_EXCL, 0600) < 0)
		return -1;

	argv->extend(Strv::of("--max-new-tokens", sp_fmt("%lld", (long long)request->max_new_tokens),
			      "--prompt-file", prompt_path, "--output-text", text_path, NULL));

	if (backend->chat)
		argv->push("--chat");

	if (progress.generated)
		argv->extend(Strv::of("--progress-file", progress.generated,
				      "--prefill-progress-file", progress.prefill, NULL));

	lines = run_transport(argv, backend->timeout, request, &progress, backend->context, result);

	if (!lines)
		return result->error ? 0 : -1;

	if (!parse_report(lines, result)) {
		result->error = "SNR ended without a valid report";

		return 0;
	}

	if (progress.generated && (progress.generated_count != result->generated_tokens ||
				   progress.prefill_count != result->prompt_tokens)) {
		result->error = "SNR progress does not match its final report";
		return 0;
	}

	return read_text(text_path, result);
}

/**
 * @brief Runs one generation, and removes its files whatever happens.
 *
 * @param backend  The backend.
 * @param request  The call.
 * @param result   Receives the text, or the error.
 * @return 0, or -1 with a pending error.
 * @exception KeyboardInterrupt, OSError, and what on_token raises.
 */

static int generate(const ModelBackend *backend, const struct snr_request *request,
		    struct snr_result *result)
{
	size_t size = strlen(request->prompt);
	struct sp_err_state *saved;
	const char *directory;
	int status;

	if (!size || size > SNR_BACKEND_MAX_PROMPT || !sp_utf8_valid(request->prompt, size)) {
		result->error = sp_fmt("an SNR prompt is 1 to %d bytes of UTF-8",
				       SNR_BACKEND_MAX_PROMPT);

		return 0;
	}

	directory = sp_fs_mkdtemp("spearka-snr-", NULL, NULL);

	if (!directory)
		return -1;

	status = generate_in(backend, directory, request, result);
	saved = sp_err_fetch();
	sp_fs_rmtree(directory, true);
	sp_err_clear();

	if (sp_fs_exists(directory))
		sp_eprint("SNR: could not remove the private files in %s", directory);

	sp_err_restore(saved);

	return status;
}

const char *ModelBackend::discover_model_name()
{
	if (!command)
		return NULL;
	return SNR_BACKEND_PROVIDER;
}

/**
 * @brief Writes a conversation as the local client reads it.
 *
 * The client applies the chat template; the messages stay separate until then,
 * so that no text can pass for the start of another message.
 *
 * @param messages  List of OpenAI-format message dicts.
 * @param tools     List of the OpenAI tool declarations offered; may be NULL.
 * @param prompt    Receives the JSON text.
 * @return NULL, or why the backend cannot answer this conversation.
 */

static const char *serialize_chat(const sp_val *messages, const sp_val *tools, const char **prompt)
{
	sp_val *list = NULL;
	const char *error;
	size_t count;
	size_t i;

	error = snr_tools_lower(messages, tools, &list);

	if (error)
		return error;

	count = spv_len(list);

	for (i = 0; i < count; i++) {
		const char *text = spv_get_str(spv_at(list, (int64_t)i), "content");

		if (!sp_utf8_valid(text, strlen(text)))
			return "an SNR chat takes UTF-8 text only";
	}

	if (!count || !sp_streq(spv_get_str(spv_at(list, -1), "role"), "user"))
		return "an SNR chat must end with a user message";

	*prompt = sp_json_dumps_ex(spv_dict_of("version", spv_int(1), "messages", list, NULL),
				   SP_JSON_UNICODE, -1);

	if (!*prompt) {
		sp_err_clear();

		return "the SNR conversation cannot be written as JSON";
	}

	if (strlen(*prompt) > SNR_BACKEND_MAX_PROMPT)
		return sp_fmt("the conversation is too long: %zu bytes, SNR accepts %d",
			      strlen(*prompt), SNR_BACKEND_MAX_PROMPT);

	return NULL;
}

/**
 * @brief Gives lossless OpenAI declarations of canonical tools.
 *
 * Descriptions and schema annotations guide the model. In particular, a
 * property can itself be named "description", "title" or "default".
 * Compact the JSON representation when rendering, never the schema.
 *
 * @param tools  Vector of ToolDefinition *.
 * @return The list.
 */

static sp_val *tool_declarations(const Vec *tools)
{
	sp_val *list = spv_list();
	size_t i;

	for (i = 0; i < tools->len; i++) {
		const ToolDefinition *tool = SP_VEC_AT(ToolDefinition, tools, i);
		sp_val *function = spv_dict_of("name", spv_str(tool->name), "description",
					       spv_str(sp_or(tool->description, "")), NULL);

		if (tool->input_schema)
			spv_set(function, "parameters", spv_copy(tool->input_schema));
		spv_append(list, spv_dict_of("type", spv_str("function"), "function", function, NULL));
	}
	return list;
}

/**
 * @brief Adds a canonical message in the OpenAI format.
 *
 * @param messages  Receives one message, and one more for each tool result.
 * @param message   The message.
 */

static void add_message(sp_val *messages, const ConversationMessage *message)
{
	Buf *text = Buf::create();
	sp_val *calls = spv_list();
	sp_val *item;
	size_t i;

	for (i = 0; i < message->content->len; i++) {
		const ContentBlock *block = SP_VEC_AT(ContentBlock, message->content, i);

		if (block->kind == CONTENT_BLOCK_TEXT) {
			text->add(static_cast<const TextBlock *>(block)->text);
		} else if (block->kind == CONTENT_BLOCK_TOOL_USE) {
			const ToolUseBlock *call = static_cast<const ToolUseBlock *>(block);

			spv_append(calls, spv_dict_of(
				"function", spv_dict_of("name", spv_str(call->name), "arguments",
							spv_str(sp_json_dumps(call->arguments)), NULL),
				NULL));
		} else {
			const ToolResultBlock *result = static_cast<const ToolResultBlock *>(block);

			spv_append(messages, spv_dict_of("role", spv_str("tool"), "content",
							 spv_str(sp_or(result->content, "")), NULL));
		}
	}

	item = spv_dict_of("role", spv_str(message->role), "content", spv_str(text->str()), NULL);

	if (spv_len(calls))
		spv_set(item, "tool_calls", calls);

	spv_append(messages, item);
}

/**
 * @brief Finds the prompt of a canonical conversation, for a chat.
 *
 * @param system        The system text; empty for none.
 * @param conversation  Vector of ConversationMessage *.
 * @param tools         List of the OpenAI tool declarations offered; may be NULL.
 * @param prompt        Receives the text.
 * @return NULL, or why the backend cannot answer this conversation.
 */

static const char *chat_prompt(const char *system, const Vec *conversation, const sp_val *tools,
			       const char **prompt)
{
	sp_val *messages = spv_list();
	size_t i;

	if (!sp_empty(system))
		spv_append(messages, spv_dict_of("role", spv_str("system"), "content", spv_str(system),
						 NULL));

	for (i = 0; conversation && i < conversation->len; i++)
		add_message(messages, SP_VEC_AT(ConversationMessage, conversation, i));

	return serialize_chat(messages, tools, prompt);
}

/**
 * @brief Reads the tool calls of an answer, when there may be some.
 *
 * @param tools   List of the tool declarations offered; NULL or empty for none.
 * @param result  The run; its text loses the calls, its error is set when they
 *                are refused.
 * @return The calls, a list.
 */

static sp_val *answer_calls(const sp_val *tools, struct snr_result *result)
{
	sp_val *calls = spv_list();

	/* Without tools on offer, or cut by a limit, a written call is only text. */

	if (spv_len(tools) && sp_streq(result->stop, "eog"))
		result->error = snr_tools_parse(result->text, tools, &result->text, &calls);

	return calls;
}

/**
 * @brief Finds the prompt of a canonical conversation.
 *
 * @param system        The system text.
 * @param conversation  Vector of ConversationMessage *.
 * @param offered       Whether tools are offered.
 * @param prompt        Receives the text.
 * @return NULL, or why the backend cannot answer this conversation.
 */

static const char *conversation_prompt(const char *system, const Vec *conversation, bool offered,
				       const char **prompt)
{
	const ConversationMessage *message;
	const ContentBlock *block;

	if (offered)
		return "a raw SNR prompt takes no tools";

	if (!sp_empty(system))
		return "SNR applies no chat template: it takes no system text";

	if (!conversation || conversation->len != 1)
		return "SNR applies no chat template: it takes one message, without a history";

	message = SP_VEC_AT(ConversationMessage, conversation, 0);

	if (!sp_streq(message->role, "user") || message->content->len != 1)
		return "SNR takes one user message with one text";

	block = SP_VEC_AT(ContentBlock, message->content, 0);

	if (block->kind != CONTENT_BLOCK_TEXT)
		return "SNR takes one user message with one text";

	*prompt = static_cast<const TextBlock *>(block)->text;

	return NULL;
}

ModelTurn *ModelBackend::complete(const char *system, const Vec *conversation, const Vec *tools,
				bool use_tools, model_backend_token_fn on_token, void *on_token_ctx)
{
	struct snr_request request = { 0 };
	struct snr_result result = { 0 };
	bool offered = use_tools && tools && tools->len;
	sp_val *declared = offered ? tool_declarations(tools) : NULL;
	Vec *calls = Vec::create();
	const sp_val *call;
	sp_val *found;

	result.error = this->chat ?
			       chat_prompt(system, conversation, declared, &request.prompt) :
			       conversation_prompt(system, conversation, offered, &request.prompt);

	if (!result.error) {
		request.max_new_tokens = this->max_new_tokens;
		request.on_token = on_token;
		request.on_token_ctx = on_token_ctx;

		if (generate(this, &request, &result) < 0)
			return NULL;
	}

	found = result.error ? spv_list() : answer_calls(declared, &result);

	if (result.error)
		return ModelTurn::create(NULL, NULL, STOP_REASON_ERROR, NULL, result.error);

	SPV_LIST_FOREACH(found, call)
		calls->push(ModelToolCall::create(spv_get_str(call, "id"), spv_get_str(call, "name"),
						  sp_json_loads(spv_get_str(call, "arguments"))));

	return ModelTurn::create(result.text, calls,
				 calls->len ? STOP_REASON_TOOL_USE :
				 sp_streq(result.stop, "eog") ? STOP_REASON_END_TURN :
								STOP_REASON_MAX_TOKENS,
				 spv_dict_of("input_tokens", spv_int(result.prompt_tokens),
					     "output_tokens", spv_int(result.generated_tokens), NULL),
				 NULL);
}

/**
 * @brief Finds the prompt of an OpenAI-format history.
 *
 * @param messages  List of message dicts.
 * @param tools     List of tool declarations.
 * @param prompt    Receives the text.
 * @return NULL, or why the backend cannot answer this history.
 */

static const char *messages_prompt(const sp_val *messages, const sp_val *tools, const char **prompt)
{
	const sp_val *message;
	const sp_val *content;

	if (tools && spv_len(tools))
		return "a raw SNR prompt takes no tools";

	if (!messages || !spv_is_list(messages) || spv_len(messages) != 1)
		return "SNR applies no chat template: it takes one message, without a history";

	message = spv_at(messages, 0);
	content = spv_get(message, "content");

	if (!sp_streq(spv_str_or(spv_get(message, "role"), ""), "user") || !content ||
	    !spv_is_str(content))
		return "SNR takes one user message with one text";

	*prompt = spv_as_str(content);

	return NULL;
}

RawTurn *ModelBackend::complete_messages(const sp_val *messages, const sp_val *tools,
				       int64_t max_tokens, model_backend_token_fn on_token,
				       void *on_token_ctx, model_backend_stop_fn stop,
				       void *stop_ctx)
{
	if (!command)
		return static_cast<RawTurn *>(sp_raise(&AttributeError, "model inference is not configured"));
	struct snr_request request = { 0 };
	struct snr_result result = { 0 };
	sp_val *calls;

	if (!this->chat)
		result.error = messages_prompt(messages, tools, &request.prompt);
	else
		result.error = serialize_chat(messages, tools, &request.prompt);

	if (!result.error && max_tokens < 1)
		result.error = "the reply cap must be positive";

	if (!result.error) {
		request.max_new_tokens = max_tokens < this->max_new_tokens ? max_tokens :
									     this->max_new_tokens;
		request.on_token = on_token;
		request.on_token_ctx = on_token_ctx;
		request.stop = stop;
		request.stop_ctx = stop_ctx;

		if (generate(this, &request, &result) < 0)
			return NULL;
	}

	calls = result.error ? spv_list() : answer_calls(tools, &result);

	if (result.error)
		return RawTurn::create(NULL, NULL, NULL, NULL, NULL, result.error, NULL);

	return RawTurn::create(result.text, calls,
			       spv_len(calls) ? "tool_calls" :
			       sp_streq(result.stop, "eog") ? "stop" : "length",
			       NULL,
			       spv_dict_of("prompt_tokens", spv_int(result.prompt_tokens),
					   "completion_tokens", spv_int(result.generated_tokens),
					   NULL),
			       NULL, NULL);
}

sp_val *ModelBackend::attr(const char *name)
{
	if (!command)
		return NULL;
	if (sp_streq(name, "model"))
		return spv_str(SNR_BACKEND_PROVIDER);

	if (sp_streq(name, "max_tokens"))
		return spv_int(this->max_new_tokens);

	if (sp_streq(name, "streams_cancellably"))
		return spv_bool(true);

	/*
	 * The coding core asks for a summary once a prompt passes half of
	 * what the output reservation leaves; against this worker's small
	 * real cap and the core's large reservation that half is a negative
	 * number, and every turn would stop before its first reply. The
	 * threshold stated here reserves one SNR_BACKEND_CONTEXT_SHARE-th of
	 * the worker's context for the reply, so a prompt that fits is
	 * answered, its tool calls included, and the guard still fires once
	 * the context really fills up.
	 */

	if (sp_streq(name, "context_compress_at"))
		return spv_int(this->context - this->context / SNR_BACKEND_CONTEXT_SHARE);

	return NULL;
}

const char *ModelBackend::kind() const
{
	if (!command)
		return NULL;
	return "snr";
}
