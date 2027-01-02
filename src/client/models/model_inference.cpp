/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/*
 * Native model inference: runs split generation through the SSH
 * transport, and reads its text from a private file.
 */

#include <client/models/model_inference.h>

#include <arpa/inet.h>
#include <cerrno>
#include <cstdio>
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
	int64_t reused;
	int64_t evaluated;
	double prefill_ms;
	double decode_ms;
	const char *error;  /**< Why there is no text, or NULL. */
};

/** What one call asks for, besides the configuration. */

struct snr_request {
	const char *prompt;
	int64_t max_new_tokens;
	model_inference_token_fn on_token;
	void *on_token_ctx;
	model_inference_stop_fn stop;
	void *stop_ctx;
};

/**
 * @brief Reads a mandatory setting.
 *
 * @param name   Name of the variable.
 * @param value  Receives its value, without surrounding blanks.
 * @return 0, or -1 with a pending error.
 * @exception ModelInferenceConfigurationError when it is not set.
 */

static int required(const char *name, const char **value)
{
	*value = sp_strip(sp_env_get(name, ""));

	if (sp_empty(*value))
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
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
 * @exception ModelInferenceConfigurationError when it is not.
 */

static int bounded(const char *name, const char *text, int64_t min, int64_t max, int64_t *value)
{
	if (!sp_parse_int(text, value) || *value < min || *value > max)
		return SP_RAISE_INT(&ModelInferenceConfigurationError, "%s must be %lld to %lld", name,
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
 * @exception ModelInferenceConfigurationError when it is missing or out of bounds.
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
 * @exception ModelInferenceConfigurationError when it is not an absolute path to a file.
 */

static int add_file(Strv *command, const char *option, const char *path, const char *name)
{
	if (!sp_path_isabs(path) || !sp_fs_is_file(path))
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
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
 * @exception ModelInferenceConfigurationError as required() and add_file().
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
 * @param backend  Receives "cpu", the default, "cuda" or "auto".
 * @return 0, or -1 with a pending error.
 * @exception ModelInferenceConfigurationError on another value.
 */

static int backend_setting(const char *name, const char **backend)
{
	*backend = sp_strip(sp_env_get(name, ""));

	if (sp_empty(*backend))
		*backend = "cpu";

	if (!sp_streq(*backend, "cpu") && !sp_streq(*backend, "cuda") && !sp_streq(*backend, "auto"))
		return SP_RAISE_INT(&ModelInferenceConfigurationError, "%s must be cpu, cuda or auto", name);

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
 * @exception ModelInferenceConfigurationError when it is out of bounds, or set for the CPU.
 */

static int add_cuda_number(Strv *command, const char *option, const char *name, const char *backend,
			   int64_t min, int64_t max)
{
	const char *text = sp_strip(sp_env_get(name, ""));
	int64_t value;

	if (sp_empty(text))
		return 0;

	if (sp_streq(backend, "cpu"))
		return SP_RAISE_INT(&ModelInferenceConfigurationError, "%s needs the cuda or auto backend", name);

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
 * @exception ModelInferenceConfigurationError on a missing or invalid setting.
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
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
				    "SPEARKA_SNR_HOST must be USER@HOST");

	if (!sp_path_isabs(worker))
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
				    "SPEARKA_SNR_WORKER must be an absolute remote path");

	command->extend(Strv::of("--host", host, "--worker", worker, "--backend", backend,
				 "--memory-limit", sp_fmt("%lld", (long long)memory), NULL));

	if (add_cuda_number(command, "--device", "SPEARKA_SNR_DEVICE", backend, 0, MAX_DEVICE) < 0)
		return -1;

	if (!sp_empty(thread_setting)) {
		if (sp_streq(backend, "cuda"))
			return SP_RAISE_INT(&ModelInferenceConfigurationError,
					    "SPEARKA_SNR_WORKER_THREADS needs a CPU or auto worker");
		if (bounded("SPEARKA_SNR_WORKER_THREADS", thread_setting, 1, 8, &threads) < 0)
			return -1;
		command->extend(Strv::of("--worker-threads", sp_fmt("%lld", (long long)threads), NULL));
	}

	shards = sp_split(list, ":");

	if (shards->len > MAX_SHARDS)
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
				    "SPEARKA_SNR_SHARDS holds at most %d paths", MAX_SHARDS);

	for (i = 0; i < shards->len; i++) {
		if (!sp_path_isabs(shards->items[i]))
			return SP_RAISE_INT(&ModelInferenceConfigurationError,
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
 * @exception ModelInferenceConfigurationError on a missing or invalid setting.
 */

static int add_local(Strv *command)
{
	const char *directory;
	const char *head;
	const char *hc_cuda = sp_strip(sp_env_get("SPEARKA_SNR_HC_CUDA", "0"));
	const char *remote_hc = sp_strip(sp_env_get("SPEARKA_SNR_REMOTE_HC_DIR", ""));
	const char *local_block = sp_strip(sp_env_get("SPEARKA_SNR_LOCAL_BLOCK", ""));
	const char *vectorized = sp_strip(sp_env_get("SPEARKA_SNR_VECTORIZED_PREFILL", "0"));
	const char *speculative = sp_strip(sp_env_get("SPEARKA_SNR_SPECULATIVE", "0"));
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

	if (!sp_empty(remote_hc)) {
		if (*remote_hc != '/' || blocks != MAX_BLOCKS ||
		    !sp_streq(sp_env_get("SPEARKA_SNR_CHECKPOINTS", ""), "1"))
			return SP_RAISE_INT(&ModelInferenceConfigurationError,
				"SPEARKA_SNR_REMOTE_HC_DIR needs an absolute remote path, 40 blocks and checkpoints");
		command->extend(Strv::of("--remote-hc-dir", remote_hc, NULL));
	}
	if (!sp_empty(local_block)) {
		if (sp_empty(remote_hc))
			return SP_RAISE_INT(&ModelInferenceConfigurationError, "SPEARKA_SNR_LOCAL_BLOCK requires grouped SNR");
		if (add_file(command, "--local-block", local_block, "SPEARKA_SNR_LOCAL_BLOCK") < 0)
			return -1;
	}
	if (!sp_streq(speculative, "0")) {
		if (!sp_streq(speculative, "1") || sp_empty(local_block) || !sp_streq(vectorized, "0"))
			return SP_RAISE_INT(&ModelInferenceConfigurationError,
				"SPEARKA_SNR_SPECULATIVE=1 requires local block 0 and scalar prefill");
		command->push("--speculative");
	}
	if (!sp_streq(vectorized, "0")) {
		if (!sp_streq(vectorized, "1") || sp_empty(remote_hc))
			return SP_RAISE_INT(&ModelInferenceConfigurationError, "vectorized prefill requires grouped SNR and 0 or 1");
		command->push("--vectorized-prefill");
	}
	command->push("--head-backend");
	command->push(head);

	if (add_cuda_number(command, "--head-device", "SPEARKA_SNR_HEAD_DEVICE", head, 0,
			    MAX_DEVICE) < 0 ||
	    add_cuda_number(command, "--head-memory-limit", "SPEARKA_SNR_HEAD_MEMORY_LIMIT", head, 1,
			    MAX_HEAD_MEMORY_MIB) < 0)
		return -1;

	if (!sp_empty(hc_cuda) && !sp_streq(hc_cuda, "0") && !sp_streq(hc_cuda, "1"))
		return SP_RAISE_INT(&ModelInferenceConfigurationError, "SPEARKA_SNR_HC_CUDA must be 0 or 1");
	if (sp_streq(hc_cuda, "1")) {
		if (sp_streq(head, "cpu"))
			return SP_RAISE_INT(&ModelInferenceConfigurationError, "SPEARKA_SNR_HC_CUDA=1 needs SPEARKA_SNR_HEAD_BACKEND=cuda or auto");
		command->push("--hc-cuda");
	}

	for (i = 0; i < blocks; i++) {
		const char *path = sp_path_join(directory, sp_fmt("%lld.gguf", (long long)i), NULL);

		if (add_file(command, "--hc-package", path, "SPEARKA_SNR_HC_DIR") < 0)
			return -1;
	}

	return 0;
}

/** @brief Bound the batch according to the negotiated split and prefill mode. */
static int64_t prefill_batch_limit()
{
	if (!sp_streq(sp_env_get("SPEARKA_SNR_CHECKPOINTS", ""), "1"))
		return 8;
	if (sp_streq(sp_env_get("SPEARKA_SNR_VECTORIZED_PREFILL", ""), "1") &&
	    !sp_empty(sp_env_get("SPEARKA_SNR_LOCAL_BLOCK", "")))
		return 512;
	return 128;
}

/** @brief Selects bounded batched prefill only on explicit request. */

static int add_prefill(Strv *command)
{
	const char *setting = sp_strip(sp_env_get("SPEARKA_SNR_PREFILL_BATCH", ""));
	const char *backend;
	int64_t number;

	if (sp_empty(setting))
		return 0;
	if (bounded("SPEARKA_SNR_PREFILL_BATCH", setting, 2, prefill_batch_limit(), &number) < 0 ||
	    backend_setting("SPEARKA_SNR_BACKEND", &backend) < 0)
		return -1;
	if (sp_streq(backend, "cuda") && !sp_streq(sp_env_get("SPEARKA_SNR_CHECKPOINTS", ""), "1"))
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
				    "SPEARKA_SNR_PREFILL_BATCH on CUDA needs SPEARKA_SNR_CHECKPOINTS=1");
	command->extend(Strv::of("--prefill-batch", sp_fmt("%lld", (long long)number), NULL));

	return 0;
}

int snr_backend_context_from_env(int64_t *context)
{
	const char *batch = sp_strip(sp_env_get("SPEARKA_SNR_PREFILL_BATCH", ""));
	int64_t number;

	if (!sp_empty(batch) && bounded("SPEARKA_SNR_PREFILL_BATCH", batch, 2, prefill_batch_limit(), &number) < 0)
		return -1;

	const int64_t limit = sp_empty(batch) ? SNR_BACKEND_MAX_CONTEXT :
		(sp_streq(sp_env_get("SPEARKA_SNR_CHECKPOINTS", ""), "1") ?
		 SNR_BACKEND_MAX_PERSISTENT_CONTEXT : SNR_BACKEND_MAX_BATCH_CONTEXT);
	return required_number("SPEARKA_SNR_CONTEXT", 1, limit, context);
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
		return SP_RAISE_INT(&ModelInferenceConfigurationError,
				    "SPEARKA_SNR_SAMPLING must be greedy or harness");

	command->extend(Strv::of("--mode", "generate", "--sampling", sampling, NULL));
	if (sp_streq(sampling, "greedy")) {
		if (!sp_empty(seed))
			return SP_RAISE_INT(&ModelInferenceConfigurationError,
					    "SPEARKA_SNR_SEED needs harness sampling");
		return 0;
	}

	temperature = sp_strip(sp_env_get("SPEARKA_TEMP", "0.25"));
	if (!sp_parse_float(temperature, &value) || !std::isfinite(value) || value < 0.0 || value > 2.0)
		return SP_RAISE_INT(&ModelInferenceConfigurationError, "SPEARKA_TEMP must be 0 to 2");
	command->extend(Strv::of("--temperature", temperature, NULL));

	if (!sp_empty(seed)) {
		if (bounded("SPEARKA_SNR_SEED", seed, 0, UINT32_MAX, &number) < 0)
			return -1;
		command->extend(Strv::of("--seed", sp_fmt("%lld", (long long)number), NULL));
	}

	return 0;
}

static void session_finalize(void *obj, void *)
{
	static_cast<ModelInference *>(obj)->close_session();
}

ModelInference *ModelInference::create()
{
	ModelInference *backend = new ModelInference();
	const char *python = sp_fs_which("python3", NULL);
	const char *transport;
	int64_t seconds;

	if (sp_empty(python))
		return static_cast<ModelInference *>(sp_raise(&ModelInferenceConfigurationError,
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

	const char *checkpoints = sp_env_get("SPEARKA_SNR_CHECKPOINTS", "");
	if (!sp_empty(checkpoints) && !sp_streq(checkpoints, "0")) {
		if (!sp_streq(checkpoints, "1"))
			return static_cast<ModelInference*>(sp_raise(&ModelInferenceConfigurationError,
				"SPEARKA_SNR_CHECKPOINTS must be 0 or 1"));
		backend->command->push("--checkpoints");
	}

	backend->command->extend(Strv::of("--context",
					  sp_fmt("%lld", (long long)backend->context), NULL));
	backend->timeout = (double)seconds;
	sp_set_finalizer(backend, session_finalize, NULL);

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

/** @brief Close and invalidate the session without losing a pending error. */
void ModelInference::close_session()
{
	struct sp_err_state *saved = sp_err_fetch();

	if (session_process) {
		end_processes(session_process);
		Popen::close(session_process);
		session_process = nullptr;
	}
	if (session_directory) {
		sp_fs_rmtree(session_directory, true);
		sp_err_clear();
		session_directory = nullptr;
	}
	session_request = 0;
	session_progress = 0;
	session_prewarm = false;
	sp_err_restore(saved);
}

/** @brief Launch a single private SNR session for the lifetime of this component. */
static int start_session(ModelInference *model, const char *candidate = NULL)
{
	struct sp_proc_opts opts = {};
	Strv *argv = model->command->copy();
	int fd, flags;
	const char *log;

	model->session_directory = sp_fs_mkdtemp("spearka-snr-session-", NULL, NULL);
	if (!model->session_directory)
		return -1;
	log = sp_path_join(model->session_directory, "transport.log", NULL);
	fd = open(log, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
	if (fd < 0) {
		sp_raise_errno(errno, log);
		return -1;
	}

	opts.stdin_mode = SP_PROC_PIPE;
	opts.stdout_mode = SP_PROC_DEVNULL;
	opts.stderr_mode = SP_PROC_FD;
	opts.stderr_fd = fd;
	opts.start_new_session = true;
	argv->extend(Strv::of("--max-new-tokens", sp_fmt("%lld", (long long)model->max_new_tokens),
			      "--session", sp_path_join(model->session_directory, "requests", NULL),
			      "--session-requests", "-",
			      "--progress-file", sp_path_join(model->session_directory, "progress", NULL),
			      "--parent-pid", sp_fmt("%lld", (long long)getpid()), NULL));
	if (model->chat)
		argv->push("--chat");
	if (candidate) {
		const char *file = sp_path_join(model->session_directory, "prewarm", NULL);
		if (sp_fs_write_file(file, candidate, strlen(candidate),
				     O_WRONLY | O_CREAT | O_EXCL, 0600) < 0) {
			close(fd);
			return -1;
		}
		argv->extend(Strv::of("--prewarm-file", file, NULL));
	}
	model->session_chat = model->chat;
	model->session_prewarm = candidate != NULL;
	model->session_process = Popen::create(argv, &opts);
	close(fd);
	if (!model->session_process)
		return -1;

	fd = model->session_process->stdin_fd;
	flags = fcntl(fd, F_GETFL);
	if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) {
		sp_raise_errno(errno, "SNR session control");
		return -1;
	}
	return 0;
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
		if (request->on_token) {
			request->on_token(request->on_token_ctx);
			SP_PROPAGATE(-1);
		}
	}

	return 0;
}

/** @brief Preserve cancellation and the configured deadline while writing the request. */
static bool request_stopped(const ModelInference *model, const struct snr_request *request,
			    double deadline, struct snr_result *result)
{
	if (request->stop && request->stop(request->stop_ctx)) {
		result->error = MODEL_BACKEND_CANCELLED_WHILE_STREAMING;
		return true;
	}
	if (sp_time_monotonic() >= deadline) {
		result->error = sp_fmt("SNR did not finish within %.0f s (SPEARKA_SNR_TIMEOUT)",
				       model->timeout);
		return true;
	}
	return false;
}

/** @brief Write a live request frame in the separate nonblocking control pipe. */
static int send_bytes(ModelInference *model, const char *data, size_t size,
		      const struct snr_request *request, double deadline, struct snr_result *result)
{
	while (size) {
		if (request_stopped(model, request, deadline, result))
			return 0;
		ssize_t n = write(model->session_process->stdin_fd, data, size);
		if (n > 0) {
			data += n;
			size -= n;
		} else if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
			result->error = sp_fmt("SNR session control write failed: %s", strerror(errno));
			return 0;
		} else if (sp_time_sleep(POLL_SECONDS) < 0) {
			return -1;
		}
	}
	return 0;
}

/** @brief Parse the exact measurements published before completion. */
static bool session_report(const char *path, ModelInference *model, const struct snr_request *request,
			   struct snr_result *result)
{
	const char *line = sp_fs_read_text(path);
	long long prompt, generated, reused, evaluated;
	char stop[16];
	int used = 0;
	if (!line)
		return false;
	if (sscanf(line, "%lld %lld %lld %lld %lf %lf %15s %n", &prompt, &generated,
		   &reused, &evaluated, &result->prefill_ms, &result->decode_ms, stop, &used) != 7 ||
	    line[used] || prompt < 1 || prompt > model->context || generated < 1 ||
	    generated > request->max_new_tokens || reused < 0 || reused >= prompt ||
	    evaluated < prompt || evaluated > model->context || evaluated > prompt + generated ||
	    !std::isfinite(result->prefill_ms) || !std::isfinite(result->decode_ms) ||
	    result->prefill_ms < 0 || result->decode_ms < 0 ||
	    (!sp_streq(stop,"eog") && !sp_streq(stop,"max_tokens") && !sp_streq(stop,"context")))
		return false;
	result->prompt_tokens = prompt;
	result->generated_tokens = generated;
	result->reused = reused;
	result->evaluated = evaluated;
	result->stop = sp_strdup(stop);

	return true;
}

/** @brief One live request, 1 only for a typed prefix divergence. */
static int generate_in(ModelInference *model, const struct snr_request *request,
		       struct snr_result *result)
{
	const double deadline = sp_time_monotonic() + model->timeout;
	uint32_t frame[] = { htonl((uint32_t)strlen(request->prompt)),
			    htonl((uint32_t)request->max_new_tokens) };
	if (request_stopped(model, request, deadline, result))
		return 0;
	if (model->session_process && (model->session_chat != model->chat ||
				       Popen::poll(model->session_process)))
		model->close_session();
	SP_PROPAGATE(-1);
	if (!model->session_process && start_session(model) < 0)
		return -1;

	const int64_t baseline = model->session_progress;
	if (baseline > INT64_MAX - model->context)
		return SP_RAISE_INT(&ValueError, "SNR session progress overflow");
	const char *requests = sp_path_join(model->session_directory, "requests", NULL);
	const char *name = sp_fmt("request-%u", ++model->session_request);
	const char *dir = sp_path_join(requests, name, NULL);
	const char *marker = sp_path_join(dir, ".complete", NULL);
	const char *reset = sp_path_join(requests, sp_fmt("%s.reset", name), NULL);
	const char *progress = sp_path_join(model->session_directory, "progress", NULL);
	/* The directory is private and ready before the transport starts. Older
	 * clients ignore this optional marker and still read the same frame. */
	if (AuxiliaryInference::depth &&
	    sp_fs_write_file(sp_path_join(model->session_directory, sp_fmt("%s.aux", name), NULL),
			     "", 0, O_WRONLY | O_CREAT | O_EXCL, 0600) < 0)
		return -1;
	if (send_bytes(model, reinterpret_cast<const char *>(frame), sizeof(frame),
		       request, deadline, result) < 0)
		return -1;
	if (result->error) {
		if (model->session_prewarm && sp_startswith(result->error, "SNR session control write failed")) {
			result->error = NULL;
			return 1;
		}
		return 0;
	}
	if (send_bytes(model, request->prompt, strlen(request->prompt), request, deadline, result) < 0)
		return -1;
	if (result->error) {
		if (model->session_prewarm && sp_startswith(result->error, "SNR session control write failed")) {
			result->error = NULL;
			return 1;
		}
		return 0;
	}

	for (;;) {
		if (request_stopped(model, request, deadline, result))
			return 0;
		if (sp_fs_exists(reset))
			return 1;
		const bool complete = sp_fs_exists(marker);
		if (read_progress(progress, request, baseline + model->context, &model->session_progress,
				   complete) < 0)
			return -1;
		if (complete)
			break;
		if (Popen::poll(model->session_process)) {
			if (sp_fs_exists(reset) ||
			    (model->session_prewarm && model->session_progress == baseline))
				return 1;
			int status = model->session_process->get_returncode();
			const char *log = sp_fs_read_text(sp_path_join(model->session_directory,
								      "transport.log", NULL));
			const char *detail = NULL;
			if (log) {
				Strv *lines = sp_split(log, "\n");
				for (size_t i = 0; lines && i < lines->len; i++) {
					if (sp_startswith(lines->items[i], "SNR:")) {
						detail = lines->items[i];
						break;
					}
				}
			}
			sp_err_clear();
			result->error = sp_fmt("SNR session ended without a valid report (status %d)%s%s",
					       status, detail ? ": " : "", detail ? detail : "");
			return 0;
		}
		SP_PROPAGATE(-1);
		if (sp_time_sleep(POLL_SECONDS) < 0)
			return -1;
	}
	if (!session_report(sp_path_join(dir, "report", NULL), model, request, result)) {
		SP_PROPAGATE(-1);
		result->error = "SNR session published an invalid report";
		return 0;
	}
	if (model->session_progress - baseline != result->evaluated - result->reused) {
		result->error = "SNR session progress does not match newly evaluated positions";
		return 0;
	}
	model->session_prewarm = false;
	if (read_text(sp_path_join(dir, "text", NULL), result) < 0)
		return -1;
	return sp_fs_rmtree(dir, false);
}

/** @brief Keep the native worker; restart cold only on proven prefix divergence. */
static int generate(ModelInference *model, const struct snr_request *request,
		    struct snr_result *result)
{
	const size_t size = strlen(request->prompt);
	if (!size || size > SNR_BACKEND_MAX_PROMPT || !sp_utf8_valid(request->prompt, size)) {
		result->error = sp_fmt("an SNR prompt is 1 to %d bytes of UTF-8", SNR_BACKEND_MAX_PROMPT);
		return 0;
	}
	int status = generate_in(model, request, result);
	if (status == 1) {
		model->close_session();
		status = generate_in(model, request, result);
		if (status == 1) {
			result->error = "SNR session rejected a fresh prefix";
			status = 0;
		}
	}
	if (status < 0 || result->error)
		model->close_session();

	return status;
}

const char *ModelInference::discover_model_name()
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

	error = snr_tools_prepare(messages, &list);

	if (error)
		return error;

	count = spv_len(list);

	for (i = 0; i < count; i++) {
		const char *text = spv_get_str(spv_at(list, (int64_t)i), "content");

		if (!sp_utf8_valid(text, strlen(text)))
			return "an SNR chat takes UTF-8 text only";
	}

	const char *last = count ? spv_get_str(spv_at(list, -1), "role") : "";
	if (!sp_streq(last, "user") && !sp_streq(last, "tool"))
		return "an SNR chat must end with a user or tool message";

	*prompt = sp_json_dumps_ex(spv_dict_of("version", spv_int(2), "messages", list,
					     "tools", tools ? spv_copy(tools) : spv_list(), NULL),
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

/** @brief Best-effort, local-only prefill; normal inference remains authoritative. */
bool ModelInference::prewarm(const char *system, const Vec *tools)
{
	if (!chat || !command || !command->contains("--checkpoints") || session_process)
		return false;
	const char *candidates[2] = {};
	sp_val *declared = tools ? tool_declarations(tools) : NULL;
	for (unsigned i = 0; i < 2; i++) {
		sp_val *messages = spv_list();
		spv_append(messages, spv_dict_of("role", spv_str("system"), "content",
				spv_str(sp_cat(system, i ? "\n\n0" : "\n\nX", NULL)), NULL));
		spv_append(messages, spv_dict_of("role", spv_str("user"), "content",
				spv_str("Startup prefix candidate"), NULL));
		if (serialize_chat(messages, declared, &candidates[i])) {
			sp_err_clear();
			return false;
		}
	}
	if (start_session(this, sp_cat(candidates[0], "\n", candidates[1], NULL)) < 0) {
		sp_err_clear();
		close_session();
		return false;
	}
	return true;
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
	bool results = false;
	size_t i;

	for (i = 0; i < message->content->len; i++) {
		const ContentBlock *block = SP_VEC_AT(ContentBlock, message->content, i);

		if (block->kind == CONTENT_BLOCK_TEXT) {
			text->add(static_cast<const TextBlock *>(block)->text);
		} else if (block->kind == CONTENT_BLOCK_TOOL_USE) {
			const ToolUseBlock *call = static_cast<const ToolUseBlock *>(block);

			spv_append(calls, spv_dict_of(
				"id", spv_str(call->id), "type", spv_str("function"),
				"function", spv_dict_of("name", spv_str(call->name), "arguments",
							spv_str(sp_json_dumps(call->arguments)), NULL),
				NULL));
		} else {
			const ToolResultBlock *result = static_cast<const ToolResultBlock *>(block);

			spv_append(messages, spv_dict_of("role", spv_str("tool"),
							 "tool_call_id", spv_str(result->tool_call_id),
							 "content", spv_str(sp_or(result->content, "")), NULL));
			results = true;
		}
	}

	if (results && !text->len)
		return;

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

ModelTurn *ModelInference::complete(const char *system, const Vec *conversation, const Vec *tools,
				bool use_tools, model_inference_token_fn on_token, void *on_token_ctx)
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
		if (AuxiliaryInference::reply_cap > 0)
			request.max_new_tokens = std::min(request.max_new_tokens,
							  AuxiliaryInference::reply_cap);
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

RawTurn *ModelInference::complete_messages(const sp_val *messages, const sp_val *tools,
				       int64_t max_tokens, model_inference_token_fn on_token,
				       void *on_token_ctx, model_inference_stop_fn stop,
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
			       NULL, spv_dict_of("prompt_tokens", spv_int(result.prompt_tokens),
						 "cached_prompt_tokens", spv_int(result.reused),
						 "prefill_tokens", spv_int(result.prompt_tokens - result.reused),
						 "prefill_ms", spv_float(result.prefill_ms),
						 "generation_ms", spv_float(result.decode_ms),
						 "generated_tokens", spv_int(result.generated_tokens), NULL));
}

sp_val *ModelInference::attr(const char *name)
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

const char *ModelInference::kind() const
{
	if (!command)
		return NULL;
	return "snr";
}
