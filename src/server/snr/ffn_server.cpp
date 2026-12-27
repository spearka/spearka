/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* GGML shared-expert worker. Standard streams or a loopback socket, never a public port. */

#include <server/snr/gguf_ffn.h>
#include <common/snr/ffn.h>
#include <common/sp_app.h>

#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef SNR_CUDA
#include <ggml-cuda.h>
#endif

#include <arpa/inet.h>
#include <unistd.h>
#include <cmath>
#include <cerrno>

namespace snr::ffn {

/** @brief The supported partitions of the shared-expert graph. */

enum class Part {
	GATE_UP,
	DOWN,
	WHOLE
};

/** @brief GGML tensors and external resources owned by one stack object. */

class FfnGraph
{
	ggml_backend_t backend;
	ggml_context *ctx;
	ggml_backend_buffer_t buffer;
	ggml_cgraph *graph;
	ggml_tensor *input;
	ggml_tensor *first;
	ggml_tensor *second;
	ggml_tensor *matrix[3];
	const Weight *weight[3];
	unsigned count;

	/** @brief Adds one selected quantized matrix to the graph. */

	ggml_tensor *add_weight(const Weight &value);

public:
	/**
	 * @brief Builds a partition into a caller-owned graph.
	 * @return 0, or -1 with pending RuntimeError on allocation failure.
	 */

	static int create(FfnGraph *self, ggml_backend_t backend,
			  const Weights &weights, Part part);

	/** @brief Releases externally allocated GGML buffers and graph metadata. */

	void close(void);

	/**
	 * @brief Executes the graph for one vector.
	 * @return 0, or -1 with pending RuntimeError or ValueError on failure.
	 */

	int compute(const std::vector<float> &values, std::vector<float> *result);
};

/** @brief Adds a matrix; its data is copied only after backend allocation. */

ggml_tensor *FfnGraph::add_weight(const Weight &value)
{
	ggml_tensor *tensor;

	tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, value.input, value.output);
	matrix[count] = tensor;
	weight[count++] = &value;

	return tensor;
}

/** @brief Builds a graph partition. @exception RuntimeError if allocation fails. */

int FfnGraph::create(FfnGraph *self, ggml_backend_t backend, const Weights &weights, Part part)
{
	ggml_init_params params = {};
	ggml_tensor *gate, *up;
	unsigned i;

	self->backend = backend;
	params.mem_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
	params.no_alloc = true;
	self->ctx = ggml_init(params);
	if (!self->ctx)
		return SP_RAISE_INT(&RuntimeError, "GGML graph context allocation failed");

	self->input = ggml_new_tensor_1d(self->ctx, GGML_TYPE_F32,
					 part == Part::DOWN ? inner : hidden);
	if (part == Part::DOWN)
		self->first = ggml_mul_mat(self->ctx, self->add_weight(weights.down), self->input);
	else {
		gate = ggml_mul_mat(self->ctx, self->add_weight(weights.gate), self->input);
		up = ggml_mul_mat(self->ctx, self->add_weight(weights.up), self->input);
		if (part == Part::GATE_UP) {
			self->first = gate;
			self->second = up;
		} else {
			gate = ggml_mul(self->ctx, ggml_silu(self->ctx, gate), up);
			self->first = ggml_mul_mat(self->ctx, self->add_weight(weights.down), gate);
		}
	}

	self->graph = ggml_new_graph(self->ctx);
	ggml_build_forward_expand(self->graph, self->first);
	if (self->second)
		ggml_build_forward_expand(self->graph, self->second);

	self->buffer = ggml_backend_alloc_ctx_tensors(self->ctx, backend);
	if (!self->buffer)
		return SP_RAISE_INT(&RuntimeError, "GGML tensor allocation failed");

	for (i = 0; i < self->count; i++)
		ggml_backend_tensor_set(self->matrix[i], self->weight[i]->bytes.data(), 0,
					 self->weight[i]->bytes.size());

	return 0;
}

/** @brief Releases resources owned by GGML, not the SPEARKA garbage collector. */

void FfnGraph::close(void)
{
	if (buffer)
		ggml_backend_buffer_free(buffer);
	if (ctx)
		ggml_free(ctx);
	buffer = NULL;
	ctx = NULL;
}

/** @brief Executes one graph. @exception ValueError or RuntimeError on failure. */

int FfnGraph::compute(const std::vector<float> &values, std::vector<float> *result)
{
	size_t n, m, i;

	if (values.size() != static_cast<size_t>(input->ne[0]))
		return SP_RAISE_INT(&ValueError, "wrong FFN input shape");

	ggml_backend_tensor_set(input, values.data(), 0, values.size() * sizeof(float));
	if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS)
		return SP_RAISE_INT(&RuntimeError, "FFN graph execution failed");

	n = static_cast<size_t>(first->ne[0]);
	m = second ? static_cast<size_t>(second->ne[0]) : 0;
	result->resize(n + m);
	ggml_backend_tensor_get(first, result->data(), 0, n * sizeof(float));
	if (second)
		ggml_backend_tensor_get(second, result->data() + n, 0, m * sizeof(float));

	for (i = 0; i < result->size(); i++)
		if (!std::isfinite((*result)[i]))
			return SP_RAISE_INT(&RuntimeError, "non-finite FFN output");

	return 0;
}

/**
 * @brief Selects precisely the requested backend; never silently falls back.
 * @return The backend or NULL with pending RuntimeError.
 */

static ggml_backend_t ffn_backend(bool cuda, unsigned device, unsigned threads)
{
	ggml_backend_t backend = NULL;

	if (cuda) {
#ifdef SNR_CUDA
		if (device < static_cast<unsigned>(ggml_backend_cuda_get_device_count()))
			backend = ggml_backend_cuda_init(static_cast<int>(device));
#else
		(void)device;
#endif
	} else {
		backend = ggml_backend_cpu_init();
		if (backend)
			ggml_backend_cpu_set_n_threads(backend, static_cast<int>(threads));
	}
	if (!backend)
		return static_cast<ggml_backend_t>(sp_raise(&RuntimeError,
								   "requested backend unavailable"));

	return backend;
}

/**
 * @brief Serves a persistent QFF1 stream until EOF or the first contract failure.
 * @return 0 on clean EOF, -1 with a pending error otherwise.
 * @exception ValueError if the request is invalid.
 * @exception RuntimeError if the graph fails.
 * @exception OSError if the stream is broken.
 */

static int ffn_serve(int in, int out, FfnGraph *gate, FfnGraph *down,
		     FfnGraph *reference, bool cuda)
{
	Header header;
	uint64_t last = 0;
	uint8_t caps[20];
	int rc;
	FfnGraph *graph;
	std::vector<uint8_t> bytes;
	std::vector<float> values, result;

	for (;;) {
		rc = FfnProtocol::receive(in, &header);
		if (rc <= 0)
			return rc;
		if (header.id <= last)
			return SP_RAISE_INT(&ValueError, "non-monotonic QFF1 sequence");

		last = header.id;
		if (header.op == caps_op && !header.size) {
			FfnProtocol::put32(caps, hidden);
			FfnProtocol::put32(caps + 4, inner);
			FfnProtocol::put32(caps + 8, cuda ? 2 : 1);
			FfnProtocol::put32(caps + 12, graph_id);
			FfnProtocol::put32(caps + 16, reference ? 1 : 0);
			if (FfnProtocol::send(out, header.op | response_bit, last,
					      caps, sizeof(caps)) < 0)
				return -1;

			continue;
		}
		graph = NULL;
		if (header.op == gate_up_op && header.size == hidden * sizeof(float))
			graph = gate;
		if (header.op == down_op && header.size == inner * sizeof(float))
			graph = down;
		if (header.op == reference_op && header.size == hidden * sizeof(float) && reference)
			graph = reference;
		if (!graph)
			return SP_RAISE_INT(&ValueError, "unsupported QFF1 opcode or shape");

		bytes.resize(header.size);
		if (FfnProtocol::read_body(in, bytes.data(), bytes.size()) < 0 ||
		    FfnProtocol::decode(bytes, &values) < 0 ||
		    graph->compute(values, &result) < 0 ||
		    FfnProtocol::encode(result, &bytes) < 0 ||
		    FfnProtocol::send(out, header.op | response_bit, last,
					      bytes.data(), bytes.size()) < 0)
			return -1;
	}
}

/**
 * @brief Serves loopback for local integration tests or an operator's SSH forward.
 * @return -1 if the listener fails; each rejected connection is closed.
 * @exception OSError on listener failure.
 */

static int ffn_listen(unsigned port, FfnGraph *gate, FfnGraph *down, FfnGraph *ref, bool cuda)
{
	int listener, fd, one = 1;
	struct sockaddr_in addr = {};

	listener = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
	if (listener < 0)
		return SP_RAISE_INT(&OSError, "socket failed");

	addr.sin_family = AF_INET;
	addr.sin_port = htons(static_cast<uint16_t>(port));
	addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	if (setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) ||
	    bind(listener, reinterpret_cast<const sockaddr *>(&addr), sizeof(addr)) ||
	    listen(listener, 8)) {
		close(listener);
		return SP_RAISE_INT(&OSError, "loopback bind/listen failed");
	}

	fprintf(stderr, "QFF1 listening=127.0.0.1:%u\n", port);
	for (;;) {
		fd = accept4(listener, NULL, NULL, SOCK_CLOEXEC);
		if (fd < 0 && errno == EINTR)
			continue;
		if (fd < 0) {
			close(listener);
			return SP_RAISE_INT(&OSError, "accept failed");
		}
		if (ffn_serve(fd, fd, gate, down, ref, cuda) < 0) {
			fprintf(stderr, "QFF1 connection rejected or interrupted\n");
			sp_err_clear();
		}
		close(fd);
	}
}

/** @brief Validates a synthetic split against a monolithic GGML CPU graph. */

static int ffn_self_test(FfnGraph *gate, FfnGraph *down, FfnGraph *ref, bool cuda, unsigned seed)
{
	std::vector<float> input, paired, activation, output, expected;
	Error error;

	FfnProtocol::sample(seed, &input);
	if (gate->compute(input, &paired) < 0 || FfnProtocol::activate(paired, &activation) < 0 ||
	    down->compute(activation, &output) < 0 || ref->compute(input, &expected) < 0 ||
	    FfnProtocol::compare(output, expected, &error) < 0)
		return -1;

	printf("max_abs=%.9g reference_peak=%.9g rms=%.9g\n", error.max_abs, error.peak, error.rms);
	if (error.max_abs > (cuda ? 0.002 + 0.05 * error.peak : 0.0001 + 0.002 * error.peak))
		return SP_RAISE_INT(&RuntimeError, "split vs CPU reference tolerance exceeded");

	return 0;
}

/** @brief Parsed worker options. */

struct Options {
	unsigned port = 39128;
	unsigned threads = 2;
	unsigned device = 0;
	unsigned seed = 1;
	bool cuda = false;
	bool verify = false;
	bool stdio = false;
	bool self_test = false;
	std::vector<std::string> paths;
};

/** @brief Parses worker arguments. @exception ValueError on invalid options. */

static int ffn_options(int argc, char **argv, Options *opts)
{
	const char *key, *value;
	int i;

	for (i = 1; i < argc; i++) {
		key = argv[i];
		if (!strcmp(key, "--verify")) {
			opts->verify = true;
			continue;
		}
		if (!strcmp(key, "--stdio")) {
			opts->stdio = true;
			continue;
		}
		if (++i >= argc)
			return SP_RAISE_INT(&ValueError, "missing option value");

		value = argv[i];
		if (!strcmp(key, "--shard"))
			opts->paths.emplace_back(value);
		else if (!strcmp(key, "--backend") &&
			 (!strcmp(value, "cpu") || !strcmp(value, "cuda")))
			opts->cuda = !strcmp(value, "cuda");
		else if (!strcmp(key, "--mode") && !strcmp(value, "self-test"))
			opts->self_test = true;
		else if (!strcmp(key, "--mode") && !strcmp(value, "serve"))
			opts->self_test = false;
		else if (!strcmp(key, "--port")) {
			if (FfnProtocol::number(value, 1024, 65535, &opts->port) < 0)
				return -1;
		} else if (!strcmp(key, "--threads")) {
			if (FfnProtocol::number(value, 1, 32, &opts->threads) < 0)
				return -1;
		} else if (!strcmp(key, "--device")) {
			if (FfnProtocol::number(value, 0, 63, &opts->device) < 0)
				return -1;
		} else if (!strcmp(key, "--seed")) {
			if (FfnProtocol::number(value, 1, 10000, &opts->seed) < 0)
				return -1;
		} else
			return SP_RAISE_INT(&ValueError, "unknown or invalid FFN option");
	}
	if (opts->stdio && opts->self_test)
		return SP_RAISE_INT(&ValueError, "self-test cannot share the binary stream");

	return 0;
}

/** @brief Owns both backend lifetimes for the complete stream. */

static int ffn_run(const Options &opts)
{
	Weights weights;
	ggml_backend_t backend = NULL, cpu = NULL;
	FfnGraph gate = {}, down = {}, reference = {};
	FfnGraph *ref = NULL;
	int rc = -1;

	if (GgufFfn::load(opts.paths, &weights) < 0)
		return -1;

	backend = ffn_backend(opts.cuda, opts.device, opts.threads);
	if (!backend)
		return -1;

	if (FfnGraph::create(&gate, backend, weights, Part::GATE_UP) < 0 ||
	    FfnGraph::create(&down, backend, weights, Part::DOWN) < 0)
		goto done;

	if (opts.verify || opts.self_test) {
		cpu = ffn_backend(false, 0, opts.threads);
		if (!cpu || FfnGraph::create(&reference, cpu, weights, Part::WHOLE) < 0)
			goto done;
		ref = &reference;
	}
	if (opts.self_test)
		rc = ffn_self_test(&gate, &down, ref, opts.cuda, opts.seed);
	else if (opts.stdio)
		rc = ffn_serve(STDIN_FILENO, STDOUT_FILENO, &gate, &down, ref, opts.cuda);
	else
		rc = ffn_listen(opts.port, &gate, &down, ref, opts.cuda);

done:
	reference.close();
	down.close();
	gate.close();
	if (cpu)
		ggml_backend_free(cpu);
	ggml_backend_free(backend);

	return rc;
}

}

/** @brief Runs the shared-expert server. */

SP_PROGRAM int main(int argc, char **argv)
{
	snr::ffn::Options opts;

	sp_init();
	if (argc == 2 && !strcmp(argv[1], "--help")) {
		printf("snr-ffn-server --shard FILE ... [--backend cpu|cuda] "
		       "[--stdio|--port PORT] [--verify] [--mode serve|self-test]\n");
		return 0;
	}

	if (snr::ffn::ffn_options(argc, argv, &opts) < 0 || snr::ffn::ffn_run(opts) < 0) {
		fprintf(stderr, "SNR: %s\n", sp_err_format());
		return 1;
	}

	return 0;
}
