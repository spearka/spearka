/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 REDS Institute (HEIG-VD), Author: daniel.rossier@heig-vd.ch */
/* Synthetic SNR proof of concept: loopback worker for a fixed linear graph. */

#include <common/snr/wire.hpp>

#include <ggml.h>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef SNR_CUDA
#include <ggml-cuda.h>
#endif
#include <iostream>
#include <memory>

namespace {

/** @brief Releases the backend after its tensors and context have been released. */

struct BackendDeleter
{
	/** @brief Frees a non-null backend. */

	void operator()(ggml_backend_t p) const
	{
		if (p)
			ggml_backend_free(p);
	}
};

/** @brief Releases the GGML graph context. */

struct ContextDeleter
{
	/** @brief Frees a non-null context. */

	void operator()(ggml_context *p) const
	{
		if (p)
			ggml_free(p);
	}
};

/** @brief Releases the tensor storage owned by the backend. */

struct BufferDeleter
{
	/** @brief Frees a non-null buffer. */

	void operator()(ggml_backend_buffer_t p) const
	{
		if (p)
			ggml_backend_buffer_free(p);
	}
};

/** @brief One fixed synthetic matrix and its reusable GGML graph. */

class Engine
{
	std::unique_ptr<ggml_backend, BackendDeleter> backend_;
	std::unique_ptr<ggml_context, ContextDeleter> ctx_;
	std::unique_ptr<ggml_backend_buffer, BufferDeleter> buffer_;
	ggml_tensor *input_{};
	ggml_tensor *output_{};
	ggml_cgraph *graph_{};
	uint32_t backend_code_{};

public:
	/**
	 * @brief Creates the fixed graph on the explicitly requested backend.
	 *
	 * @param cuda     Selects CUDA instead of CPU, with no fallback.
	 * @param device   CUDA device number.
	 * @param threads  Number of CPU threads.
	 * @exception std::runtime_error if the backend or its storage is unavailable.
	 */

	Engine(bool cuda, unsigned device, unsigned threads)
	{
		if (cuda) {
#ifdef SNR_CUDA
			if (device >= static_cast<unsigned>(ggml_backend_cuda_get_device_count()))
				throw std::runtime_error("CUDA device unavailable");
			backend_.reset(ggml_backend_cuda_init(static_cast<int>(device)));
			backend_code_ = 2;
#else
			(void)device;
			throw std::runtime_error("CUDA backend not compiled");
#endif
		} else {
			backend_.reset(ggml_backend_cpu_init());
			backend_code_ = 1;
			if (backend_)
				ggml_backend_cpu_set_n_threads(backend_.get(),
							       static_cast<int>(threads));
		}
		if (!backend_)
			throw std::runtime_error("backend initialization failed");

		ggml_init_params params{};

		params.mem_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
		params.no_alloc = true;
		ctx_.reset(ggml_init(params));
		if (!ctx_)
			throw std::runtime_error("GGML context initialization failed");

		auto *weights = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_F32, snr::width,
						   snr::width);

		input_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_F32, snr::width);
		output_ = ggml_mul_mat(ctx_.get(), weights, input_);
		graph_ = ggml_new_graph(ctx_.get());
		ggml_build_forward_expand(graph_, output_);
		buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend_.get()));
		if (!buffer_)
			throw std::runtime_error("GGML buffer allocation failed");

		std::vector<float> w(size_t(snr::width) * snr::width);

		for (unsigned i = 0; i < snr::width; ++i)
			for (unsigned j = 0; j < snr::width; ++j)
				w[size_t(i) * snr::width + j] = snr::weight(i, j);
		ggml_backend_tensor_set(weights, w.data(), 0, w.size() * sizeof(float));
		std::cerr << "backend=" << ggml_backend_name(backend_.get())
			  << " model=synthetic-linear-v1\n";
	}

	/** @brief Returns the negotiated backend code: 1 for CPU, 2 for CUDA. */

	uint32_t code() const
	{
		return backend_code_;
	}

	/**
	 * @brief Computes the synthetic linear transform with the reusable graph.
	 *
	 * @param x  One finite input row of the agreed width.
	 * @return The output row.
	 * @exception std::runtime_error if its shape or computation is invalid.
	 */

	std::vector<float> compute(std::span<const float> x)
	{
		if (x.size() != snr::width)
			throw std::runtime_error("invalid input dimension");
		ggml_backend_tensor_set(input_, x.data(), 0, x.size_bytes());
		if (ggml_backend_graph_compute(backend_.get(), graph_) != GGML_STATUS_SUCCESS)
			throw std::runtime_error("GGML graph compute failed");

		std::vector<float> y(snr::width);

		ggml_backend_tensor_get(output_, y.data(), 0, y.size() * sizeof(float));

		return y;
	}
};

/**
 * @brief Serves a single connection until EOF or a protocol error.
 *
 * @param fd      Connected socket.
 * @param engine  The graph shared by successive connections.
 * @exception std::runtime_error if the peer violates the protocol.
 */

void serve(int fd, Engine &engine)
{
	snr::socket_options(fd);
	uint64_t last_id = 0;

	for (;;) {
		std::array<uint8_t, snr::header_size> header{};

		if (!snr::recv_exact(fd, header, true))
			return;

		const auto h = snr::decode(header);

		if (h.id <= last_id)
			throw std::runtime_error("invalid sequence");
		last_id = h.id;

		if (h.op == snr::ping_op && h.size == 0) {
			std::array<uint8_t, 16> caps{};

			snr::put32(caps, 0, snr::width);
			snr::put32(caps, 4, snr::width);
			snr::put32(caps, 8, engine.code());
			snr::put32(caps, 12, snr::model_id);
			snr::send_frame(fd, h.op | snr::response_bit, h.id, caps);
		} else if (h.op == snr::linear_op && h.size == snr::max_payload) {
			std::array<uint8_t, snr::max_payload> body{};

			snr::recv_exact(fd, body);
			auto x = snr::read_floats(body);
			auto y = engine.compute(x);
			auto reply = snr::float_bytes(y);

			snr::send_frame(fd, h.op | snr::response_bit, h.id, reply);
		} else {
			throw std::runtime_error("operation not allowed or length mismatch");
		}
	}
}
} // namespace

/**
 * @brief Runs the synthetic loopback worker, without listening on other interfaces.
 *
 * @return 0 for help, 1 on startup or socket failure.
 */

int main(int argc, char **argv)
{
	try {
		unsigned port = 39127, threads = 2, device = 0;
		bool cuda = false;

		for (int i = 1; i < argc; ++i) {
			std::string_view flag = argv[i];

			if (flag == "--help") {
				std::cout << "snr-server [--port PORT] [--backend cpu|cuda] [--threads N] [--device N]\n";

				return 0;
			}
			if (++i >= argc)
				throw std::runtime_error("option requires argument");

			std::string_view v = argv[i];

			if (flag == "--port")
				port = snr::parse_uint(v, 1024, 65535);
			else if (flag == "--threads")
				threads = snr::parse_uint(v, 1, 64);
			else if (flag == "--device")
				device = snr::parse_uint(v, 0, 63);
			else if (flag == "--backend" && (v == "cpu" || v == "cuda"))
				cuda = v == "cuda";
			else
				throw std::runtime_error("unknown option");
		}
		Engine engine(cuda, device, threads);
		snr::Fd listener(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
		int one = 1;

		if (setsockopt(listener.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0)
			throw std::runtime_error("setsockopt failed");

		auto a = snr::loopback(port);

		if (::bind(listener.get(), reinterpret_cast<sockaddr *>(&a), sizeof(a)) != 0 ||
		    ::listen(listener.get(), 8) != 0)
			throw std::runtime_error("loopback bind/listen failed");
		std::cerr << "listening=127.0.0.1:" << port << " protocol=1\n";

		for (;;) {
			const int fd = ::accept4(listener.get(), nullptr, nullptr, SOCK_CLOEXEC);

			if (fd < 0 && errno == EINTR)
				continue;

			snr::Fd client(fd);

			try {
				serve(client.get(), engine);
			} catch (const std::exception &) {
				// No payload, address, or error data from the peer is ever logged.

				std::cerr << "connection rejected or interrupted\n";
			}
		}
	} catch (const std::exception &e) {
		std::cerr << "server error: " << e.what() << '\n';

		return 1;
	}
}
