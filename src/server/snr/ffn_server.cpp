#include "gguf_ffn.hpp"
#include <common/snr/ffn.hpp>
#include <ggml-alloc.h>
#include <ggml-backend.h>
#include <ggml-cpu.h>
#ifdef SNR_CUDA
#include <ggml-cuda.h>
#endif
#include <iostream>
#include <memory>
#include <iomanip>

namespace {
using namespace snr;
using namespace snr::ffn;

struct BackendCloser { void operator()(ggml_backend_t p) const { if (p) ggml_backend_free(p); } };
struct ContextCloser { void operator()(ggml_context *p) const { if (p) ggml_free(p); } };
struct BufferCloser { void operator()(ggml_backend_buffer_t p) const { if (p) ggml_backend_buffer_free(p); } };
enum class Part { gate_up, down, whole };

std::unique_ptr<ggml_backend, BackendCloser> backend(bool cuda, unsigned device, unsigned threads) {
    std::unique_ptr<ggml_backend, BackendCloser> b;
    if (cuda) {
#ifdef SNR_CUDA
        if (device >= unsigned(ggml_backend_cuda_get_device_count())) throw std::runtime_error("CUDA device absent");
        b.reset(ggml_backend_cuda_init(int(device)));
#else
        (void)device;
        throw std::runtime_error("CUDA not compiled");
#endif
    } else {
        b.reset(ggml_backend_cpu_init());
        if (b) ggml_backend_cpu_set_n_threads(b.get(), int(threads));
    }
    if (!b) throw std::runtime_error("backend initialization failed");
    return b;
}

class Graph {
    ggml_backend_t backend_;
    std::unique_ptr<ggml_context, ContextCloser> ctx_;
    std::unique_ptr<ggml_backend_buffer, BufferCloser> buffer_;
    ggml_tensor *input_{}, *a_{}, *b_{};
    ggml_cgraph *graph_{};
    std::vector<std::pair<ggml_tensor *, const Weight *>> weights_;
    ggml_tensor *tensor(const Weight &w) {
        auto *t = ggml_new_tensor_2d(ctx_.get(), GGML_TYPE_Q8_0, w.input, w.output);
        weights_.emplace_back(t, &w);
        return t;
    }
public:
    Graph(ggml_backend_t backend, const Weights &w, Part part) : backend_(backend) {
        ggml_init_params params{};
        params.mem_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        params.no_alloc = true;
        ctx_.reset(ggml_init(params));
        if (!ctx_) throw std::runtime_error("GGML graph context initialization failed");
        input_ = ggml_new_tensor_1d(ctx_.get(), GGML_TYPE_F32, part == Part::down ? inner : hidden);
        if (part == Part::down) {
            a_ = ggml_mul_mat(ctx_.get(), tensor(w.down), input_);
        } else {
            auto *gate = ggml_mul_mat(ctx_.get(), tensor(w.gate), input_);
            auto *up = ggml_mul_mat(ctx_.get(), tensor(w.up), input_);
            if (part == Part::gate_up) { a_ = gate; b_ = up; }
            else {
                auto *z = ggml_mul(ctx_.get(), ggml_silu(ctx_.get(), gate), up);
                a_ = ggml_mul_mat(ctx_.get(), tensor(w.down), z);
            }
        }
        graph_ = ggml_new_graph(ctx_.get());
        ggml_build_forward_expand(graph_, a_);
        if (b_) ggml_build_forward_expand(graph_, b_);
        buffer_.reset(ggml_backend_alloc_ctx_tensors(ctx_.get(), backend_));
        if (!buffer_) throw std::runtime_error("GGML tensor allocation failed");
        for (const auto &[t, val] : weights_)
            ggml_backend_tensor_set(t, val->bytes.data(), 0, val->bytes.size());
    }
    std::vector<float> compute(std::span<const float> x) {
        if (x.size() != size_t(input_->ne[0])) throw std::runtime_error("input shape mismatch");
        ggml_backend_tensor_set(input_, x.data(), 0, x.size_bytes());
        if (ggml_backend_graph_compute(backend_, graph_) != GGML_STATUS_SUCCESS)
            throw std::runtime_error("FFN graph execution failed");
        const size_t n = size_t(a_->ne[0]);
        std::vector<float> out(n + (b_ ? size_t(b_->ne[0]) : 0));
        ggml_backend_tensor_get(a_, out.data(), 0, n * sizeof(float));
        if (b_) ggml_backend_tensor_get(b_, out.data()+n, 0, size_t(b_->ne[0])*sizeof(float));
        for (float v : out) if (!std::isfinite(v)) throw std::runtime_error("non-finite FFN output");
        return out;
    }
};

void serve(int fd, Graph &gate, Graph &down, Graph *reference, bool cuda) {
    socket_options(fd);
    uint64_t last = 0;
    for (;;) {
        bool eof{};
        auto h = receive_header(fd, eof);
        if (eof) return;
        if (h.id <= last) throw std::runtime_error("non-monotonic sequence");
        last = h.id;
        if (h.op == caps_op && h.size == 0) {
            std::array<uint8_t, 20> caps{};
            put32(caps, 0, hidden); put32(caps, 4, inner);
            put32(caps, 8, cuda ? 2U : 1U); put32(caps, 12, graph_id);
            put32(caps, 16, reference ? 1U : 0U);
            snr::ffn::send(fd, h.op | response_bit, h.id, caps);
            continue;
        }
        Graph *g = nullptr;
        if (h.op == gate_up_op && h.size == hidden*4) g = &gate;
        if (h.op == down_op && h.size == inner*4) g = &down;
        if (h.op == reference_op && h.size == hidden*4 && reference) g = reference;
        if (!g) throw std::runtime_error("unsupported opcode or shape");
        std::vector<uint8_t> bytes(h.size);
        recv_exact(fd, bytes);
        auto out = g->compute(read_floats(bytes));
        snr::ffn::send(fd, h.op | response_bit, h.id, float_bytes(out));
    }
}
} // namespace

int main(int argc, char **argv) {
    try {
        unsigned port = 39128, threads = 2, device = 0, seed = 1, slice = 0;
        bool cuda = false, verify = false;
        std::string mode = "serve", diagnostic;
        std::vector<std::string> paths;
        for (int i = 1; i < argc; ++i) {
            std::string_view f = argv[i];
            if (f == "--help") {
                std::cout << "snr-ffn-server --shard FILE [--shard FILE ...] [--backend cpu|cuda] "
                    "[--port PORT] [--verify] [--mode serve|self-test|gate-up|down|reference] "
                    "[--seed N] [--diagnostic-hex HEX] [--slice 0|1]\n"; return 0;
            }
            if (f == "--verify") { verify = true; continue; }
            if (++i >= argc) throw std::runtime_error("missing option value");
            std::string_view v = argv[i];
            if (f == "--shard") paths.emplace_back(v);
            else if (f == "--backend" && (v == "cpu" || v == "cuda")) cuda = v == "cuda";
            else if (f == "--port") port = parse_uint(v, 1024, 65535);
            else if (f == "--threads") threads = parse_uint(v, 1, 32);
            else if (f == "--device") device = parse_uint(v, 0, 63);
            else if (f == "--seed") seed = parse_uint(v, 1, 10000);
            else if (f == "--slice") slice = parse_uint(v, 0, 1);
            else if (f == "--mode") mode = v;
            else if (f == "--diagnostic-hex") diagnostic = v;
            else throw std::runtime_error("invalid option");
        }
        if (mode != "serve" && mode != "self-test" && mode != "gate-up" && mode != "down" && mode != "reference")
            throw std::runtime_error("invalid mode");
        if ((mode == "down") != !diagnostic.empty()) throw std::runtime_error("diagnostic input only for down");
        auto w = load_weights(paths);
        auto b = backend(cuda, device, threads);
        Graph gate(b.get(), w, Part::gate_up), down(b.get(), w, Part::down);
        if (mode == "gate-up") {
            std::cout << hex(gate.compute(snr::ffn::sample(seed))) << "\n"; return 0;
        }
        if (mode == "down") {
            auto out = down.compute(unhex(diagnostic, inner));
            std::cout << hex(std::span<const float>(out).subspan(slice*1024, 1024)) << "\n"; return 0;
        }
        std::unique_ptr<ggml_backend, BackendCloser> cpu;
        std::unique_ptr<Graph> ref;
        if (verify || mode == "self-test" || mode == "reference") {
            cpu = backend(false, 0, threads);
            ref = std::make_unique<Graph>(cpu.get(), w, Part::whole);
        }
        if (mode == "reference") {
            auto out = ref->compute(snr::ffn::sample(seed));
            std::cout << hex(std::span<const float>(out).subspan(slice*1024, 1024)) << "\n"; return 0;
        }
        if (mode == "self-test") {
            auto x = snr::ffn::sample(seed);
            auto y = down.compute(activate(gate.compute(x)));
            auto e = compare(y, ref->compute(x));
            std::cout << std::setprecision(9) << "backend=" << ggml_backend_name(b.get())
                << " max_abs=" << e.max_abs << " reference_peak=" << e.peak << " rms=" << e.rms << "\n";
            return e.max_abs <= (cuda ? 0.002 + 0.05*e.peak : 0.0001 + 0.002*e.peak) ? 0 : 1;
        }
        Fd listener(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
        int one = 1;
        if (setsockopt(listener.get(), SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)))
            throw std::runtime_error("setsockopt failed");
        auto addr = loopback(port);
        if (::bind(listener.get(), reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) ||
            ::listen(listener.get(), 8)) throw std::runtime_error("loopback bind/listen failed");
        std::cerr << "QFF1 listening=127.0.0.1:" << port << " backend=" << ggml_backend_name(b.get())
                  << " reference=" << bool(ref) << "\n";
        for (;;) {
            int fd = ::accept4(listener.get(), nullptr, nullptr, SOCK_CLOEXEC);
            if (fd < 0 && errno == EINTR) continue;
            Fd conn(fd);
            try { serve(conn.get(), gate, down, ref.get(), cuda); }
            catch (const std::exception &) { std::cerr << "FFN connection rejected or interrupted\n"; }
        }
    } catch (const std::exception &e) {
        std::cerr << "FFN server: " << e.what() << "\n"; return 1;
    }
}
