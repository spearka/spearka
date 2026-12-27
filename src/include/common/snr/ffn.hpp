#pragma once
#include <common/snr/wire.hpp>

namespace snr::ffn {
constexpr unsigned hidden = 2048;
constexpr unsigned inner = 512;
constexpr unsigned max_bytes = hidden * sizeof(float);
constexpr uint32_t protocol_magic = 0x534e5231; // SNR1, not interchangeable with V0
constexpr uint32_t caps_op = 1, gate_up_op = 2, down_op = 3, reference_op = 4;
constexpr uint32_t graph_id = 0x51464631; // QFF1, block 0 shared expert subgraph

inline std::vector<float> sample(unsigned seed) {
    std::vector<float> x(hidden);
    for (unsigned i = 0; i < hidden; ++i)
        x[i] = float(int((i * 31 + seed * 53 + ((i ^ seed) * 11)) % 127) - 63) / 64.0f;
    return x;
}

// SwiGLU is the client-side cut: [gate, up] -> 512 activations.
inline std::vector<float> activate(std::span<const float> paired) {
    if (paired.size() != 2 * inner) throw std::runtime_error("wrong gate/up shape");
    std::vector<float> z(inner);
    for (unsigned i = 0; i < inner; ++i) {
        const float g = paired[i];
        z[i] = (g / (1.0f + std::exp(-g))) * paired[i + inner];
        if (!std::isfinite(z[i])) throw std::runtime_error("non-finite SwiGLU");
    }
    return z;
}

inline Header receive_header(int fd, bool &eof) {
    std::array<uint8_t, header_size> bytes{};
    eof = !recv_exact(fd, bytes, true);
    if (eof) return {};
    if (get32(bytes, 0) != protocol_magic || get32(bytes, 4) != 1)
        throw std::runtime_error("unsupported FFN protocol");
    Header h{get32(bytes, 8), get32(bytes, 12),
             (uint64_t(get32(bytes, 16)) << 32) | get32(bytes, 20)};
    if (!h.id || h.size > max_bytes) throw std::runtime_error("invalid FFN frame");
    return h;
}

inline void send(int fd, uint32_t op, uint64_t id, std::span<const uint8_t> body) {
    if (!id || body.size() > max_bytes) throw std::runtime_error("invalid FFN frame");
    auto h = encode({op, uint32_t(body.size()), id});
    put32(h, 0, protocol_magic);
    send_exact(fd, h);
    send_exact(fd, body);
}

inline std::vector<uint8_t> transact(int fd, uint32_t op, uint64_t id,
                                    std::span<const uint8_t> body, size_t expected) {
    send(fd, op, id, body);
    bool eof{};
    const auto reply = receive_header(fd, eof);
    if (eof || reply.op != (op | response_bit) || reply.id != id || reply.size != expected)
        throw std::runtime_error("invalid FFN response");
    std::vector<uint8_t> out(reply.size);
    recv_exact(fd, out);
    return out;
}

// Diagnostic only: encode synthetic activations for an operator's SSH test.
// Never put production activations in argv, console logs or shell history.
inline std::string hex(std::span<const float> values) {
    const char *digits = "0123456789abcdef";
    auto bytes = float_bytes(values);
    std::string out;
    out.reserve(bytes.size() * 2);
    for (uint8_t b : bytes) {
        out += digits[b >> 4]; out += digits[b & 15];
    }
    return out;
}
inline std::vector<float> unhex(std::string_view text, size_t count) {
    if (text.size() != count * 8 || count > hidden) throw std::runtime_error("invalid diagnostic length");
    std::vector<uint8_t> bytes(count * 4);
    auto digit = [](char c) -> unsigned {
        if (c >= '0' && c <= '9') return unsigned(c - '0');
        if (c >= 'a' && c <= 'f') return unsigned(c - 'a' + 10);
        throw std::runtime_error("invalid diagnostic hex");
    };
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = uint8_t((digit(text[2*i]) << 4) | digit(text[2*i+1]));
    return read_floats(bytes);
}

struct Error { double max_abs{}, peak{}, rms{}; };
inline Error compare(std::span<const float> actual, std::span<const float> reference) {
    if (actual.size() != reference.size() || actual.empty()) throw std::runtime_error("invalid reference");
    Error e;
    for (size_t i = 0; i < actual.size(); ++i) {
        if (!std::isfinite(actual[i]) || !std::isfinite(reference[i]))
            throw std::runtime_error("non-finite reference");
        double d = double(actual[i]) - double(reference[i]);
        e.max_abs = std::max(e.max_abs, std::abs(d));
        e.peak = std::max(e.peak, std::abs(double(reference[i])));
        e.rms += d*d;
    }
    e.rms = std::sqrt(e.rms / double(actual.size()));
    return e;
}
} // namespace snr::ffn
