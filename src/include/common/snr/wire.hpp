#pragma once

#include <arpa/inet.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace snr {
constexpr uint32_t magic = 0x534e5230; // "SNR0"
constexpr uint32_t version = 1;
constexpr uint32_t ping_op = 1;
constexpr uint32_t linear_op = 2;
constexpr uint32_t response_bit = 0x80000000;
constexpr uint32_t width = 1024;
constexpr uint32_t model_id = 1; // synthetic, immutable W; not a GGUF model
constexpr uint32_t max_payload = 4 * width;
constexpr size_t header_size = 24;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

class Fd {
    int fd_ = -1;
public:
    explicit Fd(int fd) : fd_(fd) { if (fd < 0) throw std::runtime_error("socket operation failed"); }
    ~Fd() { if (fd_ >= 0) ::close(fd_); }
    Fd(const Fd &) = delete;
    Fd &operator=(const Fd &) = delete;
    Fd(Fd &&o) noexcept : fd_(std::exchange(o.fd_, -1)) {}
    int get() const { return fd_; }
};

inline unsigned parse_uint(std::string_view s, unsigned lo, unsigned hi) {
    unsigned n{};
    auto [p, ec] = std::from_chars(s.data(), s.data() + s.size(), n);
    if (ec != std::errc{} || p != s.data() + s.size() || n < lo || n > hi)
        throw std::runtime_error("numeric option outside permitted range");
    return n;
}
inline void put32(std::span<uint8_t> out, size_t pos, uint32_t v) {
    auto net = htonl(v);
    std::memcpy(out.data() + pos, &net, sizeof(net));
}
inline uint32_t get32(std::span<const uint8_t> in, size_t pos) {
    uint32_t net{};
    std::memcpy(&net, in.data() + pos, sizeof(net));
    return ntohl(net);
}
struct Header { uint32_t op; uint32_t size; uint64_t id; };
inline std::array<uint8_t, header_size> encode(Header h) {
    std::array<uint8_t, header_size> a{};
    put32(a, 0, magic); put32(a, 4, version); put32(a, 8, h.op);
    put32(a, 12, h.size); put32(a, 16, static_cast<uint32_t>(h.id >> 32));
    put32(a, 20, static_cast<uint32_t>(h.id));
    return a;
}
inline Header decode(std::span<const uint8_t> a) {
    if (a.size() != header_size || get32(a, 0) != magic || get32(a, 4) != version)
        throw std::runtime_error("invalid header");
    Header h{get32(a, 8), get32(a, 12), (uint64_t(get32(a, 16)) << 32) | get32(a, 20)};
    if (h.size > max_payload || h.id == 0) throw std::runtime_error("invalid request length or id");
    return h;
}
inline bool recv_exact(int fd, std::span<uint8_t> data, bool allow_eof = false) {
    size_t done = 0;
    while (done < data.size()) {
        auto n = ::recv(fd, data.data() + done, data.size() - done, 0);
        if (n == 0 && done == 0 && allow_eof) return false;
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("socket read failed or truncated");
        done += static_cast<size_t>(n);
    }
    return true;
}
inline void send_exact(int fd, std::span<const uint8_t> data) {
    size_t done = 0;
    while (done < data.size()) {
        auto n = ::send(fd, data.data() + done, data.size() - done, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("socket write failed");
        done += static_cast<size_t>(n);
    }
}
inline void send_frame(int fd, uint32_t op, uint64_t id, std::span<const uint8_t> body = {}) {
    if (body.size() > max_payload) throw std::runtime_error("outbound frame too large");
    auto h = encode({op, static_cast<uint32_t>(body.size()), id});
    send_exact(fd, h); send_exact(fd, body);
}
inline void socket_options(int fd) {
    timeval tv{}; tv.tv_sec = 5;
    int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0 ||
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) != 0 ||
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0)
        throw std::runtime_error("socket configuration failed");
}
inline sockaddr_in loopback(unsigned port) {
    sockaddr_in a{}; a.sin_family = AF_INET;
    a.sin_port = htons(static_cast<uint16_t>(port));
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    return a;
}
inline Fd dial(unsigned port) {
    Fd s(::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0));
    auto a = loopback(port);
    if (::connect(s.get(), reinterpret_cast<sockaddr *>(&a), sizeof(a)) != 0)
        throw std::runtime_error("loopback connection failed");
    socket_options(s.get());
    return s;
}
inline std::vector<uint8_t> float_bytes(std::span<const float> values) {
    std::vector<uint8_t> body(values.size() * 4);
    for (size_t i = 0; i < values.size(); ++i) {
        if (!std::isfinite(values[i])) throw std::runtime_error("non-finite value");
        put32(body, i * 4, std::bit_cast<uint32_t>(values[i]));
    }
    return body;
}
inline std::vector<float> read_floats(std::span<const uint8_t> bytes) {
    if (bytes.size() % 4 != 0) throw std::runtime_error("invalid tensor length");
    std::vector<float> v(bytes.size() / 4);
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = std::bit_cast<float>(get32(bytes, i * 4));
        if (!std::isfinite(v[i])) throw std::runtime_error("non-finite value");
    }
    return v;
}
// Deterministic synthetic row-major weights, independent of the input.
// Powers of two keep values exactly representable in IEEE-754.
inline float weight(unsigned row, unsigned col) {
    return static_cast<float>(int((row * 13 + col * 17 + (row ^ col) * 7) % 97) - 48) / 1024.0f;
}
inline std::vector<float> sample(unsigned seed) {
    std::vector<float> x(width);
    for (unsigned i = 0; i < width; ++i) {
        x[i] = static_cast<float>(int((i * 31 + seed * 53 + ((i ^ seed) * 11)) % 127) - 63) / 64.0f;
    }
    return x;
}
} // namespace snr
