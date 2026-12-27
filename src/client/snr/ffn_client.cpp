#include <common/snr/ffn.hpp>
#include <chrono>
#include <iostream>
#include <iomanip>

int main(int argc, char **argv) {
    using namespace snr;
    using namespace snr::ffn;
    try {
        unsigned port = 39128, rounds = 10;
        bool verify = false;
        if (argc == 3 && std::string_view(argv[1]) == "--activate") {
            std::cout << hex(activate(unhex(argv[2], 2*inner))) << "\n"; return 0;
        }
        for (int i = 1; i < argc; ++i) {
            std::string_view f = argv[i];
            if (f == "--help") {
                std::cout << "snr-ffn-client [--port PORT] [--rounds N] [--verify]\n"; return 0;
            }
            if (f == "--verify") { verify = true; continue; }
            if (++i >= argc) throw std::runtime_error("missing value");
            if (f == "--port") port = parse_uint(argv[i], 1024, 65535);
            else if (f == "--rounds") rounds = parse_uint(argv[i], 1, 10000);
            else throw std::runtime_error("invalid option");
        }
        auto conn = dial(port);
        uint64_t id = 1;
        auto caps = transact(conn.get(), caps_op, id++, {}, 20);
        const auto code = get32(caps, 8);
        if (get32(caps, 0) != hidden || get32(caps, 4) != inner ||
            get32(caps, 12) != graph_id || (code != 1 && code != 2) ||
            (verify && get32(caps, 16) != 1)) throw std::runtime_error("unexpected FFN capabilities");
        std::vector<double> timings;
        double worst = 0, worst_rms = 0;
        for (unsigned i = 0; i < rounds; ++i) {
            const auto x = snr::ffn::sample(i+1);
            const auto xbytes = float_bytes(x);
            const auto start = std::chrono::steady_clock::now();
            auto pairs = read_floats(transact(conn.get(), gate_up_op, id++, xbytes, 2*inner*4));
            auto z = activate(pairs);
            auto y = read_floats(transact(conn.get(), down_op, id++, float_bytes(z), hidden*4));
            timings.push_back(std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now()-start).count());
            if (verify) {
                auto ref = read_floats(transact(conn.get(), reference_op, id++, xbytes, hidden*4));
                auto e = compare(y, ref);
                worst = std::max(worst, e.max_abs);
                worst_rms = std::max(worst_rms, e.rms);
                if (e.max_abs > (code == 2 ? 0.002 + 0.05*e.peak : 0.0001 + 0.002*e.peak))
                    throw std::runtime_error("split vs CPU reference tolerance exceeded");
            }
        }
        std::sort(timings.begin(), timings.end());
        std::cout << std::setprecision(9) << "backend=" << (code == 2 ? "cuda" : "cpu")
            << " rounds=" << rounds << " bytes_per_split=" << (hidden*2+inner*3)*4+4*header_size
            << " p50_ms=" << timings[timings.size()/2] << " p95_ms=" << timings[(95*timings.size()+99)/100-1]
            << " max_abs=" << worst << " worst_rms=" << worst_rms
            << " verified=" << verify << "\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FFN client: " << e.what() << "\n"; return 1;
    }
}
