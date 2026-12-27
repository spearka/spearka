#include "gguf_ffn.hpp"
#include <common/snr/ffn.hpp>
#include <gguf.h>
#include <cstdio>
#include <memory>
#include <sys/stat.h>
#include <set>
#include <iostream>

namespace snr::ffn {
namespace {
struct FileCloser { void operator()(FILE *f) const { if (f) fclose(f); } };
struct GgufCloser { void operator()(gguf_context *p) const { if (p) gguf_free(p); } };
struct GgmlCloser { void operator()(ggml_context *p) const { if (p) ggml_free(p); } };

uint64_t integer(const gguf_context *g, const char *key) {
    const auto id = gguf_find_key(g, key);
    if (id < 0) throw std::runtime_error(std::string("missing GGUF metadata: ") + key);
    switch (gguf_get_kv_type(g, id)) {
    case GGUF_TYPE_UINT16: return gguf_get_val_u16(g, id);
    case GGUF_TYPE_UINT32: return gguf_get_val_u32(g, id);
    case GGUF_TYPE_INT32: {
        auto v = gguf_get_val_i32(g, id);
        if (v >= 0) return uint64_t(v);
        break;
    }
    default: break;
    }
    throw std::runtime_error("invalid GGUF integer type");
}

void read_weight(FILE *file, const gguf_context *g, ggml_context *metadata, Weight &weight,
                 std::set<std::string> &seen, uint64_t file_size) {
    const int64_t id = gguf_find_tensor(g, weight.name.c_str());
    if (id < 0) return;
    if (!seen.insert(weight.name).second) throw std::runtime_error("duplicate selected tensor");
    const auto *t = ggml_get_tensor(metadata, weight.name.c_str());
    if (!t || t->type != GGML_TYPE_Q8_0 || ggml_n_dims(t) != 2 ||
        t->ne[0] != weight.input || t->ne[1] != weight.output)
        throw std::runtime_error("selected tensor shape/type mismatch: " + weight.name);
    const auto n = ggml_nbytes(t);
    if (n != gguf_get_tensor_size(g, id) || n > 4 * 1024 * 1024)
        throw std::runtime_error("selected tensor size mismatch");
    const auto data = uint64_t(gguf_get_data_offset(g));
    const auto offset = uint64_t(gguf_get_tensor_offset(g, id));
    if (data > file_size || offset > file_size - data || n > file_size - data - offset)
        throw std::runtime_error("truncated selected tensor");
    weight.bytes.resize(n);
    size_t got = 0;
    while (got < n) {
        const auto rc = pread(fileno(file), weight.bytes.data() + got, n - got,
                              off_t(data + offset + got));
        if (rc < 0 && errno == EINTR) continue;
        if (rc <= 0) throw std::runtime_error("could not read selected GGUF tensor");
        got += size_t(rc);
    }
    std::cerr << "loaded " << weight.name << " Q8_0 " << weight.input << "x" << weight.output
              << " bytes=" << n << "\n";
}
}

Weights load_weights(const std::vector<std::string> &paths) {
    if (paths.empty() || paths.size() > 32) throw std::runtime_error("provide ordered GGUF shards");
    Weights result{
        {"blk.0.ffn_gate_shexp.weight", hidden, inner, {}},
        {"blk.0.ffn_up_shexp.weight", hidden, inner, {}},
        {"blk.0.ffn_down_shexp.weight", inner, hidden, {}}
    };
    std::set<std::string> seen;
    uint64_t total = 0, declared = 0;
    for (size_t i = 0; i < paths.size(); ++i) {
        std::unique_ptr<FILE, FileCloser> file(fopen(paths[i].c_str(), "rb"));
        struct stat st{};
        if (!file || fstat(fileno(file.get()), &st) || !S_ISREG(st.st_mode) || st.st_size < 24)
            throw std::runtime_error("invalid GGUF regular file");
        ggml_context *raw = nullptr;
        gguf_init_params params{true, &raw};
        std::unique_ptr<gguf_context, GgufCloser> g(gguf_init_from_file_ptr(file.get(), params));
        std::unique_ptr<ggml_context, GgmlCloser> metadata(raw);
        if (!g || gguf_get_version(g.get()) != 3) throw std::runtime_error("expected GGUF v3");
        if (!i) {
            const auto arch = gguf_find_key(g.get(), "general.architecture");
            if (arch < 0 || gguf_get_kv_type(g.get(), arch) != GGUF_TYPE_STRING ||
                std::string_view(gguf_get_val_str(g.get(), arch)) != "qwen4exp" ||
                integer(g.get(), "qwen4exp.embedding_length") != hidden)
                throw std::runtime_error("expected qwen4exp hidden=2048");
        }
        if (paths.size() > 1 || gguf_find_key(g.get(), "split.count") >= 0) {
            if (integer(g.get(), "split.count") != paths.size() ||
                integer(g.get(), "split.no") != i)
                throw std::runtime_error("GGUF split count/order mismatch");
            const auto count = integer(g.get(), "split.tensors.count");
            if (!i) declared = count;
            if (declared != count) throw std::runtime_error("GGUF split tensor count mismatch");
        }
        const auto n = gguf_get_n_tensors(g.get());
        if (n < 0 || n > 100000 || (n && !metadata)) throw std::runtime_error("invalid GGUF tensor table");
        total += uint64_t(n);
        if (n) {
            read_weight(file.get(), g.get(), metadata.get(), result.gate, seen, uint64_t(st.st_size));
            read_weight(file.get(), g.get(), metadata.get(), result.up, seen, uint64_t(st.st_size));
            read_weight(file.get(), g.get(), metadata.get(), result.down, seen, uint64_t(st.st_size));
        }
    }
    if ((declared && total != declared) || seen.size() != 3)
        throw std::runtime_error("missing selected weights or incomplete GGUF split");
    return result;
}
}
