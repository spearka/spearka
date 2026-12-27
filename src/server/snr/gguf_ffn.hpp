#pragma once
#include <ggml.h>
#include <vector>
#include <string>

namespace snr::ffn {
struct Weight {
    std::string name;
    int64_t input{}, output{};
    std::vector<unsigned char> bytes;
};
struct Weights { Weight gate, up, down; };
// Read only the three fixed Q8_0 tensors, not the full model or vocabulary.
Weights load_weights(const std::vector<std::string> &paths);
}
