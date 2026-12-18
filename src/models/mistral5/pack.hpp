// src/models/mistral5/pack.hpp - what the image encoder (vision.cpp) reads of a pack: the encoder's geometry and its tensors
// by name, either in the dense section or in a separate vision/mmproj section.
#pragma once

#include <cstdint>
#include <map>
#include <string>

namespace basalt::models::mistral5 {

struct Geometry {
    int n_embd = 0;
    float rms_eps = 1e-5f;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 0, v_image = 0, v_merge = 0;
    float v_theta = 10000.f;
};

struct TensorRef {
    int type = 0;            ///< 30 BF16, 0 F32
    uint64_t offset = 0;     ///< absolute file offset
    uint64_t bytes = 0;
};

struct Pack {
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

}  // namespace basalt::models::mistral5
