// src/models/mistral5/vision_kernels.hpp - the image encoder's glue between its cuBLAS products (vision.cu).
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// The planar picture [3][gy * patch][gx * patch] as patch rows [gy * gx][3 * patch * patch] (channel, row, column).
void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream);
/// rms(x[r]) * w (eps) rounded to BF16: x [rows][n] fp32, out [rows][n] BF16 (as uint16_t).
void v_rms_bf16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream);
/// The fused q|k|v product [rows][3 * heads * hd] to BF16 q, k, v [rows][heads * hd], q and k rotated by the 2D rotary
/// table: a row at grid (y, x) of a grid `gx` wide turns pair i (values 2i, 2i + 1) of a head by y * f(2i) when
/// i < hd / 4, else by x * f(2(i - hd / 4) + 1), f(m) = theta^(-2m / hd).
void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta, uint16_t* q, uint16_t* k, uint16_t* v,
                void* stream);
/// Softmax of each of `rows` rows of n fp32 scores to BF16 probabilities.
void v_softmax_bf16(const float* s, int64_t rows, int n, uint16_t* p, void* stream);
/// silu(gu[r][0..f)) * gu[r][f..2f) to BF16 [rows][f].
void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream);
/// The 2x2 merge's input: rows [gy * gx][w] (BF16) to [(gy / 2) * (gx / 2)][w * 4], a merged row holding each channel's
/// four patches (dy, dx) in order, as F.unfold lays them.
void v_unfold2(const uint16_t* x, int gx, int gy, int w, uint16_t* out, void* stream);
/// gelu (tanh form) of fp32 rows to BF16.
void v_gelu_bf16(const float* x, int64_t count, uint16_t* out, void* stream);


}  // namespace basalt::models::mistral5
