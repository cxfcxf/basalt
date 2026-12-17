// src/models/mistral5/experts.cu - the routed experts on tensor cores, for both cards: E2M1 codes with an E8M0 scale per
// 32 columns (W1 S1 W2 S2), their values exact in FP16, against FP16 activations with FP32 sums.
#include "ops.hpp"
#include <cuda_fp16.h>

namespace basalt::models::mistral5 {
namespace {
using H2 = unsigned;   // two FP16 values

// Four E2M1 codes (16 bits, the first in the low nibble) as two FP16 pairs.
__device__ __forceinline__ void widen(unsigned w, H2& a, H2& b) {
    unsigned hi = __byte_perm(0x3E3C3800u, 0x46444240u, w & 0x7777u);   // the FP16 values' high bytes; the low ones are 0
    hi |= (w & 0x8u) << 4 | (w & 0x80u) << 8 | (w & 0x800u) << 12 | (w & 0x8000u) << 16;
    a = __byte_perm(hi, 0u, 0x1404u);
    b = __byte_perm(hi, 0u, 0x3424u);
}
// d += a b: 16 weight rows, 8 token columns, 16 values.
__device__ __forceinline__ void mma(float (&d)[4], const H2 (&a)[4], H2 b0, H2 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A block takes 128 rows of an expert's matrix against its group's tokens, 128 columns at a time through shared memory.
constexpr int kRows = 128, kCols = 128;
struct Stage {
    uint4 w[kRows][4];          // codes, 32 columns an entry
    uint4 x[kTile][16];         // FP16 activations, 8 columns an entry
    unsigned s[kRows];          // the 4 scales of each row
};
// A warp has 16 of the rows, and 8 C tokens as a product's columns. Within 32 columns, which share a scale, a thread's
// own are the 8 whose codes are one word, for the weights and the activations alike.
template <bool down, int C>
__device__ void tile(Stage& m, const Group& g, const Pair* pairs, const half* x, const float* scale, void* out, int row0) {
    constexpr int n = down ? I : L, all = down ? L : I;
    const int id = threadIdx.x, lane = id % 32, r = lane >> 2, t = lane & 3, mine = id / 32 * 16 + r;
    auto* data = g.w + (down ? expert_bytes / 2 : 0);
    auto* scales = data + size_t(n) * all / 2;
    float acc[C][4];
#pragma unroll
    for (int c = 0; c < C; c++)
#pragma unroll
        for (int i = 0; i < 4; i++)
            acc[c][i] = 0;
    for (int k0 = 0; k0 < n; k0 += kCols) {
// every load is under way before the first is used
        uint4 w[2], v[2];
        unsigned f = 0;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = j * 256 + id, tok = i / 16;
            w[j] = reinterpret_cast<const uint4*>(data + size_t(row0 + i / 4) * (n / 2) + k0 / 2)[i % 4];
            if (tok < g.n) {
                const size_t from = down ? g.first + tok : pairs[g.first + tok].row;
                v[j] = reinterpret_cast<const uint4*>(x + from * n + k0)[i % 16];
            }
        }
        if (id < kRows)
            f = *reinterpret_cast<const unsigned*>(scales + size_t(row0 + id) * (n / 32) + k0 / 32);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            const int i = j * 256 + id;
            m.w[i / 4][i % 4] = w[j];
            if (i / 16 < g.n)
                m.x[i / 16][i % 16] = v[j];
        }
        if (id < kRows)
            m.s[id] = f;
        __syncthreads();
        const unsigned s0 = m.s[mine], s1 = m.s[mine + 8];
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const unsigned w0 = reinterpret_cast<const unsigned*>(&m.w[mine][b])[t];
            const unsigned w1 = reinterpret_cast<const unsigned*>(&m.w[mine + 8][b])[t];
            H2 a[2][4];
            widen(w0, a[0][0], a[0][2]);
            widen(w1, a[0][1], a[0][3]);
            widen(w0 >> 16, a[1][0], a[1][2]);
            widen(w1 >> 16, a[1][1], a[1][3]);
            const float f0 = __uint_as_float((s0 >> (8 * b) & 255u) << 23), f1 = __uint_as_float((s1 >> (8 * b) & 255u) << 23);
#pragma unroll
            for (int c = 0; c < C; c++) {
                const uint4 v = 8 * c + r < g.n ? m.x[8 * c + r][4 * b + t] : uint4{0, 0, 0, 0};
                float d[4] = {0, 0, 0, 0};
                mma(d, a[0], v.x, v.y);
                mma(d, a[1], v.z, v.w);
                acc[c][0] = fmaf(d[0], f0, acc[c][0]);
                acc[c][1] = fmaf(d[1], f0, acc[c][1]);
                acc[c][2] = fmaf(d[2], f1, acc[c][2]);
                acc[c][3] = fmaf(d[3], f1, acc[c][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < C; c++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const int p = 8 * c + 2 * t + (i & 1), row = row0 + mine + (i & 2) * 4;
            if (p >= g.n)
                continue;
            const Pair& to = pairs[g.first + p];
            const size_t at = size_t(g.first + p) * all + row;
            if (down)
                static_cast<float*>(out)[at] = acc[c][i] * to.w;
            else {
                const float v = 16 * tanhf(fmaxf(acc[c][i] * scale[to.row], 0.0f) / 16);
                static_cast<half*>(out)[at] = __float2half_rn(v * v);
            }
        }
}
template <bool down>
__global__ void tiles(const Group* groups, const Pair* pairs, const half* x, const float* scale, void* out) {
    __shared__ Stage m;
    const Group g = groups[blockIdx.y];
    const int row = blockIdx.x * kRows;
    if (g.n <= 8)
        tile<down, 1>(m, g, pairs, x, scale, out, row);
    else if (g.n <= 16)
        tile<down, 2>(m, g, pairs, x, scale, out, row);
    else
        tile<down, 4>(m, g, pairs, x, scale, out, row);
}
// A row in FP16 with its own scale, its largest value far from FP16's ends.
__global__ void to_half(const float* x, half* y, float* scale) {
    __shared__ float top[8];
    const size_t at = size_t(blockIdx.x) * L;
    const int t = threadIdx.x;
    float v[L / 256], m = 0;
#pragma unroll
    for (int j = 0; j < L / 256; j++) {
        v[j] = x[at + j * 256 + t];
        m = fmaxf(m, fabsf(v[j]));
    }
    for (int i = 16; i; i >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
    if (!(t & 31))
        top[t / 32] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; i++)
        m = fmaxf(m, top[i]);
    const float s = fmaxf(m, 1e-20f) / 1024.f, inv = 1.f / s;
#pragma unroll
    for (int j = 0; j < L / 256; j++)
        y[at + j * 256 + t] = __float2half_rn(v[j] * inv);
    if (!t)
        scale[blockIdx.x] = s;
}
__global__ void gather(const int* slots, const float* out, int lo, int hi, float* sum) {
    const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
    float s = sum[size_t(t) * L + i];
    for (int j = 0; j < K; j++) {
        const int p = slots[t * K + j];
        if (p >= lo && p < hi)
            s += out[size_t(p - lo) * L + i];
    }
    sum[size_t(t) * L + i] = s;
}
} // namespace
void expert_input(const float* x, uint16_t* y, float* scale, int T, cudaStream_t s) {
    to_half<<<T, 256, 0, s>>>(x, reinterpret_cast<half*>(y), scale);
}
void expert_up(const Group* g, int n, const Pair* p, const uint16_t* x, const float* scale, uint16_t* mid, cudaStream_t s) {
    tiles<false><<<dim3(I / kRows, n), 256, 0, s>>>(g, p, reinterpret_cast<const half*>(x), scale, mid);
}
void expert_down(const Group* g, int n, const Pair* p, const uint16_t* mid, float* out, cudaStream_t s) {
    tiles<true><<<dim3(L / kRows, n), 256, 0, s>>>(g, p, reinterpret_cast<const half*>(mid), nullptr, out);
}
void expert_sum(const int* slots, const float* out, int lo, int hi, float* sum, int T, cudaStream_t s) {
    gather<<<dim3(L / 256, T), 256, 0, s>>>(slots, out, lo, hi, sum);
}
} // namespace basalt::models::mistral5
