// src/models/mistral5/kernels/peer_prompt.cu - a prompt chunk's routed experts on a second card (peer_prompt.hpp): MXFP4
// blobs read as they lie (17-byte blocks: an E8M0 scale, then 16 bytes whose low nibbles are the codes of columns 0..15 and
// whose high nibbles those of 16..31), widened exactly to FP16 against FP16 activations on mma.sync with FP32 sums, so
// the file also compiles for sm_86 / sm_80 and sm_89 (-DPEER_AMPERE / -DPEER_ADA). to_half runs on the main card.
#include "models/mistral5/peer_prompt.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

using H2 = unsigned;   // two FP16 values
using half = __half;

constexpr int L = kPeerLatent, I = kPeerFf;
constexpr int kTileRows = 128, kTileCols = 128;       // a block's matrix rows, the columns staged at a time
constexpr int kRawWords = 17;                         // 128 columns: four blocks, 68 bytes

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 ") + what + ": " + cudaGetErrorString(e));
}

// Four E2M1 codes (16 bits, the first in the low nibble) as two FP16 pairs.
__device__ __forceinline__ void widen(unsigned w, H2& a, H2& b) {
    unsigned hi = __byte_perm(0x3E3C3800u, 0x46444240u, w & 0x7777u);   // the FP16 values' high bytes; the low ones are 0
    hi |= (w & 0x8u) << 4 | (w & 0x80u) << 8 | (w & 0x800u) << 12 | (w & 0x8000u) << 16;
    a = __byte_perm(hi, 0u, 0x1404u);
    b = __byte_perm(hi, 0u, 0x3424u);
}
// The low nibbles of four bytes as 16 bits.
__device__ __forceinline__ unsigned low4(unsigned w) {
    w &= 0x0F0F0F0Fu;
    w = (w | w >> 4) & 0x00FF00FFu;
    return (w | w >> 8) & 0xFFFFu;
}
// d += a b: 16 weight rows, 8 token columns, 16 values.
__device__ __forceinline__ void mma(float (&d)[4], const H2 (&a)[4], H2 b0, H2 b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

struct Stage {
    unsigned w[kTileRows][kRawWords];      // the rows' blocks as they lie; column-major: 128 columns of 64 bytes, then 4 groups' scales
    uint2 x[kPeerTile][kTileCols / 4];     // FP16 activations, 4 columns an entry
};

// The column-major down matrix (kernels::cpu::mxfp4_permute_down_colmajor): groups of 32 columns, each L scales and then the
// columns of L / 2 bytes, whose byte 32 h + b holds row 64 h + b (low) and row 64 h + 32 + b (high). Word i of a tile's stage.
constexpr int kColWords = kTileRows / 2 / 4;          // a column's rows of a tile
__device__ __forceinline__ const unsigned* col_word(const uint8_t* mat, int row0, int k0, int i) {
    const int col = i / kColWords;
    if (col < kTileCols)
        return reinterpret_cast<const unsigned*>(mat + (size_t) ((k0 + col) / 32) * (L * 17) + L + (col & 31) * (L / 2) + row0 / 2) + i % kColWords;
    const int s = i - kTileCols * kColWords;
    return reinterpret_cast<const unsigned*>(mat + (size_t) (k0 / 32 + s / (kTileRows / 4)) * (L * 17) + row0) + s % (kTileRows / 4);
}
// Columns c .. c + 3 at the tile's row r: a byte a column, r's code low and row r + 32's high.
__device__ __forceinline__ unsigned col_codes(const uint8_t* cols, int c, int r) {
    const uint8_t* at = cols + c * kColWords * 4 + (r >> 6) * 32 + (r & 31);
    return at[0] | at[kColWords * 4] << 8 | at[2 * kColWords * 4] << 16 | (unsigned) at[3 * kColWords * 4] << 24;
}

// A warp has 16 of the block's rows and 8 C tokens. Within a block's 32 columns a thread's own are the eight of one code
// word: columns 4 t .. +3 (low nibbles) and 16 + 4 t .. +3 (high), for the weights and the activations alike.
template <bool down, bool COL, int C>
__device__ void tile(Stage& m, const PeerGroup& g, const PeerPair* pairs, const half* x, const float* scale, float cap, void* out,
                     int row0) {
    constexpr int n = down ? I : L, all = down ? L : I;
    constexpr size_t row_bytes = (size_t) n / 32 * 17;
    const int id = threadIdx.x, lane = id & 31, r = lane >> 2, t = lane & 3, warp = id >> 5;
    // a thread's two rows: `apart` rows from each other, in a column-major matrix the two codes of a byte
    constexpr int apart = COL ? 32 : 8;
    const int mine = COL ? (warp >> 2) * 64 + (warp & 3) * 8 + r : warp * 16 + r;
    const uint8_t* mat = g.blob + (down ? (size_t) I * (L / 32 * 17) : 0);
    float acc[C][4];
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[c][i] = 0.f;
    for (int k0 = 0; k0 < n; k0 += kTileCols) {
        // stage: every load is under way before the first is used
        constexpr int kW = (kTileRows * kRawWords + 255) / 256, kX = kPeerTile * (kTileCols / 4) / 256;
        unsigned w[kW];
        uint2 v[kX];
#pragma unroll
        for (int j = 0; j < kW; ++j) {
            const int i = j * 256 + id;
            if (i < kTileRows * kRawWords)
                w[j] = COL ? *col_word(mat, row0, k0, i)
                           : reinterpret_cast<const unsigned*>(mat + (size_t) (row0 + i / kRawWords) * row_bytes + k0 / 32 * 17)[i % kRawWords];
        }
#pragma unroll
        for (int j = 0; j < kX; ++j) {
            const int i = j * 256 + id, tok = i / (kTileCols / 4);
            if (tok < g.n) {
                const size_t from = down ? (size_t) (g.first + tok) : (size_t) pairs[g.first + tok].row;
                v[j] = reinterpret_cast<const uint2*>(x + from * n + k0)[i % (kTileCols / 4)];
            }
        }
#pragma unroll
        for (int j = 0; j < kW; ++j) {
            const int i = j * 256 + id;
            if (i < kTileRows * kRawWords) (&m.w[0][0])[i] = w[j];
        }
#pragma unroll
        for (int j = 0; j < kX; ++j) {
            const int i = j * 256 + id;
            if (i / (kTileCols / 4) < g.n) (&m.x[0][0])[i] = v[j];
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned c0, c1, c2, c3;   // the codes of the thread's low and high columns, for its two rows
            float f0, f1;
            if constexpr (COL) {
                const auto* cols = reinterpret_cast<const uint8_t*>(m.w);
                const uint8_t* scales = cols + kTileCols * kColWords * 4 + b * kTileRows;
                const int c = 32 * b + 4 * t;
                const unsigned lo = col_codes(cols, c, mine), hi = col_codes(cols, c + 16, mine);
                c0 = low4(lo), c1 = low4(lo >> 4), c2 = low4(hi), c3 = low4(hi >> 4);
                f0 = __uint_as_float((unsigned) scales[mine] << 23), f1 = __uint_as_float((unsigned) scales[mine + apart] << 23);
            } else {
                const int at = (17 * b + 1) / 4 + t, sh = 8 * ((17 * b + 1) & 3);   // the thread's code word, not aligned
                const unsigned w0 = sh ? __funnelshift_r(m.w[mine][at], m.w[mine][at + 1], sh) : m.w[mine][at];
                const unsigned w1 = sh ? __funnelshift_r(m.w[mine + 8][at], m.w[mine + 8][at + 1], sh) : m.w[mine + 8][at];
                const int sw = 17 * b / 4, ss = 8 * (17 * b & 3);
                f0 = __uint_as_float((m.w[mine][sw] >> ss & 255u) << 23), f1 = __uint_as_float((m.w[mine + 8][sw] >> ss & 255u) << 23);
                c0 = low4(w0), c1 = low4(w1), c2 = low4(w0 >> 4), c3 = low4(w1 >> 4);
            }
            H2 a[2][4];
            widen(c0, a[0][0], a[0][2]);
            widen(c1, a[0][1], a[0][3]);
            widen(c2, a[1][0], a[1][2]);
            widen(c3, a[1][1], a[1][3]);
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const int tok = 8 * c + r;
                const uint2 lo = tok < g.n ? m.x[tok][8 * b + t] : make_uint2(0u, 0u);
                const uint2 hi = tok < g.n ? m.x[tok][8 * b + 4 + t] : make_uint2(0u, 0u);
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                mma(d, a[0], lo.x, lo.y);
                mma(d, a[1], hi.x, hi.y);
                acc[c][0] = fmaf(d[0], f0, acc[c][0]);
                acc[c][1] = fmaf(d[1], f0, acc[c][1]);
                acc[c][2] = fmaf(d[2], f1, acc[c][2]);
                acc[c][3] = fmaf(d[3], f1, acc[c][3]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int c = 0; c < C; ++c)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = 8 * c + 2 * t + (i & 1), row = row0 + mine + (i & 2 ? apart : 0);
            if (p >= g.n) continue;
            const PeerPair& to = pairs[g.first + p];
            const size_t at = (size_t) (g.first + p) * all + row;
            if (down) {
                static_cast<float*>(out)[at] = acc[c][i] * to.w;
            } else {
                const float y = cap * tanhf(fmaxf(acc[c][i] * scale[to.row], 0.f) / cap);
                static_cast<half*>(out)[at] = __float2half_rn(y * y);
            }
        }
}

// Grid (matrix rows / 128, groups).
template <bool down, bool COL>
__global__ void __launch_bounds__(256) tiles_kernel(const PeerGroup* groups, const PeerPair* pairs, const half* x, const float* scale,
                                                    float cap, void* out) {
    __shared__ Stage m;
    const PeerGroup g = groups[blockIdx.y];
    const int row = blockIdx.x * kTileRows;
    if (g.n <= 8) tile<down, COL, 1>(m, g, pairs, x, scale, cap, out, row);
    else if (g.n <= 16) tile<down, COL, 2>(m, g, pairs, x, scale, cap, out, row);
    else if (g.n <= 32) tile<down, COL, 4>(m, g, pairs, x, scale, cap, out, row);
    else tile<down, COL, 8>(m, g, pairs, x, scale, cap, out, row);
}

// A block a row: the row in FP16 under its own scale, its largest value far from FP16's ends.
__global__ void __launch_bounds__(256) half_kernel(const float* x, half* y, float* scale) {
    __shared__ float top[8];
    const size_t at = (size_t) blockIdx.x * L;
    const int t = threadIdx.x;
    float v[L / 256], m = 0.f;
#pragma unroll
    for (int j = 0; j < L / 256; ++j) {
        v[j] = x[at + j * 256 + t];
        m = fmaxf(m, fabsf(v[j]));
    }
    for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
    if (!(t & 31)) top[t / 32] = m;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) m = fmaxf(m, top[i]);
    const float s = fmaxf(m, 1e-20f) / 1024.f, inv = 1.f / s;
#pragma unroll
    for (int j = 0; j < L / 256; ++j) y[at + j * 256 + t] = __float2half_rn(v[j] * inv);
    if (!t) scale[blockIdx.x] = s;
}

// Grid (L / 256, rows): the batch's pairs [lo, hi) of a row added to its sum.
__global__ void __launch_bounds__(256) sum_kernel(const int* slots, int k, const float* out, int lo, int hi, float* sum) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    float s = lo == 0 ? 0.f : sum[(size_t) r * L + i];
    for (int j = 0; j < k; ++j) {
        const int p = slots[(size_t) r * k + j];
        if (p >= lo && p < hi) s += out[(size_t) (p - lo) * L + i];
    }
    sum[(size_t) r * L + i] = s;
}

// A choice whose expert a second card takes becomes -1 in `own`.
__global__ void mask_kernel(const int32_t* ids, const uint8_t* away, int32_t* own, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) own[i] = ids[i] >= 0 && away[ids[i]] ? -1 : ids[i];
}

// out[r] = rms(sum_j w[r][j] e[r k + j] over the choices own[r][j] >= 0, + part[r]) * norm: latent_combine with the part
// of the sum a second card made.
__global__ void __launch_bounds__(256) combine_kernel(const float* __restrict__ e, const float* __restrict__ w,
                                                      const int32_t* __restrict__ own, const float* __restrict__ part, int k,
                                                      const float* __restrict__ norm, float eps, float* __restrict__ out) {
    __shared__ float sums[8];
    const size_t r = blockIdx.x;
    float v[L / 256], ss = 0.f;
#pragma unroll
    for (int c = 0; c < L / 256; ++c) v[c] = part[r * L + c * 256 + threadIdx.x];
    for (int j = 0; j < k; ++j) {
        if (own[r * k + j] < 0) continue;
        const float wj = w[r * k + j];
#pragma unroll
        for (int c = 0; c < L / 256; ++c) v[c] += wj * e[(r * k + j) * L + c * 256 + threadIdx.x];
    }
#pragma unroll
    for (int c = 0; c < L / 256; ++c) ss += v[c] * v[c];
    for (int i = 16; i; i >>= 1) ss += __shfl_xor_sync(0xffffffff, ss, i);
    if (!(threadIdx.x & 31)) sums[threadIdx.x / 32] = ss;
    __syncthreads();
    ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += sums[i];
    const float inv = 1.f / sqrtf(ss / (float) L + eps);
#pragma unroll
    for (int c = 0; c < L / 256; ++c) out[r * L + c * 256 + threadIdx.x] = v[c] * inv * norm[c * 256 + threadIdx.x];
}

}  // namespace

void peer_rows_half(const float* x, uint16_t* y, float* scale, int rows, void* stream) {
    half_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(x, reinterpret_cast<half*>(y), scale);
    check("peer_rows_half");
}

void peer_experts(const PeerGroup* groups, int n_groups, const PeerPair* pairs, const uint16_t* x, const float* scale, float cap,
                  uint16_t* mid, float* out, void* stream, bool colmajor_down) {
    if (n_groups <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    tiles_kernel<false, false><<<dim3(I / kTileRows, n_groups), 256, 0, s>>>(groups, pairs, reinterpret_cast<const half*>(x), scale, cap, mid);
    const dim3 grid(L / kTileRows, n_groups);
    const auto* h = reinterpret_cast<const half*>(mid);
    if (colmajor_down) tiles_kernel<true, true><<<grid, 256, 0, s>>>(groups, pairs, h, nullptr, cap, out);
    else tiles_kernel<true, false><<<grid, 256, 0, s>>>(groups, pairs, h, nullptr, cap, out);
    check("peer_experts");
}

void peer_sum(const int* slots, int k, const float* out, int lo, int hi, float* sum, int rows, void* stream) {
    sum_kernel<<<dim3(L / 256, rows), 256, 0, (cudaStream_t) stream>>>(slots, k, out, lo, hi, sum);
    check("peer_sum");
}

void peer_mask(const int32_t* ids, const uint8_t* away, int32_t* own, int n, void* stream) {
    mask_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(ids, away, own, n);
    check("peer_mask");
}

void latent_combine_part(const float* e, const float* w, const int32_t* own, const float* part, int rows, int k, const float* norm,
                         float eps, float* out, void* stream) {
    combine_kernel<<<rows, 256, 0, (cudaStream_t) stream>>>(e, w, own, part, k, norm, eps, out);
    check("latent_combine_part");
}

}  // namespace basalt::models::mistral5
