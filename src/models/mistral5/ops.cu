// src/models/mistral5/ops.cu - the dense, recurrent and attention kernels of Nano's layers.
#include "ops.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {
__device__ __forceinline__ float f(unsigned w) {
    return __uint_as_float(w << 16);
}
__device__ __forceinline__ B bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
// Two E4M3 codes (the low bytes of a 16-bit word).
__device__ __forceinline__ float2 fp8x2(unsigned c) {
    const __half2 h(__nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(c), __NV_E4M3));
    return {__low2float(h), __high2float(h)};
}
__device__ __forceinline__ float e8(uint8_t s) {
    return __uint_as_float(unsigned(s) << 23);
}
__device__ __forceinline__ float sig(float x) {
    return 1.f / (1.f + __expf(-x));
}
__device__ __forceinline__ float relu2(float x) {
    const float z = 16 * tanhf(fmaxf(x, 0.f) / 16);
    return z * z;
}
__device__ __forceinline__ float warp(float v) {
    for (int j = 16; j > 0; j >>= 1)
        v += __shfl_down_sync(0xffffffff, v, j);
    return v;
}
__device__ float reduce(float v) {
    __shared__ float buf[32];
    const int t = threadIdx.x;
    v = warp(v);
    if (!(t & 31))
        buf[t / 32] = v;
    __syncthreads();
    if (t < 32)
        v = warp(t < blockDim.x / 32 ? buf[t] : 0.f);
    if (!t)
        buf[0] = v;
    __syncthreads();
    v = buf[0];
    __syncthreads();
    return v;
}

using H2 = unsigned;   // two 16-bit floats
__device__ __forceinline__ H2 half2_of(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ H2 bfloat2_of(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}
// d += a b on tensor cores: 16 rows, 8 columns, 16 values, FP32 sums. A thread's lane >> 2 is its row (and the one 8
// below) and its column; the rest of the lane is which of the 16 values it holds, for a and b alike.
template <bool bf16>
__device__ __forceinline__ void mma(float (&d)[4], const H2 (&a)[4], H2 b0, H2 b1) {
    if constexpr (bf16)
        asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// A window's product: a block takes 16 matrix rows, its warps the blocks of 32 columns in turn, so enough reads are under
// way for a small matrix too. Always 8 token columns (those past T are zero): a row's result does not depend on T. E4M3 codes run as FP16, each block of 32 columns on its own before its scale.
constexpr int kProductWarps = 8;
template <bool fp8>
__global__ void window_product(const uint8_t* w, const uint8_t* scale, const float* x, int ldx, float* y, int ldy,
                               int rows, int n, int T, bool act) {
    __shared__ float part[kProductWarps][32][4];
    const int row0 = blockIdx.x * 16, lane = threadIdx.x % 32, r = lane >> 2, t = lane & 3, wp = threadIdx.x / 32;
    const size_t ra = min(row0 + r, rows - 1), rb = min(row0 + r + 8, rows - 1);
    const size_t line = size_t(n) * (fp8 ? 1 : 2);
    const uint8_t *wa = w + ra * line, *wb = w + rb * line;
    const float* in = r < T ? x + size_t(r) * ldx + 8 * t : nullptr;
    float acc[4] = {0, 0, 0, 0};
    for (int b = wp; b < n / 32; b += kProductWarps) {
        H2 a[2][4], v[4] = {0, 0, 0, 0};
        if (in) {
            auto p = reinterpret_cast<const float4*>(in + b * 32);
            const float4 u0 = p[0], u1 = p[1];
            if (fp8)
                v[0] = half2_of(u0.x, u0.y), v[1] = half2_of(u0.z, u0.w), v[2] = half2_of(u1.x, u1.y), v[3] = half2_of(u1.z, u1.w);
            else
                v[0] = bfloat2_of(u0.x, u0.y), v[1] = bfloat2_of(u0.z, u0.w), v[2] = bfloat2_of(u1.x, u1.y), v[3] = bfloat2_of(u1.z, u1.w);
        }
        if constexpr (fp8) {
            const uint2 qa = reinterpret_cast<const uint2*>(wa)[b * 4 + t], qb = reinterpret_cast<const uint2*>(wb)[b * 4 + t];
            auto wide = [](unsigned c) {
                const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2(__nv_fp8x2_storage_t(c & 0xffff), __NV_E4M3);
                return *reinterpret_cast<const unsigned*>(&h);
            };
            a[0][0] = wide(qa.x), a[0][2] = wide(qa.x >> 16), a[1][0] = wide(qa.y), a[1][2] = wide(qa.y >> 16);
            a[0][1] = wide(qb.x), a[0][3] = wide(qb.x >> 16), a[1][1] = wide(qb.y), a[1][3] = wide(qb.y >> 16);
            float d[4] = {0, 0, 0, 0};
            mma<false>(d, a[0], v[0], v[1]);
            mma<false>(d, a[1], v[2], v[3]);
            const float fa = e8(scale[ra * (n / 32) + b]), fb = e8(scale[rb * (n / 32) + b]);
            acc[0] = fmaf(d[0], fa, acc[0]);
            acc[1] = fmaf(d[1], fa, acc[1]);
            acc[2] = fmaf(d[2], fb, acc[2]);
            acc[3] = fmaf(d[3], fb, acc[3]);
        } else {
            const uint4 qa = reinterpret_cast<const uint4*>(wa)[b * 4 + t], qb = reinterpret_cast<const uint4*>(wb)[b * 4 + t];
            a[0][0] = qa.x, a[0][2] = qa.y, a[1][0] = qa.z, a[1][2] = qa.w;
            a[0][1] = qb.x, a[0][3] = qb.y, a[1][1] = qb.z, a[1][3] = qb.w;
            mma<true>(acc, a[0], v[0], v[1]);
            mma<true>(acc, a[1], v[2], v[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
        part[wp][lane][i] = acc[i];
    __syncthreads();
    if (wp)
        return;
#pragma unroll
    for (int i = 0; i < 4; i++) {
#pragma unroll
        for (int j = 1; j < kProductWarps; j++)
            acc[i] += part[j][lane][i];
        const int c = 2 * t + (i & 1), row = row0 + r + (i & 2) * 4;
        if (c < T && row < rows)
            y[size_t(c) * ldy + row] = act ? relu2(acc[i]) : acc[i];
    }
}
__global__ void narrow(const float* x, int ldx, B* y, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        y[size_t(blockIdx.y) * n + i] = bf(x[size_t(blockIdx.y) * ldx + i]);
}
__global__ void widen_fp8(const uint8_t* w, const uint8_t* scale, B* y, size_t n) {
    const size_t i = (size_t(blockIdx.x) * 256 + threadIdx.x) * 2;
    if (i >= n)
        return;
    const float2 u = fp8x2(reinterpret_cast<const uint16_t*>(w)[i / 2]);
    const float s = e8(scale[i / 32]);
    y[i] = bf(u.x * s);
    y[i + 1] = bf(u.y * s);
}
__global__ void activate(float* y, int ld, int n) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        y[size_t(blockIdx.y) * ld + i] = relu2(y[size_t(blockIdx.y) * ld + i]);
}
__global__ void embeddings(const B* w, float* x, int copies) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    for (int j = 0; j < copies; j++)
        x[(t * copies + j) * H + i] = f(w[t * H + i]);
}
__global__ void mix_norm(Wide m, const float* state, float* x) {
    const float *s = state + size_t(blockIdx.x) * 3 * H, a = sig(f(m.read[0])), b = sig(f(m.read[1])),
                c = sig(f(m.read[2]));
    float v[H / 256], sum = 0;
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int i = j * 256 + threadIdx.x;
        v[j] = a * s[i] + b * s[H + i] + c * s[2 * H + i];
        sum += v[j] * v[j];
    }
    const float r = rsqrtf(reduce(sum) / H + 1.e-5f);
#pragma unroll
    for (int j = 0; j < H / 256; j++) {
        const int i = j * 256 + threadIdx.x;
        x[size_t(blockIdx.x) * H + i] = v[j] * r * f(m.norm[i]);
    }
}
__global__ void update(Wide m, float* state, const float* y, const float* z) {
    const int i = blockIdx.x * 256 + threadIdx.x, j = blockIdx.y;
    const size_t t = blockIdx.z;
    const float r = 1.f - 0.1f * sig(-f(m.retain[j]));
    float& s = state[(t * 3 + j) * H + i];
    s = r * s + 2.f * sig(f(m.write[j])) * (y[t * H + i] + (z ? z[t * H + i] : 0.f));
}
__global__ void normalize(const B* w, const B* b, const float* in, int ldx, float* out, int ldy, int n) {
    auto x = in + size_t(blockIdx.x) * ldx;
    auto y = out + size_t(blockIdx.x) * ldy;
    float mean = 0;
    if (b) {
        for (int i = threadIdx.x; i < n; i += 256)
            mean += x[i];
        mean = reduce(mean) / n;
    }
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += 256) {
        const float a = x[i] - mean;
        sum += a * a;
    }
    const float r = rsqrtf(reduce(sum) / n + (b ? 1.e-6f : 1.e-5f));
    for (int i = threadIdx.x; i < n; i += 256)
        y[i] = (x[i] - mean) * r * f(w[i]) + (b ? f(b[i]) : 0.f);
}
__global__ void add_rows(float* y, const float* a, const float* b, const float* c, size_t n) {
    const size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n)
        y[i] = a[i] + b[i] + (c ? c[i] : 0.f);
}
__global__ void join_norm(const B* w, const float* a, const float* b, const float* c, float* y) {
    const size_t at = size_t(blockIdx.x) * L;
    float v[L / 256], sum = 0;
#pragma unroll
    for (int j = 0; j < L / 256; j++) {
        const size_t i = at + j * 256 + threadIdx.x;
        v[j] = a[i] + (b ? b[i] : 0.f) + (c ? c[i] : 0.f);
        sum += v[j] * v[j];
    }
    const float r = rsqrtf(reduce(sum) / L + 1.e-5f);
#pragma unroll
    for (int j = 0; j < L / 256; j++) {
        const int i = j * 256 + threadIdx.x;
        y[at + i] = v[j] * r * f(w[i]);
    }
}
__global__ void select_experts(const float* logits, int ld, const float* bias, float* out, int T) {
    __shared__ float vals[E];
    __shared__ int ids[E];
    __shared__ float won[K];
    const int t = threadIdx.x;
    const size_t row = blockIdx.x;
    auto in = logits + row * ld;
    auto share = out + size_t(T) * L + row * K;
    auto id = reinterpret_cast<int*>(out + size_t(T) * (L + K)) + row * K;
    out[row * L + t] = in[E + t];
    if (t < L - E)
        out[row * L + E + t] = in[2 * E + t];
    const float score = sig(in[t]);
    float v = score + bias[t];
    for (int j = 0; j < K; j++) {
        vals[t] = v;
        ids[t] = t;
        __syncthreads();
        for (int k = E / 2; k; k /= 2) {
            if (t < k && vals[t + k] > vals[t]) {
                vals[t] = vals[t + k];
                ids[t] = ids[t + k];
            }
            __syncthreads();
        }
        if (ids[0] == t) {
            won[j] = score;
            id[j] = t;
            v = -INFINITY;
        }
        __syncthreads();
    }
    if (t < K) {
        float d = 0;
        for (int j = 0; j < K; j++)
            d += won[j];
        share[t] = won[t] * (3.16f / d);
    }
}
__global__ void causal(const B* wq, const B* wk, const B* wv, const float* rows, float* out) {
    const int group = blockIdx.x, i = group * 128 + threadIdx.x;
    const B* w = group < 24 ? wq + 4 * i : group < 96 ? wk + 4 * (i - 3072) : wv + 4 * (i - 12288);
    auto r = rows + size_t(blockIdx.y) * gdp_row + i;
    float y = r[0] * f(w[0]) + r[gdp_row] * f(w[1]) + r[2 * gdp_row] * f(w[2]) + r[3 * gdp_row] * f(w[3]);
    y *= sig(y);
    if (group < 96)
        y *= rsqrtf(reduce(y * y) + 1.e-6f);
    out[size_t(blockIdx.y) * gdp_width + i] = y;
}
// The recurrence of 16 value dimensions of a head: four lanes own one, each a quarter of its 128 state values, which take
// a row's decay and three reflections. Each step waits for the one before, so the rows' inputs come into shared memory
// some rows at a time.
struct Column {
    static constexpr int dims = 16, part = 32, held = 8;
    struct Held {
        float4 k[4][32];        // the row's q, then its three k
        float v[3][dims], gate[dims], beta[3], decay;
    };
    float a[part];
    int i, h, at;
    float rate, bias;
    __device__ __forceinline__ Column(Gates p, const float* state)
        : i(blockIdx.x * dims + threadIdx.x / 4), h(i / 64), at(threadIdx.x % 4 * 8), rate(expf(f(p.alog[h]))),
          bias(f(p.bias[h])) {
        auto s = reinterpret_cast<const float4*>(state + size_t(i) * 128) + at;
#pragma unroll
        for (int j = 0; j < part / 4; j++) {
            const float4 v = s[j];
            a[4 * j] = v.x, a[4 * j + 1] = v.y, a[4 * j + 2] = v.z, a[4 * j + 3] = v.w;
        }
    }
    __device__ __forceinline__ void store(float* state) const {
        auto s = reinterpret_cast<float4*>(state + size_t(i) * 128) + at;
#pragma unroll
        for (int j = 0; j < part / 4; j++)
            s[j] = {a[4 * j], a[4 * j + 1], a[4 * j + 2], a[4 * j + 3]};
    }
    // Every load of the rows is under way before the first is used.
    __device__ __forceinline__ void hold(Held* to, const float* qkv, const float* aux, int rows) const {
        const int t = threadIdx.x, d0 = i / dims * dims % 64;
        auto q = reinterpret_cast<const float4*>(t < 32 ? qkv + h * 128 : qkv + 3072 + h * 384 - 128) + t;
        auto k = reinterpret_cast<const float4*>(qkv + 3072 + h * 384 - 128) + 64 + t;
        auto v = t < 48 ? qkv + 12288 + 64 * (h * 3 + t / 16) + d0 + t % 16 : nullptr;
        auto gate = aux + h * 64 + d0 + t - 48;
        auto rest = t < 3 ? aux + 1536 + 24 + h * 3 + t : t == 3 ? aux + 1536 + h : nullptr;
        float4 in[held][2];
        float one[held], two[held];
#pragma unroll
        for (int c = 0; c < held; c++)
            if (c < rows) {
                const size_t at = size_t(c) * gdp_width, ax = size_t(c) * gdp_row;
                in[c][0] = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(q) + at)[0];
                in[c][1] = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(k) + at)[0];
                one[c] = v ? v[at] : gate[ax];
                two[c] = rest ? rest[ax] : 0.f;
            }
#pragma unroll
        for (int c = 0; c < held; c++)
            if (c < rows) {
                to[c].k[t / 32][t % 32] = in[c][0];
                to[c].k[2 + t / 32][t % 32] = in[c][1];
                if (t < 48)
                    to[c].v[t / 16][t % 16] = one[c];
                else
                    to[c].gate[t - 48] = one[c];
                if (t < 3)
                    to[c].beta[t] = sig(two[c]);
                if (t == 3) {
                    const float g = two[c] + bias;
                    to[c].decay = expf(-rate * (fmaxf(g, 0.f) + log1pf(expf(-fabsf(g)))));
                }
            }
        __syncthreads();
    }
    __device__ __forceinline__ float dot(const float4 (&k)[part / 4]) const {
        float s[4] = {0, 0, 0, 0};
#pragma unroll
        for (int j = 0; j < part / 4; j++) {
            s[0] = fmaf(k[j].x, a[4 * j], s[0]);
            s[1] = fmaf(k[j].y, a[4 * j + 1], s[1]);
            s[2] = fmaf(k[j].z, a[4 * j + 2], s[2]);
            s[3] = fmaf(k[j].w, a[4 * j + 3], s[3]);
        }
        float v = (s[0] + s[1]) + (s[2] + s[3]);
        v += __shfl_xor_sync(0xffffffff, v, 1);
        return v + __shfl_xor_sync(0xffffffff, v, 2);
    }
    __device__ __forceinline__ void read(const float4* from, float4 (&k)[part / 4]) const {
#pragma unroll
        for (int j = 0; j < part / 4; j++)
            k[j] = from[at + j];
    }
    __device__ __forceinline__ void step(const Held& x) {
#pragma unroll
        for (int j = 0; j < part; j++)
            a[j] *= x.decay;
#pragma unroll
        for (int r = 0; r < 3; r++) {
            float4 k[part / 4];
            read(x.k[1 + r], k);
            const float v = (x.v[r][i % dims] - dot(k)) * x.beta[r];
#pragma unroll
            for (int j = 0; j < part / 4; j++) {
                a[4 * j] = fmaf(k[j].x, v, a[4 * j]);
                a[4 * j + 1] = fmaf(k[j].y, v, a[4 * j + 1]);
                a[4 * j + 2] = fmaf(k[j].z, v, a[4 * j + 2]);
                a[4 * j + 3] = fmaf(k[j].w, v, a[4 * j + 3]);
            }
        }
    }
    __device__ __forceinline__ float out(const Held& x) const {
        float4 q[part / 4];
        read(x.k[0], q);
        return dot(q);
    }
};
__global__ void recur_rows(Gates p, float* state, const float* qkv, const float* aux, float* y, bool keep, int T) {
    __shared__ Column::Held held[Column::held];
    Column c(p, state);
    for (int t0 = 0; t0 < T; t0 += Column::held) {
        const int n = min(Column::held, T - t0);
        __syncthreads();
        c.hold(held, qkv + size_t(t0) * gdp_width, aux + size_t(t0) * gdp_row, n);
        for (int t = 0; t < n; t++) {
            c.step(held[t]);
            const float u = c.out(held[t]);
            if (!c.at) {
                const float gate = held[t].gate[c.i % Column::dims];
                y[size_t(t0 + t) * 1536 + c.i] = u * 0.0883883476483f * gate * sig(gate);
            }
        }
    }
    if (keep)
        c.store(state);
}
__global__ void commit_states(Commit m, int kept) {
    __shared__ Column::Held held[kWindow];
    const size_t layer = blockIdx.y;
    auto state = m.state + layer * state_width;
    Column c(m.g[layer], state);
    c.hold(held, m.qkv + layer * kWindow * gdp_width, m.rows + (layer * (3 + kWindow) + 3) * gdp_row + gdp_width, kept);
    for (int t = 0; t < kept; t++)
        c.step(held[t]);
    c.store(state);
}
__global__ void commit_rows(float* rows, int kept) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    auto r = rows + size_t(blockIdx.y) * (3 + kWindow) * gdp_row + i;
    const float a = r[size_t(kept) * gdp_row], b = r[size_t(kept + 1) * gdp_row], c = r[size_t(kept + 2) * gdp_row];
    r[0] = a;
    r[gdp_row] = b;
    r[2 * gdp_row] = c;
}
__global__ void head_norm(const B* w, float* x) {
    const int i = blockIdx.x * 64 + threadIdx.x;
    float& z = x[size_t(blockIdx.y) * 1536 + i];
    z = z * rsqrtf(reduce(z * z) / 64 + 1.e-5f) * f(w[i]);
}
// The largest of a block's 256 values, on every thread.
__device__ float largest(float v) {
    __shared__ float buf[256];
    const int t = threadIdx.x;
    buf[t] = v;
    __syncthreads();
    for (int b = 128; b; b /= 2) {
        if (t < b)
            buf[t] = fmaxf(buf[t], buf[t + b]);
        __syncthreads();
    }
    v = buf[0];
    __syncthreads();
    return v;
}
__global__ void append_rows(Bank m, const float* k, const float* v, int ldk, const float* idx, int pos) {
    const int i = threadIdx.x;
    const size_t t = blockIdx.x;
    const int c = pos + int(t);
    auto kv = (c < m.resident ? m.kv : m.far) + size_t(c) * kv_row, cell = m.idx + size_t(c) * idx_cell;
    // the scale puts the largest value in [2^7, 2^8)
    auto put = [&](const float* from, int n, uint8_t* to, uint8_t* scale) {
        const float x = i < n ? from[i] : 0.f;
        const unsigned e = max(__float_as_uint(largest(fabsf(x))) >> 23, 8u) - 7;
        if (i < n)
            to[i] = __nv_cvt_float_to_fp8(x * __uint_as_float((254 - e) << 23), __NV_SATFINITE, __NV_E4M3);
        if (!i)
            *scale = uint8_t(e);
    };
    put(k + t * ldk, 256, kv, cell + idx_row);
    put(v + t * ldk, 256, kv + 256, cell + idx_row + 1);
    put(idx + t * idx_row, idx_row, cell, cell + idx_row + 2);
}
// Eight of a cell's values, as BF16 pairs.
__device__ __forceinline__ uint4 cell8(uint2 c, float s) {
    const float2 a = fp8x2(c.x & 0xffff), b = fp8x2(c.x >> 16), d = fp8x2(c.y & 0xffff), e = fp8x2(c.y >> 16);
    return {bfloat2_of(a.x * s, a.y * s), bfloat2_of(b.x * s, b.y * s), bfloat2_of(d.x * s, d.y * s),
            bfloat2_of(e.x * s, e.y * s)};
}
// Pack each query once in the order its warp consumes it, four heads of each row side by side.
__global__ void pack_queries(const float* iq, uint4* out, int T) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * 64)
        return;
    const int h = i / 16, b = (i / 4) & 3, t = i & 3;
    const auto p = reinterpret_cast<const float4*>(iq) + 2 * i;
    const float4 a = p[0], c = p[1];
    out[(h / 4) * 64 + b * 16 + (h & 3) * 4 + t] =
        {bfloat2_of(a.x, a.y), bfloat2_of(a.z, a.w), bfloat2_of(c.x, c.y), bfloat2_of(c.z, c.w)};
}
// The index's score of every cell for T rows: 16 cells a warp, the four heads of two rows as a product's columns.
__global__ void score_index(const uint8_t* idx, const uint4* iq, const float* iw, int ldw, float* score, int ld, int n,
                            int T) {
    const int i0 = blockIdx.x * 64 + threadIdx.x / 32 * 16, lane = threadIdx.x % 32, r = lane >> 2, t = lane & 3;
    if (i0 >= n)
        return;
    const auto ca = idx + size_t(min(i0 + r, n - 1)) * idx_cell, cb = idx + size_t(min(i0 + r + 8, n - 1)) * idx_cell;
    const auto ka = reinterpret_cast<const uint2*>(ca) + t, kb = reinterpret_cast<const uint2*>(cb) + t;
    const float sa = e8(ca[idx_row + 2]), sb = e8(cb[idx_row + 2]);
    H2 a[8][4];
#pragma unroll
    for (int b = 0; b < 4; b++) {
        const uint4 u = cell8(ka[b * 4], sa), v = cell8(kb[b * 4], sb);
        a[2 * b][0] = u.x, a[2 * b][1] = v.x, a[2 * b][2] = u.y, a[2 * b][3] = v.y;
        a[2 * b + 1][0] = u.z, a[2 * b + 1][1] = v.z, a[2 * b + 1][2] = u.w, a[2 * b + 1][3] = v.w;
    }
    for (int row = 0; row < T; row += 2) {
        const int mine = row + (r >> 2);
        float d[4] = {0, 0, 0, 0};
#pragma unroll
        for (int b = 0; b < 4; b++) {
            const auto v = iq[min(mine, T - 1) * 64 + b * 16 + (r & 3) * 4 + t];
            mma<true>(d, a[2 * b], v.x, v.y);
            mma<true>(d, a[2 * b + 1], v.z, v.w);
        }
        // a thread has heads 2 (t & 1) and the next of row t >> 1
        const int to = row + (t >> 1);
        const auto weights = iw + size_t(min(to, T - 1)) * ldw + 2 * (t & 1);
        const float w0 = weights[0], w1 = weights[1];
        float u = fmaxf(d[0], 0.f) * w0 + fmaxf(d[1], 0.f) * w1, v = fmaxf(d[2], 0.f) * w0 + fmaxf(d[3], 0.f) * w1;
        u += __shfl_xor_sync(0xffffffff, u, 1);
        v += __shfl_xor_sync(0xffffffff, v, 1);
        if ((t & 1) || to >= T)
            continue;
        if (i0 + r < n)
            score[size_t(to) * ld + i0 + r] = u;
        if (i0 + r + 8 < n)
            score[size_t(to) * ld + i0 + r + 8] = v;
    }
}
// The kSelect highest scores of a row, ties to the earlier cell, the cells written in order (a row of at most kSelect cells
// takes them all): the threshold by a radix select of the scores' order-preserving keys, 11 bits then 7 per pass, then the cells
// above it and the first ties. A long row among few is split in two stages so that more blocks work on it: each block
// takes the kSelect best of a chunk of the row, one block the kSelect best of those candidates. A cell among the row's
// best is among its chunk's, and the candidates stay in cell order, so both ways give the same cells in the same order.
constexpr int kTopThreads = 1024, kTopChunkCells = 32768, kTopMaxChunks = 64;
__device__ __forceinline__ uint32_t order_key(float f) {
    const unsigned u = __float_as_uint(f + 0.f);
    return u >> 31 ? ~u : u | 0x80000000u;
}
constexpr int kCandidates = 2 * kSelect;
struct TopShared {
    uint32_t hist[2048];
    uint32_t keys[kCandidates];
    int indices[kCandidates];
    uint32_t size;   // all keys at or above this pass's threshold prefix
    uint32_t prefix, want;
    uint32_t counts[kTopThreads / 32];
};
// The `take` of the n elements that rank first (a larger key first, the lower index on a tie): out(rank, i) for each,
// ranks in index order. elem(i, key) gives an element's key, or false for a hole.
template <class Elem, class Out>
__device__ __forceinline__ void top_select(TopShared& sm, int64_t n, uint32_t take, Elem elem, Out out) {
    constexpr unsigned full = 0xffffffffu;
    static_assert(kTopThreads == 32 * 32);
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint32_t pre = 0, mask = 0, want = take;
    int local = 0;   // zero until the candidate list fits in shared memory
    const unsigned lt = (1u << lane) - 1u;
    for (int shift = 21; shift >= 0; shift -= 7) {
        const int bins = shift == 21 ? 2048 : 128;
        for (int b = threadIdx.x; b < bins; b += kTopThreads)
            sm.hist[b] = 0;
        __syncthreads();
        const int limit = local ? local : int(n);
#pragma unroll 4
        for (int i = threadIdx.x; i < limit; i += kTopThreads) {
            uint32_t k;
            if (local)
                k = sm.keys[i];
            else if (!elem(i, k))
                continue;
            if ((k & mask) == pre) {
                const unsigned digit = (k >> shift) & (bins - 1);
                const unsigned peers = __match_any_sync(__activemask(), digit);
                if (__ffs(peers) == lane + 1)
                    atomicAdd(&sm.hist[digit], __popc(peers));
            }
        }
        __syncthreads();
        // Sum the bins in descending order. Two bins per thread, with the first two warps refining.
        const int hi = bins - 1 - int(threadIdx.x) * 2;
        const uint32_t a = hi >= 0 ? sm.hist[hi] : 0;
        const uint32_t b = hi >= 0 ? sm.hist[hi - 1] : 0;
        const uint32_t count = a + b;
        const unsigned total = __reduce_add_sync(full, count);
        if (!lane)
            sm.counts[w] = total;
        __syncthreads();
        const unsigned prior = __reduce_add_sync(full, lane < w ? sm.counts[lane] : 0u);
        unsigned end = count;
#pragma unroll
        for (int i = 1; i < 32; i *= 2) {
            const unsigned x = __shfl_up_sync(full, end, i);
            if (lane >= i)
                end += x;
        }
        end += prior;
        if (end >= want && end - count < want) {
            const bool first = end - b >= want;
            sm.prefix = pre | uint32_t(first ? hi : hi - 1) << shift;
            sm.size = take - want + (first ? end - b : end);
            sm.want = want - (first ? end - count : end - b);
        }
        __syncthreads();
        pre = sm.prefix;
        want = sm.want;
        mask = ~0u << shift;
        // Once every possible winner fits, narrow the threshold on shared keys. Preserve cell order for ties.
        const int compact = int(sm.size);
        if (shift && (local || compact > kCandidates))
            continue;
        unsigned base = 0, ties = 0;
        for (int c0 = 0; c0 < limit; c0 += kTopThreads) {
            const int i = c0 + threadIdx.x;
            uint32_t k = 0;
            bool valid = i < limit;
            if (valid && local)
                k = sm.keys[i];
            else if (valid)
                valid = elem(i, k);
            const bool above = valid && (shift ? k >= pre : k > pre);
            const bool tie = valid && !shift && k == pre;
            const unsigned ab = __ballot_sync(full, above), tb = __ballot_sync(full, tie);
            if (lane == 0)
                sm.counts[w] = __popc(ab) | (unsigned(__popc(tb)) << 16);
            __syncthreads();
            const unsigned cw = sm.counts[lane];
            const unsigned before = __reduce_add_sync(full, lane < w ? cw : 0u);
            const unsigned all = __reduce_add_sync(full, cw);
            __syncthreads();
            const unsigned eq = (before >> 16) + __popc(tb & lt);
            if (above || (tie && eq < want - ties)) {
                const int rank = int(base + (before & 0xffffu) + __popc(ab & lt) + min(eq, want - ties));
                if (shift) {
                    sm.keys[rank] = k;
                    sm.indices[rank] = i;
                } else {
                    out(rank, local ? sm.indices[i] : i);
                }
            }
            const unsigned keep = min(all >> 16, want - ties);
            base += (all & 0xffffu) + keep;
            ties += keep;
            if (base == (shift ? unsigned(compact) : take))
                break;
        }
        __syncthreads();
        local = compact;
    }
}
// Block per row, the row whole.
__global__ void __launch_bounds__(kTopThreads) select_top(const float* scores, int ld, int* out, int pos) {
    const int row = blockIdx.x;
    const int64_t n = pos + row + 1;
    int* cells = out + size_t(row) * kSelect;
    if (n <= kSelect) {
        for (int i = threadIdx.x; i < kSelect; i += kTopThreads)
            cells[i] = i;
        return;
    }
    const float* s = scores + size_t(row) * ld;
    __shared__ TopShared sm;
    top_select(sm, n, kSelect, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
               [&](int rank, int64_t i) { cells[rank] = int(i); });
}
// Grid (chunk, row): the best of the chunk's cells as (key, cell) in cell order, and how many.
__global__ void __launch_bounds__(kTopThreads) select_chunk(const float* scores, int ld, int pos, int chunk, int chunks,
                                                           uint64_t* cand, int* count) {
    const int c = blockIdx.x, row = blockIdx.y;
    const int64_t n = pos + row + 1, c0 = int64_t(c) * chunk;
    if (n <= kSelect || c0 >= n)
        return;
    const int64_t m = min(int64_t(chunk), n - c0);
    const uint32_t take = uint32_t(min(int64_t(kSelect), m));
    const float* s = scores + size_t(row) * ld + c0;
    uint64_t* o = cand + (size_t(row) * chunks + c) * kSelect;
    if (threadIdx.x == 0)
        count[size_t(row) * chunks + c] = int(take);
    __shared__ TopShared sm;
    top_select(sm, m, take, [&](int64_t i, uint32_t& k) { k = order_key(s[i]); return true; },
               [&](int rank, int64_t i) { o[rank] = uint64_t(order_key(s[i])) << 32 | uint32_t(c0 + i); });
}
// Block per row: the best of its chunks' candidates.
__global__ void __launch_bounds__(kTopThreads) select_merge(int* out, int pos, int chunk, int chunks, const uint64_t* cand,
                                                           const int* count) {
    const int row = blockIdx.x;
    const int64_t n = pos + row + 1;
    int* cells = out + size_t(row) * kSelect;
    if (n <= kSelect) {
        for (int i = threadIdx.x; i < kSelect; i += kTopThreads)
            cells[i] = i;
        return;
    }
    const int used = int((n + chunk - 1) / chunk);
    const uint64_t* cr = cand + size_t(row) * chunks * kSelect;
    const int* nr = count + size_t(row) * chunks;
    __shared__ TopShared sm;
    top_select(sm, int64_t(used) * kSelect, kSelect,
               [&](int64_t i, uint32_t& k) {
                   const int c = int(i / kSelect), j = int(i - int64_t(c) * kSelect);
                   if (j >= nr[c])
                       return false;
                   k = uint32_t(cr[i] >> 32);
                   return true;
               },
               [&](int rank, int64_t i) { cells[rank] = int(cr[i] & 0xffffffffu); });
}
// 128 cells of a row against its 16 heads: cells are the product's rows, heads its columns.
__global__ void score_cells_kernel(Bank m, const float* qs, int ldq, const int* sel, float* scores, int pos,
                                   const uint8_t* near) {
    const size_t row = blockIdx.x;
    const int n = min(pos + int(row) + 1, kSelect), lane = threadIdx.x % 32, r = lane >> 2, t = lane & 3;
    for (int half = 0; half < 2; half++) {
        const int i0 = blockIdx.y * 128 + threadIdx.x / 32 * 32 + half * 16;
        if (i0 >= n)
            return;
        const int ia = min(i0 + r, n - 1), ib = min(i0 + r + 8, n - 1);
        const size_t ca = sel ? sel[row * kSelect + ia] : ia, cb = sel ? sel[row * kSelect + ib] : ib;
        auto ka = reinterpret_cast<const uint2*>(near ? near + (row * kSelect + ia) * kv_row : m.kv + ca * kv_row) + t;
        auto kb = reinterpret_cast<const uint2*>(near ? near + (row * kSelect + ib) * kv_row : m.kv + cb * kv_row) + t;
        const float sa = e8(m.idx[ca * idx_cell + idx_row]), sb = e8(m.idx[cb * idx_cell + idx_row]);
        float d[2][4] = {};
#pragma unroll
        for (int b = 0; b < 8; b++) {
            const uint4 qa = cell8(ka[b * 4], sa), qb = cell8(kb[b * 4], sb);
            const H2 a0[4] = {qa.x, qb.x, qa.y, qb.y}, a1[4] = {qa.z, qb.z, qa.w, qb.w};
#pragma unroll
            for (int c = 0; c < 2; c++) {
                auto p = reinterpret_cast<const float4*>(qs + row * ldq + (c * 8 + r) * 256 + b * 32 + t * 8);
                const float4 u0 = p[0], u1 = p[1];
                mma<true>(d[c], a0, bfloat2_of(u0.x, u0.y), bfloat2_of(u0.z, u0.w));
                mma<true>(d[c], a1, bfloat2_of(u1.x, u1.y), bfloat2_of(u1.z, u1.w));
            }
        }
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const int i = i0 + r + (j & 2) * 4, h = c * 8 + 2 * t + (j & 1);
                if (i < n)
                    scores[(row * 16 + h) * kSelect + i] = d[c][j] * (1.f / 16);
            }
    }
}
// A head's scores become its shares in FP16, over their largest one, at the start of its line; their sum follows them.
__global__ void shares(float* scores, int pos) {
    __shared__ float mx[256];
    const int t = threadIdx.x, n = min(pos + int(blockIdx.y) + 1, kSelect);
    auto score = scores + (size_t(blockIdx.y) * 16 + blockIdx.x) * kSelect;
    float v[kSelect / 256], top = -INFINITY;
#pragma unroll
    for (int j = 0; j < kSelect / 256; j++) {
        const int i = j * 256 + t;
        v[j] = i < n ? score[i] : -INFINITY;
        top = fmaxf(top, v[j]);
    }
    mx[t] = top;
    __syncthreads();
    for (int b = 128; b; b /= 2) {
        if (t < b)
            mx[t] = fmaxf(mx[t], mx[t + b]);
        __syncthreads();
    }
    const float most = mx[0];
    float z = 0;
#pragma unroll
    for (int j = 0; j < kSelect / 256; j++) {
        const half h = __float2half_rn(expf(v[j] - most));
        reinterpret_cast<half*>(score)[j * 256 + t] = h;
        z += __half2float(h);
    }
    z = reduce(z);
    if (!t)
        score[kSelect / 2] = z;
}
// A row's values by its heads' shares: the value's dimensions are the product's rows, heads its columns, cells the sum.
__global__ void pool(Bank m, const int* sel, const float* scores, float* y, int pos, const uint8_t* near) {
    __shared__ __align__(16) half tile[32][256];
    const size_t row = blockIdx.x;
    const int t = threadIdx.x, lane = t % 32, r = lane >> 2, u = lane & 3, dim0 = t / 32 * 32;
    const int n = min(pos + int(row) + 1, kSelect);
    float d[2][2][4] = {};
    for (int i0 = 0; i0 < n; i0 += 32) {
        __syncthreads();
        // 32 cells of 256 values: a thread brings 32 of them
        const int at = i0 + t / 8;
        if (at < n) {
            const size_t cell = sel ? sel[row * kSelect + at] : at;
            const auto v = reinterpret_cast<const uint16_t*>((near ? near + (row * kSelect + at) * kv_row : m.kv + cell * kv_row) +
                                                             256 + (t % 8) * 32);
            const float s = e8(m.idx[cell * idx_cell + idx_row + 1]);
#pragma unroll
            for (int j = 0; j < 16; j++) {
                const float2 u = fp8x2(v[j]);
                reinterpret_cast<H2*>(&tile[t / 8][(t % 8) * 32])[j] = half2_of(u.x * s, u.y * s);
            }
        }
        __syncthreads();
#pragma unroll
        for (int k0 = 0; k0 < 32; k0 += 16) {
            if (i0 + k0 >= n)
                break;
            const int c0 = k0 + 2 * u, c1 = c0 + 8;
            H2 b[2][2];
#pragma unroll
            for (int c = 0; c < 2; c++) {
                auto line = reinterpret_cast<const unsigned*>(scores + (row * 16 + c * 8 + r) * kSelect);
                b[c][0] = line[(i0 + c0) / 2];
                b[c][1] = line[(i0 + c1) / 2];
            }
            // cells past the row's last hold another row's values; their shares are zero, but theirs may not be finite
            auto pair = [&](int c, int dim) -> H2 {
                const unsigned lo = i0 + c < n ? __half_as_ushort(tile[c][dim]) : 0u;
                const unsigned hi = i0 + c + 1 < n ? __half_as_ushort(tile[c + 1][dim]) : 0u;
                return lo | hi << 16;
            };
#pragma unroll
            for (int j = 0; j < 2; j++) {
                const int da = dim0 + j * 16 + r, db = da + 8;
                const H2 a[4] = {pair(c0, da), pair(c0, db), pair(c1, da), pair(c1, db)};
                mma<false>(d[j][0], a, b[0][0], b[0][1]);
                mma<false>(d[j][1], a, b[1][0], b[1][1]);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
#pragma unroll
        for (int c = 0; c < 2; c++)
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const int h = c * 8 + 2 * u + (i & 1), dim = dim0 + j * 16 + r + (i & 2) * 4;
                y[row * 4096 + h * 256 + dim] = d[j][c][i] / scores[(row * 16 + h) * kSelect + kSelect / 2];
            }
}
__global__ void pack4(const B* head, uint8_t* codes, B* scales) {
    const size_t block = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const float x = f(head[block * 32 + lane]);
    float m = fabsf(x);
    for (int j = 16; j; j >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, j));
    const float s = f(bf(m / 7.f));
    const int q = s > 0 ? max(-8, min(7, int(rintf(x / s)))) : 0;
    const int hi = __shfl_down_sync(0xffffffff, q, 1);
    if (!(lane & 1))
        codes[block * 16 + lane / 2] = uint8_t((q & 15) | (hi & 15) << 4);
    if (!lane)
        scales[block] = bf(s);
}
__global__ void dot4(const uint8_t* codes, const B* scales, const float* x, float* y) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    float s = 0;
    for (int b = lane; b < H / 32; b += 32) {
        const size_t at = size_t(row) * (H / 32) + b;
        const uint4 q = reinterpret_cast<const uint4*>(codes)[at];
        const unsigned a[4] = {q.x, q.y, q.z, q.w};
        float d = 0;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            auto p = reinterpret_cast<const float4*>(x + b * 32 + i * 8);
            const float4 u = p[0], v = p[1];
            const float z[8] = {u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 8; j++)
                d = fmaf(float(int(a[i] << (28 - 4 * j)) >> 28), z[j], d);
        }
        s = fmaf(d, f(scales[at]), s);
    }
    s = warp(s);
    if (!lane)
        y[row] = s;
}
} // namespace

void project(const Mat& m, const float* x, int ldx, float* y, int ldy, int T, bool act, const Gemm& g, cudaStream_t s) {
    if (T <= kWindow) {
        auto w = static_cast<const uint8_t*>(m.w);
        if (m.scale)
            window_product<true><<<(m.rows + 15) / 16, 32 * kProductWarps, 0, s>>>(w, m.scale, x, ldx, y, ldy, m.rows, m.cols, T, act);
        else
            window_product<false><<<(m.rows + 15) / 16, 32 * kProductWarps, 0, s>>>(w, nullptr, x, ldx, y, ldy, m.rows, m.cols, T, act);
        return;
    }
    narrow<<<dim3((m.cols + 255) / 256, T), 256, 0, s>>>(x, ldx, g.x, m.cols);
    const int tile = m.scale ? int(Gemm::weight_values / m.cols) : m.rows;
    const float one = 1, zero = 0;
    for (int r = 0; r < m.rows; r += tile) {
        const Mat part = m.slice(r, std::min(tile, m.rows - r));
        const void* w = part.w;
        if (m.scale) {
            const size_t n = size_t(part.rows) * m.cols;
            widen_fp8<<<unsigned((n + 511) / 512), 256, 0, s>>>(static_cast<const uint8_t*>(part.w), part.scale, g.w, n);
            w = g.w;
        }
        if (cublasGemmEx(g.blas, CUBLAS_OP_T, CUBLAS_OP_N, part.rows, T, m.cols, &one, w, CUDA_R_16BF, m.cols, g.x,
                         CUDA_R_16BF, m.cols, &zero, y + r, CUDA_R_32F, ldy, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("prompt product failed");
    }
    if (act)
        activate<<<dim3((m.rows + 255) / 256, T), 256, 0, s>>>(y, ldy, m.rows);
}
void embed_wide(const B* w, float* x, int T, cudaStream_t s) {
    embeddings<<<dim3(H / 256, T), 256, 0, s>>>(w, x, 3);
}
__global__ void float_rows(const float* w, float* x) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    const size_t t = blockIdx.y;
    for (int j = 0; j < 3; j++)
        x[(t * 3 + j) * H + i] = w[t * H + i];
}
void embed_rows(const float* w, float* x, int T, cudaStream_t s) {
    float_rows<<<dim3(H / 256, T), 256, 0, s>>>(w, x);
}
void embed_plain(const B* w, float* x, int T, cudaStream_t s) {
    embeddings<<<dim3(H / 256, T), 256, 0, s>>>(w, x, 1);
}
void read_norm(Wide m, const float* state, float* x, int T, cudaStream_t s) {
    mix_norm<<<T, 256, 0, s>>>(m, state, x);
}
void write(Wide m, float* state, const float* y, const float* z, int T, cudaStream_t s) {
    update<<<dim3(H / 256, 3, T), 256, 0, s>>>(m, state, y, z);
}
void norm(const B* w, const B* b, const float* x, int ldx, float* y, int ldy, int n, int T, cudaStream_t s) {
    normalize<<<T, 256, 0, s>>>(w, b, x, ldx, y, ldy, n);
}
void add(float* y, const float* a, const float* b, const float* c, int n, int T, cudaStream_t s) {
    const size_t all = size_t(n) * T;
    add_rows<<<unsigned((all + 255) / 256), 256, 0, s>>>(y, a, b, c, all);
}
void route(const float* logits, int ld, const float* bias, float* out, int T, cudaStream_t s) {
    select_experts<<<T, E, 0, s>>>(logits, ld, bias, out, T);
}
void join(const B* w, const float* a, const float* b, const float* c, float* y, int T, cudaStream_t s) {
    join_norm<<<T, 256, 0, s>>>(w, a, b, c, y);
}
void conv(const B* q, const B* k, const B* v, const float* rows, float* out, int T, cudaStream_t s) {
    causal<<<dim3(gdp_width / 128, T), 128, 0, s>>>(q, k, v, rows, out);
}
void recur(Gates p, float* state, const float* qkv, const float* aux, float* y, bool keep, int T, cudaStream_t s) {
    recur_rows<<<1536 / Column::dims, 4 * Column::dims, 0, s>>>(p, state, qkv, aux, y, keep, T);
    head_norm<<<dim3(24, T), 64, 0, s>>>(p.norm, y);
}
void commit(const Commit& m, int kept, cudaStream_t s) {
    commit_states<<<dim3(1536 / Column::dims, Commit::layers), 4 * Column::dims, 0, s>>>(m, kept);
    commit_rows<<<dim3(gdp_width / 256, Commit::layers), 256, 0, s>>>(m.rows, kept);
}
void append(Bank m, const float* k, const float* v, int ldk, const float* idx, int pos, int T, cudaStream_t s) {
    append_rows<<<T, 256, 0, s>>>(m, k, v, ldk, idx, pos);
}
void pack_index_queries(const float* iq, B* packed, int T, cudaStream_t s) {
    pack_queries<<<(T + 3) / 4, 256, 0, s>>>(iq, reinterpret_cast<uint4*>(packed), T);
}
void score_cells(Bank m, const B* packed, const float* iw, int ldw, float* score, int ld, int pos, int T,
                 cudaStream_t s) {
    const int n = pos + T;
    score_index<<<(n + 63) / 64, 128, 0, s>>>(m.idx, reinterpret_cast<const uint4*>(packed), iw, ldw, score, ld, n, T);
}
// A decode window needs few blocks in its merge. A prompt spreads the longer scans across more blocks.
static int top_chunks(int rows, int64_t cells) {
    static const int sms = [] {
        int d = 0, n = 0;
        cudaGetDevice(&d);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d);
        return n;
    }();
    const int64_t by_cells = (cells + kTopChunkCells - 1) / kTopChunkCells;
    const int blocks = rows > kWindow ? 3 * sms : sms;
    return int(std::max<int64_t>(1, std::min<int64_t>({by_cells, blocks / std::max(rows, 1), kTopMaxChunks})));
}
size_t select_scratch_bytes(int rows) {
    return size_t(rows) * kTopMaxChunks * (kSelect * sizeof(uint64_t) + sizeof(int)) + 256;
}
void select_cells(const float* score, int ld, int* cells, int pos, int T, void* scratch, size_t scratch_bytes, cudaStream_t s) {
    const int chunks = top_chunks(T, int64_t(pos) + T);
    if (chunks < 2 || size_t(T) * chunks * (kSelect * sizeof(uint64_t) + sizeof(int)) > scratch_bytes) {
        select_top<<<T, kTopThreads, 0, s>>>(score, ld, cells, pos);
        return;
    }
    const int chunk = int(((int64_t(pos) + T + chunks - 1) / chunks + 1023) / 1024 * 1024);
    auto* cand = static_cast<uint64_t*>(scratch);
    auto* count = reinterpret_cast<int*>(cand + size_t(T) * chunks * kSelect);
    select_chunk<<<dim3(chunks, T), kTopThreads, 0, s>>>(score, ld, pos, chunk, chunks, cand, count);
    select_merge<<<T, kTopThreads, 0, s>>>(cells, pos, chunk, chunks, cand, count);
}
// A warp a cell: many reads in flight, so cells in host memory come at the link's rate.
__global__ void gather_cells(Bank m, const int* sel, uint8_t* near, int pos) {
    const int row = blockIdx.x, j = blockIdx.y * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (j >= min(pos + row + 1, kSelect))
        return;
    const size_t at = size_t(row) * kSelect + j;
    const int c = sel[at];
    reinterpret_cast<uint4*>(near + at * kv_row)[lane] =
        reinterpret_cast<const uint4*>((c < m.resident ? m.kv : m.far) + size_t(c) * kv_row)[lane];
}
void gather(Bank m, const int* cells, uint8_t* near, int pos, int T, cudaStream_t s) {
    gather_cells<<<dim3(T, kSelect / 8), 256, 0, s>>>(m, cells, near, pos);
}
void attend(Bank m, const float* q, int ldq, const int* cells, float* score, float* y, int pos, int T, cudaStream_t s,
            const uint8_t* near) {
    const int n = std::min(pos + T, kSelect);
    score_cells_kernel<<<dim3(T, (n + 127) / 128), 128, 0, s>>>(m, q, ldq, cells, score, pos, near);
    shares<<<dim3(16, T), 256, 0, s>>>(score, pos);
    pool<<<T, 256, 0, s>>>(m, cells, score, y, pos, near);
}
void pack_head_tile(const Mat& m, uint8_t* codes, B* scales, B* tmp, cudaStream_t s) {
    if (m.scale) widen_fp8<<<m.rows * (H / 512), 256, 0, s>>>(static_cast<const uint8_t*>(m.w), m.scale, tmp, size_t(m.rows) * H);
    pack4<<<m.rows * (H / 256), 256, 0, s>>>(m.scale ? tmp : static_cast<const B*>(m.w), codes, scales);
}
void head4(const uint8_t* codes, const B* scales, const float* x, float* logits, cudaStream_t s) {
    dot4<<<V / 4, 128, 0, s>>>(codes, scales, x, logits);
}
} // namespace basalt::models::mistral5
