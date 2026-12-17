// src/models/mistral5/cpu_experts.cpp - AVX2 rows for Nano's MXFP4 experts and the threads that run them.
#include "cpu_experts.hpp"
#include "ops.hpp"
#include "basalt/platform/cpu.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <immintrin.h>

namespace basalt::models::mistral5 {
namespace {
// 32 weights in halves, as 16-bit integers.
inline void decode(const uint8_t* p, __m256i& a, __m256i& b) {
    const __m128i table = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i mask = _mm_set1_epi8(15), c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i lo = _mm_and_si128(c, mask), hi = _mm_and_si128(_mm_srli_epi16(c, 4), mask);
    a = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(table, _mm_unpacklo_epi8(lo, hi)));
    b = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(table, _mm_unpackhi_epi8(lo, hi)));
}
inline float total(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
}
template <int N>
void rows_of(const uint8_t* codes, const uint8_t* scales, int n, const int16_t* const* q, const float* const* qs,
             float* const* out, int r0, int r1) {
    const int blocks = n / 32;
    const __m256i halve = _mm256_set1_epi32(1);   // the codes are in halves: one step off the exponent
    for (int r = r0; r < r1; r++) {
        auto c = codes + size_t(r) * n / 2;
        auto s = scales + size_t(r) * blocks;
        _mm_prefetch(reinterpret_cast<const char*>(c + 2 * size_t(n)), _MM_HINT_T0);
        __m256 acc[N];
        for (int t = 0; t < N; t++)
            acc[t] = _mm256_setzero_ps();
        for (int b0 = 0; b0 < blocks; b0 += 8) {
            const __m256i e = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s + b0)));
            const __m256 f = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_sub_epi32(e, halve), 23));
            alignas(32) float g[N][8];
            for (int t = 0; t < N; t++)
                _mm256_store_ps(g[t], _mm256_mul_ps(f, _mm256_loadu_ps(qs[t] + b0)));
            for (int j = 0; j < 8; j++) {
                const int b = b0 + j;
                __m256i w0, w1;
                decode(c + size_t(b) * 16, w0, w1);
                _mm_prefetch(reinterpret_cast<const char*>(c + size_t(b) * 16 + 1024), _MM_HINT_T0);
                for (int t = 0; t < N; t++) {
                    auto x = reinterpret_cast<const __m256i*>(q[t] + size_t(b) * 32);
                    const __m256i d = _mm256_add_epi32(_mm256_madd_epi16(w0, _mm256_loadu_si256(x)),
                                                       _mm256_madd_epi16(w1, _mm256_loadu_si256(x + 1)));
                    acc[t] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(d), _mm256_broadcast_ss(&g[t][j]), acc[t]);
                }
            }
        }
        for (int t = 0; t < N; t++)
            out[t][r] = total(acc[t]);
    }
}
} // namespace

void quantize_row(const float* x, int n, int16_t* q, float* scale) {
    const __m256 sign = _mm256_set1_ps(-0.f);
    for (int b = 0; b < n / 32; b++, x += 32, q += 32) {
        __m256 v[4], m = _mm256_setzero_ps();
        for (int i = 0; i < 4; i++) {
            v[i] = _mm256_loadu_ps(x + 8 * i);
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, v[i]));
        }
        alignas(32) float a[8];
        _mm256_store_ps(a, m);
        const float top = *std::max_element(a, a + 8);
        scale[b] = top / 32767.f;
        const __m256 k = _mm256_set1_ps(top > 1e-30f ? 32767.f / top : 0.f);
        for (int i = 0; i < 2; i++) {
            const __m256i p = _mm256_packs_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v[2 * i], k)),
                                                 _mm256_cvtps_epi32(_mm256_mul_ps(v[2 * i + 1], k)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(q + 16 * i), _mm256_permute4x64_epi64(p, 0xd8));
        }
    }
}
void expert_rows(const uint8_t* codes, const uint8_t* scales, int n, int N, const int16_t* const* q,
                 const float* const* qs, float* const* out, int r0, int r1) {
    switch (N) {
    case 1: return rows_of<1>(codes, scales, n, q, qs, out, r0, r1);
    case 2: return rows_of<2>(codes, scales, n, q, qs, out, r0, r1);
    case 3: return rows_of<3>(codes, scales, n, q, qs, out, r0, r1);
    default: return rows_of<4>(codes, scales, n, q, qs, out, r0, r1);
    }
}
// (16 tanh(max(x, 0) / 16))^2, tanh as 1 - 2 / (e^2z + 1) = e1 / (e1 + 2) with e1 = e^2z - 1.
void expert_activate(float* x, int n) {
    const __m256 zero = _mm256_setzero_ps(), one = _mm256_set1_ps(1.f), two = _mm256_set1_ps(2.f);
    for (int i = 0; i < n; i += 8) {
        // 2z = x / 8, up to where tanh is 1
        const __m256 y = _mm256_min_ps(_mm256_mul_ps(_mm256_max_ps(_mm256_loadu_ps(x + i), zero), _mm256_set1_ps(0.125f)),
                                       _mm256_set1_ps(20.f));
        // y = k ln2 + r; e^y - 1 = 2^k (e^r - 1) + (2^k - 1)
        const __m256 k = _mm256_round_ps(_mm256_mul_ps(y, _mm256_set1_ps(1.44269504088896341f)),
                                         _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), y);
        r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.42860682030941723e-6f), r);
        __m256 p = _mm256_set1_ps(1.f / 5040);
        for (float c : {1.f / 720, 1.f / 120, 1.f / 24, 1.f / 6, 0.5f, 1.f})
            p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(c));
        p = _mm256_mul_ps(p, r);
        const __m256 pow2 = _mm256_castsi256_ps(
            _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k), _mm256_set1_epi32(127)), 23));
        const __m256 e1 = _mm256_fmadd_ps(pow2, p, _mm256_sub_ps(pow2, one));
        const __m256 t = _mm256_mul_ps(_mm256_set1_ps(16.f), _mm256_div_ps(e1, _mm256_add_ps(e1, two)));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(t, t));
    }
}

CpuExperts::CpuExperts(int workers) {
    const auto cores = kernels::cpu::physical_cores(true);
    for (int i = 0; i < workers; i++) {
        threads_.emplace_back([this] { loop(); });
        if (!cores.empty())
            platform::pin_thread_to_cpus(threads_.back(), {cores[size_t(i) % cores.size()]});
    }
}
CpuExperts::~CpuExperts() {
    {
        std::lock_guard<std::mutex> lock(gate_);
        stop_ = true;
    }
    wake_.notify_all();
    for (auto& t : threads_)
        t.join();
}
void CpuExperts::loop() {
    uint64_t seen = 0;
    auto idle = std::chrono::steady_clock::now();
    for (;;) {
        uint64_t round = claim_.load(std::memory_order_acquire) >> round_shift;
        if (round == seen) {
            if (stop_)
                return;
            for (int i = 0; i < 64; i++)
                _mm_pause();
            if (std::chrono::steady_clock::now() - idle > std::chrono::milliseconds(20)) {
                std::unique_lock<std::mutex> lock(gate_);
                sleepers_++;
                wake_.wait(lock, [&] { return stop_ || claim_.load() >> round_shift != seen; });
                sleepers_--;
                idle = std::chrono::steady_clock::now();
            }
            continue;
        }
        drain(round);
        seen = round;
        idle = std::chrono::steady_clock::now();
    }
}
// Tasks are the up parts of every unit, then their down parts. A claim names its round, so a late thread takes nothing.
void CpuExperts::drain(uint64_t round) {
    constexpr uint32_t ups = I / up_rows, downs = L / down_rows;
    for (;;) {
        uint64_t c = claim_.load(std::memory_order_acquire);
        const uint32_t i = uint32_t(c & index_mask);
        if (c >> round_shift != round || i >= (c >> total_shift & index_mask))
            return;
        if (!claim_.compare_exchange_weak(c, c + 1, std::memory_order_acq_rel))
            continue;
        const uint32_t n = uint32_t(units_.size());
        if (i < n * ups) {
            up(units_[i / ups], int(i / ups), int(i % ups));
        } else {
            const uint32_t u = (i - n * ups) / downs;
            while (left_[u].load(std::memory_order_acquire) > 0)
                _mm_pause();
            down(units_[u], int((i - n * ups) % downs));
        }
        done_.fetch_add(1, std::memory_order_acq_rel);
    }
}
void CpuExperts::up(const Unit& u, int unit, int part) {
    const auto& g = (*groups_)[size_t(u.group)];
    const int r0 = part * up_rows;
    auto mid = [&](int t) { return mid_.data() + size_t(u.pair + t) * I; };
    for (int r = r0; r < r0 + up_rows; r += up_step)
        for (int at = 0; at < u.n; at += tile) {
            const int N = std::min(tile, u.n - at);
            const int16_t* q[tile];
            const float* qs[tile];
            float* out[tile];
            for (int t = 0; t < N; t++) {
                const size_t row = size_t(g.slot[size_t(at + t)] / K);
                q[t] = qx_.data() + row * L;
                qs[t] = sx_.data() + row * (L / 32);
                out[t] = mid(at + t);
            }
            expert_rows(u.w, u.w + size_t(I) * L / 2, L, N, q, qs, out, r, r + up_step);
        }
    for (int t = 0; t < u.n; t++) {
        const size_t p = size_t(u.pair + t);
        expert_activate(mid(t) + r0, up_rows);
        quantize_row(mid(t) + r0, up_rows, qmid_.data() + p * I + r0, smid_.data() + p * (I / 32) + r0 / 32);
    }
    left_[size_t(unit)].fetch_sub(1, std::memory_order_acq_rel);
}
void CpuExperts::down(const Unit& u, int part) {
    auto* w = u.w + expert_bytes / 2;
    for (int r = part * down_rows; r < (part + 1) * down_rows; r += down_step)
        for (int at = 0; at < u.n; at += tile) {
            const int N = std::min(tile, u.n - at);
            const int16_t* q[tile];
            const float* qs[tile];
            float* out[tile];
            for (int t = 0; t < N; t++) {
                const size_t p = size_t(u.pair + at + t);
                q[t] = qmid_.data() + p * I;
                qs[t] = smid_.data() + p * (I / 32);
                out[t] = out_.data() + p * L;
            }
            expert_rows(w, w + size_t(I) * L / 2, I, N, q, qs, out, r, r + down_step);
        }
}
void CpuExperts::start(const float* x, int T, const std::vector<CpuGroup>& groups) {
    groups_ = &groups;
    rows_ = T;
    units_.clear();
    int pairs = 0;
    for (size_t g = 0; g < groups.size(); g++) {
        units_.push_back({groups[g].w, int(g), int(groups[g].slot.size()), pairs});
        pairs += units_.back().n;
    }
    auto room = [](auto& v, size_t n) {
        if (v.size() < n)
            v.resize(n + n / 4);
    };
    room(qx_, size_t(T) * L);
    room(sx_, size_t(T) * L / 32);
    room(mid_, size_t(pairs) * I);
    room(qmid_, size_t(pairs) * I);
    room(smid_, size_t(pairs) * I / 32);
    room(out_, size_t(pairs) * L);
    if (left_.size() < units_.size())
        left_ = std::vector<std::atomic<int>>(units_.size() * 2);
    for (size_t u = 0; u < units_.size(); u++)
        left_[u].store(I / up_rows, std::memory_order_relaxed);
    for (int t = 0; t < T; t++)
        quantize_row(x + size_t(t) * L, L, qx_.data() + size_t(t) * L, sx_.data() + size_t(t) * (L / 32));
    total_ = uint32_t(units_.size() * (I / up_rows + L / down_rows));
    done_.store(0, std::memory_order_relaxed);
    if (!total_)
        return;
    const uint64_t round = (claim_.load() >> round_shift) + 1;
    claim_.store(round << round_shift | uint64_t(total_) << total_shift);
    if (sleepers_.load() > 0) {
        { std::lock_guard<std::mutex> lock(gate_); }
        wake_.notify_all();
    }
}
void CpuExperts::finish(float* sum) {
    std::memset(sum, 0, size_t(rows_) * L * sizeof(float));
    if (!total_)
        return;
    drain(claim_.load() >> round_shift);
    while (done_.load(std::memory_order_acquire) < total_)
        _mm_pause();
    parts_.clear();
    for (const Unit& u : units_) {
        const auto& g = (*groups_)[size_t(u.group)];
        for (int t = 0; t < u.n; t++)
            parts_.push_back({g.slot[size_t(t)], u.pair + t, g.share[size_t(t)]});
    }
    std::sort(parts_.begin(), parts_.end(), [](const Part& a, const Part& b) { return a.slot < b.slot; });
    for (const Part& p : parts_) {
        float* to = sum + size_t(p.slot / K) * L;
        const float* from = out_.data() + size_t(p.pair) * L;
        const __m256 w = _mm256_set1_ps(p.share);
        for (int i = 0; i < L; i += 8)
            _mm256_storeu_ps(to + i, _mm256_fmadd_ps(w, _mm256_loadu_ps(from + i), _mm256_loadu_ps(to + i)));
    }
}
} // namespace basalt::models::mistral5
