// tests/models/mistral5/peer_prompt_test.cpp - a prompt chunk's experts on a second card (PeerPrompt) against a double-precision
// reference: random MXFP4 blobs in the pack's layout, random choices, every visible card as the second one in turn, the
// pairs in one batch and in several.
#include "models/mistral5/peer_prompt.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

using namespace basalt::models::mistral5;

namespace {
constexpr int L = kPeerLatent, I = kPeerFf, NE = 12, K = 4, ROWS = 3000;
constexpr int kInputs = 127;   // distinct rows, repeated with other weights and choices: the reference computes each once
constexpr float kCap = 16.f;
constexpr size_t kBlob = 2ull * L * I / 32 * 17;

std::vector<double> matrix(const uint8_t* p, int rows, int cols) {
    static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    std::vector<double> m((size_t) rows * cols);
    for (size_t b = 0; b < m.size() / 32; ++b, p += 17)
        for (int j = 0; j < 32; ++j) {
            const int c = j < 16 ? p[1 + j] & 15 : p[1 + j - 16] >> 4;
            m[b * 32 + j] = std::ldexp((c & 8 ? -1 : 1) * mag[c & 7], (int) p[0] - 127);
        }
    return m;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) return 77;
    std::mt19937 rng(5);
    std::vector<uint8_t> blobs(NE * kBlob);
    for (size_t i = 0; i < blobs.size(); ++i) blobs[i] = i % 17 == 0 ? uint8_t(118 + rng() % 5) : uint8_t(rng());
    std::normal_distribution<float> normal;
    std::vector<float> x((size_t) ROWS * L), w((size_t) ROWS * K), e((size_t) ROWS * K * L), norm(L);
    for (size_t i = 0; i < x.size(); ++i) x[i] = i < (size_t) kInputs * L ? normal(rng) : x[i - (size_t) kInputs * L];
    for (auto& v : e) v = normal(rng);
    for (auto& v : w) v = 0.1f + 0.9f * float(rng() % 1000) / 1000.f;
    for (auto& v : norm) v = 0.5f + float(rng() % 1000) / 1000.f;
    // experts 0..8 on the second card (0 chosen by most rows: many tiles), 9..11 not; a left out choice now and then
    std::vector<int32_t> ids((size_t) ROWS * K);
    for (int r = 0; r < ROWS; ++r)
        for (int j = 0; j < K; ++j) ids[(size_t) r * K + j] = j == 0 && r % 5 ? 0 : 1 + (r * 7 + j * 3) % (NE - 1);
    std::vector<double> want((size_t) ROWS * L);
    int peer_pairs = 0;
    for (int ex = 0; ex < 9; ++ex) {
        const auto up = matrix(blobs.data() + ex * kBlob, I, L), dn = matrix(blobs.data() + ex * kBlob + kBlob / 2, L, I);
        std::vector<std::vector<double>> outs(kInputs);
        for (int i = 0; i < ROWS * K; ++i) {
            if (ids[(size_t) i] != ex) continue;
            ++peer_pairs;
            const int r = i / K;
            std::vector<double>& o = outs[(size_t) (r % kInputs)];
            if (!o.empty()) {
                for (int a = 0; a < L; ++a) want[(size_t) r * L + a] += o[(size_t) a] * w[(size_t) i];
                continue;
            }
            o.resize(L);
            std::vector<double> h(I);
            for (int a = 0; a < I; ++a) {
                double s = 0;
                for (int c = 0; c < L; ++c) s += up[(size_t) a * L + c] * x[(size_t) r * L + c];
                s = kCap * std::tanh(std::max(s, 0.0) / kCap);
                h[(size_t) a] = s * s;
            }
            for (int a = 0; a < L; ++a) {
                double s = 0;
                for (int c = 0; c < I; ++c) s += dn[(size_t) a * I + c] * h[(size_t) c];
                o[(size_t) a] = s;
                want[(size_t) r * L + a] += s * w[(size_t) i];
            }
        }
    }
    int bad = 0, tested = 0;
    auto turned = blobs;   // the down matrices column-major
    for (int ex = 0; ex < NE; ++ex) basalt::kernels::cpu::mxfp4_permute_down_colmajor(turned.data() + ex * kBlob + kBlob / 2, L, I);
    if (peer_pairs <= 2 * 4096 || peer_pairs > 16384) {
        std::printf("%d pairs: not one wide batch and three narrow ones\n", peer_pairs);
        return 1;
    }
    for (int run = 0; run < 4 * n_dev; ++run) {
        const int dev = run / 4, widest = run & 2 ? 4096 : 16384;
        const bool colmajor = run % 2 != 0;
        cudaSetDevice(0);
        PeerPrompt p;
        std::string err;
        if (!p.init(0, {dev}, ROWS, K, 2, NE, kCap, err, widest)) {
            std::printf("card %d: skipped (%s)\n", dev, err.c_str());
            continue;
        }
        ++tested;
        std::vector<void*> bufs;
        const auto take = [&](size_t n) { void* q = nullptr; cudaMalloc(&q, n); bufs.push_back(q); return q; };
        p.main_buffers(ROWS, take);
        cudaSetDevice(dev);
        auto* db = (uint8_t*) take(blobs.size());
        cudaMemcpy(db, (colmajor ? turned : blobs).data(), blobs.size(), cudaMemcpyHostToDevice);
        cudaSetDevice(0);
        std::vector<const uint8_t*> at(2 * NE, nullptr);
        for (int ex = 0; ex < 9; ++ex) at[(size_t) NE + ex] = db + ex * kBlob;   // the second layer's
        auto up = [&](const auto& v) { void* q = take(v.size() * sizeof(v[0])); cudaMemcpy(q, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice); return q; };
        auto *dx = (float*) up(x), *dw = (float*) up(w), *de = (float*) up(e), *dn = (float*) up(norm);
        auto* di = (int32_t*) up(ids);
        auto* dy = (float*) take(x.size() * 4);
        cudaStream_t st = nullptr;
        cudaStreamCreate(&st);
        if (!p.place(at, {-1, 0}, err, colmajor) || p.takes(0) || !p.takes(1)) ++bad, std::printf("card %d: the table is wrong\n", dev);
        std::vector<float> part(want.size()), y(want.size());
        for (int round = 0; round < 2; ++round) {   // twice: the buffers are used again
            p.send(1, di, dw, dx, ROWS, st);
            p.run();
            const float* got = p.join(st);
            latent_combine_part(de, dw, p.own(), got, ROWS, K, dn, 1e-6f, dy, st);
            cudaMemcpyAsync(part.data(), got, part.size() * 4, cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
        }
        double err2 = 0, ref2 = 0, cerr2 = 0, cref2 = 0;
        for (size_t i = 0; i < want.size(); ++i) err2 += (part[i] - want[i]) * (part[i] - want[i]), ref2 += want[i] * want[i];
        for (int r = 0; r < ROWS; ++r) {
            std::vector<double> v(L);
            double ss = 0;
            for (int a = 0; a < L; ++a) {
                v[(size_t) a] = want[(size_t) r * L + a];
                for (int j = 0; j < K; ++j)
                    if (ids[(size_t) r * K + j] >= 9) v[(size_t) a] += (double) w[(size_t) r * K + j] * e[((size_t) r * K + j) * L + a];
                ss += v[(size_t) a] * v[(size_t) a];
            }
            for (int a = 0; a < L; ++a) {
                const double t = v[(size_t) a] / std::sqrt(ss / L + 1e-6) * norm[(size_t) a], d = y[(size_t) r * L + a] - t;
                cerr2 += d * d, cref2 += t * t;
            }
        }
        const double rel = std::sqrt(err2 / ref2), crel = std::sqrt(cerr2 / cref2);
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, dev);
        std::printf("card %d (%s, %s, %d pairs, at most %d at a time): sums off by %.2e, combined rows by %.2e (relative)\n", dev, prop.name, colmajor ? "column-major" : "row-major", peer_pairs, widest, rel, crel);
        if (!(rel < 2e-3) || !(crel < 2e-3)) ++bad;
        cudaStreamDestroy(st);
        for (void* q : bufs) cudaFree(q);
    }
    if (!tested) return 77;
    std::puts(bad ? "FAIL" : "ok");
    return bad ? 1 : 0;
}
