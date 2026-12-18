// tests/models/mistral5/select_test.cpp - exact, causal top cells across the split and whole-row paths.
#include "models/mistral5/ops.hpp"
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

using namespace basalt::models::mistral5;

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}

// Exact powers of two in E4M3 and small integer queries make the double reference exactly representable.
// The same query runs as a single row and as the last row of an odd or even prompt tile.
void test_scores(int n, int rows) {
    constexpr int ld = 132;
    std::mt19937 rng(n);
    std::vector<uint8_t> index(size_t(n) * idx_cell);
    for (int i = 0; i < n; ++i) {
        auto* cell = index.data() + size_t(i) * idx_cell;
        for (int j = 0; j < idx_row; ++j)
            cell[j] = uint8_t((rng() & 1 ? 0x80 : 0) | (rng() & 1 ? 0x38 : 0x40));
        cell[idx_row + 2] = uint8_t(126 + rng() % 3);
    }
    std::vector<float> q(rows * 512), w(rows * ld);
    for (auto* v : {&q, &w})
        for (float& x : *v)
            x = float(int(rng() % 15) - 7);
    Bank bank{};
    float *iq, *iw, *scores;
    B* packed;
    check(cudaMalloc(&packed, q.size() * sizeof(B)));
    check(cudaMalloc(&bank.idx, index.size()));
    check(cudaMalloc(&iq, q.size() * sizeof(float)));
    check(cudaMalloc(&iw, w.size() * sizeof(float)));
    check(cudaMalloc(&scores, size_t(rows) * n * sizeof(float)));
    check(cudaMemcpy(bank.idx, index.data(), index.size(), cudaMemcpyHostToDevice));
    check(cudaMemcpy(iq, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    check(cudaMemcpy(iw, w.data(), w.size() * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<float> actual(size_t(rows) * n), solo(n);
    auto run = [&](int count, float* out) {
        const int row = rows - count;
        pack_index_queries(iq + row * 512, packed, count, nullptr);
        score_cells(bank, packed, iw + row * ld + 128, ld, scores, n, n - count, count, nullptr);
        check(cudaGetLastError());
        check(cudaMemcpy(out, scores, size_t(count) * n * sizeof(float), cudaMemcpyDeviceToHost));
    };
    run(rows, actual.data());
    run(1, solo.data());
    if (!std::equal(solo.begin(), solo.end(), actual.end() - n))
        throw std::runtime_error("batch position changed index scores");
    for (int t = 0; t < rows; ++t) {
        for (int i = 0; i < n; ++i) {
            const auto* cell = index.data() + size_t(i) * idx_cell;
            const double scale = double(1 << (cell[idx_row + 2] - 126)) * 0.5;
            double sum = 0;
            for (int h = 0; h < 4; ++h) {
                double dot = 0;
                for (int j = 0; j < idx_row; ++j) {
                    const int k = (cell[j] & 128 ? -1 : 1) * ((cell[j] & 127) == 0x38 ? 1 : 2);
                    dot += k * scale * q[t * 512 + h * idx_row + j];
                }
                sum += std::max(0.0, dot) * w[t * ld + 128 + h];
            }
            if (sum != actual[size_t(t) * n + i])
                throw std::runtime_error("index score differs from the CPU reference");
        }
    }
    check(cudaFree(packed));
    check(cudaFree(scores));
    check(cudaFree(iw));
    check(cudaFree(iq));
    check(cudaFree(bank.idx));
}

// Every row sees the same prefix. Its last row also runs alone at the same absolute position.
void test(int length, int rows, int pattern) {
    const int pos = length - rows;
    std::mt19937 rng(42);
    std::vector<float> scores(length);
    for (auto& f : scores) {
        const auto u = rng();
        f = pattern == 0 ? float(int(u % 2000001) - 1000000) :
            pattern == 1 ? float(int(u % 17) - 8) : (u & 1 ? -0.f : 0.f);
    }
    float* input;
    int* output;
    void* scratch;
    const size_t bytes = select_scratch_bytes(kWindow);
    check(cudaMalloc(&input, size_t(length) * rows * sizeof(float)));
    check(cudaMalloc(&output, size_t(rows) * kSelect * sizeof(int)));
    check(cudaMalloc(&scratch, bytes));
    for (int r = 0; r < rows; r++)
        check(cudaMemcpy(input + size_t(r) * length, scores.data(), length * sizeof(float), cudaMemcpyHostToDevice));
    std::vector<int> actual(size_t(rows) * kSelect), expected(length);
    auto run = [&](int count, size_t room) {
        select_cells(input, length, output, length - count, count, scratch, room, nullptr);
        check(cudaGetLastError());
        check(cudaMemcpy(actual.data() + size_t(rows - count) * kSelect, output,
                         size_t(count) * kSelect * sizeof(int), cudaMemcpyDeviceToHost));
    };
    run(rows, bytes);
    for (int r = 0; r < rows; r++) {
        const int n = pos + r + 1;
        std::iota(expected.begin(), expected.begin() + n, 0);
        const int take = std::min(n, kSelect);
        std::nth_element(expected.begin(), expected.begin() + take, expected.begin() + n, [&](int a, int b) {
            return scores[a] == scores[b] ? a < b : scores[a] > scores[b];
        });
        std::sort(expected.begin(), expected.begin() + take);
        if (!std::equal(expected.begin(), expected.begin() + take, actual.begin() + size_t(r) * kSelect))
            throw std::runtime_error("GPU selection differs from the CPU ranking");
    }
    const auto batch = actual;
    run(rows, 0);
    if (batch != actual)
        throw std::runtime_error("split and whole rows differ");
    run(1, bytes);
    if (batch != actual)
        throw std::runtime_error("batch position changed the selected cells");
    check(cudaFree(scratch));
    check(cudaFree(output));
    check(cudaFree(input));
}
} // namespace

int main() {
    test_scores(4099, 35);
    test_scores(16387, 16);
    test_scores(32769, 2);
    for (int pattern = 0; pattern < 3; pattern++) {
        test(kSelect + 3, 8, pattern);
        test(32769, 8, pattern);
        test(65537, 128, pattern);
        test(131101, 16, pattern);
        test(450563, 35, pattern);
        test(1048576, 2, pattern);
    }
    std::puts("mistral5: selected cells match the CPU ranking, whole rows and solo rows");
}
