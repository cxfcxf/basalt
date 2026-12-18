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
    for (int pattern = 0; pattern < 3; pattern++) {
        test(kSelect + 3, 8, pattern);
        test(32769, 8, pattern);
        test(65537, 128, pattern);
        test(131101, 16, pattern);
        test(1048576, 2, pattern);
    }
    std::puts("mistral5: selected cells match the CPU ranking, whole rows and solo rows");
}
