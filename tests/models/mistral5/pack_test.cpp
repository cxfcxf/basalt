// tests/models/mistral5/pack_test.cpp - verify both block layouts independently of model execution.
#include "models/mistral5/ops.hpp"
#include <vector>
#include <random>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
using namespace basalt::models::mistral5;
namespace {
void ck(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA failure: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool run(bool four) {
    constexpr int count = 2;
    constexpr size_t groups = 4097;
    const size_t bytes = four ? count * expert_bytes : groups * 132;
    std::vector<uint8_t> file(bytes), want(bytes), got(bytes);
    std::mt19937 gen(173);
    for (auto& x : want) x = uint8_t(gen());
    if (four) {
        constexpr size_t blocks = size_t(L) * I / 32;
        for (int j = 0; j < count * 2; ++j) {
            const auto* mat = want.data() + size_t(j) * expert_bytes / 2;
            for (size_t b = 0; b < blocks; ++b) {
                auto* group = file.data() + (j * blocks + b) * 17;
                group[0] = mat[blocks * 16 + b];
                for (int k = 0; k < 32; ++k) {
                    const int v = (mat[b * 16 + k / 2] >> (4 * (k % 2))) & 15;
                    group[1 + k % 16] |= uint8_t(v << (4 * (k / 16)));
                }
            }
        }
    } else {
        for (size_t j = 0; j < groups; ++j) {
            std::copy_n(want.data() + groups * 128 + j * 4, 4, file.data() + j * 132);
            std::copy_n(want.data() + j * 128, 128, file.data() + j * 132 + 4);
        }
    }
    uint8_t *src = nullptr, *dst = nullptr;
    ck(cudaMalloc(&src, bytes));
    ck(cudaMalloc(&dst, bytes));
    ck(cudaMemcpy(src, file.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t begin, end;
    ck(cudaEventCreate(&begin));
    ck(cudaEventCreate(&end));
    ck(cudaEventRecord(begin));
    for (int i = 0; i < 40; ++i) {
        if (four) split_mx4(src, dst, count, nullptr);
        else split_mx8(src, dst, dst + groups * 128, groups, nullptr);
    }
    ck(cudaEventRecord(end));
    ck(cudaMemcpy(got.data(), dst, bytes, cudaMemcpyDeviceToHost));
    float ms = 0;
    ck(cudaEventElapsedTime(&ms, begin, end));
    const double us = ms * 1000.0 / 40;
    std::printf("MXFP%d %zu bytes: %s, %.2f us, %.1f GB/s\n", four ? 4 : 8, bytes,
                got == want ? "bitwise match" : "FAILED", us, 2.0 * bytes / (us * 1000));
    ck(cudaEventDestroy(begin));
    ck(cudaEventDestroy(end));
    ck(cudaFree(src));
    ck(cudaFree(dst));
    return got == want;
}
} // namespace
int main() {
    return run(false) && run(true) ? 0 : 1;
}
