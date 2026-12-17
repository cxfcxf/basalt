// src/models/mistral5/cpu_experts.hpp - the routed experts that stay in RAM, computed on the CPU beside the cards.
#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace basalt::models::mistral5 {

/// One expert and the rows routed to it: pair p is choice slot[p] % 10 of row slot[p] / 10 and takes the share share[p]
/// of the expert's output.
struct CpuGroup {
    const uint8_t* w = nullptr;
    std::vector<int> slot;
    std::vector<float> share;
};

/// The kernels: E2M1 weights against activations in 16 bits with a scale per 32 values (finer than BF16's 8 bits).
void quantize_row(const float* x, int n, int16_t* q, float* scale);
/// Rows [r0, r1) of a [rows][n] matrix against N activations: out[t][r].
void expert_rows(const uint8_t* codes, const uint8_t* scales, int n, int N, const int16_t* const* q,
                 const float* const* qs, float* const* out, int r0, int r1);
void expert_activate(float* x, int n);

/// A team of threads that runs one layer's experts at a time. start() returns at once; finish() helps until the layer is
/// done and writes the rows' sums to sum [T][768], each in the order of the row's own choices.
class CpuExperts {
public:
    explicit CpuExperts(int workers);
    ~CpuExperts();
    CpuExperts(const CpuExperts&) = delete;
    CpuExperts& operator=(const CpuExperts&) = delete;
    /// `x` [T][768] and `groups` stay as they are until finish().
    void start(const float* x, int T, const std::vector<CpuGroup>& groups);
    void finish(float* sum);

private:
    struct Unit {          // an expert and its pairs
        const uint8_t* w;
        int group, n, pair;
    };
    // A part of a matrix, and the rows of it read for all the pairs before the next ones (they stay in a core's cache).
    static constexpr int tile = 4, up_rows = 256, down_rows = 64, up_step = 32, down_step = 16;
    void loop();
    void drain(uint64_t round);
    void up(const Unit&, int unit, int part);
    void down(const Unit&, int part);

    std::vector<std::thread> threads_;
    std::mutex gate_;
    std::condition_variable wake_;
    std::atomic<int> sleepers_{0};
    std::atomic<bool> stop_{false};
    // One word names a round, its tasks and the next one to take, so a late thread can take nothing of another round.
    static constexpr int round_shift = 40, total_shift = 20;
    static constexpr uint64_t index_mask = (1u << total_shift) - 1;
    std::atomic<uint64_t> claim_{0};
    std::atomic<uint32_t> done_{0};
    uint32_t total_ = 0;
    const std::vector<CpuGroup>* groups_ = nullptr;
    int rows_ = 0;
    std::vector<Unit> units_;
    std::vector<std::atomic<int>> left_;  // per unit: its up parts still to run
    std::vector<int16_t> qx_, qmid_;
    std::vector<float> sx_, smid_, mid_, out_;
    struct Part {
        int slot, pair;
        float share;
    };
    std::vector<Part> parts_;
};
} // namespace basalt::models::mistral5
