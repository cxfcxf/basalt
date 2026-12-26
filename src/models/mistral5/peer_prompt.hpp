// src/models/mistral5/peer_prompt.hpp - a prompt chunk's routed experts where they live on a second card. The prompt path
// computes a chunk's experts on the main card, copying in those it lacks; with a second card most of those have their home
// there. PeerPrompt computes them in place instead: a layer's choices, weights and latent rows (FP16 under a scale a row)
// go to the host and on to the card, the pairs of its experts run there grouped by expert, and each row's weighted sum comes
// back to be added to the main card's (latent_combine_part). The weights never cross the bus.
//
// One layer is in flight at a time: send() after its route, run() once the main card has the block's other work queued
// (the host waits for the choices, plans and launches), join() before its experts are combined.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <cuda_runtime_api.h>

namespace basalt::models::mistral5 {

constexpr int kPeerLatent = 768, kPeerFf = 4096;   // the expert shape the kernels are built for
constexpr int kPeerTile = 64;                      // an expert's tokens a block takes
struct PeerGroup {
    const uint8_t* blob;   // the expert's matrices on the card, as they lie in the pack
    int first, n;          // its pairs in the batch
};
struct PeerPair {
    int row;
    float w;
};

/// y, scale: x [rows][768] rounded to FP16 under a scale a row.
void peer_rows_half(const float* x, uint16_t* y, float* scale, int rows, void* stream);
/// out [pair][768] = w * down(relu2(up(x[row]))) of the groups' pairs; mid [pair][4096] is scratch. colmajor_down: the down
/// matrices are column-major (kernels::cpu::mxfp4_permute_down_colmajor).
void peer_experts(const PeerGroup* groups, int n_groups, const PeerPair* pairs, const uint16_t* x, const float* scale, float cap,
                  uint16_t* mid, float* out, void* stream, bool colmajor_down = false);
/// Each row's pairs slots[r][0..k) in [lo, hi) of `out` (from lo) added to sum [rows][768]; lo 0 starts the sums.
void peer_sum(const int* slots, int k, const float* out, int lo, int hi, float* sum, int rows, void* stream);
/// own[i] = -1 where away[ids[i]], else ids[i].
void peer_mask(const int32_t* ids, const uint8_t* away, int32_t* own, int n, void* stream);
/// latent_combine over the choices own >= 0, with `part` [rows][768] added to each row's sum before its norm.
void latent_combine_part(const float* e, const float* w, const int32_t* own, const float* part, int rows, int k, const float* norm,
                         float eps, float* out, void* stream);

class PeerPrompt {
public:
    ~PeerPrompt();
    /// Buffers for chunks of up to `rows` rows of `k` choices on each of the second cards and in page-locked RAM. False
    /// (with `err`) when there is no room: the prompt path then copies their experts in as without it.
    /// `widest`: the most pairs computed at a time (a card short of room takes fewer, 4,096 at least).
    bool init(int main, const std::vector<int>& cards, int rows, int k, int n_layers, int n_expert, float cap, std::string& err,
              int widest = 16384);
    bool on() const { return on_; }
    /// The main card's buffers for chunks of `rows` rows, from `take(bytes)` (PromptPath's, borrowed while a prompt is read).
    template <class Take>
    void main_buffers(int rows, Take&& take) {
        own_ = (int32_t*) take((size_t) rows * k_ * 4);
        half_ = (uint16_t*) take((size_t) rows * kPeerLatent * 2);
        scale_ = (float*) take((size_t) rows * 4);
        part_ = (float*) take((size_t) rows * kPeerLatent * 4);
    }
    uint64_t main_bytes(int rows) const { return (uint64_t) rows * ((uint64_t) k_ * 4 + kPeerLatent * 6 + 4) + 1024; }
    /// The experts taken in place: blobs [n_layers * n_expert] on the layer's card (null: not taken), card_of [n_layers]
    /// the index of its card (-1: none). Written before a read's first chunk.
    bool place(std::vector<const uint8_t*> blobs, std::vector<int> card_of, std::string& err, bool colmajor_down = false);
    bool takes(int layer) const { return on_ && layer >= 0 && layer < n_layers_ && taken_[(size_t) layer] > 0; }

    /// Layer `l`'s rows on their way to the host; own choices (the second card's as -1) in own().
    void send(int l, const int32_t* ids, const float* rw, const float* lat, int rows, cudaStream_t st);
    const int32_t* own() const { return own_; }
    /// The host's part: waits for the choices, groups the card's pairs and launches them.
    void run();
    /// The rows' partial sums on the main card, in order on `st`.
    const float* join(cudaStream_t st);

private:
    struct Card {
        int dev = -1;
        cudaStream_t s = nullptr;
        cudaEvent_t done = nullptr;
        uint16_t *x = nullptr, *mid = nullptr;
        float *scale = nullptr, *out = nullptr, *sum = nullptr;
        uint8_t* plan = nullptr;
        int pairs_max = 0;
        std::vector<void*> bufs;
    };
    bool on_ = false, colmajor_down_ = false;
    int main_ = 0, rows_ = 0, k_ = 0, n_layers_ = 0, n_expert_ = 0;
    float cap_ = 0.f;
    std::vector<Card> cards_;
    std::vector<const uint8_t*> blobs_;
    std::vector<int> card_of_, taken_;
    // the main card's
    uint8_t* away_ = nullptr;        // [n_layers][n_expert]
    int32_t* own_ = nullptr;         // [rows][k]
    uint16_t* half_ = nullptr;       // [rows][768]
    float *scale_ = nullptr, *part_ = nullptr;
    cudaStream_t out_ = nullptr;     // the rows' way to the host, beside the main card's work
    cudaEvent_t routed_ = nullptr, picked_ = nullptr, sent_ = nullptr, back_ = nullptr;
    // page-locked
    int32_t* ids_h_ = nullptr;
    float *rw_h_ = nullptr, *scale_h_ = nullptr, *part_h_ = nullptr;
    uint16_t* half_h_ = nullptr;
    uint8_t* plan_h_ = nullptr;
    std::vector<void*> pinned_;
    // the layer in flight, and the planner's scratch
    int layer_ = -1, n_ = 0;
    size_t groups_max_ = 0, plan_bytes_ = 0;
    std::vector<int> start_, count_;
};

}  // namespace basalt::models::mistral5
