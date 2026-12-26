// src/models/mistral5/peer_prompt.cpp - a prompt chunk's routed experts where they live on a second card (peer_prompt.hpp).
#include "models/mistral5/peer_prompt.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::mistral5 {

namespace {
void must(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("mistral5 peer prompt: ") + what + ": " + cudaGetErrorString(e));
}
}  // namespace

PeerPrompt::~PeerPrompt() {
    if (cards_.empty()) return;
    int prev = 0;
    cudaGetDevice(&prev);
    for (Card& c : cards_) {
        if (c.dev < 0) continue;
        cudaSetDevice(c.dev);
        if (c.s) cudaStreamSynchronize(c.s);
        for (void* p : c.bufs) cudaFree(p);
        if (c.done) cudaEventDestroy(c.done);
        if (c.s) cudaStreamDestroy(c.s);
    }
    cudaSetDevice(main_);
    if (out_) cudaStreamSynchronize(out_);
    if (away_) cudaFree(away_);
    for (cudaEvent_t e : {routed_, picked_, sent_, back_})
        if (e) cudaEventDestroy(e);
    if (out_) cudaStreamDestroy(out_);
    for (void* p : pinned_) cudaFreeHost(p);
    cudaSetDevice(prev);
    cudaGetLastError();
}

bool PeerPrompt::init(int main, const std::vector<int>& cards, int rows, int k, int n_layers, int n_expert, float cap,
                      std::string& err, int widest) {
    main_ = main, rows_ = rows, k_ = k, n_layers_ = n_layers, n_expert_ = n_expert, cap_ = cap;
    const size_t P = (size_t) rows * k;
    // a batch holds at least kMinPairs pairs, so a chunk's groups are its whole tiles, one short tile an expert and one a batch
    constexpr int kMinPairs = 4096;
    groups_max_ = P / kPeerTile + (size_t) n_expert + P / (kMinPairs - kPeerTile) + 2;
    plan_bytes_ = groups_max_ * sizeof(PeerGroup) + P * (sizeof(PeerPair) + sizeof(int));
    cards_.resize(cards.size());
    for (size_t i = 0; i < cards.size(); ++i) {
        Card& c = cards_[i];
        c.dev = cards[i];
        cudaSetDevice(c.dev);
        bool ok = cudaStreamCreateWithFlags(&c.s, cudaStreamNonBlocking) == cudaSuccess &&
                  cudaEventCreateWithFlags(&c.done, cudaEventDisableTiming) == cudaSuccess;
        const auto take = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (ok && cudaMalloc(&p, bytes) == cudaSuccess) c.bufs.push_back(p);
            else ok = false, p = nullptr;
            return p;
        };
        c.x = (uint16_t*) take((size_t) rows * kPeerLatent * 2);
        c.scale = (float*) take((size_t) rows * 4);
        c.sum = (float*) take((size_t) rows * kPeerLatent * 4);
        c.plan = (uint8_t*) take(plan_bytes_);
        const size_t kept = c.bufs.size();
        for (c.pairs_max = widest; ok && c.pairs_max >= kMinPairs; c.pairs_max /= 2) {   // the widest batch the card has room for
            c.mid = (uint16_t*) take((size_t) c.pairs_max * kPeerFf * 2);
            c.out = (float*) take((size_t) c.pairs_max * kPeerLatent * 4);
            if (ok) break;
            for (; c.bufs.size() > kept; c.bufs.pop_back()) cudaFree(c.bufs.back());
            ok = true;
        }
        if (!ok || c.pairs_max < kMinPairs) {
            cudaGetLastError();
            cudaSetDevice(main_);
            err = "no room on GPU " + std::to_string(c.dev) + " for a prompt's rows";
            return false;
        }
    }
    cudaSetDevice(main_);
    bool ok = cudaStreamCreateWithFlags(&out_, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMalloc((void**) &away_, (size_t) n_layers * n_expert) == cudaSuccess;
    for (cudaEvent_t* e : {&routed_, &picked_, &sent_, &back_}) ok = ok && cudaEventCreateWithFlags(e, cudaEventDisableTiming) == cudaSuccess;
    const auto pin = [&](size_t bytes) -> void* {
        void* p = nullptr;
        if (ok && cudaHostAlloc(&p, bytes, cudaHostAllocPortable) == cudaSuccess) pinned_.push_back(p);
        else ok = false, p = nullptr;
        return p;
    };
    ids_h_ = (int32_t*) pin(P * 4);
    rw_h_ = (float*) pin(P * 4);
    half_h_ = (uint16_t*) pin((size_t) rows * kPeerLatent * 2);
    scale_h_ = (float*) pin((size_t) rows * 4);
    part_h_ = (float*) pin((size_t) rows * kPeerLatent * 4);
    plan_h_ = (uint8_t*) pin(plan_bytes_);
    if (!ok) {
        cudaGetLastError();
        err = "cannot page-lock the rows' way to the second card";
        return false;
    }
    start_.resize((size_t) n_expert + 1);
    count_.resize((size_t) n_expert);
    on_ = true;
    return true;
}

bool PeerPrompt::place(std::vector<const uint8_t*> blobs, std::vector<int> card_of, std::string& err, bool colmajor_down) {
    colmajor_down_ = colmajor_down;
    blobs_ = std::move(blobs), card_of_ = std::move(card_of);
    taken_.assign((size_t) n_layers_, 0);
    std::vector<uint8_t> away(blobs_.size());
    for (size_t i = 0; i < blobs_.size(); ++i) {
        away[i] = blobs_[i] != nullptr;
        taken_[i / (size_t) n_expert_] += away[i];
    }
    if (cudaMemcpy(away_, away.data(), away.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "cannot write the second card's prompt table";
        return false;
    }
    return true;
}

void PeerPrompt::send(int l, const int32_t* ids, const float* rw, const float* lat, int rows, cudaStream_t st) {
    if (rows > rows_) throw std::runtime_error("mistral5 peer prompt: a chunk past the buffers");
    layer_ = l, n_ = rows;
    const size_t P = (size_t) rows * k_;
    peer_mask(ids, away_ + (size_t) l * n_expert_, own_, (int) P, st);
    peer_rows_half(lat, half_, scale_, rows, st);
    must(cudaEventRecord(routed_, st), "the route's event");
    must(cudaStreamWaitEvent(out_, routed_, 0), "the route's wait");
    must(cudaMemcpyAsync(ids_h_, ids, P * 4, cudaMemcpyDeviceToHost, out_), "the choices");
    must(cudaMemcpyAsync(rw_h_, rw, P * 4, cudaMemcpyDeviceToHost, out_), "the weights");
    must(cudaEventRecord(picked_, out_), "the choices' event");
    must(cudaMemcpyAsync(scale_h_, scale_, (size_t) rows * 4, cudaMemcpyDeviceToHost, out_), "the scales");
    must(cudaMemcpyAsync(half_h_, half_, (size_t) rows * kPeerLatent * 2, cudaMemcpyDeviceToHost, out_), "the rows");
    must(cudaEventRecord(sent_, out_), "the rows' event");
}

void PeerPrompt::run() {
    const int rows = n_, P = rows * k_;
    Card& c = cards_[(size_t) card_of_[(size_t) layer_]];
    const uint8_t* const* blob = blobs_.data() + (size_t) layer_ * n_expert_;
    must(cudaEventSynchronize(picked_), "the choices' way to the host");
    // the card's pairs by expert, in row order
    std::fill(count_.begin(), count_.end(), 0);
    for (int i = 0; i < P; ++i)
        if (ids_h_[i] >= 0 && blob[ids_h_[i]]) ++count_[(size_t) ids_h_[i]];
    start_[0] = 0;
    for (int e = 0; e < n_expert_; ++e) start_[(size_t) e + 1] = start_[(size_t) e] + count_[(size_t) e];
    const int n = start_[(size_t) n_expert_];
    auto* groups = reinterpret_cast<PeerGroup*>(plan_h_);
    const size_t pairs_at = groups_max_ * sizeof(PeerGroup), slots_at = pairs_at + (size_t) P * sizeof(PeerPair);
    auto* pairs = reinterpret_cast<PeerPair*>(plan_h_ + pairs_at);
    auto* slots = reinterpret_cast<int*>(plan_h_ + slots_at);
    {
        std::vector<int>& next = count_;
        std::copy(start_.begin(), start_.end() - 1, next.begin());
        for (int r = 0, i = 0; r < rows; ++r)
            for (int j = 0; j < k_; ++j, ++i) {
                const int e = ids_h_[i];
                if (e < 0 || !blob[e]) {
                    slots[i] = -1;
                    continue;
                }
                const int at = next[(size_t) e]++;
                slots[i] = at;
                pairs[at] = {r, rw_h_[i]};
            }
    }
    // tiles of an expert's pairs, in batches of at most pairs_max
    struct Batch {
        int g0, p0;
    };
    std::vector<Batch> batches{{0, 0}};
    int ng = 0;
    for (int e = 0; e < n_expert_; ++e)
        for (int p = start_[(size_t) e]; p < start_[(size_t) e + 1];) {
            int room = batches.back().p0 + c.pairs_max - p;
            if (room <= 0) {
                batches.push_back({ng, p});
                room = c.pairs_max;
            }
            const int m = std::min({kPeerTile, room, start_[(size_t) e + 1] - p});
            if ((size_t) ng >= groups_max_) throw std::runtime_error("mistral5 peer prompt: the plan is full");
            groups[ng++] = {blob[e], p - batches.back().p0, m};
            p += m;
        }
    must(cudaSetDevice(c.dev), "the second card");
    const cudaStream_t s = c.s;
    if (n > 0) {
        must(cudaMemcpyAsync(c.plan, groups, (size_t) ng * sizeof(PeerGroup), cudaMemcpyHostToDevice, s), "the groups");
        must(cudaMemcpyAsync(c.plan + pairs_at, pairs, (size_t) n * sizeof(PeerPair), cudaMemcpyHostToDevice, s), "the pairs");
        must(cudaMemcpyAsync(c.plan + slots_at, slots, (size_t) P * 4, cudaMemcpyHostToDevice, s), "the slots");
        must(cudaStreamWaitEvent(s, sent_, 0), "the rows' wait");
        must(cudaMemcpyAsync(c.scale, scale_h_, (size_t) rows * 4, cudaMemcpyHostToDevice, s), "the scales in");
        must(cudaMemcpyAsync(c.x, half_h_, (size_t) rows * kPeerLatent * 2, cudaMemcpyHostToDevice, s), "the rows in");
        const auto* dg = reinterpret_cast<const PeerGroup*>(c.plan);
        const auto* dp = reinterpret_cast<const PeerPair*>(c.plan + pairs_at);
        const auto* ds = reinterpret_cast<const int*>(c.plan + slots_at);
        for (size_t b = 0; b < batches.size(); ++b) {
            const int g1 = b + 1 < batches.size() ? batches[b + 1].g0 : ng, p1 = b + 1 < batches.size() ? batches[b + 1].p0 : n;
            peer_experts(dg + batches[b].g0, g1 - batches[b].g0, dp + batches[b].p0, c.x, c.scale, cap_, c.mid, c.out, s, colmajor_down_);
            peer_sum(ds, k_, c.out, batches[b].p0, p1, c.sum, rows, s);
        }
        must(cudaMemcpyAsync(part_h_, c.sum, (size_t) rows * kPeerLatent * 4, cudaMemcpyDeviceToHost, s), "the sums out");
    }
    must(cudaEventRecord(c.done, s), "the second card's event");
    must(cudaSetDevice(main_), "the main card");
    must(cudaStreamWaitEvent(out_, c.done, 0), "the second card's wait");
    if (n > 0) must(cudaMemcpyAsync(part_, part_h_, (size_t) rows * kPeerLatent * 4, cudaMemcpyHostToDevice, out_), "the sums in");
    else must(cudaMemsetAsync(part_, 0, (size_t) rows * kPeerLatent * 4, out_), "the empty sums");
    must(cudaEventRecord(back_, out_), "the sums' event");
}

const float* PeerPrompt::join(cudaStream_t st) {
    must(cudaStreamWaitEvent(st, back_, 0), "the sums' wait");
    return part_;
}

}  // namespace basalt::models::mistral5
