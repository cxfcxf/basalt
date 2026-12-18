// src/models/mistral5/engine.hpp - Nano loaded on one card, with an optional second card and the CPU for its experts.
#pragma once
#include "cpu_experts.hpp"
#include "ops.hpp"
#include "basalt/core/pooled_kv.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/model/batch_driver.hpp"
#include <array>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core { class ModelFile; }

namespace basalt::models::mistral5 {
constexpr int kLayers = 40, kRecurrent = 32, kAttention = 8, kRouted = 28;   // the trunk's blocks
constexpr int kExpertLayers = kRouted + 1;                                  // and the drafter's
constexpr int kChunk = 4096;                                                // prompt rows read at once
void check(cudaError_t);
model::ModelDesc description();

/// What finish_flags() keeps for the load: where the routing counts of a run go (--expert-profile-save).
struct Options {
    std::string profile_save;
};
Options& options();

struct Arena {
    std::vector<std::pair<int, void*>> list;
    template <class T> T* allocate(size_t n, int device = 0) { return static_cast<T*>(take(n * sizeof(T), device)); }
    void* take(size_t bytes, int device);   // device -1: pinned host memory, which the cards read too
    uint8_t* take_region(size_t bytes);     // a large pinned region the CPU reads, spread over the NUMA nodes
    std::vector<std::pair<void*, uint64_t>> regions;
    ~Arena();
};

/// A card's part of the routed experts and the buffers it runs them in.
struct Card {
    static constexpr int pairs_max = 2048, staged = 24;
    int dev = 0;
    cudaStream_t s = nullptr;       // its experts' stream
    uint8_t *weights = nullptr, *stage = nullptr;
    float *x = nullptr, *scale = nullptr, *out = nullptr, *sum = nullptr, *sum_host = nullptr;
    uint16_t *half = nullptr, *mid = nullptr;
    uint8_t *plan = nullptr, *plan_host = nullptr;   // groups, pairs and slots of a layer
    bool ran = false;
    std::vector<Group> groups;
    std::vector<Pair> pairs;
    std::vector<int> slots;
    void init(int device, int rows, Arena&);
    ~Card();
};

struct Layer {
    Wide att{}, ff{}, sc{};
    bool recurrent = false;
    int index = 0;                  // among the recurrent or the attention layers
    Mat qkv, ab, o, iq, ikw, router, up, w1, w2;
    const B *cq = nullptr, *ck = nullptr, *cv = nullptr;
    Gates g{};
    const B *qn = nullptr, *qb = nullptr, *kn = nullptr, *kb = nullptr;
    const B *enorm = nullptr, *pre = nullptr;
    const float* bias = nullptr;
    int expert = -1, hidden = 0;
};
struct Drafter {
    Layer layer;
    Mat joined;
    const B *norm_e = nullptr, *norm_h = nullptr, *norm_a = nullptr, *norm_f = nullptr, *norm = nullptr;
    uint8_t* head = nullptr;
    B* head_scale = nullptr;
};

/// A conversation's own state: the recurrent layers', its attention cells (the index keys on the main card, the keys and
/// values in host memory the card reads), its last rows and logits and its drafter's. The rest of a call is the engine's.
struct Slot {
    float *states = nullptr, *win_rows = nullptr, *win_qkv = nullptr;
    float* hidden = nullptr;        // the trunk's normed output: the row before the window, then the window's
    float *logits = nullptr, *draft_state = nullptr, *draft_logits = nullptr;
    std::array<Bank, kAttention + 1> banks{};   // the trunk's attention layers, then the drafter's
    std::unique_ptr<core::PooledKv> cells;      // the banks' memory on the card, backed as the conversation grows
    Commit commit{};
};

/// Rows of one slot's conversation in a call: rows [row0, row0 + rows) at positions pos, pos + 1, ...
struct Seg {
    Slot* slot;
    int row0, rows, pos;
};

class ImageEncoder;

struct Engine final : model::LoadedModel {
    Arena a;
    Card main, peer;
    std::unique_ptr<CpuExperts> cpu;
    bool dual = false, drafts = false, profiled = false;
    std::vector<Slot> slots;
    Slot* at = nullptr;             // the slot the calls run for
    uint8_t* kv_stage = nullptr;    // a prompt chunk's keys and values of one layer, on the card
    uint8_t* kv_near = nullptr;     // a window's rows' selected keys and values, on the card
    model::BatchShared batch;
    std::unique_ptr<ImageEncoder> encoder;   // --vision: the image encoder, its weights read into host memory by the first picture
    std::unique_ptr<struct Pack> vision_pack;
    /// The encoder's weights in host memory, read on the first picture.
    void stage_encoder();
    int img_token = 10, img_break = 12, img_end = 13;
    std::string vision_path;
    int batch_cap = kWindow;        // the rows of a batch window: a window a slot
    float* batch_logits = nullptr;  // a batch window's rows of logits
    bool windowed = false;          // the call runs decode windows: a row's bits do not depend on the rows beside it
    int ctx = 0, spec = 0, resident = 0;   // resident: the cells of a layer whose keys and values stay on the card
    model::ModelDesc shape = description();
    cudaStream_t s = nullptr;       // the layers' stream
    cudaEvent_t routes_ready = nullptr;
    Gemm gemm;
    std::array<Layer, kLayers> layers{};
    Drafter mtp;
    Wide last{};
    Mat head;
    std::vector<Mat> mx8_planes;   // published block matrices to split once after the load
    const B* embeddings = nullptr;  // in host memory

    // homes of the experts: the card that holds it (2: RAM) and where
    struct Home {
        int8_t tier = 2;
        const uint8_t* w = nullptr;
        const uint8_t* ram = nullptr;
    };
    std::vector<Home> homes;
    // The main card's experts are copies of RAM-held ones, the most used first, made and given back `copy_step` at a time:
    // a conversation's cells take their room when the card has no other, and they come back when the cells go.
    static constexpr size_t copy_step = 16;
    core::ElasticArray copies;
    std::vector<int> copy_order;    // the experts the main card may copy, most used first
    size_t copied = 0, copies_full = 0;   // copies_full: what the card held at the start, beside every slot's first cells
    uint64_t keep_free = 0;         // the main card's VRAM no cell or copy takes
    core::SharedKvPool pool;
    /// The slot's cells of `positions` positions backed, copies given back for them if the card is short.
    model::Result back(Slot&, int64_t positions);
    void trim(Slot&, int64_t positions);
    /// Copies made again while the main card has room for them beside `spare` bytes.
    void refill(uint64_t spare);
    void set_copies(size_t n);
    std::vector<uint64_t> counts;   // routed rows per expert since the start
    std::array<int, 3> placed{};
    model::ModelSession::ExpertCounts served;

    // a chunk's rows
    B *embed_host = nullptr, *embed_dev = nullptr;   // the host rows of the last few calls, for copies still under way
    int embed_turn = 0;
    float *residual = nullptr, *x = nullptr, *y = nullptr, *feed = nullptr, *extra = nullptr, *cut = nullptr;
    float *rows = nullptr, *mixed = nullptr, *routed = nullptr, *joined = nullptr;
    float *route_out = nullptr, *route_host = nullptr, *cpu_sum = nullptr, *cpu_sum_host = nullptr, *peer_sum = nullptr;
    float *hidden = nullptr;        // a chunk's output rows, after the row before it
    float *iq = nullptr, *ikw = nullptr, *ik = nullptr, *scores = nullptr;
    size_t score_room = 0;
    void* select_scratch = nullptr;   // a window's long rows' selection over several blocks
    size_t select_bytes = 0;
    std::vector<CpuGroup> cpu_groups;
    std::vector<int> order;         // scratch of the routing plan
    std::array<std::vector<std::pair<int, float>>, E> by_expert;

    ~Engine() override;
    const model::ModelDesc& desc() const override { return shape; }
    int64_t context() const override { return ctx; }
    model::Result plan(const model::LoadRequest&, core::LoadPlan&, std::vector<std::unique_ptr<model::ModelSession>>&) override;
    model::Result attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>&) override;
    std::string gpu_report(int card) const override;
    void prepare(const model::LoadRequest&, core::LoadPlan&);
    void legacy_dense(const core::ModelFile&, core::LoadPlan&, Commit&);
    void published_dense(const core::ModelFile&, core::LoadPlan&, Commit&, bool vision);
    void unpack_published();
    /// The slot's state as a new conversation's.
    void reset();
    const Bank& bank(const Layer& l) const { return at->banks[size_t(l.index)]; }
    /// Rows through the trunk: a prompt chunk of one slot (`keep`: its recurrent states move on) or decode windows of one
    /// or more slots, which leave the states as they were, for commit(). out + H takes the normed outputs.
    /// `picture`: the rows' FP32 embeddings in host memory in place of the tokens' (a picture's rows).
    void trunk(const int32_t* tokens, int T, const Seg* segs, int n_segs, bool keep, float* out, const float* picture = nullptr);
    /// Copies given back until the main card has `bytes` free beside its reserve.
    void make_room(uint64_t bytes);
    void project_rows(const Mat& m, const float* in, int ldi, float* out, int ldo, int T, bool act = false) {
        project(m, in, ldi, out, ldo, T, act, gemm, s);
    }
    /// A window's rows in the decode windows' product, kWindow at a time, so a row's bits are the same in any batch.
    void project_window(const Mat& m, const float* in, int ldi, float* out, int ldo, int T, bool act = false) {
        for (int r = 0; r < T; r += kWindow)
            project(m, in + size_t(r) * ldi, ldi, out + size_t(r) * ldo, ldo, std::min(kWindow, T - r), act, gemm, s);
    }
    void project_any(const Mat& m, const float* in, int ldi, float* out, int ldo, int T, bool act = false) {
        if (windowed)
            project_window(m, in, ldi, out, ldo, T, act);
        else
            project_rows(m, in, ldi, out, ldo, T, act);
    }
    void embed(const int32_t* tokens, int T);
    void mix(const Layer&, int T, const Seg*, int n_segs, bool keep);
    void attention(const Layer&, int T, const Seg*, int n_segs);
    void pick(const Layer&, const float* shortcut, int T);
    void send(const Layer&, int T);
    void run_card(Card&, int T);
    void collect(const Layer&, int T);
    /// The drafter's cells [pos, pos + T) from the trunk's outputs before each token.
    void feed_cells(const float* before, const int32_t* tokens, int T, int pos);
    /// One draft step: the token at `pos` after state `before`; its logits and own state.
    void draft_step(const float* before, int32_t token, int pos);
    void save_profile() const;
};
std::unique_ptr<model::ModelSession> make_session(Engine&, Slot&);
std::unique_ptr<model::LoadedModel> make_engine();
} // namespace basalt::models::mistral5
