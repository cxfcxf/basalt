// src/models/mistral5/session.cpp - Nano's one conversation: prompts, decode windows, drafts and what a checkpoint keeps.
#include "engine.hpp"
#include "vision.hpp"
#include "basalt/model/batch_driver.hpp"
#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/kernels/logprobs.hpp"
#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {
using namespace model;

// The trunk runs a window without moving the recurrent states; the next call's position says how many of its rows stand,
// and settle() moves the states on by those.
class Session final : public BatchSession {
public:
    Session(Engine& e, Slot& slot) : e_(e), slot_(slot) {
        draws_.init(V, [this](size_t bytes) -> void* {
            try {
                return e_.a.take(bytes, 0);
            } catch (const std::exception&) {
                return nullptr;
            }
        });
        picks_ = e_.a.allocate<int>(kWindow);
        draft_pick_ = e_.a.allocate<int>(1);
        draft_prob_ = e_.a.allocate<float>(1);
        host_ = e_.a.allocate<int>(2 * kWindow, -1);
    }

    // Prompt and decode share the engine's scratch. Give running slots turns between committed chunks only.
    int prefill_window_rows() const override { return e_.slots.size() > 1 ? kChunk : 0; }
    int prefill_beside_rows() const override { return kChunk + 1; }
    std::string info_words() const override {
        return prefill_window_rows() ? "prefill_turn_rows=" + std::to_string(kChunk) : "";
    }
    int batch_rows() const override { return e_.batch_cap; }
    int max_window() const override { return e_.spec; }
    int max_verify_window() const override { return kWindow; }
    bool copy_drafts() const override { return true; }
    std::pair<int, int> routed_experts() const override { return {E, K}; }
    ExpertCounts expert_counts() const override { return e_.served; }
    /// What a window's rows cost follows the routes that end in RAM, not the experts there: a profile leaves it the ones
    /// that run least, about a fifth of their even share.
    double off_card_expert_share() const override {
        const double held = double(e_.placed[2]) / double(e_.placed[0] + e_.placed[1] + e_.placed[2]);
        return e_.profiled ? 0.2 * held : held;
    }
    std::vector<CardExperts> experts_by_card() const override {
        std::vector<CardExperts> v{{0, e_.placed[0], uint64_t(e_.placed[0]) * expert_bytes}};
        if (e_.dual)
            v.push_back({1, e_.placed[1], uint64_t(e_.placed[1]) * expert_bytes});
        return v;
    }

    Result kv_back(int64_t positions) override {
        return run([&]() -> Result { return e_.back(slot_, positions); });
    }
    void kv_trim(int64_t positions) override {
        run([&]() -> Result {
            e_.trim(slot_, positions);
            return {};
        });
    }
    /// The copies a conversation's cells sent back want their room: idle conversations leave the card for them.
    uint64_t kv_room_wanted(int64_t) override {
        return e_.copied < e_.copies_full ? uint64_t(e_.copies_full - e_.copied) * expert_bytes : 0;
    }
    void kv_room_take() override {
        run([&]() -> Result {
            e_.refill(0);
            return {};
        });
    }
    std::string kv_pool_line() const override {
        return "cells " + std::to_string(slot_.cells->cell_backing() >> 20) + " MiB, the main card copies " +
               std::to_string(e_.placed[0]) + " experts";
    }

    Result prefill_chunk(const PrefillRequest& r) override {
        if (r.n_images)
            return {Status::Refused, "Nano's pictures come as rows (prefill_embeddings)"};
        return read(r.tokens, nullptr, r.n_tokens, r.pos, r.stop, r.progress);
    }
    /// A picture file's prompt block: its [IMG] rows the encoder's, its breaks and end those tokens' embeddings. The
    /// encoder takes its buffers from the main card's copies and gives them back.
    Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows, ImageGrid& grid) override {
        return run([&]() -> Result {
            if (!e_.encoder)
                return {Status::NotImplemented, "mistral5: started without --vision"};
            std::vector<float> brk(H), end(H);
            for (int i = 0; i < H; i++) {
                const uint32_t a = uint32_t(e_.embeddings[size_t(e_.img_break) * H + size_t(i)]) << 16,
                               b = uint32_t(e_.embeddings[size_t(e_.img_end) * H + size_t(i)]) << 16;
                std::memcpy(&brk[size_t(i)], &a, 4);
                std::memcpy(&end[size_t(i)], &b, 4);
            }
            e_.stage_encoder();
            check(cudaStreamSynchronize(e_.s));
            e_.make_room(e_.encoder->region_bytes());
            std::string err;
            const bool ok = e_.encoder->encode(data, bytes, brk.data(), end.data(), rows, n_rows, err);
            e_.refill(0);
            if (!ok)
                return {Status::Error, "mistral5: " + err};
            grid = {};
            return {};
        });
    }
    /// A picture's rows read as a prompt's tokens are, the drafter taking each as an [IMG].
    Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, ImageGrid) override {
        if (n_rows < 1)
            return {Status::Error, "mistral5: a picture of no rows"};
        const std::vector<int32_t> ids(size_t(n_rows), e_.img_token);
        return read(ids.data(), rows, n_rows, pos, nullptr, nullptr);
    }
    /// Prompt rows at pos: tokens, or `picture`'s FP32 rows (host memory) with their tokens for the drafter.
    Result read(const int32_t* tokens, const float* picture, int n_tokens, int64_t pos, const std::function<bool()>& stop,
                const std::function<void(int)>& progress) {
        return run([&]() -> Result {
            if (auto b = e_.back(slot_, pos + n_tokens); b.status != Status::Ok)
                return b;
            move_to(pos);
            // a chunk's rows go through the engine's buffer, which starts from the slot's row before them
            float* chunk = e_.hidden;
            copy_row(chunk, slot_.hidden);
            for (int at = 0; at < n_tokens && !(at && stop && stop());) {
                const int n = std::min(kChunk, n_tokens - at);
                const Seg one{&slot_, 0, n, cursor_};
                e_.trunk(tokens + at, n, &one, 1, true, chunk, picture ? picture + size_t(at) * H : nullptr);
                if (e_.drafts)
                    e_.feed_cells(chunk, tokens + at, n, cursor_);
                copy_row(chunk, chunk + size_t(n) * H);
                at += n;
                cursor_ += n;
                fed_ = cursor_;
                check(cudaStreamSynchronize(e_.s));
                if (progress)
                    progress(at);
            }
            copy_row(slot_.hidden, chunk);
            check(cudaStreamSynchronize(e_.s));
            return {};
        });
    }
    Result decode_window(const DecodeRequest& r) override {
        return run([&]() -> Result {
            const int T = r.n_tokens;
            if (T < 1 || T > kWindow)
                return {Status::Error, "a Nano window holds 1 to 8 rows"};
            if (auto b = e_.back(slot_, r.pos + T); b.status != Status::Ok)
                return b;
            move_to(r.pos);
            const Seg one{&slot_, 0, T, cursor_};
            e_.trunk(r.tokens, T, &one, 1, false, slot_.hidden);
            rows_ = T;
            std::copy(r.tokens, r.tokens + T, window_);
            e_.project_window(e_.head, slot_.hidden + H, H, slot_.logits, V, T);
            if (auto d = draw(r); !d.ok())
                return d;
            check(cudaStreamSynchronize(e_.s));
            if (r.next_token)
                *r.next_token = host_[T - 1];
            if (r.row_tokens)
                std::copy(host_, host_ + T, r.row_tokens);
            return {};
        });
    }

    Result draft_begin(int32_t anchor, int64_t pos, int n) override {
        return run([&]() -> Result {
            if (!e_.drafts)
                return {Status::NotImplemented, "started without the drafter"};
            if (auto b = e_.back(slot_, pos + e_.spec); b.status != Status::Ok)
                return b;
            move_to(pos);
            want_ = int(std::min<int64_t>({n, e_.spec - 1, e_.ctx - pos - 1}));
            if (want_ <= 0)
                return {};
            step(slot_.hidden, anchor, cursor_);
            fed_ = cursor_ + 1;   // later steps run on the drafter's own states: their cells are written again
            return {};
        });
    }
    Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override {
        return run([&]() -> Result {
            n = 0;
            const int most = std::min(want_, max_n);
            want_ = 0;
            while (n < most) {
                check(cudaStreamSynchronize(e_.s));
                ids[n] = host_[kWindow];
                std::memcpy(conf + n, host_ + kWindow + 1, 4);
                n++;
                if (n == most || (need && !need(conf, n - 1, most)))
                    break;
                step(slot_.draft_state, ids[n - 1], cursor_ + n);
            }
            return {};
        });
    }

    Result set_logit_bias(const float* bias) override {
        std::string err;
        if (cudaSetDevice(0) != cudaSuccess || !draws_.set_bias(bias, e_.s, err))
            return {Status::Error, "Nano bias upload failed " + err};
        return {};
    }
    Result resample_row(int row, const uint32_t* mask, const float* bias, int32_t& token) override {
        if (row < 0 || row >= rows_)
            return {Status::Error, "invalid sample row"};
        std::string err;
        if (cudaSetDevice(0) != cudaSuccess || !draws_.redraw(head_rows(), row, sampling_, mask, bias, true, picks_, &token, err))
            return {Status::Error, "Nano resample failed " + err};
        return {};
    }
    Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override {
        return run([&]() -> Result {
            if (row0 < 0 || n < 1 || row0 + n > rows_)
                return {Status::Error, "invalid row"};
            if (!prob_scratch_) {
                prob_scratch_ = e_.a.allocate<float>(kernels::row_logprobs_scratch_floats(kWindow, V));
                prob_out_ = e_.a.allocate<float>(size_t(kWindow) * kernels::kLogprobStride);
                prob_picks_ = e_.a.allocate<int32_t>(kWindow);
            }
            if (draws_.logprobs(head_rows(), row0, n, picks, top, prob_scratch_, prob_out_, prob_picks_, out) !=
                core::HeadDraws::Logprobs::ok)
                return {Status::Error, "Nano log probabilities failed"};
            return {};
        });
    }
    Result copy_logits(int row, float* out) override {
        return run([&]() -> Result {
            if (row < 0 || row >= rows_)
                return {Status::Error, "invalid row"};
            check(cudaMemcpy(out, slot_.logits + size_t(row) * V, size_t(V) * 4, cudaMemcpyDeviceToHost));
            return {};
        });
    }

    size_t running_bytes() const override {
        return (size_t(kRecurrent) * (state_width + 3 * size_t(gdp_row)) + H) * sizeof(float);
    }
    Result running_state(int64_t pos, bool save, core::RunningState& rs) override {
        return run([&]() -> Result {
            if (save)
                move_to(pos);
            rs.stream = e_.s;
            rs.regions.clear();
            rs.regions.push_back({slot_.states, size_t(kRecurrent) * state_width * sizeof(float)});
            for (int l = 0; l < kRecurrent; l++)
                rs.regions.push_back({slot_.win_rows + size_t(l) * (3 + kWindow) * gdp_row, 3 * size_t(gdp_row) * sizeof(float)});
            rs.regions.push_back({slot_.hidden, H * sizeof(float)});
            return {};
        });
    }
    Result running_restored(int64_t pos, const uint8_t*) override {
        rows_ = 0;
        want_ = 0;
        cursor_ = fed_ = int(pos);
        return {};
    }
    size_t cells_bytes(int64_t positions) const override {
        return size_t(std::max<int64_t>(positions, 0)) * banks() * (kv_row + idx_cell);
    }
    Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override {
        return run([&]() -> Result {
            if (positions < 0 || positions > e_.ctx)
                return {Status::Error, "positions past the context"};
            check(cudaStreamSynchronize(e_.s));
            kv.clear();
            for (size_t l = 0; positions && l < banks(); l++) {
                core::ConversationKv c;
                c.page_size = 1;
                c.cells = positions;
                c.heads = 1;
                c.head_dim = kv_row / 2;
                c.idx_dim = idx_row;
                c.k.resize_for_overwrite(size_t(positions) * kv_row);
                c.v.resize_for_overwrite(size_t(positions) * idx_cell);
                const auto down = [](const uint8_t* from, const uint8_t* far, size_t split, core::ConversationBuffer& to) {
                    return to.visit(0, to.size(), [&](uint8_t* p, size_t n, size_t at) {
                        const size_t near = at < split ? std::min(n, split - at) : 0;
                        return (!near || core::device_copy(p, from + at, near, cudaMemcpyDefault) == cudaSuccess) &&
                               (near == n || core::device_copy(p + near, far + at + near, n - near, cudaMemcpyDefault) ==
                                                 cudaSuccess);
                    });
                };
                const Bank& k = slot_.banks[l];
                if (!down(k.kv, k.far, size_t(k.resident) * kv_row, c.k) || !down(k.idx, nullptr, c.v.size(), c.v))
                    return {Status::Error, "reading an attention cache back failed"};
                kv.push_back(std::move(c));
            }
            return {};
        });
    }
    Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override {
        return run([&]() -> Result {
            if (positions < 0 || positions > e_.ctx)
                return {Status::Error, "positions past the context"};
            rows_ = 0;
            if (positions == 0)
                return {};
            if (kv.size() != banks())
                return {Status::Error, "a parked conversation has other caches"};
            if (auto b = e_.back(slot_, positions); b.status != Status::Ok)
                return b;
            check(cudaStreamSynchronize(e_.s));
            for (size_t l = 0; l < banks(); l++) {
                const auto& c = kv[l];
                if (c.page_size != 1 || c.cells != positions || c.k.size() != size_t(positions) * kv_row ||
                    c.v.size() != size_t(positions) * idx_cell)
                    return {Status::Error, "a parked conversation has other caches"};
                const auto up = [](uint8_t* to, uint8_t* far, size_t split, const core::ConversationBuffer& from) {
                    return from.visit(0, from.size(), [&](const uint8_t* p, size_t n, size_t at) {
                        const size_t near = at < split ? std::min(n, split - at) : 0;
                        return (!near || core::device_copy(to + at, p, near, cudaMemcpyDefault) == cudaSuccess) &&
                               (near == n || core::device_copy(far + at + near, p + near, n - near, cudaMemcpyDefault) ==
                                                 cudaSuccess);
                    });
                };
                const Bank& k = slot_.banks[l];
                if (!up(k.kv, k.far, size_t(k.resident) * kv_row, c.k) || !up(k.idx, nullptr, c.v.size(), c.v))
                    return {Status::Error, "writing an attention cache back failed"};
            }
            return {};
        });
    }

protected:
    const char* batch_name() const override { return "mistral5"; }
    int64_t batch_context() const override { return e_.ctx; }
    BatchShared& batch_shared() override { return e_.batch; }
    cudaStream_t batch_stream() const override { return e_.s; }
    bool batch_captured() const override { return false; }   // the host plans each layer's experts
    bool batch_reserve(const DecodeRequest& r, std::string& err) override {
        const Result res = run([&]() -> Result {
            if (r.n_tokens < 1 || r.n_tokens > kWindow)
                return {Status::Error, "a Nano window holds 1 to 8 rows"};
            if (auto b = e_.back(slot_, r.pos + r.n_tokens); !b.ok())
                return b;
            move_to(r.pos);
            return {};
        });
        err = res.message;
        return res.ok();
    }
    bool batch_stage(const BatchView&, GraphLru<core::CapturedGraph>::Key&, std::string&) override { return true; }
    bool batch_forward(const BatchView& v, std::string& err) override {
        const Result res = run([&]() -> Result {
            std::vector<Seg> segs;
            for (int i = 0; i < v.n; i++) {
                auto* s = static_cast<Session*>(v.ss[i]);
                const auto& w = v.w.segs[size_t(i)];
                if (w.pos0 != s->cursor_)
                    return {Status::Error, "a batch window does not follow its slot's state"};
                segs.push_back({&s->slot_, w.row0, w.rows, s->cursor_});
                s->rows_ = w.rows;
                std::copy(v.w.tokens.begin() + w.row0, v.w.tokens.begin() + w.row0 + w.rows, s->window_);
            }
            e_.trunk(v.w.tokens.data(), v.w.rows, segs.data(), v.n, false, e_.hidden);
            e_.project_window(e_.head, e_.hidden + H, H, e_.batch_logits, V, v.w.rows);
            return {};
        });
        err = res.message;
        return res.ok();
    }
    void batch_take(const BatchView& v, int i) override {
        const auto& w = v.w.segs[size_t(i)];
        check(cudaMemcpyAsync(slot_.hidden + H, e_.hidden + size_t(1 + w.row0) * H, size_t(w.rows) * H * sizeof(float),
                              cudaMemcpyDeviceToDevice, e_.s));
        check(cudaMemcpyAsync(slot_.logits, e_.batch_logits + size_t(w.row0) * V, size_t(w.rows) * V * sizeof(float),
                              cudaMemcpyDeviceToDevice, e_.s));
    }
    const int32_t* batch_draw(const BatchView& v, int i, std::string& err) override {
        const Result res = draw(v.reqs[i]);
        err = res.message;
        return res.ok() ? host_ : nullptr;
    }

private:
    /// The window's rows drawn with the request's sampling, queued: the picks into host_, the last row's logits to r.logits.
    Result draw(const DecodeRequest& r) {
        const int T = r.n_tokens;
        sampling_ = r.sampling ? *r.sampling : kernels::SamplerParams{};
        if (!r.sampling)
            sampling_.greedy = true;
        history_len_ = r.history ? r.history_len : 0;
        if (history_len_ < 0)
            return {Status::Error, "invalid history"};
        if (size_t(history_len_) * kWindow > history_room_) {
            history_room_ = size_t(history_len_) * kWindow;
            history_ = e_.a.allocate<int>(history_room_);
        }
        if (history_len_)
            check(cudaMemcpyAsync(history_, r.history, size_t(T) * size_t(history_len_) * 4, cudaMemcpyHostToDevice, e_.s));
        auto p = sampling_;
        p.logit_bias = draws_.bias();
        if (!p.greedy && p.temperature > 0.f &&
            kernels::sampler_list_len(p.top_k, V) > kernels::kSamplerNarrowMax && !kernels::sampler_wide_reserve(V, e_.s))
            return {Status::Error, "no memory for the sampler"};
        kernels::sample_tokens(slot_.logits, T, V, history_len_ ? history_ : nullptr, history_len_, p, picks_, e_.s);
        check(cudaMemcpyAsync(host_, picks_, size_t(T) * 4, cudaMemcpyDeviceToHost, e_.s));
        if (r.logits)
            check(cudaMemcpyAsync(r.logits, slot_.logits + size_t(T - 1) * V, size_t(V) * 4, cudaMemcpyDeviceToHost, e_.s));
        return {};
    }
    template <class F> Result run(F&& f) {
        try {
            check(cudaSetDevice(0));
            e_.at = &slot_;
            return f();
        } catch (const std::exception& e) {
            return {Status::Error, std::string("mistral5: ") + e.what()};
        }
    }
    size_t banks() const { return kAttention + (e_.drafts ? 1 : 0); }
    core::HeadRows head_rows() const {
        return {slot_.logits, e_.s, history_len_ ? history_ : nullptr, history_len_};
    }
    void copy_row(float* to, const float* from) {
        check(cudaMemcpyAsync(to, from, H * sizeof(float), cudaMemcpyDeviceToDevice, e_.s));
    }
    /// The session stands before `pos`: the last window's rows below it are kept, the rest dropped.
    void move_to(int64_t pos) {
        want_ = 0;
        if (pos == 0 && (cursor_ || rows_)) {
            e_.reset();
            rows_ = cursor_ = fed_ = 0;
        }
        const int64_t kept = pos - cursor_;
        if (kept < 0 || kept > rows_)
            throw std::runtime_error("position " + std::to_string(pos) + " does not follow the running state at " +
                                     std::to_string(cursor_));
        if (kept > 0) {
            commit(slot_.commit, int(kept), e_.s);
            if (e_.drafts && fed_ < pos)
                e_.feed_cells(slot_.hidden + size_t(fed_ - cursor_) * H, window_ + (fed_ - cursor_), int(pos - fed_), fed_);
            copy_row(slot_.hidden, slot_.hidden + size_t(kept) * H);
            cursor_ = fed_ = int(pos);
        }
        if (kept || pos == 0)
            rows_ = 0;
    }
    void step(const float* before, int32_t token, int pos) {
        e_.draft_step(before, token, pos);
        if (!kernels::sample_greedy_top_prob(slot_.draft_logits, 1, V, nullptr, draft_pick_, draft_prob_, e_.s))
            throw std::runtime_error("the draft head did not launch");
        check(cudaMemcpyAsync(host_ + kWindow, draft_pick_, 4, cudaMemcpyDeviceToHost, e_.s));
        check(cudaMemcpyAsync(host_ + kWindow + 1, draft_prob_, 4, cudaMemcpyDeviceToHost, e_.s));
    }

    Engine& e_;
    Slot& slot_;
    core::HeadDraws draws_;
    kernels::SamplerParams sampling_{};
    int cursor_ = 0;              // tokens the committed states hold
    int rows_ = 0;                // rows of the last window, from cursor_, not committed
    int fed_ = 0;                 // drafter cells made from the trunk's own outputs
    int want_ = 0;                // drafts the running chain may still make
    int32_t window_[kWindow] = {};
    int history_len_ = 0;
    size_t history_room_ = 0;
    int *history_ = nullptr, *picks_ = nullptr, *draft_pick_ = nullptr, *host_ = nullptr;
    float *draft_prob_ = nullptr, *prob_scratch_ = nullptr, *prob_out_ = nullptr;
    int32_t* prob_picks_ = nullptr;
};
} // namespace
std::unique_ptr<ModelSession> make_session(Engine& e, Slot& slot) {
    return std::make_unique<Session>(e, slot);
}
} // namespace basalt::models::mistral5
