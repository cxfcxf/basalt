// src/models/mistral5/session_state.cpp - a Mistral 5 session's memory from the model's KV pool (continuous.md): its cells
// (every cache's of a position side by side in one range) backed as the conversation grows, its state (one fixed region)
// with its first position; and the conversation's running state and cells for checkpoints and swap preemption.
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"

#include <sys/mman.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <thread>
#include <cstdio>
#include <mutex>

namespace basalt::models::mistral5 {

namespace {
constexpr int kCellFormat = 0x4d35;   // a conversation image of this model's cells: the range's bytes as they lie
constexpr int kSplitFormat = 0x4d37;  // --kv-resident's: the indexer range's bytes, then the key/value rows (below)

// --kv-resident's key/value rows as one image, a position's rows of every cache side by side as in the card's range (stride
// kcs), so a prefix of it is the image of the prefix: the disk tier cuts and shares images by position. Positions from
// `resident` on come from (to_image) or go to each cache's packed rows in RAM; `at` and `n` a span of the image's bytes there.
void far_span(uint8_t* img, size_t at, size_t n, int64_t resident, int64_t kcs, const uint8_t* kv_cells,
              const std::vector<SdsaCache*>& caches, bool to_image) {
    const size_t stride = (size_t) kcs, end = at + n;
    for (SdsaCache* c : caches) {
        const size_t rb = kv_row_bytes(c->fmt), off = (size_t) (c->kv - kv_cells);
        for (size_t p = at / stride; p * stride < end; ++p) {
            const size_t lo = std::max(at, p * stride + off), hi = std::min(end, p * stride + off + rb);
            if (lo >= hi) continue;
            uint8_t* far = c->far + (p - (size_t) resident) * rb + (lo - p * stride - off);
            if (to_image) std::memcpy(img + (lo - at), far, hi - lo);
            else std::memcpy(far, img + (lo - at), hi - lo);
        }
    }
}
bool split_rows(core::ConversationBuffer& img, int64_t positions, int64_t resident, int64_t kcs, uint8_t* kv_cells,
                const std::vector<SdsaCache*>& caches, bool to_image) {
    const size_t near = (size_t) std::min(positions, resident) * (size_t) kcs, all = (size_t) positions * (size_t) kcs;
    const bool ok = img.visit(0, near, [&](uint8_t* p, size_t n, size_t at) {
        return core::device_copy(to_image ? p : kv_cells + at, to_image ? kv_cells + at : p, n,
                                 to_image ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice) == cudaSuccess;
    });
    return ok && img.visit(near, all - near, [&](uint8_t* p, size_t n, size_t at) {
        constexpr size_t kPart = 8ull << 20;   // gigabytes for a long conversation: a few threads
        const size_t parts = std::clamp<size_t>(n / kPart, 1, 8), step = (n + parts - 1) / parts;
        std::vector<std::thread> t;
        for (size_t i = 1; i < parts; ++i)
            t.emplace_back([&, i] { far_span(p + i * step, at + i * step, std::min(step, n - i * step), resident, kcs, kv_cells, caches, to_image); });
        far_span(p, at, std::min(step, n), resident, kcs, kv_cells, caches, to_image);
        for (std::thread& x : t) x.join();
        return true;
    });
}
}

// --kv-resident: the far rows of positions up to `positions` page-locked (whole grains, each cache's piece on its own),
// so the card reads and writes them at their own addresses.
bool Session::far_grow(int64_t positions, std::string& err) {
    if (!resident_ || positions <= resident_) return true;
    const int64_t want = std::min(far_span_, (positions - resident_ + kFarGrain - 1) / kFarGrain * kFarGrain);
    if (want <= far_reg_) return true;
    for (SdsaCache* c : far_caches()) {
        const size_t rb = kv_row_bytes(c->fmt);
        void* at = c->far + (size_t) far_reg_ * rb;
        const size_t bytes = (size_t) (want - far_reg_) * rb;
        if (cudaHostRegister(at, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped) != cudaSuccess) {
            cudaGetLastError();
            err = "--kv-resident: cannot page-lock " + std::to_string(bytes >> 20) + " MiB of RAM for the far rows";
            return false;
        }
        far_regs_.push_back({at, bytes});
    }
    far_reg_ = want;
    far_marks_.push_back(want);
    return true;
}

void Session::far_stage(const SdsaCache& c, int64_t rows, uint8_t* to) {
    const size_t rb = kv_row_bytes(c.fmt);
    int64_t at = 0;
    for (const int64_t mark : far_marks_) {
        const int64_t end = std::min(mark, rows);
        if (end <= at) continue;
        if (cudaMemcpyAsync(to + (size_t) at * rb, c.far + (size_t) at * rb, (size_t) (end - at) * rb, cudaMemcpyHostToDevice, stream_) !=
            cudaSuccess)
            break;
        at = end;
    }
    if (at < rows) {
        cudaGetLastError();
        throw std::runtime_error("mistral5: the far key/value rows did not copy to the card");
    }
}

// The far rows' RAM given back (the conversation left the card).
void Session::far_release() {
    if (far_regs_.empty()) return;
    if (stream_) cudaStreamSynchronize(stream_);
    for (const auto& [at, bytes] : far_regs_) {
        cudaHostUnregister(at);
        madvise(at, bytes, MADV_DONTNEED);
    }
    cudaGetLastError();
    far_regs_.clear();
    far_marks_.clear();
    far_reg_ = 0;
}

bool Session::ensure(int64_t positions, bool& refused, std::string& err) {
    refused = false;
    if (positions <= backed_) return true;
    if (positions > m_.context()) {
        err = "position " + std::to_string(positions - 1) + " is past the context of " + std::to_string(m_.context());
        return false;
    }
    if (!far_grow(positions, err)) return false;
    core::SharedKvPool& pool = m_.kv_pool();
    {
        const std::lock_guard<std::mutex> lk(pool.mu);
        const uint64_t need = pk_.growth(positions);
        if (need > pool.pool.free()) {
            refused = true;
            err = "the KV pool has no room for " + std::to_string(positions) + " positions in this slot (" +
                  std::to_string(pool.pool.free() >> 20) + " MiB free, " + std::to_string(need >> 20) + " MiB needed)";
            return false;
        }
    }
    // the card short of room: the tier's grown slots close, then it lends part of its copies, then all of them; what the
    // cells leave it takes back (a prompt's lend stays until the prompt ends)
    core::ExpertTier* const tier = m_.tier();
    bool lent = false;
    for (int attempt = 0;; ++attempt) {
        bool short_pool = false;
        std::string e;
        if (pk_.back(positions, pool, stream_, short_pool, e, tier->free_floor())) break;
        bool pool_short = false;
        {
            const std::lock_guard<std::mutex> lk(pool.mu);
            pool_short = pk_.growth(positions) > pool.pool.free();
        }
        if (pool_short || !pk_.usable()) {   // the pool is short (refused), or a map failed for another reason than room
            refused = pool_short;
            err = "the caches cannot grow to " + std::to_string(positions) + " positions: " + e;
            return false;
        }
        if (tier->frozen() || attempt == 3) {
            if (lent && !take_back(err)) return false;
            refused = true;
            size_t fr = 0, tot = 0;
            cudaMemGetInfo(&fr, &tot);
            err = "the caches cannot grow to " + std::to_string(positions) + " positions (" + std::to_string(pk_.growth(positions) >> 20) +
                  " MiB, " + std::to_string(fr >> 20) + " MiB free): " + e +
                  "; a smaller --max-context leaves more for the expert tier";
            return false;
        }
        if (!prompt_end(err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
        if (attempt == 0) {
            tier->shrink();
        } else if (attempt == 1 && tier->partial_lend() && tier->lend(pk_.growth(positions))) {
            lent = true;
        } else {
            std::string r;
            if (lent && !tier->reclaim(r)) basalt::log::warn("basalt mistral5", "the expert tier: %s", r.c_str());
            tier->lend_all();
            lent = true;
            attempt = 2;
        }
        tier->settle();   // the slots given up are unmapped once their experts' copies landed
        if (!m_.experts()->prompt_begin(stream_, err) || cudaStreamSynchronize(stream_) != cudaSuccess) return false;
    }
    backed_ = positions;
    return !lent || take_back(err);
}

// The tier's copies back where the card has room for them (they refill), its tables rebuilt.
bool Session::take_back(std::string& err) {
    core::ExpertTier* const tier = m_.tier();
    std::string r;
    if (!tier->reclaim(r, true))
        basalt::log::warn("basalt mistral5", "the caches kept part of the expert copies: %s", r.c_str());
    return m_.experts()->prompt_begin(stream_, err) && cudaStreamSynchronize(stream_) == cudaSuccess;
}

model::Result Session::ensured(int64_t positions) {
    bool refused = false;
    std::string err;
    if (ensure(positions, refused, err)) return {};
    return {refused ? model::Status::Refused : model::Status::Error, "mistral5: " + err};
}

model::Result Session::kv_back(int64_t positions) { return ensured(positions); }

void Session::kv_trim(int64_t positions) {
    positions = std::max<int64_t>(positions, 0);
    if (positions >= backed_) return;
    cudaStreamSynchronize(stream_);
    pk_.trim(positions, m_.kv_pool());
    backed_ = positions;
    if (positions == 0) {
        stale_ = false;
        far_release();
    }   // the conversation left the card: the next starts at 0 or is restored
}

std::string Session::kv_pool_line() const {
    char line[200];
    const core::KvPool& p = m_.kv_pool().pool;
    std::snprintf(line, sizeof line, "KV pool %.0f of %.0f MiB free, this slot backs %.0f MiB", (double) p.free() / 1048576.0,
                  (double) p.budget() / 1048576.0, (double) pk_.backing() / 1048576.0);
    return line;
}

// The running state: the DeltaProduct layers' kept states and convolution histories, and the MTP block's last final state.
// It is the state at the conversation's settled position: a save first moves the kept state on by the last window's
// kept rows.
size_t Session::running_bytes() const {
    const size_t conv = (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4;
    return gs_floats_ * 4 + conv + (m_.mtp() ? (size_t) g_.n_embd * 4 : 0);
}

model::Result Session::running_state(int64_t pos, bool save, core::RunningState& st) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative checkpoint position"};
    std::string err;
    if (save) {
        if (stale_ || backed_ == 0) return {model::Status::Error, "mistral5: the conversation has no state to save"};
        if (!prompt_end(err) || !settle(pos, err)) return {model::Status::Error, "mistral5: " + err};
    } else if (model::Result r = ensured(std::max<int64_t>(backed_, std::max<int64_t>(pos, 1))); !r.ok()) {
        return r;
    }
    st.regions.push_back({gs_, gs_floats_ * 4});
    st.regions.push_back({gconv_, (size_t) g_.gdp_layers() * (g_.gdp.conv - 1) * g_.gdp.conv_cols() * 4});
    if (m_.mtp()) st.regions.push_back({h_last_, (size_t) g_.n_embd * 4});
    st.stream = stream_;
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t*) {
    if (pos < 0) return {model::Status::Error, "mistral5: a negative restored position"};
    hist_.resize((size_t) std::min<int64_t>(pos, (int64_t) hist_.size()));
    win_pos_ = pos;
    win_rows_ = 0;
    mtp_next_ = m_.mtp() && pos > 0 ? pos - 1 : 0;
    head_rows_ = 0;
    stale_ = false;
    return {};
}

model::Result Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > backed_) return {model::Status::Error, "mistral5: positions that were never run"};
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    kv.clear();
    core::ConversationKv k;
    k.format = resident_ ? kSplitFormat : kCellFormat;
    k.page_size = 1;
    k.cells = positions;
    k.head_dim = cs_;
    k.k.resize_for_overwrite((size_t) positions * (size_t) cs_);
    if (!k.k.visit(0, k.k.size(), [&](uint8_t* p, size_t n, size_t at) {
            return core::device_copy(p, cells_ + at, n, cudaMemcpyDeviceToHost) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: reading the cells back failed"};
    if (resident_) {
        const auto caches = far_caches();
        k.v.resize_for_overwrite((size_t) positions * (size_t) kcs_);
        if (!split_rows(k.v, positions, resident_, kcs_, kv_cells_, caches, true))
            return {model::Status::Error, "mistral5: reading the key/value rows back failed"};
    }
    kv.push_back(std::move(k));
    return {};
}

model::Result Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > m_.context()) return {model::Status::Error, "mistral5: positions past the context"};
    if (kv.size() != 1 || kv[0].format != (resident_ ? kSplitFormat : kCellFormat) || kv[0].cells != positions ||
        kv[0].head_dim != cs_ || kv[0].k.size() < (size_t) positions * (size_t) cs_ ||
        (resident_ && kv[0].v.size() < (size_t) positions * (size_t) kcs_))
        return {model::Status::Error, "mistral5: a parked conversation has other cells"};
    if (model::Result r = ensured(std::max<int64_t>(positions, 1)); !r.ok()) return r;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "mistral5: the session stream failed"};
    if (!kv[0].k.visit(0, (size_t) positions * (size_t) cs_, [&](const uint8_t* p, size_t n, size_t at) {
            return core::device_copy(cells_ + at, p, n, cudaMemcpyHostToDevice) == cudaSuccess;
        }))
        return {model::Status::Error, "mistral5: writing the cells back failed"};
    if (resident_ && !split_rows(const_cast<core::ConversationBuffer&>(kv[0].v), positions, resident_, kcs_, kv_cells_, far_caches(), false))
        return {model::Status::Error, "mistral5: writing the key/value rows back failed"};
    return {};
}

}  // namespace basalt::models::mistral5
