// src/models/mistral5/engine.cpp - Nano's load, its trunk over rows of a sequence, the routed experts' three homes and
// the drafter's block.
#include "engine.hpp"
#include "pack.hpp"
#include "vision.hpp"
#include "basalt/core/expert_cache.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {
constexpr size_t MiB = 1ull << 20;
constexpr int embed_turns = 4;
constexpr int blocks[] = {0,  2,  4,  5,  7,  9,  11, 12, 14, 16, 18, 20, 21, 23, 25, 27, 29, 30, 32, 34,
                          36, 38, 39, 41, 43, 45, 47, 48, 50, 52, 54, 56, 57, 59, 61, 63, 64, 66, 68, 70};
// A prompt's routing plan, its prices in microseconds. An expert in RAM costs the CPU its read and each of its rows.
constexpr double cpu_expert_us = 60, cpu_row_us = 12;
// A card's first expert sent over and each one; what it has to do besides: a routed row on the main card or the second,
// and a row of the layer itself.
constexpr double link_start_us = 400, link_expert_us = 150, card_row_us[2] = {0.25, 0.6}, layer_row_us = 3;

void on(int device) { check(cudaSetDevice(device)); }
void copy(void* to, const void* from, size_t bytes, cudaMemcpyKind kind, cudaStream_t s) {
    check(cudaMemcpyAsync(to, from, bytes, kind, s));
}
void wait_for(cudaStream_t s, cudaStream_t other) {
    cudaEvent_t e;
    check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    check(cudaEventRecord(e, other));
    check(cudaStreamWaitEvent(s, e, 0));
    check(cudaEventDestroy(e));
}
void load(core::LoadPlan& reads, int fd, uint64_t off, uint64_t bytes, void* to, int dev) {
    core::LoadItem it;
    it.file = fd;
    it.off = off;
    it.bytes = bytes;
    if (dev < 0)
        it.host = static_cast<uint8_t*>(to);
    else {
        it.device = dev;
        it.dev = to;
    }
    reads.add(it);
}
} // namespace

void check(cudaError_t e) {
    if (e != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(e));
}
Options& options() {
    static Options o;
    return o;
}
model::ModelDesc description() {
    model::ModelDesc d;
    d.arch = "mistral5";
    d.n_layers = kLayers;
    d.n_embd = H;
    d.n_vocab = V;
    d.n_expert = E;
    d.n_expert_used = K;
    d.n_ff_exp = I;
    d.n_expert_shared = 1;
    d.context_length = 1048576;
    return d;
}

void* Arena::take(size_t bytes, int device) {
    if (!bytes)
        return nullptr;
    void* p = nullptr;
    if (device < 0)
        check(cudaHostAlloc(&p, bytes, cudaHostAllocPortable | cudaHostAllocMapped));
    else {
        on(device);
        check(cudaMalloc(&p, bytes));
    }
    list.emplace_back(device, p);
    return p;
}
uint8_t* Arena::take_region(size_t bytes) {
    platform::RegionBacking got;
    std::string note;
    void* base = nullptr;
    uint64_t mapped = 0;
    auto* p = static_cast<uint8_t*>(platform::alloc_region(bytes, got, note, {}, 0, base, mapped));
    if (!p)
        throw std::runtime_error("no host memory for the experts: " + note);
    regions.emplace_back(base, mapped);
    platform::advise_no_hugepages(base, mapped);   // small pages, so every expert is spread over the nodes
    const bool spread = platform::interleave_region(base, mapped);
    check(cudaHostRegister(base, mapped, cudaHostRegisterPortable));
    log::info("basalt mistral5", "%.1f GiB of experts in RAM%s", double(bytes) / (1ull << 30),
              spread ? ", spread over the NUMA nodes" : "");
    return p;
}
Arena::~Arena() {
    for (auto [base, mapped] : regions) {
        cudaHostUnregister(base);
        platform::free_region(base, mapped);
    }
    for (auto [dev, p] : list) {
        if (dev < 0)
            cudaFreeHost(p);
        else {
            cudaSetDevice(dev);
            cudaFree(p);
        }
    }
    cudaSetDevice(0);
}

void Card::init(int device, int rows, Arena& a) {
    dev = device;
    on(dev);
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    const size_t most = size_t(rows) * K, bytes = most * (sizeof(Group) + sizeof(Pair) + sizeof(int));
    stage = a.allocate<uint8_t>(staged * expert_bytes, dev);
    mid = a.allocate<uint16_t>(size_t(pairs_max) * I, dev);
    half = a.allocate<uint16_t>(size_t(rows) * L, dev);
    scale = a.allocate<float>(size_t(rows), dev);
    out = a.allocate<float>(size_t(pairs_max) * L, dev);
    sum = a.allocate<float>(size_t(rows) * L, dev);
    plan = a.allocate<uint8_t>(bytes, dev);
    plan_host = a.allocate<uint8_t>(bytes, -1);
    if (dev) {
        x = a.allocate<float>(size_t(rows) * L, dev);
        sum_host = a.allocate<float>(size_t(rows) * L, -1);
    }
}
Card::~Card() {
    if (s) {
        cudaSetDevice(dev);
        cudaStreamSynchronize(s);
        cudaStreamDestroy(s);
        cudaSetDevice(0);
    }
}
Engine::~Engine() {
    if (s) {
        save_profile();
        cudaSetDevice(0);
        cudaStreamSynchronize(s);
        if (routes_ready)
            cudaEventDestroy(routes_ready);
        if (gemm.blas)
            cublasDestroy(gemm.blas);
        cudaStreamDestroy(s);
    }
}

model::Result Engine::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                           std::vector<std::unique_ptr<model::ModelSession>>&) {
    try {
        prepare(req, reads);
        return {};
    } catch (const std::exception& e) {
        return {model::Status::Error, std::string("mistral5: ") + e.what()};
    }
}

void Engine::legacy_dense(const core::ModelFile& file, core::LoadPlan& reads, Commit& gates) {
    const auto dense = file.range("gguf");
    const auto* ts = file.meta().get("tensors");
    const int fd = reads.file(file.path());

    // The dense weights, the embedding table apart: a row of it is read per token, from host memory.
    const auto* table = ts->get("tok_embeddings.weight");
    const size_t table_bytes = size_t(V) * H * 2;
    if (!table || table->get("bytes")->u64() != table_bytes)
        throw std::runtime_error("bad tensor tok_embeddings.weight");
    const uint64_t table_at = table->get("offset")->u64(), after = table_at + table_bytes;
    auto* words = a.allocate<uint8_t>(dense.bytes - table_bytes);
    auto* rows_host = a.allocate<uint8_t>(table_bytes, -1);
    embeddings = reinterpret_cast<const B*>(rows_host);
    load(reads, fd, dense.offset + table_at, table_bytes, rows_host, -1);
    if (table_at)
        load(reads, fd, dense.offset, table_at, words, 0);
    if (after < dense.bytes)
        load(reads, fd, dense.offset + after, dense.bytes - after, words + table_at, 0);

    auto find = [&](const std::string& name, const char* type, size_t bytes) -> const uint8_t* {
        const auto* t = ts->get(name);
        if (!t || !t->get("type") || t->get("type")->s != type || t->get("bytes")->u64() != bytes ||
            t->get("offset")->u64() + bytes > dense.bytes || t->get("offset")->u64() % 256)
            throw std::runtime_error("bad tensor " + name);
        const uint64_t at = t->get("offset")->u64();
        return words + (at < table_at ? at : at - table_bytes);
    };
    auto vec = [&](const std::string& name, size_t n) { return reinterpret_cast<const B*>(find(name, "BF16", n * 2)); };
    // Matrices of `cols` columns whose rows follow each other in the pack, as one.
    auto joined_mat = [&](int cols, const std::vector<std::pair<std::string, int>>& parts) {
        const bool fp8 = ts->get(parts[0].first + ".weight_scale") != nullptr;
        Mat m{nullptr, nullptr, 0, cols};
        for (const auto& [name, n] : parts) {
            const size_t bytes = size_t(n) * cols * (fp8 ? 1 : 2);
            const uint8_t* w = find(name + ".weight", fp8 ? "E4M3" : "BF16", bytes);
            const uint8_t* scale = fp8 ? find(name + ".weight_scale", "E8M0", size_t(n) * cols / 32) : nullptr;
            if (!m.rows) {
                m.w = w;
                m.scale = scale;
            } else {
                const Mat end = m.slice(m.rows, 0);
                if (end.w != w || end.scale != scale)
                    throw std::runtime_error(name + " does not follow its group in the pack");
            }
            m.rows += n;
        }
        return m;
    };
    auto mat = [&](const std::string& name, int n, int cols) { return joined_mat(cols, {{name, n}}); };

    auto attention_of = [&](Layer& l, std::string u) {
        l.qkv = joined_mat(H, {{u + "wq", 4096}, {u + "wk", 256}, {u + "wv", 256}});
        l.o = mat(u + "wo", H, 4096);
        u += "indexer.";
        l.iq = mat(u + "wq_b", 512, H);
        l.ikw = joined_mat(H, {{u + "wk", 128}, {u + "weights_proj", 4}});
        l.qn = vec(u + "q_input_norm.weight", H);
        l.qb = vec(u + "q_input_norm.bias", H);
        l.kn = vec(u + "k_norm.weight", 128);
        l.kb = vec(u + "k_norm.bias", 128);
    };
    auto experts_of = [&](Layer& l, const std::string& p, int index) {
        l.expert = index;
        l.hidden = I;
        l.pre = vec(p + "shortcut_moe_pre_norm.weight", H);
        l.router = joined_mat(H, {{p + "gate", E}, {p + "routed_expert_down_proj", L}});
        l.bias = reinterpret_cast<const float*>(find(p + "router_biases", "F32", E * 4));
        l.up = mat(p + "routed_expert_up_proj", H, L);
        l.enorm = vec(p + "routed_expert_norm.weight", L);
        l.w1 = mat(p + "shared_experts.w1", I, H);
        l.w2 = mat(p + "shared_experts.w2", H, I);
    };
    head = mat("output", V, H);
    last = {vec("wide_residual_readout.read_logit", 3), vec("norm.weight", H), nullptr, nullptr};
    int g = 0, m = 0, e = 0;
    for (int i = 0; i < kLayers; i++) {
        auto& l = layers[size_t(i)];
        const int id = blocks[i];
        std::string p = "layers." + std::to_string(id) + ".";
        auto wide = [&](const std::string& name) {
            const auto c = name + "_connection.";
            return Wide{vec(c + "reader.read_logit", 3), vec(name + "_norm.weight", H),
                        vec(c + "writer.write_logit", 3), vec(c + "writer.discount.retention_logit", 3)};
        };
        l.att = wide(p + "attention");
        const auto u = p + "attention.";
        l.recurrent = ts->get(u + "w_beta.weight") != nullptr;
        if (l.recurrent ? g >= kRecurrent : m >= kAttention)
            throw std::runtime_error("bad layer pattern");
        if (l.recurrent) {
            l.index = g++;
            l.qkv = joined_mat(H, {{u + "wq", 3072}, {u + "wk", 9216}, {u + "wv", 4608}, {u + "wo_gate", 1536},
                                   {u + "w_decay", 24}, {u + "w_beta", 72}});
            l.o = mat(u + "wo", H, 1536);
            l.cq = vec(u + "q_conv1d.weight", 3072 * 4);
            l.ck = vec(u + "k_conv1d.weight", 9216 * 4);
            l.cv = vec(u + "v_conv1d.weight", 4608 * 4);
            l.g = {vec(u + "decay.A_log", 24), vec(u + "decay.dt_bias", 24), vec(u + "o_norm.weight", 1536)};
            gates.g[l.index] = l.g;
        } else {
            l.index = m++;
            attention_of(l, u);
        }
        if (ts->get(p + "gate.weight")) {
            if (e >= kRouted)
                throw std::runtime_error("bad layer pattern");
            l.ff = wide(p + "ffn");
            experts_of(l, p, e++);
            l.sc = {vec(p + "shortcut_moe_reader.read_logit", 3), l.pre, nullptr, nullptr};
        } else if (id == 0 || id == 2 || id == 68 || id == 70) {
            p = "layers." + std::to_string(id + 1) + ".";
            l.ff = wide(p + "ffn");
            l.hidden = 12288;
            l.w1 = mat(p + "ffn.ffn.w1", l.hidden, H);
            l.w2 = mat(p + "ffn.ffn.w2", H, l.hidden);
        }
    }
    if (g != kRecurrent || m != kAttention || e != kRouted)
        throw std::runtime_error("bad layer pattern");
    if (drafts) {
        auto& l = mtp.layer;
        const std::string p = "mtp_layers.0.";
        l.index = kAttention;
        attention_of(l, p + "attention.");
        experts_of(l, p, kRouted);
        mtp.joined = mat("mtp_linear", H, 2 * H);
        mtp.norm_e = vec("mtp_norm_e.weight", H);
        mtp.norm_h = vec("mtp_norm_h.weight", H);
        mtp.norm_a = vec(p + "attention_norm.weight", H);
        mtp.norm_f = vec(p + "ffn_norm.weight", H);
        mtp.norm = vec("mtp_norm.weight", H);
        mtp.head = a.allocate<uint8_t>(size_t(V) * H / 2);
        mtp.head_scale = a.allocate<B>(size_t(V) * H / 32);
    }
}

void Engine::prepare(const model::LoadRequest& req, core::LoadPlan& reads) {
    std::string err;
    core::ModelFile file;
    if (req.paths.size() != 1 || !file.open(req.paths.front(), err) || !file.load_meta(err))
        throw std::runtime_error("expected one Nano pack " + err);
    const auto dense = file.range("gguf"), packed = file.range("experts");
    const auto* ts = file.meta().get("tensors");
    if (!ts || dense.empty() || packed.bytes != expert_bytes * E * kExpertLayers)
        throw std::runtime_error("missing or incompatible Nano model sections");
    if (req.max_context > shape.context_length || req.spec > kWindow)
        throw std::runtime_error("runs --spec 0 to 8, within the model's context");
    const bool published = file.find("experts.layout") != nullptr;
    if (req.vision && !published) {
        // the image encoder's weights stay in host memory; an encode streams them through the main card
        const auto* vt = file.meta().get("vision_tensors");
        const auto* cfg = file.meta().get("hf_config");
        const auto* ve = cfg ? cfg->get("vision_encoder") : nullptr;
        const auto section = file.range("vision/mmproj");
        if (!vt || !ve || section.empty())
            throw std::runtime_error("this pack has no image encoder: convert the checkpoint again");
        Pack p;
        auto num = [&](const char* k) { return ve->get(k)->num(); };
        p.geo = {H, float(cfg->get("norm_eps")->num()), int(num("num_hidden_layers")), int(num("hidden_size")),
                 int(num("intermediate_size")), int(num("num_attention_heads")), int(num("patch_size")),
                 int(num("max_image_size")), int(num("spatial_merge_size")), float(num("rope_theta"))};
        img_token = int(num("image_token_id"));
        img_break = int(num("image_break_token_id"));
        img_end = int(num("image_end_token_id"));
        for (const auto& [name, t] : vt->members)
            p.tensors[name] = {int(t.get("type_id")->u64()), section.offset + t.get("offset")->u64(), t.get("bytes")->u64()};
        vision_path = section.path;
        vision_pack = std::make_unique<Pack>(std::move(p));
        encoder = std::make_unique<ImageEncoder>();
    }
    ctx = req.max_context > 0 ? int(req.max_context) : 8192;
    resident = req.kv_resident > 0 ? int(std::clamp<int64_t>(req.kv_resident, kSelect, ctx)) : ctx;
    spec = std::max(req.spec, 1);
    drafts = req.draft && req.spec > 1;
    dual = req.gpus.cards.size() == 2;
    const int fd = reads.file(file.path());

    on(0);
    check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    check(cudaEventCreateWithFlags(&routes_ready, cudaEventDisableTiming));
    Commit gates{};
    if (published)
        published_dense(file, reads, gates, req.vision);
    else
        legacy_dense(file, reads, gates);

    // Buffers of a chunk
    const size_t T = kChunk;
    if (cublasCreate(&gemm.blas) != CUBLAS_STATUS_SUCCESS || cublasSetStream(gemm.blas, s) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS did not start");
    gemm.x = a.allocate<B>(T * 12288);
    gemm.w = a.allocate<B>(Gemm::weight_values);
    embed_host = a.allocate<B>(embed_turns * T * H, -1);
    embed_dev = a.allocate<B>(T * H);
    residual = a.allocate<float>(T * 3 * H);
    x = a.allocate<float>(T * H);
    y = a.allocate<float>(T * H);
    extra = a.allocate<float>(T * H);
    cut = a.allocate<float>(T * H);
    feed = a.allocate<float>(T * gdp_width);
    rows = a.allocate<float>((T + 3) * gdp_row);
    mixed = a.allocate<float>(T * 4096);
    routed = a.allocate<float>(T * (E + L));
    joined = a.allocate<float>(T * L);
    route_out = a.allocate<float>(T * (L + 2 * K));
    route_host = a.allocate<float>(T * (L + 2 * K), -1);
    cpu_sum = a.allocate<float>(T * L);
    cpu_sum_host = a.allocate<float>(T * L, -1);
    iq = a.allocate<float>(T * 512);
    ikw = a.allocate<float>(T * 132);
    ik = a.allocate<float>(T * idx_row);
    // Reserve enough for a full window at maximum depth. Shorter rows can share the same space in wider tiles.
    const int rows_at_limit = std::clamp((16 << 20) / ctx, kWindow, 128);
    score_room = size_t(rows_at_limit) * (ctx + 17 * kSelect);
    scores = a.allocate<float>(score_room);
    select_bytes = select_scratch_bytes(kWindow);
    select_scratch = a.allocate<uint8_t>(select_bytes);
    hidden = a.allocate<float>((T + 1) * H);
    if (resident < ctx) {
        kv_stage = a.allocate<uint8_t>(size_t(ctx) * kv_row);
        kv_near = a.allocate<uint8_t>(size_t(kWindow) * kSelect * kv_row);
    }
    batch_cap = kWindow * std::min(std::max(req.sessions, 1), 8);
    batch.set_slots(std::max(req.sessions, 1));
    if (batch_cap > kWindow)
        batch_logits = a.allocate<float>(size_t(batch_cap) * V);
    slots.resize(size_t(std::max(req.sessions, 1)));
    for (auto& sl : slots) {
        sl.states = a.allocate<float>(size_t(kRecurrent) * state_width);
        sl.win_rows = a.allocate<float>(size_t(kRecurrent) * (3 + kWindow) * gdp_row);
        sl.win_qkv = a.allocate<float>(size_t(kRecurrent) * kWindow * gdp_width);
        sl.commit = gates;
        sl.commit.state = sl.states;
        sl.commit.rows = sl.win_rows;
        sl.commit.qkv = sl.win_qkv;
        sl.hidden = a.allocate<float>((kWindow + 1) * H);
        sl.logits = a.allocate<float>(size_t(kWindow) * V);
        sl.cells = std::make_unique<core::PooledKv>();
        for (int b = 0; b < kAttention + (drafts ? 1 : 0); b++) {
            auto& k = sl.banks[size_t(b)];
            k.kv = static_cast<uint8_t*>(sl.cells->add(kv_row, resident, err));
            k.idx = static_cast<uint8_t*>(sl.cells->add(idx_cell, ctx, err));
            if (!k.kv || !k.idx)
                throw std::runtime_error("no address range for the attention cells: " + err);
            k.far = resident < ctx ? a.allocate<uint8_t>(size_t(ctx) * kv_row, -1) : nullptr;
            k.resident = resident;
        }
        if (drafts) {
            sl.draft_state = a.allocate<float>(H);
            sl.draft_logits = a.allocate<float>(V);
        }
    }
    main.init(0, kChunk, a);
    main.x = route_out;
    if (dual) {
        peer.init(1, kChunk, a);
        peer_sum = a.allocate<float>(T * L);
    }

    // The experts by how often a profile says they run: the second card works beside the layers, so it takes the first.
    std::vector<int> ranked;
    std::vector<bool> seen(size_t(kExpertLayers) * E);
    auto rank = [&](int id) {
        if (!seen[size_t(id)] && (drafts || id < kRouted * E)) {
            seen[size_t(id)] = true;
            ranked.push_back(id);
        }
    };
    if (!req.expert_profile.empty()) {
        std::vector<std::pair<int32_t, int32_t>> list;
        int64_t slots = 0;
        uint64_t bytes = 0;
        if (!platform::file_size(req.expert_profile, bytes) ||
            !core::read_expert_profile(core::FileRange{req.expert_profile, 0, bytes}, kLayers, E, list, slots, err))
            throw std::runtime_error("expert profile: " + err);
        for (auto [layer, id] : list)
            if (layer < kExpertLayers)
                rank(layer * E + id);
    }
    const size_t listed = ranked.size();
    profiled = listed > 0;
    for (int id = 0; id < E; id++)
        for (int layer = 0; layer < kExpertLayers; layer++)
            rank(layer * E + id);
    homes.assign(size_t(kExpertLayers) * E, {});
    counts.assign(homes.size(), 0);
    auto room = [&](int device, size_t keep) {
        size_t free, total;
        on(device);
        check(cudaMemGetInfo(&free, &total));
        return (free > keep ? free - keep : 0) / expert_bytes;
    };
    // the second card's share stays where it is; the rest is in RAM, the main card copying the most used of it
    size_t at = 0;
    if (dual) {
        const size_t n = std::min(ranked.size(), room(1, MiB * size_t(std::max(400, req.peer_reserve_mib))));
        auto* to = peer.weights = a.allocate<uint8_t>(n * expert_bytes, 1);
        std::sort(ranked.begin(), ranked.begin() + long(n));   // file order, so the reads run forward
        for (size_t i = 0; i < n; i++) {
            homes[size_t(ranked[i])] = {1, to + i * expert_bytes, nullptr};
            load(reads, fd, packed.offset + size_t(ranked[i]) * expert_bytes, expert_bytes, to + i * expert_bytes, 1);
        }
        placed[1] = int(n);
        at = n;
    }
    copy_order.assign(ranked.begin() + long(at), ranked.end());
    std::vector<int> by_file = copy_order;
    std::sort(by_file.begin(), by_file.end());
    auto* ram = main.weights = by_file.empty() ? nullptr : a.take_region(by_file.size() * expert_bytes);
    for (size_t i = 0; i < by_file.size(); i++) {
        const int id = by_file[i];
        homes[size_t(id)] = {2, ram + i * expert_bytes, ram + i * expert_bytes};
        load(reads, fd, packed.offset + size_t(id) * expert_bytes, expert_bytes, ram + i * expert_bytes, -1);
    }
    keep_free = MiB * size_t(std::max(700, req.vram_reserve_mib));
    pool.pool.set_budget(UINT64_MAX);
    const size_t most = std::min(copy_order.size(), room(0, keep_free)) / copy_step * copy_step;
    if (most && !copies.open(most * expert_bytes, err, 1))
        throw std::runtime_error("no address range for the expert copies: " + err);
    const auto n = kernels::cpu::start_pool_workers(req.pool_workers, req.pool_affinity_given, req.pool_affinity);
    cpu = std::make_unique<CpuExperts>(n.workers);
    on(0);
    placed[2] = int(copy_order.size());
    log::info("basalt mistral5", "experts main=%d peer=%d ram=%d (%zu by profile), context=%d, slots=%zu, spec=%d", placed[0],
              placed[1], placed[2], listed, ctx, slots.size(), drafts ? spec : 0);
    if (resident < ctx)
        log::info("basalt mistral5", "keys and values: the first %d cells of a layer on the card, the rest in host memory",
                  resident);
}

model::Result Engine::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    try {
        on(0);
        if (!mx8_planes.empty())
            unpack_published();
        if (drafts) {
            constexpr int tile = int(Gemm::weight_values / H);
            for (int r = 0; r < V; r += tile) {
                const size_t pos = size_t(r) * H;
                pack_head_tile(head.slice(r, std::min(tile, V - r)), mtp.head + pos / 2, mtp.head_scale + pos / 32, gemm.w, s);
            }
        }
        for (auto& sl : slots) {
            at = &sl;
            reset();
        }
        uint64_t first = 0;   // room for every slot's first cells, so a conversation's start sends no copy back
        for (auto& sl : slots)
            first += sl.cells->least_backing();
        refill(first);
        copies_full = copied;
        log::info("basalt mistral5", "the main card copies %d experts; a conversation's cells take their room as it grows", placed[0]);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(s));
        for (auto& sl : slots)
            sessions.push_back(make_session(*this, sl));
        return {};
    } catch (const std::exception& e) {
        return {model::Status::Error, e.what()};
    }
}
void Engine::set_copies(size_t n) {
    check(cudaStreamSynchronize(s));
    check(cudaStreamSynchronize(main.s));
    for (size_t i = n; i < copied; i++) {
        auto& h = homes[size_t(copy_order[i])];
        h = {2, h.ram, h.ram};
    }
    if (n < copied) {
        copied = n;
        copies.trim(n * expert_bytes);
    }
    std::string err;
    for (; copied < n; copied += copy_step) {
        if (!copies.ensure((copied + copy_step) * expert_bytes, keep_free, err, s))
            break;
        for (size_t i = copied; i < copied + copy_step; i++) {
            uint8_t* to = copies.data() + i * expert_bytes;
            copy(to, homes[size_t(copy_order[i])].ram, expert_bytes, cudaMemcpyHostToDevice, s);
        }
        check(cudaStreamSynchronize(s));
        for (size_t i = copied; i < copied + copy_step; i++)
            homes[size_t(copy_order[i])] = {0, copies.data() + i * expert_bytes, homes[size_t(copy_order[i])].ram};
    }
    if (placed[0] && int(copied) != placed[0])
        log::info("basalt mistral5", "the main card copies %zu experts (%+d)", copied, int(copied) - placed[0]);
    placed[0] = int(copied);
    placed[2] = int(copy_order.size() - copied);
}
void Engine::refill(uint64_t spare) {
    size_t free, total;
    on(0);
    check(cudaMemGetInfo(&free, &total));
    const uint64_t keep = keep_free + spare;
    const size_t more = free > keep ? (free - keep) / (copy_step * expert_bytes) * copy_step : 0;
    const size_t n = std::min(copies.capacity() / expert_bytes / copy_step * copy_step, copied + more);
    if (n > copied)
        set_copies(n);
}
model::Result Engine::back(Slot& sl, int64_t positions) {
    positions = std::min<int64_t>(positions, ctx);
    if (positions <= sl.cells->backed())
        return {};
    on(0);
    make_room(sl.cells->growth(positions));
    bool refused = false;
    std::string err;
    if (!sl.cells->back(positions, pool, s, refused, err, keep_free))
        return {refused || sl.cells->out_of_memory() ? model::Status::Refused : model::Status::Error,
                "mistral5: the card has no room for the cells of " + std::to_string(positions) + " positions: " + err};
    return {};
}
void Engine::make_room(uint64_t bytes) {
    on(0);
    size_t free, total;
    check(cudaMemGetInfo(&free, &total));
    if (free < bytes + keep_free && copied) {
        const size_t short_by = (bytes + keep_free - free + expert_bytes - 1) / expert_bytes;
        const size_t drop = std::min(copied, (short_by + copy_step - 1) / copy_step * copy_step);
        set_copies(copied - drop);
    }
}
void Engine::trim(Slot& sl, int64_t positions) {
    on(0);
    sl.cells->trim(positions, pool);
}
void Engine::stage_encoder() {
    if (encoder->staged())
        return;
    std::string err;
    const int fd = platform::open_fd_utf8(vision_path);
    const bool staged = fd >= 0 && encoder->stage(*vision_pack, fd, err);
    if (fd >= 0)
        platform::close_fd(fd);
    if (!staged)
        throw std::runtime_error("the image encoder did not load: " + (fd < 0 ? vision_path : err));
    log::info("basalt mistral5", "image encoder: %.1f GiB in host memory, %.0f MiB of the main card while it reads a picture",
              double(encoder->weights_bytes()) / (1ull << 30), double(encoder->region_bytes()) / (1 << 20));
}
std::string Engine::gpu_report(int card) const {
    return card < 2 ? std::to_string(placed[size_t(card)]) + " experts" : std::string();
}
void Engine::reset() {
    check(cudaMemsetAsync(at->states, 0, size_t(kRecurrent) * state_width * sizeof(float), s));
    check(cudaMemsetAsync(at->win_rows, 0, size_t(kRecurrent) * (3 + kWindow) * gdp_row * sizeof(float), s));
    check(cudaMemsetAsync(at->hidden, 0, H * sizeof(float), s));
}

void Engine::embed(const int32_t* tokens, int T) {
    B* to = embed_host + size_t(embed_turn) * kChunk * H;
    embed_turn = (embed_turn + 1) % embed_turns;
    for (int t = 0; t < T; t++)
        std::memcpy(to + size_t(t) * H, embeddings + size_t(tokens[t]) * H, H * sizeof(B));
    copy(embed_dev, to, size_t(T) * H * sizeof(B), cudaMemcpyHostToDevice, s);
}
void Engine::attention(const Layer& l, int T, const Seg* segs, int n_segs) {
    project_any(l.qkv, x, H, rows, mqa_row, T);
    project_any(l.ikw, x, H, ikw, 132, T);
    norm(l.kn, l.kb, ikw, 132, ik, idx_row, idx_row, T, s);
    bool sparse = false;
    for (int g = 0; g < n_segs; g++)
        sparse |= segs[g].pos + segs[g].rows > kSelect;
    // The normalized rows are dead after the query projection. Reuse their space for the packed queries.
    auto* packed = reinterpret_cast<B*>(cut);
    if (sparse) {
        norm(l.qn, l.qb, x, H, cut, H, H, T, s);
        project_any(l.iq, cut, H, iq, 512, T);
        pack_index_queries(iq, packed, T, s);
    }
    for (int g = 0; g < n_segs; g++) {
        const Seg& sg = segs[g];
        at = sg.slot;
        const int r0 = sg.row0, n_rows = sg.rows, pos = sg.pos;
        const bool window = n_rows <= kWindow;
        const Bank& own = bank(l);
        append(own, rows + size_t(r0) * mqa_row + 4096, rows + size_t(r0) * mqa_row + 4352, mqa_row,
               ik + size_t(r0) * idx_row, pos, n_rows, s);
        // Past the resident cells, a prompt chunk's rows read most of the layer's, which come together on the card at
        // once; a window's rows gather the cells they select.
        Bank read = own;
        const bool spilled = pos + n_rows > own.resident;
        if (spilled && !window) {
            copy(kv_stage, own.kv, size_t(own.resident) * kv_row, cudaMemcpyDeviceToDevice, s);
            copy(kv_stage + size_t(own.resident) * kv_row, own.far + size_t(own.resident) * kv_row,
                 size_t(pos + n_rows - own.resident) * kv_row, cudaMemcpyHostToDevice, s);
            read.kv = kv_stage;
        }
        // One index score per visible cell, then 16 heads of attention scores and one selected index per key.
        static_assert(sizeof(float) == sizeof(int));
        const int stride = pos + n_rows;
        const int tile = std::min(128, int(score_room / (stride + 17 * kSelect)));
        float* key_score = scores + size_t(tile) * stride;
        auto* cells = reinterpret_cast<int*>(key_score + size_t(tile) * 16 * kSelect);
        for (int r = 0; r < n_rows; r += tile) {
            const int n = std::min(tile, n_rows - r), cell = pos + r;
            const size_t row = size_t(r0 + r);
            const bool pick = cell + n > kSelect;
            if (pick) {
                score_cells(read, packed + row * 512, ikw + row * 132 + 128, 132, scores, stride, cell, n, s);
                select_cells(scores, stride, cells, cell, n, select_scratch, select_bytes, s);
                if (spilled && window)
                    gather(own, cells, kv_near, cell, n, s);
            }
            attend(read, rows + row * mqa_row, mqa_row, pick ? cells : nullptr, key_score, mixed + row * 4096, cell, n, s,
                   spilled && pick && window ? kv_near : nullptr);
        }
    }
    project_any(l.o, mixed, 4096, y, H, T);
}
void Engine::mix(const Layer& l, int T, const Seg* segs, int n_segs, bool keep) {
    read_norm(l.att, residual, x, T, s);
    if (!l.recurrent)
        attention(l, T, segs, n_segs);
    else if (keep) {
        at = segs[0].slot;
        float* state = at->states + size_t(l.index) * state_width;
        float* win = at->win_rows + size_t(l.index) * (3 + kWindow) * gdp_row;
        const size_t before = 3 * size_t(gdp_row) * sizeof(float);
        float* now = rows + 3 * size_t(gdp_row);
        copy(rows, win, before, cudaMemcpyDeviceToDevice, s);
        project_rows(l.qkv, x, H, now, gdp_row, T);
        if (l.ab.w) project_rows(l.ab, x, H, now + l.qkv.rows, gdp_row, T);
        copy(win, rows + size_t(T) * gdp_row, before, cudaMemcpyDeviceToDevice, s);
        conv(l.cq, l.ck, l.cv, rows, feed, T, s);
        recur(l.g, state, feed, now + gdp_width, mixed, true, T, s);
        project_rows(l.o, mixed, 1536, y, H, T);
    } else {
        // every row's projection at once; each slot's rows then run on its own convolution rows and state
        project_window(l.qkv, x, H, rows, gdp_row, T);
        if (l.ab.w) project_window(l.ab, x, H, rows + l.qkv.rows, gdp_row, T);
        for (int g = 0; g < n_segs; g++) {
            const Seg& sg = segs[g];
            Slot& sl = *sg.slot;
            float* win = sl.win_rows + size_t(l.index) * (3 + kWindow) * gdp_row;
            float* now = win + 3 * size_t(gdp_row);
            float* qkv = sl.win_qkv + size_t(l.index) * kWindow * gdp_width;
            copy(now, rows + size_t(sg.row0) * gdp_row, size_t(sg.rows) * gdp_row * sizeof(float), cudaMemcpyDeviceToDevice, s);
            conv(l.cq, l.ck, l.cv, win, qkv, sg.rows, s);
            recur(l.g, sl.states + size_t(l.index) * state_width, qkv, now + gdp_width, mixed + size_t(sg.row0) * 1536,
                  false, sg.rows, s);
        }
        project_window(l.o, mixed, 1536, y, H, T);
    }
    write(l.att, residual, y, nullptr, T, s);
}

// Routes the rows and brings the routes to the host. What the caller launches next runs while send() plans.
void Engine::pick(const Layer& l, const float* shortcut, int T) {
    project_any(l.router, shortcut, H, routed, E + L, T);
    route(routed, E + L, l.bias, route_out, T, s);
    copy(route_host, route_out, size_t(T) * (L + 2 * K) * sizeof(float), cudaMemcpyDeviceToHost, s);
    check(cudaEventRecord(routes_ready, s));
}
// Starts the routed experts on the cards and the CPU, beside the layer's own work.
void Engine::send(const Layer& l, int T) {
    // The mixer was queued behind the route copy and can run while the host plans the experts.
    check(cudaEventSynchronize(routes_ready));
    const float* share = route_host + size_t(T) * L;
    const int* id = reinterpret_cast<const int*>(share + size_t(T) * K);
    order.clear();
    for (int t = 0; t < T; t++)
        for (int j = 0; j < K; j++) {
            auto& list = by_expert[size_t(id[t * K + j])];
            if (list.empty())
                order.push_back(id[t * K + j]);
            list.emplace_back(t * K + j, share[t * K + j]);
        }
    std::vector<int> ram, sent[2];
    Card* cards[2] = {&main, &peer};
    for (Card* c : cards) {
        c->groups.clear();
        c->pairs.clear();
        c->slots.assign(size_t(T) * K, -1);
    }
    double cpu_us = 0, link_us[2] = {link_start_us + layer_row_us * T, link_start_us};
    const size_t base = size_t(l.expert) * E;
    for (int e : order) {
        const auto& h = homes[base + size_t(e)];
        const auto n = by_expert[size_t(e)].size();
        if (windowed)
            counts[base + size_t(e)] += n;
        (h.tier == 1 ? served.offloaded : served.lookups) += int64_t(n);
        if (h.tier == 0)
            served.hits += int64_t(n);
        if (h.tier == 2) {
            ram.push_back(e);
            cpu_us += cpu_expert_us + cpu_row_us * double(n);
        } else {
            sent[h.tier].push_back(e);
            link_us[h.tier] += card_row_us[h.tier] * double(n);
        }
    }
    // Experts in RAM run on the CPU. Of a prompt's, those with the most rows go to a card while that ends the layer
    // sooner; never of a window's, whose rows must not depend on how many it has.
    std::stable_sort(ram.begin(), ram.end(), [&](int p, int q) { return by_expert[size_t(p)].size() > by_expert[size_t(q)].size(); });
    const size_t resident[2] = {sent[0].size(), sent[1].size()};
    size_t moved = 0;
    for (; !windowed && moved < ram.size(); moved++) {
        const int c = dual && link_us[1] <= link_us[0] ? 1 : 0;
        const double left = cpu_us - cpu_expert_us - cpu_row_us * double(by_expert[size_t(ram[moved])].size());
        if (std::max(left, link_us[c] + link_expert_us) >= cpu_us)
            break;
        link_us[c] += link_expert_us;
        cpu_us = left;
        sent[c].push_back(ram[moved]);
    }
    cpu_groups.clear();
    for (size_t i = moved; i < ram.size(); i++) {
        CpuGroup g{homes[base + size_t(ram[i])].w, {}, {}};
        for (auto [slot, w] : by_expert[size_t(ram[i])]) {
            g.slot.push_back(slot);
            g.share.push_back(w);
        }
        cpu_groups.push_back(std::move(g));
    }
    if (!cpu_groups.empty())
        cpu->start(route_host, T, cpu_groups);

    for (int c = 1; c >= 0; c--) {
        Card& card = *cards[c];
        card.ran = !sent[c].empty();
        if (!card.ran)
            continue;
        // batches of at most pairs_max rows and `staged` experts sent over; a group's first pair counts from its batch
        struct Batch {
            int g0, p0, g1, p1;
            std::vector<const uint8_t*> from;
        };
        std::vector<Batch> batches{{0, 0, 0, 0, {}}};
        for (size_t i = 0; i < sent[c].size(); i++) {
            const int e = sent[c][i];
            auto& list = by_expert[size_t(e)];
            const uint8_t* w = homes[base + size_t(e)].w;
            const bool travels = i >= resident[c];
            int stage_slot = -1;
            for (size_t k = 0; k < list.size(); k += kTile) {
                const int n = int(std::min<size_t>(kTile, list.size() - k));
                if (int(card.pairs.size()) + n - batches.back().p0 > Card::pairs_max ||
                    (travels && stage_slot < 0 && batches.back().from.size() == size_t(Card::staged))) {
                    batches.push_back({int(card.groups.size()), int(card.pairs.size()), 0, 0, {}});
                    stage_slot = -1;
                }
                auto& b = batches.back();
                if (travels && stage_slot < 0) {
                    stage_slot = int(b.from.size());
                    b.from.push_back(w);
                }
                card.groups.push_back({travels ? card.stage + size_t(stage_slot) * expert_bytes : w,
                                       int(card.pairs.size()) - b.p0, n});
                for (int j = 0; j < n; j++) {
                    const auto [slot, weight] = list[k + size_t(j)];
                    card.slots[size_t(slot)] = int(card.pairs.size());
                    card.pairs.push_back({slot / K, weight});
                }
                b.g1 = int(card.groups.size());
                b.p1 = int(card.pairs.size());
            }
        }
        const size_t gb = card.groups.size() * sizeof(Group), pb = card.pairs.size() * sizeof(Pair),
                     sb = card.slots.size() * sizeof(int);
        std::memcpy(card.plan_host, card.groups.data(), gb);
        std::memcpy(card.plan_host + gb, card.pairs.data(), pb);
        std::memcpy(card.plan_host + gb + pb, card.slots.data(), sb);
        on(card.dev);
        copy(card.plan, card.plan_host, gb + pb + sb, cudaMemcpyHostToDevice, card.s);
        if (card.dev)
            copy(card.x, route_host, size_t(T) * L * sizeof(float), cudaMemcpyHostToDevice, card.s);
        check(cudaMemsetAsync(card.sum, 0, size_t(T) * L * sizeof(float), card.s));
        auto* groups = reinterpret_cast<const Group*>(card.plan);
        auto* pairs = reinterpret_cast<const Pair*>(card.plan + gb);
        auto* slots = reinterpret_cast<const int*>(card.plan + gb + pb);
        expert_input(card.x, card.half, card.scale, T, card.s);
        for (const Batch& b : batches) {
            for (size_t i = 0; i < b.from.size(); i++)
                copy(card.stage + i * expert_bytes, b.from[i], expert_bytes, cudaMemcpyHostToDevice, card.s);
            expert_up(groups + b.g0, b.g1 - b.g0, pairs + b.p0, card.half, card.scale, card.mid, card.s);
            expert_down(groups + b.g0, b.g1 - b.g0, pairs + b.p0, card.mid, card.out, card.s);
            expert_sum(slots, card.out, b.p0, b.p1, card.sum, T, card.s);
        }
        if (card.dev)
            copy(card.sum_host, card.sum, size_t(T) * L * sizeof(float), cudaMemcpyDeviceToHost, card.s);
    }
    on(0);
    for (int e : order)
        by_expert[size_t(e)].clear();
}
// The routed experts' part of the layer, in `extra`.
void Engine::collect(const Layer& l, int T) {
    const size_t bytes = size_t(T) * L * sizeof(float);
    const float* parts[3] = {};
    int n = 0;
    if (main.ran) {
        wait_for(s, main.s);
        parts[n++] = main.sum;
    }
    if (!cpu_groups.empty()) {
        cpu->finish(cpu_sum_host);
        copy(cpu_sum, cpu_sum_host, bytes, cudaMemcpyHostToDevice, s);
        parts[n++] = cpu_sum;
    }
    if (peer.ran) {
        on(1);
        check(cudaStreamSynchronize(peer.s));
        on(0);
        copy(peer_sum, peer.sum_host, bytes, cudaMemcpyHostToDevice, s);
        parts[n++] = peer_sum;
    }
    join(l.enorm, parts[0], parts[1], parts[2], joined, T, s);
    project_any(l.up, joined, L, extra, H, T);
}

void Engine::trunk(const int32_t* tokens, int T, const Seg* segs, int n_segs, bool keep, float* out, const float* picture) {
    for (int t = 0; t < T; t++)
        if (tokens[t] < 0 || tokens[t] >= V)
            throw std::runtime_error("token out of range");
    for (int g = 0; g < n_segs; g++)
        if (segs[g].pos < 0 || segs[g].pos + segs[g].rows > ctx)
            throw std::runtime_error("position out of range");
    windowed = !keep;
    if (picture) {
        copy(extra, picture, size_t(T) * H * sizeof(float), cudaMemcpyHostToDevice, s);
        embed_rows(extra, residual, T, s);
    } else {
        embed(tokens, T);
        embed_wide(embed_dev, residual, T, s);
    }
    for (const auto& l : layers) {
        if (l.expert >= 0) {
            read_norm(l.sc, residual, cut, T, s);
            pick(l, cut, T);
        }
        mix(l, T, segs, n_segs, keep);
        if (l.expert >= 0)
            send(l, T);
        if (!l.hidden)
            continue;
        read_norm(l.ff, residual, x, T, s);
        project_any(l.w1, x, H, feed, l.hidden, T, true);
        project_any(l.w2, feed, l.hidden, y, H, T);
        if (l.expert >= 0)
            collect(l, T);
        write(l.ff, residual, y, l.expert >= 0 ? extra : nullptr, T, s);
    }
    read_norm(last, residual, out + H, T, s);
    check(cudaGetLastError());
}

// The drafter's input of each token: its embedding and the state before it.
void Engine::feed_cells(const float* before, const int32_t* tokens, int T, int pos) {
    auto& l = mtp.layer;
    embed(tokens, T);
    embed_plain(embed_dev, x, T, s);
    norm(mtp.norm_e, nullptr, x, H, feed, 2 * H, H, T, s);
    norm(mtp.norm_h, nullptr, before, H, feed + H, 2 * H, H, T, s);
    project_rows(mtp.joined, feed, 2 * H, cut, H, T);
    norm(mtp.norm_a, nullptr, cut, H, x, H, H, T, s);
    project_rows(l.qkv.slice(4096, 512), x, H, rows, 512, T);
    project_rows(l.ikw.slice(0, 128), x, H, ikw, 128, T);
    norm(l.kn, l.kb, ikw, 128, ik, idx_row, idx_row, T, s);
    append(bank(l), rows, rows + 256, 512, ik, pos, T, s);
}
void Engine::draft_step(const float* before, int32_t token, int pos) {
    auto& l = mtp.layer;
    float *in = residual, *mid = residual + H, *out = residual + 2 * H;
    windowed = true;
    const Seg one{at, 0, 1, pos};
    embed(&token, 1);
    embed_plain(embed_dev, x, 1, s);
    norm(mtp.norm_e, nullptr, x, H, feed, 2 * H, H, 1, s);
    norm(mtp.norm_h, nullptr, before, H, feed + H, 2 * H, H, 1, s);
    project_rows(mtp.joined, feed, 2 * H, in, H, 1);
    norm(l.pre, nullptr, in, H, cut, H, H, 1, s);
    pick(l, cut, 1);
    norm(mtp.norm_a, nullptr, in, H, x, H, H, 1, s);
    attention(l, 1, &one, 1);
    send(l, 1);
    add(mid, in, y, nullptr, H, 1, s);
    norm(mtp.norm_f, nullptr, mid, H, x, H, H, 1, s);
    project_rows(l.w1, x, H, feed, I, 1, true);
    project_rows(l.w2, feed, I, y, H, 1);
    collect(l, 1);
    add(out, mid, y, extra, H, 1, s);
    norm(mtp.norm, nullptr, out, H, at->draft_state, H, H, 1, s);
    head4(mtp.head, mtp.head_scale, at->draft_state, at->draft_logits, s);
}

// The run's routing counts as an expert profile: the most used first.
void Engine::save_profile() const {
    const auto& path = options().profile_save;
    if (path.empty())
        return;
    std::vector<int> ids(homes.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::stable_sort(ids.begin(), ids.end(), [&](int p, int q) { return counts[size_t(p)] > counts[size_t(q)]; });
    std::vector<uint32_t> out{1, uint32_t(kLayers), uint32_t(E), uint32_t(ids.size()), uint32_t(ids.size())};
    for (int id : ids)
        out.push_back(uint32_t(id / E) | uint32_t(id % E) << 16);
    std::FILE* f = std::fopen(path.c_str(), "wb");
    if (!f || std::fwrite(out.data(), 4, out.size(), f) != out.size())
        log::error("basalt mistral5", "expert profile not saved: %s", path.c_str());
    if (f)
        std::fclose(f);
}
std::unique_ptr<model::LoadedModel> make_engine() { return std::make_unique<Engine>(); }
} // namespace basalt::models::mistral5
