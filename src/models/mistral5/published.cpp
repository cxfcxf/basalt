// src/models/mistral5/published.cpp - load the consolidated Nano pack with block MXFP8 and ggml MXFP4.
#include "engine.hpp"
#include "pack.hpp"
#include "vision.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace {

const core::Json* field(const core::Json& j, const std::string& key) {
    const auto* v = j.get(key);
    if (!v) throw std::runtime_error("missing Nano field " + key);
    return v;
}

void check_layout(const core::ModelFile& file) {
    std::vector<uint8_t> bytes;
    std::string err;
    if (!file.read("experts.layout", bytes, err)) throw std::runtime_error(err);
    std::istringstream in(std::string(bytes.begin(), bytes.end()));
    std::string line;
    int layer = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line.front() == '#') continue;
        int id, u, d;
        uint64_t off, stride;
        std::istringstream row(line);
        if (!(row >> id >> u >> d >> off >> stride) || id != layer || u != 39 || d != 39 ||
            stride != expert_bytes || off != uint64_t(layer) * E * expert_bytes)
            throw std::runtime_error("expected contiguous MXFP4 up/down expert pairs");
        ++layer;
    }
    if (layer != kExpertLayers) throw std::runtime_error("incomplete Nano expert layout");
}

} // namespace

void Engine::published_dense(const core::ModelFile& file, core::LoadPlan& reads, Commit& gates, bool vision) {
    check_layout(file);
    const auto& kv = *field(file.meta(), "gguf_kv");
    const auto& ts = *field(file.meta(), "tensors");
    const auto dense = file.range("gguf");
    const int fd = reads.file(file.path());
    const auto& pattern = field(kv, "mistral5.layer_pattern")->s;
    if (pattern != "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-" ||
        field(kv, "mistral5.expert_count")->u64() != E || field(kv, "mistral5.expert_used_count")->u64() != K ||
        field(kv, "mistral5.attention.indexer.top_k")->u64() != kSelect)
        throw std::runtime_error("unsupported Nano layer geometry");

    auto tensor = [&](const std::string& name) {
        const auto& t = *field(ts, name);
        const auto off = field(t, "offset")->u64(), n = field(t, "bytes")->u64();
        if (!n || off > dense.bytes || n > dense.bytes - off)
            throw std::runtime_error("out-of-range Nano tensor " + name);
        return TensorRef{int(field(t, "type_id")->u64()), dense.offset + off, n};
    };
    auto read = [&](const std::string& name, int type, size_t bytes, void* dst, bool host = false,
                    core::Conv conv = core::Conv::Copy) {
        const auto t = tensor(name);
        if (t.type != type || t.bytes != bytes) throw std::runtime_error("wrong Nano tensor format or size: " + name);
        core::LoadItem it;
        it.file = fd;
        it.off = t.offset;
        it.bytes = t.bytes;
        it.conv = conv;
        if (host) it.host = static_cast<uint8_t*>(dst);
        else it.dev = dst;
        reads.add(it);
    };
    auto vec = [&](const std::string& name, size_t n) {
        auto* p = a.allocate<B>(n);
        read(name, 0, n * sizeof(float), p, false, core::Conv::Bf16High);
        return p;
    };
    auto wide = [&](const std::string& b) {
        return Wide{vec(b + "_read", 3), vec(b + "_norm", H), vec(b + "_write", 3), vec(b + "_retain", 3)};
    };
    auto mx = [&](const std::string& name, int n, int cols) {
        const size_t count = size_t(n) * cols, bytes = count / 128 * 132;
        auto* w = a.allocate<uint8_t>(bytes);
        read(name, 46, bytes, w);
        Mat mat{w, w + count, n, cols};
        mx8_planes.push_back(mat);
        return mat;
    };
    auto bf = [&](const std::string& name, int n, int cols) {
        const size_t count = size_t(n) * cols;
        auto* w = a.allocate<B>(count);
        read(name, 30, count * sizeof(B), w);
        return Mat{w, nullptr, n, cols};
    };
    auto attention = [&](Layer& l, const std::string& b) {
        l.qkv = mx(b + "attn_qkv", mqa_row, H);
        l.o = mx(b + "attn_out", H, 4096);
        l.iq = mx(b + "idx_q", 512, H);
        l.ikw = bf(b + "idx_kw", 144, H).slice(0, 132);   // omit the padded rows
        l.qn = vec(b + "idx_q_norm", H);
        l.qb = vec(b + "idx_q_norm_b", H);
        l.kn = vec(b + "idx_k_norm", 128);
        l.kb = vec(b + "idx_k_norm_b", 128);
    };
    auto experts = [&](Layer& l, const std::string& b, int index) {
        l.expert = index;
        l.hidden = I;
        l.pre = vec(b + "moe_norm", H);
        auto* joined_w = a.allocate<B>((E + L) * H);
        read(b + "moe_router", 30, E * H * sizeof(B), joined_w);
        read(b + "moe_lat_down", 30, L * H * sizeof(B), joined_w + E * H);
        l.router = {joined_w, nullptr, E + L, H};
        auto* bias = a.allocate<float>(E);
        read(b + "moe_router_bias", 0, E * sizeof(float), bias);
        l.bias = bias;
        l.up = bf(b + "moe_lat_up", H, L);
        l.enorm = vec(b + "moe_lat_norm", L);
        l.w1 = mx(b + "shexp_up", I, H);
        l.w2 = mx(b + "shexp_down", H, I);
    };

    auto* emb = a.allocate<B>(size_t(V) * H, -1);
    read("token_embd", 30, size_t(V) * H * sizeof(B), emb, true);
    embeddings = emb;
    head = mx("output", V, H);
    last = {vec("readout", 3), vec("output_norm", H), nullptr, nullptr};
    int g = 0, m = 0, e = 0, i = 0;
    for (size_t id = 0; id < pattern.size(); ++id) {
        const auto b = "blk." + std::to_string(id) + ".";
        if (pattern[id] == '-') {
            auto& l = layers.at(size_t(i - 1));
            l.ff = wide(b + "ffn");
            l.hidden = 12288;
            l.w1 = mx(b + "ffn_up", l.hidden, H);
            l.w2 = mx(b + "ffn_down", H, l.hidden);
            continue;
        }
        auto& l = layers.at(size_t(i++));
        l.att = wide(b + "attn");
        l.recurrent = pattern[id] == 'M';
        if (l.recurrent) {
            l.index = g++;
            l.qkv = mx(b + "gdp_in", gdp_width + 1536, H);
            l.ab = bf(b + "gdp_ab", 96, H);
            l.o = mx(b + "gdp_out", H, 1536);
            l.cq = vec(b + "gdp_conv", gdp_width * 4);
            l.ck = l.cq + 3072 * 4;
            l.cv = l.ck + 9216 * 4;
            l.g = {vec(b + "gdp_a_log", 24), vec(b + "gdp_dt_bias", 24), vec(b + "gdp_norm", 1536)};
            gates.g[l.index] = l.g;
        } else {
            l.index = m++;
            attention(l, b);
        }
        if (id + 1 < pattern.size() && pattern[id + 1] == 'E') {
            ++id;
            l.ff = wide(b + "ffn");
            experts(l, b, e++);
            l.sc = {vec(b + "moe_read", 3), l.pre, nullptr, nullptr};
        }
    }
    if (i != kLayers || g != kRecurrent || m != kAttention || e != kRouted)
        throw std::runtime_error("unexpected Nano layer counts");
    if (drafts) {
        mtp.layer.index = kAttention;
        attention(mtp.layer, "mtp.");
        experts(mtp.layer, "mtp.", kRouted);
        mtp.joined = mx("mtp.eh_proj", H, 2 * H);
        mtp.norm_e = vec("mtp.enorm", H);
        mtp.norm_h = vec("mtp.hnorm", H);
        mtp.norm_a = vec("mtp.attn_norm", H);
        mtp.norm_f = vec("mtp.ffn_norm", H);
        mtp.norm = vec("mtp.norm", H);
        mtp.head = a.allocate<uint8_t>(size_t(V) * H / 2);
        mtp.head_scale = a.allocate<B>(size_t(V) * H / 32);
    }
    if (vision) {
        auto num = [&](const std::string& key) { return field(kv, "mistral5.vision." + key)->num(); };
        Pack p;
        p.geo = {H, float(field(kv, "mistral5.attention.layer_norm_rms_epsilon")->num()), int(num("block_count")),
                 int(num("embedding_length")), int(num("feed_forward_length")), int(num("head_count")),
                 int(num("patch_size")), int(num("image_size")), int(num("spatial_merge_size")), float(num("rope.freq_base"))};
        img_token = int(num("image_token_id"));
        img_break = int(num("image_break_token_id"));
        img_end = int(num("image_end_token_id"));
        for (const auto& entry : ts.members)
            if (entry.first.starts_with("v.")) p.tensors.emplace(entry.first, tensor(entry.first));
        vision_path = dense.path;
        vision_pack = std::make_unique<Pack>(std::move(p));
        encoder = std::make_unique<ImageEncoder>();
    }
}

// Use the existing prompt and expert staging buffers before any session or elastic expert copy can read the weights.
void Engine::unpack_published() {
    constexpr size_t stage_bytes = Card::staged * expert_bytes;
    static_assert(size_t(kChunk) * gdp_row * sizeof(float) >= size_t(V) * H / 32);
    auto* scales = reinterpret_cast<uint8_t*>(rows);
    for (const auto& mat : mx8_planes) {
        auto* w = static_cast<uint8_t*>(const_cast<void*>(mat.w));
        const size_t groups = size_t(mat.rows) * mat.cols / 128;
        // Codes occupy less space than their source. Copy chunks forward, saving the scales until all reads finish.
        for (size_t pos = 0; pos < groups;) {
            const size_t n = std::min(groups - pos, stage_bytes / 132);
            check(cudaMemcpyAsync(main.stage, w + pos * 132, n * 132, cudaMemcpyDeviceToDevice, s));
            split_mx8(main.stage, w + pos * 128, scales + pos * 4, n, s);
            pos += n;
        }
        check(cudaMemcpyAsync(w + groups * 128, scales, groups * 4, cudaMemcpyDeviceToDevice, s));
    }
    check(cudaStreamSynchronize(s));
    mx8_planes.clear();
    const auto unpack = [](Card& c, int count) {
        if (!count) return;
        check(cudaSetDevice(c.dev));
        constexpr int chunk = Card::staged / 2;
        auto* output = c.stage + size_t(chunk) * expert_bytes;
        const bool host = c.dev == 0;
        for (int i = 0; i < count; i += chunk) {
            auto* part = c.weights + size_t(i) * expert_bytes;
            const int n = std::min(chunk, count - i);
            const size_t bytes = size_t(n) * expert_bytes;
            check(cudaMemcpyAsync(c.stage, part, bytes, host ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, c.s));
            split_mx4(c.stage, output, n, c.s);
            check(cudaMemcpyAsync(part, output, bytes, host ? cudaMemcpyDeviceToHost : cudaMemcpyDeviceToDevice, c.s));
        }
        check(cudaGetLastError());
    };
    unpack(peer, placed[1]);
    unpack(main, placed[2]);
    if (placed[1]) {
        check(cudaSetDevice(1));
        check(cudaStreamSynchronize(peer.s));
    }
    check(cudaSetDevice(0));
    check(cudaStreamSynchronize(main.s));
    log::info("basalt mistral5", "published Nano pack: MXFP8 projections and %d MXFP4 experts ready", placed[1] + placed[2]);
}

} // namespace basalt::models::mistral5
