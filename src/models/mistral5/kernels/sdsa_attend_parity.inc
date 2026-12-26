// Give the prefix exactly its strided rows. Separate mapped allocations catch reads across a page.
struct SplitCache {
    SdsaCache c{};
    std::vector<uint8_t*> pages;
    SplitCache(KvFmt fmt, int prefix, int64_t keys) {
        const size_t rb = kv_row_bytes(fmt);
        c.fmt = fmt;
        c.cs = (int64_t) rb + 192;
        c.resident = prefix;
        c.kv = zeros<uint8_t>((size_t) prefix * c.cs);
        std::vector<uint8_t*> table;
        for (int64_t i = prefix; i < keys; i += kKvPage) {
            uint8_t *page = nullptr, *mapped = nullptr;
            ck(cudaHostAlloc((void**) &page, kKvPage * rb, cudaHostAllocMapped), "mapped KV");
            ck(cudaHostGetDevicePointer((void**) &mapped, page, 0), "mapped KV pointer");
            std::memset(page, 0, kKvPage * rb);
            pages.push_back(page);
            table.push_back(mapped);
        }
        c.pages = dev(table);
    }
    ~SplitCache() {
        cudaFree(c.kv);
        cudaFree(c.pages);
        cudaFree(c.staged);
        for (auto* p : pages) cudaFreeHost(p);
    }
};

void test_attend_and_q8_parity(cudaStream_t st) {
    constexpr int kHeads = 16, kTop = 2048;
    const int64_t n_keys = 4096;
    const float scale = 1.0f / std::sqrt((float) kSdsaHeadDim);
    const int64_t ld_q = (int64_t) kHeads * kSdsaHeadDim + 2 * kSdsaHeadDim;

    std::vector<float> k_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 301), v_in = rnd((size_t) n_keys * kSdsaHeadDim, -3.f, 3.f, 302);
    auto k_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 305), v_in2 = rnd((size_t) n_keys * kSdsaHeadDim, -2.f, 2.f, 306);
    auto q_in = rnd((size_t) 16 * ld_q, -1.5f, 1.5f, 303);
    std::vector<int32_t> all_pos((size_t) n_keys), sel_h((size_t) 16 * kTop); std::iota(all_pos.begin(), all_pos.end(), 0);
    for (int r = 0; r < 16; ++r) for (int i = 0; i < kTop; ++i) sel_h[(size_t) r * kTop + i] = (int32_t) ((i * 2 + r) % n_keys);
    const std::vector<int32_t> qpos_h = {0, 31, 128, 2500, 127, 2047, 3999, 512, 3500, 129, 2048, 4095, 2175, 2176, 3000, 2049};
    float *d_k = dev(k_in), *d_v = dev(v_in), *d_k2 = dev(k_in2), *d_v2 = dev(v_in2), *d_q = dev(q_in);
    int32_t *d_all_pos = dev(all_pos), *d_qpos = dev(qpos_h), *d_sel = dev(sel_h);
    void* d_scr = zeros<uint8_t>(attn_scratch_bytes(16, kHeads, kTop, n_keys));
    float *d_out = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim), *d_out_rows = zeros<float>((size_t) 16 * kHeads * kSdsaHeadDim);
    float* d_out1 = zeros<float>((size_t) kHeads * kSdsaHeadDim);
    const size_t q8_bytes = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 16);
    void *d_q8_fused = zeros<uint8_t>(q8_bytes), *d_q8_ref = zeros<uint8_t>(q8_bytes);

    for (KvFmt fmt : {KvFmt::Fp8, KvFmt::Int8, KvFmt::Bf16}) {
        SdsaCache cache{};
        cache.fmt = fmt;
        cache.kv = zeros<uint8_t>((size_t) n_keys * kv_row_bytes(fmt));
        kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, cache, st);

        for (int rows : {1, 4, 16}) {
            ck(cudaMemsetAsync(d_out, 0, (size_t) rows * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out");
            ck(cudaMemsetAsync(d_q8_fused, 0, basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows), st), "zero q8f");
            ck(cudaMemsetAsync(d_q8_ref, 0, basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows), st), "zero q8r");
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_out, st);
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, rows, kHeads, kTop, scale, cache, n_keys, d_scr, d_q8_fused, st);
            basalt::kernels::native_quantize_q8_1(d_out, d_q8_ref, kHeads * kSdsaHeadDim, rows, st);
            ck(cudaStreamSynchronize(st), "attend q8 parity");

            const size_t nb = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, rows);
            const auto bf = host(static_cast<const uint8_t*>(d_q8_fused), nb);
            const auto br = host(static_cast<const uint8_t*>(d_q8_ref), nb);
            char msg[128];
            std::snprintf(msg, sizeof(msg), "sdsa_attend_q8_1 bit-exact vs sdsa_attend+quant (fmt=%d, rows=%d)", (int) fmt, rows);
            expect(bf == br, msg);
        }

        // Row-independence: row 3 (sparse 2048 keys) alone vs inside 16-row call
        sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, cache, n_keys, d_scr, d_out1, st);
        ck(cudaStreamSynchronize(st), "row independence");
        const auto h16 = host(d_out, (size_t) 16 * kHeads * kSdsaHeadDim);
        const auto h1 = host(d_out1, (size_t) kHeads * kSdsaHeadDim);
        bool row_indep = true;
        for (size_t i = 0; i < h1.size(); ++i)
            if (h1[i] != h16[(size_t) 3 * kHeads * kSdsaHeadDim + i]) row_indep = false;
        expect(row_indep, "sdsa_attend row-independent (rows=1 bit-exact vs rows=16)");

        if (fmt == KvFmt::Int8) {
            // Cross the score buffer boundary with a short tail. Each block must read its own query and choices.
            constexpr int limit = 1024, rows = limit + 1, width = kHeads * kSdsaHeadDim;
            const int pass = sdsa_pass_rows(limit, st);
            expect(pass > 0 && pass <= limit, "sdsa_pass_rows: within the score buffer");
            std::vector<int32_t> sel((size_t) rows * kTop);
            for (int r = 0; r < rows; ++r)
                for (int j = 0; j < kTop; ++j) sel[(size_t) r * kTop + j] = 2 * j + ((r + j) & 1);
            auto* ids = dev(sel);
            auto* pos = dev(std::vector<int32_t>(rows, (int32_t) n_keys - 1));
            auto* query = dev(rnd((size_t) rows * ld_q, -1.5f, 1.5f, 311));
            auto* dst = zeros<float>((size_t) rows * width);
            const auto run = [&](int count) {
                ck(cudaMemsetAsync(dst, 0, (size_t) rows * width * sizeof(float), st), "clear prompt rows");
                for (int r = 0; r < rows; r += count)
                    sdsa_attend_rows(query + r * ld_q, ld_q, pos + r, ids + r * kTop, std::min(count, rows - r), kHeads,
                                     kTop, scale, cache, dst + r * width, st);
                ck(cudaStreamSynchronize(st), "split prompt rows");
                return host(dst, (size_t) rows * width);
            };
            const auto ref = run(limit);
            if (pass > 0) {
                const auto got = run(pass);
                expect(std::memcmp(got.data(), ref.data(), ref.size() * sizeof(float)) == 0, "prompt row passes: same bits");
            }
            cudaFree(ids), cudaFree(pos), cudaFree(query), cudaFree(dst);
        }

        // Whole-row prompt kernel sdsa_attend_rows vs chunked sdsa_attend (exact when nk <= 64) and FP64 reference
        // on all multi-chunk rows (nk > 64) — strictly tighter than comparing TC against BF16 sdsa_attend.
        ck(cudaMemsetAsync(d_out_rows, 0, (size_t) 16 * kHeads * kSdsaHeadDim * sizeof(float), st), "zero out_rows");
        sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, cache, d_out_rows, st);
        ck(cudaStreamSynchronize(st), "attend_rows parity");
        const auto hrows = host(d_out_rows, (size_t) 16 * kHeads * kSdsaHeadDim);
        bool single_chunk_exact = true;
        for (int r = 0; r < 16; ++r) {
            if (std::min(qpos_h[(size_t) r] + 1, kTop) > 64) continue;
            for (int i = 0; i < kHeads * kSdsaHeadDim; ++i)
                if (hrows[(size_t) r * kHeads * kSdsaHeadDim + i] != h16[(size_t) r * kHeads * kSdsaHeadDim + i])
                    single_chunk_exact = false;
        }
        char rmsg[160];
        std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_rows single-chunk exact (fmt=%d)", (int) fmt);
        expect(single_chunk_exact, rmsg);

        // Multi-slot row_kv pointer table with distinct pooled-stride caches (cs != 0) on sdsa_attend_q8_1.
        {
            const int64_t cs = (int64_t) kv_row_bytes(fmt) + 192;
            SdsaCache c_a{}, c_b{};
            c_a.fmt = fmt; c_a.cs = cs; c_a.kv = zeros<uint8_t>((size_t) n_keys * cs);
            c_b.fmt = fmt; c_b.cs = cs; c_b.kv = zeros<uint8_t>((size_t) n_keys * cs);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_a, st);
            kv_store(d_k2, d_v2, kSdsaHeadDim, d_all_pos, (int) n_keys, c_b, st);

            const KvRows h_tab[4] = {c_a.rows(), c_b.rows(), c_a.rows(), c_b.rows()};
            KvRows* d_tab = nullptr;
            ck(cudaMalloc((void**) &d_tab, sizeof(h_tab)), "malloc tab");
            ck(cudaMemcpyAsync(d_tab, h_tab, sizeof(h_tab), cudaMemcpyHostToDevice, st), "cpy tab");
            SdsaCache none = c_a;
            none.kv = nullptr;
            const size_t nb4 = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 4);
            const size_t row_q8_b = basalt::kernels::native_q8_1_bytes(kHeads * kSdsaHeadDim, 1);
            ck(cudaMemsetAsync(d_q8_fused, 0, nb4, st), "zero q8 tab");
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, none, n_keys, d_scr, d_q8_fused, st, d_tab);

            for (int r = 0; r < 4; ++r) {
                const SdsaCache& cr = (r & 1) ? c_b : c_a;
                sdsa_attend(d_q + (size_t) r * ld_q, ld_q, d_qpos + r, d_sel + (size_t) r * kTop, 1, kHeads, kTop, scale, cr,
                            n_keys, d_scr, d_out1, st);
                basalt::kernels::native_quantize_q8_1(d_out1, static_cast<uint8_t*>(d_q8_ref) + (size_t) r * row_q8_b,
                                                      kHeads * kSdsaHeadDim, 1, st);
            }
            ck(cudaStreamSynchronize(st), "row_kv q8 parity");
            const auto b_tab = host(static_cast<const uint8_t*>(d_q8_fused), nb4);
            const auto b_ref = host(static_cast<const uint8_t*>(d_q8_ref), nb4);
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend_q8_1 row_kv multi-cache strided bit-exact (fmt=%d)", (int) fmt);
            expect(b_tab == b_ref, rmsg);

            SplitCache a(fmt, 128, n_keys), b(fmt, 128, n_keys);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, a.c, st);
            kv_store(d_k2, d_v2, kSdsaHeadDim, d_all_pos, (int) n_keys, b.c, st);
            const KvRows split_tab[] = {a.c.rows(), b.c.rows(), a.c.rows(), b.c.rows()};
            ck(cudaMemcpyAsync(d_tab, split_tab, sizeof(split_tab), cudaMemcpyHostToDevice, st), "split row table");
            ck(cudaMemsetAsync(d_q8_fused, 0, nb4, st), "clear split output");
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, a.c, n_keys, d_scr, d_q8_fused, st, d_tab);
            ck(cudaStreamSynchronize(st), "split table");
            expect(host(static_cast<const uint8_t*>(d_q8_fused), nb4) == b_ref, "mapped multi-slot q8 bits");

            a.c.gathered = zeros<uint8_t>((size_t) 16 * kTop * kv_row_bytes(fmt));
            ck(cudaMemsetAsync(d_q8_fused, 0, nb4, st), "clear gathered output");
            sdsa_attend_q8_1(d_q, ld_q, d_qpos, d_sel, 4, kHeads, kTop, scale, a.c, n_keys, d_scr, d_q8_fused, st, d_tab);
            ck(cudaStreamSynchronize(st), "gathered table");
            expect(host(static_cast<const uint8_t*>(d_q8_fused), nb4) == b_ref, "gathered multi-slot q8 bits");
            sdsa_attend(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, a.c, n_keys, d_scr, d_out, st);
            ck(cudaStreamSynchronize(st), "gathered single cache");
            const auto single = host(d_out, h16.size());
            expect(std::memcmp(single.data(), h16.data(), h16.size() * sizeof(float)) == 0, "gathered solo attention bits");
            cudaFree(a.c.gathered);
            a.c.gathered = nullptr;
            const size_t bytes = kv_row_bytes(fmt);
            const auto packed = host(cache.kv, (size_t) n_keys * bytes);
            const auto prefix = host(a.c.kv, (size_t) a.c.resident * a.c.cs);
            bool same = true;
            for (int i = 0; i < n_keys; ++i) {
                const int j = i - a.c.resident;
                const auto* p = j < 0 ? prefix.data() + i * a.c.cs : a.pages[j / kKvPage] + (j % kKvPage) * bytes;
                if (std::memcmp(p, packed.data() + i * bytes, bytes)) same = false;
            }
            expect(same, "strided prefix and mapped K/V bytes");
            for (bool stage : {false, true}) {
                if (stage) a.c.staged = dev(std::vector<uint8_t>(packed.begin() + a.c.resident * bytes, packed.end()));
                sdsa_attend(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, a.c, n_keys, d_scr, d_out, st);
                sdsa_attend_rows(d_q, ld_q, d_qpos, d_sel, 16, kHeads, kTop, scale, a.c, d_out_rows, st);
                ck(cudaStreamSynchronize(st), "split attention");
                const auto out = host(d_out, h16.size()), prompt = host(d_out_rows, hrows.size());
                expect(std::memcmp(out.data(), h16.data(), h16.size() * sizeof(float)) == 0 &&
                       std::memcmp(prompt.data(), hrows.data(), hrows.size() * sizeof(float)) == 0,
                       stage ? "staged attention bits" : "mapped attention bits");
            }

            // Also test 4-byte-only stride fallback (not 16-byte aligned).
            const int64_t cs4 = (int64_t) kv_row_bytes(fmt) + 4;
            SdsaCache c_u4{};
            c_u4.fmt = fmt; c_u4.cs = cs4; c_u4.kv = zeros<uint8_t>((size_t) n_keys * cs4);
            kv_store(d_k, d_v, kSdsaHeadDim, d_all_pos, (int) n_keys, c_u4, st);
            sdsa_attend(d_q + 3 * ld_q, ld_q, d_qpos + 3, d_sel + 3 * kTop, 1, kHeads, kTop, scale, c_u4, n_keys, d_scr,
                        d_out1, st);
            ck(cudaStreamSynchronize(st), "unaligned cs4 parity");
            std::snprintf(rmsg, sizeof(rmsg), "sdsa_attend 4B-strided fallback bit-exact (fmt=%d)", (int) fmt);
            expect(host(d_out1, (size_t) kHeads * kSdsaHeadDim) == h1, rmsg);

            cudaFree(d_tab);
            cudaFree(c_a.kv);
            cudaFree(c_b.kv);
            cudaFree(c_u4.kv);
        }

        // FP64 CPU reference on row 3 (sparse top_k=2048) against stored cache rows.
        const auto h_kv = host(cache.kv, (size_t) n_keys * kv_row_bytes(fmt));
        const size_t rb = kv_row_bytes(fmt);
        auto decode_vec = [&](int64_t key, int part, double out_v[kSdsaHeadDim]) {
            const uint8_t* row = h_kv.data() + (size_t) key * rb;
            if (fmt == KvFmt::Bf16) {
                const uint16_t* bp = reinterpret_cast<const uint16_t*>(row) + part * kSdsaHeadDim;
                for (int d = 0; d < kSdsaHeadDim; ++d) out_v[d] = (double) host_bf16(bp[d]);
            } else {
                float sc[4];
                std::memcpy(sc, row + 2 * kSdsaHeadDim, sizeof(sc));
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const uint8_t c = row[part * kSdsaHeadDim + d];
                    const double raw = fmt == KvFmt::Fp8 ? (double) host_e4m3(c) : (double) (int8_t) c;
                    out_v[d] = raw * (double) sc[part * 2 + (d >= 128 ? 1 : 0)];
                }
            }
        };
        // Check ALL multi-chunk rows (nk > 64) against FP64 for sdsa_attend_rows (strictly < 5e-3)
        // and row 3 (nk = 2048) against FP64 for both sdsa_attend and sdsa_attend_rows.
        double max_abs = 0.0, max_rel = 0.0, max_abs_rows = 0.0, max_abs_mc = 0.0, mc_bf16_diff = 0.0;
        for (int r = 0; r < 16; ++r) {
            const int nk_r = std::min(qpos_h[(size_t) r] + 1, kTop);
            if (nk_r <= 64) continue;
            for (int h = 0; h < kHeads; ++h) {
                std::vector<double> scores((size_t) nk_r);
                double mx = -1e300, sum = 0.0, acc[kSdsaHeadDim] = {};
                for (int ki = 0; ki < nk_r; ++ki) {
                    const int64_t key = qpos_h[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                    double kv_k[kSdsaHeadDim]; decode_vec(key, 0, kv_k);
                    double dot = 0.0;
                    for (int d = 0; d < kSdsaHeadDim; ++d) dot += (double) q_in[(size_t) r * ld_q + h * kSdsaHeadDim + d] * kv_k[d];
                    scores[(size_t) ki] = dot * (double) scale; mx = std::max(mx, scores[(size_t) ki]);
                }
                for (int ki = 0; ki < nk_r; ++ki) {
                    const int64_t key = qpos_h[(size_t) r] + 1 > kTop ? sel_h[(size_t) r * kTop + ki] : ki;
                    const double w = std::exp(scores[(size_t) ki] - mx); sum += w;
                    double kv_v[kSdsaHeadDim]; decode_vec(key, 1, kv_v);
                    for (int d = 0; d < kSdsaHeadDim; ++d) acc[d] += w * kv_v[d];
                }
                double norm_max = 0.0;
                for (int d = 0; d < kSdsaHeadDim; ++d) norm_max = std::max(norm_max, std::fabs(acc[d] / sum));
                for (int d = 0; d < kSdsaHeadDim; ++d) {
                    const double ref = acc[d] / sum; const size_t ii = ((size_t) r * kHeads + h) * kSdsaHeadDim + d;
                    const double er = std::fabs((double) hrows[ii] - ref);
                    max_abs_mc = std::max(max_abs_mc, er);
                    mc_bf16_diff = std::max(mc_bf16_diff, std::fabs((double) hrows[ii] - (double) h16[ii]));
                    if (r == 3) {
                        const double err = std::fabs((double) h1[(size_t) h * kSdsaHeadDim + d] - ref);
                        max_abs = std::max(max_abs, err); max_rel = std::max(max_rel, err / (norm_max + 1e-2));
                        max_abs_rows = std::max(max_abs_rows, er);
                    }
                }
            }
        }
        std::printf("sdsa_attend fp64 parity (fmt=%d, nk=2048): max_abs=%.3e max_rel=%.3e rows_max_abs=%.3e mc_rows_max_abs=%.3e mc_bf16_diff=%.3e\n",
                    (int) fmt, max_abs, max_rel, max_abs_rows, max_abs_mc, mc_bf16_diff);
        expect(max_abs < 5e-3 && max_rel < 1e-2 && max_abs_rows < 5e-3 && (fmt == KvFmt::Bf16 ? mc_bf16_diff : max_abs_mc) < 5e-3, "sdsa_attend vs fp64 reference");
        cudaFree(cache.kv);
    }

    for (void* p : {(void*) d_k, (void*) d_v, (void*) d_k2, (void*) d_v2, (void*) d_q, (void*) d_all_pos, (void*) d_qpos,
                    (void*) d_sel, d_scr, (void*) d_out, (void*) d_out_rows, (void*) d_out1, d_q8_fused, d_q8_ref})
        cudaFree(p);
}

#include "sdsa_parity_h8.inc"
