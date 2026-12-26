// Compare four independent, strided cache destinations against the original per-segment launches.
// With `streamed`, positions from 12 on live in mapped pages of their own, so one window writes on both sides of the split.
void test_store_batch(KvFmt fmt, bool streamed = false) {
    constexpr int R = 16, H = 4, D = kSdsaHeadDim, Q = H * kIdxDim, K = kIdxDim + H, ld = 2 * D + 32;
    const auto input = seeded_uniform(R * ld, -2, 2, 67);
    auto* kv = dev(input);
    auto* q = dev(seeded_uniform(R * Q, -2, 2, 68));
    auto* kw = dev(seeded_uniform(R * K, -2, 2, 69));
    auto* kn = dev(seeded_uniform(kIdxDim, 0.5f, 1.5f, 70));
    auto* kb = dev(seeded_uniform(kIdxDim, -0.1f, 0.1f, 71));
    const int cs = (int) kv_row_bytes(fmt) + 32, is = kIdxRowBytes + 16;
    constexpr int slots = 4, cells = slots * R;
    auto* expected = zeros<uint8_t>(cells * (cs + is));
    auto* actual = zeros<uint8_t>(cells * (cs + is));
    auto* ref = zeros<float>(R * (Q + H));
    auto* got = zeros<float>(R * (Q + H));
    SdsaCache layout{nullptr, nullptr, fmt, cs, is};
    constexpr int split = 12;
    const size_t rb = kv_row_bytes(fmt), page = (size_t) kKvPage * rb;
    uint8_t* mapped = nullptr;   // [expected, actual][slots] pages
    uint8_t** tables = nullptr;
    if (streamed) {
        expect(cudaHostAlloc((void**) &mapped, 2 * slots * page, cudaHostAllocMapped) == cudaSuccess, "map the pages");
        std::vector<uint8_t*> at(2 * slots);
        for (int i = 0; i < 2 * slots; ++i) at[i] = mapped + i * page;
        tables = dev(at);
        layout.resident = split;
        layout.pages = tables;
    }
    for (int rows : {1, 10, R}) {
        std::vector<KvRows> table(rows);
        std::vector<uint8_t*> index(rows);
        std::vector<int32_t> pos(rows);
        for (int r = 0; r < rows; ++r) {
            const int slot = (r + rows) % slots;
            pos[r] = R - 1 - r / slots;
            table[r] = {actual + slot * R * cs, streamed ? tables + slots + slot : nullptr};
            index[r] = actual + cells * cs + slot * R * is;
        }
        auto* t = dev(table);
        auto** ix = dev(index);
        if (streamed) std::memset(mapped, 0, 2 * slots * page);
        auto* p = dev(pos);
        cudaMemset(expected, 0, cells * (cs + is));
        cudaMemset(actual, 0, cells * (cs + is));
        for (int r = 0; r < rows; ++r) {
            const int slot = (r + rows) % slots;
            SdsaCache c{expected + slot * R * cs, expected + cells * cs + slot * R * is, fmt, cs, is};
            if (streamed) c.resident = split, c.pages = tables + slot;
            kv_store(kv + r * ld, kv + r * ld + D, ld, p + r, 1, c, nullptr);
            idx_prepare(q + r * Q, kw + r * K, K, kn, kb, 1e-6f, p + r, 1, H, 0.125f, c, ref + r * Q, ref + R * Q + r * H, nullptr);
        }
        const auto store = [&] {
            sdsa_store_batch(kv, ld, q, kw, K, kn, kb, 1e-6f, p, rows, H, 0.125f, layout, t, ix, got, got + R * Q, nullptr);
        };
        store();
        const auto bytes = host(actual, cells * (cs + is));
        const auto y = host(got, R * (Q + H)), x = host(ref, R * (Q + H));
        expect(bytes == host(expected, bytes.size()) && !std::memcmp(y.data(), x.data(), y.size() * sizeof(float)),
               "sdsa_store_batch: same KV, index and query bits as individual rows");
        if (streamed) {
            expect(cudaDeviceSynchronize() == cudaSuccess, "the mapped rows");
            expect(!std::memcmp(mapped, mapped + slots * page, slots * page), "sdsa_store_batch: same mapped rows");
        }
        double abs = 0, rel = 0;
        for (int r = 0; r < rows; ++r) {
            const int slot = (r + rows) % slots;
            const auto* row = streamed && pos[r] >= split ? mapped + (slots + slot) * page + (pos[r] - split) * rb
                                                          : bytes.data() + (slot * R + pos[r]) * cs;
            for (int i = 0; i < 2 * D; ++i) {
                const double value = input[r * ld + i];
                const double e = std::abs(kv_host(row, i / D, i % D, fmt) - value);
                abs = std::max(abs, e);
                if (value) rel = std::max(rel, e / std::abs(value));
            }
        }
        expect(abs < (fmt == KvFmt::Fp8 ? 0.13 : 0.008), "sdsa_store_batch: KV rounding");
        const double us = time_us(store, 100);
        const double traffic = (double) rows * ((2 * D + Q + K + Q + H) * 4 + (int) kv_row_bytes(fmt) + (int) kIdxRowBytes);
        std::printf("sdsa_store_batch fmt=%d%s rows=%d: KV vs FP64 max abs %.3e relative %.3e, %.2f us (%.1f GB/s)\n",
                    (int) fmt, streamed ? " streamed" : "", rows, abs, rel, us, traffic / (us * 1000));
        cudaFree(p);
        cudaFree(t);
        cudaFree(ix);
    }
    for (float* v : {kv, q, kw, kn, kb, ref, got}) cudaFree(v);
    if (mapped) cudaFreeHost(mapped), cudaFree(tables);
    cudaFree(expected);
    cudaFree(actual);
}
