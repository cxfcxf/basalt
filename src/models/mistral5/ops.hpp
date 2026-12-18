// src/models/mistral5/ops.hpp - Nano's device operations. Every one takes `T` rows (tokens) of one sequence; activations
// are row-major FP32, matrices row-major [rows][cols]. A row's values do not depend on the rows beside it.
#pragma once
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace basalt::models::mistral5 {
using B = uint16_t;
constexpr int H = 3072, V = 262144, L = 768, E = 512, I = 4096, K = 10;
constexpr size_t expert_bytes = 2ull * L * I / 32 * 17;
constexpr int gdp_width = 3072 + 9216 + 4608;          // the recurrent mixer's q, k and v
constexpr int gdp_row = gdp_width + 1536 + 24 + 72;    // and its output gate, decay and beta
constexpr int state_width = 24 * 128 * 64;
constexpr int mqa_row = 4096 + 256 + 256;
// An attention cell in E4M3 codes: k and v in one array, the index key and the E8M0 scales of k, v and itself in another.
constexpr int kv_row = 512, idx_row = 128, idx_cell = idx_row + 8;
constexpr int kWindow = 8;                             // the rows of a decode window
constexpr int kSelect = 2048;                          // the cells a sparse attention row reads

/// Experts in a tile of at most kTile rows; `first` is its first pair.
constexpr int kTile = 32;
struct Group {
    const uint8_t* w;
    int first, n;
};
/// A row routed to an expert, and the expert's share of it.
struct Pair {
    int row;
    float w;
};
/// A matrix of BF16 values, or of E4M3 codes with one E8M0 scale per 32 columns.
struct Mat {
    const void* w = nullptr;
    const uint8_t* scale = nullptr;
    int rows = 0, cols = 0;
    Mat slice(int first, int n) const {
        return {static_cast<const uint8_t*>(w) + size_t(first) * cols * (scale ? 1 : 2),
                scale ? scale + size_t(first) * cols / 32 : nullptr, n, cols};
    }
};
struct Wide {
    const B *read, *norm, *write, *retain;
};
struct Gates {
    const B *alog, *bias, *norm;
};
/// What a wide product needs: rows past kWindow go through one GEMM.
struct Gemm {
    static constexpr size_t weight_values = 12u << 20;
    cublasHandle_t blas = nullptr;
    B *x = nullptr, *w = nullptr;
};

// experts.cu, for both cards
/// The latents of T rows in FP16, a scale per row.
void expert_input(const float* x, uint16_t* y, float* scale, int T, cudaStream_t);
void expert_up(const Group*, int groups, const Pair*, const uint16_t* x, const float* scale, uint16_t* mid, cudaStream_t);
void expert_down(const Group*, int groups, const Pair*, const uint16_t* mid, float* out, cudaStream_t);
/// sum[t] += the outputs of the row's pairs in [lo, hi); slots[t * K + j] is the row's j-th pair, or -1.
void expert_sum(const int* slots, const float* out, int lo, int hi, float* sum, int T, cudaStream_t);

// ops.cu
void project(const Mat&, const float* x, int ldx, float* y, int ldy, int T, bool relu2, const Gemm&, cudaStream_t);
void embed_wide(const B* rows, float* state, int T, cudaStream_t);
void embed_plain(const B* rows, float* x, int T, cudaStream_t);
/// FP32 rows (a picture's) into the three residual streams.
void embed_rows(const float* rows, float* x, int T, cudaStream_t);
void read_norm(Wide, const float* state, float* x, int T, cudaStream_t);
void write(Wide, float* state, const float* y, const float* z, int T, cudaStream_t);
/// RMS norm, or a layer norm where `b` is given; rows of `x` are `ldx` apart, those of `y` `ldy`.
void norm(const B* w, const B* b, const float* x, int ldx, float* y, int ldy, int n, int T, cudaStream_t);
void add(float* y, const float* a, const float* b, const float* c, int n, int T, cudaStream_t);
/// out: [T][L] latents (copied from x), then [T][K] shares, then [T][K] expert ids.
void route(const float* logits, int ld, const float* bias, float* out, int T, cudaStream_t);
/// y = the normed sum of the routed parts (b and c optional).
void join(const B* w, const float* a, const float* b, const float* c, float* y, int T, cudaStream_t);
/// The causal convolutions over rows [3 before + T][gdp_row] into [T][gdp_width], q and k normalized by head.
void conv(const B* q, const B* k, const B* v, const float* rows, float* out, int T, cudaStream_t);
/// The recurrence over T rows from `state`, which takes the last row's when `keep`. `aux` are a row's gate, decay, beta.
void recur(Gates, float* state, const float* qkv, const float* aux, float* y, bool keep, int T, cudaStream_t);
/// The recurrent layers' states move on by the first `kept` rows of their last window (uniform strides per layer).
struct Commit {
    static constexpr int layers = 32;
    Gates g[layers];
    float *state, *rows, *qkv;
};
void commit(const Commit&, int kept, cudaStream_t);
/// Multi-query attention over the cells of the rows before and each row itself, which it appends at pos. Rows with more
/// than kSelect cells read the ones the index scores highest.
/// The keys and values of the first `resident` cells are in `kv` on the card, the rest in `far` in host memory the card
/// reads (at the same cell offsets); the index keys and scales are all in `idx`.
struct Bank {
    uint8_t *kv, *idx, *far;
    int resident;
};
void append(Bank, const float* k, const float* v, int ldk, const float* idx, int pos, int T, cudaStream_t);
/// The index queries in MMA order, T rows of four BF16 heads, reused by every cell tile.
void pack_index_queries(const float* iq, B* packed, int T, cudaStream_t);
void score_cells(Bank, const B* packed, const float* iw, int ldw, float* score, int ld, int pos, int T, cudaStream_t);
/// The kSelect cells each of T rows reads; a long row among few is split over several blocks (`scratch`, of
/// select_scratch_bytes(T) for up to T rows; with less, the whole row in one block). The same cells either way.
void select_cells(const float* score, int ld, int* cells, int pos, int T, void* scratch, size_t scratch_bytes, cudaStream_t);
size_t select_scratch_bytes(int rows);
/// The keys and values of each row's selected cells, side by side: row t's j-th at near + (t * kSelect + j) * kv_row.
void gather(Bank, const int* cells, uint8_t* near, int pos, int T, cudaStream_t);
/// With `near`, a row reads its selected cells' keys and values from gather()'s copy.
void attend(Bank, const float* q, int ldq, const int* cells, float* score, float* y, int pos, int T, cudaStream_t,
            const uint8_t* near = nullptr);
/// The head in 4 bits (per 32 columns one BF16 scale), for drafts only.
void pack_head_tile(const Mat& m, uint8_t* codes, B* scales, B* tmp, cudaStream_t);
/// Published pack layouts to the execution kernels' planes. The source and destinations are disjoint.
void split_mx8(const uint8_t* src, uint8_t* codes, uint8_t* scales, size_t groups, cudaStream_t);
void split_mx4(const uint8_t* src, uint8_t* dst, int experts, cudaStream_t);
void head4(const uint8_t* codes, const B* scales, const float* x, float* logits, cudaStream_t);
} // namespace basalt::models::mistral5
