// Whisper kernels (TF-P02-081): the speech encoder and the cross-attending decoder on Metal. Every
// kernel takes its parameters as an array of 32-bit words so the host and the kernel share no struct
// layout. Activations are f32; matrices are f16 or f32; the caches the decoder reads are f16.
#include <metal_stdlib>
using namespace metal;

constant uint NO_CAUSAL = 0xFFFFFFFFu;

// Every kernel's parameters: eight 32-bit words, the same block the host always sends.
struct P8 {
    uint w[8];
};

// Abramowitz and Stegun 7.1.26, absolute error 1.5e-7: Metal has no erf.
inline float erf_approx(float x) {
    float sign_x = x < 0.0f ? -1.0f : 1.0f;
    float a = fabs(x);
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
                  0.254829592f) * t;
    return sign_x * (1.0f - poly * exp(-a * a));
}

inline float gelu_exact(float x) { return 0.5f * x * (1.0f + erf_approx(x * 0.70710678118654752f)); }

// ggml's tanh form (the vision tower's GELU); the argument is clamped so that tanh stays finite.
inline float gelu_tanh(float x) {
    const float z = clamp(0.7978845608028654f * x * (1.0f + 0.044715f * x * x), -20.0f, 20.0f);
    return 0.5f * x * (1.0f + tanh(z));
}

// A deterministic block reduction: every thread returns the same total, added in the same order.
inline float block_sum(float value, threadgroup float *shared, uint tid, uint threads, uint lane,
                       uint simd_group) {
    value = simd_sum(value);
    if (lane == 0) {
        shared[simd_group] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint i = 0; i < threads / 32; ++i) {
        total += shared[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

inline float block_max(float value, threadgroup float *shared, uint tid, uint threads, uint lane,
                       uint simd_group) {
    value = simd_max(value);
    if (lane == 0) {
        shared[simd_group] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = shared[0];
    for (uint i = 1; i < threads / 32; ++i) {
        best = max(best, shared[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return best;
}

// C[M, N] = A[M, K] . W[N, K]^T (+ bias[N]) (gelu) (+ residual[M, N]).
// p = {M, N, K, flags}; flags: 1 bias, 2 gelu, 4 residual.
template <typename W>
kernel void ws_gemm(device const float *a [[buffer(0)]], device const W *w [[buffer(1)]],
                    device const float *bias [[buffer(2)]],
                    device const float *residual [[buffer(3)]], device float *c [[buffer(4)]],
                    constant P8 &args [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                    uint2 tid [[thread_position_in_threadgroup]]) {
    constant uint *p = args.w;
    uint rows = p[0], columns = p[1], depth = p[2], flags = p[3];
    threadgroup float a_tile[16][17];
    threadgroup float w_tile[16][17];
    uint row = group.y * 16 + tid.y;
    uint column = group.x * 16 + tid.x;
    uint w_row = group.x * 16 + tid.y;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < depth; k0 += 16) {
        uint k = k0 + tid.x;
        a_tile[tid.y][tid.x] = (row < rows && k < depth) ? a[ulong(row) * depth + k] : 0.0f;
        w_tile[tid.y][tid.x] = (w_row < columns && k < depth) ? float(w[ulong(w_row) * depth + k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16; ++kk) {
            acc += a_tile[tid.y][kk] * w_tile[tid.x][kk];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < rows && column < columns) {
        if (flags & 1u) {
            acc += bias[column];
        }
        if (flags & 2u) {
            acc = gelu_exact(acc);
        }
        ulong at = ulong(row) * columns + column;
        if (flags & 4u) {
            acc += residual[at];
        }
        c[at] = acc;
    }
}

#define WS_GEMM(name, type)                                                                        \
    template [[host_name(name)]] kernel void ws_gemm<type>(                                        \
        device const float *a [[buffer(0)]], device const type *w [[buffer(1)]],                   \
        device const float *bias [[buffer(2)]], device const float *residual [[buffer(3)]],        \
        device float *c [[buffer(4)]], constant P8 &args [[buffer(5)]],                             \
        uint2 group [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]);

WS_GEMM("ws_gemm_f16", half)
WS_GEMM("ws_gemm_f32", float)

// The scalar twin of `ws_nax_gemm` (the reference `ws_sg_gemm` is compared against, `EncoderKernels::Scalar`): the
// same arguments and flags (1 bias, 2 exact GELU, 4 residual, 8 tanh GELU), half activations and half
// weights, every output element one f32 sum over K in index order (a row is the same bits whichever
// tile or token count serves it). p = {tokens, rows (outputs), columns (depth), flags}.
template <typename Out>
kernel void ws_plain_gemm(device const half *a [[buffer(0)]], device const half *w [[buffer(1)]],
                          device const float *bias [[buffer(2)]],
                          device const float *residual [[buffer(3)]], device Out *c [[buffer(4)]],
                          constant P8 &args [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                          uint2 tid [[thread_position_in_threadgroup]]) {
    constant uint *p = args.w;
    const uint tokens = p[0], rows = p[1], depth = p[2], flags = p[3];
    threadgroup float a_tile[16][17];
    threadgroup float w_tile[16][17];
    const uint token = group.y * 16 + tid.y;
    const uint column = group.x * 16 + tid.x;
    const uint w_row = group.x * 16 + tid.y;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < depth; k0 += 16) {
        const uint k = k0 + tid.x;
        a_tile[tid.y][tid.x] = (token < tokens && k < depth) ? float(a[ulong(token) * depth + k]) : 0.0f;
        w_tile[tid.y][tid.x] = (w_row < rows && k < depth) ? float(w[ulong(w_row) * depth + k]) : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 16; ++kk) {
            acc = fma(a_tile[tid.y][kk], w_tile[tid.x][kk], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (token < tokens && column < rows) {
        if (flags & 1u) {
            acc += bias[column];
        }
        if (flags & 8u) {
            acc = gelu_tanh(acc);
        } else if (flags & 2u) {
            acc = gelu_exact(acc);
        }
        const ulong at = ulong(token) * rows + column;
        if (flags & 4u) {
            acc += residual[at];
        }
        c[at] = Out(acc);
    }
}

#define WS_PLAIN_GEMM(name, type)                                                                  \
    template [[host_name(name)]] kernel void ws_plain_gemm<type>(                                  \
        device const half *a [[buffer(0)]], device const half *w [[buffer(1)]],                    \
        device const float *bias [[buffer(2)]], device const float *residual [[buffer(3)]],        \
        device type *c [[buffer(4)]], constant P8 &args [[buffer(5)]],                             \
        uint2 group [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]);

WS_PLAIN_GEMM("ws_plain_gemm_f32", float)
WS_PLAIN_GEMM("ws_plain_gemm_h", half)

// The products of `ws_plain_gemm` on simdgroup matrices (8 x 8, Apple7 and later), with no
// cooperative tensor and no assumption about which lane holds which element: operands go through
// threadgroup memory and `simdgroup_load`, results come back through `simdgroup_store`. The same
// arguments and flags as `ws_nax_gemm`: a threadgroup of four SIMD groups (128 threads) computes
// WSG_BM tokens by WSG_BN weight rows (grid x the row tiles, y the token tiles), each SIMD group a
// 32 x 32 block of sixteen float accumulators, the next K chunk read into registers while the
// current one is multiplied (wider blocks spill on the M5; 64 x 64 measured best). **One order for every output element**: its K sum is one accumulator walked over K
// in 8-wide chunks in ascending order, a token always sits at row `token % 8` of its fragment and a
// weight row at column `row % 8`, so a row's bits do not depend on the tile or the token count
// serving it. Any depth: the chunk past the end is zero on both sides. Four-half loads need
// 8-byte aligned bindings when depth % 4 == 0.
constant uint WSG_BM = 64;
constant uint WSG_BN = 64;
constant uint WSG_BK = 32;
constant uint WSG_BKP = WSG_BK + 8;
constant uint WSG_WN = 2;
// Fragments of a SIMD group's block: WSG_TM down the tokens, WSG_TN across the weight rows.
constant uint WSG_TM = 4;
constant uint WSG_TN = WSG_BN / WSG_WN / 8;
constant uint WSG_THREADS = 128;

inline half4 wsg_quad(device const half *row, uint k, uint depth, bool vector_loads) {
    if (vector_loads) {
        return k < depth ? *(device const half4 *)(row + k) : half4(0.0h);
    }
    half4 v = half4(0.0h);
    for (uint e = 0; e < 4; ++e) {
        if (k + e < depth) {
            v[e] = row[k + e];
        }
    }
    return v;
}

template <typename Out>
kernel void ws_sg_gemm(device const half *a [[buffer(0)]], device const half *w [[buffer(1)]],
                       device const float *bias [[buffer(2)]],
                       device const float *residual [[buffer(3)]], device Out *c [[buffer(4)]],
                       constant P8 &args [[buffer(5)]], uint2 tile [[threadgroup_position_in_grid]],
                       uint thread_index [[thread_index_in_threadgroup]],
                       uint simd_gid [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constant uint *p = args.w;
    const uint tokens = p[0], rows = p[1], depth = p[2], flags = p[3];
    // The A and W tiles, and after the last chunk each SIMD group's 8 x 32 epilogue strip.
    threadgroup half staged[(WSG_BM + WSG_BN) * WSG_BKP];
    threadgroup half *a_tile = staged;
    threadgroup half *w_tile = staged + WSG_BM * WSG_BKP;
    const uint first_token = tile.y * WSG_BM;
    const uint first_row = tile.x * WSG_BN;
    const uint tm = 8 * WSG_TM * (simd_gid / WSG_WN);
    const uint tn = 8 * WSG_TN * (simd_gid % WSG_WN);
    const bool vector_loads = (depth & 3u) == 0;

    simdgroup_float8x8 acc[WSG_TM][WSG_TN];
    #pragma unroll
    for (uint i = 0; i < WSG_TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < WSG_TN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    // The next chunk's operands are read into registers while the current one is multiplied.
    constexpr uint A_ITEMS = WSG_BM * (WSG_BK / 4) / WSG_THREADS;
    constexpr uint W_ITEMS = WSG_BN * (WSG_BK / 4) / WSG_THREADS;
    half4 a_next[A_ITEMS];
    half4 w_next[W_ITEMS];
    auto fetch = [&](uint k0) {
        #pragma unroll
        for (uint n = 0; n < A_ITEMS; ++n) {
            const uint item = thread_index + n * WSG_THREADS;
            const uint token = first_token + item / (WSG_BK / 4);
            const uint part = (item % (WSG_BK / 4)) * 4;
            a_next[n] = token < tokens ? wsg_quad(a + ulong(token) * depth, k0 + part, depth, vector_loads)
                                       : half4(0.0h);
        }
        #pragma unroll
        for (uint n = 0; n < W_ITEMS; ++n) {
            const uint item = thread_index + n * WSG_THREADS;
            const uint row = first_row + item / (WSG_BK / 4);
            const uint part = (item % (WSG_BK / 4)) * 4;
            w_next[n] = row < rows ? wsg_quad(w + ulong(row) * depth, k0 + part, depth, vector_loads)
                                   : half4(0.0h);
        }
    };
    fetch(0);
    for (uint k0 = 0; k0 < depth; k0 += WSG_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint n = 0; n < A_ITEMS; ++n) {
            const uint item = thread_index + n * WSG_THREADS;
            *(threadgroup half4 *)(a_tile + (item / (WSG_BK / 4)) * WSG_BKP + (item % (WSG_BK / 4)) * 4) =
                a_next[n];
        }
        #pragma unroll
        for (uint n = 0; n < W_ITEMS; ++n) {
            const uint item = thread_index + n * WSG_THREADS;
            *(threadgroup half4 *)(w_tile + (item / (WSG_BK / 4)) * WSG_BKP + (item % (WSG_BK / 4)) * 4) =
                w_next[n];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k0 + WSG_BK < depth) {
            fetch(k0 + WSG_BK);
        }
        #pragma unroll
        for (uint kk = 0; kk < WSG_BK; kk += 8) {
            simdgroup_half8x8 af[WSG_TM];
            #pragma unroll
            for (uint i = 0; i < WSG_TM; ++i) {
                simdgroup_load(af[i], a_tile + (tm + 8 * i) * WSG_BKP + kk, WSG_BKP);
            }
            #pragma unroll
            for (uint j = 0; j < WSG_TN; ++j) {
                simdgroup_half8x8 bf;
                simdgroup_load(bf, w_tile + (tn + 8 * j) * WSG_BKP + kk, WSG_BKP, ulong2(0, 0), true);
                #pragma unroll
                for (uint i = 0; i < WSG_TM; ++i) {
                    simdgroup_multiply_accumulate(acc[i][j], af[i], bf, acc[i][j]);
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Each SIMD group's 8-token strip of its block, a lane a column (32 at a time).
    constexpr uint SN = 8 * WSG_TN;
    threadgroup float *strip = (threadgroup float *)staged + simd_gid * (8 * SN);
    #pragma unroll
    for (uint i = 0; i < WSG_TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < WSG_TN; ++j) {
            simdgroup_store(acc[i][j], strip + 8 * j, SN);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint cc = lane; cc < SN; cc += 32) {
            const uint column = first_row + tn + cc;
            if (column >= rows) {
                continue;
            }
            const float column_bias = (flags & 1u) ? bias[column] : 0.0f;
            for (uint r = 0; r < 8; ++r) {
                const uint token = first_token + tm + 8 * i + r;
                if (token < tokens) {
                    float value = strip[r * SN + cc];
                    if (flags & 1u) {
                        value += column_bias;
                    }
                    if (flags & 8u) {
                        value = gelu_tanh(value);
                    } else if (flags & 2u) {
                        value = gelu_exact(value);
                    }
                    const ulong at = ulong(token) * rows + column;
                    if (flags & 4u) {
                        value += residual[at];
                    }
                    c[at] = Out(value);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define WS_SG_GEMM(name, type)                                                                     \
    template [[host_name(name)]] kernel void ws_sg_gemm<type>(                                     \
        device const half *a [[buffer(0)]], device const half *w [[buffer(1)]],                    \
        device const float *bias [[buffer(2)]], device const float *residual [[buffer(3)]],        \
        device type *c [[buffer(4)]], constant P8 &args [[buffer(5)]],                             \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]], \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);

WS_SG_GEMM("ws_sg_gemm_f32", float)
WS_SG_GEMM("ws_sg_gemm_h", half)

// Bidirectional attention on simdgroup matrices, the twin of `ws_nax_attention` and
// `vt_nax_attention` for any Apple7+ device: eight query rows to a SIMD group (one fragment; two
// spill and run at a fifth of the speed on the M5), eight groups a threadgroup (the 64-row query
// tiles and grid of the matrix-unit kernels, 256 threads), the keys and values 32 at a time through threadgroup memory as half, Q.K^T and P.V on
// 8 x 8 half fragments into float, an online softmax in f32 (exp2 of the scores times scale *
// log2 e) whose row statistics are read from the scores stored to threadgroup memory, four lanes a
// row. A rescale is a product with the diagonal of the factors (exact: one product and zeros); the
// probabilities enter P.V rounded to half, as on the matrix units. **One order for every row**: the
// keys are walked in the same 32-key blocks and 8-key fragments for every query, and a query sits
// at row `query % 8` of its fragment whatever the query count.
constant uint WSG_ATT_KEYS = 32;
// Query fragments (8 rows each) a SIMD group holds, and SIMD groups a threadgroup: 64 query rows.
constant uint WSG_ATT_FRAGS = 1;
constant uint WSG_ATT_GROUPS = 8;
constant uint WSG_ATT_ROWS = WSG_ATT_FRAGS * 8;
constant uint WSG_ATT_TILE = WSG_ATT_GROUPS * WSG_ATT_ROWS;
// A SIMD group's scratch in floats: its scores (the probabilities as half over them) and diagonals.
constant uint WSG_ATT_SCRATCH = WSG_ATT_ROWS * WSG_ATT_KEYS + 64 * WSG_ATT_FRAGS;

template <typename In, uint D>
inline void wsg_stage_rows(device const In *source, ulong stride, uint first, uint count, uint last,
                           uint column, threadgroup half *tile, uint thread_in_group) {
    constexpr uint DP = D + 8;
    for (uint i = thread_in_group; i < count * (D / 4); i += WSG_ATT_GROUPS * 32) {
        const uint row = i / (D / 4), col = (i % (D / 4)) * 4;
        const ulong at = ulong(min(first + row, last)) * stride + column + col;
        half4 v;
        if (is_same<In, float>::value) {
            v = half4(*(device const float4 *)((device const float *)source + at));
        } else {
            v = *(device const half4 *)((device const half *)source + at);
        }
        *(threadgroup half4 *)(tile + row * DP + col) = v;
    }
}

// p = {queries, keys, heads, row stride of the inputs in elements, scale bits}; the output rows are
// heads * D wide.
template <typename In, uint D>
inline void wsg_attention(device const In *query, device const In *keys, device const In *values,
                          device half *output, constant uint *p, ulong stride, uint2 group,
                          uint lane, uint simd_group, uint thread_in_group, threadgroup half *kv,
                          threadgroup float *scratch) {
    constexpr uint DP = D + 8;
    constexpr uint DC = D / 8;
    constexpr uint KB = WSG_ATT_KEYS;
    constexpr uint QF = WSG_ATT_FRAGS;
    constexpr uint ROWS = WSG_ATT_ROWS;
    // Lanes a row and the columns of a block each owns.
    constexpr uint LANES = 32 / ROWS;
    constexpr uint COLUMNS = KB / LANES;
    constexpr float NEG = -1.0e30f;
    const uint queries = p[0], total_positions = p[1], heads = p[2];
    const float scale2 = as_type<float>(p[4]) * 1.44269504089f;
    const uint head = group.x;
    const uint tile_first = group.y * WSG_ATT_TILE;
    const uint first_token = tile_first + simd_group * ROWS;
    // A group whose queries are all past the end still loads tiles and meets the barriers.
    const bool idle = first_token >= queries;
    const ulong out_stride = ulong(heads) * D;
    threadgroup half *tile_k = kv;
    threadgroup half *tile_v = kv + KB * DP;
    threadgroup float *scores = scratch + simd_group * WSG_ATT_SCRATCH;
    threadgroup half *probabilities = (threadgroup half *)scores;
    threadgroup float *diagonal = scores + ROWS * KB;
    for (uint i = lane; i < 64 * QF; i += 32) {
        diagonal[i] = 0.0f;
    }

    // The queries, staged as half through the key and value tiles (64 rows of DP).
    wsg_stage_rows<In, D>(query, stride, tile_first, WSG_ATT_TILE, queries - 1, head * D, kv,
                          thread_in_group);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 q_frag[QF][DC];
    #pragma unroll
    for (uint f = 0; f < QF; ++f) {
        #pragma unroll
        for (uint d = 0; d < DC; ++d) {
            simdgroup_load(q_frag[f][d], kv + (simd_group * ROWS + f * 8) * DP + d * 8, DP);
        }
    }
    simdgroup_float8x8 o[QF][DC];
    #pragma unroll
    for (uint f = 0; f < QF; ++f) {
        #pragma unroll
        for (uint d = 0; d < DC; ++d) {
            o[f][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    const uint my_row = lane / LANES;
    const uint my_first = (lane % LANES) * COLUMNS;
    float row_max = NEG, row_sum = 0.0f;

    for (uint first_position = 0; first_position < total_positions; first_position += KB) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        wsg_stage_rows<In, D>(keys, stride, first_position, KB, total_positions - 1, head * D, tile_k,
                              thread_in_group);
        wsg_stage_rows<In, D>(values, stride, first_position, KB, total_positions - 1, head * D, tile_v,
                              thread_in_group);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (idle) {
            continue;
        }
        simdgroup_float8x8 s[QF][KB / 8];
        #pragma unroll
        for (uint f = 0; f < QF; ++f) {
            #pragma unroll
            for (uint j = 0; j < KB / 8; ++j) {
                s[f][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        #pragma unroll
        for (uint j = 0; j < KB / 8; ++j) {
            #pragma unroll
            for (uint d = 0; d < DC; ++d) {
                simdgroup_half8x8 k_frag;
                simdgroup_load(k_frag, tile_k + (j * 8) * DP + d * 8, DP, ulong2(0, 0), true);
                #pragma unroll
                for (uint f = 0; f < QF; ++f) {
                    simdgroup_multiply_accumulate(s[f][j], q_frag[f][d], k_frag, s[f][j]);
                }
            }
        }
        #pragma unroll
        for (uint f = 0; f < QF; ++f) {
            #pragma unroll
            for (uint j = 0; j < KB / 8; ++j) {
                simdgroup_store(s[f][j], scores + f * 8 * KB + j * 8, KB);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float w[COLUMNS];
        float local_max = NEG;
        #pragma unroll
        for (uint c = 0; c < COLUMNS; ++c) {
            const uint position = first_position + my_first + c;
            const float value =
                position < total_positions ? scores[my_row * KB + my_first + c] * scale2 : NEG;
            w[c] = value;
            local_max = max(local_max, value);
        }
        #pragma unroll
        for (uint mask = 1; mask < LANES; mask <<= 1) {
            local_max = max(local_max, simd_shuffle_xor(local_max, ushort(mask)));
        }
        const float next = max(row_max, local_max);
        const float factor = exp2(row_max - next);
        row_max = next;
        float sum_now = 0.0f;
        #pragma unroll
        for (uint c = 0; c < COLUMNS; ++c) {
            const float weight = w[c] <= -1.0e29f ? 0.0f : exp2(w[c] - next);
            w[c] = weight;
            sum_now += weight;
        }
        row_sum = row_sum * factor + sum_now;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint c = 0; c < COLUMNS; ++c) {
            probabilities[my_row * KB + my_first + c] = half(w[c]);
        }
        const bool rescale = !simd_all(factor == 1.0f);
        if (rescale && lane % LANES == 0) {
            diagonal[(my_row / 8) * 64 + (my_row % 8) * 9] = factor;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (rescale) {
            #pragma unroll
            for (uint f = 0; f < QF; ++f) {
                simdgroup_float8x8 diag;
                simdgroup_load(diag, diagonal + f * 64, 8);
                #pragma unroll
                for (uint d = 0; d < DC; ++d) {
                    simdgroup_float8x8 scaled;
                    simdgroup_multiply(scaled, diag, o[f][d]);
                    o[f][d] = scaled;
                }
            }
        }
        simdgroup_half8x8 p_frag[QF][KB / 8];
        #pragma unroll
        for (uint f = 0; f < QF; ++f) {
            #pragma unroll
            for (uint j = 0; j < KB / 8; ++j) {
                simdgroup_load(p_frag[f][j], probabilities + f * 8 * KB + j * 8, KB);
            }
        }
        #pragma unroll
        for (uint d = 0; d < DC; ++d) {
            #pragma unroll
            for (uint j = 0; j < KB / 8; ++j) {
                simdgroup_half8x8 v_frag;
                simdgroup_load(v_frag, tile_v + (j * 8) * DP + d * 8, DP);
                #pragma unroll
                for (uint f = 0; f < QF; ++f) {
                    simdgroup_multiply_accumulate(o[f][d], p_frag[f][j], v_frag, o[f][d]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float total = row_sum;
    #pragma unroll
    for (uint mask = 1; mask < LANES; mask <<= 1) {
        total += simd_shuffle_xor(total, ushort(mask));
    }
    const float inverse = total > 0.0f ? 1.0f / total : 0.0f;
    // The output through threadgroup memory, eight rows of D floats a SIMD group at a time, four
    // SIMD groups at once (what the key and value tiles hold).
    threadgroup float *rows_out = (threadgroup float *)kv + (simd_group % 4) * (8 * D);
    for (uint set = 0; set < (WSG_ATT_GROUPS + 3) / 4; ++set) {
        #pragma unroll
        for (uint f = 0; f < QF; ++f) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const bool mine = !idle && simd_group / 4 == set;
            if (mine) {
                #pragma unroll
                for (uint d = 0; d < DC; ++d) {
                    simdgroup_store(o[f][d], rows_out + d * 8, D);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0; r < 8; ++r) {
                const float row_inverse = simd_shuffle(inverse, ushort((f * 8 + r) * LANES));
                const uint token = first_token + f * 8 + r;
                if (mine && token < queries) {
                    for (uint col = lane; col < D; col += 32) {
                        output[ulong(token) * out_stride + head * D + col] =
                            half(rows_out[r * D + col] * row_inverse);
                    }
                }
            }
        }
    }
}

// The speech encoder's attention on simdgroup matrices: `ws_nax_attention`'s arguments (f32 rows of
// heads * 64, rounded to half; half output) and grid (x the heads, y 64-row query tiles), 256
// threads.
kernel void ws_sg_attention(device const float *query [[buffer(0)]],
                            device const float *keys [[buffer(1)]],
                            device const float *values [[buffer(2)]],
                            device half *output [[buffer(3)]], constant P8 &args [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint thread_in_group [[thread_index_in_threadgroup]]) {
    constexpr uint D = 64;
    threadgroup half kv[2 * WSG_ATT_KEYS * (D + 8)];
    threadgroup float scratch[WSG_ATT_GROUPS * WSG_ATT_SCRATCH];
    wsg_attention<float, D>(query, keys, values, output, args.w, ulong(args.w[2]) * D, group, lane,
                            simd_group, thread_in_group, kv, scratch);
}

// The same product for at most eight rows (a decode step): a SIMD group owns one weight row and its
// lanes walk K four halves at a time, so no threadgroup memory or barrier sits between the weights
// and the sum. p = {M, N, K, flags} as ws_gemm; needs K % 128 == 0 and 8-byte aligned weights; grid x
// is N / 4 (four SIMD groups a threadgroup).
// One output column of the decode gemv (see ws_gemv_f16): one SIMD group, the sum of every row in the
// lanes' order. Shared by the single and the three-projection kernels so both give the same bits.
inline void ws_gemv_f16_column(device const float *a, device const half *w,
                               device const float *bias, device const float *residual,
                               device float *c, uint rows, uint columns, uint depth, uint flags,
                               uint column, uint lane) {
    float acc[8];
    #pragma unroll
    for (uint m = 0; m < 8; ++m) {
        acc[m] = 0.0f;
    }
    device const half *row = w + ulong(column) * depth;
    for (uint k = lane * 4; k < depth; k += 128) {
        const float4 weight = float4(*(device const half4 *)(row + k));
        #pragma unroll
        for (uint m = 0; m < 8; ++m) {
            if (m < rows) {
                acc[m] += dot(weight, *(device const float4 *)(a + ulong(m) * depth + k));
            }
        }
    }
    #pragma unroll
    for (uint m = 0; m < 8; ++m) {
        if (m < rows) {
            float value = simd_sum(acc[m]);
            if (lane == 0) {
                if (flags & 1u) {
                    value += bias[column];
                }
                if (flags & 2u) {
                    value = gelu_exact(value);
                }
                const ulong at = ulong(m) * columns + column;
                if (flags & 4u) {
                    value += residual[at];
                }
                c[at] = value;
            }
        }
    }
}

kernel void ws_gemv_f16(device const float *a [[buffer(0)]], device const half *w [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device const float *residual [[buffer(3)]], device float *c [[buffer(4)]],
                        constant P8 &args [[buffer(5)]], uint group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constant uint *p = args.w;
    const uint column = group * 4 + simd_group;
    if (column >= p[1]) {
        return;
    }
    ws_gemv_f16_column(a, w, bias, residual, c, p[0], p[1], p[2], p[3], column, lane);
}

// The three projections of an attention block over one normalised input in one dispatch: the
// query, key and value gemvs of ws_gemv_f16, each column the same SIMD group's sum as when the
// projection runs alone. Grid x is 3 * (N / 4): the first third is the query (flags p[3]), the
// second the key (p[4]), the last the value (p[5]).
kernel void ws_gemv_f16_qkv(device const float *a [[buffer(0)]],
                            device const half *wq [[buffer(1)]], device const half *wk [[buffer(2)]],
                            device const half *wv [[buffer(3)]],
                            device const float *bq [[buffer(4)]], device const float *bk [[buffer(5)]],
                            device const float *bv [[buffer(6)]], device float *cq [[buffer(7)]],
                            device float *ck [[buffer(8)]], device float *cv [[buffer(9)]],
                            constant P8 &args [[buffer(10)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constant uint *p = args.w;
    const uint per = (p[1] + 3) / 4;
    const uint which = group / per;
    const uint column = (group % per) * 4 + simd_group;
    if (column >= p[1]) {
        return;
    }
    if (which == 0) {
        ws_gemv_f16_column(a, wq, bq, bq, cq, p[0], p[1], p[2], p[3], column, lane);
    } else if (which == 1) {
        ws_gemv_f16_column(a, wk, bk, bk, ck, p[0], p[1], p[2], p[4], column, lane);
    } else {
        ws_gemv_f16_column(a, wv, bv, bv, cv, p[0], p[1], p[2], p[5], column, lane);
    }
}

// y = (x - mean) / sqrt(var + eps) * weight + bias per row. p = {columns, eps bits}.
template <typename Out>
kernel void ws_layer_norm(device const float *input [[buffer(0)]],
                          device const float *weight [[buffer(1)]],
                          device const float *bias [[buffer(2)]], device Out *output [[buffer(3)]],
                          constant P8 &args [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint threads [[threads_per_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constant uint *p = args.w;
    threadgroup float shared[32];
    uint columns = p[0];
    float epsilon = as_type<float>(p[1]);
    device const float *x = input + ulong(row) * columns;
    float sum = 0.0f;
    for (uint i = tid; i < columns; i += threads) {
        sum += x[i];
    }
    float mean = block_sum(sum, shared, tid, threads, lane, simd_group) / float(columns);
    float squares = 0.0f;
    for (uint i = tid; i < columns; i += threads) {
        float d = x[i] - mean;
        squares += d * d;
    }
    float variance = block_sum(squares, shared, tid, threads, lane, simd_group) / float(columns);
    float scale = 1.0f / sqrt(variance + epsilon);
    for (uint i = tid; i < columns; i += threads) {
        output[ulong(row) * columns + i] = Out((x[i] - mean) * scale * weight[i] + bias[i]);
    }
}

#define WS_LAYER_NORM(name, type)                                                                  \
    template [[host_name(name)]] kernel void ws_layer_norm<type>(                                  \
        device const float *input [[buffer(0)]], device const float *weight [[buffer(1)]],         \
        device const float *bias [[buffer(2)]], device type *output [[buffer(3)]],                 \
        constant P8 &args [[buffer(4)]], uint row [[threadgroup_position_in_grid]],                \
        uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],        \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);

WS_LAYER_NORM("ws_layer_norm", float)
WS_LAYER_NORM("ws_layer_norm_h", half)

// im2col of a stride-s, padding-1, width-3 convolution: out[t][c * 3 + k] = in(c, s * t + k - 1), zero
// outside [0, in_length). The input is [channels][in_length], or [in_length][channels] when
// flags & 1. p = {channels, in_length, out_length, stride, flags}; grid x channels, y output rows.
kernel void ws_im2col(device const float *input [[buffer(0)]], device half *output [[buffer(1)]],
                      constant P8 &args [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    const uint channels = p[0], in_length = p[1], out_length = p[2], stride = p[3], flags = p[4];
    const uint c = gid.x, t = gid.y;
    if (c >= channels || t >= out_length) {
        return;
    }
    #pragma unroll
    for (uint k = 0; k < 3; ++k) {
        const int position = int(t * stride + k) - 1;
        float value = 0.0f;
        if (position >= 0 && position < int(in_length)) {
            value = (flags & 1u) ? input[ulong(position) * channels + c]
                                 : input[ulong(c) * in_length + position];
        }
        output[ulong(t) * (3 * channels) + c * 3 + k] = half(value);
    }
}

// A 1-D convolution with kernel 3 and padding 1, then bias and gelu.
// Input [in_channels][in_length]; weight [out_channels][in_channels][3] f16; output
// [out_channels][out_length], or [out_length][out_channels] when flags & 1.
// p = {in_channels, out_channels, in_length, out_length, stride, flags}.
kernel void ws_conv1d(device const float *input [[buffer(0)]], device const half *weight [[buffer(1)]],
                      device const float *bias [[buffer(2)]], device float *output [[buffer(3)]],
                      constant P8 &args [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    uint in_channels = p[0], out_channels = p[1], in_length = p[2], out_length = p[3];
    uint stride = p[4], flags = p[5];
    uint t = gid.x;
    uint oc = gid.y;
    if (t >= out_length || oc >= out_channels) {
        return;
    }
    float acc = bias[oc];
    for (uint ic = 0; ic < in_channels; ++ic) {
        device const half *kernel_row = weight + (ulong(oc) * in_channels + ic) * 3;
        device const float *source = input + ulong(ic) * in_length;
        for (uint k = 0; k < 3; ++k) {
            int position = int(t * stride + k) - 1;
            if (position >= 0 && position < int(in_length)) {
                acc += float(kernel_row[k]) * source[position];
            }
        }
    }
    acc = gelu_exact(acc);
    if (flags & 1u) {
        output[ulong(t) * out_channels + oc] = acc;
    } else {
        output[ulong(oc) * out_length + t] = acc;
    }
}

// x[n] += y[n]. p = {n}.
kernel void ws_add(device const float *y [[buffer(0)]], device float *x [[buffer(1)]],
                   constant P8 &args [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    if (index < p[0]) {
        x[index] += y[index];
    }
}

// out[r][c] = token_table[tokens[r]][c] + positions[first + r][c]. p = {columns, first, vocabulary}.
kernel void ws_embed(device const half *table [[buffer(0)]], device const float *positions [[buffer(1)]],
                     device const uint *tokens [[buffer(2)]], device float *output [[buffer(3)]],
                     constant P8 &args [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint threads [[threads_per_threadgroup]]) {
    constant uint *p = args.w;
    uint columns = p[0], first = p[1], vocabulary = p[2];
    uint token = tokens[row];
    for (uint c = tid; c < columns; c += threads) {
        float value = token < vocabulary ? float(table[ulong(token) * columns + c]) : 0.0f;
        output[ulong(row) * columns + c] = value + positions[ulong(first + row) * columns + c];
    }
}

// dst[n] = half(src[n]). p = {n}.
kernel void ws_to_half(device const float *src [[buffer(0)]], device half *dst [[buffer(1)]],
                       constant P8 &args [[buffer(2)]], uint index [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    if (index < p[0]) {
        dst[index] = half(src[index]);
    }
}

// Two float rows to half in one dispatch (the key and the value a step writes to its cache).
// p = {elements}: the first src/dst pair is threads [0, p0), the second [p0, 2 p0).
kernel void ws_to_half2(device const float *src0 [[buffer(0)]], device const float *src1 [[buffer(1)]],
                        device half *dst0 [[buffer(2)]], device half *dst1 [[buffer(3)]],
                        constant P8 &args [[buffer(4)]], uint index [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    if (index < p[0]) {
        dst0[index] = half(src0[index]);
    } else if (index < 2 * p[0]) {
        dst1[index - p[0]] = half(src1[index - p[0]]);
    }
}

// Multi-head attention of head width 64 over keys and values of row width heads * 64.
// One threadgroup per (query, head). A query at index qi sees keys [0, min(kv_length,
// causal_first + qi + 1)), or all kv_length when causal_first is NO_CAUSAL.
// p = {q_length, kv_length, heads, causal_first, scale bits}; kv_length <= 1536.
template <typename KV>
kernel void ws_attention(device const float *q [[buffer(0)]], device const KV *k [[buffer(1)]],
                         device const KV *v [[buffer(2)]], device float *output [[buffer(3)]],
                         constant P8 &args [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constant uint *p = args.w;
    threadgroup float query[64];
    threadgroup float scores[1536];
    threadgroup float shared[32];
    threadgroup float parts[256];
    uint kv_length = p[1], heads = p[2], causal_first = p[3];
    float scale = as_type<float>(p[4]);
    uint qi = group.x;
    uint head = group.y;
    uint limit = kv_length;
    if (causal_first != NO_CAUSAL) {
        limit = min(kv_length, causal_first + qi + 1);
    }
    uint row_width = heads * 64;
    if (tid < 64) {
        query[tid] = q[ulong(qi) * row_width + head * 64 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float best = -INFINITY;
    // A SIMD group scores one key at a time: its 32 lanes read the key's 64 elements, two each,
    // in one coalesced line, and meet in a sum.
    const float q0 = query[lane * 2], q1 = query[lane * 2 + 1];
    uint j = simd_group;
    for (; j + 12 < limit; j += 16) {
        device const KV *key = k + ulong(j) * row_width + head * 64 + lane * 2;
        const ulong step = 4 * row_width;
        float d0 = q0 * float(key[0]) + q1 * float(key[1]);
        float d1 = q0 * float(key[step]) + q1 * float(key[step + 1]);
        float d2 = q0 * float(key[2 * step]) + q1 * float(key[2 * step + 1]);
        float d3 = q0 * float(key[3 * step]) + q1 * float(key[3 * step + 1]);
        d0 = simd_sum(d0) * scale;
        d1 = simd_sum(d1) * scale;
        d2 = simd_sum(d2) * scale;
        d3 = simd_sum(d3) * scale;
        if (lane == 0) {
            scores[j] = d0;
            scores[j + 4] = d1;
            scores[j + 8] = d2;
            scores[j + 12] = d3;
        }
        best = max(max(best, max(d0, d1)), max(d2, d3));
    }
    for (; j < limit; j += 4) {
        device const KV *key = k + ulong(j) * row_width + head * 64 + lane * 2;
        float score = simd_sum(q0 * float(key[0]) + q1 * float(key[1])) * scale;
        if (lane == 0) {
            scores[j] = score;
        }
        best = max(best, score);
    }
    best = block_max(best, shared, tid, 128, lane, simd_group);
    float total = 0.0f;
    for (uint j = tid; j < limit; j += 128) {
        float weight = exp(scores[j] - best);
        scores[j] = weight;
        total += weight;
    }
    total = block_sum(total, shared, tid, 128, lane, simd_group);
    // The SIMD groups share the keys four ways, a lane owning two of the 64 columns, eight keys' rows
    // in flight at once; the four partial sums meet in group order.
    float acc0 = 0.0f, acc1 = 0.0f;
    uint v_at = simd_group;
    for (; v_at + 28 < limit; v_at += 32) {
        device const KV *row = v + ulong(v_at) * row_width + head * 64 + lane * 2;
        const ulong step = 4 * row_width;
        float x[8], y[8];
        #pragma unroll
        for (uint u = 0; u < 8; ++u) {
            x[u] = float(row[u * step]);
            y[u] = float(row[u * step + 1]);
        }
        #pragma unroll
        for (uint u = 0; u < 8; ++u) {
            const float weight = scores[v_at + 4 * u];
            acc0 += weight * x[u];
            acc1 += weight * y[u];
        }
    }
    for (; v_at < limit; v_at += 4) {
        device const KV *row = v + ulong(v_at) * row_width + head * 64 + lane * 2;
        acc0 += scores[v_at] * float(row[0]);
        acc1 += scores[v_at] * float(row[1]);
    }
    parts[simd_group * 64 + lane * 2] = acc0;
    parts[simd_group * 64 + lane * 2 + 1] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        output[ulong(qi) * row_width + head * 64 + tid] =
            (((parts[tid] + parts[tid + 64]) + parts[tid + 128]) + parts[tid + 192]) / total;
    }
}

#define WS_ATTENTION(name, type)                                                                   \
    template [[host_name(name)]] kernel void ws_attention<type>(                                   \
        device const float *q [[buffer(0)]], device const type *k [[buffer(1)]],                   \
        device const type *v [[buffer(2)]], device float *output [[buffer(3)]],                    \
        constant P8 &args [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],              \
        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],         \
        uint simd_group [[simdgroup_index_in_threadgroup]]);

WS_ATTENTION("ws_attention_f32", float)
WS_ATTENTION("ws_attention_f16", half)
