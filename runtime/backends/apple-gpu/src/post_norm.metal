// =============================================================================
// File: post_norm.metal
// Description: The post-norm encoder's own kernels (profile kind 15, ADR-0043 amendment of 2026-12-01): the embedding sum of a token row and a position row, and bidirectional attention of head width 64 over a sequence of any length within the window, each query's sums in ascending key order.
// Example: compiled after whisper.metal, which supplies `P8`, `block_sum` and `block_max`.
// =============================================================================

// out[r][c] = tokens[id_r][c] + positions[t_r][c]: the rows' token ids and positions are `map[2r]` and `map[2r + 1]`.
// p = {rows, hidden}; grid x columns, y rows.
kernel void pn_embed(device const float *tokens [[buffer(0)]], device const float *positions [[buffer(1)]],
                     device const uint *map [[buffer(2)]], device float *out [[buffer(3)]],
                     constant P8 &args [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    const uint rows = p[0], hidden = p[1];
    if (gid.x >= hidden || gid.y >= rows) {
        return;
    }
    const ulong id = map[2 * gid.y], position = map[2 * gid.y + 1];
    out[ulong(gid.y) * hidden + gid.x] = tokens[id * hidden + gid.x] + positions[position * hidden + gid.x];
}

// The keys one step of `pn_attention` scores, and the threadgroup strides of its value and weight tiles.
constant uint PN_KEY_STEP = 32;
constant uint PN_V_STRIDE = 68;
constant uint PN_P_STRIDE = 36;
// How far a step's maximum must pass a row's running maximum before the row rescales (a lazy rescale, as
// FlashAttention-3 takes it); the scores are natural-log units.
constant float PN_RESCALE_SLACK = 8.0f;

// Bidirectional attention, head width 64, on the simdgroup matrix unit. A threadgroup of four simdgroups takes one tile
// of 32 queries of one sequence and one head, `tiles[4 t]` the sequence's first row, `tiles[4 t + 1]` its length and
// `tiles[4 t + 2]` the tile's first query; a sequence's tiles start at its own first row, so a tile holds the same
// queries alone and in any batch. Each simdgroup holds eight queries' rows of Q and of the output as 8 x 8 fragments.
// The keys are walked in ascending steps of 32: the scores as S^T = K Q^T (each a sum over the head's 64 dimensions in
// ascending steps of eight; the keys are the left operand, read row by row as they lie, and Q^T is held from the start;
// S^T is stored transposed, so the weight tile is Q K^T's: the same products in the same order as Q K^T, which reads
// no key fragment transposed), scaled; a key past the sequence is minus infinity; the row's running maximum and
// sum (online softmax, the four lanes of a row combined in one fixed order; the maximum moves lazily, only past
// `PN_RESCALE_SLACK`); the output rescaled by exp(old maximum - new) as a diagonal product where a row of the simdgroup
// moved; then the weights times the step's values, staged in threadgroup memory with zeros past the sequence. A query
// past its sequence in the tile keeps weights of zero and a rescale of one, so its fragment rows stay exactly zero:
// neither another row's value nor another row's query (the next sequence's, or a stale row past the pass, even a
// non-finite one) reaches a live row's sum. Every sum's order is a function of the row's own sequence, so a row
// is the same bits whatever else the pass holds. The row buffers hold 32 rows past the pass, which a tile's last step
// reads and leaves unused.
// p = {rows, heads, scale bits}; grid x tiles, y heads; 128 threads.
kernel void pn_attention(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device const uint *tiles [[buffer(3)]],
                         device float *output [[buffer(4)]], constant P8 &args [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constant uint *p = args.w;
    threadgroup float v_tile[PN_KEY_STEP * PN_V_STRIDE];
    threadgroup float p_tiles[4 * 8 * PN_P_STRIDE];
    threadgroup float d_tiles[4 * 64];
    const uint heads = p[1];
    const float scale = as_type<float>(p[2]);
    const uint first = tiles[4 * group.x], length = tiles[4 * group.x + 1];
    const uint queries = tiles[4 * group.x + 2] + simd_group * 8;
    const uint row_width = heads * 64;
    const uint column = group.y * 64;
    threadgroup float *weights = p_tiles + simd_group * 8 * PN_P_STRIDE;
    threadgroup float *diagonal = d_tiles + simd_group * 64;
    simdgroup_float8x8 qf[8], of[8];
    device const float *query_rows = q + ulong(queries) * row_width + column;
    for (uint d = 0; d < 8; ++d) {
        simdgroup_load(qf[d], query_rows + d * 8, row_width, 0, true);
        of[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    device const float *keys = k + ulong(first) * row_width + column;
    device const float *values = v + ulong(first) * row_width + column;
    // lane l holds row l / 4 of its simdgroup's eight, the eight columns from (l % 4) 8 of a step
    const uint r = lane / 4, c0 = (lane % 4) * 8;
    // a query past the sequence (the next sequence's row, or a row past the pass, whatever it holds) keeps weights of
    // zero and a rescale of one, so its output fragment stays exactly zero and the diagonal product carries no
    // non-finite value into a live row
    const bool live = queries + r < first + length;
    float best = -INFINITY, total = 0.0f;
    for (uint base = 0; base < length; base += PN_KEY_STEP) {
        for (uint e = tid; e < PN_KEY_STEP * 16; e += 128) {
            const uint key = e / 16, at = (e % 16) * 4;
            const float4 value = base + key < length
                ? *(device const float4 *)(values + ulong(base + key) * row_width + at)
                : float4(0.0f);
            *(threadgroup float4 *)(v_tile + key * PN_V_STRIDE + at) = value;
        }
        for (uint j = 0; j < 4; ++j) {
            simdgroup_float8x8 score = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            device const float *key_rows = keys + ulong(base + j * 8) * row_width;
            for (uint d = 0; d < 8; ++d) {
                simdgroup_float8x8 kf;
                simdgroup_load(kf, key_rows + d * 8, row_width);
// `PN_PROBE_*`: a timing probe's library (`diagnostic_post_norm_kernels_at_8192_rows`) leaves one part of the step out
#if !defined(PN_PROBE_NO_SCORES)
                simdgroup_multiply_accumulate(score, kf, qf[d], score);
#endif
            }
            simdgroup_store(score, weights + j * 8, PN_P_STRIDE, 0, true);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float scores[8];
        float step_best = -INFINITY;
        for (uint c = 0; c < 8; ++c) {
            const float score = weights[r * PN_P_STRIDE + c0 + c] * scale;
            scores[c] = base + c0 + c < length ? score : -INFINITY;
            step_best = max(step_best, scores[c]);
        }
        step_best = max(step_best, simd_shuffle_xor(step_best, 1));
        step_best = max(step_best, simd_shuffle_xor(step_best, 2));
        // the running maximum moves only where the step's passes it by more than `PN_RESCALE_SLACK`: a weight is then
        // at most e^8 and a row's sum stays far inside f32, and most steps rescale nothing
        const float next = step_best > best + PN_RESCALE_SLACK ? step_best : best;
#if defined(PN_PROBE_NO_EXP)
        const float rescale = live ? best - next : 1.0f;
#else
        const float rescale = live ? exp(best - next) : 1.0f;
#endif
        float step_total = 0.0f;
        for (uint c = 0; c < 8; ++c) {
#if defined(PN_PROBE_NO_EXP)
            const float weight = live ? scores[c] - next : 0.0f;
#else
            const float weight = live ? exp(scores[c] - next) : 0.0f;
#endif
            weights[r * PN_P_STRIDE + c0 + c] = weight;
            step_total += weight;
        }
        step_total += simd_shuffle_xor(step_total, 1);
        step_total += simd_shuffle_xor(step_total, 2);
        total = total * rescale + step_total;
        // only the sequence's own rows decide (a row past it may hold another sequence's query)
        const bool moved = simd_any(live && next != best);
        best = next;
        // the rescale as a diagonal matrix: row i's factor is lane 4 i's
        const float upper = simd_shuffle(rescale, (lane / 8) * 4);
        const float lower = simd_shuffle(rescale, (lane / 8 + 4) * 4);
        diagonal[lane] = lane % 9 == 0 ? upper : 0.0f;
        diagonal[lane + 32] = (lane + 32) % 9 == 0 ? lower : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
#if !defined(PN_PROBE_NO_RESCALE)
        // a simdgroup none of whose rows moved its maximum skips the product (every factor is exactly one); where one
        // row moved, a row that did not is multiplied by one: the same bits either way
        if (moved) {
            simdgroup_float8x8 dm;
            simdgroup_load(dm, diagonal, 8);
            for (uint j = 0; j < 8; ++j) {
                simdgroup_multiply(of[j], dm, of[j]);
            }
        }
#endif
        for (uint kb = 0; kb < 4; ++kb) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, weights + kb * 8, PN_P_STRIDE);
            for (uint j = 0; j < 8; ++j) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, v_tile + kb * 8 * PN_V_STRIDE + j * 8, PN_V_STRIDE);
#if !defined(PN_PROBE_NO_PV)
                simdgroup_multiply_accumulate(of[j], pf, vf, of[j]);
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // the output over the row's sum, through the value tile's memory (each simdgroup its own 8 x 64)
    threadgroup float *rows = v_tile + simd_group * 8 * 64;
    for (uint j = 0; j < 8; ++j) {
        simdgroup_store(of[j], rows + j * 8, 64);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (queries + r < first + length) {
        device float *out = output + ulong(queries + r) * row_width + column + (lane % 4) * 16;
        for (uint c = 0; c < 16; ++c) {
            out[c] = rows[r * 64 + (lane % 4) * 16 + c] / total;
        }
    }
}

// C[M, N] = A[M, K] . W[N, K]^T + bias[N] (exact GELU) (+ residual[M, N]), all f32, on the simdgroup matrix unit. A
// threadgroup is GROUP_ROWS simdgroups one above the other, each 32 rows by COLUMNS columns of 8 x 8 fragments: the
// narrow tile one simdgroup of 32 by 32, the wide two of 32 by 64. A simdgroup holds the accumulators and loads its four
// fragments of A and COLUMNS / 8 of W straight from device memory, eight of K a turn, summing in ascending steps of
// eight. Every loop over the fragments is unrolled whole: a fragment array the
// compiler cannot keep in registers is spilled, which made the tile eight times slower. The two widths run the same
// product on the same fragments in the same order, so an output is the same bits under either; the engine takes the
// wider for a pass of `GEMM_WIDE_ROWS` rows or more. An output's sum reads its own row of A and its own row of W in the
// same order whatever tile or pass serves it, so a row is the same bits alone and inside any batch. N is a multiple of
// 64 and K of 8 (the encoder's widths); the buffers hold the rows rounded up to 64, so a tile past M reads and writes
// rows no answer reads.
// p = {M, N, K, flags}; flags: 2 gelu, 4 residual (the bias is always added).
template <uint COLUMNS, uint GROUP_ROWS>
kernel void pn_gemm_f32(device const float *a [[buffer(0)]], device const float *w [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device const float *residual [[buffer(3)]], device float *c [[buffer(4)]],
                        constant P8 &args [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint FC = COLUMNS / 8;
    constant uint *p = args.w;
    const uint columns = p[1], depth = p[2], flags = p[3];
    const uint row0 = group.y * (32 * GROUP_ROWS) + simd_group * 32;
    const uint column0 = group.x * COLUMNS;
    device const float *a_rows = a + ulong(row0) * depth;
    device const float *w_rows = w + ulong(column0) * depth;
    simdgroup_float8x8 acc[4][FC];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < FC; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k = 0; k < depth; k += 8) {
        simdgroup_float8x8 am[4], bm[FC];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            simdgroup_load(am[i], a_rows + ulong(8 * i) * depth + k, depth);
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < FC; ++j) {
            simdgroup_load(bm[j], w_rows + ulong(8 * j) * depth + k, depth, 0, true);
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < FC; ++j) {
                simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
            }
        }
    }
    device float *out = c + ulong(row0) * columns + column0;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 4; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < FC; ++j) {
            simdgroup_store(acc[i][j], out + ulong(8 * i) * columns + 8 * j, columns);
        }
    }
    // the epilogue over the tile the simdgroup stored, a row's columns over the lanes
    simdgroup_barrier(mem_flags::mem_device);
    for (uint e = lane; e < 32 * COLUMNS; e += 32) {
        const uint column = column0 + e % COLUMNS;
        const ulong at = ulong(row0 + e / COLUMNS) * columns + column;
        float value = c[at] + bias[column];
        if (flags & 2u) {
            value = gelu_exact(value);
        }
        if (flags & 4u) {
            value += residual[at];
        }
        c[at] = value;
    }
}

template [[host_name("pn_gemm_f32_narrow")]] kernel void pn_gemm_f32<32, 1>(
    device const float *, device const float *, device const float *, device const float *, device float *,
    constant P8 &, uint2, uint, uint);
template [[host_name("pn_gemm_f32_wide")]] kernel void pn_gemm_f32<64, 2>(
    device const float *, device const float *, device const float *, device const float *, device float *,
    constant P8 &, uint2, uint, uint);
