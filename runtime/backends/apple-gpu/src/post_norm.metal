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

// Bidirectional attention, head width 64, on the simdgroup matrix unit. A threadgroup of four simdgroups takes one tile
// of 32 queries of one sequence and one head, `tiles[4 t]` the sequence's first row, `tiles[4 t + 1]` its length and
// `tiles[4 t + 2]` the tile's first query; a sequence's tiles start at its own first row, so a tile holds the same
// queries alone and in any batch. Each simdgroup holds eight queries' rows of Q and of the output as 8 x 8 fragments.
// The keys are walked in ascending steps of 32: the scores Q K^T (each a sum over the head's 64 dimensions in ascending
// steps of eight), scaled; a key past the sequence is minus infinity; the row's running maximum and sum (online
// softmax, the four lanes of a row combined in one fixed order); the output rescaled by exp(old maximum - new) as a
// diagonal product; then the weights times the step's values, staged in threadgroup memory with zeros past the
// sequence. A query past its sequence in the tile keeps weights of zero and a rescale of one, so its fragment rows stay
// exactly zero: neither another row's value nor another row's query (the next sequence's, or a stale row past the pass,
// even a non-finite one) reaches a live row's sum. Every sum's order is a function of the row's own sequence, so a row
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
        simdgroup_load(qf[d], query_rows + d * 8, row_width);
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
                simdgroup_load(kf, key_rows + d * 8, row_width, 0, true);
                simdgroup_multiply_accumulate(score, qf[d], kf, score);
            }
            simdgroup_store(score, weights + j * 8, PN_P_STRIDE);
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
        const float next = max(best, step_best);
        const float rescale = live ? exp(best - next) : 1.0f;
        float step_total = 0.0f;
        for (uint c = 0; c < 8; ++c) {
            const float weight = live ? exp(scores[c] - next) : 0.0f;
            weights[r * PN_P_STRIDE + c0 + c] = weight;
            step_total += weight;
        }
        step_total += simd_shuffle_xor(step_total, 1);
        step_total += simd_shuffle_xor(step_total, 2);
        total = total * rescale + step_total;
        best = next;
        // the rescale as a diagonal matrix: row i's factor is lane 4 i's
        const float upper = simd_shuffle(rescale, (lane / 8) * 4);
        const float lower = simd_shuffle(rescale, (lane / 8 + 4) * 4);
        diagonal[lane] = lane % 9 == 0 ? upper : 0.0f;
        diagonal[lane + 32] = (lane + 32) % 9 == 0 ? lower : 0.0f;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 dm;
        simdgroup_load(dm, diagonal, 8);
        for (uint j = 0; j < 8; ++j) {
            simdgroup_multiply(of[j], dm, of[j]);
        }
        for (uint kb = 0; kb < 4; ++kb) {
            simdgroup_float8x8 pf;
            simdgroup_load(pf, weights + kb * 8, PN_P_STRIDE);
            for (uint j = 0; j < 8; ++j) {
                simdgroup_float8x8 vf;
                simdgroup_load(vf, v_tile + kb * 8 * PN_V_STRIDE + j * 8, PN_V_STRIDE);
                simdgroup_multiply_accumulate(of[j], pf, vf, of[j]);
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
// threadgroup is eight simdgroups in a 4 (rows) by 2 (columns) arrangement of 16 by 16 tiles, 64 rows by 32 columns;
// each simdgroup loads its operand tiles straight from device memory, sixteen of K a turn, and sums in ascending steps
// of eight. An output's sum reads its own row of A and its own row of W in the same order whatever tile or pass serves
// it, so a row is the same bits alone and inside any batch. N is a multiple of 32 and K of 16 (the encoder's widths);
// the buffers hold the rows rounded up to 64, so a tile past M reads and writes rows no answer reads.
// p = {M, N, K, flags}; flags: 2 gelu, 4 residual (the bias is always added).
kernel void pn_gemm_f32(device const float *a [[buffer(0)]], device const float *w [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device const float *residual [[buffer(3)]], device float *c [[buffer(4)]],
                        constant P8 &args [[buffer(5)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constant uint *p = args.w;
    const uint columns = p[1], depth = p[2], flags = p[3];
    const uint row0 = group.y * 64 + (simd_group % 4) * 16;
    const uint column0 = group.x * 32 + (simd_group / 4) * 16;
    device const float *a_rows = a + ulong(row0) * depth;
    device const float *w_rows = w + ulong(column0) * depth;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k = 0; k < depth; k += 16) {
        simdgroup_float8x8 am[2][2], bm[2][2];
        for (uint h = 0; h < 2; ++h) {
            for (uint i = 0; i < 2; ++i) {
                simdgroup_load(am[h][i], a_rows + ulong(8 * i) * depth + k + 8 * h, depth);
                simdgroup_load(bm[h][i], w_rows + ulong(8 * i) * depth + k + 8 * h, depth, 0, true);
            }
        }
        for (uint h = 0; h < 2; ++h) {
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], am[h][i], bm[h][j], acc[i][j]);
                }
            }
        }
    }
    device float *out = c + ulong(row0) * columns + column0;
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], out + ulong(8 * i) * columns + 8 * j, columns);
        }
    }
    // the epilogue over the tile the simdgroup stored: lane l holds the elements l + 32 n, row l / 16 + 2 n
    simdgroup_barrier(mem_flags::mem_device);
    const uint column = column0 + lane % 16;
    const float add = bias[column];
    for (uint n = 0; n < 8; ++n) {
        const ulong at = ulong(row0 + lane / 16 + 2 * n) * columns + column;
        float value = c[at] + add;
        if (flags & 2u) {
            value = gelu_exact(value);
        }
        if (flags & 4u) {
            value += residual[at];
        }
        c[at] = value;
    }
}
