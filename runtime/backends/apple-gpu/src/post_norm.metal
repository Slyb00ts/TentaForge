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

// The keys one pass of `pn_attention` scores into threadgroup memory before it moves on.
constant uint PN_KEY_BLOCK = 1024;

// Bidirectional attention, head width 64, over the rows of one pass: query row `qi` sees the keys of its own
// sequence, rows `segments[2 qi]` to `segments[2 qi] + segments[2 qi + 1]`. One threadgroup of 128 threads a
// (query, head). The softmax is exact: a first walk over the keys finds the row's maximum, a second sums the
// exponentials and the weighted values, both in blocks of `PN_KEY_BLOCK` keys in ascending order; every sum's order
// is a function of the sequence alone, so a row's answer is the same bits whatever else the pass holds.
// p = {rows, heads, scale bits}; grid x rows, y heads.
kernel void pn_attention(device const float *q [[buffer(0)]], device const float *k [[buffer(1)]],
                         device const float *v [[buffer(2)]], device const uint *segments [[buffer(3)]],
                         device float *output [[buffer(4)]], constant P8 &args [[buffer(5)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constant uint *p = args.w;
    threadgroup float query[64];
    threadgroup float scores[PN_KEY_BLOCK];
    threadgroup float shared[32];
    threadgroup float parts[256];
    const uint heads = p[1];
    const float scale = as_type<float>(p[2]);
    const uint qi = group.x, head = group.y;
    const uint first = segments[2 * qi], length = segments[2 * qi + 1];
    const uint row_width = heads * 64;
    if (tid < 64) {
        query[tid] = q[ulong(qi) * row_width + head * 64 + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float q0 = query[lane * 2], q1 = query[lane * 2 + 1];
    device const float *keys = k + ulong(first) * row_width + head * 64 + lane * 2;
    device const float *values = v + ulong(first) * row_width + head * 64 + lane * 2;
    // the row's maximum score
    float best = -INFINITY;
    for (uint j = simd_group; j < length; j += 4) {
        device const float *key = keys + ulong(j) * row_width;
        best = max(best, simd_sum(q0 * key[0] + q1 * key[1]) * scale);
    }
    best = block_max(best, shared, tid, 128, lane, simd_group);
    // the exponentials and the weighted values, a block of keys at a time
    float total = 0.0f, acc0 = 0.0f, acc1 = 0.0f;
    for (uint base = 0; base < length; base += PN_KEY_BLOCK) {
        const uint limit = min(PN_KEY_BLOCK, length - base);
        for (uint j = simd_group; j < limit; j += 4) {
            device const float *key = keys + ulong(base + j) * row_width;
            const float score = simd_sum(q0 * key[0] + q1 * key[1]) * scale;
            if (lane == 0) {
                scores[j] = score;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = tid; j < limit; j += 128) {
            const float weight = exp(scores[j] - best);
            scores[j] = weight;
            total += weight;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = simd_group; j < limit; j += 4) {
            device const float *row = values + ulong(base + j) * row_width;
            acc0 += scores[j] * row[0];
            acc1 += scores[j] * row[1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    total = block_sum(total, shared, tid, 128, lane, simd_group);
    parts[simd_group * 64 + lane * 2] = acc0;
    parts[simd_group * 64 + lane * 2 + 1] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        output[ulong(qi) * row_width + head * 64 + tid] =
            (((parts[tid] + parts[tid + 64]) + parts[tid + 128]) + parts[tid + 192]) / total;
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
