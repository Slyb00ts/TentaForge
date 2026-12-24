// =============================================================================
// File: nano_draft.metal
// Description: What stands between two passes of NemoChonk Nano's prediction head on the device: the best token of a readout,
//              found among the candidates a coarse copy of the output matrix names, and the head's next row of that token.
// Example: compiled behind nano_tiles.metal by NanoPicks::compile in nano/on_device/picks.rs.
// =============================================================================

// A draft is proposed, never answered: the target verifies it. So its token may be the best of the candidates and not of
// the vocabulary, and no sum here has an order another backend must hold. The coarse copy and the rule of the candidates are
// tenta_quant::coarse_rows.

// Field for field the words NanoPicks lays out.
struct NanoPick {
    uint words;       // of 32 columns, in a row of the coarse copy
    uint candidates;  // of one readout: two of every 64 rows
    uint units;       // of 256 columns, in a row of a stored matrix
    uint stride;      // bytes of one
    uint suppressed;  // tokens no pick answers
    uint tokens[16];
};

// A readout's codes of eight bits by their planes, eight words for every 32 columns, and behind them the codes' sum. One
// SIMD group a readout, 96 columns a lane.
kernel void nano_pick_planes(device const float *readouts [[buffer(0)]],
                             device uint *planes [[buffer(1)]],
                             constant NanoPick &shape [[buffer(2)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    device const float *own = readouts + row * 32 * shape.words;
    device uint *out = planes + row * (8 * shape.words + 1);
    float most = 0.0f;
    for (uint w = lane; w < shape.words; w += 32) {
        for (uint c = 0; c < 32; ++c) most = max(most, fabs(own[32 * w + c]));
    }
    const float back = 127.0f / max(simd_max(most), 1e-20f);
    int sum = 0;
    for (uint w = lane; w < shape.words; w += 32) {
        uint plane[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (uint c = 0; c < 32; ++c) {
            const int code = int(rint(own[32 * w + c] * back));
            sum += code;
            #pragma unroll
            for (uint p = 0; p < 8; ++p) plane[p] |= (uint(code + 128) >> p & 1) << c;
        }
        #pragma unroll
        for (uint p = 0; p < 8; ++p) out[8 * w + p] = plane[p];
    }
    sum = simd_sum(sum);
    if (lane == 0) out[8 * shape.words] = as_type<uint>(sum);
}

// What one row of a band answers a readout: its scale times the codes' sum with its signs, which is the sum of all of them
// less twice the sum of those where the row is negative. A band's rows lie beside one another, a word of each for every 32
// columns, and their scales behind them.
inline float nano_coarse_score(device const uint *band, device const uint *own, uint lane, constant NanoPick &shape) {
    int negative = 0;
    for (uint w = 0; w < shape.words; ++w) {
        const uint bits = band[32 * w + lane];
        negative -= int(popcount(bits)) << 7;
        #pragma unroll
        for (uint p = 0; p < 8; ++p) negative += int(popcount(bits & own[8 * w + p])) << p;
    }
    return as_type<float>(band[32 * shape.words + lane]) * float(as_type<int>(own[8 * shape.words]) - 2 * negative);
}

// The two best of every 64 rows by the coarse copy, in ascending order; of two equal ones the lower stands. A SIMD group two
// bands, a lane a row of each.
kernel void nano_pick_coarse(device const uint *bands [[buffer(0)]],
                             device const uint *planes [[buffer(1)]],
                             device uint *candidates [[buffer(2)]],
                             constant NanoPick &shape [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const uint words = 32 * (shape.words + 1);
    device const uint *band = bands + 2 * group.x * words;
    device const uint *own = planes + group.y * (8 * shape.words + 1);
    float2 score = float2(nano_coarse_score(band, own, lane, shape), nano_coarse_score(band + words, own, lane, shape));
    uint2 kept;
    #pragma unroll
    for (uint i = 0; i < 2; ++i) {
        const float most = simd_max(max(score.x, score.y));
        const uint at = simd_min(score.x == most ? lane : score.y == most ? 32 + lane : 63u);
        kept[i] = at;
        if (at % 32 == lane) score[at / 32] = -INFINITY;
    }
    if (lane == 0) {
        device uint *out = candidates + group.y * shape.candidates + 2 * group.x;
        out[0] = 64 * group.x + min(kept.x, kept.y);
        out[1] = 64 * group.x + max(kept.x, kept.y);
    }
}

// Four columns of a stored row, counted in fours from its first.
inline float4 nano_stored_four(device const uchar *row, uint at, constant NanoPick &shape, device const uchar *book) {
    device const uchar *unit = row + at / 64 * shape.stride;
    const uint b = at / 8 % 8;
    if (nano_code == 12 || nano_code == 13 || nano_code == 14) {
        const NanoHalf half_unit = nano_half(unit, b / 4, at % 8);
        return nano_half_round(half_unit, b % 4);
    }
    return nano_round(unit, b, at % 8, book);
}

// The candidates' whole products with their readout, and the greatest of them: its place in the order of floats above the
// token's complement, so that of two equal ones the lower token stands. Four candidates a SIMD group.
kernel void nano_pick_fine(device const uchar *matrix [[buffer(0)]],
                           device const packed_float4 *readouts [[buffer(1)]],
                           device const uint *candidates [[buffer(2)]],
                           device atomic_ulong *best [[buffer(3)]],
                           constant NanoPick &shape [[buffer(4)]],
                           device const uchar *book [[buffer(5), function_constant(nano_booked)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint token = candidates[group.y * shape.candidates + 4 * group.x + lane / 8];
    device const uchar *row = matrix + ulong(token) * (shape.units * shape.stride);
    device const packed_float4 *own = readouts + group.y * 8 * shape.words;
    float4 four = float4(0.0f);
    for (uint at = lane % 8; at < 8 * shape.words; at += 8) {
        four = fma(nano_stored_four(row, at, shape, nano_booked ? book : matrix), float4(own[at]), four);
    }
    float sum = (four.x + four.y) + (four.z + four.w);
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 1);
    if (lane % 8 != 0 || !isfinite(sum)) return;
    for (uint i = 0; i < shape.suppressed; ++i) {
        if (shape.tokens[i] == token) return;
    }
    const uint bits = as_type<uint>(sum);
    const uint order = (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
    atomic_max_explicit(best + group.y, ulong(order) << 32 | ulong(~token), memory_order_relaxed);
}

// The head's next row of every seat: the embedding of the token its last pass proposed beside the readout that proposed it,
// each under its norm. A pass with no number proposed nothing, and its next row holds none. 128 threads a row.
kernel void nano_pick_rows(device const uchar *embedding [[buffer(0)]],
                           device const packed_float4 *readouts [[buffer(1)]],
                           device const ulong *best [[buffer(2)]],
                           device const packed_float4 *gains [[buffer(3)]],
                           device packed_float4 *out [[buffer(4)]],
                           constant NanoPick &shape [[buffer(5)]],
                           device const uchar *book [[buffer(6), function_constant(nano_booked)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[4];
    const uint fours = 8 * shape.words;
    const ulong chosen = best[row];
    const uint token = chosen == 0 ? 0 : ~uint(chosen);
    device const uchar *stored = embedding + ulong(token) * (shape.units * shape.stride);
    float4 values[2][6];
    float2 energy = float2(0.0f);
    #pragma unroll
    for (uint i = 0; i < 6; ++i) {
        const uint at = tid + 128 * i;
        values[0][i] = nano_stored_four(stored, at, shape, nano_booked ? book : embedding);
        values[1][i] = float4(readouts[row * fours + at]);
        energy += float2(dot(values[0][i], values[0][i]), dot(values[1][i], values[1][i]));
    }
    energy = simd_sum(energy);
    if (lane == 0) parts[part] = energy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    energy = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    const float2 scale = 1.0f / sqrt(energy / float(4 * fours) + 1e-5f);
    #pragma unroll
    for (uint side = 0; side < 2; ++side) {
        const float by = chosen == 0 || !isfinite(energy[side]) ? NAN : scale[side];
        #pragma unroll
        for (uint i = 0; i < 6; ++i) {
            const uint at = tid + 128 * i;
            out[(2 * row + side) * fours + at] = packed_float4(values[side][i] * by * float4(gains[side * fours + at]));
        }
    }
}
