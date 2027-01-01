// =============================================================================
// File: nano_draft.metal
// Description: Selects a verified draft's proposal from sidecar candidates or the full BF16 vocabulary
//              and builds the Nano prediction head's next row.
// Example: compiled behind nano_tiles.metal by NanoPicks::compile in nano/on_device/picks.rs.
// =============================================================================

// The target verifies every proposed token. The sidecar uses candidates from
// tenta_quant::coarse_rows. The embedded head reads all BF16 vocabulary rows.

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
    return nano_round(unit, b, at % 8, 0, book);
}

// The candidates' whole products with their readout, and the greatest of them: its place in the order of floats above the
// token's complement, so that of two equal ones the lower token stands. Every product lies in its candidate's place, one of no
// number or of a token no pick answers as the least there is. Four candidates a SIMD group.
kernel void nano_pick_fine(device const uchar *matrix [[buffer(0)]],
                           device const packed_float4 *readouts [[buffer(1)]],
                           device const uint *candidates [[buffer(2)]],
                           device atomic_ulong *best [[buffer(3)]],
                           device float *scores [[buffer(4)]],
                           constant NanoPick &shape [[buffer(5)]],
                           device const uchar *book [[buffer(6), function_constant(nano_booked)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint place = group.y * shape.candidates + 4 * group.x + lane / 8;
    const uint token = candidates[place];
    device const uchar *row = matrix + ulong(token) * (shape.units * shape.stride);
    device const packed_float4 *own = readouts + group.y * 8 * shape.words;
    float4 four = float4(0.0f);
    _Pragma("clang loop unroll_count(8)")
    for (uint at = lane % 8; at < 8 * shape.words; at += 8) {
        four = fma(nano_stored_four(row, at, shape, nano_booked ? book : matrix), float4(own[at]), four);
    }
    float sum = (four.x + four.y) + (four.z + four.w);
    sum += simd_shuffle_xor(sum, 4);
    sum += simd_shuffle_xor(sum, 2);
    sum += simd_shuffle_xor(sum, 1);
    if (lane % 8 != 0) return;
    bool counts = isfinite(sum);
    for (uint i = 0; i < shape.suppressed; ++i) counts = counts && shape.tokens[i] != token;
    scores[place] = counts ? sum : -INFINITY;
    if (!counts) return;
    const uint bits = as_type<uint>(sum);
    const uint order = (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
    atomic_max_explicit(best + group.y, ulong(order) << 32 | ulong(~token), memory_order_relaxed);
}

// The loops over columns and candidates state how many loads a lane has under way: one that waits for each took 106 us for a
// readout's products and 36 for its sureness, where these take 31 and 6 (M5 Max, 2026-12-27, diagnostic).

// The embedded head reads the target's complete BF16 vocabulary. Reduce contiguous groups of
// 32 tokens, preserving each winner and the softmax mass scaled to its local maximum.
// An empty group has order zero and contributes no mass to a later reduction.
struct NanoWinner {
    uint order;
    uint token;
    float maximum;
    float mass;
};

inline uint nano_pick_order(float score) {
    // A tie between opposite signs of zero is settled by token index.
    const uint bits = score == 0.0f ? 0u : as_type<uint>(score);
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

inline float nano_pick_value(uint order) {
    return order == 0 ? -INFINITY : as_type<float>((order & 0x80000000u) != 0 ? order & 0x7fffffffu : ~order);
}

inline NanoWinner nano_pick_union(NanoWinner item) {
    const uint order = simd_max(item.order);
    const uint token = simd_min(item.order == order ? item.token : 0xffffffffu);
    const float top = nano_pick_value(order);
    const float part = item.order ? item.mass * exp(item.maximum - top) : 0.0f;
    return NanoWinner{order, token, top, simd_sum(part)};
}

// Eight lanes per token. Match the per-token products and reduction in nano_pick_fine.
// The eight SIMD groups exchange their 32 scores once. A tile contains no tail.
kernel void nano_pick_vocabulary(device const packed_ushort4 *matrix [[buffer(0)]],
                                 device const packed_float4 *readouts [[buffer(1)]],
                                 device NanoWinner *blocks [[buffer(2)]],
                                 constant NanoPick &shape [[buffer(3)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint wave [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scores[32];
    const uint index = 32 * wave + lane;
    const uint first = 32 * group.x;
    const uint token = first + index / 8;
    const uint length = 8 * shape.words;
    device const packed_ushort4 *row = matrix + token * length;
    device const packed_float4 *input = readouts + group.y * length;
    float4 four = float4(0.0f);
    _Pragma("clang loop unroll_count(8)")
    for (uint at = lane % 8; at < length; at += 8) {
        const float4 value = as_type<float4>(uint4(ushort4(row[at])) << 16);
        four = fma(value, float4(input[at]), four);
    }
    float score = (four.x + four.y) + (four.z + four.w);
    score += simd_shuffle_xor(score, 4);
    score += simd_shuffle_xor(score, 2);
    score += simd_shuffle_xor(score, 1);
    if (lane % 8 == 0) scores[index / 8] = score;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave != 0) return;
    score = scores[lane];
    bool counts = (as_type<uint>(score) & 0x7f800000u) != 0x7f800000u;
    for (uint i = 0; i < shape.suppressed; ++i) counts = counts && shape.tokens[i] != first + lane;
    const uint rank = counts ? nano_pick_order(score) : 0;
    const NanoWinner own = {rank, counts ? first + lane : 0xffffffffu, score, 1.0f};
    const NanoWinner block = nano_pick_union(own);
    if (lane == 0) blocks[group.y * (shape.candidates / 32) + group.x] = block;
}

kernel void nano_pick_blocks(device const NanoWinner *blocks [[buffer(0)]],
                            device NanoWinner *tiles [[buffer(1)]],
                            constant NanoPick &shape [[buffer(2)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint at = group.y * (shape.candidates / 1024) + group.x;
    const NanoWinner tile = nano_pick_union(blocks[32 * at + lane]);
    if (lane == 0) tiles[at] = tile;
}

// The last group writes a complete pick and the normalized share for one row.
// The zero pick and an invalid share turn an all-masked row into no proposal.
kernel void nano_pick_result(device const NanoWinner *tiles [[buffer(0)]],
                            device ulong *best [[buffer(1)]],
                            device float *scores [[buffer(2)]],
                            constant NanoPick &shape [[buffer(3)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint count = shape.candidates / 1024;
    device const NanoWinner *own = tiles + row * count;
    uint rank = 0;
    for (uint i = lane; i < count; i += 32) rank = max(rank, own[i].order);
    const uint order = simd_max(rank);
    const float top = nano_pick_value(order);
    float mass = 0.0f;
    uint winner = 0xffffffffu;
    for (uint i = lane; i < count; i += 32) {
        const NanoWinner part = own[i];
        if (part.order) mass += part.mass * exp(part.maximum - top);
        if (part.order == order) winner = min(winner, part.token);
    }
    const float sum = simd_sum(mass);
    const uint token = simd_min(winner);
    if (lane == 0) {
        best[row] = (ulong(order) << 32) | ulong(~token);
        scores[row] = order ? 1.0f / sum : as_type<float>(0x7fc00000u);
    }
}

// Field for field the words NanoPicks::ends lays out.
struct NanoEnds {
    uint candidates;   // of one readout
    uint pass;         // of the draft
    uint next;         // rows of the pass behind it: the first of this one's
    uint first;        // of the words of the later passes' grids
    uint words;        // of those
    uint listed;       // words of the grids that a pass counts itself
    float least;       // the chance a token is worth a pass at
    float next_holds;  // what a next token holds on average
    float2 holds[15];  // how often a token holds by the head's share for it
};

// How sure the head is of the token it proposes, its share of the candidates' softmax, and whether a draft goes on behind it
// (tenta_pool_runtime::head_chance): where no row of the next pass is worth it, zeros in the grids of all the later passes, so
// they run nothing. The host fills the chances with ones and the counts with zeros before a draft. One SIMD group a readout.
kernel void nano_pick_ends(device const float *scores [[buffer(0)]],
                           device float *shares [[buffer(1)]],
                           device uint *grids [[buffer(2)]],
                           device uint *listed [[buffer(3)]],
                           constant NanoEnds &run [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    // a share for every pass and row, then the chance of each row's draft, the rows of each pass that end, and the pass behind
    // which the draft has ended, counted from one
    device float *chances = shares + 5 * 32;
    device atomic_uint *ending = (device atomic_uint *)(chances + 32);
    device atomic_uint *ended = ending + 5;
    const uint before = simd_broadcast_first(atomic_load_explicit(ended, memory_order_relaxed));
    if (before != 0 && before <= run.pass) return;
    // The full vocabulary pass writes the share directly. A sidecar always scores at
    // least two selected tokens and leaves the normalization to this group.
    float share;
    if (run.candidates == 1) {
        share = scores[row];
    } else {
        device const float *own = scores + row * run.candidates;
        float most = -INFINITY;
        _Pragma("clang loop unroll_count(16)")
        for (uint at = lane; at < run.candidates; at += 32) most = max(most, own[at]);
        most = simd_max(most);
        float sum = 0.0f;
        _Pragma("clang loop unroll_count(16)")
        for (uint at = lane; at < run.candidates; at += 32) sum += exp(own[at] - most);
        const float total = simd_sum(sum);
        share = isfinite(most) ? 1.0f / total : as_type<float>(0x7fc00000u);
    }
    const bool number = isfinite(share);
    float holds = 0.0f;
    if (number) {
        holds = run.holds[14].y;
        for (uint i = 1; i < 15; ++i) {
            const float2 from = run.holds[i - 1], to = run.holds[i];
            if (share > to.x) continue;
            holds = from.y + (share - from.x) / (to.x - from.x) * (to.y - from.y);
            break;
        }
    }
    const float chance = chances[row] * holds;
    simdgroup_barrier(mem_flags::mem_device);
    if (lane == 0) {
        shares[run.pass * 32 + row] = number ? share : as_type<float>(0x7fc00000u);
        chances[row] = chance;
    }
    if (row >= run.next || chance * run.next_holds >= run.least) return;
    uint others = 0;
    if (lane == 0) others = atomic_fetch_add_explicit(ending + run.pass, 1, memory_order_relaxed);
    if (simd_broadcast_first(others) + 1 != run.next) return;
    if (lane == 0) atomic_store_explicit(ended, run.pass + 1, memory_order_relaxed);
    for (uint at = lane; at < run.words; at += 32) grids[run.first + at] = 0;
    for (uint at = lane; at < run.listed; at += 32) listed[at] = 0;
}

// What each side of a head's row is scaled by under its norm, 384 channels a SIMD group; a side with no number has none. The
// sums of the groups go through `parts`.
inline float2 nano_join_scale(thread const float4 (&values)[2][6], threadgroup float2 *parts, uint lane, uint part, uint channels) {
    float2 energy = float2(0.0f);
    #pragma unroll
    for (uint i = 0; i < 6; ++i) {
        energy += float2(dot(values[0][i], values[0][i]), dot(values[1][i], values[1][i]));
    }
    energy = simd_sum(energy);
    if (lane == 0) parts[part] = energy;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    energy = (parts[0] + parts[1]) + (parts[2] + parts[3]);
    return select(1.0f / sqrt(energy / float(channels) + 1e-5f), float2(NAN), !isfinite(energy));
}

// The head's next row of every seat: the embedding of the token its last pass proposed beside the readout that proposed it,
// which lies in the row its order names, each under its norm. A pass with no number proposed nothing, and its next row holds none. 128 threads a row.
kernel void nano_pick_rows(device const uchar *embedding [[buffer(0)]],
                           device const packed_float4 *readouts [[buffer(1)]],
                           device const ulong *best [[buffer(2)]],
                           device const packed_float4 *gains [[buffer(3)]],
                           device packed_float4 *out [[buffer(4)]],
                           device const uint *order [[buffer(5)]],
                           constant NanoPick &shape [[buffer(6)]],
                           device const uchar *book [[buffer(7), function_constant(nano_booked)]],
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
    #pragma unroll
    for (uint i = 0; i < 6; ++i) {
        const uint at = tid + 128 * i;
        values[0][i] = nano_stored_four(stored, at, shape, nano_booked ? book : embedding);
        values[1][i] = float4(readouts[order[row] * fours + at]);
    }
    const float2 scale = nano_join_scale(values, parts, lane, part, 4 * fours);
    #pragma unroll
    for (uint side = 0; side < 2; ++side) {
        const float by = chosen == 0 ? NAN : scale[side];
        #pragma unroll
        for (uint i = 0; i < 6; ++i) {
            const uint at = tid + 128 * i;
            out[(2 * row + side) * fours + at] = packed_float4(values[side][i] * by * float4(gains[side * fours + at]));
        }
    }
}

// The rows of a prompt that the head stores as the target runs it, in FP16 for the matrix units: each one's token, and where the
// readout of the position before it lies: a row of the pass, or from 0x80000000 on one the host kept, or all ones for none, whose
// readout is zeros. A kept one is rounded as the pass's own are, so a row's bits do not say where the prompt was cut. 128 threads a row.
kernel void nano_join_prompt(device const uchar *embedding [[buffer(0)]],
                             device const packed_half4 *readouts [[buffer(1)]],
                             device const packed_float4 *before [[buffer(2)]],
                             device const packed_float4 *gains [[buffer(3)]],
                             device packed_half4 *out [[buffer(4)]],
                             device const uint2 *told [[buffer(5)]],
                             constant NanoPick &shape [[buffer(6)]],
                             device const uchar *book [[buffer(7), function_constant(nano_booked)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float2 parts[4];
    const uint fours = 8 * shape.words;
    const uint2 own = told[row];
    device const uchar *stored = embedding + ulong(own.x) * (shape.units * shape.stride);
    const bool none = own.y == 0xffffffffu;
    const bool kept = own.y >= 0x80000000u;
    const uint from = none ? 0 : (own.y & 0x7fffffffu) * fours;
    float4 values[2][6];
    #pragma unroll
    for (uint i = 0; i < 6; ++i) {
        const uint at = tid + 128 * i;
        values[0][i] = nano_stored_four(stored, at, shape, nano_booked ? book : embedding);
        values[1][i] = none ? float4(0.0f) : kept ? float4(half4(float4(before[from + at]))) : float4(readouts[from + at]);
    }
    const float2 scale = nano_join_scale(values, parts, lane, part, 4 * fours);
    #pragma unroll
    for (uint side = 0; side < 2; ++side) {
        #pragma unroll
        for (uint i = 0; i < 6; ++i) {
            const uint at = tid + 128 * i;
            out[(2 * row + side) * fours + at] = packed_half4(half4(values[side][i] * scale[side] * float4(gains[side * fours + at])));
        }
    }
}

// ---- a draft behind a verify that has not ended -------------------------------------------------

// Field for field the words of nano/on_device/ahead.rs, which names the bytes below too.
struct NanoAhead {
    uint rows;       // of the verify: the seat's last token and the drafts behind it
    uint wants;      // tokens the seat asks for next
    uint first;      // the seat's position behind that of the verify's first row, where the head goes on
    uint tokens[8];  // the verify's
};

// What the head reads behind a verify, from the target's picks behind its rows. The target keeps the rows whose tokens it
// picked itself. The last of them asks and comes first, and the others lie behind it in their order: each row's token as a
// pick of the head answers one, the row whose readout it has, and its place in the extent they all lie in, which is none for a row
// not kept. And for every pass the position of its asking row, for its attention and for its index. What the verify reported moves
// aside, for the head's rows report in the same words. One thread.
kernel void nano_lay_ahead(device const uint4 *picks [[buffer(0)]],
                           device uint *status [[buffer(1)]],
                           device uchar *ahead [[buffer(2)]],
                           constant NanoAhead &run [[buffer(3)]]) {
    device ulong *chosen = (device ulong *)(ahead + 128);
    device uint *order = (device uint *)(ahead + 192);
    device uint *reported = (device uint *)(ahead + 224);
    uint kept = 1;
    while (kept < run.rows && picks[kept - 1].x == run.tokens[kept]) ++kept;
    for (uint row = 0; row < run.rows; ++row) {
        const uint from = row == 0 ? kept - 1 : row < kept ? row - 1 : row;
        order[row] = from;
        // a pick of no token is all ones, and proposes nothing
        chosen[row] = ulong(~picks[from].x);
        *(device uint *)(ahead + 256 + 256 * row) = from < kept ? (run.first + from) % 2048 : 0xffffffffu;
        reported[row] = status[row];
        status[row] = 0xffffffffu;
    }
    for (uint pass = 0; pass < run.wants; ++pass) {
        const uint behind = run.first + kept - 1 + pass;
        if (pass > 0) *(device uint *)(ahead + 256 + 256 * (8 + pass)) = behind % 2048;
        *(device uint *)(ahead + 3840 + 256 * pass) = behind;
        *(device uint *)(ahead + 5376 + 256 * pass) = behind;
    }
}

// A verify's readouts beside those of the head, whose passes write over them. A thread four channels.
kernel void nano_lay_aside(device const packed_float4 *readouts [[buffer(0)]],
                           device packed_float4 *aside [[buffer(1)]],
                           uint at [[thread_position_in_grid]]) {
    aside[at] = readouts[at];
}
