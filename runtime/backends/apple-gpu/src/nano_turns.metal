// =============================================================================
// File: nano_turns.metal
// Description: What a NemoChonk Nano pass decides on the device: the routes and the experts' job lists, the sparse blocks'
//              cache rows, their index and the positions it picks, and the attention over the stored codes.
// Example: compiled behind nano_math.metal by NanoTurns::compile in nano/turns.rs.
// =============================================================================
// nano/turns.rs states every definition for the host. No kernel here reads another row's numbers, so a row's bits are
// its own beside any other rows.

// Whether a row attends to the positions picked for it, or to every one it sees.
constant uint nano_choice [[function_constant(0)]];
constant bool nano_listed = nano_choice != 0;
// Whether the rows go to the exact products: in FP32, an expert's job a tile of its own.
constant uint nano_products [[function_constant(1)]];
constant bool nano_exact = nano_products != 0;
constant bool nano_rounded = !nano_exact;

constant uint NANO_EXPERTS = 512;
constant uint NANO_PICKS = 10;
constant uint NANO_LATENT = 768;
// Positions of an extent, and the most a row attends to.
constant uint NANO_LIMIT = 2048;
// A stored position: 256 key codes, then 256 value codes.
constant uint NANO_RECORD = 512;
// Scores a row holds: the best of the positions before, then those of one wave.
constant uint NANO_SCORES = 10240;

// The value of E4M3 codes. The two codes that are no number stay none.
inline float4 nano_codes(uchar4 codes) {
    const uint4 bits = uint4(codes);
    const uint4 magnitude = bits & 127;
    const float4 tiny = float4(magnitude) * (1.0f / 512.0f);
    const float4 wide = as_type<float4>((magnitude << 20) + (120u << 23));
    float4 value = select(wide, tiny, magnitude < 8);
    value = select(value, float4(NAN), magnitude == 127);
    return as_type<float4>(as_type<uint4>(value) | ((bits & 128) << 24));
}

// The nearest E4M3 code, ties to even, clamped at 448. The caller refuses a value that is not finite.
inline uchar nano_code(float value) {
    const uint bits = as_type<uint>(value);
    const uint sign = (bits >> 24) & 128;
    const uint magnitude = bits & 0x7fffffff;
    if (magnitude >= as_type<uint>(448.0f)) return uchar(sign | 0x7e);
    const uint field = magnitude >> 23;
    if (field < 100) return uchar(sign);
    uint code;
    if (field < 121) {
        // steps of 2^-9 under the least normal code
        const uint shift = 141 - field;
        const uint significand = (magnitude & 0x7fffff) | 0x800000;
        if (shift > 25) return uchar(sign);
        const uint kept = significand >> shift;
        const uint rest = significand & ((1u << shift) - 1);
        const uint tie = 1u << (shift - 1);
        code = kept + uint(rest > tie || (rest == tie && (kept & 1) != 0));
    } else {
        const uint kept = magnitude >> 20;
        const uint rest = magnitude & 0xfffff;
        code = kept + uint(rest > 0x80000 || (rest == 0x80000 && (kept & 1) != 0)) - (120u << 3);
    }
    return uchar(sign | min(code, 0x7eu));
}

// ---- the experts ------------------------------------------------------------------------

struct NanoRoute {
    float bias[512];
    float scale;
    uint site;
};

// Each row's ten best experts by sigmoid(score) + bias, the lower expert first among equals, and their weights: a
// pick's sigmoid times the scale over the ten's sum, added in pick order. One SIMD group a row, sixteen experts a lane.
// For the exact products `order` is their list of tiles: the expert, one job, and its slot eight times.
kernel void nano_route_rows(device const float *scores [[buffer(0)]],
                            device uint *order [[buffer(1)]],
                            device float *weights [[buffer(2)]],
                            device atomic_uint *counts [[buffer(3), function_constant(nano_rounded)]],
                            device atomic_uint *status [[buffer(4)]],
                            constant NanoRoute &args [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    float probability[16];
    float corrected[16];
    bool finite = true;
    for (uint i = 0; i < 16; ++i) {
        const uint expert = 32 * i + lane;
        const float score = scores[NANO_EXPERTS * row + expert];
        finite = finite && isfinite(score);
        probability[i] = 1.0f / (1.0f + nano_exp(clamp(-score, -80.0f, 80.0f)));
        corrected[i] = probability[i] + args.bias[expert];
    }
    uint picked[NANO_PICKS];
    float share[NANO_PICKS];
    float mass = 0.0f;
    for (uint pick = 0; pick < NANO_PICKS; ++pick) {
        float best = -INFINITY;
        for (uint i = 0; i < 16; ++i) best = max(best, corrected[i]);
        best = simd_max(best);
        uint own = NANO_EXPERTS;
        for (uint i = 16; i-- > 0;) own = corrected[i] == best ? 32 * i + lane : own;
        // a row with no number is refused by its site: it still names an expert of the model
        own = min(simd_min(own), NANO_EXPERTS - 1);
        const bool mine = own % 32 == lane;
        share[pick] = simd_max(mine ? probability[own / 32] : -INFINITY);
        if (mine) corrected[own / 32] = -INFINITY;
        picked[pick] = own;
        mass += share[pick];
    }
    mass = max(mass, 0x1p-14f);
    if (lane < NANO_PICKS) {
        const uint slot = NANO_PICKS * row + lane;
        weights[slot] = share[lane] * args.scale / mass;
        if (nano_exact) {
            device uint *tile = order + 10 * slot;
            tile[0] = picked[lane];
            tile[1] = 1;
            for (uint i = 2; i < 10; ++i) tile[i] = slot;
        } else {
            order[slot] = picked[lane];
            atomic_fetch_add_explicit(&counts[picked[lane]], 1, memory_order_relaxed);
        }
    }
    if (!finite) nano_report(status, args.site);
}

// Field for field the record of nano_units.metal.
struct NanoTile {
    uint expert;
    uint first;
    uint count;
};

struct NanoStart {
    // where the narrow tiles begin in the list, and the threadgroups across an up and a down projection
    uint narrow;
    uint up;
    uint down;
};

// One thread: where each expert's jobs begin, the tiles they are answered in, and the grids of the four dispatches that
// answer them: up and down, each in tiles of thirty-two jobs, then of sixteen.
kernel void nano_start_jobs(device const uint *counts [[buffer(0)]],
                            device uint *starts [[buffer(1)]],
                            device NanoTile *tiles [[buffer(2)]],
                            device packed_uint3 *grids [[buffer(3)]],
                            constant NanoStart &args [[buffer(4)]],
                            uint tid [[thread_position_in_grid]]) {
    uint at = 0;
    uint wide = 0;
    uint narrow = 0;
    for (uint expert = 0; expert < NANO_EXPERTS; ++expert) {
        starts[expert] = at;
        const uint end = at + counts[expert];
        while (at < end) {
            const uint left = end - at;
            const uint count = min(left, left > 16 ? 32u : 16u);
            const uint slot = left > 16 ? wide++ : args.narrow + narrow++;
            tiles[slot].expert = expert;
            tiles[slot].first = at;
            tiles[slot].count = count;
            at += count;
        }
    }
    grids[0] = packed_uint3(args.up, wide, 1);
    grids[1] = packed_uint3(args.up, narrow, 1);
    grids[2] = packed_uint3(args.down, wide, 1);
    grids[3] = packed_uint3(args.down, narrow, 1);
}

// Every job's latent row in FP16 behind the others of its expert, as the up projection reads it, and where it lies. The
// counts go back to zero. One SIMD group a job.
kernel void nano_lay_jobs(device const uint *order [[buffer(0)]],
                          device const uint *starts [[buffer(1)]],
                          device atomic_uint *counts [[buffer(2)]],
                          device const float *latent [[buffer(3)]],
                          device half *inputs [[buffer(4)]],
                          device uint *places [[buffer(5)]],
                          device atomic_uint *status [[buffer(6)]],
                          constant uint &site [[buffer(7)]],
                          uint job [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint at = 0;
    if (lane == 0) {
        const uint expert = order[job];
        at = starts[expert] + atomic_fetch_sub_explicit(&counts[expert], 1, memory_order_relaxed) - 1;
        places[job] = at;
    }
    at = simd_broadcast_first(at);
    device const float *row = latent + NANO_LATENT * (job / NANO_PICKS);
    bool finite = true;
    for (uint i = lane; i < NANO_LATENT; i += 32) {
        const half value = half(row[i]);
        inputs[NANO_LATENT * at + nano_nibble(i)] = value;
        finite = finite && isfinite(value);
    }
    if (!finite) nano_report(status, site);
}

// nano_latent_rows over answers that lie where their jobs were laid, in FP16 for the expansion behind it.
kernel void nano_merge_rows(device const float *reduced [[buffer(0)]],
                            device const uint *places [[buffer(1)]],
                            device const float *weights [[buffer(2)]],
                            device const float *gain [[buffer(3)]],
                            device half *merged [[buffer(4)]],
                            device atomic_uint *status [[buffer(5)]],
                            constant uint &site [[buffer(6)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sums[NANO_LATENT];
    threadgroup float scale;
    device const uint *own = places + NANO_PICKS * row;
    device const float *weight = weights + NANO_PICKS * row;
    for (uint i = tid; i < NANO_LATENT; i += 256) {
        float sum = 0.0f;
        for (uint j = 0; j < NANO_PICKS; ++j) sum = sum + reduced[NANO_LATENT * own[j] + i] * weight[j];
        sums[i] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float energy = 0.0f;
        for (uint i = 0; i < NANO_LATENT; ++i) energy = energy + sums[i] * sums[i];
        scale = 1.0f / precise::sqrt(energy / 768.0f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // an energy that overflowed scales the row to zero: refuse it here
    bool finite = isfinite(scale) && scale > 0.0f;
    for (uint i = tid; i < NANO_LATENT; i += 256) {
        const half value = half(sums[i] * scale * gain[i]);
        merged[NANO_LATENT * row + i] = value;
        finite = finite && isfinite(value);
    }
    if (!finite) nano_report(status, site);
}

// ---- the sparse blocks --------------------------------------------------------------------

struct NanoCache {
    float gain[128];
    float bias[128];
    // the first row's position in its extent, and where the block's planes begin there
    uint position;
    uint plane;
    uint index;
    uint site;
};

// Each row's key, value and normalized index codes, behind the positions its extent holds. One SIMD group a row.
kernel void nano_cache_rows(device const float *keys [[buffer(0)]],
                            device const float *values [[buffer(1)]],
                            device const float *raw [[buffer(2)]],
                            device uchar *extent [[buffer(3)]],
                            device atomic_uint *status [[buffer(4)]],
                            constant NanoCache &args [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    bool finite = true;
    device uchar *record = extent + args.plane + (args.position + row) * NANO_RECORD;
    for (uint i = lane; i < 256; i += 32) {
        const float key = keys[256 * row + i];
        const float value = values[256 * row + i];
        record[i] = nano_code(key);
        record[256 + i] = nano_code(value);
        finite = finite && isfinite(key) && isfinite(value);
    }
    float own[4];
    float sum = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        own[i] = raw[128 * row + 32 * i + lane];
        sum += own[i];
    }
    const float mean = nano_total(sum) / 128.0f;
    float spread = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        own[i] -= mean;
        spread = fma(own[i], own[i], spread);
    }
    const float root = precise::sqrt(nano_total(spread) / 128.0f + 1e-6f);
    device uchar *index = extent + args.index + (args.position + row) * 128;
    for (uint i = 0; i < 4; ++i) {
        const uint at = 32 * i + lane;
        const float value = own[i] / root * args.gain[at] + args.bias[at];
        index[at] = nano_code(value);
        finite = finite && isfinite(value);
    }
    if (!finite) nano_report(status, args.site);
}

// The same norm over the 3,072 channels of a row, for the index's query.
kernel void nano_norm_rows(device const float *rows [[buffer(0)]],
                           device const float *gain [[buffer(1)]],
                           device const float *bias [[buffer(2)]],
                           device float *normed [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    device const float *own = rows + 3072 * row;
    float sum = 0.0f;
    for (uint i = lane; i < 3072; i += 32) sum += own[i];
    const float mean = nano_total(sum) / 3072.0f;
    float spread = 0.0f;
    for (uint i = lane; i < 3072; i += 32) {
        const float apart = own[i] - mean;
        spread = fma(apart, apart, spread);
    }
    const float root = precise::sqrt(nano_total(spread) / 3072.0f + 1e-6f);
    for (uint i = lane; i < 3072; i += 32) {
        normed[3072 * row + i] = (own[i] - mean) / root * gain[i] + bias[i];
    }
}

struct NanoScore {
    // the first row's position and the rows; the first position scored and how many; the column its score lies in
    uint base;
    uint rows;
    uint start;
    uint count;
    uint at;
};

// The index scores of four rows over 128 neighbouring positions of an extent, a position a thread: over the four index
// heads, what is positive of the query's dot product times the head's weight over the root of 512. A position a row may
// not see scores minus infinity.
kernel void nano_score_rows(device const uchar4 *index [[buffer(0)]],
                            device const float4 *query [[buffer(1)]],
                            device const packed_float4 *gate [[buffer(2)]],
                            device float *scores [[buffer(3)]],
                            constant NanoScore &args [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float4 asked[4][4][32];
    const uint row = 4 * group.y;
    for (uint i = tid; i < 512; i += 128) {
        asked[i / 128][(i / 32) % 4][i % 32] = row + i / 128 < args.rows ? query[128 * row + i] : float4(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint position = 128 * group.x + tid;
    if (position >= args.count) return;
    device const uchar4 *codes = index + 32 * position;
    float4 sums[4][4];
    NANO_EVERY for (uint r = 0; r < 4; ++r) NANO_EVERY for (uint h = 0; h < 4; ++h) sums[r][h] = float4(0.0f);
    for (uint c = 0; c < 32; ++c) {
        const float4 code = nano_codes(codes[c]);
        NANO_EVERY for (uint r = 0; r < 4; ++r) {
            NANO_EVERY for (uint h = 0; h < 4; ++h) sums[r][h] = fma(asked[r][h][c], code, sums[r][h]);
        }
    }
    for (uint r = 0; r < 4 && row + r < args.rows; ++r) {
        const float4 weight = float4(gate[row + r]) * 0.044194173824159216f;
        float score = 0.0f;
        for (uint h = 0; h < 4; ++h) {
            const float dot = (sums[r][h].x + sums[r][h].y) + (sums[r][h].z + sums[r][h].w);
            score = fma(isfinite(dot) ? max(dot, 0.0f) : NAN, weight[h], score);
        }
        const bool seen = args.start + position <= args.base + row + r;
        scores[NANO_SCORES * (row + r) + args.at + position] = seen ? score : -INFINITY;
    }
}

struct NanoPick {
    uint base;
    // the wave's first position and its positions, and whether a wave went before
    uint start;
    uint count;
    uint kept;
    uint site;
};

// A row's best 2,048 positions of those kept from the waves before and of this wave, in position order, the earlier
// first among equals, and their scores for the wave behind. One group of 256 threads a row: eight bits of the least
// score that enters are fixed a round, by counting.
kernel void nano_pick_rows(device float *scores [[buffer(0)]],
                           device uint *picked [[buffer(1)]],
                           device atomic_uint *status [[buffer(2)]],
                           constant NanoPick &args [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint bins[256];
    threadgroup uint above[256];
    threadgroup uint equal[256];
    threadgroup uint least;
    threadgroup uint missing;
    threadgroup uint places[NANO_LIMIT];
    threadgroup float held[NANO_LIMIT];
    device float *own = scores + NANO_SCORES * row;
    device uint *list = picked + NANO_LIMIT * row;
    // columns: the kept scores, then the wave's up to the row's own position
    const uint first = args.kept != 0 ? 0 : NANO_LIMIT;
    const uint seen = args.base + row + 1;
    const uint count = NANO_LIMIT - first + min(args.count, seen - min(seen, args.start));
    const uint each = (count + 255) / 256;
    const uint from = min(count, tid * each);
    const uint to = min(count, from + each);
    atomic_store_explicit(&bins[tid], 0, memory_order_relaxed);
    if (tid == 0) {
        least = 0;
        missing = NANO_LIMIT;
    }
    // larger scores have larger keys
    const auto key_of = [](float score) {
        const uint bits = as_type<uint>(score);
        return (bits >> 31) != 0 ? ~bits : bits | 0x80000000u;
    };
    bool finite = true;
    for (uint i = from; i < to; ++i) finite = finite && isfinite(own[first + i]);
    for (uint shift = 32; shift != 0;) {
        shift -= 8;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint known = least;
        for (uint i = from; i < to; ++i) {
            const uint key = key_of(own[first + i]);
            if (shift == 24 || (key >> (shift + 8)) == known) {
                atomic_fetch_add_explicit(&bins[(key >> shift) & 255], 1, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            uint bin = 255;
            uint left = missing;
            for (; bin > 0; --bin) {
                const uint held_here = atomic_load_explicit(&bins[bin], memory_order_relaxed);
                if (held_here >= left) break;
                left -= held_here;
            }
            missing = left;
            least = (known << 8) | bin;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        atomic_store_explicit(&bins[tid], 0, memory_order_relaxed);
    }
    uint more = 0;
    uint same = 0;
    const uint last = least;
    const uint wanted = missing;
    for (uint i = from; i < to; ++i) {
        const uint key = key_of(own[first + i]);
        more += uint(key > last);
        same += uint(key == last);
    }
    above[tid] = more;
    equal[tid] = same;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint a = 0;
        uint e = 0;
        for (uint i = 0; i < 256; ++i) {
            const uint x = above[i];
            const uint y = equal[i];
            above[i] = a;
            equal[i] = e;
            a += x;
            e += y;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    more = above[tid];
    same = equal[tid];
    for (uint i = from; i < to; ++i) {
        const float score = own[first + i];
        const uint key = key_of(score);
        if (key < last || (key == last && same >= wanted)) {
            same += uint(key == last);
            continue;
        }
        const uint at = more + min(same, wanted);
        if (at < NANO_LIMIT) {
            const uint column = first + i;
            places[at] = column < NANO_LIMIT ? list[column] : args.start + column - NANO_LIMIT;
            held[at] = score;
        }
        more += uint(key > last);
        same += uint(key == last);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < NANO_LIMIT; i += 256) {
        list[i] = places[i];
        own[i] = held[i];
    }
    if (!finite) nano_report(status, args.site);
}

// The extents of the seat, by address.
struct NanoPlaces {
    device const uchar *at[128];
};

struct NanoAttend {
    uint base;
    uint plane;
    uint site;
};

// Eight query heads of a row over its positions, 128 of them a turn. A head's score is its dot product over 16; its
// shares are taken against the best score so far, and what was gathered before is scaled down as the best grows. A
// channel's sum runs over the positions in order. The answer is FP16, for the product behind it.
kernel void nano_attend_rows(device const float4 *query [[buffer(0)]],
                             constant NanoPlaces &extents [[buffer(1)]],
                             device const uint *picked [[buffer(2)]],
                             device half2 *out [[buffer(3)]],
                             device atomic_uint *status [[buffer(4)]],
                             constant NanoAttend &args [[buffer(5)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 asked[8][64];
    threadgroup float shares[128][8];
    threadgroup float parts[4][8];
    const uint row = group.y;
    device const uint *list = picked + NANO_LIMIT * row;
    for (uint i = tid; i < 512; i += 128) asked[i / 64][i % 64] = query[1024 * row + 512 * group.x + i];
    const uint seen = min(args.base + row + 1, NANO_LIMIT);
    float peak[8];
    float mass[8];
    float2 sums[8];
    NANO_EVERY for (uint h = 0; h < 8; ++h) {
        peak[h] = -INFINITY;
        mass[h] = 0.0f;
        sums[h] = float2(0.0f);
    }
    for (uint from = 0; from < seen; from += 128) {
        const uint turn = min(128u, seen - from);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score[8];
        NANO_EVERY for (uint h = 0; h < 8; ++h) score[h] = -INFINITY;
        if (tid < turn) {
            const uint position = nano_listed ? list[from + tid] : from + tid;
            device const uchar4 *key =
                (device const uchar4 *)(extents.at[position / NANO_LIMIT] + args.plane + position % NANO_LIMIT * NANO_RECORD);
            float4 dots[8];
            NANO_EVERY for (uint h = 0; h < 8; ++h) dots[h] = float4(0.0f);
            for (uint c = 0; c < 64; ++c) {
                const float4 code = nano_codes(key[c]);
                NANO_EVERY for (uint h = 0; h < 8; ++h) dots[h] = fma(asked[h][c], code, dots[h]);
            }
            NANO_EVERY for (uint h = 0; h < 8; ++h) {
                score[h] = ((dots[h].x + dots[h].y) + (dots[h].z + dots[h].w)) * (1.0f / 16.0f);
            }
        }
        NANO_EVERY for (uint h = 0; h < 8; ++h) {
            const float most = simd_max(score[h]);
            if (lane == 0) parts[part][h] = most;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float shrink[8];
        float share[8];
        NANO_EVERY for (uint h = 0; h < 8; ++h) {
            const float most = max(max(parts[0][h], parts[1][h]), max(parts[2][h], parts[3][h]));
            const float next = max(peak[h], most);
            shrink[h] = nano_share(peak[h] - next);
            peak[h] = next;
            share[h] = tid < turn ? nano_share(score[h] - next) : 0.0f;
            shares[tid][h] = share[h];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NANO_EVERY for (uint h = 0; h < 8; ++h) {
            const float total = nano_total(share[h]);
            if (lane == 0) parts[part][h] = total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NANO_EVERY for (uint h = 0; h < 8; ++h) {
            mass[h] = mass[h] * shrink[h] + (((parts[0][h] + parts[1][h]) + parts[2][h]) + parts[3][h]);
            sums[h] *= shrink[h];
        }
        for (uint i = 0; i < turn; ++i) {
            const uint position = nano_listed ? list[from + i] : from + i;
            const uchar2 codes = *(device const uchar2 *)(extents.at[position / NANO_LIMIT] + args.plane +
                                                          position % NANO_LIMIT * NANO_RECORD + 256 + 2 * tid);
            const float2 value = nano_codes(uchar4(codes, 0, 0)).xy;
            NANO_EVERY for (uint h = 0; h < 8; ++h) sums[h] = fma(float2(shares[i][h]), value, sums[h]);
        }
    }
    bool finite = true;
    NANO_EVERY for (uint h = 0; h < 8; ++h) {
        const half2 value = half2(sums[h] / mass[h]);
        out[2048 * row + 1024 * group.x + 128 * h + tid] = value;
        finite = finite && all(isfinite(value));
    }
    if (!finite) nano_report(status, args.site);
}

// ---- the attention of a decode row ------------------------------------------------------
// Few rows leave most of the device idle, so a row's positions are worked in turns of 128 beside one another: every
// head's scores and the best of each turn, then each turn's sums against the best of all, then the turns in order.

struct NanoParts {
    uint base;
    uint plane;
    // turns a row's scores and sums have room for beside one another: the most any row of the pass has
    uint turns;
    uint site;
};

inline uint nano_seen(constant NanoParts &args, uint row) {
    return min(args.base + row + 1, NANO_LIMIT);
}

// Eight heads of a row over one turn: scores by position, and the best of each head behind the row's scores.
kernel void nano_weigh_turns(device const float4 *query [[buffer(0)]],
                             constant NanoPlaces &extents [[buffer(1)]],
                             device const uint *picked [[buffer(2)]],
                             device float *scores [[buffer(3)]],
                             constant NanoParts &args [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 asked[8][64];
    threadgroup float parts[4][8];
    const uint row = group.y;
    const uint side = group.x & 1;
    const uint turn = group.x / 2;
    for (uint i = tid; i < 512; i += 128) asked[i / 64][i % 64] = query[1024 * row + 512 * side + i];
    const uint at = 128 * turn + tid;
    device float *own = scores + args.turns * 16 * 129 * row;
    float score[8];
    NANO_EVERY for (uint h = 0; h < 8; ++h) score[h] = -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (at < nano_seen(args, row)) {
        const uint position = nano_listed ? picked[NANO_LIMIT * row + at] : at;
        device const uint4 *key =
            (device const uint4 *)(extents.at[position / NANO_LIMIT] + args.plane + position % NANO_LIMIT * NANO_RECORD);
        // read whole before the first is used: the reads wait beside one another
        uint4 codes[16];
        NANO_EVERY for (uint i = 0; i < 16; ++i) codes[i] = key[i];
        float4 dots[8];
        NANO_EVERY for (uint h = 0; h < 8; ++h) dots[h] = float4(0.0f);
        NANO_EVERY for (uint i = 0; i < 16; ++i) {
            NANO_EVERY for (uint j = 0; j < 4; ++j) {
                const float4 code = nano_codes(as_type<uchar4>(codes[i][j]));
                NANO_EVERY for (uint h = 0; h < 8; ++h) dots[h] = fma(asked[h][4 * i + j], code, dots[h]);
            }
        }
        NANO_EVERY for (uint h = 0; h < 8; ++h) {
            score[h] = ((dots[h].x + dots[h].y) + (dots[h].z + dots[h].w)) * (1.0f / 16.0f);
        }
    }
    device float4 *row_scores = (device float4 *)(own + 16 * at + 8 * side);
    row_scores[0] = float4(score[0], score[1], score[2], score[3]);
    row_scores[1] = float4(score[4], score[5], score[6], score[7]);
    NANO_EVERY for (uint h = 0; h < 8; ++h) {
        const float most = simd_max(score[h]);
        if (lane == 0) parts[part][h] = most;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        own[args.turns * 16 * 128 + 16 * turn + 8 * side + tid] =
            max(max(parts[0][tid], parts[1][tid]), max(parts[2][tid], parts[3][tid]));
    }
}

// Sixteen heads of a row over one turn and half the channels: the turn's sums from zero, its positions in order, and
// what its shares come to.
kernel void nano_gather_turns(device const float *scores [[buffer(0)]],
                              constant NanoPlaces &extents [[buffer(1)]],
                              device const uint *picked [[buffer(2)]],
                              device float *sums [[buffer(3)]],
                              constant NanoParts &args [[buffer(4)]],
                              uint2 group [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float peak[16];
    threadgroup float4 shares[128][4];
    threadgroup uint4 values[128][8];
    threadgroup float parts[4][16];
    const uint row = group.y;
    const uint side = group.x & 1;
    const uint turn = group.x / 2;
    const uint seen = nano_seen(args, row);
    if (128 * turn >= seen) return;
    const uint count = min(128u, seen - 128 * turn);
    device const float *own = scores + args.turns * 16 * 129 * row;
    device float *out = sums + args.turns * 16 * 257 * row;
    if (tid < 16) {
        float best = -INFINITY;
        for (uint i = 0; i < (seen + 127) / 128; ++i) best = max(best, own[args.turns * 16 * 128 + 16 * i + tid]);
        peak[tid] = best;
    }
    const uint at = 128 * turn + tid;
    if (tid < count) {
        const uint position = nano_listed ? picked[NANO_LIMIT * row + at] : at;
        device const uint4 *value = (device const uint4 *)(extents.at[position / NANO_LIMIT] + args.plane +
                                                           position % NANO_LIMIT * NANO_RECORD + 256 + 128 * side);
        NANO_EVERY for (uint i = 0; i < 8; ++i) values[tid][i] = value[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 share[4];
    device const float4 *row_scores = (device const float4 *)(own + 16 * at);
    NANO_EVERY for (uint i = 0; i < 4; ++i) {
        share[i] = float4(0.0f);
        if (tid < count) {
            const float4 score = row_scores[i];
            NANO_EVERY for (uint j = 0; j < 4; ++j) share[i][j] = nano_share(score[j] - peak[4 * i + j]);
        }
        shares[tid][i] = share[i];
    }
    if (side == 0) {
        NANO_EVERY for (uint h = 0; h < 16; ++h) {
            const float total = nano_total(share[h / 4][h % 4]);
            if (lane == 0) parts[part][h] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (side == 0 && tid < 16) {
        out[args.turns * 16 * 256 + 16 * turn + tid] =
            ((parts[0][tid] + parts[1][tid]) + parts[2][tid]) + parts[3][tid];
    }
    // four heads and four channels a thread
    const uint heads = tid / 32;
    const uint channel = tid % 32;
    float4 sum[4];
    NANO_EVERY for (uint h = 0; h < 4; ++h) sum[h] = float4(0.0f);
    for (uint i = 0; i < count; ++i) {
        const float4 value = nano_codes(as_type<uchar4>(values[i][channel / 4][channel % 4]));
        const float4 weight = shares[i][heads];
        NANO_EVERY for (uint h = 0; h < 4; ++h) sum[h] = fma(float4(weight[h]), value, sum[h]);
    }
    device float4 *to = (device float4 *)out + 1024 * turn;
    NANO_EVERY for (uint h = 0; h < 4; ++h) to[64 * (4 * heads + h) + 32 * side + channel] = sum[h];
}

// A row's turns added in order, over what their shares come to.
kernel void nano_join_turns(device const float *sums [[buffer(0)]],
                            device float4 *out [[buffer(1)]],
                            device atomic_uint *status [[buffer(2)]],
                            constant NanoParts &args [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    const uint row = group.y;
    const uint i = 256 * group.x + tid;
    const uint turns = (nano_seen(args, row) + 127) / 128;
    device const float *own = sums + args.turns * 16 * 257 * row;
    float4 sum = float4(0.0f);
    float mass = 0.0f;
    for (uint turn = 0; turn < turns; ++turn) {
        sum += ((device const float4 *)own)[1024 * turn + i];
        mass += own[args.turns * 16 * 256 + 16 * turn + i / 64];
    }
    const float4 value = sum / mass;
    out[1024 * row + i] = value;
    if (!all(isfinite(value))) nano_report(status, args.site);
}
