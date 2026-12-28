// =============================================================================
// File: nano_turns.metal
// Description: What a NemoChonk Nano pass decides on the device: the routes and the experts' job lists, the sparse blocks'
//              cache rows, their index and the positions it picks, and a decode row's attention over the stored codes.
// Example: compiled behind nano_math.metal by NanoTurns::compile in nano/turns.rs.
// =============================================================================
// nano/turns.rs states every definition for the host. No kernel here reads another row's numbers, so a row's bits are
// its own beside any other rows. A row reports to a word of its own, for beside it may lie another seat's.

// Whether a row attends to the positions picked for it, or to every one it sees.
constant uint nano_choice [[function_constant(0)]];
constant bool nano_listed = nano_choice != 0;
// Whether the rows go to the exact products: in FP32, an expert's job a tile of its own.
constant uint nano_products [[function_constant(1)]];
constant bool nano_exact = nano_products != 0;
constant bool nano_rounded = !nano_exact;
// The updates that advance the streams, and the rows then read from them.
constant uint nano_updates [[function_constant(2)]];
constant bool nano_updated = nano_updates != 0;
constant uint nano_reads [[function_constant(3)]];
constant bool nano_second = nano_reads > 1;
// The reads whose rows a step of nano_advance_rows leaves in codes too, a bit each: halves for the matrix units, or whole
// ones for the vector units where the third bit is set.
constant uint nano_coding [[function_constant(6)]];
constant uint nano_codings = is_function_constant_defined(nano_coding) ? nano_coding : 0;
// Whether the experts read a job's channels as MXFP4 codes lie.
constant uint nano_order [[function_constant(4)]];
constant bool nano_crossed = nano_order != 0;

constant uint NANO_EXPERTS = 512;
constant uint NANO_PICKS = 10;
constant uint NANO_LATENT = 768;
// Positions of an extent, and the most a row attends to.
constant uint NANO_LIMIT = 2048;
// A stored position: 256 key codes, then 256 value codes.
constant uint NANO_RECORD = 512;
// Positions of a wave of the index, and the words of its room: the best 2,048 scores, the wave's own, and the places of the
// best where they are not the row's picks yet.
constant uint NANO_WAVE = 8192;
constant uint NANO_ROOM = 12288;
// How the best positions of a row are taken: a wave merged into those of the waves before, every whole wave's beside one
// another, five of those lists into one, or the last wave and the lists that are left, five at most, into the row's picks.
constant uint nano_picking [[function_constant(5)]];
constant bool nano_each = nano_picking == 1;
constant bool nano_lists = nano_picking == 2;
constant bool nano_last = nano_picking == 3;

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

// ---- the residual streams ---------------------------------------------------------------

// Field for field the words NanoTurns::advance lays out.
struct NanoAdvance {
    float mix[9];
    float gain[3];
    float reads[6];
    // of the write, then of each read
    uint sites[3];
    // where a read's codes and their scales begin in its slot
    uint codes;
    uint sizes;
};

// A row's three streams advanced by its update, or by the sum of two, and the rows the next operations read from them:
// the streams mixed, normalized and gained. A write rounds every product and every sum apart, as the exact pass's does.
// The energy of a row: a sum of its own takes the squares 512 channels apart, in one fma each; the four channels of a lane are
// added in pairs, the lanes of a SIMD group by the butterfly, the four groups in order.
// 768 threads a row, four channels each: nothing runs beside this step, and 128 threads with six turns each keep a decode
// round waiting twice as long. The first 128 add the squares.
kernel void nano_advance_rows(device packed_float4 *streams [[buffer(0)]],
                              device atomic_uint *status [[buffer(1)]],
                              constant NanoAdvance &args [[buffer(2)]],
                              device const packed_float4 *gain [[buffer(3)]],
                              device uchar *out [[buffer(4)]],
                              device const packed_float4 *update [[buffer(5), function_constant(nano_updated)]],
                              device const packed_float4 *other [[buffer(6), function_constant(nano_updated)]],
                              device const packed_float4 *second_gain [[buffer(7), function_constant(nano_second)]],
                              device uchar *second [[buffer(8), function_constant(nano_second)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 mixed[2][768];
    threadgroup float parts[2][4];
    device packed_float4 *own = streams + 2304 * row + tid;
    const uint at = 768 * row + tid;
    float4 now[3] = {float4(own[0]), float4(own[768]), float4(own[1536])};
    if (nano_updated) {
        float4 by = float4(update[at]);
        if (nano_updates > 1) by = by + float4(other[at]);
        float4 next[3];
        bool written = true;
        NANO_EVERY for (uint o = 0; o < 3; ++o) {
            float4 sum = args.mix[3 * o] * now[0];
            sum = sum + args.mix[3 * o + 1] * now[1];
            sum = sum + args.mix[3 * o + 2] * now[2];
            next[o] = sum + args.gain[o] * by;
            own[768 * o] = packed_float4(next[o]);
            written = written && all(isfinite(next[o]));
        }
        NANO_EVERY for (uint o = 0; o < 3; ++o) now[o] = next[o];
        if (!written) nano_report(status + row, args.sites[0]);
    }
    float4 values[2];
    NANO_EVERY for (uint r = 0; r < 2; ++r) {
        if (r >= nano_reads) continue;
        float4 sum = args.reads[3 * r] * now[0];
        sum = sum + args.reads[3 * r + 1] * now[1];
        sum = sum + args.reads[3 * r + 2] * now[2];
        values[r] = sum;
        mixed[r][tid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part < 4) {
        NANO_EVERY for (uint r = 0; r < 2; ++r) {
            if (r >= nano_reads) continue;
            float4 four = 0.0f;
            NANO_EVERY for (uint i = 0; i < 6; ++i) {
                const float4 value = mixed[r][tid + 128 * i];
                four = fma(value, value, four);
            }
            const float sum = nano_total((four.x + four.y) + (four.z + four.w));
            if (lane == 0) parts[r][part] = sum;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NANO_EVERY for (uint r = 0; r < 2; ++r) {
        if (r >= nano_reads) continue;
        const float energy = ((parts[r][0] + parts[r][1]) + parts[r][2]) + parts[r][3];
        // an energy that overflowed would scale the row to zero and hide itself
        const float scale = isfinite(energy) ? 1.0f / precise::sqrt(energy / 3072.0f + 1e-5f) : NAN;
        const float4 value = values[r] * scale * float4(r == 0 ? gain[tid] : second_gain[tid]);
        device uchar *to = r == 0 ? out : second;
        bool finite;
        if (nano_exact) {
            ((device packed_float4 *)to)[at] = packed_float4(value);
            finite = all(isfinite(value));
        } else {
            const half4 rounded = half4(value);
            ((device half4 *)to)[at] = rounded;
            finite = all(isfinite(rounded));
        }
        if (!finite) nano_report(status + row, args.sites[1 + r]);
        if ((nano_codings >> r & 1) == 0) continue;
        const uint near = quad_max(nano_greatest(nano_magnitudes(value)));
        const NanoCodedBlock coded = nano_coded_block(max(near, simd_shuffle_xor(near, 4)));
        if (tid % 8 == 0) ((device float *)(to + args.sizes))[96 * row + tid / 8] = coded.scale;
        const float4 codes = nano_coded_four(value, coded.back);
        if ((nano_codings & 4) != 0) {
            ((device short4 *)(to + args.codes))[at] = short4(codes);
        } else {
            nano_halve((device char4 *)(to + args.codes) + 768 * nano_upper(row) + tid, codes, 96);
        }
    }
}

// ---- the experts ------------------------------------------------------------------------

struct NanoRoute {
    float bias[512];
    float scale;
    uint site;
};

// Each row's ten best experts by sigmoid(score) + bias, the lower expert first among equals, and their weights: a
// pick's sigmoid times the scale over the ten's sum, added in pick order. One SIMD group a row, sixteen experts a lane, which
// answers whether every score was a number.
static inline bool nano_routed(device const float *scores, constant NanoRoute &args, uint row, uint lane, thread uint *picked,
                               thread float *weights) {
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
        weights[pick] = simd_max(mine ? probability[own / 32] : -INFINITY);
        if (mine) corrected[own / 32] = -INFINITY;
        picked[pick] = own;
        mass += weights[pick];
    }
    mass = max(mass, 0x1p-14f);
    for (uint pick = 0; pick < NANO_PICKS; ++pick) weights[pick] = weights[pick] * args.scale / mass;
    return finite;
}

// For the exact products `order` is their list of tiles: the expert, one job, and its slot eight times.
kernel void nano_route_rows(device const float *scores [[buffer(0)]],
                            device uint *order [[buffer(1)]],
                            device float *weights [[buffer(2)]],
                            device atomic_uint *counts [[buffer(3), function_constant(nano_rounded)]],
                            device atomic_uint *status [[buffer(4)]],
                            constant NanoRoute &args [[buffer(5)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint picked[NANO_PICKS];
    float share[NANO_PICKS];
    const bool finite = nano_routed(scores, args, row, lane, picked, share);
    if (lane < NANO_PICKS) {
        const uint slot = NANO_PICKS * row + lane;
        weights[slot] = share[lane];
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
    if (!finite) nano_report(status + row, args.site);
}

struct NanoShare {
    // the threadgroups across a product of the up and of the down bank, by the height of its tiles, and across the codes
    // of the up bank's inputs
    uint across[12];
};

// **The routes of a decode pass of several rows, and the tiles its experts are answered in**: rows that name one expert share its
// tiles of up to eight jobs, so its matrix is read once for all of a tile's. A job heads a tile where a multiple of eight of its
// expert's come before it. The tiles lie in a list for each most of 1, 2, 3 and 8 jobs, `jobs` tiles apart and in job order, and the
// grids of either bank's dispatches count them. One threadgroup, a SIMD group a row and a pick a lane: a row names an expert once,
// so a pick's own jobs are found in each row's `places`, the pick of every expert plus one, and not among all jobs.
kernel void nano_route_shared(device const float *scores [[buffer(0)]],
                              device uint *tiles [[buffer(1)]],
                              device float *weights [[buffer(2)]],
                              device packed_uint3 *grids [[buffer(3)]],
                              device atomic_uint *status [[buffer(4)]],
                              constant NanoRoute &route [[buffer(5)]],
                              constant NanoShare &args [[buffer(6)]],
                              uint row [[simdgroup_index_in_threadgroup]],
                              uint rows [[simdgroups_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar4 places[NANO_STEP_JOBS / NANO_PICKS * NANO_EXPERTS / 4];
    threadgroup uint made[NANO_STEP_JOBS / NANO_PICKS][4];
    uint picked[NANO_PICKS];
    float share[NANO_PICKS];
    if (!nano_routed(scores, route, row, lane, picked, share)) nano_report(status + row, route.site);
    for (uint i = 0; i < 4; ++i) places[NANO_EXPERTS / 4 * row + 4 * lane + i] = 0;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const bool own = lane < NANO_PICKS;
    const uint expert = own ? picked[lane] : 0;
    if (own) {
        weights[NANO_PICKS * row + lane] = share[lane];
        ((threadgroup uchar *)places)[NANO_EXPERTS * row + expert] = uchar(lane + 1);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = 0;
    uint left = 0;
    uint slots[8];
    if (own) {
        for (uint i = 0; i < rows; ++i) {
            const uint place = ((threadgroup const uchar *)places)[NANO_EXPERTS * i + expert];
            if (place == 0) continue;
            if (i < row) {
                ++before;
                continue;
            }
            if (left < 8) slots[left] = NANO_PICKS * i + place - 1;
            ++left;
        }
    }
    const uint height = !own || before % 8 != 0 ? 4 : min(left, 4u) - 1;
    uint4 heads;
    uint4 ahead;
    for (uint i = 0; i < 4; ++i) {
        ahead[i] = simd_prefix_exclusive_sum(uint(height == i));
        heads[i] = simd_sum(uint(height == i));
    }
    if (lane < 4) made[row][lane] = heads[lane];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (height < 4) {
        uint place = ahead[height];
        for (uint i = 0; i < row; ++i) place += made[i][height];
        device uint *tile = tiles + 10 * (NANO_PICKS * rows * height + place);
        const uint count = min(left, 8u);
        tile[0] = expert;
        tile[1] = count;
        // the slots past the count repeat the last
        for (uint i = 0; i < 8; ++i) tile[2 + i] = slots[min(i, count - 1)];
    }
    if (row == 0 && lane < 4) {
        uint listed = 0;
        for (uint i = 0; i < rows; ++i) listed += made[i][lane];
        for (uint bank = 0; bank < 3; ++bank) {
            grids[4 * bank + lane] = packed_uint3(args.across[4 * bank + lane], listed, 1);
        }
    }
}

// Field for field the record of nano_units.metal.
struct NanoTile {
    uint expert;
    uint first;
    uint count;
};

struct NanoStart {
    // the tiles a list holds, the threadgroups across a product of the up and of the down bank, and the list of the
    // tallest tiles
    uint listed;
    uint across[2];
    uint tallest;
};

// Where each expert's jobs begin, the tiles of 64, 32 and 16 jobs they are answered in, a list each, and for either bank the
// grids of the three dispatches that answer them. An expert's jobs fill tiles of the tallest list, and what is left past the
// last full one is one tile of the least height that holds it. One SIMD group, an expert a lane, sixteen times.
kernel void nano_start_jobs(device const uint *counts [[buffer(0)]],
                            device uint *starts [[buffer(1)]],
                            device NanoTile *tiles [[buffer(2)]],
                            device packed_uint3 *grids [[buffer(3)]],
                            constant NanoStart &args [[buffer(4)]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint at = 0;
    uint made[3] = {0, 0, 0};
    for (uint expert = lane; expert < NANO_EXPERTS; expert += 32) {
        const uint jobs = counts[expert];
        const uint first = at + simd_prefix_exclusive_sum(jobs);
        at += simd_sum(jobs);
        starts[expert] = first;
        const uint full = 64 >> args.tallest;
        const uint rest = jobs % full;
        const uint last = rest > 32 ? 0 : rest > 16 ? 1 : 2;
        for (uint height = args.tallest; height < 3; ++height) {
            const uint count = (height == args.tallest ? jobs / full : 0) + uint(rest > 0 && height == last);
            device NanoTile *own = tiles + height * args.listed + made[height] + simd_prefix_exclusive_sum(count);
            made[height] += simd_sum(count);
            for (uint i = 0; i < count; ++i) {
                const uint begins = height == args.tallest ? full * i : jobs - rest;
                own[i].expert = expert;
                own[i].first = first + begins;
                own[i].count = min(full, jobs - begins);
            }
        }
    }
    if (lane == 0) {
        for (uint i = 0; i < 6; ++i) grids[i] = packed_uint3(args.across[i / 3], made[i % 3], 1);
    }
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
        inputs[NANO_LATENT * at + (nano_crossed ? nano_nibble(i) : i)] = value;
        finite = finite && isfinite(value);
    }
    if (!finite) nano_report(status + job / NANO_PICKS, site);
}

// Each row's ten answers summed in its pick order by their weights, normalized and gained, in FP16 for the expansion
// behind it. An answer lies where its job was laid, a decode row's in its own slot. The energy as in nano_advance_rows,
// over 64 threads and two SIMD groups.
kernel void nano_merge_rows(device const float *reduced [[buffer(0)]],
                            device const float *weights [[buffer(1)]],
                            device const packed_float4 *gain [[buffer(2)]],
                            device uchar *merged [[buffer(3)]],
                            device atomic_uint *status [[buffer(4)]],
                            constant uint &site [[buffer(5)]],
                            device const uint *places [[buffer(6), function_constant(nano_rounded)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float parts[2];
    float4 sums[3] = {float4(0.0f), float4(0.0f), float4(0.0f)};
    NANO_EVERY for (uint j = 0; j < NANO_PICKS; ++j) {
        const uint job = NANO_PICKS * row + j;
        const uint place = nano_exact ? job : places[job];
        device const packed_float4 *answer = (device const packed_float4 *)(reduced + NANO_LATENT * place) + tid;
        const float weight = weights[job];
        NANO_EVERY for (uint i = 0; i < 3; ++i) sums[i] = sums[i] + float4(answer[64 * i]) * weight;
    }
    float4 squares = float4(0.0f);
    NANO_EVERY for (uint i = 0; i < 3; ++i) squares = fma(sums[i], sums[i], squares);
    const float sum = nano_total((squares.x + squares.y) + (squares.z + squares.w));
    if (lane == 0) parts[part] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float scale = 1.0f / precise::sqrt((parts[0] + parts[1]) / 768.0f + 1e-5f);
    // an energy that overflowed scales the row to zero: refuse it here
    bool finite = isfinite(scale) && scale > 0.0f;
    NANO_EVERY for (uint i = 0; i < 3; ++i) {
        const uint at = tid + 64 * i;
        const float4 value = sums[i] * scale * float4(gain[at]);
        if (nano_exact) {
            ((device packed_float4 *)merged)[NANO_LATENT / 4 * row + at] = packed_float4(value);
            finite = finite && all(isfinite(value));
        } else {
            const half4 rounded = half4(value);
            ((device half4 *)merged)[NANO_LATENT / 4 * row + at] = rounded;
            finite = finite && all(isfinite(rounded));
        }
    }
    if (!finite) nano_report(status + row, site);
}

// ---- the sparse blocks --------------------------------------------------------------------

// The gain and the bias of the norm in front of a row's index codes.
struct NanoIndexNorm {
    float gain[128];
    float bias[128];
};

struct NanoCache {
    // the first row's position in its extent, and where the block's planes begin there
    uint position;
    uint plane;
    uint index;
    uint site;
};

// Each row's key, value and normalized index codes, behind the positions its extent holds. A row of the prediction head whose
// place is past the extent joins none. One SIMD group a row.
kernel void nano_cache_rows(device const float *keys [[buffer(0)]],
                            device const float *values [[buffer(1)]],
                            device const float *raw [[buffer(2)]],
                            device uchar *extent [[buffer(3)]],
                            device atomic_uint *status [[buffer(4)]],
                            constant NanoIndexNorm &norm [[buffer(5)]],
                            constant NanoCache &args [[buffer(6)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (args.position >= NANO_LIMIT) return;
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
        const float value = own[i] / root * norm.gain[at] + norm.bias[at];
        index[at] = nano_code(value);
        finite = finite && isfinite(value);
    }
    if (!finite) nano_report(status + row, args.site);
}

// Sixteen loads of a lane under way at once: a lane that waits for each took 23 us a row where this takes 13.
#define NANO_LOADS _Pragma("clang loop unroll_count(16)")

// The same norm over the 3,072 channels of a row, for the index's query: of FP16 rows and in FP16, or a decode row's in
// FP32.
kernel void nano_norm_rows(device const uchar *rows [[buffer(0)]],
                           device const float *gain [[buffer(1)]],
                           device const float *bias [[buffer(2)]],
                           device uchar *normed [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    float own[96];
    float sum = 0.0f;
    NANO_LOADS
    for (uint i = 0; i < 96; ++i) {
        const uint at = 3072 * row + 32 * i + lane;
        own[i] = nano_exact ? ((device const float *)rows)[at] : float(((device const half *)rows)[at]);
        sum += own[i];
    }
    const float mean = nano_total(sum) / 3072.0f;
    float spread = 0.0f;
    NANO_LOADS
    for (uint i = 0; i < 96; ++i) {
        const float apart = own[i] - mean;
        spread = fma(apart, apart, spread);
    }
    const float root = precise::sqrt(nano_total(spread) / 3072.0f + 1e-6f);
    NANO_LOADS
    for (uint i = 0; i < 96; ++i) {
        const uint at = 32 * i + lane;
        const float value = (own[i] - mean) / root * gain[at] + bias[at];
        if (nano_exact) {
            ((device float *)normed)[3072 * row + at] = value;
        } else {
            ((device half *)normed)[3072 * row + at] = half(value);
        }
    }
}

struct NanoScore {
    // the first row's position and the rows; the first position scored and how many; the column its score lies in, and the
    // words from a row's first column to the next row's
    uint base;
    uint rows;
    uint start;
    uint count;
    uint at;
    uint next;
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
        scores[args.next * (row + r) + args.at + position] = seen ? score : -INFINITY;
    }
}

struct NanoPick {
    uint base;
    // the wave's first position and its positions, and whether a wave went before
    uint start;
    uint count;
    uint kept;
    uint site;
    // the words from a row's room to the next row's, those before the last wave's, the waves from one list to the next that
    // is merged with it, and the whole waves
    uint next;
    uint behind;
    uint apart;
    uint whole;
};

// A row's best 2,048 positions of those kept from the waves before and of this wave, in position order, the earlier
// first among equals, and their scores for the wave behind. One group of 256 threads a row, or a row and a wave, or a row
// and five lists, which are in the order of their positions as the scores of a wave are; the last wave lies behind them. A score of the wave that is
// not above the least one kept cannot enter, and deep in a context few are; of the others and the kept ones eight bits
// of the least score that enters are fixed a round, by counting. No thread walks what all the others
// hold: the digits and the places are summed over the SIMD groups (evidence/TF-P02-142/index-in-fewer-cycles-20261228.md).
kernel void nano_pick_rows(device float *scores [[buffer(0)]],
                           device uint *picked [[buffer(1)]],
                           device atomic_uint *status [[buffer(2)]],
                           constant NanoPick &args [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint bins[256];
    // those above the least score that enters and those equal to it in each SIMD group, of the kept scores and of the wave
    threadgroup uint2 before[2][8];
    threadgroup uint parts[8];
    threadgroup uint least;
    threadgroup uint missing;
    threadgroup uint places[NANO_LIMIT];
    threadgroup float held[NANO_LIMIT];
    const uint row = group.y;
    // the room of the wave or of the first of the lists, and the lists merged into that one
    const uint first = nano_each ? group.x : nano_lists ? 5 * args.apart * group.x : 0;
    const uint lists = nano_lists || nano_last ? min(4u, (args.whole - 1 - first) / args.apart) : 0;
    if (nano_lists && lists == 0) return;
    device float *own = scores + args.next * row + NANO_ROOM * first;
    device uint *begun = nano_picking == 0 ? picked + NANO_LIMIT * row : (device uint *)own + NANO_LIMIT + NANO_WAVE;
    device uint *list = nano_last ? picked + NANO_LIMIT * row : begun;
    // larger scores have larger keys
    const auto key_of = [](float score) {
        const uint bits = as_type<uint>(score);
        return (bits >> 31) != 0 ? ~bits : bits | 0x80000000u;
    };
    // the kept scores, eight a thread
    const bool later = nano_lists || nano_last || (!nano_each && args.kept != 0);
    float kept[8];
    uint low = 0xffffffff;
    NANO_EVERY for (uint i = 0; i < 8; ++i) {
        kept[i] = later ? own[8 * tid + i] : 0.0f;
        low = min(low, key_of(kept[i]));
    }
    low = simd_min(low);
    if (lane == 0) parts[part] = low;
    if (tid == 0) {
        least = 0;
        missing = NANO_LIMIT;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    low = 0xffffffff;
    NANO_EVERY for (uint i = 0; i < 8; ++i) low = min(low, parts[i]);
    // the lists' and the wave's up to the row's own position, at most 32 a thread, or 64 of both, and a bit for each that may enter
    const uint seen = args.base + row + 1;
    const uint start = args.start + NANO_WAVE * first;
    const uint listed = lists * NANO_LIMIT;
    const uint count = listed + (nano_lists ? 0 : min(args.count, seen - min(seen, start)));
    const uint each = (count + 255) / 256;
    const uint from = min(count, tid * each);
    const uint turn = min(count, from + each) - from;
    device const float *wave = own + (nano_last ? args.behind : 0) + NANO_LIMIT;
    const auto of_list = [&](uint i) { return nano_lists || (nano_last && from + i < listed); };
    const auto place_of = [&](uint i) {
        return NANO_ROOM * args.apart * (1 + (from + i) / NANO_LIMIT) + (from + i) % NANO_LIMIT;
    };
    const auto score_of = [&](uint i) { return of_list(i) ? own[place_of(i)] : wave[from + i - listed]; };
    uint above[2] = {0, 0};
    bool finite = true;
    for (uint i = 0; i < turn; ++i) {
        const float score = score_of(i);
        finite = finite && isfinite(score);
        above[i / 32] |= uint(!later || key_of(score) > low) << (i % 32);
    }
    const auto every = [&](thread const auto &each) {
        for (uint half_ = 0; half_ < (nano_last ? 2u : 1u); ++half_) {
            for (uint left = above[half_]; left != 0; left &= left - 1) each(32 * half_ + ctz(left));
        }
    };
    if (!finite) nano_report(status + row, args.site);
    const uint some = simd_or(above[0] | above[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) parts[part] = some;
    atomic_store_explicit(&bins[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint any = 0;
    NANO_EVERY for (uint i = 0; i < 8; ++i) any |= parts[i];
    if (any == 0) {
        for (uint i = tid; nano_last && i < NANO_LIMIT; i += 256) list[i] = begun[i];
        return;
    }
    for (uint shift = 32; shift != 0;) {
        shift -= 8;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint known = least;
        const auto counted = [&](float score) {
            const uint key = key_of(score);
            if (shift == 24 || (key >> (shift + 8)) == known) {
                atomic_fetch_add_explicit(&bins[(key >> shift) & 255], 1, memory_order_relaxed);
            }
        };
        if (later) {
            NANO_EVERY for (uint i = 0; i < 8; ++i) counted(kept[i]);
        }
        every([&](uint i) { counted(score_of(i)); });
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint left = missing;
        // the largest digit first: the one at which the scores suffice, or the last
        const uint here = atomic_load_explicit(&bins[255 - tid], memory_order_relaxed);
        uint over = simd_prefix_exclusive_sum(here);
        if (lane == 31) parts[part] = over + here;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NANO_EVERY for (uint i = 0; i < 8; ++i) over += i < part ? parts[i] : 0;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (over < left && (over + here >= left || tid == 255)) {
            missing = left - over;
            least = (known << 8) | (255 - tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        atomic_store_explicit(&bins[tid], 0, memory_order_relaxed);
    }
    const uint last = least;
    const uint wanted = missing;
    const auto ranked = [&](float score) {
        const uint key = key_of(score);
        return uint2(key > last, key == last);
    };
    uint2 old = 0;
    uint2 fresh = 0;
    if (later) {
        NANO_EVERY for (uint i = 0; i < 8; ++i) old += ranked(kept[i]);
    }
    every([&](uint i) { fresh += ranked(score_of(i)); });
    uint2 of_old = simd_prefix_exclusive_sum(old);
    uint2 of_fresh = simd_prefix_exclusive_sum(fresh);
    if (lane == 31) {
        before[0][part] = of_old + old;
        before[1][part] = of_fresh + fresh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NANO_EVERY for (uint i = 0; i < 8; ++i) {
        of_old += i < part ? before[0][i] : uint2(0);
        of_fresh += before[0][i] + (i < part ? before[1][i] : uint2(0));
    }
    const auto enters = [&](thread uint2 &at, float score, uint position) {
        const uint2 rank = ranked(score);
        const uint place = at.x + min(at.y, wanted);
        if (place < NANO_LIMIT && (rank.x != 0 || (rank.y != 0 && at.y < wanted))) {
            places[place] = position;
            held[place] = score;
        }
        at += rank;
    };
    uint2 at = of_old;
    if (later) {
        NANO_EVERY for (uint i = 0; i < 8; ++i) enters(at, kept[i], begun[8 * tid + i]);
    }
    at = of_fresh;
    every([&](uint i) {
        const uint position = of_list(i) ? ((device const uint *)own)[NANO_LIMIT + NANO_WAVE + place_of(i)] : start + from + i - listed;
        enters(at, score_of(i), position);
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < NANO_LIMIT; i += 256) {
        list[i] = places[i];
        own[i] = held[i];
    }
}

// The extents of the seat, by address: as many as the longest window has.
struct NanoPlaces {
    device const uchar *at[NANO_PLACES];
};

struct NanoAttend {
    uint base;
    uint plane;
    uint site;
};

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
    if (!all(isfinite(value))) nano_report(status + row, args.site);
}
