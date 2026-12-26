// =============================================================================
// File: picks.metal
// Description: The picks of a pass's rows of logits on the Apple GPU: the tokens no pick answers taken out, the greedy pick,
//              the soft-cap of a sampled row and its draw, and the sixteen best words of a drafter's row.
// Example: compiled at run time by MetalDevice::compile(PICK_SOURCE), and in front of kernels.metal
// =============================================================================
// Every kernel assumes 32-lane SIMD groups; the host refuses a pipeline of another width.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------------------------
// pick_rows_f32: the greedy pick of each named row (`GreedyPickRepr::of_row`, the one definition
// of the rule), one threadgroup of PICK_THREADS threads a picked row whatever the number of rows.
// The row is `indices[pick]` of `values` (rows `width` wide); the record of pick `pick` is
// `records[pick * record_words ..]`: the token, the count of elements above negative infinity, the
// bits of the picked element and a zero word (`record_words` 4), or the token alone (1).
//
// The elements are compared as integers (the sign-magnitude order of the bits, both zeros one
// key), so a comparison never rounds and never flushes a subnormal: a NaN is skipped, -0 and +0
// are equal, and among equal keys the lowest index wins. Each thread walks its strided elements in
// ascending order and keeps the first whose key is strictly larger than what it holds; the
// threads are then merged by (key, lowest index), a total order, so the winner, its index and its
// bits (the first element equal to the maximum) do not depend on the merge order. The count is an
// integer sum. A row of nothing but NaN answers PICK_NONE, no candidate and negative infinity.
// ---------------------------------------------------------------------------------------------

constant uint PICK_THREADS = 1024;
constant uint PICK_NONE = 0xffffffffu;
constant uint PICK_NEGATIVE_INFINITY = 0xff800000u;

struct PickParams {
    uint picks;
    uint width;
    uint record_words;
};

inline int pick_rows_key(uint bits) {
    const uint magnitude = bits & 0x7fffffffu;
    return (bits >> 31) != 0u ? -int(magnitude) : int(magnitude);
}

// Whether (key, at) ranks above (best_key, best_at): an element before none, the larger key, then
// the lower index.
inline bool pick_rows_beats(int key, uint at, int best_key, uint best_at) {
    return at != PICK_NONE && (best_at == PICK_NONE || key > best_key || (key == best_key && at < best_at));
}

kernel void pick_rows_f32(device const uint *values [[buffer(0)]],
                          device const uint *indices [[buffer(1)]],
                          device uint *records [[buffer(2)]],
                          constant PickParams &params [[buffer(3)]],
                          uint pick [[threadgroup_position_in_grid]],
                          uint local [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup int staged_keys[PICK_THREADS / 32];
    threadgroup uint staged_bits[PICK_THREADS / 32];
    threadgroup uint staged_at[PICK_THREADS / 32];
    threadgroup uint staged_above[PICK_THREADS / 32];
    if (pick >= params.picks) {
        return;
    }
    const uint width = params.width;
    device const uint *row = values + ulong(indices[pick]) * width;
    int key = 0;
    uint bits = PICK_NEGATIVE_INFINITY;
    uint at = PICK_NONE;
    uint above = 0;
    for (uint i = local; i < width; i += PICK_THREADS) {
        const uint element = row[i];
        if ((element & 0x7fffffffu) > 0x7f800000u) {
            continue;
        }
        above += element != PICK_NEGATIVE_INFINITY ? 1u : 0u;
        const int element_key = pick_rows_key(element);
        if (at == PICK_NONE || element_key > key) {
            key = element_key;
            bits = element;
            at = i;
        }
    }
    for (uint offset = 16; offset > 0; offset >>= 1) {
        const int other_key = simd_shuffle_xor(key, offset);
        const uint other_bits = simd_shuffle_xor(bits, offset);
        const uint other_at = simd_shuffle_xor(at, offset);
        if (pick_rows_beats(other_key, other_at, key, at)) {
            key = other_key;
            bits = other_bits;
            at = other_at;
        }
    }
    above = simd_sum(above);
    if (lane == 0) {
        staged_keys[simd_group] = key;
        staged_bits[simd_group] = bits;
        staged_at[simd_group] = at;
        staged_above[simd_group] = above;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group != 0) {
        return;
    }
    key = staged_keys[lane];
    bits = staged_bits[lane];
    at = staged_at[lane];
    above = simd_sum(staged_above[lane]);
    for (uint offset = 16; offset > 0; offset >>= 1) {
        const int other_key = simd_shuffle_xor(key, offset);
        const uint other_bits = simd_shuffle_xor(bits, offset);
        const uint other_at = simd_shuffle_xor(at, offset);
        if (pick_rows_beats(other_key, other_at, key, at)) {
            key = other_key;
            bits = other_bits;
            at = other_at;
        }
    }
    if (lane == 0) {
        device uint *record = records + ulong(pick) * params.record_words;
        record[0] = at;
        if (params.record_words == 4) {
            record[1] = above;
            record[2] = bits;
            record[3] = 0u;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// sample_rows_f32: the sampled pick of each named row (`SampledPickRepr::of_row`, the one
// definition of the draw, ABI 45 group 42), one threadgroup of SAMPLE_THREADS threads a picked row
// whatever the number of rows. The row is `indices[pick]` of `values` (rows `width` wide) under
// `params[pick]`; the record of pick `pick` is the four words at `records[(record_base + pick) * 4]`:
// the token, the count of weights above zero, the draw that was kept (SAMPLE_ROUNDS + 1: the peak)
// and a zero word. A lane (thread t < 256) walks elements t, t + 256, ... which is the definition's draw order
// (element i is drawn in the order of (i mod 256, i div 256)); the sums run on all SAMPLE_THREADS threads.
//
// Every step is a correctly rounded IEEE operation or an integer one (the math mode is safe, the
// polynomial is explicit fused multiply-adds, and the scale and the nucleus mass arrive already
// computed by the host's own division and rounding), so the sums are integers and the card and
// the host agree bit for bit whatever the order the threads add in.
// ---------------------------------------------------------------------------------------------

constant uint SAMPLE_THREADS = 1024;
// The definition's draw lanes (`SAMPLED_DRAW_LANES`): element i belongs to lane i mod 256. A thread of the
// threadgroup adds elements t, t + 1024, ...; the lane's weight is the sum of its four threads' (t, t + 256, ...).
constant uint SAMPLE_LANES = 256;
constant uint SAMPLE_ROUNDS = 32;

struct SampleParams {
    float scale;
    uint mass;
    uint top_k;
    uint reserved;
    ulong seed;
    ulong position;
};

// `list` holds the row index of pick `p` at word `index_base + p` and, from byte `params_offset`
// on, the SampleParams record of pick `p` at record `p` (one buffer, so a pass carries the picks'
// list, their parameters and their records in the three buffers the greedy pick already has).
struct SampleLaunch {
    uint picks;
    uint width;
    uint record_base;
    uint index_base;
    uint params_offset;
};

inline ulong sample_split_mix(ulong value) {
    ulong z = value ^ (value >> 30);
    z *= 0xbf58476d1ce4e5b9ul;
    z ^= z >> 27;
    z *= 0x94d049bb133111ebul;
    return z ^ (z >> 31);
}

inline ulong sample_counter_draw(ulong seed, ulong stream, ulong counter) {
    const ulong stepped = seed + stream + 0x9e3779b97f4a7c15ul * counter;
    return sample_split_mix(sample_split_mix(stepped) ^ stream);
}

inline uint sample_weight(float value, float peak, float scale) {
    const float z = (value - peak) * scale;
    if (isnan(z) || z < -31.0f) {
        return 0u;
    }
    const float n = floor(z);
    const float f = z - n;
    const float q = fma(fma(fma(fma(fma(as_type<float>(0x3af4ba64u), f, as_type<float>(0x3c13bcbcu)), f,
                                    as_type<float>(0x3d648e33u)), f, as_type<float>(0x3e75edb4u)), f,
                            as_type<float>(0x3f31725du)), f, 1.0f);
    const float power = as_type<float>(uint(127 + 31 + int(n)) << 23);
    const float weight = q * power;
    return weight >= 4294967296.0f ? 0xffffffffu : uint(weight);
}

// Whether (x, i) is ranked before (y, j): the larger value, then the lower index. The values are
// compared as integer keys (the sign-magnitude order of the bits, both zeros one key), so a
// comparison never flushes a subnormal.
inline bool sample_before(float x, uint i, float y, uint j) {
    const int key_x = pick_rows_key(as_type<uint>(x));
    const int key_y = pick_rows_key(as_type<uint>(y));
    return key_x > key_y || (key_x == key_y && i < j);
}

inline void sample_reduce(threadgroup ulong *sums, threadgroup ulong *counts, uint local) {
    for (uint step = SAMPLE_THREADS / 2; step > 0; step >>= 1) {
        if (local < step) {
            sums[local] += sums[local + step];
            counts[local] += counts[local + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void sample_rows_f32(device const float *values [[buffer(0)]],
                            device const uint *list [[buffer(1)]],
                            device uint *records [[buffer(2)]],
                            constant SampleLaunch &launch [[buffer(3)]],
                            uint pick [[threadgroup_position_in_grid]],
                            uint local [[thread_index_in_threadgroup]]) {
    threadgroup ulong sums[SAMPLE_THREADS];
    threadgroup ulong counts[SAMPLE_THREADS];
    threadgroup int staged_key[SAMPLE_THREADS];
    threadgroup uint staged_at[SAMPLE_THREADS];
    threadgroup atomic_uint bad;
    threadgroup uint shared_owner;
    threadgroup ulong shared_offset;
    threadgroup uint shared_drawn;
    if (pick >= launch.picks) {
        return;
    }
    const uint width = launch.width;
    device const float *row = values + ulong(list[launch.index_base + pick]) * width;
    const SampleParams params = ((device const SampleParams *)((device const uchar *)list + launch.params_offset))[pick];
    device uint *record = records + ulong(launch.record_base + pick) * 4;

    // The peak (the first element at the largest value, negative infinity never) and whether the
    // row holds a NaN or a positive infinity.
    if (local == 0) {
        atomic_store_explicit(&bad, 0u, memory_order_relaxed);
    }
    int key = 0;
    uint at = PICK_NONE;
    for (uint i = local; i < width; i += SAMPLE_THREADS) {
        const uint element = as_type<uint>(row[i]);
        if ((element & 0x7fffffffu) > 0x7f800000u || element == 0x7f800000u) {
            atomic_store_explicit(&bad, 1u, memory_order_relaxed);
            continue;
        }
        if (element == PICK_NEGATIVE_INFINITY) {
            continue;
        }
        const int element_key = pick_rows_key(element);
        if (at == PICK_NONE || element_key > key) {
            key = element_key;
            at = i;
        }
    }
    staged_key[local] = key;
    staged_at[local] = at;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = SAMPLE_THREADS / 2; step > 0; step >>= 1) {
        if (local < step && pick_rows_beats(staged_key[local + step], staged_at[local + step], staged_key[local], staged_at[local])) {
            staged_key[local] = staged_key[local + step];
            staged_at[local] = staged_at[local + step];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint first = staged_at[0];
    const bool none = atomic_load_explicit(&bad, memory_order_relaxed) != 0u || first == PICK_NONE;
    if (none) {
        if (local == 0) {
            record[0] = PICK_NONE;
            record[1] = 0u;
            record[2] = 0u;
            record[3] = 0u;
        }
        return;
    }
    const float peak = row[first];
    const float scale = params.scale;

    // Every weight: the total, the count of weights above zero, and this thread's own sum.
    ulong mine = 0;
    ulong above = 0;
    for (uint i = local; i < width; i += SAMPLE_THREADS) {
        const uint weight = sample_weight(row[i], peak, scale);
        mine += weight;
        above += weight > 0u ? 1u : 0u;
    }
    sums[local] = mine;
    counts[local] = above;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sample_reduce(sums, counts, local);
    const ulong total = sums[0];
    const uint candidates = uint(counts[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sums[local] = mine;
    const ulong target = (total >> 24) * ulong(params.mass)
        + (((total & 0xfffffful) * ulong(params.mass) + 0xfffffful) >> 24);

    bool has_refused = false;
    uint refused = 0u;
    float refused_value = 0.0f;
    ulong eligible_weight = total;
    for (uint round = 0; round < SAMPLE_ROUNDS; ++round) {
        if (eligible_weight == 0) {
            break;
        }
        ulong eligible = mine;
        if (has_refused) {
            eligible = 0;
            for (uint i = local; i < width; i += SAMPLE_THREADS) {
                const float x = row[i];
                if (sample_before(x, i, refused_value, refused)) {
                    eligible += sample_weight(x, peak, scale);
                }
            }
        }
        sums[local] = eligible;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (local == 0) {
            const ulong bits = sample_counter_draw(params.seed, ulong(round), params.position);
            const ulong point = mulhi(bits, eligible_weight);
            ulong running = 0;
            uint owner = PICK_NONE;
            ulong offset = 0;
            for (uint lane = 0; lane < SAMPLE_LANES; ++lane) {
                const ulong share = sums[lane] + sums[lane + SAMPLE_LANES] + sums[lane + 2 * SAMPLE_LANES]
                    + sums[lane + 3 * SAMPLE_LANES];
                if (point < running + share) {
                    owner = lane;
                    offset = point - running;
                    break;
                }
                running += share;
            }
            shared_owner = owner;
            shared_offset = offset;
            shared_drawn = PICK_NONE;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (shared_owner == PICK_NONE) {
            break;
        }
        if (local == shared_owner) {
            ulong running = 0;
            for (uint i = local; i < width; i += SAMPLE_LANES) {
                const float x = row[i];
                if (!has_refused || sample_before(x, i, refused_value, refused)) {
                    running += sample_weight(x, peak, scale);
                    if (running > shared_offset) {
                        shared_drawn = i;
                        break;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint drawn = shared_drawn;
        if (drawn == PICK_NONE) {
            break;
        }
        const float drawn_value = row[drawn];
        ulong before = 0;
        ulong count = 0;
        for (uint i = local; i < width; i += SAMPLE_THREADS) {
            const float x = row[i];
            if (sample_before(x, i, drawn_value, drawn)) {
                before += sample_weight(x, peak, scale);
                count += 1;
            }
        }
        sums[local] = before;
        counts[local] = count;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sample_reduce(sums, counts, local);
        const ulong before_total = sums[0];
        const uint before_count = uint(counts[0]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (before_total < target && (params.top_k == 0u || before_count < params.top_k)) {
            if (local == 0) {
                record[0] = drawn;
                record[1] = candidates;
                record[2] = round + 1;
                record[3] = 0u;
            }
            return;
        }
        has_refused = true;
        refused = drawn;
        refused_value = drawn_value;
        eligible_weight = before_total;
    }
    if (local == 0) {
        record[0] = first;
        record[1] = candidates;
        record[2] = SAMPLE_ROUNDS + 1;
        record[3] = 0u;
    }
}

// ---------------------------------------------------------------------------------------------
// soft_cap_rows_f32: a model's final logit soft-cap (`tenta-soft-cap` v2, ABI 71) on the sampled rows of a pass, in
// place, ahead of `sample_rows_f32`. Every step is one IEEE binary32 addition, subtraction, product or quotient rounded
// to nearest, never fused (each function turns contraction off), in the definition's order
// (`tenta_numerics::tenta_tanh_f32`, `tenta_soft_cap`), so each element is the host's bits. The constants are
// `tenta_numerics::TANH_F32_*` (`soft_cap_constants_are_the_definitions` holds them to the crate's).
// ---------------------------------------------------------------------------------------------

constant uint SOFT_CAP_TANH_SMALL = 0x39800000u;
constant uint SOFT_CAP_TANH_NEAR = 0x3f200000u;
constant uint SOFT_CAP_TANH_SATURATION = 0x41180000u;
constant uint SOFT_CAP_TANH_NEAR_COEFFICIENTS[6] = {0xbeaaaaabu, 0x3e088874u, 0xbd5d043cu,
                                                    0x3cb25297u, 0xbc08a8a2u, 0x3b160f69u};
constant uint SOFT_CAP_TANH_EXP_COEFFICIENTS[5] = {0x3f000000u, 0x3e2aaa6fu, 0x3d2aaaf5u, 0x3c09057eu, 0x3ab61bf5u};
constant uint SOFT_CAP_TANH_INV_LN2 = 0x3fb8aa3bu;
constant uint SOFT_CAP_TANH_LN2_HI = 0x3f317200u;
constant uint SOFT_CAP_TANH_LN2_LO = 0x35bfbe8eu;

inline float soft_cap_tanh(float t) {
#pragma METAL fp contract(off)
    if (isnan(t)) {
        return t;
    }
    const float a = as_type<float>(as_type<uint>(t) & 0x7fffffffu);
    float y;
    if (a < as_type<float>(SOFT_CAP_TANH_SMALL)) {
        y = a;
    } else if (a >= as_type<float>(SOFT_CAP_TANH_SATURATION)) {
        y = 1.0f;
    } else if (a < as_type<float>(SOFT_CAP_TANH_NEAR)) {
        const float z = a * a;
        float p = as_type<float>(SOFT_CAP_TANH_NEAR_COEFFICIENTS[5]);
        for (int i = 4; i >= 0; --i) {
            p = p * z;
            p = p + as_type<float>(SOFT_CAP_TANH_NEAR_COEFFICIENTS[i]);
        }
        const float w = a * z;
        y = a + w * p;
    } else {
        const float u = a + a;
        const float h = u * as_type<float>(SOFT_CAP_TANH_INV_LN2);
        const float k = (h + 12582912.0f) - 12582912.0f;
        const float r = (u - k * as_type<float>(SOFT_CAP_TANH_LN2_HI)) - k * as_type<float>(SOFT_CAP_TANH_LN2_LO);
        const float s = r * r;
        float q = as_type<float>(SOFT_CAP_TANH_EXP_COEFFICIENTS[4]);
        for (int i = 3; i >= 0; --i) {
            q = q * r;
            q = q + as_type<float>(SOFT_CAP_TANH_EXP_COEFFICIENTS[i]);
        }
        const float scale = as_type<float>(uint(127 + int(k)) << 23);
        const float e = (1.0f + (r + s * q)) * scale;
        y = 1.0f - 2.0f / (e + 1.0f);
    }
    return as_type<float>(as_type<uint>(y) | (as_type<uint>(t) & 0x80000000u));
}

// **IEEE binary32 rounding where the device flushes subnormals.** The GPU flushes a subnormal operand or result to zero,
// where the definition (and the host) rounds to the subnormal grid. A quotient or product whose operands are normal and
// whose rounded result is a normal number at least `2^-125` is the device's own correctly rounded one; any other is
// rounded here in integers: `soft_cap_round` gives the binary32 bits of `(m + sticky) * 2^e` (`sticky` a nonzero
// remainder below the last bit of `m`), to nearest, ties to even, subnormals and overflow included.
inline uint soft_cap_round(ulong m, int e, bool sticky, uint sign) {
    if (m == 0ul) {
        return sign;
    }
    const int top = 63 - int(clz(m));
    const int exponent = top + e;
    // the bits dropped: to 24 significant bits for a normal result, to the grid of 2^-149 below 2^-126
    const int drop = exponent >= -126 ? top - 23 : -149 - e;
    ulong kept;
    bool up;
    if (drop <= 0) {
        kept = m << uint(-drop);
        up = false;
    } else if (drop >= 64) {
        kept = 0ul;
        up = drop == 64 && (m > (1ul << 63) || (m == (1ul << 63) && sticky));
    } else {
        kept = m >> uint(drop);
        const ulong rest = m & ((1ul << uint(drop)) - 1ul);
        const ulong midpoint = 1ul << uint(drop - 1);
        up = rest > midpoint || (rest == midpoint && (sticky || (kept & 1ul) != 0ul));
    }
    if (up) {
        kept += 1ul;
    }
    if (exponent < -126) {
        // a subnormal result (or zero): the bits are the kept count of 2^-149, a carry into 2^23 the least normal
        return sign | uint(kept);
    }
    int biased = exponent + 127;
    if (kept >= (1ul << 24)) {
        kept >>= 1;
        biased += 1;
    }
    if (biased >= 255) {
        return sign | 0x7f800000u;
    }
    return sign | (uint(biased) << 23) | (uint(kept) & 0x007fffffu);
}

// The significand and exponent of a finite nonzero binary32 `v`: `v = ±m * 2^e`, `m` below 2^24.
inline void soft_cap_parts(uint bits, thread ulong &m, thread int &e) {
    const uint field = (bits >> 23) & 0xffu;
    const uint fraction = bits & 0x007fffffu;
    if (field == 0u) {
        m = ulong(fraction);
        e = -149;
    } else {
        m = ulong(fraction | 0x00800000u);
        e = int(field) - 150;
    }
}

inline bool soft_cap_normal(float v) {
    const uint field = (as_type<uint>(v) >> 23) & 0xffu;
    return field != 0u && field != 0xffu;
}

// `x / cap` rounded as IEEE binary32 (the cap is finite and above zero, `x` finite)
inline float soft_cap_quotient(float x, float cap) {
#pragma METAL fp contract(off)
    const float fast = x / cap;
    if (soft_cap_normal(x) && soft_cap_normal(cap) && (isinf(fast) || abs(fast) >= as_type<float>(0x01000000u))) {
        return fast;
    }
    const uint sign = (as_type<uint>(x) ^ as_type<uint>(cap)) & 0x80000000u;
    if ((as_type<uint>(x) & 0x7fffffffu) == 0u) {
        return as_type<float>(sign);
    }
    ulong mx, mc;
    int ex, ec;
    soft_cap_parts(as_type<uint>(x), mx, ex);
    soft_cap_parts(as_type<uint>(cap), mc, ec);
    // the dividend's leading bit at 2^23, then 40 more bits: a quotient of 39 or 40 bits and its remainder
    const int lead = 23 - (63 - int(clz(mx)));
    mx <<= uint(lead);
    ex -= lead;
    const ulong numerator = mx << 40;
    const ulong q = numerator / mc;
    const ulong remainder = numerator - q * mc;
    return as_type<float>(soft_cap_round(q, ex - ec - 40, remainder != 0ul, sign));
}

// `cap * y` rounded as IEEE binary32 (both finite)
inline float soft_cap_product(float cap, float y) {
#pragma METAL fp contract(off)
    const float fast = cap * y;
    if (soft_cap_normal(cap) && soft_cap_normal(y) && (isinf(fast) || abs(fast) >= as_type<float>(0x01000000u))) {
        return fast;
    }
    const uint sign = (as_type<uint>(cap) ^ as_type<uint>(y)) & 0x80000000u;
    if ((as_type<uint>(y) & 0x7fffffffu) == 0u || (as_type<uint>(cap) & 0x7fffffffu) == 0u) {
        return as_type<float>(sign);
    }
    ulong mc, my;
    int ec, ey;
    soft_cap_parts(as_type<uint>(cap), mc, ec);
    soft_cap_parts(as_type<uint>(y), my, ey);
    return as_type<float>(soft_cap_round(mc * my, ec + ey, false, sign));
}

inline float soft_cap_value(float x, float cap) {
#pragma METAL fp contract(off)
    // the cap's bits, not a comparison: the device would flush a subnormal cap to zero and skip it, where the
    // definition applies it (its quotient and product then take the integer path)
    if ((as_type<uint>(cap) & 0x7fffffffu) == 0u || !isfinite(x)) {
        return x;
    }
    return soft_cap_product(cap, soft_cap_tanh(soft_cap_quotient(x, cap)));
}

// `launch` is `sample_rows_f32`'s: pick `p` (`group.y`) caps the row `list[index_base + p]` by its record's word 3 (the
// cap's binary32 bits, zero none); a thread an element (`group.x * 256 + local`).
kernel void soft_cap_rows_f32(device float *values [[buffer(0)]],
                              device const uint *list [[buffer(1)]],
                              constant SampleLaunch &launch [[buffer(2)]],
                              uint2 at [[thread_position_in_grid]]) {
#pragma METAL fp contract(off)
    const uint pick = at.y;
    if (pick >= launch.picks || at.x >= launch.width) {
        return;
    }
    const SampleParams params = ((device const SampleParams *)((device const uchar *)list + launch.params_offset))[pick];
    const float cap = as_type<float>(params.reserved);
    if (as_type<uint>(cap) == 0u) {
        return;
    }
    device float *element = values + ulong(list[launch.index_base + pick]) * launch.width + at.x;
    *element = soft_cap_value(*element, cap);
}

// ---------------------------------------------------------------------------------------------
// dflash_mask_words_f32: the words a draft never proposes written out of the drafter head's logits (ADR-0016 amendment
// of 2026-12-16, NVIDIA's `dflash_mask_words_f32`): of `rows` rows of `vocabulary` logits, each of the `count` words of
// `words` set to negative infinity, so the row's greedy pick never takes it; a listed logit that holds no number stays
// NaN, so a row of nothing but NaN still names no token. A thread a word of a row.
// ---------------------------------------------------------------------------------------------
struct MaskWordsParams {
    uint count;
    uint vocabulary;
    uint rows;
};

kernel void dflash_mask_words_f32(device float *logits [[buffer(0)]],
                                  device const uint *words [[buffer(1)]],
                                  constant MaskWordsParams &params [[buffer(2)]],
                                  uint2 at [[thread_position_in_grid]]) {
    if (at.x < params.count && at.y < params.rows && words[at.x] < params.vocabulary) {
        device float *logit = logits + ulong(at.y) * params.vocabulary + words[at.x];
        if (!isnan(*logit)) {
            *logit = -INFINITY;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// top_candidates_f32: the sixteen largest logits of each slice of TOP_SLICE elements of each of `rows` rows (the DFlash 2
// selector's candidates, NVIDIA's `top_candidates_f32`; the slices are Splash's idea, one threadgroup alone reads a row
// from one core): the largest first, the lower index first among equals, a NaN and negative infinity never chosen; a slot
// nothing fills answers index 0 and negative infinity. `answers` holds, slice after slice of row after row, the sixteen
// indices and then their sixteen values; the host merges a row's slices. One threadgroup of PICK_THREADS threads a slice.
//
// Sixteen rounds over the order of `pick_rows_beats`, which is total, so no reduction order changes an answer: every
// thread offers the best element of its strided slice below the last word taken, and only the slice that word came from
// is read again, by its thread's whole SIMD group.
// ---------------------------------------------------------------------------------------------
constant uint TOP_CANDIDATES = 16;
constant uint TOP_SLICE = 32768;

struct TopCandidatesParams {
    uint rows;
    uint width;
};

// The best (key, index) of a SIMD group's lanes, on every lane.
inline void top_candidates_reduce(thread int &key, thread uint &at) {
    for (uint offset = 16; offset > 0; offset >>= 1) {
        const int other_key = simd_shuffle_xor(key, offset);
        const uint other_at = simd_shuffle_xor(at, offset);
        if (pick_rows_beats(other_key, other_at, key, at)) {
            key = other_key;
            at = other_at;
        }
    }
}

// Whether an element's bits may be chosen: a number above negative infinity.
inline bool top_candidates_number(uint bits) {
    return bits != PICK_NEGATIVE_INFINITY && (bits & 0x7fffffffu) <= 0x7f800000u;
}

kernel void top_candidates_f32(device const uint *values [[buffer(0)]],
                               device uint *answers [[buffer(1)]],
                               constant TopCandidatesParams &params [[buffer(2)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup int staged_keys[PICK_THREADS / 32];
    threadgroup uint staged_at[PICK_THREADS / 32];
    threadgroup int taken_key;
    threadgroup uint taken_at;
    const uint slices = (params.width + TOP_SLICE - 1) / TOP_SLICE;
    if (group.y >= params.rows || group.x >= slices) {
        return;
    }
    const uint begin = group.x * TOP_SLICE;
    const uint width = min(TOP_SLICE, params.width - begin);
    device const uint *row = values + ulong(group.y) * params.width + begin;
    device uint *indices = answers + (group.y * slices + group.x) * 2 * TOP_CANDIDATES;
    device uint *bits = indices + TOP_CANDIDATES;
    int key = 0;
    uint at = PICK_NONE;
    for (uint i = simd_group * 32 + lane; i < width; i += PICK_THREADS) {
        const uint element = row[i];
        const int element_key = pick_rows_key(element);
        if (top_candidates_number(element) && (at == PICK_NONE || element_key > key)) {
            key = element_key;
            at = i;
        }
    }
    int best_key = key;
    uint best_at = at;
    top_candidates_reduce(best_key, best_at);
    for (uint round = 0; round < TOP_CANDIDATES; ++round) {
        if (lane == 0) {
            staged_keys[simd_group] = best_key;
            staged_at[simd_group] = best_at;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_group == 0) {
            int top_key = staged_keys[lane];
            uint top_at = staged_at[lane];
            top_candidates_reduce(top_key, top_at);
            if (lane == 0) {
                taken_key = top_key;
                taken_at = top_at;
                indices[round] = top_at == PICK_NONE ? 0u : begin + top_at;
                bits[round] = top_at == PICK_NONE ? PICK_NEGATIVE_INFINITY : row[top_at];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint last = taken_at;
        const uint slice = last % PICK_THREADS;
        if (last == PICK_NONE || slice / 32 != simd_group) {
            continue;
        }
        const int last_key = taken_key;
        int next_key = 0;
        uint next_at = PICK_NONE;
        for (uint i = slice + lane * PICK_THREADS; i < width; i += 32 * PICK_THREADS) {
            const uint element = row[i];
            const int element_key = pick_rows_key(element);
            const bool below = element_key < last_key || (element_key == last_key && i > last);
            if (top_candidates_number(element) && below && (next_at == PICK_NONE || element_key > next_key)) {
                next_key = element_key;
                next_at = i;
            }
        }
        top_candidates_reduce(next_key, next_at);
        if (lane == slice % 32) {
            key = next_key;
            at = next_at;
        }
        best_key = key;
        best_at = at;
        top_candidates_reduce(best_key, best_at);
    }
}
