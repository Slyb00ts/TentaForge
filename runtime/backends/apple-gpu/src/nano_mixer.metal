// =============================================================================
// File: nano_mixer.metal
// Description: Nano's causal DFlash2 block, conditioned on five mixer inputs.
// Example: compiled by nano/mixer.rs on a device with 32-lane SIMD groups.
// =============================================================================

#include <metal_stdlib>
using namespace metal;

// The drafter's own matrices remain BF16. Read the two shared vocabulary
// tables as the target stores them. Keep activations and sums in float.
inline float4 mixer_wide(packed_ushort4 bits) {
    return as_type<float4>(uint4(ushort4(bits)) << 16);
}

inline float mixer_gain(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline float mixer_total(float4 t) {
    return (t.x + t.y) + (t.z + t.w);
}

// Each contiguous block has one binary16 gain and 32 signed bytes. Blocks
// start on even addresses. Packed loads need no four-byte alignment.
inline float4 mixer_q8_four(device const ushort *table, uint part) {
    device const ushort *block = table + (part / 8) * 17;
    device const packed_char4 *codes = reinterpret_cast<device const packed_char4 *>(block + 1);
    return float(as_type<half>(*block)) * float4(char4(codes[part % 8]));
}

// One 80-byte step per output row and 128 columns. The first 16 bytes
// hold (scale, bias) for each group of 64, then the even and odd groups
// of eight codes. A lane owns one half of such a group of eight.
inline float4 mixer_affine_four(device const ushort *weights, uint dest, uint width, uint p) {
    const uint step = (dest / 32 * (width / 32) + p / 32) * 32 + dest % 32;
    device const ushort *tile = weights + step * 40;
    const uint j = p % 32;
    float2 pair = float2(reinterpret_cast<device const packed_float2 *>(tile)[j / 16]);
    const uint position = 8 + ((j / 2) % 2) * 16 + (j / 4) * 2 + j % 2;
    const ushort bits = tile[position];
    ushort4 codes = (ushort4(bits) >> ushort4(0, 4, 8, 12)) & ushort4(15);
    return fma(float4(codes), float4(pair.x), float4(pair.y));
}

// Three independent dimensions. Consecutive groups own distinct output
// coordinates. All rows use the same lane assignment and reduction order.
// params = input words, output words, row count, first input row.
// The five readouts are held by feature, then by row, to avoid a gather.
template <bool blocked, bool affine = false>
inline void mixer_dot(device const ushort *weights, device const packed_float4 *input,
                      device float *output, uint4 params, uint2 group, uint wave, uint lane) {
    const uint dest = 4 * group.x + wave;
    const uint start = 4 * group.y;
    const uint active = min(4u, params.z - start);
    const uint width = params.x / 4;
    // Keep each accumulator in a register, including the last partial group.
    float4 sums[4] = {};
    for (uint p = lane; p < width; p += 32) {
        const uint at_weight = dest * width + p;
        float4 w = affine ? mixer_affine_four(weights, dest, width, p)
                           : blocked ? mixer_q8_four(weights, at_weight)
                           : mixer_wide(reinterpret_cast<device const packed_ushort4 *>(weights)[at_weight]);
        uint step = width;
        uint at = (params.w + start) * width + p;
        if (!blocked && params.x == 15360) {
            step = 768;
            at = ((p / step) * params.z + start) * step + p % step;
        }
        #pragma clang loop unroll(full)
        for (uint r = 0; r < 4; ++r) {
            if (r < active) sums[r] = fma(w, float4(input[at + r * step]), sums[r]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint r = 0; r < 4; ++r) {
        if (r < active) {
            float score = simd_sum(mixer_total(sums[r]));
            if (lane == 0) output[(start + r) * params.y + dest] = score;
        }
    }
}

kernel void mixer_product(device const ushort *weights [[buffer(0)]],
                          device const packed_float4 *input [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint4 &params [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint wave [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    mixer_dot<false>(weights, input, output, params, group, wave, lane);
}

kernel void mixer_affine_product(device const ushort *weights [[buffer(0)]],
                          device const packed_float4 *input [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint4 &params [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint wave [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    mixer_dot<false, true>(weights, input, output, params, group, wave, lane);
}

kernel void mixer_q8_product(device const ushort *weights [[buffer(0)]],
                          device const packed_float4 *input [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant uint4 &params [[buffer(3)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint wave [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    mixer_dot<true>(weights, input, output, params, group, wave, lane);
}

kernel void mixer_embed(device const ushort *table [[buffer(0)]],
                        device packed_float4 *state [[buffer(1)]],
                        constant uint2 &binding [[buffer(2)]],
                        uint2 p [[thread_position_in_grid]]) {
    const uint token = p.y == 0 ? binding.x : 999;
    const uint part = token * 768 + p.x;
    state[768 * p.y + p.x] = binding.y == 8 ? mixer_q8_four(table, part)
        : mixer_wide(reinterpret_cast<device const packed_ushort4 *>(table)[part]);
}

kernel void mixer_normalize(device const ushort *gain [[buffer(0)]],
                            device const float *input [[buffer(1)]],
                            device float *result [[buffer(2)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    const uint offset = row * 3072;
    float sum = 0;
    for (uint i = lane; i < 3072; i += 32) {
        float v = input[offset + i];
        sum = fma(v, v, sum);
    }
    float inv = 1.0f / precise::sqrt(simd_sum(sum) / 3072 + 1e-6f);
    for (uint i = lane; i < 3072; i += 32) {
        result[offset + i] = input[offset + i] * inv * mixer_gain(gain[i]);
    }
}

// One SIMD group per head. The normalized halves share an angle. Each
// position uses a rotation prepared from the absolute position in double.
kernel void mixer_turn(device const ushort *gain [[buffer(0)]],
                       device const float2 *angles [[buffer(1)]],
                       device float *heads [[buffer(2)]],
                       constant uint &count [[buffer(3)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]]) {
    device float *h = heads + (group.y * count + group.x) * 128;
    float4 row = float4(h[lane], h[lane + 32], h[lane + 64], h[lane + 96]);
    float inv = 1.0f / precise::sqrt(simd_sum(mixer_total(row * row)) / 128 + 1e-6f);
    for (uint i = 0; i < 2; ++i) {
        uint at = lane + 32 * i;
        float a = row[i] * inv * mixer_gain(gain[at]);
        float b = row[i + 2] * inv * mixer_gain(gain[at + 64]);
        float2 t = angles[group.y * 64 + at];
        h[at] = a * t.x - b * t.y;
        h[at + 64] = a * t.y + b * t.x;
    }
}

// The low two axes of each base kernel are [side][delay]. Its dynamic
// correction supplies one coefficient per group of 16 features. The anchor
// starts both filters. No input from a previous block leaks in.
kernel void mixer_filter(device const ushort *base [[buffer(0)]],
                         device const float *input [[buffer(1)]],
                         device const float *coefficients [[buffer(2)]],
                         device float *output [[buffer(3)]],
                         constant uint &side [[buffer(4)]],
                         uint2 p [[thread_position_in_grid]]) {
    uint i = p.y * 3072 + p.x;
    uint c = p.y * 768 + side * 384 + p.x / 16;
    uint b = side * 6144 + p.x;
    float value = input[i] * (mixer_gain(base[b]) + coefficients[c]);
    if (p.y != 0) {
        value += input[i - 3072] * (mixer_gain(base[b + 3072]) + coefficients[c + 192]);
    }
    if (side == 1) value += output[i];
    output[i] = value;
}

kernel void mixer_activate(device const float *up [[buffer(0)]],
                           device float *gate [[buffer(1)]],
                           uint i [[thread_position_in_grid]]) {
    const float value = gate[i];
    gate[i] = value * up[i] / (1.0f + precise::exp(-value));
}

// Store only target readouts. Each seat has a separate buffer. Extra ring
// positions keep the last 2,047 keys intact until a verification commits.
// slots = first packed row, absolute first position, ring length, layer.
kernel void mixer_remember(device const float *keys [[buffer(0)]],
                           device const float *values [[buffer(1)]],
                           device float *ring [[buffer(2)]],
                           constant uint4 &slots [[buffer(3)]],
                           uint2 p [[thread_position_in_grid]]) {
    uint read = 256 * (slots.x + p.y) + p.x;
    uint row = slots.w * slots.z + (slots.y + p.y) % slots.z;
    ring[512 * row + p.x] = keys[read];
    ring[512 * row + 256 + p.x] = values[read];
}

// At row r the window ends at anchor+r, inclusive. Positions before anchor
// read the seat's ring. The anchor and masks read the current block. The
// order of arithmetic depends on the query and its history, never on a
// future mask or which other requests happen to be scheduled beside it.
kernel void mixer_attention(device const float4 *query [[buffer(0)]],
                            device const float4 *key [[buffer(1)]],
                            device const float4 *value [[buffer(2)]],
                            device const float4 *ring [[buffer(3)]],
                            device float4 *mixed [[buffer(4)]],
                            constant uint4 &slots [[buffer(5)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint wave [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[2048];
    threadgroup float partial[8];
    uint q = group.x, step = group.y;
    uint at = (step * 16 + q) * 32 + lane;
    uint k = (q / 8) * 32 + lane;
    uint anchor = slots.y, length = slots.z;
    uint end = anchor + step + 1;
    uint first = end - min(end, 2048u);
    uint layer = slots.w * length;
    float4 x = query[at];
    float largest = -INFINITY;
    for (uint pos = first + wave; pos < end; pos += 8) {
        float4 y = pos < anchor ? ring[128 * (layer + pos % length) + k]
                                : key[64 * (pos - anchor) + k];
        float score = simd_sum(mixer_total(x * y)) * 0.08838834764831845f;
        if (lane == 0) weights[pos - first] = score;
        largest = max(largest, score);
    }
    if (lane == 0) partial[wave] = largest;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    largest = simd_max(partial[lane % 8]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 total = float4(0);
    float mass = 0;
    for (uint pos = first + wave; pos < end; pos += 8) {
        float4 y = pos < anchor ? ring[128 * (layer + pos % length) + 64 + k]
                                : value[64 * (pos - anchor) + k];
        float p = precise::exp(weights[pos - first] - largest);
        total = fma(float4(p), y, total);
        mass += p;
    }
    // The score array is dead only once every wave has read its last score.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) partial[wave] = mass;
    uint base = wave * 128 + lane * 4;
    for (uint i = 0; i < 4; ++i) weights[base + i] = total[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (wave == 0) {
        float4 sum = float4(0);
        float denom = 0;
        for (uint w = 0; w < 8; ++w) {
            uint other = 128 * w + 4 * lane;
            sum += float4(weights[other], weights[other + 1], weights[other + 2], weights[other + 3]);
            denom += partial[w];
        }
        mixed[at] = sum / denom;
    }
}

// A complete 32-way list survives every reduction. Ties in the unary sort
// use the lower token id. A non-finite score poisons its row all the way
// through the reduction instead of being silently dropped.
struct MixerChoice {
    float score;
    uint token;
};

inline bool mixer_finite(float x) {
    return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

inline void mixer_keep(thread MixerChoice *choices,
                       device MixerChoice *output, uint lane) {
    const MixerChoice empty = {-INFINITY, 0xffffffffu};
    for (uint rank = 0; rank < 32; ++rank) {
        uint index = 0;
        for (uint i = 1; i < 8; ++i) {
            if (choices[i].score > choices[index].score ||
                (choices[i].score == choices[index].score && choices[i].token < choices[index].token)) {
                index = i;
            }
        }
        float top = simd_max(choices[index].score);
        uint token = simd_min(choices[index].score == top ? choices[index].token : 0xffffffffu);
        if (lane == 0) output[rank] = MixerChoice{top, token};
        if (choices[index].token == token && choices[index].score == top) choices[index] = empty;
    }
}

kernel void mixer_shortlist(device const float *scores [[buffer(0)]],
                            device MixerChoice *output [[buffer(1)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    MixerChoice items[8];
    for (uint i = 0; i < 8; ++i) {
        uint id = group.x * 256 + 32 * i + lane;
        float score = scores[group.y * 262144 + id];
        items[i] = mixer_finite(score) ? MixerChoice{score, id} : MixerChoice{INFINITY, 0xffffffffu};
    }
    mixer_keep(items, output + (group.y * 1024 + group.x) * 32, lane);
}

kernel void mixer_reduce(device const MixerChoice *input [[buffer(0)]],
                         device MixerChoice *output [[buffer(1)]],
                         constant uint &width [[buffer(2)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    MixerChoice items[8];
    uint tiles = (width + 255) / 256;
    for (uint i = 0; i < 8; ++i) {
        uint j = group.x * 256 + 32 * i + lane;
        items[i] = j < width ? input[group.y * width + j] : MixerChoice{-INFINITY, 0xffffffffu};
    }
    mixer_keep(items, output + (group.y * tiles + group.x) * 32, lane);
}

// Within one row the 32 candidate scores are independent. Rows themselves
// form a chain, whose first predecessor is the supplied anchor. A tie goes
// to the earlier candidate in the stable unary ranking.
kernel void mixer_chain(device const packed_ushort4 *previous [[buffer(0)]],
                        device const packed_ushort4 *next [[buffer(1)]],
                        device const float4 *factors [[buffer(2)]],
                        device const MixerChoice *options [[buffer(3)]],
                        device uint2 *chosen [[buffer(4)]],
                        constant uint2 &ask [[buffer(5)]],
                        uint lane [[thread_index_in_simdgroup]]) {
    uint parent = ask.x;
    for (uint row = 0; row < ask.y; ++row) {
        MixerChoice word = options[32 * row + lane];
        if (parent >= 262144 || simd_any(word.token >= 262144)) {
            parent = 0xffffffffu;
        } else {
            float4 sums = float4(0);
            for (uint i = 0; i < 64; ++i) {
                float4 p = mixer_wide(previous[64 * parent + i]);
                float4 c = mixer_wide(next[64 * word.token + i]);
                sums = fma(p * factors[64 * row + i], c, sums);
            }
            float joint = word.score + mixer_total(sums);
            float best = simd_max(joint);
            uint rank = simd_min(joint == best ? lane : 32u);
            uint winner = simd_shuffle(word.token, min(rank, 31u));
            parent = simd_all(mixer_finite(joint)) ? winner : 0xffffffffu;
        }
        if (lane == 0) chosen[row] = uint2(parent, word.token);
    }
}
