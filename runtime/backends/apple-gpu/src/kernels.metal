// =============================================================================
// File: kernels.metal
// Description: Apple GPU kernels: fill, RMSNorm, Q4_K/Q6_K/Q8_0 products, element-wise, rotary,
//              greedy row picks, row gather, causal attention, KV append, L2 norm, causal convolution, the
//              gated delta rule and the Q4_K/Q6_K/Q8_0 matrix-matrix product.
// Example: compiled at run time by MetalDevice::compile(KERNEL_SOURCE)
// =============================================================================
// Every kernel assumes 32-lane SIMD groups; the host refuses a pipeline of another width.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------------------------
// fill_u32: output[i] = value for i < count.
// ---------------------------------------------------------------------------------------------

struct FillParams {
    uint count;
    uint value;
};

struct EncoderAttentionParams {
    uint query_heads;
    uint kv_heads;
    uint width;
    uint tokens;
    uint first;
    uint rows;
    uint radius;
    float scale;
    uint block_positions;
    uint causal;
};

// **One threadgroup row of an encoder attention dispatch**: up to 64 query rows of one input. A
// dispatch covers every input of a pass, so its grid is the tiles of all of them and a tile says
// where its input starts (`row_base`, in rows of the query and output; `block_base`, in blocks of
// the seat's table), how long the input is (`tokens`, the keys it attends over) and which of its
// query rows this tile owns (`first`, `rows`). The input's rows are independent of the others'.
// `row_base` is the pass row of the input's position 0: a pass that continues a long input over its
// seat's cache holds its positions from `first` on, so there it is the pass's first row less that
// position, below zero; every row the tile reads or writes is a row of the pass.
struct EncoderTile {
    int row_base;
    uint tokens;
    uint block_base;
    uint first;
    uint rows;
};

// The shared parameters with the tile's own input in them, the form the kernels below read.
inline EncoderAttentionParams encoder_tile_params(constant EncoderAttentionParams &shared,
                                                  constant EncoderTile &tile) {
    EncoderAttentionParams params = shared;
    params.tokens = tile.tokens;
    params.first = tile.first;
    params.rows = tile.rows;
    return params;
}

// Eight query rows share four staged key/value rows. The maximum width uses 16 KiB of LDS.
kernel void encoder_attention_paged_f16(device const float *shared_query [[buffer(0)]],
                                        device const half *keys [[buffer(1)]],
                                        device const half *values [[buffer(2)]],
                                        device float *shared_output [[buffer(3)]],
                                        device const uint *shared_table [[buffer(4)]],
                                        constant EncoderAttentionParams &shared_params [[buffer(5)]],
                                        constant EncoderTile *tiles [[buffer(6)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    // The grid is (head, tile, 8 groups of 8 query rows of the tile).
    const constant EncoderTile &tile = tiles[group.y];
    if (group.z * 8 >= tile.rows) {
        return;
    }
    const EncoderAttentionParams params = encoder_tile_params(shared_params, tile);
    device const float *query = shared_query + long(tile.row_base) * long(params.query_heads * params.width);
    device float *output = shared_output + long(tile.row_base) * long(params.query_heads * params.width);
    device const uint *table = shared_table + tile.block_base;
    threadgroup float staged_keys[4 * 512];
    threadgroup float staged_values[4 * 512];
    uint local_row = group.z * 8 + simd_group;
    uint position = params.first + local_row;
    bool active = local_row < params.rows;
    uint head = group.x;
    uint kv_head = head / (params.query_heads / params.kv_heads);
    ulong query_at = (ulong(position) * params.query_heads + head) * params.width;
    float q[16];
    float sum[16];
    uint elements = (params.width + 31) / 32;
    for (uint e = 0; e < elements; ++e) {
        uint column = lane + 32 * e;
        q[e] = active && column < params.width ? query[query_at + column] : 0.0f;
        sum[e] = 0.0f;
    }
    uint first_query = params.first + group.z * 8;
    uint last_query = min(params.first + params.rows - 1, first_query + 7);
    uint start = params.radius == 0xffffffffu ? 0 : first_query - min(first_query, params.radius);
    uint end = params.radius == 0xffffffffu ? params.tokens
        : last_query + min(params.tokens - 1 - last_query, params.radius) + 1;
    if (params.causal != 0) {
        end = min(end, last_query + 1);
    }
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint first_key = start; first_key < end; first_key += 4) {
        for (uint e = tid; e < 4 * params.width; e += 256) {
            uint key_position = first_key + e / params.width;
            uint column = e % params.width;
            uint p = min(key_position, params.tokens - 1);
            ulong row = ulong(table[p / params.block_positions]) * params.block_positions
                + p % params.block_positions;
            ulong at = (row * params.kv_heads + kv_head) * params.width + column;
            staged_keys[e] = key_position < end ? float(keys[at]) : 0.0f;
            staged_values[e] = key_position < end ? float(values[at]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint p = 0; p < 4 && first_key + p < end; ++p) {
                uint key_position = first_key + p;
                uint distance = position > key_position ? position - key_position : key_position - position;
                if (distance > params.radius || (params.causal != 0 && key_position > position)) {
                    continue;
                }
                float dot = 0.0f;
                for (uint e = 0; e < elements; ++e) {
                    uint column = lane + 32 * e;
                    if (column < params.width) {
                        dot += q[e] * staged_keys[p * params.width + column];
                    }
                }
                float score = simd_sum(dot) * params.scale;
                float next = max(maximum, score);
                float rescale = exp(maximum - next);
                float weight = exp(score - next);
                denominator = denominator * rescale + weight;
                for (uint e = 0; e < elements; ++e) {
                    uint column = lane + 32 * e;
                    float value = column < params.width ? staged_values[p * params.width + column] : 0.0f;
                    sum[e] = sum[e] * rescale + weight * value;
                }
                maximum = next;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (uint e = 0; e < elements; ++e) {
            uint column = lane + 32 * e;
            if (column < params.width) {
                output[query_at + column] = sum[e] / denominator;
            }
        }
    }
}

struct EncoderRotaryParams {
    uint rows;
    uint heads;
    uint width;
    uint pairs;
    uint adjacent;
};

// Row `r` is rotated at `positions[r]`, its position in its own input: one dispatch serves every
// input of a pass.
kernel void encoder_rotary_f32(device float *values [[buffer(0)]],
                               device const float2 *rates [[buffer(1)]],
                               device const uint *positions [[buffer(2)]],
                               constant EncoderRotaryParams &params [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
    uint per_row = params.heads * params.pairs;
    if (index >= params.rows * per_row) {
        return;
    }
    uint row = index / per_row;
    uint head = index % per_row / params.pairs;
    uint pair = index % params.pairs;
    float position = float(positions[row]);
    float2 rate = rates[pair];
    float high = position * rate.x;
    float low = fma(position, rate.x, -high) + position * rate.y;
    float turns = (high - floor(high)) + low;
    float sine = sinpi(2.0f * turns);
    float cosine = cospi(2.0f * turns);
    device float *base = values + (ulong(row) * params.heads + head) * params.width;
    uint lo = params.adjacent ? 2 * pair : pair;
    uint hi = params.adjacent ? 2 * pair + 1 : pair + params.pairs;
    float a = base[lo];
    float b = base[hi];
    base[lo] = a * cosine - b * sine;
    base[hi] = a * sine + b * cosine;
}

struct EncoderElementwiseParams {
    uint count;
    uint mode;
    float scale;
};

kernel void encoder_elementwise_f32(device const float *left [[buffer(0)]],
                                    device const float *right [[buffer(1)]],
                                    device float *output [[buffer(2)]],
                                    constant EncoderElementwiseParams &params [[buffer(3)]],
                                    uint index [[thread_position_in_grid]]) {
    if (index >= params.count) {
        return;
    }
    float x = left[index];
    if (params.mode == 0) {
        output[index] = x * params.scale;
    } else if (params.mode == 1) {
        output[index] = x * right[index];
    } else {
        float gelu = 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        output[index] = gelu * right[index];
    }
}

// gemma4_gelu_gate_f32: `out[i] = gelu(gate[i]) * other[j]` over `count` values, `j = i` or, where `width` is not
// zero, element `i % width` of row `i / width` of an operand whose rows are `stride` apart (one layer's rows of Gemma
// 4's per-layer input inside its rows of every layer).
struct Gemma4GeluParams {
    uint count;
    uint width;
    uint stride;
};

// Under HALF the value is written only as the half copy the next matrix-unit product reads (`f32_to_f16`'s rounding of
// the float the other variant stores, so the copy is the bits that conversion of it gives): the float itself has no
// reader there.
// Under SILU the gate is Muse Glimmer's `x / (1 + e^(-x))` instead of the GELU.
template <bool HALF, bool SILU>
kernel void gemma4_gelu_gate_f32(device const float *gate [[buffer(0)]],
                                 device const float *other [[buffer(1)]],
                                 device float *output [[buffer(2)]],
                                 constant Gemma4GeluParams &params [[buffer(3)]],
                                 device half *half_out [[buffer(4)]],
                                 uint index [[thread_position_in_grid]]) {
    if (index >= params.count) {
        return;
    }
    const ulong at = params.width == 0
        ? ulong(index)
        : ulong(index / params.width) * params.stride + index % params.width;
    // Gemma 4's GELU-tanh as `x / (1 + e^(-2u))`, the same function as `0.5 x (1 + tanh u)`: no `1 + tanh` cancels
    // for a negative `x`, so every value is within a few roundings of its own magnitude (`gemma4_oracle::gelu_tanh`
    // computes it in `f64`), where the encoder's form loses up to 2^-18 of a large one.
    const float x = gate[index];
    const float u = SILU ? 0.5f * x : 0.7978845608028654f * (x + 0.044715f * x * x * x);
    const float value = x / (1.0f + exp(-2.0f * u)) * other[at];
    if (HALF) {
        half_out[index] = half(value);
    } else {
        output[index] = value;
    }
}
template [[host_name("gemma4_gelu_gate_f32")]] kernel void gemma4_gelu_gate_f32<false, false>(
    device const float *gate [[buffer(0)]], device const float *other [[buffer(1)]], device float *output [[buffer(2)]],
    constant Gemma4GeluParams &params [[buffer(3)]], device half *half_out [[buffer(4)]],
    uint index [[thread_position_in_grid]]);
template [[host_name("gemma4_gelu_gate_f16")]] kernel void gemma4_gelu_gate_f32<true, false>(
    device const float *gate [[buffer(0)]], device const float *other [[buffer(1)]], device float *output [[buffer(2)]],
    constant Gemma4GeluParams &params [[buffer(3)]], device half *half_out [[buffer(4)]],
    uint index [[thread_position_in_grid]]);
template [[host_name("gemma4_silu_gate_f32")]] kernel void gemma4_gelu_gate_f32<false, true>(
    device const float *gate [[buffer(0)]], device const float *other [[buffer(1)]], device float *output [[buffer(2)]],
    constant Gemma4GeluParams &params [[buffer(3)]], device half *half_out [[buffer(4)]],
    uint index [[thread_position_in_grid]]);
template [[host_name("gemma4_silu_gate_f16")]] kernel void gemma4_gelu_gate_f32<true, true>(
    device const float *gate [[buffer(0)]], device const float *other [[buffer(1)]], device float *output [[buffer(2)]],
    constant Gemma4GeluParams &params [[buffer(3)]], device half *half_out [[buffer(4)]],
    uint index [[thread_position_in_grid]]);

struct EncoderMeanParams {
    uint rows;
    uint columns;
};

kernel void encoder_mean_f32(device const float *input [[buffer(0)]],
                             device float *output [[buffer(1)]],
                             constant EncoderMeanParams &params [[buffer(2)]],
                             uint column [[thread_position_in_grid]]) {
    if (column >= params.columns) {
        return;
    }
    float sum = 0.0f;
    for (uint row = 0; row < params.rows; ++row) {
        sum += input[ulong(row) * params.columns + column];
    }
    output[column] = sum / float(params.rows);
}

kernel void fill_u32(device uint *output [[buffer(0)]],
                     constant FillParams &params [[buffer(1)]],
                     uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        output[index] = params.value;
    }
}

// ---------------------------------------------------------------------------------------------
// rms_norm_f32: one threadgroup per row; input rows input_stride elements apart (columns when
// contiguous), output rows contiguous.
// y = x * (1 / sqrt(mean(x^2) + epsilon)) * weight, multiplied in that order.
// ---------------------------------------------------------------------------------------------

struct RmsNormParams {
    uint columns;
    float epsilon;
    uint input_stride;
};

template <typename I, typename O>
kernel void rms_norm_t(device const I *input [[buffer(0)]],
                         device const float *weight [[buffer(1)]],
                         device O *output [[buffer(2)]],
                         constant RmsNormParams &params [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint thread_index [[thread_index_in_threadgroup]],
                         uint threads [[threads_per_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]],
                         uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    device const I *x = input + ulong(row) * params.input_stride;
    device O *y = output + ulong(row) * params.columns;

    float sum = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        float value = float(x[column]);
        sum += value * value;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < simd_groups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inverse = 1.0f / sqrt(partial[0] / float(params.columns) + params.epsilon);
    for (uint column = thread_index; column < params.columns; column += threads) {
        y[column] = O(float(x[column]) * inverse * weight[column]);
    }
}

#define RMS_NORM_INSTANCE(NAME, I, O)                                                                \
    template [[host_name(NAME)]] kernel void rms_norm_t<I, O>(                                       \
        device const I *input [[buffer(0)]], device const float *weight [[buffer(1)]],               \
        device O *output [[buffer(2)]], constant RmsNormParams &params [[buffer(3)]],                \
        uint row [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]], \
        uint threads [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],           \
        uint simd_group [[simdgroup_index_in_threadgroup]],                                          \
        uint simd_groups [[simdgroups_per_threadgroup]]);
RMS_NORM_INSTANCE("rms_norm_f32", float, float)
// the Stream program's bf16 activation road (ADR-0050 amendment of 2026-12-13): bf16 rows normed into `f32` ones (the
// attention's query and key heads, which rotate, attend and append in `f32` as on the exact road)
RMS_NORM_INSTANCE("rms_norm_bf16_f32", bfloat, float)

// gemma4_post_norm_f32: Gemma 4's `h += rms(x) * w` after the attention, the feed-forward and the per-layer input, in
// one dispatch (one threadgroup a row): `rms_norm_f32` of `x`, `residual_add_f32` of `h` and that norm into `sum_out`,
// under SCALED `scale_in_place_f32`'s product by the layer's scale, and under NEXT `rms_norm_f32` of the sum by
// `next_weight` into `normed` (the norm the next product reads). Every value is the one those kernels give in turn:
// the same per-thread order of squares (a thread walks the columns `thread_index`, `+ threads`, ...) and the same
// reduction over the same threadgroup width, each product and sum rounded on its own (`gemma4_added`: the norm's
// product is never fused into the residual's sum).
inline float gemma4_added(float left, float right) {
#pragma METAL fp contract(off)
    return left + right;
}

inline float gemma4_row_inverse(float sum, threadgroup float *partial, uint lane, uint simd_group, uint simd_groups,
                                uint columns, float epsilon) {
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < simd_groups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inverse = 1.0f / sqrt(partial[0] / float(columns) + epsilon);
    // the partials are written again by a second norm: every thread has read this one first
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return inverse;
}

struct Gemma4PostNormParams {
    uint columns;
    // the post norm's
    float epsilon;
    float scale;
    // the next norm's (Gemma 4's one epsilon; Muse Glimmer's post norms take 1e-8 and the norms before a product 1e-5)
    float next_epsilon;
};

// The columns a thread of the post norm holds in registers (`HELD`): a row of at most this many a thread is read once,
// every read issued before the first reduction. The host takes the narrow form wherever a row fits it (Gemma 4 E2B's
// 1,536 over 256 threads: six; E4B's 2,560: ten; the 12B's 3,840: fifteen) and the wide one past it (the 31B's 5,376:
// twenty-one). A row's bits are the same in both and in the loop past them: a thread takes the same columns in the
// same order (`gemma4_post_norm_answers_the_kernels_it_replaces`). The wide form holds more registers, so a row the
// narrow one fits is slower in it (3,840 columns 4.6 against 3.4 us a dispatch, the 31B's 5,376 5.1 in it against 9.3 in
// the loop, `evidence/TF-P02-104/apple-gemma4-31b-wide-post-norm-20261206.md`).
constant uint GEMMA4_POST_NORM_HELD = 16;
constant uint GEMMA4_POST_NORM_HELD_WIDE = 24;

// Under HALF the value the next product reads (the next norm under NEXT, else the sum) is also written as its half copy,
// `f32_to_f16`'s rounding of the same float.
template <bool SCALED, bool NEXT, bool HALF, uint HELD>
kernel void gemma4_post_norm_f32(device const float *x [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device const float *h [[buffer(2)]],
                                 device float *sum_out [[buffer(3)]],
                                 device const float *next_weight [[buffer(4)]],
                                 device float *normed [[buffer(5)]],
                                 constant Gemma4PostNormParams &params [[buffer(6)]],
                                 device half *half_out [[buffer(7)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const ulong base = ulong(row) * params.columns;
    if (params.columns <= threads * HELD) {
        // a row this thread's columns hold in registers: every read is issued at once, the sums read back from them
        float xs[HELD];
        float hs[HELD];
        float ws[HELD];
        float ns[HELD];
        #pragma unroll
        for (uint i = 0; i < HELD; ++i) {
            const uint column = thread_index + i * threads;
            if (column < params.columns) {
                xs[i] = x[base + column];
                hs[i] = h[base + column];
                ws[i] = weight[column];
                if (NEXT) {
                    ns[i] = next_weight[column];
                }
            }
        }
        float sum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < HELD; ++i) {
            if (thread_index + i * threads < params.columns) {
                sum += xs[i] * xs[i];
            }
        }
        const float inverse =
            gemma4_row_inverse(sum, partial, lane, simd_group, simd_groups, params.columns, params.epsilon);
        float next_sum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < HELD; ++i) {
            const uint column = thread_index + i * threads;
            if (column < params.columns) {
                const float norm = xs[i] * inverse * ws[i];
                float value = gemma4_added(hs[i], norm);
                if (SCALED) {
                    value = value * params.scale;
                }
                sum_out[base + column] = value;
                if (HALF && !NEXT) {
                    half_out[base + column] = half(value);
                }
                hs[i] = value;
                if (NEXT) {
                    next_sum += value * value;
                }
            }
        }
        if (NEXT) {
            const float next_inverse =
                gemma4_row_inverse(next_sum, partial, lane, simd_group, simd_groups, params.columns, params.next_epsilon);
            #pragma unroll
            for (uint i = 0; i < HELD; ++i) {
                const uint column = thread_index + i * threads;
                if (column < params.columns) {
                    const float next_value = hs[i] * next_inverse * ns[i];
                    normed[base + column] = next_value;
                    if (HALF) {
                        half_out[base + column] = half(next_value);
                    }
                }
            }
        }
        return;
    }
    float sum = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        float value = x[base + column];
        sum += value * value;
    }
    const float inverse = gemma4_row_inverse(sum, partial, lane, simd_group, simd_groups, params.columns, params.epsilon);
    float next_sum = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        const float norm = x[base + column] * inverse * weight[column];
        float value = gemma4_added(h[base + column], norm);
        if (SCALED) {
            value = value * params.scale;
        }
        sum_out[base + column] = value;
        if (HALF && !NEXT) {
            half_out[base + column] = half(value);
        }
        if (NEXT) {
            next_sum += value * value;
        }
    }
    if (NEXT) {
        const float next_inverse =
            gemma4_row_inverse(next_sum, partial, lane, simd_group, simd_groups, params.columns, params.next_epsilon);
        // a thread reads back the sums it wrote itself
        for (uint column = thread_index; column < params.columns; column += threads) {
            const float next_value = sum_out[base + column] * next_inverse * next_weight[column];
            normed[base + column] = next_value;
            if (HALF) {
                half_out[base + column] = half(next_value);
            }
        }
    }
}

#define GEMMA4_POST_NORM(name, scaled, next, halves, held)                                                         \
    template [[host_name(name)]] kernel void gemma4_post_norm_f32<scaled, next, halves, held>(                    \
        device const float *x [[buffer(0)]], device const float *weight [[buffer(1)]],                            \
        device const float *h [[buffer(2)]], device float *sum_out [[buffer(3)]],                                 \
        device const float *next_weight [[buffer(4)]], device float *normed [[buffer(5)]],                        \
        constant Gemma4PostNormParams &params [[buffer(6)]], device half *half_out [[buffer(7)]],                 \
        uint row [[threadgroup_position_in_grid]],                                                                 \
        uint thread_index [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],               \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],              \
        uint simd_groups [[simdgroups_per_threadgroup]]);
GEMMA4_POST_NORM("gemma4_post_norm_f32", false, false, false, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_next_f32", false, true, false, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_scaled_f32", true, false, false, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_scaled_next_f32", true, true, false, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_f16_f32", false, false, true, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_next_f16_f32", false, true, true, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_scaled_f16_f32", true, false, true, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_scaled_next_f16_f32", true, true, true, GEMMA4_POST_NORM_HELD)
GEMMA4_POST_NORM("gemma4_post_norm_wide_f32", false, false, false, GEMMA4_POST_NORM_HELD_WIDE)
GEMMA4_POST_NORM("gemma4_post_norm_wide_next_f32", false, true, false, GEMMA4_POST_NORM_HELD_WIDE)
GEMMA4_POST_NORM("gemma4_post_norm_wide_scaled_f32", true, false, false, GEMMA4_POST_NORM_HELD_WIDE)
GEMMA4_POST_NORM("gemma4_post_norm_wide_scaled_next_f32", true, true, false, GEMMA4_POST_NORM_HELD_WIDE)
GEMMA4_POST_NORM("gemma4_post_norm_wide_f16_f32", false, false, true, GEMMA4_POST_NORM_HELD_WIDE)
GEMMA4_POST_NORM("gemma4_post_norm_wide_next_f16_f32", false, true, true, GEMMA4_POST_NORM_HELD_WIDE)
GEMMA4_POST_NORM("gemma4_post_norm_wide_scaled_f16_f32", true, false, true, GEMMA4_POST_NORM_HELD_WIDE)
GEMMA4_POST_NORM("gemma4_post_norm_wide_scaled_next_f16_f32", true, true, true, GEMMA4_POST_NORM_HELD_WIDE)

// residual_rms_norm_f32: `residual_add_f32` then `rms_norm_f32` over its result in one dispatch: the
// sum `left + right` is written to `sum` (the residual stream goes on from it) and its norm to
// `output`. Every value is the one the two kernels give in turn: the same additions, the same
// per-thread order of squares and the same reduction. The rows are `columns` wide with no stride.
kernel void residual_rms_norm_f32(device const float *left [[buffer(0)]],
                                  device const float *right [[buffer(1)]],
                                  device float *sum_out [[buffer(2)]],
                                  device const float *weight [[buffer(3)]],
                                  device float *output [[buffer(4)]],
                                  constant RmsNormParams &params [[buffer(5)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint threads [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]],
                                  uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const ulong base = ulong(row) * params.columns;
    float sum = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        float value = left[base + column] + right[base + column];
        sum_out[base + column] = value;
        sum += value * value;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < simd_groups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inverse = 1.0f / sqrt(partial[0] / float(params.columns) + params.epsilon);
    for (uint column = thread_index; column < params.columns; column += threads) {
        output[base + column] = (left[base + column] + right[base + column]) * inverse * weight[column];
    }
}

// residual_rms_norm_f16_f32: `residual_rms_norm_f32` and the half copy a matrix-unit product reads in one pass:
// `sum_out` and `output` are the floats that kernel writes (every bit the same: the sums, the per-thread order of
// squares and the reduction are its own), `half_out` the rounding of `output` to half (the bits `f32_to_f16` gives
// it). The rows are `columns` wide with no stride.
kernel void residual_rms_norm_f16_f32(device const float *left [[buffer(0)]],
                                      device const float *right [[buffer(1)]],
                                      device float *sum_out [[buffer(2)]],
                                      device const float *weight [[buffer(3)]],
                                      device float *output [[buffer(4)]],
                                      device half *half_out [[buffer(5)]],
                                      constant RmsNormParams &params [[buffer(6)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint thread_index [[thread_index_in_threadgroup]],
                                      uint threads [[threads_per_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simd_group [[simdgroup_index_in_threadgroup]],
                                      uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const ulong base = ulong(row) * params.columns;
    float sum = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        float value = left[base + column] + right[base + column];
        sum_out[base + column] = value;
        sum += value * value;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < simd_groups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inverse = 1.0f / sqrt(partial[0] / float(params.columns) + params.epsilon);
    for (uint column = thread_index; column < params.columns; column += threads) {
        float y = (left[base + column] + right[base + column]) * inverse * weight[column];
        output[base + column] = y;
        half_out[base + column] = half(y);
    }
}

// rms_norm_f16_f32: `rms_norm_f32` and the half copy a matrix-unit product reads in one pass: `output`
// is the float result, `half_out` its rounding to half (the bits `f32_to_f16` gives it). Rows are
// `columns` wide and contiguous.
kernel void rms_norm_f16_f32(device const float *input [[buffer(0)]],
                             device const float *weight [[buffer(1)]],
                             device float *output [[buffer(2)]],
                             device half *half_out [[buffer(3)]],
                             constant RmsNormParams &params [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint threads [[threads_per_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]],
                             uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const ulong base = ulong(row) * params.columns;
    device const float *x = input + base;
    float sum = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        float value = x[column];
        sum += value * value;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < simd_groups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = 1.0f / sqrt(partial[0] / float(params.columns) + params.epsilon);
    for (uint column = thread_index; column < params.columns; column += threads) {
        float y = x[column] * inverse * weight[column];
        output[base + column] = y;
        half_out[base + column] = half(y);
    }
}

// norm_add_norm_f32: the encoder layer's `rms_norm_f32` of a sub-layer's output (`input`, weight
// `weight`), the residual add of that onto `left` (written to `sum_out`) and, when `chain` is 1, the
// next `rms_norm_f32` over the sum (weight `weight_next`; float result to `output`, its rounding to
// half to `half_out`); with `chain` 2 the only other thing written is the half rounding of the sum
// itself, to `half_out`: the three dispatches in one pass, each value the one they give in turn (the
// same per-thread order of squares and the same reductions). The sum is multiplied by `scale`
// (1.0 leaves every float as it is) before it is written, as `encoder_elementwise_f32` mode 0 does.
// Rows are `columns` wide, contiguous.
struct NormAddNormParams {
    uint columns;
    float epsilon;
    uint chain;
    float scale;
};

kernel void norm_add_norm_f32(device const float *input [[buffer(0)]],
                              device const float *weight [[buffer(1)]],
                              device const float *left [[buffer(2)]],
                              device float *sum_out [[buffer(3)]],
                              device const float *weight_next [[buffer(4)]],
                              device float *output [[buffer(5)]],
                              device half *half_out [[buffer(6)]],
                              constant NormAddNormParams &params [[buffer(7)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint simd_group [[simdgroup_index_in_threadgroup]],
                              uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    const ulong base = ulong(row) * params.columns;
    device const float *x = input + base;
    float sum = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        float value = x[column];
        sum += value * value;
    }
    sum = simd_sum(sum);
    if (lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < simd_groups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse = 1.0f / sqrt(partial[0] / float(params.columns) + params.epsilon);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum_next = 0.0f;
    for (uint column = thread_index; column < params.columns; column += threads) {
        float y = x[column] * inverse * weight[column];
        float s = left[base + column] + y;
        s = s * params.scale;
        sum_out[base + column] = s;
        if (params.chain == 2) {
            half_out[base + column] = half(s);
        }
        sum_next += s * s;
    }
    if (params.chain != 1) {
        return;
    }
    sum_next = simd_sum(sum_next);
    if (lane == 0) {
        partial[simd_group] = sum_next;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < simd_groups ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inverse_next = 1.0f / sqrt(partial[0] / float(params.columns) + params.epsilon);
    for (uint column = thread_index; column < params.columns; column += threads) {
        float z = sum_out[base + column] * inverse_next * weight_next[column];
        output[base + column] = z;
        half_out[base + column] = half(z);
    }
}

// encoder_geglu_f16: `encoder_elementwise_f32` in mode 2 (the tanh GELU of `left` times `right`) and
// its half copy in one pass: `half_out[i]` is the rounding to half of the float the mode gives.
kernel void encoder_geglu_f16(device const float *left [[buffer(0)]],
                              device const float *right [[buffer(1)]],
                              device half *half_out [[buffer(2)]],
                              constant EncoderElementwiseParams &params [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
    if (index >= params.count) {
        return;
    }
    float x = left[index];
    float gelu = 0.5f * x * (1.0f + tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
    half_out[index] = half(gelu * right[index]);
}

// concat_rows_f32: out[r] = [a[r] | b[r]] for `rows` rows of `columns` floats each (the MTP head's
// input: the normed embedding then the normed hidden state). One thread per element of `out`.
struct ConcatParams {
    uint rows;
    uint columns;
};

kernel void concat_rows_f32(device const float *a [[buffer(0)]],
                            device const float *b [[buffer(1)]],
                            device float *out [[buffer(2)]],
                            constant ConcatParams &params [[buffer(3)]],
                            uint index [[thread_position_in_grid]]) {
    uint width = 2 * params.columns;
    if (index >= params.rows * width) {
        return;
    }
    uint row = index / width;
    uint column = index % width;
    out[index] = column < params.columns ? a[row * params.columns + column]
                                         : b[row * params.columns + column - params.columns];
}

// ---------------------------------------------------------------------------------------------
// The GGUF Q4_K block, as the matrix-unit products and the gather read it.
//
// A Q4_K block covers 256 elements in 144 bytes:
//   [0..2)   d     fp16, scale of the sub-block scales
//   [2..4)   dmin  fp16, scale of the sub-block minima
//   [4..16)  twelve bytes packing eight 6-bit scales and eight 6-bit minima
//   [16..144) 128 bytes of 4-bit quants: group g (0..3) holds 32 bytes; the low nibble of byte i
//            is element 64g + i, the high nibble element 64g + 32 + i.
// Element value: d * scale[s] * q - dmin * min[s], s the 32-element sub-block.
// ---------------------------------------------------------------------------------------------

constant uint Q4K_BLOCK_BYTES = 144;

// **Where block `b` of row `row` starts**, in the row-major layout (`shift` zero) or ADR-0016's
// interleaved one: rows in groups of `1 << shift`, each group holding step `b` of all its rows
// together, `group * steps * rows_per_group + b * rows_per_group + row_in_group` blocks in.
inline ulong block_offset(uint row, uint b, uint blocks_per_row, uint block_bytes, uint shift) {
    uint per_group = 1u << shift;
    ulong group = ulong(row >> shift);
    ulong within = ulong(row & (per_group - 1u));
    return ((group * blocks_per_row + ulong(b)) * per_group + within) * block_bytes;
}

// **An MLX affine step's header** (`tenta_execution_artifact::AffineResident::header`): its `(scale, bias)` pairs, one
// a group in column order, kept as `f32` (AFFINE_HEADER_F32) or in the release's own `BF16` or `F16` (the native-format
// rule), each widened here exactly to the `f32` an `f32` header holds, so every product reads the same values whatever
// the width. A header of a half width is a whole number of 8-byte words (the plan keeps one only at groups of at most
// 64), so the codes after it lie where an `f32` header's do on their own alignment.
//
// A pipeline of an affine product is built for one header (function constant 0, `KernelSet`'s `ByHeader`): its width is
// then a constant of the code, so no step reads it at run time. A pipeline built without it (a gather, the W8A8 block
// product) reads the word the host passes.
constant uint AFFINE_HEADER_F32 = 0;
constant uint AFFINE_HEADER_BF16 = 1;
constant uint AFFINE_HEADER_F16 = 2;
constant uint affine_header_given [[function_constant(0)]];
constant bool affine_header_fixed = is_function_constant_defined(affine_header_given);
constant uint affine_header_built = affine_header_fixed ? affine_header_given : AFFINE_HEADER_F32;

// The header a pipeline was built for, else `passed`.
inline uint affine_header_of(uint passed) {
    return affine_header_fixed ? affine_header_built : passed;
}

// Bytes of a step's header at `group` values a pair.
inline uint affine_header_bytes(uint group, uint passed) {
    const uint header = affine_header_of(passed);
    return (header == AFFINE_HEADER_F32 ? 8u : 4u) * (128u / group);
}

// Group `g`'s `(scale, bias)` of the step at `step`, as `f32`.
inline float2 affine_pair(device const uchar *step, uint g, uint passed) {
    const uint header = affine_header_of(passed);
    if (header == AFFINE_HEADER_F32) {
        return ((device const float2 *)step)[g];
    }
    const ushort2 kept = ((device const ushort2 *)step)[g];
    if (header == AFFINE_HEADER_BF16) {
        return float2(as_type<float>(uint(kept.x) << 16), as_type<float>(uint(kept.y) << 16));
    }
    return float2(as_type<half2>(kept));
}

// A resident chunk preserves eight source codes byte for byte, with even chunks before odd ones.
inline float affine_weight(device const uchar *weights, uint row, uint column,
                            uint steps, uint shift, uint bits, uint group, uint header) {
    uint header_bytes = affine_header_bytes(group, header);
    uint step_bytes = header_bytes + 16 * bits;
    device const uchar *source = weights + block_offset(row, column / 128, steps, step_bytes, shift);
    uint within = column % 128;
    uint chunk = within / 8;
    uint stored_chunk = (chunk % 2) * 8 + chunk / 2;
    uint bit = (within % 8) * bits;
    uint byte = header_bytes + stored_chunk * bits + bit / 8;
    uint code = uint(source[byte]);
    if (bit % 8 + bits > 8) {
        code |= uint(source[byte + 1]) << 8;
    }
    code = (code >> (bit % 8)) & ((1u << bits) - 1u);
    const float2 pair = affine_pair(source, within / group, header);
    return fma(pair.x, float(code), pair.y);
}


struct AffineGatherParams {
    uint tokens;
    uint steps;
    uint vocabulary;
    uint shift;
    uint bits;
    uint group;
    // `AFFINE_HEADER_*`
    uint header;
};

kernel void affine_rows_f32(device const uchar *weights [[buffer(0)]],
                            device const uint *tokens [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant AffineGatherParams &params [[buffer(3)]],
                            uint token [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    uint columns = params.steps * 128;
    uint row = tokens[token];
    if (row >= params.vocabulary) {
        return;
    }
    for (uint column = tid; column < columns; column += 256) {
        output[ulong(token) * columns + column] = affine_weight(
            weights, row, column, params.steps, params.shift, params.bits, params.group, params.header);
    }
}

// `affine_rows_f32`'s rows rounded once to bf16 (the bf16 activation road's stream, as MLX's bf16 embedding gives them)
kernel void affine_rows_bf16(device const uchar *weights [[buffer(0)]],
                             device const uint *tokens [[buffer(1)]],
                             device bfloat *output [[buffer(2)]],
                             constant AffineGatherParams &params [[buffer(3)]],
                             uint token [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    uint columns = params.steps * 128;
    uint row = tokens[token];
    if (row >= params.vocabulary) {
        return;
    }
    for (uint column = tid; column < columns; column += 256) {
        output[ulong(token) * columns + column] = bfloat(affine_weight(
            weights, row, column, params.steps, params.shift, params.bits, params.group, params.header));
    }
}

// ---------------------------------------------------------------------------------------------
// The resident BF16, MXFP4 and NVFP4 steps (ADR-0016 amendments; the Quark MXFP4 and the NVFP4
// profiles). All three are 256-element steps, rows interleaved by `group_shift` like every other
// resident layout, and every code and scale is the file's, only re-laid by the transcoder
// (`relay_bf16_step`, `relay_mxfp4_step`, `pack_nvfp4_row`). `fp_weight` is the one decode the
// matrix-vector, matrix-matrix and gather kernels below share, so the three agree bit for bit.
// ---------------------------------------------------------------------------------------------

constant uint FP_FORMAT_BF16 = 0;
constant uint FP_FORMAT_MXFP4 = 1;
constant uint FP_FORMAT_NVFP4 = 2;

constant uint FP_STEP_BYTES[3] = {512, 136, 144};
constant float E2M1_MAGNITUDE[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

// An OCP E2M1 code: a sign bit over magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
inline float e2m1_value(uint code) {
    float magnitude = E2M1_MAGNITUDE[code & 7u];
    return (code & 8u) != 0 ? -magnitude : magnitude;
}

// An unsigned E4M3 scale (the sign bit is clear; the transcoder refuses 0x7f): bias 7, three
// mantissa bits, subnormals below the smallest exponent.
inline float ue4m3_value(uint byte) {
    uint exponent = (byte >> 3) & 15u;
    float mantissa = float(byte & 7u);
    return exponent == 0 ? mantissa * 0.001953125f
                         : (1.0f + mantissa * 0.125f) * exp2(float(int(exponent) - 7));
}

// Element `e` (0..256) of one resident step.
template <uint Format>
inline float fp_step_weight(device const uchar *step, uint e) {
    uint group = e / 16;
    uint inside = e % 16;
    uint half_index = inside / 8;
    uint r = inside % 8;
    if (Format == FP_FORMAT_BF16) {
        uint index = e % 8;
        uint position = (index & 4u) | ((index & 1u) << 1) | ((index >> 1) & 1u);
        uint at = 256 * ((e / 8) % 2) + 16 * group + 2 * position;
        uint bits = uint(step[at]) | (uint(step[at + 1]) << 8);
        return as_type<float>(bits << 16);
    }
    uint codes_at = (Format == FP_FORMAT_MXFP4 ? 8u : 16u) + 64 * half_index + 4 * group + (r % 4);
    uint byte = uint(step[codes_at]);
    float code = e2m1_value(r < 4 ? (byte & 15u) : (byte >> 4));
    float scale = Format == FP_FORMAT_MXFP4 ? as_type<float>(uint(step[e / 32]) << 23)
                                            : ue4m3_value(uint(step[group]));
    return code * scale;
}

template <uint Format>
inline float fp_weight(device const uchar *weights, uint row, uint column, uint steps,
                       uint shift) {
    return fp_step_weight<Format>(
        weights + block_offset(row, column / 256, steps, FP_STEP_BYTES[Format], shift),
        column % 256);
}


struct FpRowsParams {
    uint tokens;
    uint blocks_per_row;
    uint vocabulary;
    uint group_shift;
};

template <uint Format>
kernel void fp_rows_f32(device const uchar *weights [[buffer(0)]],
                        device const uint *tokens [[buffer(1)]],
                        device float *output [[buffer(2)]],
                        constant FpRowsParams &params [[buffer(3)]],
                        uint token [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    uint row = tokens[token];
    if (row >= params.vocabulary) {
        return;
    }
    uint columns = params.blocks_per_row * 256;
    for (uint column = tid; column < columns; column += 256) {
        output[ulong(token) * columns + column] =
            fp_weight<Format>(weights, row, column, params.blocks_per_row, params.group_shift);
    }
}

#define FP_ROWS_INSTANCE(format, rows_name)                                                       \
    template [[host_name(rows_name)]] kernel void fp_rows_f32<format>(                            \
        device const uchar *weights [[buffer(0)]], device const uint *tokens [[buffer(1)]],       \
        device float *output [[buffer(2)]], constant FpRowsParams &params [[buffer(3)]],          \
        uint token [[threadgroup_position_in_grid]],                                              \
        uint tid [[thread_index_in_threadgroup]]);

FP_ROWS_INSTANCE(FP_FORMAT_BF16, "bf16_rows_f32")
FP_ROWS_INSTANCE(FP_FORMAT_MXFP4, "mxfp4_rows_f32")
FP_ROWS_INSTANCE(FP_FORMAT_NVFP4, "nvfp4_rows_f32")

inline float q4k_half(device const uchar *bytes) {
    ushort bits = ushort(uint(bytes[0]) | (uint(bytes[1]) << 8));
    return float(as_type<half>(bits));
}

// The 6-bit scale and minimum of sub-block j (0..7), unpacked from the twelve packed bytes.
inline uchar2 q4k_scale_min(device const uchar *packed, uint j) {
    if (j < 4) {
        return uchar2(packed[j] & 63, packed[j + 4] & 63);
    }
    return uchar2((packed[j + 4] & 15) | ((packed[j - 4] >> 6) << 4),
                  (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4));
}


// ---------------------------------------------------------------------------------------------
// q5_k_gemv_f32: output[row] = sum over k of W[row, k] * input[k], W in GGUF Q5_K.
//
// A Q5_K block covers 256 elements in 176 bytes:
//   [0..2)    d     fp16, scale of the sub-block scales
//   [2..4)    dmin  fp16, scale of the sub-block minima
//   [4..16)   twelve bytes packing eight 6-bit scales and eight 6-bit minima, as Q4_K
//   [16..48)  32 bytes of fifth bits: bit 2g of byte i is element 64g + i's, bit 2g + 1 element
//             64g + 32 + i's
//   [48..176) 128 bytes of low nibbles, as Q4_K's quants: group g (0..3) holds 32 bytes; the low
//             nibble of byte i is element 64g + i, the high nibble element 64g + 32 + i.
// Element value: d * scale[s] * q - dmin * min[s], q the five bits, s the 32-element sub-block.
// The same lane split as q4_k_gemv_f32: four blocks in flight, sixteen quant bytes and the sixteen
// fifth-bit bytes beside them per lane, each one 16-byte load. The interleaved layout (code 121,
// `group_shift` five) holds the blocks unchanged at other addresses.
// ---------------------------------------------------------------------------------------------

constant uint Q5K_BLOCK_BYTES = 176;


// ---------------------------------------------------------------------------------------------
// q6_k_gemv_f32: output[row] = sum over k of W[row, k] * input[k], W in GGUF Q6_K.
//
// A Q6_K block covers 256 elements in 210 bytes: 128 low-nibble bytes, 64 high-pair bytes, sixteen
// signed 8-bit scales, then the fp16 d. Half h (0..1) of the block holds elements 128h..128h+127;
// for i in 0..32 and quarter q in 0..4, element 128h + i + 32q is
//   d * scale[8h + i/16 + 2q] * (quant - 32), quant 6 bits assembled from low and high bytes.
// One SIMD group computes one row; lane i covers index i of both halves and all four quarters.
// ---------------------------------------------------------------------------------------------

constant uint Q6K_BLOCK_BYTES = 210;

struct GemvParams {
    uint rows;
    uint blocks_per_row;
    // As `block_offset`'s shift.
    uint group_shift;
};


// ---------------------------------------------------------------------------------------------
// q8_0_gemv_f32: a Q8_0 block is an fp16 d and 32 signed bytes; element i is d * q[i].
// One SIMD group computes one row; lane i covers element i of every block.
// ---------------------------------------------------------------------------------------------

constant uint Q80_BLOCK_BYTES = 34;


// ---------------------------------------------------------------------------------------------
// q8_step_gemv_f32: ADR-0016's resident Q8 (destination code 6). A 256-element step is 272 bytes:
// the eight fp16 scales of its eight 32-element blocks, then their 256 values, each stored XOR
// 0x80 (so the signed value is the stored byte minus 128). Rows are interleaved by `group_shift`.
// One SIMD group computes one row; lane i covers element i of every 32-element block, in the order
// `q8_0_gemv_f32` takes them, so the same weights give the same sum bit for bit.
// ---------------------------------------------------------------------------------------------

constant uint Q8_STEP_BYTES = 272;


// ---------------------------------------------------------------------------------------------
// Element-wise: SwiGLU (gate / (1 + exp(-gate)) * up) and the residual sum.
// ---------------------------------------------------------------------------------------------

struct CountParams {
    uint count;
};

template <typename S>
kernel void gated_silu_t(device const S *gate [[buffer(0)]],
                           device const S *up [[buffer(1)]],
                           device S *output [[buffer(2)]],
                           constant CountParams &params [[buffer(3)]],
                           uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        float g = float(gate[index]);
        output[index] = S((g / (1.0f + exp(-g))) * float(up[index]));
    }
}

#define GATED_SILU_INSTANCE(NAME, S)                                                                 \
    template [[host_name(NAME)]] kernel void gated_silu_t<S>(                                        \
        device const S *gate [[buffer(0)]], device const S *up [[buffer(1)]],                        \
        device S *output [[buffer(2)]], constant CountParams &params [[buffer(3)]],                  \
        uint index [[thread_position_in_grid]]);
GATED_SILU_INSTANCE("gated_silu_f32", float)
GATED_SILU_INSTANCE("gated_silu_bf16", bfloat)

kernel void residual_add_f32(device const float *left [[buffer(0)]],
                             device const float *right [[buffer(1)]],
                             device float *output [[buffer(2)]],
                             constant CountParams &params [[buffer(3)]],
                             uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        output[index] = left[index] + right[index];
    }
}

// ---------------------------------------------------------------------------------------------
// rotary_f32: rotates the first rotary_dim elements of every head of every row, in place, by a
// table of (cos, sin) pairs computed on the host: table[(row * pairs + pair) * 2 + {0, 1}].
// Pairing: split (pair p with p + pairs, as Qwen and NeoX lay it out) or adjacent (2p with 2p + 1).
// One thread per (row, head, pair).
// ---------------------------------------------------------------------------------------------

struct RotaryParams {
    uint rows;
    uint heads;
    uint head_width;
    uint pairs;
    uint adjacent;
};

kernel void rotary_f32(device float *values [[buffer(0)]],
                       device const float *table [[buffer(1)]],
                       constant RotaryParams &params [[buffer(2)]],
                       uint index [[thread_position_in_grid]]) {
    uint per_row = params.heads * params.pairs;
    if (index >= params.rows * per_row) {
        return;
    }
    uint row = index / per_row;
    uint head = (index % per_row) / params.pairs;
    uint pair = index % params.pairs;
    ulong entry = (ulong(row) * params.pairs + pair) * 2;
    float cosine = table[entry];
    float sine = table[entry + 1];
    device float *base = values + (ulong(row) * params.heads + head) * params.head_width;
    uint low_index = params.adjacent ? 2 * pair : pair;
    uint high_index = params.adjacent ? 2 * pair + 1 : pair + params.pairs;
    float low = base[low_index];
    float high = base[high_index];
    base[low_index] = low * cosine - high * sine;
    base[high_index] = low * sine + high * cosine;
}


// gemma4_rotary_f32: every head of every row turned by the host's angle table (`tenta_schedule::rotary`, two words a
// pair: cosine, sine), pair `p` the elements `p` and `p + pairs`, each product rounded before the sum as the CPU
// oracle's `rotate_halves` rounds it: no contraction into a fused multiply-add (`rotary_f32` keeps the dense models'
// own bits). A subnormal operand or result may be flushed to zero (the device's class, exact-or-flush).
kernel void gemma4_rotary_f32(device float *values [[buffer(0)]],
                              device const float *table [[buffer(1)]],
                              constant RotaryParams &params [[buffer(2)]],
                              uint index [[thread_position_in_grid]]) {
#pragma METAL fp contract(off)
    uint per_row = params.heads * params.pairs;
    if (index >= params.rows * per_row) {
        return;
    }
    uint row = index / per_row;
    uint head = (index % per_row) / params.pairs;
    uint pair = index % params.pairs;
    ulong entry = (ulong(row) * params.pairs + pair) * 2;
    float cosine = table[entry];
    float sine = table[entry + 1];
    device float *base = values + (ulong(row) * params.heads + head) * params.head_width;
    float low = base[pair];
    float high = base[pair + params.pairs];
    base[pair] = low * cosine - high * sine;
    base[pair + params.pairs] = high * cosine + low * sine;
}

// ---------------------------------------------------------------------------------------------
// chain_tokens_u32: a chained step's token taken from the pick the round before it wrote (ABI 44 group 41's
// `PREVIOUS_PICK`), the one program a chained step adds: row `r` of `tokens` becomes the token word of record
// `sources[r]` of `previous` (records of `record_words` words, the token first), where `sources[r]` is not
// `0xffffffff` (a token the host gave stays). A pick that is no token (`0xffffffff`, a row of nothing but NaN) or past
// the vocabulary reads token 0, so the step runs harmlessly and its collect answers the no-token record.
// ---------------------------------------------------------------------------------------------

struct ChainTokensParams {
    uint rows;
    uint vocabulary;
    uint record_words;
};

kernel void chain_tokens_u32(device uint *tokens [[buffer(0)]],
                             device const uint *sources [[buffer(1)]],
                             device const uint *previous [[buffer(2)]],
                             constant ChainTokensParams &params [[buffer(3)]],
                             uint row [[thread_position_in_grid]]) {
    if (row >= params.rows) {
        return;
    }
    const uint source = sources[row];
    if (source == 0xffffffffu) {
        return;
    }
    const uint token = previous[ulong(source) * params.record_words];
    tokens[row] = token < params.vocabulary ? token : 0u;
}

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
// One element of a resident row: element `column` of row `row` in the Q8 step, Q4_K or Q6_K layout,
// `steps` blocks a row, rows interleaved by `shift` (`block_offset`). The gathers below and the Stream
// program's expert products (stream.metal) read a weight through these alone, so they agree bit for bit.
// ---------------------------------------------------------------------------------------------

inline float q8_step_weight(device const uchar *weights, uint row, uint column, uint steps, uint shift) {
    uint inside = column % 256;
    device const uchar *block = weights + block_offset(row, column / 256, steps, Q8_STEP_BYTES, shift);
    float scale = q4k_half(block + 2 * (inside / 32));
    return scale * float(int(block[16 + inside]) - 128);
}

inline float q4k_weight(device const uchar *weights, uint row, uint column, uint steps, uint shift) {
    uint element = column % 256;
    uint quant_group = element / 64;
    uint half_index = (element / 32) % 2;
    uint index = element % 32;
    device const uchar *block = weights + block_offset(row, column / 256, steps, Q4K_BLOCK_BYTES, shift);
    uchar2 scale_min = q4k_scale_min(block + 4, 2 * quant_group + half_index);
    float scale = q4k_half(block) * float(scale_min.x);
    float minimum = q4k_half(block + 2) * float(scale_min.y);
    uint byte = block[16 + 32 * quant_group + index];
    uint quant = half_index == 0 ? (byte & 15) : (byte >> 4);
    return scale * float(quant) - minimum;
}

inline float q6k_weight(device const uchar *weights, uint row, uint column, uint steps, uint shift) {
    uint element = column % 256;
    uint h = element / 128;
    uint quarter = (element % 128) / 32;
    uint i = element % 32;
    device const uchar *block = weights + block_offset(row, column / 256, steps, Q6K_BLOCK_BYTES, shift);
    uint low = block[64 * h + i + (quarter % 2) * 32];
    uint high = block[128 + 32 * h + i];
    uint quant = (quarter < 2 ? (low & 15) : (low >> 4)) | (((high >> (2 * quarter)) & 3) << 4);
    device const char *scales = (device const char *)(block + 192);
    float scale = q4k_half(block + 208) * float(scales[8 * h + i / 16 + 2 * quarter]);
    return scale * float(int(quant) - 32);
}

// ---------------------------------------------------------------------------------------------
// q4_k_rows_f32 / q6_k_rows_f32: dequantise the rows named by `tokens` into f32 rows (the
// embedding gather). One threadgroup of 256 threads per token; thread t writes element t of
// every block of the row.
// ---------------------------------------------------------------------------------------------

struct RowsParams {
    uint tokens;
    uint blocks_per_row;
    uint vocabulary;
    // log2 of the rows a group holds its blocks together for: zero is row after row, five is ADR-0016's interleaved layout (`block_offset`).
    uint group_shift;
};

kernel void q8_step_rows_f32(device const uchar *weights [[buffer(0)]],
                            device const uint *tokens [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant RowsParams &params [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
    uint row = tokens[group];
    if (row >= params.vocabulary) {
        return;
    }
    uint columns = params.blocks_per_row * 256;
    for (uint column = thread_index; column < columns; column += 256) {
        output[ulong(group) * columns + column] =
            q8_step_weight(weights, row, column, params.blocks_per_row, params.group_shift);
    }
}

kernel void q4_k_rows_f32(device const uchar *weights [[buffer(0)]],
                          device const uint *tokens [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant RowsParams &params [[buffer(3)]],
                          uint token [[threadgroup_position_in_grid]],
                          uint element [[thread_index_in_threadgroup]]) {
    uint row = tokens[token];
    if (row >= params.vocabulary) {
        return;
    }
    device float *destination = output + ulong(token) * params.blocks_per_row * 256;
    for (uint b = 0; b < params.blocks_per_row; ++b) {
        destination[256 * b + element] =
            q4k_weight(weights, row, 256 * b + element, params.blocks_per_row, params.group_shift);
    }
}

kernel void q5_k_rows_f32(device const uchar *weights [[buffer(0)]],
                          device const uint *tokens [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant RowsParams &params [[buffer(3)]],
                          uint token [[threadgroup_position_in_grid]],
                          uint element [[thread_index_in_threadgroup]]) {
    uint row = tokens[token];
    if (row >= params.vocabulary) {
        return;
    }
    uint quant_group = element / 64;
    uint half_index = (element / 32) % 2;
    uint index = element % 32;
    device float *destination = output + ulong(token) * params.blocks_per_row * 256;
    for (uint b = 0; b < params.blocks_per_row; ++b) {
        device const uchar *block = weights + block_offset(row, b, params.blocks_per_row,
                                                           Q5K_BLOCK_BYTES, params.group_shift);
        uchar2 scale_min = q4k_scale_min(block + 4, 2 * quant_group + half_index);
        float scale = q4k_half(block) * float(scale_min.x);
        float minimum = q4k_half(block + 2) * float(scale_min.y);
        uint byte = block[48 + 32 * quant_group + index];
        uint nibble = half_index == 0 ? (byte & 15) : (byte >> 4);
        uint fifth = (uint(block[16 + index]) >> (2 * quant_group + half_index)) & 1;
        destination[256 * b + element] = scale * float(nibble | (fifth << 4)) - minimum;
    }
}

kernel void q6_k_rows_f32(device const uchar *weights [[buffer(0)]],
                          device const uint *tokens [[buffer(1)]],
                          device float *output [[buffer(2)]],
                          constant RowsParams &params [[buffer(3)]],
                          uint token [[threadgroup_position_in_grid]],
                          uint element [[thread_index_in_threadgroup]]) {
    uint row = tokens[token];
    if (row >= params.vocabulary) {
        return;
    }
    device float *destination = output + ulong(token) * params.blocks_per_row * 256;
    for (uint b = 0; b < params.blocks_per_row; ++b) {
        destination[256 * b + element] =
            q6k_weight(weights, row, 256 * b + element, params.blocks_per_row, params.group_shift);
    }
}

// ---------------------------------------------------------------------------------------------
// attention_f32: causal scaled dot-product attention of `tokens` query rows against a cache. The
// host runs it for one row (decode) and runs attention_prefill_f32 for more; it still computes
// several rows correctly, which the paired timing harness relies on.
// query [token][query_heads][width]; keys and values [position][kv_heads][width]; output like
// query.
// Query row t sits at position history + t and attends to positions 0 ..= history + t; decode is
// one row. Query head h reads key head h / (query_heads / kv_heads). Scores are multiplied by
// `scale`, which the host supplies (1 / sqrt(width) for the reference models).
//
// One threadgroup per (query head, query row). Each SIMD group walks the positions p = s, s + S,
// ... with an online softmax (running maximum, running denominator, running weighted sum, lanes
// over the width); the S partial results merge at the end. width is at most 256: eight elements
// per lane.
// ---------------------------------------------------------------------------------------------

constant uint ATTENTION_MAX_WIDTH = 256;
constant uint ATTENTION_MAX_SIMD_GROUPS = 8;

struct AttentionParams {
    uint query_heads;
    uint kv_heads;
    uint width;
    uint history;
    float scale;
    uint tokens;
};

// The paged form's parameters: the same, and the positions in one cache block.
struct PagedAttentionParams {
    uint query_heads;
    uint kv_heads;
    uint width;
    uint history;
    float scale;
    uint tokens;
    uint block_positions;
};

// Where a cache position's row is. The contiguous cache keeps position p at row p; the paged
// cache keeps it in block table[p / block_positions], at its offset within the block. The host
// checks every table entry against the cache's block count before it dispatches.
struct ContiguousCache {
    ulong row(uint position) const { return ulong(position); }
};

struct PagedCache {
    device const uint *table;
    uint block_positions;
    ulong row(uint position) const {
        return ulong(table[position / block_positions]) * block_positions
               + position % block_positions;
    }
};

// ---------------------------------------------------------------------------------------------
// The FP8 cache (ADR-0050, role kv-cache-key / kv-cache-value). A row of a cache is one byte an
// element, E4M3 (1 sign, 4 exponent, 3 mantissa bits, bias 7, no infinity, 0x7F / 0xFF unused),
// under one f32 scale a position and key head: scale = max |x| / 448 over the head's `width`
// elements, code = round-to-nearest-even(x / scale) after a clamp to +-448. A block of
// block_positions positions is [codes: position-major rows of kv_heads * width bytes]
// [scales: position-major, kv_heads f32 a position], so a block is one self-contained byte range
// and a copy of whole blocks (a prefix handle, a swap) needs to know nothing of the format.
// ---------------------------------------------------------------------------------------------

inline float e4m3_to_float(uint code) {
    uint exponent = (code >> 3) & 15u;
    uint mantissa = code & 7u;
    float magnitude = exponent == 0u
                          ? float(mantissa) * (1.0f / 512.0f)
                          : as_type<float>(((exponent + 120u) << 23) | (mantissa << 20));
    return (code & 0x80u) != 0u ? -magnitude : magnitude;
}

// The code of `y` (finite), clamped to +-448 and rounded to nearest, ties to even. Below 2^-6 the
// step is 2^-9 (the subnormals); above it the float's top mantissa bits are rounded in place, so a
// carry out of the mantissa moves to the exponent as it should.
inline uint e4m3_from_float(float y) {
    float magnitude = min(fabs(y), 448.0f);
    uint sign = (as_type<uint>(y) >> 24) & 0x80u;
    uint code;
    if (magnitude < 0.015625f) {
        code = uint(rint(magnitude * 512.0f));
    } else {
        uint bits = as_type<uint>(magnitude);
        code = ((bits + 0x7FFFFu + ((bits >> 20) & 1u)) >> 20) - (120u << 3);
    }
    return min(code, 0x7Eu) | sign;
}

// One row of one key head, as an attention kernel reads it: `at(column)` is the element as a
// float. The half and float readers are `float(p[column])`, the instructions the kernels always
// ran; the FP8 reader is the code's value times the row's scale.
template <typename Element>
struct ElementRef {
    device const Element *p;
    float at(uint column) const { return float(p[column]); }
};

struct Fp8Ref {
    device const uchar *p;
    float scale;
    float at(uint column) const { return e4m3_to_float(p[column]) * scale; }
};

// A cache of `Element`s (float or half) addressed by `Cache`: the key and value rows of a position
// and key head.
template <typename Element, typename Cache>
struct ElementRows {
    using Ref = ElementRef<Element>;
    using KeyRef = Ref;
    using ValueRef = Ref;
    device const Element *keys;
    device const Element *values;
    Cache cache;
    ulong stride;
    uint width;
    Ref key(uint position, uint kv_head) const {
        return Ref{keys + cache.row(position) * stride + ulong(kv_head) * width};
    }
    Ref value(uint position, uint kv_head) const {
        return Ref{values + cache.row(position) * stride + ulong(kv_head) * width};
    }
    // The key and the value row of one position, the cache's row looked up once.
    void both(uint position, uint kv_head, thread KeyRef &k, thread ValueRef &v) const {
        ulong at = cache.row(position) * stride + ulong(kv_head) * width;
        k = Ref{keys + at};
        v = Ref{values + at};
    }
    // Eight halves of a key (or value) row from column 8 * column8, for the matrix kernels.
    uint4 key8(uint position, uint kv_head, uint column8) const {
        return *(device const uint4 *)(keys + cache.row(position) * stride + ulong(kv_head) * width
                                       + column8 * 8);
    }
    uint4 value8(uint position, uint kv_head, uint column8) const {
        return *(device const uint4 *)(values + cache.row(position) * stride
                                       + ulong(kv_head) * width + column8 * 8);
    }
};

// The FP8 paged cache described above.
struct Fp8Rows {
    using Ref = Fp8Ref;
    using KeyRef = Ref;
    using ValueRef = Ref;
    device const uchar *keys;
    device const uchar *values;
    device const uint *table;
    uint block_positions;
    uint kv_heads;
    uint width;
    ulong block_bytes() const {
        return ulong(block_positions) * (ulong(kv_heads) * width + ulong(kv_heads) * 4);
    }
    Ref at(device const uchar *plane, uint position, uint kv_head) const {
        ulong base = ulong(table[position / block_positions]) * block_bytes();
        ulong offset = position % block_positions;
        ulong row_elements = ulong(kv_heads) * width;
        float scale = *(device const float *)(plane + base + ulong(block_positions) * row_elements
                                              + (offset * kv_heads + kv_head) * 4);
        return Ref{plane + base + offset * row_elements + ulong(kv_head) * width, scale};
    }
    void both(uint position, uint kv_head, thread KeyRef &k, thread ValueRef &v) const {
        k = at(keys, position, kv_head);
        v = at(values, position, kv_head);
    }
    Ref key(uint position, uint kv_head) const { return at(keys, position, kv_head); }
    Ref value(uint position, uint kv_head) const { return at(values, position, kv_head); }
    uint4 expand8(Ref ref, uint column8) const {
        uint2 raw = *(device const uint2 *)(ref.p + column8 * 8);
        uint4 packed;
        for (uint i = 0; i < 4; ++i) {
            uint word = raw[i / 2] >> (16 * (i % 2));
            half low = half(e4m3_to_float(word & 0xFFu) * ref.scale);
            half high = half(e4m3_to_float((word >> 8) & 0xFFu) * ref.scale);
            packed[i] = uint(as_type<ushort>(low)) | (uint(as_type<ushort>(high)) << 16);
        }
        return packed;
    }
    uint4 key8(uint position, uint kv_head, uint column8) const {
        return expand8(key(position, kv_head), column8);
    }
    uint4 value8(uint position, uint kv_head, uint column8) const {
        return expand8(value(position, kv_head), column8);
    }
};

// The paged rows of a kernel whose cache buffers arrive as bytes, by cache format: 0 half, 1 FP8.
template <int FORMAT>
struct PagedRows;

template <>
struct PagedRows<0> {
    using Type = ElementRows<half, PagedCache>;
    static Type make(device const uchar *keys, device const uchar *values, device const uint *table,
                     uint block_positions, uint kv_heads, uint width) {
        return Type{(device const half *)keys, (device const half *)values,
                    PagedCache{table, block_positions}, ulong(kv_heads) * width, width};
    }
};

template <>
struct PagedRows<1> {
    using Type = Fp8Rows;
    static Type make(device const uchar *keys, device const uchar *values, device const uint *table,
                     uint block_positions, uint kv_heads, uint width) {
        return Type{keys, values, table, block_positions, kv_heads, width};
    }
};

// One decode query row, read from `query`, attended over the cache `rows` (floats, halves or FP8
// codes; the arithmetic is float in every case). The body of attention_f32, attention_paged_f16
// and attention_paged_fp8: the same instructions, so the first two agree bit for bit on equal
// values.
template <typename Rows>
static void attention_decode(device const float *query,
                             Rows rows,
                             device float *output,
                             uint query_heads,
                             uint kv_heads,
                             uint width,
                             uint history,
                             float scale,
                             uint2 group,
                             uint lane,
                             uint simd_group,
                             uint simd_groups,
                             threadgroup float *partial_sums,
                             threadgroup float *partial_maxima,
                             threadgroup float *partial_denominators) {
    uint head = group.x;
    uint token = group.y;
    uint positions = history + token + 1;
    uint per_lane = (width + 31) / 32;
    uint kv_head = head / (query_heads / kv_heads);
    ulong row = ulong(token) * query_heads + head;
    device const float *q = query + row * width;

    float q_lane[8];
    float accumulated[8];
    for (uint e = 0; e < 8; ++e) {
        uint column = lane + 32 * e;
        q_lane[e] = (e < per_lane && column < width) ? q[column] : 0.0f;
        accumulated[e] = 0.0f;
    }
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint position = simd_group; position < positions; position += simd_groups) {
        typename Rows::KeyRef k;
        typename Rows::ValueRef v;
        rows.both(position, kv_head, k, v);
        float dot = 0.0f;
        for (uint e = 0; e < per_lane; ++e) {
            uint column = lane + 32 * e;
            if (column < width) {
                dot += q_lane[e] * k.at(column);
            }
        }
        float score = simd_sum(dot) * scale;
        float next_maximum = max(maximum, score);
        float rescale = exp(maximum - next_maximum);
        float weight = exp(score - next_maximum);
        denominator = denominator * rescale + weight;
        for (uint e = 0; e < per_lane; ++e) {
            uint column = lane + 32 * e;
            float value = column < width ? v.at(column) : 0.0f;
            accumulated[e] = accumulated[e] * rescale + weight * value;
        }
        maximum = next_maximum;
    }
    for (uint e = 0; e < per_lane; ++e) {
        uint column = lane + 32 * e;
        if (column < width) {
            partial_sums[simd_group * ATTENTION_MAX_WIDTH + column] = accumulated[e];
        }
    }
    if (lane == 0) {
        partial_maxima[simd_group] = maximum;
        partial_denominators[simd_group] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float overall = -INFINITY;
        for (uint s = 0; s < simd_groups; ++s) {
            overall = max(overall, partial_maxima[s]);
        }
        float total = 0.0f;
        float factors[ATTENTION_MAX_SIMD_GROUPS];
        for (uint s = 0; s < simd_groups; ++s) {
            // A SIMD group that saw no position has maximum -inf, and exp(-inf) is zero.
            factors[s] = exp(partial_maxima[s] - overall);
            total += partial_denominators[s] * factors[s];
        }
        device float *destination = output + row * width;
        for (uint e = 0; e < per_lane; ++e) {
            uint column = lane + 32 * e;
            if (column < width) {
                float sum = 0.0f;
                for (uint s = 0; s < simd_groups; ++s) {
                    sum += partial_sums[s * ATTENTION_MAX_WIDTH + column] * factors[s];
                }
                destination[column] = sum / total;
            }
        }
    }
}

kernel void attention_f32(device const float *query [[buffer(0)]],
                          device const float *keys [[buffer(1)]],
                          device const float *values [[buffer(2)]],
                          device float *output [[buffer(3)]],
                          constant AttentionParams &params [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]],
                          uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial_sums[ATTENTION_MAX_SIMD_GROUPS * ATTENTION_MAX_WIDTH];
    threadgroup float partial_maxima[ATTENTION_MAX_SIMD_GROUPS];
    threadgroup float partial_denominators[ATTENTION_MAX_SIMD_GROUPS];
    ElementRows<float, ContiguousCache> rows = {keys, values, ContiguousCache{},
                                                ulong(params.kv_heads) * params.width,
                                                params.width};
    attention_decode(query, rows, output, params.query_heads, params.kv_heads, params.width,
                     params.history, params.scale, group, lane, simd_group, simd_groups,
                     partial_sums, partial_maxima, partial_denominators);
}

// ---------------------------------------------------------------------------------------------
// dflash_conv_f32: the DFlash drafter's two-tap per-token convolution (TF-P02-021, TF-P02-096).
//   out[r, c] = (w[c][0] + d0[r, g]) * x[r - 1, c] + (w[c][1] + d1[r, g]) * x[r, c],  g = c >> shift
// w holds [previous, current] per channel; the coefficients of row r are the `stride` floats at
// coef[r * stride + side_offset .. ]: entry g adds to the current tap (d1), entry groups + g to the
// previous one (d0). The previous row is the input's row r - 1, and zero at the first row of each
// block (r & block_mask == 0): no carry between blocks. `out` must not alias `x`.
// ---------------------------------------------------------------------------------------------

struct DflashConvParams {
    uint rows;
    uint channels;
    uint stride;
    uint groups;
    uint side_offset;
    uint block_mask;
    uint group_shift;
};

kernel void dflash_conv_f32(device const float *x [[buffer(0)]],
                            device const float *taps [[buffer(1)]],
                            device const float *coef [[buffer(2)]],
                            device float *out [[buffer(3)]],
                            constant DflashConvParams &params [[buffer(4)]],
                            uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.channels) {
        return;
    }
    uint row = index / params.channels;
    uint channel = index % params.channels;
    uint group = channel >> params.group_shift;
    device const float *coefficients = coef + ulong(row) * params.stride + params.side_offset;
    float current = coefficients[group];
    float previous = coefficients[params.groups + group];
    float before = (row & params.block_mask) == 0
                       ? 0.0f
                       : x[ulong(row - 1) * params.channels + channel];
    out[index] = (taps[2 * channel] + previous) * before
                 + (taps[2 * channel + 1] + current) * x[index];
}

// ---------------------------------------------------------------------------------------------
// The DSpine drafter's code bridge (TF-P02-104; `tenta_reference::dspine::bridge_read`,
// `bridge_code`, `bridge_message`, `bridge_finish` are the definitions). Every kernel reads its own
// row (and, for the message, the row before it in the same draft block) and nothing else, so a
// row's bits are the same alone and beside any other rows.
//
// dspine_row_scale_f32: one threadgroup of DSPINE_ROW_THREADS a row. The sum of squares in one
// order: thread t adds x[t], x[t + 256], ... by fused multiply-add in ascending index, each SIMD
// group folds its 32 sums by the xor butterfly 16, 8, 4, 2, 1, and the eight group sums are added
// in ascending order. norm = sqrt(max(sum * inverse, FLT_MIN)), out = x * (scale * (1 / (norm +
// epsilon))), the norm kept a row. inverse = 1 / width and scale = 1 is the bridge's read (the
// norm is its rms); inverse = 1 and scale = sqrt(width) is the code, whose first row of every
// `block` rows (block > 0) is instead the anchor's code `anchors[row / block]`, copied.
// ---------------------------------------------------------------------------------------------

constant uint DSPINE_ROW_THREADS = 256;

struct DspineRowScaleParams {
    uint width;
    float inverse;
    float epsilon;
    float scale;
    uint block;
};

kernel void dspine_row_scale_f32(device const float *input [[buffer(0)]],
                                 device const float *anchors [[buffer(1)]],
                                 device float *output [[buffer(2)]],
                                 device float *norms [[buffer(3)]],
                                 constant DspineRowScaleParams &params [[buffer(4)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[DSPINE_ROW_THREADS / 32];
    const uint width = params.width;
    device float *y = output + ulong(row) * width;
    if (params.block != 0 && row % params.block == 0) {
        device const float *code = anchors + ulong(row / params.block) * width;
        for (uint column = thread_index; column < width; column += DSPINE_ROW_THREADS) {
            y[column] = code[column];
        }
        return;
    }
    device const float *x = input + ulong(row) * width;
    float sum = 0.0f;
    for (uint column = thread_index; column < width; column += DSPINE_ROW_THREADS) {
        const float value = x[column];
        sum = fma(value, value, sum);
    }
    sum += simd_shuffle_xor(sum, ushort(16));
    sum += simd_shuffle_xor(sum, ushort(8));
    sum += simd_shuffle_xor(sum, ushort(4));
    sum += simd_shuffle_xor(sum, ushort(2));
    sum += simd_shuffle_xor(sum, ushort(1));
    if (lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = partial[0];
    for (uint group = 1; group < DSPINE_ROW_THREADS / 32; ++group) {
        total += partial[group];
    }
    const float mean = total * params.inverse;
    const float norm = sqrt(mean < FLT_MIN ? FLT_MIN : mean);  // a NaN stays NaN (library `max` drops it)
    const float factor = params.scale * (1.0f / (norm + params.epsilon));
    for (uint column = thread_index; column < width; column += DSPINE_ROW_THREADS) {
        y[column] = x[column] * factor;
    }
    if (thread_index == 0) {
        norms[row] = norm;
    }
}

// dspine_message_f32: one thread an element of `rows` rows of `rank`: row t of a draft block of
// `block` rows takes sigmoid((q_t + s_{t-1}) + b) * v_{t-1} from the packed rows [q; s; v]
// (3 rank wide), sigmoid(x) = 1 / (1 + exp(-x)); a block's first row takes zero.
struct DspineMessageParams {
    uint rows;
    uint rank;
    uint block;
};

kernel void dspine_message_f32(device const float *packed [[buffer(0)]],
                               device const float *bias [[buffer(1)]],
                               device float *output [[buffer(2)]],
                               constant DspineMessageParams &params [[buffer(3)]],
                               uint index [[thread_position_in_grid]]) {
    const uint rank = params.rank;
    if (index >= params.rows * rank) {
        return;
    }
    const uint row = index / rank;
    const uint column = index % rank;
    if (row % params.block == 0) {
        output[index] = 0.0f;
        return;
    }
    const ulong at = ulong(row) * 3 * rank;
    const ulong before = at - 3 * ulong(rank);
    const float x = (packed[at + column] + packed[before + rank + column]) + bias[column];
    const float gate = 1.0f / (1.0f + exp(-x));
    output[index] = gate * packed[before + 2 * rank + column];
}

// dspine_finish_f32: one thread an element of `rows` rows of `width`: out = fma(norms[row],
// delta, residual), a draft block's first row the residual itself.
struct DspineFinishParams {
    uint rows;
    uint width;
    uint block;
};

kernel void dspine_finish_f32(device const float *residual [[buffer(0)]],
                              device const float *delta [[buffer(1)]],
                              device const float *norms [[buffer(2)]],
                              device float *output [[buffer(3)]],
                              constant DspineFinishParams &params [[buffer(4)]],
                              uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.width) {
        return;
    }
    const uint row = index / params.width;
    output[index] = row % params.block == 0 ? residual[index]
                                            : fma(norms[row], delta[index], residual[index]);
}

// dspine_top16_f32: each row's sixteen largest values over one slice of the row, by the greedy
// pick's order (`pick_rows_key`: the bits' sign-magnitude key, both zeros one key, a NaN skipped;
// the larger key first, then the lower index). One threadgroup of DSPINE_TOP_THREADS a (slice,
// row): each thread keeps its strided elements' sixteen best in registers, then the threads' lists
// are merged pairwise in threadgroup memory, seven levels. The order is total over (key, index) and
// every element is in one list, so the sixteen, their indices and their bits do not depend on how
// the lists are merged, how many rows the grid holds or which slice ran first. The slice's record
// is `ids[(row * slices + slice) * 16 ..]` and the elements' bits beside it, the best first;
// PICK_NONE fills the places of a slice with fewer than sixteen numbers.
constant uint DSPINE_TOP = 16;
constant uint DSPINE_TOP_THREADS = 128;

struct DspineTopParams {
    uint rows;
    uint width;
    uint slice;
    uint slices;
};

kernel void dspine_top16_f32(device const uint *values [[buffer(0)]],
                             device uint *ids [[buffer(1)]],
                             device uint *bits [[buffer(2)]],
                             constant DspineTopParams &params [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint local [[thread_index_in_threadgroup]]) {
    threadgroup int staged_keys[DSPINE_TOP_THREADS * DSPINE_TOP];
    threadgroup uint staged_at[DSPINE_TOP_THREADS * DSPINE_TOP];
    threadgroup uint staged_bits[DSPINE_TOP_THREADS * DSPINE_TOP];
    const uint slice = group.x;
    const uint row = group.y;
    if (row >= params.rows || slice >= params.slices) {
        return;
    }
    const uint start = slice * params.slice;
    const uint end = min(start + params.slice, params.width);
    device const uint *line = values + ulong(row) * params.width;
    int keys[DSPINE_TOP];
    uint at[DSPINE_TOP];
    uint held[DSPINE_TOP];
    for (uint k = 0; k < DSPINE_TOP; ++k) {
        keys[k] = 0;
        at[k] = PICK_NONE;
        held[k] = 0u;
    }
    for (uint i = start + local; i < end; i += DSPINE_TOP_THREADS) {
        const uint element = line[i];
        if ((element & 0x7fffffffu) > 0x7f800000u) {
            continue;
        }
        const int key = pick_rows_key(element);
        if (!pick_rows_beats(key, i, keys[DSPINE_TOP - 1], at[DSPINE_TOP - 1])) {
            continue;
        }
        uint k = DSPINE_TOP - 1;
        while (k > 0 && pick_rows_beats(key, i, keys[k - 1], at[k - 1])) {
            keys[k] = keys[k - 1];
            at[k] = at[k - 1];
            held[k] = held[k - 1];
            --k;
        }
        keys[k] = key;
        at[k] = i;
        held[k] = element;
    }
    for (uint k = 0; k < DSPINE_TOP; ++k) {
        staged_keys[local * DSPINE_TOP + k] = keys[k];
        staged_at[local * DSPINE_TOP + k] = at[k];
        staged_bits[local * DSPINE_TOP + k] = held[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint half_count = DSPINE_TOP_THREADS / 2; half_count > 0; half_count >>= 1) {
        if (local < half_count) {
            const uint left = local * DSPINE_TOP;
            const uint right = (local + half_count) * DSPINE_TOP;
            uint a = 0;
            uint b = 0;
            for (uint k = 0; k < DSPINE_TOP; ++k) {
                const bool take_left = pick_rows_beats(staged_keys[left + a], staged_at[left + a],
                                                       staged_keys[right + b], staged_at[right + b]);
                const uint from = take_left ? left + a : right + b;
                keys[k] = staged_keys[from];
                at[k] = staged_at[from];
                held[k] = staged_bits[from];
                a += take_left ? 1u : 0u;
                b += take_left ? 0u : 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (local < half_count) {
            for (uint k = 0; k < DSPINE_TOP; ++k) {
                staged_keys[local * DSPINE_TOP + k] = keys[k];
                staged_at[local * DSPINE_TOP + k] = at[k];
                staged_bits[local * DSPINE_TOP + k] = held[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (local < DSPINE_TOP) {
        const ulong record = (ulong(row) * params.slices + slice) * DSPINE_TOP + local;
        ids[record] = staged_at[local];
        bits[record] = staged_bits[local];
    }
}

// dspine_append_f16: `rows` rows of f32 keys and values (`width` wide) written, as halves, to the
// rows of a layer's rings that `targets` names (a row of the rings' buffer; 0xffffffff: the row is
// not appended). One thread an element of both.
struct DspineAppendParams {
    uint rows;
    uint width;
};

kernel void dspine_append_f16(device const float *keys [[buffer(0)]],
                              device const float *values [[buffer(1)]],
                              device const uint *targets [[buffer(2)]],
                              device half *key_rings [[buffer(3)]],
                              device half *value_rings [[buffer(4)]],
                              constant DspineAppendParams &params [[buffer(5)]],
                              uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.width) {
        return;
    }
    const uint row = index / params.width;
    const uint target = targets[row];
    if (target == 0xffffffffu) {
        return;
    }
    const ulong at = ulong(target) * params.width + index % params.width;
    key_rings[at] = half(keys[index]);
    value_rings[at] = half(values[index]);
}

// dflash_append_f16: rows of f32 keys or values appended to a seat's f16 ring at physical row
// `first`: out[(first + r) * width + c] = half(in[r * width + c]).
struct DflashAppendParams {
    uint rows;
    uint width;
    uint first;
};

kernel void dflash_append_f16(device const float *source [[buffer(0)]],
                              device half *ring [[buffer(1)]],
                              constant DflashAppendParams &params [[buffer(2)]],
                              uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.width) {
        return;
    }
    ring[ulong(params.first) * params.width + index] = half(source[index]);
}

// ---------------------------------------------------------------------------------------------
// dflash_attention_f16: the drafter's attention for one block of `block` rows at logical positions
// first .. first + block - 1 over the seat's ring of f16 keys and values (one row of kv_heads *
// width halves a physical position; physical = logical - base). Row i (logical q = first + i) sees
// every key j (logical) with base <= j < first + block, q - j <= behind and j - q <= ahead, the
// block's own keys included: an earlier drafter's non-causal radius is behind = ahead = radius, a
// causal sliding layer's window ahead = 0, a layer with no mask both 0xffffffff. Scale
// 1/sqrt(width). One threadgroup per (key-value head, row) answers every query head of its group
// (h / (heads / kv_heads) == the key-value head), so a key and a value are read once for all of
// them: its SIMD groups take positions in turn and merge through threadgroup memory, each SIMD
// group combining the heads `h % simd_groups == simd_group`. At most DFLASH_GROUP_MOST query heads
// a group and DFLASH_WIDTH_MOST a head.
// ---------------------------------------------------------------------------------------------

constant uint DFLASH_GROUP_MOST = 8;
constant uint DFLASH_WIDTH_MOST = 128;
constant uint DFLASH_SIMD_GROUPS = 4;

struct DflashAttentionParams {
    uint heads;
    uint kv_heads;
    uint width;
    uint first;
    uint block;
    uint behind;
    uint ahead;
    uint base;
    float scale;
};

kernel void dflash_attention_f16(device const float *query [[buffer(0)]],
                                 device const half *keys [[buffer(1)]],
                                 device const half *values [[buffer(2)]],
                                 device float *output [[buffer(3)]],
                                 constant DflashAttentionParams &params [[buffer(4)]],
                                 uint2 group [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial_sums[DFLASH_SIMD_GROUPS * DFLASH_GROUP_MOST * DFLASH_WIDTH_MOST];
    threadgroup float partial_maxima[DFLASH_SIMD_GROUPS * DFLASH_GROUP_MOST];
    threadgroup float partial_denominators[DFLASH_SIMD_GROUPS * DFLASH_GROUP_MOST];
    const uint kv_head = group.x;
    const uint row_index = group.y;
    const uint width = params.width;
    const uint per_lane = (width + 31) / 32;
    const uint heads_a_group = params.heads / params.kv_heads;
    const ulong stride = ulong(params.kv_heads) * width;
    const uint logical = params.first + row_index;
    const uint last = params.first + params.block - 1;
    const uint low_logical = logical > params.behind ? logical - params.behind : 0;
    const uint high_logical = params.ahead < last - logical ? logical + params.ahead : last;
    const uint low = low_logical > params.base ? low_logical - params.base : 0;
    const uint high = high_logical - params.base;

    float q_lane[DFLASH_GROUP_MOST][4];
    float accumulated[DFLASH_GROUP_MOST][4];
    float maximum[DFLASH_GROUP_MOST];
    float denominator[DFLASH_GROUP_MOST];
    for (uint g = 0; g < DFLASH_GROUP_MOST; ++g) {
        const uint head = kv_head * heads_a_group + g;
        device const float *q = query + (ulong(row_index) * params.heads + head) * width;
        for (uint e = 0; e < 4; ++e) {
            uint column = lane + 32 * e;
            q_lane[g][e] = (g < heads_a_group && e < per_lane && column < width) ? q[column] : 0.0f;
            accumulated[g][e] = 0.0f;
        }
        maximum[g] = -INFINITY;
        denominator[g] = 0.0f;
    }
    for (uint position = low + simd_group; position <= high; position += simd_groups) {
        device const half *k = keys + ulong(position) * stride + ulong(kv_head) * width;
        device const half *v = values + ulong(position) * stride + ulong(kv_head) * width;
        float k_lane[4];
        float v_lane[4];
        for (uint e = 0; e < 4; ++e) {
            uint column = lane + 32 * e;
            bool inside = e < per_lane && column < width;
            k_lane[e] = inside ? float(k[column]) : 0.0f;
            v_lane[e] = inside ? float(v[column]) : 0.0f;
        }
        for (uint g = 0; g < DFLASH_GROUP_MOST; ++g) {
            if (g >= heads_a_group) {
                break;
            }
            float dot = 0.0f;
            for (uint e = 0; e < 4; ++e) {
                dot += q_lane[g][e] * k_lane[e];
            }
            float score = simd_sum(dot) * params.scale;
            float next_maximum = max(maximum[g], score);
            float rescale = exp(maximum[g] - next_maximum);
            float weight = exp(score - next_maximum);
            denominator[g] = denominator[g] * rescale + weight;
            for (uint e = 0; e < 4; ++e) {
                accumulated[g][e] = accumulated[g][e] * rescale + weight * v_lane[e];
            }
            maximum[g] = next_maximum;
        }
    }
    for (uint g = 0; g < heads_a_group; ++g) {
        for (uint e = 0; e < per_lane; ++e) {
            uint column = lane + 32 * e;
            if (column < width) {
                partial_sums[(simd_group * DFLASH_GROUP_MOST + g) * DFLASH_WIDTH_MOST + column] =
                    accumulated[g][e];
            }
        }
        if (lane == 0) {
            partial_maxima[simd_group * DFLASH_GROUP_MOST + g] = maximum[g];
            partial_denominators[simd_group * DFLASH_GROUP_MOST + g] = denominator[g];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint g = simd_group; g < heads_a_group; g += simd_groups) {
        float overall = -INFINITY;
        for (uint s = 0; s < simd_groups; ++s) {
            overall = max(overall, partial_maxima[s * DFLASH_GROUP_MOST + g]);
        }
        float total = 0.0f;
        float factors[DFLASH_SIMD_GROUPS];
        for (uint s = 0; s < simd_groups; ++s) {
            factors[s] = exp(partial_maxima[s * DFLASH_GROUP_MOST + g] - overall);
            total += partial_denominators[s * DFLASH_GROUP_MOST + g] * factors[s];
        }
        const uint head = kv_head * heads_a_group + g;
        device float *destination = output + (ulong(row_index) * params.heads + head) * width;
        for (uint e = 0; e < per_lane; ++e) {
            uint column = lane + 32 * e;
            if (column < width) {
                float sum = 0.0f;
                for (uint s = 0; s < simd_groups; ++s) {
                    sum += partial_sums[(s * DFLASH_GROUP_MOST + g) * DFLASH_WIDTH_MOST + column] * factors[s];
                }
                destination[column] = sum / total;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// attention_prefill_f32: the same causal attention as attention_f32, for several query rows at
// once. A threadgroup takes PREFILL_ROWS consecutive query rows of one head, one SIMD group per
// row, and walks the positions PREFILL_POSITIONS at a time: the threadgroup stages those keys and
// values once, and every row of the block reads them from threadgroup memory. A row stops at its
// own position; rows past the last query row only help stage. attention_prefill_paged_f16 is the
// same body over a paged half-precision cache.
// ---------------------------------------------------------------------------------------------

constant uint PREFILL_ROWS = 8;
constant uint PREFILL_POSITIONS = 8;

template <typename Rows>
static void attention_prefill(device const float *query,
                              Rows rows,
                              device float *output,
                              uint query_heads,
                              uint kv_heads,
                              uint width,
                              uint history,
                              float scale,
                              uint tokens,
                              uint2 group,
                              uint thread_index,
                              uint2 threads_per_group,
                              uint lane,
                              uint simd_group,
                              threadgroup float *staged_keys,
                              threadgroup float *staged_values) {
    uint head = group.x;
    uint first_token = group.y * PREFILL_ROWS;
    uint token = first_token + simd_group;
    bool active = token < tokens;
    uint per_lane = (width + 31) / 32;
    uint kv_head = head / (query_heads / kv_heads);
    // Positions the block needs: up to and including the last active row's own position.
    uint last_token = min(first_token + PREFILL_ROWS, tokens) - 1;
    uint limit = history + last_token + 1;
    uint visible = history + token + 1;
    ulong row = ulong(token) * query_heads + head;

    float q_lane[8];
    float accumulated[8];
    for (uint e = 0; e < 8; ++e) {
        uint column = lane + 32 * e;
        q_lane[e] = (active && e < per_lane && column < width) ? query[row * width + column] : 0.0f;
        accumulated[e] = 0.0f;
    }
    float maximum = -INFINITY;
    float denominator = 0.0f;
    for (uint first_position = 0; first_position < limit; first_position += PREFILL_POSITIONS) {
        for (uint e = thread_index; e < PREFILL_POSITIONS * width; e += threads_per_group.x) {
            uint position = first_position + e / width;
            uint column = e % width;
            bool inside = position < limit;
            // Loaded unconditionally from a clamped position (always one the table covers) and
            // selected after, as the f32 kernel always did: no branch around the loads.
            uint clamped = min(position, limit - 1);
            float key = rows.key(clamped, kv_head).at(column);
            float value = rows.value(clamped, kv_head).at(column);
            staged_keys[e] = inside ? key : 0.0f;
            staged_values[e] = inside ? value : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint p = 0; p < PREFILL_POSITIONS; ++p) {
                if (first_position + p >= visible) {
                    break;
                }
                threadgroup const float *k = staged_keys + p * width;
                threadgroup const float *v = staged_values + p * width;
                float dot = 0.0f;
                for (uint e = 0; e < per_lane; ++e) {
                    uint column = lane + 32 * e;
                    if (column < width) {
                        dot += q_lane[e] * k[column];
                    }
                }
                float score = simd_sum(dot) * scale;
                float next_maximum = max(maximum, score);
                float rescale = exp(maximum - next_maximum);
                float weight = exp(score - next_maximum);
                denominator = denominator * rescale + weight;
                for (uint e = 0; e < per_lane; ++e) {
                    uint column = lane + 32 * e;
                    float value = column < width ? v[column] : 0.0f;
                    accumulated[e] = accumulated[e] * rescale + weight * value;
                }
                maximum = next_maximum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (active) {
        for (uint e = 0; e < per_lane; ++e) {
            uint column = lane + 32 * e;
            if (column < width) {
                output[row * width + column] = accumulated[e] / denominator;
            }
        }
    }
}

kernel void attention_prefill_f32(device const float *query [[buffer(0)]],
                                  device const float *keys [[buffer(1)]],
                                  device const float *values [[buffer(2)]],
                                  device float *output [[buffer(3)]],
                                  constant AttentionParams &params [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint2 threads_per_group [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float staged_keys[PREFILL_POSITIONS * ATTENTION_MAX_WIDTH];
    threadgroup float staged_values[PREFILL_POSITIONS * ATTENTION_MAX_WIDTH];
    ElementRows<float, ContiguousCache> rows = {keys, values, ContiguousCache{},
                                                ulong(params.kv_heads) * params.width,
                                                params.width};
    attention_prefill(query, rows, output, params.query_heads, params.kv_heads, params.width,
                      params.history, params.scale, params.tokens, group, thread_index,
                      threads_per_group, lane, simd_group, staged_keys, staged_values);
}

// ---------------------------------------------------------------------------------------------
// kv_append_f32: copies `tokens` rows of `row_elements` from `source` into `cache` at rows
// first_row .. first_row + tokens. One thread per element.
// ---------------------------------------------------------------------------------------------

struct AppendParams {
    uint count;
    uint first_element_low;
    uint first_element_high;
};

kernel void kv_append_f32(device const float *source [[buffer(0)]],
                          device float *cache [[buffer(1)]],
                          constant AppendParams &params [[buffer(2)]],
                          uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        ulong first = ulong(params.first_element_low) | (ulong(params.first_element_high) << 32);
        cache[first + index] = source[index];
    }
}

// ---------------------------------------------------------------------------------------------
// kv_append_paged_f16: `tokens` rows of `row_elements` from `source`, rounded to half (nearest,
// ties to even), into a paged cache at positions first_position ..: position p lives in block
// table[p / block_positions] at its offset within the block. Eight elements a thread.
// ---------------------------------------------------------------------------------------------

struct PagedAppendParams {
    uint count;
    uint row_elements;
    uint first_position;
    uint block_positions;
};

template <typename S>
kernel void kv_append_paged_t(device const S *source [[buffer(0)]],
                                device const uint *table [[buffer(1)]],
                                device half *cache [[buffer(2)]],
                                constant PagedAppendParams &params [[buffer(3)]],
                                uint thread_index [[thread_position_in_grid]]) {
    // Eight elements a thread: where a row's elements are a multiple of eight, the eight lie in one row, so its block
    // is read from the table once for them.
    const uint first = thread_index * 8;
    if (first >= params.count) {
        return;
    }
    PagedCache paged = {table, params.block_positions};
    if (params.row_elements % 8 == 0) {
        const uint position = params.first_position + first / params.row_elements;
        device half *row = cache + paged.row(position) * params.row_elements + first % params.row_elements;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            row[i] = half(float(source[first + i]));
        }
        return;
    }
    for (uint index = first; index < min(first + 8, params.count); ++index) {
        uint position = params.first_position + index / params.row_elements;
        uint element = index % params.row_elements;
        cache[paged.row(position) * params.row_elements + element] = half(float(source[index]));
    }
}

#define KV_APPEND_PAGED_INSTANCE(NAME, S)                                                            \
    template [[host_name(NAME)]] kernel void kv_append_paged_t<S>(                                   \
        device const S *source [[buffer(0)]], device const uint *table [[buffer(1)]],                \
        device half *cache [[buffer(2)]], constant PagedAppendParams &params [[buffer(3)]],          \
        uint thread_index [[thread_position_in_grid]]);
KV_APPEND_PAGED_INSTANCE("kv_append_paged_f16", float)
// the bf16 road's rows, each rounded to half once from its exact `f32` widening
KV_APPEND_PAGED_INSTANCE("kv_append_paged_bf16_f16", bfloat)

// ---------------------------------------------------------------------------------------------
// kv_append_rows_f16: row `r` of `source` (`row_elements` floats), rounded to half, into the paged
// cache at position `positions[r]` of the table: the rows of every input of an encoder pass in one
// dispatch, each at the position its input's blocks start at plus its own. Eight elements a thread.
// ---------------------------------------------------------------------------------------------

kernel void kv_append_rows_f16(device const float *source [[buffer(0)]],
                               device const uint *table [[buffer(1)]],
                               device half *cache [[buffer(2)]],
                               device const uint *positions [[buffer(3)]],
                               constant PagedAppendParams &params [[buffer(4)]],
                               uint thread_index [[thread_position_in_grid]]) {
    // Eight elements a thread: where a row's elements are a multiple of eight, the eight lie in one row, so the row's
    // position and table entry are read once for them.
    const uint first = thread_index * 8;
    if (first >= params.count) {
        return;
    }
    PagedCache paged = {table, params.block_positions};
    if (params.row_elements % 8 == 0) {
        const uint element = first % params.row_elements;
        device half *row = cache + paged.row(positions[first / params.row_elements]) * params.row_elements + element;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            row[i] = half(source[first + i]);
        }
        return;
    }
    for (uint index = first; index < min(first + 8, params.count); ++index) {
        uint position = positions[index / params.row_elements];
        uint element = index % params.row_elements;
        cache[paged.row(position) * params.row_elements + element] = half(source[index]);
    }
}

// ---------------------------------------------------------------------------------------------
// gemma4_kv_append_f16: `count / width` rows of `width` from `source`, rounded to half (nearest, ties to even), into a
// paged pool of rows of `row_elements` at `offset` within each row (a layer's place in a `tenta_pool_runtime::KvRows`
// row), at positions first_position ..; every other element of the pool keeps its bits. One element a thread.
// ---------------------------------------------------------------------------------------------

struct Gemma4AppendParams {
    uint count;
    uint width;
    uint row_elements;
    uint offset;
    uint first_position;
    uint block_positions;
};

kernel void gemma4_kv_append_f16(device const float *source [[buffer(0)]],
                                 device const uint *table [[buffer(1)]],
                                 device half *cache [[buffer(2)]],
                                 constant Gemma4AppendParams &params [[buffer(3)]],
                                 uint index [[thread_position_in_grid]]) {
    if (index >= params.count) {
        return;
    }
    const PagedCache paged = {table, params.block_positions};
    const uint position = params.first_position + index / params.width;
    cache[paged.row(position) * params.row_elements + params.offset + index % params.width] = half(source[index]);
}

// gemma4_head_norm_f32: Gemma 4's head norms in one dispatch with what follows them, one threadgroup a head of a row:
// `rms_norm_f32` of the head by `weight` (its threadgroup width, order of squares and reduction), under ROTATE then
// `gemma4_rotary_f32` by the row's `(cos, sin)` pairs (each product rounded before the sum, `gemma4_turned`), and the
// result written to `output` as rows of `heads` heads, or under POOL as `gemma4_kv_append_f16` writes it: rounded to half
// at the row of the paged `cache` its position names, at the layer's `offset`. Under HALF_COPY (not POOL) each value is
// also written rounded to half at its element of the halves that start `offset` halves past `output`'s first: the
// query's half copy the prompt walk reads (`gemma4_attention_prompt`, 2026-12-09), the rounding its fragments made of the
// same floats, in the one buffer of the queries. Every value is the bits the kernels give in turn: the query's norm and
// rotary, the key's norm, rotary and append, the value's norm and append.
inline float2 gemma4_turned(float low, float high, float cosine, float sine) {
#pragma METAL fp contract(off)
    return float2(low * cosine - high * sine, high * cosine + low * sine);
}

struct Gemma4HeadNormParams {
    uint head_width;
    float epsilon;
    uint heads;
    uint pairs;
    uint row_elements;
    uint offset;
    uint first_position;
    uint block_positions;
    // the rotary's pairing: 0 pair `p` the elements `p` and `p + pairs` (Gemma 4, a release's halves), 1 the elements
    // `2p` and `2p + 1` (a GGUF's adjacent pairs, Muse Glimmer's file)
    uint adjacent;
};

// Under NORM false (POOL alone, Muse Glimmer's values, which have no norm) the head is written as it is: no square is
// summed and `weight` is not read, every value `gemma4_kv_append_f16`'s rounding of the input.
template <bool ROTATE, bool POOL, bool HALF_COPY, bool NORM>
kernel void gemma4_head_norm_f32(device const float *input [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device const float *angles [[buffer(2)]],
                                 device float *output [[buffer(3)]],
                                 device const uint *table [[buffer(4)]],
                                 device half *cache [[buffer(5)]],
                                 constant Gemma4HeadNormParams &params [[buffer(6)]],
                                 uint segment [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    threadgroup float normed[512];
    const uint width = params.head_width;
    const ulong base = ulong(segment) * width;
    if (NORM) {
        float sum = 0.0f;
        for (uint column = thread_index; column < width; column += threads) {
            float value = input[base + column];
            sum += value * value;
        }
        const float inverse = gemma4_row_inverse(sum, partial, lane, simd_group, simd_groups, width, params.epsilon);
        for (uint column = thread_index; column < width; column += threads) {
            normed[column] = input[base + column] * inverse * weight[column];
        }
    } else {
        for (uint column = thread_index; column < width; column += threads) {
            normed[column] = input[base + column];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ROTATE) {
        const ulong row = segment / params.heads;
        for (uint pair = thread_index; pair < params.pairs; pair += threads) {
            const ulong entry = (row * params.pairs + pair) * 2;
            const uint low = params.adjacent != 0 ? 2 * pair : pair;
            const uint high = params.adjacent != 0 ? 2 * pair + 1 : pair + params.pairs;
            const float2 turned = gemma4_turned(normed[low], normed[high], angles[entry], angles[entry + 1]);
            normed[low] = turned.x;
            normed[high] = turned.y;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (POOL) {
        const PagedCache paged = {table, params.block_positions};
        const uint row = segment / params.heads;
        const uint head = segment % params.heads;
        const ulong at = paged.row(params.first_position + row) * params.row_elements + params.offset + head * width;
        for (uint column = thread_index; column < width; column += threads) {
            cache[at + column] = half(normed[column]);
        }
    } else {
        for (uint column = thread_index; column < width; column += threads) {
            output[base + column] = normed[column];
            if (HALF_COPY) {
                ((device half *)output)[params.offset + base + column] = half(normed[column]);
            }
        }
    }
}

#define GEMMA4_HEAD_NORM(name, rotate, pool, half_copy, norm)                                                      \
    template [[host_name(name)]] kernel void gemma4_head_norm_f32<rotate, pool, half_copy, norm>(                 \
        device const float *input [[buffer(0)]], device const float *weight [[buffer(1)]],                        \
        device const float *angles [[buffer(2)]], device float *output [[buffer(3)]],                             \
        device const uint *table [[buffer(4)]], device half *cache [[buffer(5)]],                                 \
        constant Gemma4HeadNormParams &params [[buffer(6)]], uint segment [[threadgroup_position_in_grid]],       \
        uint thread_index [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],               \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]],              \
        uint simd_groups [[simdgroups_per_threadgroup]]);
GEMMA4_HEAD_NORM("gemma4_head_norm_rotary_f32", true, false, false, true)
GEMMA4_HEAD_NORM("gemma4_head_norm_rotary_pool_f32", true, true, false, true)
GEMMA4_HEAD_NORM("gemma4_head_norm_pool_f32", false, true, false, true)
GEMMA4_HEAD_NORM("gemma4_head_norm_rotary_half_f32", true, false, true, true)
GEMMA4_HEAD_NORM("gemma4_head_norm_nope_f32", false, false, false, true)
GEMMA4_HEAD_NORM("gemma4_head_norm_nope_half_f32", false, false, true, true)
GEMMA4_HEAD_NORM("gemma4_pool_append_f32", false, true, false, false)

// ---------------------------------------------------------------------------------------------
// kv_append_paged_fp8:`positions` rows of `row_elements` from `source` as E4M3 codes into a paged
// FP8 cache (see e4m3_from_float), one scale a position and key head of `head_width` elements:
// max |x| / 448, rounded as a division. One SIMD group per (position, key head).
// ---------------------------------------------------------------------------------------------

struct Fp8AppendParams {
    uint groups;
    uint row_elements;
    uint head_width;
    uint first_position;
    uint block_positions;
};

kernel void kv_append_paged_fp8(device const float *source [[buffer(0)]],
                                device const uint *table [[buffer(1)]],
                                device uchar *cache [[buffer(2)]],
                                constant Fp8AppendParams &params [[buffer(3)]],
                                uint group [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    if (group >= params.groups) {
        return;
    }
    const uint kv_heads = params.row_elements / params.head_width;
    const uint relative = group / kv_heads;
    const uint kv_head = group % kv_heads;
    const uint position = params.first_position + relative;
    const ulong block_bytes =
        ulong(params.block_positions) * (ulong(params.row_elements) + ulong(kv_heads) * 4);
    const ulong base = ulong(table[position / params.block_positions]) * block_bytes;
    const ulong offset = position % params.block_positions;
    device uchar *codes = cache + base + offset * params.row_elements
                          + ulong(kv_head) * params.head_width;
    device float *scale_slot = (device float *)(cache + base
                                                + ulong(params.block_positions) * params.row_elements)
                               + offset * kv_heads + kv_head;
    device const float *row = source + ulong(relative) * params.row_elements
                              + ulong(kv_head) * params.head_width;
    float peak = 0.0f;
    for (uint column = lane; column < params.head_width; column += 32) {
        peak = max(peak, fabs(row[column]));
    }
    peak = simd_max(peak);
    const float scale = precise::divide(peak, 448.0f);
    for (uint column = lane; column < params.head_width; column += 32) {
        float y = scale > 0.0f ? precise::divide(row[column], scale) : 0.0f;
        codes[column] = uchar(e4m3_from_float(y));
    }
    if (lane == 0) {
        *scale_slot = scale;
    }
}

// ---------------------------------------------------------------------------------------------
// sigmoid_gate_f32: values[r][e] *= 1 / (1 + exp(-gate[r * gate_stride + e])), in place. One
// thread per element.
// ---------------------------------------------------------------------------------------------

struct GateParams {
    uint count;
    uint width;
    uint gate_stride;
};

kernel void sigmoid_gate_f32(device const float *gate [[buffer(0)]],
                             device float *values [[buffer(1)]],
                             constant GateParams &params [[buffer(2)]],
                             uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        uint row = index / params.width;
        uint element = index % params.width;
        float g = gate[ulong(row) * params.gate_stride + element];
        values[index] = values[index] * (1.0f / (1.0f + exp(-g)));
    }
}

// `sigmoid_gate_f16` on the bf16 activation road: the gates bf16 (the query product's rows), the attended values `f32`
// gated in place, and each gated value rounded to bf16 at its place of `copy` (the output product's operand).
kernel void sigmoid_gate_bf16(device const bfloat *gate [[buffer(0)]],
                              device float *values [[buffer(1)]],
                              device bfloat *copy [[buffer(2)]],
                              constant GateParams &params [[buffer(3)]],
                              uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        uint row = index / params.width;
        uint element = index % params.width;
        float g = float(gate[ulong(row) * params.gate_stride + element]);
        float value = values[index] * (1.0f / (1.0f + exp(-g)));
        values[index] = value;
        copy[index] = bfloat(value);
    }
}

// `sigmoid_gate_f32` and `f32_to_f16` in one pass: each gated value written in place and rounded to half at its place of
// `copy`, the half copy the output product on the matrix units reads, the same bits the two kernels give in turn.
kernel void sigmoid_gate_f16(device const float *gate [[buffer(0)]],
                             device float *values [[buffer(1)]],
                             device half *copy [[buffer(2)]],
                             constant GateParams &params [[buffer(3)]],
                             uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        uint row = index / params.width;
        uint element = index % params.width;
        float g = gate[ulong(row) * params.gate_stride + element];
        float value = values[index] * (1.0f / (1.0f + exp(-g)));
        values[index] = value;
        copy[index] = half(value);
    }
}

// ---------------------------------------------------------------------------------------------
// l2_norm_f32: every row of `width` divided by max(sqrt(sum of squares), epsilon), in place.
// Rows sit group_rows at a time, groups group_stride elements apart. One SIMD group per row.
// ---------------------------------------------------------------------------------------------

struct L2NormParams {
    uint rows;
    uint width;
    float epsilon;
    uint group_rows;
    uint group_stride;
};

kernel void l2_norm_f32(device float *values [[buffer(0)]],
                        constant L2NormParams &params [[buffer(1)]],
                        uint group_index [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint simd_group [[simdgroup_index_in_threadgroup]],
                        uint simd_groups [[simdgroups_per_threadgroup]]) {
    uint row = group_index * simd_groups + simd_group;
    if (row >= params.rows) {
        return;
    }
    device float *x = values + ulong(row / params.group_rows) * params.group_stride
                      + ulong(row % params.group_rows) * params.width;
    float sum = 0.0f;
    for (uint column = lane; column < params.width; column += 32) {
        sum += x[column] * x[column];
    }
    sum = simd_sum(sum);
    const float root = sqrt(sum);
    float scale = 1.0f / (root < params.epsilon ? params.epsilon : root);  // a NaN stays NaN
    for (uint column = lane; column < params.width; column += 32) {
        x[column] *= scale;
    }
}

// ---------------------------------------------------------------------------------------------
// causal_conv_silu_f32: for each of `tokens` rows of `channels`, the window of the last `kernel`
// rows (oldest first, the current one last) is convolved per channel with weight[channel][tap]
// and passed through SiLU. `history` holds the kernel - 1 rows before the first token and is left
// holding the kernel - 1 rows after the last. A thread answers one channel's CONV_TOKEN_BLOCK
// consecutive tokens, each sum over the taps in order from +0 (a token's bits are its own window's,
// whichever thread answers it); the thread of a channel's first block alone reads the history (no
// other block reaches before the first token: a block is at least kernel - 1 tokens) and, after its
// reads, writes the new one from the input's last rows.
// ---------------------------------------------------------------------------------------------

constant uint CONV_MAX_KERNEL = 8;
constant uint CONV_TOKEN_BLOCK = 8;

struct ConvParams {
    uint tokens;
    uint channels;
    uint kernel_size;
};

kernel void causal_conv_silu_f32(device const float *input [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device float *history [[buffer(2)]],
                                 device float *output [[buffer(3)]],
                                 constant ConvParams &params [[buffer(4)]],
                                 uint2 at [[thread_position_in_grid]]) {
    const uint channel = at.x;
    const uint first = at.y * CONV_TOKEN_BLOCK;
    if (channel >= params.channels || first >= params.tokens) {
        return;
    }
    const uint taps = params.kernel_size;
    const uint channels = params.channels;
    float window[CONV_MAX_KERNEL];
    for (uint tap = 0; tap + 1 < taps; ++tap) {
        // the window's row `first - (taps - 1) + tap`: the input's where it is a token, the history's before
        const uint behind = taps - 1 - tap;
        window[tap] = first >= behind ? input[ulong(first - behind) * channels + channel]
                                      : history[ulong(tap + first) * channels + channel];
    }
    const uint last = min(first + CONV_TOKEN_BLOCK, params.tokens);
    for (uint token = first; token < last; ++token) {
        window[taps - 1] = input[ulong(token) * channels + channel];
        float sum = 0.0f;
        for (uint tap = 0; tap < taps; ++tap) {
            sum += window[tap] * weight[ulong(channel) * taps + tap];
        }
        // SiLU as the reference writes it: x times sigmoid(x).
        output[ulong(token) * channels + channel] = sum * (1.0f / (1.0f + exp(-sum)));
        for (uint tap = 0; tap + 1 < taps; ++tap) {
            window[tap] = window[tap + 1];
        }
    }
    if (first != 0) {
        return;
    }
    // the first block's thread: the window after the last token, the input's last rows where there are enough, else
    // the window it holds (the whole pass was its block)
    for (uint tap = 0; tap + 1 < taps; ++tap) {
        const uint behind = taps - 1 - tap;
        history[ulong(tap) * channels + channel] =
            params.tokens >= behind ? input[ulong(params.tokens - behind) * channels + channel] : window[tap];
    }
}

// ---------------------------------------------------------------------------------------------
// gdn_prework_f32: a Gated DeltaNet layer's prework in one launch (oMLX's `gdn_prefill_prework`): the causal convolution
// through SiLU of `causal_conv_silu_f32` and, for the first `normed_heads` heads of every row (the query and key heads),
// the division by its length of `l2_norm_f32`, with both kernels' expressions in both kernels' orders, so every word is
// theirs one after the other. One SIMD group answers one head of `width` channels (a lane its channels lane, lane + 32,
// ...) over CONV_TOKEN_BLOCK consecutive tokens: a token's l2 norm sums its lane's squares in that order and then across
// the SIMD group, as `l2_norm_f32`'s SIMD group of the row does. As there, the group of a head's first block alone reads
// the history and, after its reads, writes the new one.
// ---------------------------------------------------------------------------------------------

struct PreworkParams {
    uint tokens;
    uint channels;
    uint kernel_size;
    uint width;
    uint normed_heads;
    float epsilon;
};

// The body for TAPS taps and COLUMNS of a lane's columns, both known at compile time, so the window and the weights stay
// in registers (a runtime count indexes the arrays in memory).
template <uint TAPS, uint COLUMNS, typename S>
static void gdn_prework_body(device const S *input, device const float *weight, device float *history,
                             device S *output, constant PreworkParams &params, uint head, uint first,
                             uint lane) {
    const uint channels = params.channels;
    const bool normed = head < params.normed_heads;
    float window[COLUMNS][TAPS];
    float taps_of[COLUMNS][TAPS];
    for (uint k = 0; k < COLUMNS; ++k) {
        const uint channel = head * params.width + k * 32 + lane;
        for (uint tap = 0; tap < TAPS; ++tap) {
            taps_of[k][tap] = weight[ulong(channel) * TAPS + tap];
        }
        for (uint tap = 0; tap + 1 < TAPS; ++tap) {
            const uint behind = TAPS - 1 - tap;
            window[k][tap] = first >= behind ? float(input[ulong(first - behind) * channels + channel])
                                             : history[ulong(tap + first) * channels + channel];
        }
    }
    const uint last = min(first + CONV_TOKEN_BLOCK, params.tokens);
    for (uint token = first; token < last; ++token) {
        float value[COLUMNS];
        for (uint k = 0; k < COLUMNS; ++k) {
            window[k][TAPS - 1] = float(input[ulong(token) * channels + head * params.width + k * 32 + lane]);
        }
        for (uint k = 0; k < COLUMNS; ++k) {
            float sum = 0.0f;
            for (uint tap = 0; tap < TAPS; ++tap) {
                sum += window[k][tap] * taps_of[k][tap];
            }
            value[k] = sum * (1.0f / (1.0f + exp(-sum)));
            for (uint tap = 0; tap + 1 < TAPS; ++tap) {
                window[k][tap] = window[k][tap + 1];
            }
        }
        if (normed) {
            float sum = 0.0f;
            for (uint k = 0; k < COLUMNS; ++k) {
                sum += value[k] * value[k];
            }
            sum = simd_sum(sum);
            const float root = sqrt(sum);
            float scale = 1.0f / (root < params.epsilon ? params.epsilon : root);  // a NaN stays NaN
            for (uint k = 0; k < COLUMNS; ++k) {
                value[k] *= scale;
            }
        }
        for (uint k = 0; k < COLUMNS; ++k) {
            output[ulong(token) * channels + head * params.width + k * 32 + lane] = S(value[k]);
        }
    }
    if (first != 0) {
        return;
    }
    for (uint k = 0; k < COLUMNS; ++k) {
        const uint channel = head * params.width + k * 32 + lane;
        for (uint tap = 0; tap + 1 < TAPS; ++tap) {
            const uint behind = TAPS - 1 - tap;
            history[ulong(tap) * channels + channel] =
                params.tokens >= behind ? float(input[ulong(params.tokens - behind) * channels + channel])
                                        : window[k][tap];
        }
    }
}

template <uint TAPS, typename S>
static void gdn_prework_columns(device const S *input, device const float *weight, device float *history,
                                device S *output, constant PreworkParams &params, uint head, uint first,
                                uint lane) {
    switch (params.width / 32) {
    case 1: gdn_prework_body<TAPS, 1, S>(input, weight, history, output, params, head, first, lane); break;
    case 2: gdn_prework_body<TAPS, 2, S>(input, weight, history, output, params, head, first, lane); break;
    case 3: gdn_prework_body<TAPS, 3, S>(input, weight, history, output, params, head, first, lane); break;
    default: gdn_prework_body<TAPS, 4, S>(input, weight, history, output, params, head, first, lane); break;
    }
}

// The prework kernel's body over one seat's rows: the kernel and its seats form (`gdn_prework_seats_f32`, a run a grid
// row) are this one body.
template <typename S>
inline void gdn_prework_item(device const S *input, device const float *weight, device float *history, device S *output,
                             constant PreworkParams &params, uint group_index, uint lane, uint simd_group,
                             uint simd_groups) {
    const uint heads = params.channels / params.width;
    const uint blocks = (params.tokens + CONV_TOKEN_BLOCK - 1) / CONV_TOKEN_BLOCK;
    const uint item = group_index * simd_groups + simd_group;
    if (item >= heads * blocks) {
        return;
    }
    // neighbouring SIMD groups take neighbouring heads of one block: one token's row is read together
    const uint head = item % heads;
    const uint first = (item / heads) * CONV_TOKEN_BLOCK;
    switch (params.kernel_size) {
    case 2: gdn_prework_columns<2, S>(input, weight, history, output, params, head, first, lane); break;
    case 3: gdn_prework_columns<3, S>(input, weight, history, output, params, head, first, lane); break;
    case 4: gdn_prework_columns<4, S>(input, weight, history, output, params, head, first, lane); break;
    case 5: gdn_prework_columns<5, S>(input, weight, history, output, params, head, first, lane); break;
    case 6: gdn_prework_columns<6, S>(input, weight, history, output, params, head, first, lane); break;
    case 7: gdn_prework_columns<7, S>(input, weight, history, output, params, head, first, lane); break;
    default: gdn_prework_columns<8, S>(input, weight, history, output, params, head, first, lane); break;
    }
}

template <typename S>
kernel void gdn_prework_t(device const S *input [[buffer(0)]],
                            device const float *weight [[buffer(1)]],
                            device float *history [[buffer(2)]],
                            device S *output [[buffer(3)]],
                            constant PreworkParams &params [[buffer(4)]],
                            uint group_index [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint simd_groups [[simdgroups_per_threadgroup]]) {
    gdn_prework_item<S>(input, weight, history, output, params, group_index, lane, simd_group, simd_groups);
}

#define GDN_PREWORK_INSTANCE(NAME, S)                                                                \
    template [[host_name(NAME)]] kernel void gdn_prework_t<S>(                                       \
        device const S *input [[buffer(0)]], device const float *weight [[buffer(1)]],               \
        device float *history [[buffer(2)]], device S *output [[buffer(3)]],                         \
        constant PreworkParams &params [[buffer(4)]], uint group_index [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]], \
        uint simd_groups [[simdgroups_per_threadgroup]]);
GDN_PREWORK_INSTANCE("gdn_prework_f32", float)
// the bf16 road: bf16 rows in and out, the window (a seat's record) and every sum `f32`
GDN_PREWORK_INSTANCE("gdn_prework_bf16", bfloat)

// ---------------------------------------------------------------------------------------------
// gated_delta_f32: the Qwen gated delta rule over `tokens` steps, every value head at once.
//
// mixed [token][channels] holds, per token, the query block (key_heads x width), the key block
// (key_heads x width) and the value block (value_heads x width), already convolved, passed through
// SiLU and, for query and key, L2-normalised. alpha and beta_raw are [token][value_heads].
// Value head h reads key head h % key_heads (llama.cpp's tiling), or h / (value_heads / key_heads)
// under the checkpoint's grouping (`delta_key_head`, the parameters' `grouped`).
// Per token and head:
//   q = query * query_scale;  gate = softplus(alpha + dt_bias) * a;  beta = sigmoid(beta_raw)
//   S <- S exp(gate);  u = S^T k;  d = beta (v - u);  S <- S + k d^T;  o = S^T q
// state [value_head][key i][value j], updated in place; output [token][value_head][width].
//
// One threadgroup per value head; four threads per value column j hold that column in registers.
// ---------------------------------------------------------------------------------------------

struct DeltaParams {
    uint tokens;
    uint key_heads;
    uint value_heads;
    uint width;
    float query_scale;
    // The threadgroups a head's columns are cut over (the width-128 kernels' grid's second dimension): a column's sums
    // touch no other column, so the cut moves no bit. One for `gated_delta_f32`.
    uint column_blocks;
    // The value heads' order (`ValueHeadOrder`): zero is llama.cpp's tiling, value head h reading key head
    // h % key_heads; one is the checkpoint's grouping, h reading key head h / (value_heads / key_heads).
    uint grouped;
};

// The key head value head `head` reads, in the parameters' order.
inline uint delta_key_head(uint head, constant DeltaParams &params) {
    return params.grouped != 0 ? head / (params.value_heads / params.key_heads) : head % params.key_heads;
}

inline float delta_softplus(float value) {
    return value > 20.0f ? value : log(1.0f + exp(value));
}

// Four threads per value column, 32 rows each: heads up to 128 wide. Measured in pairs on the M4
// against one thread per column sweeping the state in device memory: 2.3 times faster over 64 and
// 512 tokens, level at one token. 64 rows a thread spilled and ran decode 2.2 times slower.
constant uint DELTA_SPLIT = 4;
constant uint DELTA_MAX_ROWS = 32;

kernel void gated_delta_f32(device const float *mixed [[buffer(0)]],
                            device const float *alpha [[buffer(1)]],
                            device const float *beta_raw [[buffer(2)]],
                            device const float *dt_bias [[buffer(3)]],
                            device const float *decay_scale [[buffer(4)]],
                            device float *state [[buffer(5)]],
                            device float *output [[buffer(6)]],
                            constant DeltaParams &params [[buffer(7)]],
                            uint head [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]]) {
    // Column j of a head's state belongs to the DELTA_SPLIT adjacent threads j * DELTA_SPLIT ..,
    // each holding a quarter of its rows in registers for the whole call: the state is read once
    // and written once, not swept twice per token. The quarter sums of the read and of the output
    // meet through lane shuffles within the four threads, which share a SIMD group because 32 is a
    // multiple of DELTA_SPLIT. Threads past the width still take part in the shuffles.
    uint width = params.width;
    uint column = thread_index / DELTA_SPLIT;
    uint part = thread_index % DELTA_SPLIT;
    bool active = column < width;
    uint rows_per_part = (width + DELTA_SPLIT - 1) / DELTA_SPLIT;
    uint first_row = part * rows_per_part;
    uint key_head = delta_key_head(head, params);
    ulong key_span = ulong(params.key_heads) * width;
    ulong channels = 2 * key_span + ulong(params.value_heads) * width;
    device float *s = state + ulong(head) * width * width;

    float slots[DELTA_MAX_ROWS];
    for (uint r = 0; r < DELTA_MAX_ROWS; ++r) {
        uint i = first_row + r;
        slots[r] = (active && r < rows_per_part && i < width) ? s[ulong(i) * width + column] : 0.0f;
    }
    for (uint token = 0; token < params.tokens; ++token) {
        device const float *row = mixed + ulong(token) * channels;
        device const float *q = row + ulong(key_head) * width;
        device const float *k = row + key_span + ulong(key_head) * width;
        ulong gate_index = ulong(token) * params.value_heads + head;
        float gate = delta_softplus(alpha[gate_index] + dt_bias[head]) * decay_scale[head];
        float beta = 1.0f / (1.0f + exp(-beta_raw[gate_index]));
        float decay = exp(gate);
        float read = 0.0f;
        for (uint r = 0; r < DELTA_MAX_ROWS; ++r) {
            uint i = first_row + r;
            if (r < rows_per_part && i < width) {
                slots[r] *= decay;
                read += slots[r] * k[i];
            }
        }
        read += simd_shuffle_xor(read, 1);
        read += simd_shuffle_xor(read, 2);
        float v = active ? row[2 * key_span + ulong(head) * width + column] : 0.0f;
        float correction = beta * (v - read);
        float out = 0.0f;
        for (uint r = 0; r < DELTA_MAX_ROWS; ++r) {
            uint i = first_row + r;
            if (r < rows_per_part && i < width) {
                slots[r] += k[i] * correction;
                out += slots[r] * (q[i] * params.query_scale);
            }
        }
        out += simd_shuffle_xor(out, 1);
        out += simd_shuffle_xor(out, 2);
        if (active && part == 0) {
            output[(ulong(token) * params.value_heads + head) * width + column] = out;
        }
    }
    for (uint r = 0; r < DELTA_MAX_ROWS; ++r) {
        uint i = first_row + r;
        if (active && r < rows_per_part && i < width) {
            s[ulong(i) * width + column] = slots[r];
        }
    }
}

// ---------------------------------------------------------------------------------------------
// **The width-128 delta rule in eight lanes a value column** (every Qwen3.5/3.8 and Qwen4 head; oMLX's
// `gated_delta_pipelined`, Kernel P of omlx/custom_kernels/attention/gated_delta.py, Apache-2.0, ported). A column's 128
// key rows are held in registers by eight lanes, lane `seg` holding the 16 rows `4 (seg + 8 i) + c` (i, c in 0..4) as
// four `float4` granules, so a SIMD group's granule read of a staged key or query row is 128 contiguous bytes. Per
// token, in this order and no other:
//   st = st * decay
//   a  = (0, 0); for i: a = fma(st[i].xy, k[i].xy, a); a = fma(st[i].zw, k[i].zw, a)      (a lane's partial read)
//   p  = a.x + a.y, met over the eight lanes as ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7))
//   delta = (v - p) * beta
//   o  = (0, 0); for i: st[i] = fma(k[i], delta, st[i]); o = fma(st[i].xy, q[i].xy, o); o = fma(st[i].zw, q[i].zw, o)
//   y  = (o.x + o.y, met by the same tree) * query_scale
// with `q` the L2-normed query row (its scale taken once, on the met sum), `decay = exp(softplus(alpha + dt_bias) * a)`
// and `beta = sigmoid(beta_raw)` (`delta_decay`, `delta_beta`). A half state (`gated_delta_w128_h16`, the default) is
// rounded to half after every token, the value a single step stores being the one the next reads; a `f32` state
// (`gated_delta_w128_f32`, and `gated_delta_w128_bf16` over the bf16 road's rows: oMLX's state, ADR-0050 amendment of
// 2026-12-13) never. Every sum is a function of the column's own row and the head's scalars, so a pass of N rows is bit
// for bit N single steps, at any pass width, grid or batch: the pipelined prompt kernel, the parts kernel of a decode
// row and a verify, and `stream_gdn_step_*`'s lone row are three launches of this one order
// (`the_delta_rule_column_cut_moves_no_bit`, `a_lone_rows_recurrent_mixer_in_two_launches_is_its_launches_words`).
//
// Measured on the M5 Max (diagnostic, Qwen4-35B-A3B's 16 key and 32 value heads, the medians of 60 pairs alternated
// in one process, 2026-12-13) against the four-lane kernels it replaces (four threads a column of 32 rows, two
// threadgroups of 256 a head, 16-token staging; tried there before: the state in half registers, the block copied in
// four-float pieces, cuts of 1 to 16 threadgroups a head, the next token's read inside the update loop, oMLX's register
// prefetch): a 2,048-row pass of the half state 1,536 -> 1,305 us, of the `f32` state over `f32` rows 1,313 -> 1,185
// us and over bf16 rows 1,308 -> 1,018 us; one decode row 8.7 -> 5.7 us (half) and 12.7 -> 7.0 us (`f32`); the lone
// step 7.2 -> 6.9 us (half), the `f32` state's 8.1 us in one launch where its delta rule alone took 12.7. What it
// took: a full block's steps unrolled in full (`#pragma unroll` alone left the four-token partials in memory: 1,456
// us over bf16 rows), the rows staged in their own type (bf16 rows in half the bytes, so more threadgroups a core:
// 1,240 -> 1,022 us), the query's scale taken on the met sum (no product a staged element) and the four tokens' sums
// met after the next step's read (1,048 -> 1,022 us). Tried and rejected: blocks of 8, 12, 24 or 32 tokens (16 at
// least level with every other on both row types; 24 and 32 spill, 1,366 and 1,462 us), 32 columns a threadgroup
// (1,121 us over bf16 rows), oMLX's register prefetch of the next block (level, more registers), the query scaled per
// element on its read (1,592 us).
// ---------------------------------------------------------------------------------------------
constant uint DELTA_LANES = 8;
// The value columns of a pipelined threadgroup (16 columns of eight lanes, 128 threads): eight threadgroups a head.
constant uint DELTA_LANE_COLUMNS = 16;
// The tokens a pipelined block stages, a multiple of four (a full block's output sums meet four tokens at a time).
constant uint DELTA_PIPE_TOKENS = 16;

inline float delta_decay(float alpha, float dt_bias, float decay_scale) {
    return exp(delta_softplus(alpha + dt_bias) * decay_scale);
}

inline float delta_beta(float beta_raw) {
    return 1.0f / (1.0f + exp(-beta_raw));
}

// The state's rounding between tokens: none for `f32`, to half for a half state.
inline void delta_round(thread float4 &, float) {}
inline void delta_round(thread float4 &granule, half) {
    granule = float4(half4(granule));
}

// A lane's partial read `k . st` after the decay (the decay applied to `st` in place).
inline float delta_lane_read(thread float4 (&st)[4], thread const float4 (&k)[4], float decay) {
    float2 a = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        st[i] = st[i] * decay;
        a = fma(st[i].xy, k[i].xy, a);
        a = fma(st[i].zw, k[i].zw, a);
    }
    return a.x + a.y;
}

// A lane's partial output `q . st` after the update `st += k delta`.
inline float delta_lane_write(thread float4 (&st)[4], thread const float4 (&k)[4], thread const float4 (&q)[4],
                              float delta) {
    float2 o = 0.0f;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        st[i] = fma(k[i], float4(delta), st[i]);
        o = fma(st[i].xy, q[i].xy, o);
        o = fma(st[i].zw, q[i].zw, o);
    }
    return o.x + o.y;
}

// The eight lanes' partials met, ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)), the same in every lane.
inline float delta_lanes_met(float partial) {
    partial += simd_shuffle_xor(partial, 4);
    partial += simd_shuffle_xor(partial, 2);
    partial += simd_shuffle_xor(partial, 1);
    return partial;
}

// The eight parts' partials `parts[0], parts[stride], ...` met in `delta_lanes_met`'s tree.
inline float delta_parts_met(threadgroup const float *parts, uint stride) {
    return ((parts[0] + parts[4 * stride]) + (parts[2 * stride] + parts[6 * stride])) +
           ((parts[stride] + parts[5 * stride]) + (parts[3 * stride] + parts[7 * stride]));
}

// Four tokens' output partials met (oMLX's `_pipe_reduce_q4`, a reduce-scatter): each sum in `delta_lanes_met`'s
// tree, token `first + 2 b2 + b1` landing on the lanes whose `seg` has bits (b2, b1, 0), written by the even one to
// `row[token * DELTA_LANE_COLUMNS]` times `scale`.
template <typename S>
inline void delta_met_four(thread const float (&partial)[4], uint seg, threadgroup S *row, uint first, float scale) {
    const bool b2 = (seg & 4) != 0;
    const bool b1 = (seg & 2) != 0;
    float a = b2 ? partial[2] : partial[0];
    float b = b2 ? partial[3] : partial[1];
    a += simd_shuffle_xor(b2 ? partial[0] : partial[2], 4);
    b += simd_shuffle_xor(b2 ? partial[1] : partial[3], 4);
    float x = b1 ? b : a;
    x += simd_shuffle_xor(b1 ? a : b, 2);
    x += simd_shuffle_xor(x, 1);
    if ((seg & 1) == 0) {
        row[(first + (b2 ? 2 : 0) + (b1 ? 1 : 0)) * DELTA_LANE_COLUMNS] = S(x * scale);
    }
}

// Four of a row's values as `f32`: the `f32` rows' own words (read on any four-byte offset, which the host admits), or
// bf16 rows (the bf16 activation road) widened exactly.
inline float4 delta_load4(device const float *at) {
    return float4(*(device const packed_float4 *)at);
}

inline float4 delta_load4(device const bfloat *at) {
    return float4(*(device const bfloat4 *)at);
}

// Four of a row's values in their own type, to stage.
inline float4 delta_raw4(device const float *at) {
    return float4(*(device const packed_float4 *)at);
}

inline bfloat4 delta_raw4(device const bfloat *at) {
    return *(device const bfloat4 *)at;
}

// Four staged values widened exactly to `f32`.
template <typename S>
inline float4 delta_staged4(threadgroup const S *at) {
    return float4(*(threadgroup const vec<S, 4> *)at);
}

// A pipelined block's step `t`: its operands read from the staged block, the read met, the update and the token's
// output partial left in `partial`.
template <typename S, typename H>
inline float delta_pipe_step(thread float4 (&st)[4], threadgroup const S (&k_s)[DELTA_PIPE_TOKENS][128],
                             threadgroup const S (&q_s)[DELTA_PIPE_TOKENS][128], float decay, float beta, float v,
                             uint t, uint seg) {
    float4 k[4];
    float4 q[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        k[i] = delta_staged4(&k_s[t][4 * (seg + 8 * i)]);
    }
    const float p = delta_lanes_met(delta_lane_read(st, k, decay));
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        q[i] = delta_staged4(&q_s[t][4 * (seg + 8 * i)]);
    }
    const float partial = delta_lane_write(st, k, q, (v - p) * beta);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        delta_round(st[i], H(0.0f));
    }
    return partial;
}

// The pipelined prompt kernel: threadgroup (value head, 16-column block), 128 threads, lane `seg` of column `rg`. Its
// blocks of DELTA_PIPE_TOKENS tokens are staged in threadgroup memory (the query and key rows of the head's key head in
// their own type, the block's 16 columns of values, each token's decay and beta, worked out once); a full block's steps
// are unrolled and four steps' output sums met together after the next step's read (oMLX's schedule; each sum the
// per-token tree's).
template <typename S, typename H>
kernel void gated_delta_w128_t(device const S *mixed [[buffer(0)]],
                               device const S *alpha [[buffer(1)]],
                               device const S *beta_raw [[buffer(2)]],
                               device const float *dt_bias [[buffer(3)]],
                               device const float *decay_scale [[buffer(4)]],
                               device H *state [[buffer(5)]],
                               device S *output [[buffer(6)]],
                               constant DeltaParams &params [[buffer(7)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint TB = DELTA_PIPE_TOKENS;
    constexpr uint DB = DELTA_LANE_COLUMNS;
    constexpr uint NT = DB * DELTA_LANES;
    alignas(16) threadgroup S k_s[TB][128];
    alignas(16) threadgroup S q_s[TB][128];
    // the block's values and its outputs (each the met sum times the query's scale, rounded once to `S`)
    threadgroup S v_s[TB][DB];
    threadgroup float g_s[TB];
    threadgroup float b_s[TB];
    threadgroup S y_s[TB][DB];
    const uint tokens = params.tokens;
    const uint head = group.x;
    const uint first_column = group.y * DB;
    const uint rg = tid / DELTA_LANES;
    const uint seg = tid % DELTA_LANES;
    const uint column = first_column + rg;
    const uint key_head = delta_key_head(head, params);
    const ulong key_span = ulong(params.key_heads) * 128;
    const ulong channels = 2 * key_span + ulong(params.value_heads) * 128;
    device H *s = state + ulong(head) * 128 * 128;

    float4 st[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = 4 * (seg + 8 * i);
        st[i] = float4(float(s[ulong(row) * 128 + column]), float(s[ulong(row + 1) * 128 + column]),
                       float(s[ulong(row + 2) * 128 + column]), float(s[ulong(row + 3) * 128 + column]));
    }
    for (uint first = 0; first < tokens; first += TB) {
        const uint here = min(TB, tokens - first);
        // the block copied in, `NT` threads apart: its query and key rows in four-value pieces, its columns' values,
        // each token's decay and beta on the first threads
        for (uint p = tid; p < here * 32; p += NT) {
            device const S *row = mixed + ulong(first + p / 32) * channels + ulong(key_head) * 128 + 4 * (p % 32);
            *(threadgroup vec<S, 4> *)&q_s[p / 32][4 * (p % 32)] = delta_raw4(row);
            *(threadgroup vec<S, 4> *)&k_s[p / 32][4 * (p % 32)] = delta_raw4(row + key_span);
        }
        for (uint p = tid; p < here * (DB / 4); p += NT) {
            *(threadgroup vec<S, 4> *)&v_s[p / (DB / 4)][4 * (p % (DB / 4))] =
                delta_raw4(mixed + ulong(first + p / (DB / 4)) * channels + 2 * key_span + ulong(head) * 128 +
                            first_column + 4 * (p % (DB / 4)));
        }
        if (tid < here) {
            const ulong gate_index = ulong(first + tid) * params.value_heads + head;
            g_s[tid] = delta_decay(float(alpha[gate_index]), dt_bias[head], decay_scale[head]);
            b_s[tid] = delta_beta(float(beta_raw[gate_index]));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (here == TB) {
            float partial[4];
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TB; ++t) {
                float4 k[4];
                float4 q[4];
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    k[i] = delta_staged4(&k_s[t][4 * (seg + 8 * i)]);
                }
                const float read = delta_lane_read(st, k, g_s[t]);
                // the four steps before met after this step's read, so the shuffles of either wait on the other's FMAs
                if (t > 0 && t % 4 == 0) {
                    delta_met_four(partial, seg, &y_s[0][rg], t - 4, params.query_scale);
                }
                const float p = delta_lanes_met(read);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    q[i] = delta_staged4(&q_s[t][4 * (seg + 8 * i)]);
                }
                partial[t % 4] = delta_lane_write(st, k, q, (float(v_s[t][rg]) - p) * b_s[t]);
                #pragma unroll
                for (uint i = 0; i < 4; ++i) {
                    delta_round(st[i], H(0.0f));
                }
            }
            delta_met_four(partial, seg, &y_s[0][rg], TB - 4, params.query_scale);
        } else {
            for (uint t = 0; t < here; ++t) {
                const float y =
                    delta_lanes_met(delta_pipe_step<S, H>(st, k_s, q_s, g_s[t], b_s[t], float(v_s[t][rg]), t, seg));
                if (seg == 0) {
                    y_s[t][rg] = S(y * params.query_scale);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = tid; p < here * DB; p += NT) {
            output[(ulong(first + p / DB) * params.value_heads + head) * 128 + first_column + p % DB] =
                y_s[p / DB][p % DB];
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = 4 * (seg + 8 * i);
        s[ulong(row) * 128 + column] = H(st[i].x);
        s[ulong(row + 1) * 128 + column] = H(st[i].y);
        s[ulong(row + 2) * 128 + column] = H(st[i].z);
        s[ulong(row + 3) * 128 + column] = H(st[i].w);
    }
}

#define GATED_DELTA_W128_INSTANCE(NAME, S, H)                                                        \
    template [[host_name(NAME)]] kernel void gated_delta_w128_t<S, H>(                               \
        device const S *mixed [[buffer(0)]], device const S *alpha [[buffer(1)]],                    \
        device const S *beta_raw [[buffer(2)]], device const float *dt_bias [[buffer(3)]],           \
        device const float *decay_scale [[buffer(4)]], device H *state [[buffer(5)]],                \
        device S *output [[buffer(6)]], constant DeltaParams &params [[buffer(7)]],                  \
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]);
GATED_DELTA_W128_INSTANCE("gated_delta_w128_h16", float, half)
GATED_DELTA_W128_INSTANCE("gated_delta_w128_f32", float, float)
// the bf16 road: the rows (query, key, value, the gates' inputs) and the output bf16, the state `f32` as oMLX keeps it
// and every sum `f32`
GATED_DELTA_W128_INSTANCE("gated_delta_w128_bf16", bfloat, float)

// The parts kernel of a short pass (a decode row, a verify; `DELTA_PARTS_MOST_TOKENS` on the host): the order above
// with a column's eight parts on eight SIMD groups and a SIMD group's lanes on 32 adjacent columns (threadgroup (value
// head, 32-column block), 256 threads), so a state row's read is one run of 32 columns; the parts' partials meet in
// threadgroup memory in the lanes' tree. The token's query and key rows are read from device memory, the same address
// in every lane.
// The parts kernel's body over one seat's rows: the kernel and its seats form (`gated_delta_w128_parts_seats_*`, a run a
// grid layer) are this one body, so a row's bits are the same in either.
template <typename H>
inline void gated_delta_parts_body(device const float *mixed, device const float *alpha, device const float *beta_raw,
                                   device const float *dt_bias, device const float *decay_scale, device H *state,
                                   device float *output, constant DeltaParams &params, uint2 group, uint lane,
                                   uint part, threadgroup float (&reads)[DELTA_LANES][32],
                                   threadgroup float (&outs)[DELTA_LANES][32]) {
    const uint head = group.x;
    const uint column = group.y * 32 + lane;
    const uint key_head = delta_key_head(head, params);
    const ulong key_span = ulong(params.key_heads) * 128;
    const ulong channels = 2 * key_span + ulong(params.value_heads) * 128;
    device H *s = state + ulong(head) * 128 * 128;
    float4 st[4];
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = 4 * (part + 8 * i);
        st[i] = float4(float(s[ulong(row) * 128 + column]), float(s[ulong(row + 1) * 128 + column]),
                       float(s[ulong(row + 2) * 128 + column]), float(s[ulong(row + 3) * 128 + column]));
    }
    for (uint token = 0; token < params.tokens; ++token) {
        device const float *row = mixed + ulong(token) * channels;
        device const float *q = row + ulong(key_head) * 128;
        device const float *k = row + key_span + ulong(key_head) * 128;
        const ulong gate_index = ulong(token) * params.value_heads + head;
        const float decay = delta_decay(alpha[gate_index], dt_bias[head], decay_scale[head]);
        const float beta = delta_beta(beta_raw[gate_index]);
        float4 kc[4];
        float4 qc[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            kc[i] = delta_load4(k + 4 * (part + 8 * i));
            qc[i] = delta_load4(q + 4 * (part + 8 * i));
        }
        reads[part][lane] = delta_lane_read(st, kc, decay);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float p = delta_parts_met(&reads[0][lane], 32);
        const float v = row[2 * key_span + ulong(head) * 128 + column];
        outs[part][lane] = delta_lane_write(st, kc, qc, (v - p) * beta);
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            delta_round(st[i], H(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0) {
            output[(ulong(token) * params.value_heads + head) * 128 + column] =
                delta_parts_met(&outs[0][lane], 32) * params.query_scale;
        }
    }
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
        const uint row = 4 * (part + 8 * i);
        s[ulong(row) * 128 + column] = H(st[i].x);
        s[ulong(row + 1) * 128 + column] = H(st[i].y);
        s[ulong(row + 2) * 128 + column] = H(st[i].z);
        s[ulong(row + 3) * 128 + column] = H(st[i].w);
    }
}

template <typename H>
kernel void gated_delta_w128_parts_t(device const float *mixed [[buffer(0)]],
                                     device const float *alpha [[buffer(1)]],
                                     device const float *beta_raw [[buffer(2)]],
                                     device const float *dt_bias [[buffer(3)]],
                                     device const float *decay_scale [[buffer(4)]],
                                     device H *state [[buffer(5)]],
                                     device float *output [[buffer(6)]],
                                     constant DeltaParams &params [[buffer(7)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]],
                                     uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float reads[DELTA_LANES][32];
    threadgroup float outs[DELTA_LANES][32];
    gated_delta_parts_body<H>(mixed, alpha, beta_raw, dt_bias, decay_scale, state, output, params, group, lane, part,
                              reads, outs);
}

#define GATED_DELTA_W128_PARTS_INSTANCE(NAME, H)                                                     \
    template [[host_name(NAME)]] kernel void gated_delta_w128_parts_t<H>(                            \
        device const float *mixed [[buffer(0)]], device const float *alpha [[buffer(1)]],            \
        device const float *beta_raw [[buffer(2)]], device const float *dt_bias [[buffer(3)]],       \
        device const float *decay_scale [[buffer(4)]], device H *state [[buffer(5)]],                \
        device float *output [[buffer(6)]], constant DeltaParams &params [[buffer(7)]],              \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],       \
        uint part [[simdgroup_index_in_threadgroup]]);
GATED_DELTA_W128_PARTS_INSTANCE("gated_delta_w128_h16_parts", half)
GATED_DELTA_W128_PARTS_INSTANCE("gated_delta_w128_f32_parts", float)

// Weight formats the matrix-unit prompt product stages (`nax_gemm_h`), by instantiation.
constant uint GEMM_FORMAT_Q4K = 0;
constant uint GEMM_FORMAT_Q6K = 1;
constant uint GEMM_FORMAT_Q80 = 2;
constant uint GEMM_FORMAT_Q8STEP = 3;
constant uint GEMM_FORMAT_Q5K = 4;
constant uint GEMM_FORMAT_AFFINE = 5;
constant uint GEMM_FORMAT_BF16 = 6;
constant uint GEMM_FORMAT_MXFP4 = 7;
constant uint GEMM_FORMAT_NVFP4 = 8;

struct GemmParams {
    uint tokens;
    uint rows;
    uint columns;
    // As `block_offset`'s shift.
    uint group_shift;
    uint bits;
    uint group;
    // The virtual K groups of the product's order (`nax_decode_*`'s SIMD groups).
    uint split;
};

// `GemmParams` of an MLX affine product, its steps' header (`AFFINE_HEADER_*`) after them.
struct AffineGemmParams {
    uint tokens;
    uint rows;
    uint columns;
    uint group_shift;
    uint bits;
    uint group;
    uint split;
    uint header;
};

// What a 32-wide chunk of k starting at k0 shares across every element of it: the block it lies
// in and where inside the block. Computed once per chunk rather than once per staged element.
struct GemmChunk {
    uint block;
    uint quant_offset;
    // Q4_K: whether the chunk's quants are the high nibbles. Q6_K: unused.
    uint upper_nibble;
    // Q6_K: the quarter of the half the chunk is (0..3). Q5_K: the fifth-bit index (0..7) of the
    // chunk's sub-block. Q4_K: unused.
    uint quarter;
    uint scale_index;
};

template <uint Format>
inline GemmChunk gemm_chunk(uint k0) {
    GemmChunk chunk;
    if (Format == GEMM_FORMAT_Q4K) {
        uint sub_block = (k0 % 256) / 32;
        chunk.block = k0 / 256;
        chunk.quant_offset = 16 + 32 * (sub_block / 2);
        chunk.upper_nibble = sub_block % 2;
        chunk.quarter = 0;
        chunk.scale_index = sub_block;
    } else if (Format == GEMM_FORMAT_Q5K) {
        uint sub_block = (k0 % 256) / 32;
        chunk.block = k0 / 256;
        chunk.quant_offset = 48 + 32 * (sub_block / 2);
        chunk.upper_nibble = sub_block % 2;
        chunk.quarter = sub_block;
        chunk.scale_index = sub_block;
    } else if (Format == GEMM_FORMAT_Q6K) {
        uint offset = k0 % 256;
        uint h = offset / 128;
        uint quarter = (offset % 128) / 32;
        chunk.block = k0 / 256;
        chunk.quant_offset = 64 * h + (quarter % 2) * 32;
        chunk.upper_nibble = 0;
        chunk.quarter = quarter;
        chunk.scale_index = 8 * h + 2 * quarter;
    } else if (Format == GEMM_FORMAT_Q8STEP) {
        uint offset = k0 % 256;
        chunk.block = k0 / 256;
        chunk.quant_offset = 16 + offset;
        chunk.upper_nibble = 0;
        chunk.quarter = 0;
        chunk.scale_index = offset / 32;
    } else {
        chunk.block = k0 / 32;
        chunk.quant_offset = 2;
        chunk.upper_nibble = 0;
        chunk.quarter = 0;
        chunk.scale_index = 0;
    }
    return chunk;
}

// Element c of a chunk of weight row `row`, dequantised exactly as the matrix-vector kernels and
// the CPU reference form it.
template <uint Format>
inline float gemm_weight(device const uchar *weights, uint row, uint blocks_per_row, uint shift,
                         GemmChunk chunk, uint c) {
    if (Format == GEMM_FORMAT_Q4K) {
        device const uchar *source =
            weights + block_offset(row, chunk.block, blocks_per_row, Q4K_BLOCK_BYTES, shift);
        uchar2 scale_min = q4k_scale_min(source + 4, chunk.scale_index);
        float scale = q4k_half(source) * float(scale_min.x);
        float minimum = q4k_half(source + 2) * float(scale_min.y);
        uint byte = source[chunk.quant_offset + c];
        uint quant = chunk.upper_nibble ? (byte >> 4) : (byte & 15);
        return scale * float(quant) - minimum;
    }
    if (Format == GEMM_FORMAT_Q5K) {
        device const uchar *source =
            weights + block_offset(row, chunk.block, blocks_per_row, Q5K_BLOCK_BYTES, shift);
        uchar2 scale_min = q4k_scale_min(source + 4, chunk.scale_index);
        float scale = q4k_half(source) * float(scale_min.x);
        float minimum = q4k_half(source + 2) * float(scale_min.y);
        uint byte = source[chunk.quant_offset + c];
        uint quant = (chunk.upper_nibble ? (byte >> 4) : (byte & 15)) |
                     (((uint(source[16 + c]) >> chunk.quarter) & 1) << 4);
        return scale * float(quant) - minimum;
    }
    if (Format == GEMM_FORMAT_Q6K) {
        device const uchar *source =
            weights + block_offset(row, chunk.block, blocks_per_row, Q6K_BLOCK_BYTES, shift);
        uint quarter = chunk.quarter;
        uint low = source[chunk.quant_offset + c];
        uint high = source[128 + 32 * (chunk.scale_index / 8) + c];
        uint quant = (quarter < 2 ? (low & 15) : (low >> 4)) | (((high >> (2 * quarter)) & 3) << 4);
        device const char *scales = (device const char *)(source + 192);
        float scale = q4k_half(source + 208) * float(scales[chunk.scale_index + c / 16]);
        return scale * float(int(quant) - 32);
    }
    if (Format == GEMM_FORMAT_Q8STEP) {
        device const uchar *source =
            weights + block_offset(row, chunk.block, blocks_per_row, Q8_STEP_BYTES, shift);
        return q4k_half(source + 2 * chunk.scale_index) *
               float(int(source[chunk.quant_offset + c]) - 128);
    }
    device const uchar *source =
        weights + block_offset(row, chunk.block, blocks_per_row, Q80_BLOCK_BYTES, shift);
    return q4k_half(source) * float(((device const char *)(source + chunk.quant_offset))[c]);
}

// `values[i] *= scale`: the per-tensor scale of an NVFP4 plane, applied to a finished product.
struct ScaleParams {
    uint count;
    float scale;
};

kernel void scale_in_place_f32(device float *values [[buffer(0)]],
                               constant ScaleParams &params [[buffer(1)]],
                               uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        values[index] *= params.scale;
    }
}


// **Quark's dynamic MXFP4 quantize-dequantize of an activation row, in place** (ADR-0016 amendment
// of 2026-10-16, `tenta_reference::mxfp4::quark_mxfp4_qdq`, transcribed): one thread a block of 32
// values. The block's scale is `2^(floor(log2(amax rounded to one mantissa bit, ties away)) - 2)`
// (E2M1's largest exponent is 2), each element `x / scale` is rounded to E2M1 with ties to the even
// code and saturated at 6, an element that rounds to zero answers +0, an infinite or NaN element
// passes through, and the value is the code times the scale.
static uint qdq_shift_and_round(uint mantissa, int tail_bits) {
    if (tail_bits == 0) {
        return mantissa;
    }
    if (tail_bits > 25) {
        return 0;
    }
    uint half_tail = 1u << (tail_bits - 1);
    uint tail = mantissa & ((1u << tail_bits) - 1u);
    uint kept = mantissa >> tail_bits;
    return (tail > half_tail || (tail == half_tail && (kept & 1u) == 1u)) ? kept + 1u : kept;
}

static float qdq_e2m1_round(float element) {
    uint bits = as_type<uint>(element);
    int exponent = int((bits >> 23) & 0xffu);
    if (exponent == 0xff) {
        return element;
    }
    uint mantissa = bits & 0x007fffffu;
    int mantissa_bits = 23;
    if (exponent != 0) {
        mantissa |= 1u << 23;
        mantissa_bits += 1;
    }
    int new_exponent = exponent - 127 + 1;
    int exponent_shift = new_exponent > 0 ? 0 : 1 - new_exponent;
    int tail_bits = 22 + exponent_shift;
    mantissa = qdq_shift_and_round(mantissa, tail_bits);
    if (mantissa == 0) {
        return 0.0f;
    }
    mantissa <<= tail_bits;
    uint biased = uint(exponent);
    if (mantissa >= (1u << mantissa_bits)) {
        if (exponent != 0) {
            mantissa >>= 1;
        }
        biased += 1;
    }
    float absolute = as_type<float>((biased << 23) + (mantissa & 0x007fffffu));
    if (absolute > 6.0f) {
        absolute = 6.0f;
    }
    return as_type<float>(as_type<uint>(absolute) + (bits & 0x80000000u));
}

// One block of 32 activations a SIMD group, a value a lane (so the reads and writes are one 128-byte
// line): the group's largest magnitude (NaN when any value is), the block's scale from it, and the
// lane's value quantized and scaled back. The kernels below share it.
static float qdq_lane(float x) {
    const bool any_nan = simd_any(isnan(x));
    const float largest = simd_max(isnan(x) ? 0.0f : fabs(x));
    const float amax = any_nan ? as_type<float>(0x7fc00000u) : largest;
    float scale;
    if (isnan(amax)) {
        scale = amax;
    } else {
        uint rounded = amax == 0.0f
            ? (1u << 23)
            : ((as_type<uint>(amax) + (1u << 21)) & 0xff800000u);
        int exponent = rounded == 0x7f800000u ? 0x7fffffff : int((rounded >> 23) & 0xffu) - 127;
        int unbiased = clamp(exponent == 0x7fffffff ? 127 : exponent - 2, -127, 127);
        scale = unbiased == -127 ? as_type<float>(1u << 22) : as_type<float>(uint(unbiased + 127) << 23);
    }
    // A scale of 2^-127 is a subnormal the device flushes, so a block that small (a zero block
    // among them) divides by multiplying 2^127 and multiplies back in two normal steps; what comes
    // out below the smallest normal float is flushed to zero.
    if (as_type<uint>(scale) == (1u << 22)) {
        return (qdq_e2m1_round(x * as_type<float>(0x7f000000u)) * as_type<float>(0x1f800000u))
            * as_type<float>(0x20000000u);
    }
    return qdq_e2m1_round(x / scale) * scale;
}

kernel void mxfp4_qdq_f32(device float *values [[buffer(0)]],
                          constant uint &blocks [[buffer(1)]],
                          uint element [[thread_position_in_grid]]) {
    if (element / 32 < blocks) {
        values[element] = qdq_lane(values[element]);
    }
}

// `destination[i] = source[i]` for `quads` four-float groups: the checkpoint of a recurrent state
// and the copies of a verify pass's recurrence inputs.
// Image rows into the embedding rows: row r of `output` (`width` floats) becomes the half row
// `map[r] - 1` of `rows` where `map[r]` is not zero, widened exactly; other rows are left alone.
kernel void substitute_rows_f32(device const uint *map [[buffer(0)]],
                                device const half *rows [[buffer(1)]],
                                device float *output [[buffer(2)]],
                                constant uint &width [[buffer(3)]],
                                uint2 index [[thread_position_in_grid]]) {
    if (index.x >= width) {
        return;
    }
    const uint source = map[index.y];
    if (source != 0) {
        output[index.y * width + index.x] = float(rows[(source - 1) * width + index.x]);
    }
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

kernel void copy_f32(device const float4 *source [[buffer(0)]],
                     device float4 *destination [[buffer(1)]],
                     constant uint &quads [[buffer(2)]],
                     uint index [[thread_position_in_grid]]) {
    if (index < quads) {
        destination[index] = source[index];
    }
}

// ---------------------------------------------------------------------------------------------
// widen_bf16_f32: `count` bf16 values widened exactly to `f32` (the bf16 activation road's rows handed to an `f32`
// reader: a DFlash tap, the head's row). One thread per value.
// ---------------------------------------------------------------------------------------------

kernel void widen_bf16_f32(device const bfloat *source [[buffer(0)]],
                           device float *destination [[buffer(1)]],
                           constant CountParams &params [[buffer(2)]],
                           uint index [[thread_position_in_grid]]) {
    if (index < params.count) {
        destination[index] = float(source[index]);
    }
}
