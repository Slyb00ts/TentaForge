// =============================================================================
// File: stream.metal
// Description: The Metal Stream program's own kernels for schedule class 5 (profile `qwen4-exp`, Qwen4-35B-A3B;
//              TF-P02-140 phase 3, slices 3 and 4): the gated residual (the stream's grouped norm, its write fused into
//              the next read's norm, the low-rank mix's scalars and the mixed read), the routed block (the router rule
//              with the shared expert's gate, the slot order and work list, the grouped gate/up and down expert
//              products over each expert's own plane, and the combine), the QSA indexer (prep, ring, scores, the
//              selection), the attention over the selected blocks, and the n-gram layer (gate, convolution, history).
// Example: compiled at run time after kernels.metal by StreamKernels::compile (its block decoders are read here)
// =============================================================================
// Every kernel assumes 32-lane SIMD groups. Each body opens with `#pragma clang fp contract(off)`: every product and
// sum written here is rounded on its own, nothing fused, as `tenta_schedule::routed` writes the combine. A block
// format's weight decoders are kernels.metal's (`q4k_weight`, `q6k_weight`, `q8_step_weight`, `fp_weight`) and keep
// their own arithmetic, so a weight is the value the gathers and the dense products read. An MLX affine expert stack
// has its own products: a decode pass's in `vec_decode_affine_lone_row`'s order (a row's sums those of
// `test_support::lone_row_affine_oracle`), a prompt chunk's on the matrix units (the delta rule).
//
// **A row's bits are its own** (CLAUDE.md, "One path"): no kernel here reads another row of the pass, no sum's order
// depends on the rows the pass holds, on where a row sits in it, or on the grid. A routed slot's expert product is a
// function of its own row and expert alone, whatever work item carries it.

// ---------------------------------------------------------------------------------------------
// The gated residual (ADR-0068 §2; `tenta_reference::qwen4_exp::gated_residual_read`):
//   n_b = (R_b * inverse_b) * g_b          a branch's hidden values, g the landed gain (1 + w)
//   [d | i] = down_inject n                 the existing products
//   low = silu(d / branches);  s = 2 sigmoid(i / branches)
//   u = up low                              the existing products
//   x = (sum_b sigmoid(u_b) * n_b) / branches, branch 0 first, the rest added in ascending order
// and after the block R_b += y * s_b, written inside the next read's norm.
// ---------------------------------------------------------------------------------------------

constant uint STREAM_NORM_THREADS = 256;

struct StreamNormParams {
    uint hidden;
    uint branches;
    float epsilon;
    // The write scalars a row (the inject count of the read that made them).
    uint scalar_stride;
};

// **A threadgroup's total of every thread's `partial`**: each SIMD group's `simd_sum`, then the eight group sums added
// in ascending group order from +0, the same in every thread.
inline float stream_block_total(float partial, threadgroup float *sums, uint lane, uint simd_group) {
    #pragma clang fp contract(off)
    float group_total = simd_sum(partial);
    if (lane == 0) {
        sums[simd_group] = group_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < STREAM_NORM_THREADS / 32; ++g) {
        total += sums[g];
    }
    return total;
}

// **The grouped norm of one branch of one row** (threadgroup (branch, row), 256 threads): thread t sums the squares of
// elements t, t + 256, ... in ascending order from +0, then `stream_block_total`; `inverse = 1 / sqrt(total / hidden +
// eps)` and `n = (x * inverse) * g`. Under HALF each normed value is also written rounded to half at its element of
// `half_normed`: the half copy the next matrix-unit product reads, the bits `f32_to_f16` gives the same float.
//
// Under INVERSE (`stream_norm_inverse_f16`, with HALF) the normed values are written only as their half copy, and the
// branch's `inverse` at `(row, branch)` of `normed` (`branches` a row): the folded read
// (`nax_affine_mix_read_stream_*`) makes each normed value again from the stream, `(x * inverse) * g`, the same word.
template <bool HALF, bool INVERSE, typename S = float, typename N = float>
inline void stream_norm_body(device const S *stream,
                             device const float *gain,
                             device N *normed,
                             device half *half_normed,
                             constant StreamNormParams &params,
                             uint2 group,
                             uint tid,
                             uint lane,
                             uint simd_group,
                             threadgroup float *sums) {
    #pragma clang fp contract(off)
    ulong at = (ulong(group.y) * params.branches + group.x) * params.hidden;
    device const S *x = stream + at;
    float partial = 0.0f;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        partial += float(x[i]) * float(x[i]);
    }
    float total = stream_block_total(partial, sums, lane, simd_group);
    float inverse = 1.0f / sqrt(total / float(params.hidden) + params.epsilon);
    if (INVERSE && tid == 0) {
        normed[ulong(group.y) * params.branches + group.x] = N(inverse);
    }
    device const float *g = gain + ulong(group.x) * params.hidden;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        float value = (float(x[i]) * inverse) * g[i];
        if (!INVERSE) {
            normed[at + i] = N(value);
        }
        if (HALF) {
            half_normed[at + i] = half(value);
        }
    }
}

kernel void stream_norm_f32(device const float *stream [[buffer(0)]],
                            device const float *gain [[buffer(1)]],
                            device float *normed [[buffer(2)]],
                            constant StreamNormParams &params [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_norm_body<false, false>(stream, gain, normed, nullptr, params, group, tid, lane, simd_group, sums);
}

kernel void stream_norm_f16(device const float *stream [[buffer(0)]],
                            device const float *gain [[buffer(1)]],
                            device float *normed [[buffer(2)]],
                            device half *half_normed [[buffer(3)]],
                            constant StreamNormParams &params [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_norm_body<true, false>(stream, gain, normed, half_normed, params, group, tid, lane, simd_group, sums);
}

// The bf16 activation road's norm (ADR-0050 amendment of 2026-12-13): the bf16 stream normed into bf16 rows, the sums
// `f32` (MLX's `rms_norm` over a bf16 model).
kernel void stream_norm_bf16(device const bfloat *stream [[buffer(0)]],
                             device const float *gain [[buffer(1)]],
                             device bfloat *normed [[buffer(2)]],
                             constant StreamNormParams &params [[buffer(3)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_norm_body<false, false, bfloat, bfloat>(stream, gain, normed, nullptr, params, group, tid, lane, simd_group,
                                                   sums);
}

// The elements a thread of a norm owns where the hidden rows are 2,048 wide, the release's.
constant uint STREAM_NORM_HELD = 8;

// **[`stream_write_norm_body`] with a thread's elements held in registers** (rows of `STREAM_NORM_HELD * STREAM_NORM_THREADS`):
// each of its reads is asked for before the first is waited for, and a written value is not read back. The same words: a thread's squares
// in ascending order, then `stream_block_total`. Six rows took 2.6 against 3.9 us (M5 Max, 2026-12-26).
template <bool HALF, bool INVERSE, typename S, typename N>
inline void stream_write_norm_held(thread const float (&y)[STREAM_NORM_HELD],
                                   device S *x,
                                   float scalar,
                                   device const float *gain,
                                   device N *normed,
                                   device N *inverse_at,
                                   device half *half_normed,
                                   constant StreamNormParams &params,
                                   uint tid,
                                   uint lane,
                                   uint simd_group,
                                   threadgroup float *sums) {
    #pragma clang fp contract(off)
    float value[STREAM_NORM_HELD];
    float gains[STREAM_NORM_HELD];
    #pragma unroll
    for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
        value[k] = float(x[k * STREAM_NORM_THREADS]);
        gains[k] = gain[k * STREAM_NORM_THREADS];
    }
    float partial = 0.0f;
    #pragma unroll
    for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
        const float term = y[k] * scalar;
        value[k] = float(S(value[k] + term));
        partial += value[k] * value[k];
    }
    #pragma unroll
    for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
        x[k * STREAM_NORM_THREADS] = S(value[k]);
    }
    const float total = stream_block_total(partial, sums, lane, simd_group);
    const float inverse = 1.0f / sqrt(total / float(params.hidden) + params.epsilon);
    if (INVERSE && tid == 0) {
        *inverse_at = N(inverse);
    }
    #pragma unroll
    for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
        const float out = (value[k] * inverse) * gains[k];
        if (!INVERSE) {
            normed[k * STREAM_NORM_THREADS] = N(out);
        }
        if (HALF) {
            half_normed[k * STREAM_NORM_THREADS] = half(out);
        }
    }
}

// **The write, then the next read's norm** (threadgroup (branch, row)): `R_b = R_b + y * s_b` for each element the
// thread owns, written back, and the norm of the written values as `stream_norm_f32` takes it (under HALF its half
// copy too, as `stream_norm_f16` writes it).
template <bool HALF, bool INVERSE, typename S = float, typename N = float>
inline void stream_write_norm_body(device S *stream,
                                   device const S *output,
                                   device const float *scalars,
                                   device const float *gain,
                                   device N *normed,
                                   device half *half_normed,
                                   constant StreamNormParams &params,
                                   uint2 group,
                                   uint tid,
                                   uint lane,
                                   uint simd_group,
                                   threadgroup float *sums) {
    #pragma clang fp contract(off)
    ulong at = (ulong(group.y) * params.branches + group.x) * params.hidden;
    device S *x = stream + at;
    device const S *y = output + ulong(group.y) * params.hidden;
    float s = scalars[ulong(group.y) * params.scalar_stride + group.x];
    if (params.hidden == STREAM_NORM_HELD * STREAM_NORM_THREADS) {
        float held[STREAM_NORM_HELD];
        #pragma unroll
        for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
            held[k] = float(y[k * STREAM_NORM_THREADS + tid]);
        }
        stream_write_norm_held<HALF, INVERSE>(held, x + tid, s, gain + ulong(group.x) * params.hidden + tid,
                                              normed + at + tid, normed + ulong(group.y) * params.branches + group.x,
                                              half_normed + at + tid, params, tid, lane, simd_group, sums);
        return;
    }
    float partial = 0.0f;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        // (bf16) the sum rounded once where it is stored, its norm the stored value's
        float term = float(y[i]) * s;
        float value = float(S(float(x[i]) + term));
        x[i] = S(value);
        partial += value * value;
    }
    float total = stream_block_total(partial, sums, lane, simd_group);
    float inverse = 1.0f / sqrt(total / float(params.hidden) + params.epsilon);
    if (INVERSE && tid == 0) {
        normed[ulong(group.y) * params.branches + group.x] = N(inverse);
    }
    device const float *g = gain + ulong(group.x) * params.hidden;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        float value = (float(x[i]) * inverse) * g[i];
        if (!INVERSE) {
            normed[at + i] = N(value);
        }
        if (HALF) {
            half_normed[at + i] = half(value);
        }
    }
}

kernel void stream_write_norm_f32(device float *stream [[buffer(0)]],
                                  device const float *output [[buffer(1)]],
                                  device const float *scalars [[buffer(2)]],
                                  device const float *gain [[buffer(3)]],
                                  device float *normed [[buffer(4)]],
                                  constant StreamNormParams &params [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_write_norm_body<false, false>(stream, output, scalars, gain, normed, nullptr, params, group, tid, lane,
                                         simd_group, sums);
}

kernel void stream_write_norm_f16(device float *stream [[buffer(0)]],
                                  device const float *output [[buffer(1)]],
                                  device const float *scalars [[buffer(2)]],
                                  device const float *gain [[buffer(3)]],
                                  device float *normed [[buffer(4)]],
                                  device half *half_normed [[buffer(5)]],
                                  constant StreamNormParams &params [[buffer(6)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_write_norm_body<true, false>(stream, output, scalars, gain, normed, half_normed, params, group, tid, lane,
                                        simd_group, sums);
}

// The bf16 activation road's write and norm: the bf16 block output written into the bf16 stream, each sum rounded once
// to bf16 where it is stored (MLX's `_hc_write`), then the stored stream normed into bf16 rows.
kernel void stream_write_norm_bf16(device bfloat *stream [[buffer(0)]],
                                   device const bfloat *output [[buffer(1)]],
                                   device const float *scalars [[buffer(2)]],
                                   device const float *gain [[buffer(3)]],
                                   device bfloat *normed [[buffer(4)]],
                                   constant StreamNormParams &params [[buffer(5)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_write_norm_body<false, false, bfloat, bfloat>(stream, output, scalars, gain, normed, nullptr, params, group,
                                                         tid, lane, simd_group, sums);
}

// The norms of a pass whose reads are folded into their `up` products from the stream: the half copy and each branch's
// inverse (`inverses`, `branches` a row), no `f32` normed rows.
kernel void stream_norm_inverse_f16(device const float *stream [[buffer(0)]],
                                    device const float *gain [[buffer(1)]],
                                    device float *inverses [[buffer(2)]],
                                    device half *half_normed [[buffer(3)]],
                                    constant StreamNormParams &params [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_norm_body<true, true>(stream, gain, inverses, half_normed, params, group, tid, lane, simd_group, sums);
}

kernel void stream_write_norm_inverse_f16(device float *stream [[buffer(0)]],
                                          device const float *output [[buffer(1)]],
                                          device const float *scalars [[buffer(2)]],
                                          device const float *gain [[buffer(3)]],
                                          device float *inverses [[buffer(4)]],
                                          device half *half_normed [[buffer(5)]],
                                          constant StreamNormParams &params [[buffer(6)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    stream_write_norm_body<true, true>(stream, output, scalars, gain, inverses, half_normed, params, group, tid, lane,
                                       simd_group, sums);
}

struct MixScalarsParams {
    uint rows;
    uint rank;
    uint injects;
    // The `[down | inject]` product's row (its plane's rows, padded to the product's tile).
    uint di_stride;
    float branches;
};

inline float stream_sigmoid(float x) {
    #pragma clang fp contract(off)
    return 1.0f / (1.0f + exp(-x));
}

// **The low-rank mix's activations and the write scalars** (a thread an output): `low[r] = v * sigmoid(v)` with
// `v = d[r] / branches`, and `s[b] = 2 * sigmoid(i[b] / branches)`. `Low` is `float`, or `half` (`stream_mix_scalars_f16`):
// each activation written only as its rounding to half, the bits `f32_to_f16` gives the `float` one, the copy the `up`
// product on the matrix units reads.
template <typename Low, typename D = float>
inline void stream_mix_scalars_body(device const D *di, device Low *low, device float *scalars,
                                    constant MixScalarsParams &params, uint index) {
    #pragma clang fp contract(off)
    uint per_row = params.rank + params.injects;
    if (index >= params.rows * per_row) {
        return;
    }
    uint row = index / per_row;
    uint i = index % per_row;
    float v = float(di[ulong(row) * params.di_stride + i]) / params.branches;
    float sigmoid = stream_sigmoid(v);
    if (i < params.rank) {
        const float activation = v * sigmoid;
        low[ulong(row) * params.rank + i] = Low(activation);
    } else {
        scalars[ulong(row) * params.injects + (i - params.rank)] = 2.0f * sigmoid;
    }
}

kernel void stream_mix_scalars_f32(device const float *di [[buffer(0)]],
                                   device float *low [[buffer(1)]],
                                   device float *scalars [[buffer(2)]],
                                   constant MixScalarsParams &params [[buffer(3)]],
                                   uint index [[thread_position_in_grid]]) {
    stream_mix_scalars_body<float>(di, low, scalars, params, index);
}

kernel void stream_mix_scalars_f16(device const float *di [[buffer(0)]],
                                   device half *low [[buffer(1)]],
                                   device float *scalars [[buffer(2)]],
                                   constant MixScalarsParams &params [[buffer(3)]],
                                   uint index [[thread_position_in_grid]]) {
    stream_mix_scalars_body<half>(di, low, scalars, params, index);
}

// The bf16 activation road's mix scalars: the `[down | inject]` product's bf16 rows in, the activations bf16 (the `up`
// product's operand), the write scalars `f32`.
kernel void stream_mix_scalars_bf16(device const bfloat *di [[buffer(0)]],
                                    device bfloat *low [[buffer(1)]],
                                    device float *scalars [[buffer(2)]],
                                    constant MixScalarsParams &params [[buffer(3)]],
                                    uint index [[thread_position_in_grid]]) {
    stream_mix_scalars_body<bfloat, bfloat>(di, low, scalars, params, index);
}

struct MixReadParams {
    uint rows;
    uint hidden;
    uint branches;
    // The `up` product's row (at least branches * hidden).
    uint up_stride;
};

// **The block input** (a thread an output): `x[c] = (sum_b sigmoid(u_b[c]) * n_b[c]) / branches`, branch 0 first.
inline float stream_mix_read_value(device const float *up, device const float *normed,
                                   constant MixReadParams &params, uint index) {
    #pragma clang fp contract(off)
    uint row = index / params.hidden;
    uint c = index % params.hidden;
    device const float *u = up + ulong(row) * params.up_stride;
    device const float *n = normed + ulong(row) * params.branches * params.hidden;
    float sum = 0.0f;
    for (uint b = 0; b < params.branches; ++b) {
        float term = stream_sigmoid(u[b * params.hidden + c]) * n[b * params.hidden + c];
        sum = b == 0 ? term : sum + term;
    }
    return sum / float(params.branches);
}

kernel void stream_mix_read_f32(device const float *up [[buffer(0)]],
                                device const float *normed [[buffer(1)]],
                                device float *mixed [[buffer(2)]],
                                constant MixReadParams &params [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.hidden) {
        return;
    }
    mixed[index] = stream_mix_read_value(up, normed, params, index);
}

// **The block input and its half copy** (several decode rows or a verify, whose next product is the decode tile): the
// same `f32` value, and its rounding to half, the bits `f32_to_f16` gives it, which that product reads in place of its
// own conversion.
kernel void stream_mix_read_f16(device const float *up [[buffer(0)]],
                                device const float *normed [[buffer(1)]],
                                device float *mixed [[buffer(2)]],
                                device half *copy [[buffer(3)]],
                                constant MixReadParams &params [[buffer(4)]],
                                uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.hidden) {
        return;
    }
    const float value = stream_mix_read_value(up, normed, params, index);
    mixed[index] = value;
    copy[index] = half(value);
}

// **The block input and its bf16 copy** (a prompt pass's routed block): the same `f32` value, and its one rounding to
// bf16, the operand the prompt expert tiles (`nax_expert_gate_up_affine_prompt_*`) read in place of the `f32` row.
kernel void stream_mix_read_bf16(device const float *up [[buffer(0)]],
                                 device const float *normed [[buffer(1)]],
                                 device float *mixed [[buffer(2)]],
                                 device bfloat *copy [[buffer(3)]],
                                 constant MixReadParams &params [[buffer(4)]],
                                 uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.hidden) {
        return;
    }
    const float value = stream_mix_read_value(up, normed, params, index);
    mixed[index] = value;
    copy[index] = bfloat(value);
}

// ---------------------------------------------------------------------------------------------
// The routed block (ADR-0068 amendment of 2026-12-08, decisions 3 and 6; `tenta_schedule::routed`):
//   the router rule, the slot order and the work list, the grouped expert products, the combine.
// ---------------------------------------------------------------------------------------------

constant uint ROUTE_THREADS = 256;

// **A router's four values as one load of its own element alignment** (a view of the vector arena keeps four bytes,
// `VIEW_ALIGNMENT`: an `f32` router may begin at a word 2 mod 4, so no load here asks the 16 bytes of a `float4` or the 8 of
// a `bfloat4`): `packed_float4` for an `f32` router, `packed_bfloat4` for a release's `bf16` one, widened exactly.
template <typename W> struct route_quad;
template <> struct route_quad<float> {
    typedef packed_float4 type;
};
template <> struct route_quad<bfloat> {
    typedef packed_bfloat4 type;
};
constant uint ROUTE_MOST_EXPERTS = 512;
constant uint ROUTE_MOST_TOP_K = 16;

struct RouteParams {
    uint hidden;
    uint experts;
    uint top_k;
};

// `a` ranks above `b` (`tenta_schedule::routed::ranks_above`): a number above every NaN, a larger value first, the
// lower index on ties.
inline bool route_ranks_above(uint a, float va, uint b, float vb) {
    bool a_nan = isnan(va);
    bool b_nan = isnan(vb);
    if (a_nan != b_nan) {
        return b_nan;
    }
    if (a_nan) {
        return a < b;
    }
    return va > vb || (va == vb && a < b);
}

// A chance's place in `route_ranks_above`'s order of values as an integer: a NaN below every number (zero), a number
// by its bits made monotone (the sign's flip), a zero of either sign the same key (they compare equal). Two chances'
// keys compare as `route_ranks_above` compares their values; equal keys fall to the index, as there.
inline uint route_rank_key(float value) {
    if (isnan(value)) {
        return 0u;
    }
    const uint bits = as_type<uint>(value == 0.0f ? 0.0f : value);
    return (bits & 0x80000000u) != 0 ? ~bits : bits | 0x80000000u;
}

// **The router's logits** (threadgroup (eight experts, a row), 256 threads): SIMD group g of threadgroup x scores expert
// `8x + g` of row y, the expert past the last the shared expert's gate row; lane l sums x[j] * w[j] over j = l, l + 32, ...
// in ascending order from +0, then `simd_sum`. `logits` holds `experts + 1` a row. A lane loads eight of its terms
// before it adds them (the same products and sums in the same order): the router is read cold once a step, and a lane
// that waits on each load before the next is latency-bound.
// One logit of a row: lane l sums x[j] * w[j] over j = l, l + 32, ... from +0, `w` of `T` widened as it is read.
template <typename T>
inline float stream_route_logit(device const float *x, device const T *w, uint hidden, uint lane) {
    #pragma clang fp contract(off)
    float partial = 0.0f;
    uint j = lane;
    for (; j + 7 * 32 < hidden; j += 8 * 32) {
        float xs[8];
        float ws[8];
        for (uint k = 0; k < 8; ++k) {
            xs[k] = x[j + 32 * k];
            ws[k] = float(w[j + 32 * k]);
        }
        for (uint k = 0; k < 8; ++k) {
            partial += xs[k] * ws[k];
        }
    }
    for (; j < hidden; j += 32) {
        partial += x[j] * float(w[j]);
    }
    return simd_sum(partial);
}

template <typename W>
kernel void stream_route_logits_t(device const float *input [[buffer(0)]],
                                    device const W *router [[buffer(1)]],
                                    device const float *shared_gate [[buffer(2)]],
                                    device float *logits [[buffer(3)]],
                                    constant RouteParams &params [[buffer(4)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    uint experts = params.experts;
    uint e = group.x * (ROUTE_THREADS / 32) + simd_group;
    if (e > experts) {
        return;
    }
    device const float *x = input + ulong(group.y) * params.hidden;
    const float total = e < experts ? stream_route_logit(x, router + ulong(e) * params.hidden, params.hidden, lane)
                                    : stream_route_logit(x, shared_gate, params.hidden, lane);
    if (lane == 0) {
        logits[ulong(group.y) * (experts + 1) + e] = total;
    }
}

// The router read as the release stores it (`f32`, or `bf16` widened exactly as it is read: the same terms).
#define ROUTE_LOGITS_INSTANCE(NAME, W)                                                                \
    template [[host_name(NAME)]] kernel void stream_route_logits_t<W>(                               \
        device const float *input [[buffer(0)]], device const W *router [[buffer(1)]],               \
        device const float *shared_gate [[buffer(2)]], device float *logits [[buffer(3)]],           \
        constant RouteParams &params [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],    \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);
ROUTE_LOGITS_INSTANCE("stream_route_logits_f32", float)
ROUTE_LOGITS_INSTANCE("stream_route_logits_bf16r", bfloat)

// **A prompt chunk's router logits on the matrix units** (the delta rule: a prompt token's bits are its own; owner's
// approval through the coordinator, 2026-12-10). A threadgroup of four SIMD groups answers 32 rows by 32 logits (the
// experts', then the shared expert's gate logit past the last expert), SIMD group g rows 8g to 8g + 7; K is staged 32
// columns at a time, rows and logits past the pass's zero. Each logit is one `simdgroup_float8x8` accumulator from +0 over
// the 8 x 8 x 8 `f32` products in increasing k: it reads its own row of the input and its expert's row alone, so a row's
// logits are the same in any pass, whatever rows share its tile.
constant uint ROUTE_TILE = 32;
constant uint ROUTE_TILE_THREADS = 128;

template <typename I, typename W>
kernel void stream_route_logits_prompt_t(device const I *input [[buffer(0)]],
                                           device const W *router [[buffer(1)]],
                                           device const float *shared_gate [[buffer(2)]],
                                           device float *logits [[buffer(3)]],
                                           constant RouteParams &params [[buffer(4)]],
                                           constant uint &rows [[buffer(5)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float x_tile[ROUTE_TILE * ROUTE_TILE];
    threadgroup float w_tile[ROUTE_TILE * ROUTE_TILE];
    const uint hidden = params.hidden;
    const uint logit_count = params.experts + 1;
    const uint first_logit = group.x * ROUTE_TILE;
    const uint first_row = group.y * ROUTE_TILE;
    // thread t stages row (and logit) t / 4's columns 8 (t % 4) .. + 8 of the stage
    const uint line = tid / 4;
    const uint part = 8 * (tid % 4);
    const uint row = first_row + line;
    const uint logit = first_logit + line;
    device const I *x_row = row < rows ? input + ulong(row) * hidden : nullptr;
    device const W *w_row = logit < params.experts ? router + ulong(logit) * hidden : nullptr;
    device const float *gate_row = logit == params.experts ? shared_gate : nullptr;
    simdgroup_float8x8 acc[ROUTE_TILE / 8];
    for (uint c = 0; c < ROUTE_TILE / 8; ++c) {
        acc[c] = simdgroup_float8x8(0.0f);
    }
    for (uint k = 0; k < hidden; k += ROUTE_TILE) {
        const float4 zero = float4(0.0f);
        *(threadgroup float4 *)(x_tile + line * ROUTE_TILE + part) =
            x_row != nullptr ? float4(*(device const vec<I, 4> *)(x_row + k + part)) : zero;
        *(threadgroup float4 *)(x_tile + line * ROUTE_TILE + part + 4) =
            x_row != nullptr ? float4(*(device const vec<I, 4> *)(x_row + k + part + 4)) : zero;
        *(threadgroup float4 *)(w_tile + line * ROUTE_TILE + part) =
            w_row != nullptr      ? float4(*(device const typename route_quad<W>::type *)(w_row + k + part))
            : gate_row != nullptr ? float4(*(device const packed_float4 *)(gate_row + k + part))
                                  : zero;
        *(threadgroup float4 *)(w_tile + line * ROUTE_TILE + part + 4) =
            w_row != nullptr      ? float4(*(device const typename route_quad<W>::type *)(w_row + k + part + 4))
            : gate_row != nullptr ? float4(*(device const packed_float4 *)(gate_row + k + part + 4))
                                  : zero;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < ROUTE_TILE; kk += 8) {
            simdgroup_float8x8 a;
            simdgroup_load(a, x_tile + 8 * simd_group * ROUTE_TILE + kk, ROUTE_TILE);
            for (uint c = 0; c < ROUTE_TILE / 8; ++c) {
                simdgroup_float8x8 b;
                simdgroup_load(b, w_tile + 8 * c * ROUTE_TILE + kk, ROUTE_TILE, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[c], a, b, acc[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint c = 0; c < ROUTE_TILE / 8; ++c) {
        simdgroup_store(acc[c], x_tile + 8 * simd_group * ROUTE_TILE + 8 * c, ROUTE_TILE);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint at = tid; at < ROUTE_TILE * ROUTE_TILE; at += ROUTE_TILE_THREADS) {
        const uint r = first_row + at / ROUTE_TILE;
        const uint e = first_logit + at % ROUTE_TILE;
        if (r < rows && e < logit_count) {
            logits[ulong(r) * logit_count + e] = x_tile[at];
        }
    }
}

#define ROUTE_LOGITS_PROMPT_INSTANCE(NAME, I, W)                                                     \
    template [[host_name(NAME)]] kernel void stream_route_logits_prompt_t<I, W>(                     \
        device const I *input [[buffer(0)]], device const W *router [[buffer(1)]],                   \
        device const float *shared_gate [[buffer(2)]], device float *logits [[buffer(3)]],           \
        constant RouteParams &params [[buffer(4)]], constant uint &rows [[buffer(5)]],               \
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],      \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
ROUTE_LOGITS_PROMPT_INSTANCE("stream_route_logits_prompt_f32", float, float)
ROUTE_LOGITS_PROMPT_INSTANCE("stream_route_logits_prompt_bf16r", float, bfloat)

// **One row's route** (threadgroup a row, 256 threads) from its logits (`stream_route_logits_f32`):
// - the largest logit `mx` (a NaN is never larger; exact in any order);
// - `e_i = exp(l_i - mx)`, `Z` thread t's e_t, e_{t+256}, ... from +0, then `stream_block_total`, `p_i = e_i / Z`;
// - the top k of the p_i by `route_ranks_above` (`stream_route_top_k`), in ascending expert order;
// - `Zk` the chosen p in ascending expert order from +0, each weight `p_i / Zk`;
// - the shared expert's gate `sigmoid(logit)`.
// The chances of row `row` (threadgroup a row, ROUTE_THREADS threads), seen by every thread.
inline void stream_route_chances(device const float *row_logits, constant RouteParams &params, uint row, uint tid,
                                 uint lane, uint simd_group, threadgroup float *logits, threadgroup float *chances,
                                 threadgroup float *sums, threadgroup float *most) {
    #pragma clang fp contract(off)
    uint experts = params.experts;
    for (uint e = tid; e <= experts; e += ROUTE_THREADS) {
        logits[e] = row_logits[ulong(row) * (experts + 1) + e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the largest number among the logits, -inf where none is one: a NaN never replaces it, so the order is free
    float held = -INFINITY;
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        held = logits[e] > held ? logits[e] : held;
    }
    held = simd_max(held);
    if (lane == 0) {
        most[simd_group] = held;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = -INFINITY;
    for (uint g = 0; g < ROUTE_THREADS / 32; ++g) {
        top = most[g] > top ? most[g] : top;
    }
    float partial = 0.0f;
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        float exponential = exp(logits[e] - top);
        chances[e] = exponential;
        partial += exponential;
    }
    float total = stream_block_total(partial, sums, lane, simd_group);
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        chances[e] = chances[e] / total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// **The k a route reads**: the shape's `top_k`, held to the threadgroup arrays' bound as `stream_route_top_k` holds it
// (`RoutedShape::new` refuses a larger one on the host; this keeps every read and write inside `picked` whatever the word
// says). Every route kernel reads its k here; a row's `ids` and `weights` stay `params.top_k` wide, the host's layout,
// which the host's bound makes the same figure.
inline uint stream_route_k(constant RouteParams &params) {
    return min(params.top_k, min(params.experts, ROUTE_MOST_TOP_K));
}

// The chosen experts' weights and the shared expert's gate, `picked` holding the top k in ascending expert order.
inline void stream_route_answer(device uint *ids, device float *weights, device float *gates,
                                constant RouteParams &params, uint row, uint tid, threadgroup float *logits,
                                threadgroup float *chances, threadgroup uint *picked) {
    #pragma clang fp contract(off)
    const uint k = stream_route_k(params);
    if (tid < k) {
        float chosen_total = 0.0f;
        for (uint rank = 0; rank < k; ++rank) {
            chosen_total += chances[picked[rank]];
        }
        uint expert = picked[tid];
        ids[ulong(row) * params.top_k + tid] = expert;
        weights[ulong(row) * params.top_k + tid] = chances[expert] / chosen_total;
    }
    if (tid == 0) {
        gates[row] = stream_sigmoid(logits[params.experts]);
    }
}

// **The top k of one row's chances** by `route_ranks_above` (`tenta_schedule::routed::ranks_above`, a strict total
// order: a number above every NaN, a larger value first, the lower index on ties), one argmax round a pick inside SIMD
// group 0 (lane l holds the experts l, l + 32, ...): each round takes the expert no unchosen one ranks above. The order is
// read off integer keys: `route_rank_key` of a chance is larger exactly where `route_ranks_above` puts it above another's
// on value, equal where it falls to the index. Every round takes one expert not taken before (`k <= experts`, the
// shape's rule), so `picked` holds k distinct experts in ascending order, whatever the chances hold (NaN, infinities):
// no write leaves `ROUTE_MOST_TOP_K`. Ends with a barrier; `picked` is then seen by every thread.
inline void stream_route_top_k(threadgroup const float *chances, uint experts, uint k, uint tid, uint lane,
                               uint simd_group, threadgroup uint *winners, threadgroup uint *picked) {
    k = min(k, min(experts, ROUTE_MOST_TOP_K));
    if (simd_group == 0) {
        constexpr uint HELD = ROUTE_MOST_EXPERTS / 32;
        uint keys[HELD];
        _Pragma("unroll") for (uint j = 0; j < HELD; ++j) {
            const uint e = j * 32 + lane;
            keys[j] = e < experts ? route_rank_key(chances[e]) : 0u;
        }
        uint taken = 0;
        for (uint round = 0; round < k; ++round) {
            uint best = experts;
            uint best_key = 0;
            _Pragma("unroll") for (uint j = 0; j < HELD; ++j) {
                const uint e = j * 32 + lane;
                if (e < experts && (taken & (1u << j)) == 0
                    && (best == experts || keys[j] > best_key)) {
                    best = e;
                    best_key = keys[j];
                }
            }
            for (ushort offset = 16; offset > 0; offset /= 2) {
                const uint other = simd_shuffle_xor(best, offset);
                const uint other_key = simd_shuffle_xor(best_key, offset);
                if (other != experts
                    && (best == experts || other_key > best_key || (other_key == best_key && other < best))) {
                    best = other;
                    best_key = other_key;
                }
            }
            if (best < experts && best % 32 == lane) {
                taken |= 1u << (best / 32);
            }
            if (lane == 0) {
                winners[round] = best;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the winners in ascending expert order: k distinct experts, so each rank is below k
    if (tid < k) {
        const uint mine = winners[tid];
        uint rank = 0;
        for (uint other = 0; other < k; ++other) {
            rank += winners[other] < mine ? 1u : 0u;
        }
        picked[min(rank, ROUTE_MOST_TOP_K - 1)] = mine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// **A pass's route** (threadgroup a row, 256 threads): `stream_route_chances`, the top k by `stream_route_top_k`, then
// the weights and the shared expert's gate. A row's words are its own whatever the pass; a one-row pass's are
// `stream_route_order_one_row`'s.
kernel void stream_route_f32(device const float *row_logits [[buffer(0)]],
                             device uint *ids [[buffer(1)]],
                             device float *weights [[buffer(2)]],
                             device float *gates [[buffer(3)]],
                             constant RouteParams &params [[buffer(4)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float logits[ROUTE_MOST_EXPERTS + 1];
    threadgroup float chances[ROUTE_MOST_EXPERTS];
    threadgroup uint picked[ROUTE_MOST_TOP_K];
    threadgroup uint winners[ROUTE_MOST_TOP_K];
    threadgroup float sums[ROUTE_THREADS / 32];
    threadgroup float most[ROUTE_THREADS / 32];
    stream_route_chances(row_logits, params, row, tid, lane, simd_group, logits, chances, sums, most);
    stream_route_top_k(chances, params.experts, stream_route_k(params), tid, lane, simd_group, winners, picked);
    stream_route_answer(ids, weights, gates, params, row, tid, logits, chances, picked);
}

// **A pass of one row's route and its slot order in one launch** (one threadgroup of 256): `stream_route_f32`'s words,
// then what `stream_route_order` writes for its slots. One row's k slots name k distinct experts in ascending order
// (`picked`), so slot s is the s-th sorted position (`order[s] = slot_of[s] = s`), each expert's offset is the count of
// chosen experts below it, and item s is `(picked[s], s, 1)`: the order kernel's figures, which are counts.
kernel void stream_route_order_one_row(device const float *row_logits [[buffer(0)]],
                                       device uint *ids [[buffer(1)]],
                                       device float *weights [[buffer(2)]],
                                       device float *gates [[buffer(3)]],
                                       device uint *order [[buffer(4)]],
                                       device uint *slot_of [[buffer(5)]],
                                       device uint *offsets [[buffer(6)]],
                                       device uint *work [[buffer(7)]],
                                       device uint *items [[buffer(8)]],
                                       constant RouteParams &params [[buffer(9)]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float logits[ROUTE_MOST_EXPERTS + 1];
    threadgroup float chances[ROUTE_MOST_EXPERTS];
    threadgroup uint picked[ROUTE_MOST_TOP_K];
    threadgroup float sums[ROUTE_THREADS / 32];
    threadgroup float most[ROUTE_THREADS / 32];
    threadgroup uint winners[ROUTE_MOST_TOP_K];
    const uint experts = params.experts;
    const uint k = stream_route_k(params);
    stream_route_chances(row_logits, params, 0, tid, lane, simd_group, logits, chances, sums, most);
    stream_route_top_k(chances, experts, k, tid, lane, simd_group, winners, picked);
    stream_route_answer(ids, weights, gates, params, 0, tid, logits, chances, picked);
    for (uint e = tid; e <= experts; e += ROUTE_THREADS) {
        uint below = 0;
        for (uint rank = 0; rank < k; ++rank) {
            below += picked[rank] < e ? 1u : 0u;
        }
        offsets[e] = below;
    }
    if (tid < k) {
        order[tid] = tid;
        slot_of[tid] = tid;
        work[3 * tid] = picked[tid];
        work[3 * tid + 1] = tid;
        work[3 * tid + 2] = 1;
    }
    if (tid == 0) {
        items[0] = k;
    }
}

struct OrderParams {
    uint slots;
    uint experts;
    // The work list's token tile.
    uint tokens;
};

// The slots a threadgroup of `stream_route_order` places (`ORDER_BLOCK` on the host): a pass of more slots counts each
// block's experts first (`stream_route_order_count`), one threadgroup a block.
constant uint ORDER_BLOCK = 1024;

// **Each block's count of each expert** (threadgroup a block of `ORDER_BLOCK` slots, 256 threads): `counts[block *
// experts + e]`, the block's slots naming expert `e`. An id at or past `experts` is not counted.
kernel void stream_route_order_count(device const uint *ids [[buffer(0)]],
                                     device uint *counts [[buffer(1)]],
                                     constant OrderParams &params [[buffer(2)]],
                                     uint block [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint held[ROUTE_MOST_EXPERTS];
    const uint experts = params.experts;
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        atomic_store_explicit(&held[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint first = block * ORDER_BLOCK;
    const uint last = min(params.slots, first + ORDER_BLOCK);
    for (uint s = first + tid; s < last; s += ROUTE_THREADS) {
        const uint e = ids[s];
        if (e < experts) {
            atomic_fetch_add_explicit(&held[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        counts[ulong(block) * experts + e] = atomic_load_explicit(&held[e], memory_order_relaxed);
    }
}

// **The exclusive prefix of `values[0 .. count)` in ascending order** (`count` at most `ROUTE_MOST_EXPERTS`, every
// thread of a 256-thread group calling): thread t sums its run of `ROUTE_MOST_EXPERTS / ROUTE_THREADS` values, the runs'
// sums are prefixed inside each SIMD group and across the groups, then each run is written. Integer sums, so the
// prefix is the serial one's whatever the order. Ends with a barrier.
inline void stream_order_prefix(threadgroup uint *values, uint count, uint tid, uint lane, uint simd_group,
                                threadgroup uint *group_totals) {
    constexpr uint RUN = ROUTE_MOST_EXPERTS / ROUTE_THREADS;
    constexpr uint GROUPS = ROUTE_THREADS / 32;
    uint run = 0;
    _Pragma("unroll") for (uint j = 0; j < RUN; ++j) {
        const uint e = tid * RUN + j;
        run += e < count ? values[e] : 0u;
    }
    const uint inside = simd_prefix_exclusive_sum(run);
    if (lane == 31) {
        group_totals[simd_group] = inside + run;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = inside;
    for (uint g = 0; g < simd_group; ++g) {
        before += group_totals[g];
    }
    _Pragma("unroll") for (uint j = 0; j < RUN; ++j) {
        const uint e = tid * RUN + j;
        if (e < count) {
            const uint value = values[e];
            values[e] = before;
            before += value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// **The pass's slot order and work list** (threadgroup a block of `ORDER_BLOCK` slots, 256 threads;
// `tenta_schedule::routed::routed_order` bit for bit): each expert's count over the pass and over the blocks before this
// one (its own block's counted here where the pass is one block, else read off `stream_route_order_count`'s `counts`),
// the offsets and each expert's first item a prefix in ascending expert order, then the block's slots of each expert
// placed in ascending slot order (so by row inside an expert) behind the blocks before it. The first threadgroup writes
// the offsets and the work list, each expert's items cut by the token tile: `work` holds `(expert, first position,
// count)` an item, `items[0]` the list's length. An id at or past `experts` is not placed.
//
// The block's slots are placed 256 at a time, a slot a thread: a slot's place inside its expert is the expert's slots in
// the blocks before, those placed before the 256, those of its expert in the SIMD groups before its own, then those on
// the lanes before its own. Every figure is a count, so the order is the definition's whatever the threads' timing or
// the number of blocks.
kernel void stream_route_order(device const uint *ids [[buffer(0)]],
                               device const uint *counts [[buffer(1)]],
                               device uint *order [[buffer(2)]],
                               device uint *slot_of [[buffer(3)]],
                               device uint *offsets [[buffer(4)]],
                               device uint *work [[buffer(5)]],
                               device uint *items [[buffer(6)]],
                               constant OrderParams &params [[buffer(7)]],
                               uint block [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint GROUPS = ROUTE_THREADS / 32;
    threadgroup atomic_uint own[ROUTE_MOST_EXPERTS];
    threadgroup uint firsts[ROUTE_MOST_EXPERTS];
    threadgroup uint first_items[ROUTE_MOST_EXPERTS];
    threadgroup uint placed[ROUTE_MOST_EXPERTS];
    threadgroup uint group_counts[GROUPS][ROUTE_MOST_EXPERTS];
    threadgroup uint group_totals[2][GROUPS];
    const uint experts = params.experts;
    const uint blocks = (params.slots + ORDER_BLOCK - 1) / ORDER_BLOCK;
    const uint first = block * ORDER_BLOCK;
    const uint last = min(params.slots, first + ORDER_BLOCK);
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        atomic_store_explicit(&own[e], 0u, memory_order_relaxed);
        for (uint g = 0; g < GROUPS; ++g) {
            group_counts[g][e] = 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (blocks == 1) {
        for (uint s = tid; s < params.slots; s += ROUTE_THREADS) {
            const uint e = ids[s];
            if (e < experts) {
                atomic_fetch_add_explicit(&own[e], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // each expert's count over the pass (`firsts`, prefixed below) and over the blocks before this one (`placed`)
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        uint total = 0;
        uint before = 0;
        if (blocks == 1) {
            total = atomic_load_explicit(&own[e], memory_order_relaxed);
        } else {
            for (uint b = 0; b < blocks; ++b) {
                const uint count = counts[ulong(b) * experts + e];
                before += b < block ? count : 0u;
                total += count;
            }
        }
        firsts[e] = total;
        first_items[e] = (total + params.tokens - 1) / params.tokens;
        placed[e] = before;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (block == 0) {
        // each expert's whole count, which the work list below and the pass's totals read
        for (uint e = tid; e < experts; e += ROUTE_THREADS) {
            atomic_store_explicit(&own[e], firsts[e], memory_order_relaxed);
        }
    }
    stream_order_prefix(firsts, experts, tid, lane, simd_group, group_totals[0]);
    stream_order_prefix(first_items, experts, tid, lane, simd_group, group_totals[1]);
    if (block == 0) {
        for (uint e = tid; e < experts; e += ROUTE_THREADS) {
            offsets[e] = firsts[e];
        }
        if (tid == 0) {
            // the last expert's prefix and its own figures
            const uint count = atomic_load_explicit(&own[experts - 1], memory_order_relaxed);
            offsets[experts] = firsts[experts - 1] + count;
            items[0] = first_items[experts - 1] + (count + params.tokens - 1) / params.tokens;
        }
    }
    for (uint base = first; base < last; base += ROUTE_THREADS) {
        const uint s = base + tid;
        const uint e = s < last ? ids[s] : experts;
        uint before = 0;
        uint same = 0;
        for (uint l = 0; l < 32; ++l) {
            const bool match = simd_shuffle(e, l) == e;
            same += match ? 1u : 0u;
            before += match && l < lane ? 1u : 0u;
        }
        // the last lane of its expert in the SIMD group writes the group's count of it
        const bool counter = e < experts && before + 1 == same;
        if (counter) {
            group_counts[simd_group][e] = same;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (e < experts) {
            uint rank = placed[e] + before;
            for (uint g = 0; g < simd_group; ++g) {
                rank += group_counts[g][e];
            }
            const uint position = firsts[e] + rank;
            order[position] = s;
            slot_of[s] = position;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x = tid; x < experts; x += ROUTE_THREADS) {
            uint held = 0;
            for (uint g = 0; g < GROUPS; ++g) {
                held += group_counts[g][x];
            }
            placed[x] += held;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (counter) {
            group_counts[simd_group][e] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (block == 0) {
        for (uint e = tid; e < experts; e += ROUTE_THREADS) {
            const uint count = atomic_load_explicit(&own[e], memory_order_relaxed);
            uint item = first_items[e];
            for (uint done = 0; done < count; done += params.tokens) {
                work[3 * item] = e;
                work[3 * item + 1] = firsts[e] + done;
                work[3 * item + 2] = min(params.tokens, count - done);
                ++item;
            }
        }
    }
}

// The expert planes' encodings (`StreamKernels`' pipelines, one each).
constant uint EXPERT_FORMAT_Q4K = 0;
constant uint EXPERT_FORMAT_Q6K = 1;
constant uint EXPERT_FORMAT_Q8STEP = 2;
constant uint EXPERT_FORMAT_BF16 = 3;

// The sorted positions one work item holds at most (the token tile `routed_order` cuts by), and the output rows of a
// threadgroup (a SIMD group each).
constant uint EXPERT_TOKENS = 8;
constant uint EXPERT_SIMD_GROUPS = 4;

struct ExpertParams {
    // The product's output rows and input columns, an expert plane's blocks a row and its interleave.
    uint rows;
    uint columns;
    uint steps;
    uint shift;
    // An expert's plane bytes of the first and the second stack (gate and up; the down product reads the first).
    uint plane_bytes;
    uint second_plane_bytes;
    // An affine plane's bits and group (zero for every other encoding).
    uint bits;
    uint group;
    // The pass's experts a row: a slot's row is its index over it.
    uint top_k;
    // An affine plane's step header (`AFFINE_HEADER_*`; zero for every other encoding).
    uint header;
};

template <uint Format>
inline float expert_weight(device const uchar *plane, uint row, uint column, constant ExpertParams &p) {
    if (Format == EXPERT_FORMAT_Q4K) {
        return q4k_weight(plane, row, column, p.steps, p.shift);
    } else if (Format == EXPERT_FORMAT_Q6K) {
        return q6k_weight(plane, row, column, p.steps, p.shift);
    } else if (Format == EXPERT_FORMAT_Q8STEP) {
        return q8_step_weight(plane, row, column, p.steps, p.shift);
    }
    return fp_weight<FP_FORMAT_BF16>(plane, row, column, p.steps, p.shift);
}

// **The grouped gate and up products with their activation** (threadgroup (work item, four output rows), a SIMD group a
// row): the item's expert's gate and up rows against each of its sorted positions' input row (row `order[s] / top_k` of
// `input`); lane l sums w[j] * x[j] over j = l, l + 32, ... in ascending order from +0, then `simd_sum`;
// `activated[s][r] = (g * sigmoid(g)) * u`. Items past `items[0]` leave at once.
template <uint Format>
kernel void stream_expert_gate_up(device const uchar *gate_planes [[buffer(0)]],
                                  device const uchar *up_planes [[buffer(1)]],
                                  device const float *input [[buffer(2)]],
                                  device const uint *order [[buffer(3)]],
                                  device const uint *work [[buffer(4)]],
                                  device const uint *items [[buffer(5)]],
                                  device float *activated [[buffer(6)]],
                                  constant ExpertParams &params [[buffer(7)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint row = group.y * EXPERT_SIMD_GROUPS + simd_group;
    if (group.x >= items[0] || row >= params.rows) {
        return;
    }
    uint expert = work[3 * group.x];
    uint first = work[3 * group.x + 1];
    uint count = min(work[3 * group.x + 2], EXPERT_TOKENS);
    device const uchar *gate = gate_planes + ulong(expert) * params.plane_bytes;
    device const uchar *up = up_planes + ulong(expert) * params.second_plane_bytes;
    device const float *x[EXPERT_TOKENS];
    float g[EXPERT_TOKENS];
    float u[EXPERT_TOKENS];
    for (uint t = 0; t < EXPERT_TOKENS; ++t) {
        uint slot = t < count ? order[first + t] : order[first];
        x[t] = input + ulong(slot / params.top_k) * params.columns;
        g[t] = 0.0f;
        u[t] = 0.0f;
    }
    for (uint column = lane; column < params.columns; column += 32) {
        float wg = expert_weight<Format>(gate, row, column, params);
        float wu = expert_weight<Format>(up, row, column, params);
        for (uint t = 0; t < count; ++t) {
            float v = x[t][column];
            g[t] += wg * v;
            u[t] += wu * v;
        }
    }
    for (uint t = 0; t < count; ++t) {
        float gate_total = simd_sum(g[t]);
        float up_total = simd_sum(u[t]);
        if (lane == 0) {
            activated[ulong(first + t) * params.rows + row] =
                (gate_total * stream_sigmoid(gate_total)) * up_total;
        }
    }
}

// **The grouped down product** (threadgroup (work item, four output rows)): the item's expert's down rows against each
// of its sorted positions' activated row, summed as the gate and up products sum, into `outputs[s][r]`.
template <uint Format>
kernel void stream_expert_down(device const uchar *planes [[buffer(0)]],
                               device const float *activated [[buffer(1)]],
                               device const uint *work [[buffer(2)]],
                               device const uint *items [[buffer(3)]],
                               device float *outputs [[buffer(4)]],
                               constant ExpertParams &params [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint row = group.y * EXPERT_SIMD_GROUPS + simd_group;
    if (group.x >= items[0] || row >= params.rows) {
        return;
    }
    uint expert = work[3 * group.x];
    uint first = work[3 * group.x + 1];
    uint count = min(work[3 * group.x + 2], EXPERT_TOKENS);
    device const uchar *down = planes + ulong(expert) * params.plane_bytes;
    float d[EXPERT_TOKENS];
    for (uint t = 0; t < EXPERT_TOKENS; ++t) {
        d[t] = 0.0f;
    }
    for (uint column = lane; column < params.columns; column += 32) {
        float w = expert_weight<Format>(down, row, column, params);
        for (uint t = 0; t < count; ++t) {
            d[t] += w * activated[ulong(first + t) * params.columns + column];
        }
    }
    for (uint t = 0; t < count; ++t) {
        float total = simd_sum(d[t]);
        if (lane == 0) {
            outputs[ulong(first + t) * params.rows + row] = total;
        }
    }
}

#define STREAM_EXPERT_INSTANCES(FORMAT, NAME)                                                              \
    template [[host_name("stream_expert_gate_up_" NAME)]] kernel void stream_expert_gate_up<FORMAT>(      \
        device const uchar *gate_planes [[buffer(0)]], device const uchar *up_planes [[buffer(1)]],       \
        device const float *input [[buffer(2)]], device const uint *order [[buffer(3)]],                  \
        device const uint *work [[buffer(4)]], device const uint *items [[buffer(5)]],                    \
        device float *activated [[buffer(6)]], constant ExpertParams &params [[buffer(7)]],               \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],            \
        uint simd_group [[simdgroup_index_in_threadgroup]]);                                               \
    template [[host_name("stream_expert_down_" NAME)]] kernel void stream_expert_down<FORMAT>(            \
        device const uchar *planes [[buffer(0)]], device const float *activated [[buffer(1)]],            \
        device const uint *work [[buffer(2)]], device const uint *items [[buffer(3)]],                    \
        device float *outputs [[buffer(4)]], constant ExpertParams &params [[buffer(5)]],                 \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],            \
        uint simd_group [[simdgroup_index_in_threadgroup]]);

STREAM_EXPERT_INSTANCES(EXPERT_FORMAT_Q4K, "q4k")
STREAM_EXPERT_INSTANCES(EXPERT_FORMAT_Q6K, "q6k")
STREAM_EXPERT_INSTANCES(EXPERT_FORMAT_Q8STEP, "q8step")
STREAM_EXPERT_INSTANCES(EXPERT_FORMAT_BF16, "bf16")

// ---------------------------------------------------------------------------------------------
// **The grouped MLX affine expert products** (an expert plane of 32-row groups, `shift` 5): a slot's product is
// `vec_decode_affine_lone_row`'s order over its own row, whatever item carries it, so its bits are
// `test_support::lone_row_affine_oracle`'s for its expert's plane. A threadgroup answers one work item's slots against
// one 32-row group of its expert's plane(s), a lane one weight row (the lanes' steps lie back to back); its `split`
// SIMD groups (`min(8, steps)`) take the row's 128-wide steps `b = g, g + split, ...` in increasing order. The step's
// codes are read once into registers and folded against each slot's row: for each scale group in column order, the
// activations against the codes in column order in one `fma` chain from +0 (`qx`) and the activations one after another
// from +0 (`xs`), then `acc = fma(scale, qx, fma(bias, xs, acc))`. The SIMD groups' sums meet in group order over
// EXPERT_AFFINE_SPLIT places (the missing ones +0), as the oracle's eight lanes do.
constant uint EXPERT_AFFINE_SPLIT = 8;

// A step's codes (`16 * BITS` bytes) as words, and the BITS bytes of chunk `stored` taken out of them.
template <uint BITS>
inline ulong expert_affine_chunk(thread const uint *w, uint stored) {
    const uint at = stored * BITS;
    const uint word = at / 4;
    const uint shift = (at % 4) * 8;
    const ulong low = ulong(w[word]) | (ulong(w[word + 1]) << 32);
    ulong packed = shift == 0 ? low : (low >> shift) | (ulong(w[word + 2]) << (64 - shift));
    return BITS == 8 ? packed : packed & ((1ul << (8 * BITS)) - 1ul);
}

template <uint BITS>
inline uint expert_affine_code(ulong packed, uint j) {
    if (8 * BITS <= 32) {
        return (uint(packed) >> (j * BITS)) & ((1u << BITS) - 1u);
    }
    if (BITS == 8) {
        return j < 4 ? (uint(packed) >> (8 * j)) & 255u : (uint(packed >> 32) >> (8 * (j - 4))) & 255u;
    }
    return uint((packed >> (j * BITS)) & ((1ul << BITS) - 1ul));
}

// One step's codes into `w` (WORDS = 4 * BITS words, two zero words after them).
template <uint BITS>
inline void expert_affine_codes(device const uchar *codes, thread uint *w) {
    constexpr uint WORDS = 4 * BITS;
    device const uint2 *pairs = (device const uint2 *)codes;
    _Pragma("unroll") for (uint i = 0; i < WORDS / 2; ++i) {
        const uint2 pair = pairs[i];
        w[2 * i] = pair.x;
        w[2 * i + 1] = pair.y;
    }
    w[WORDS] = 0;
    w[WORDS + 1] = 0;
}

// One step of one slot's row `x` (128 values) against one plane's codes `w` and the step's header (`step`, of
// `AFFINE_HEADER_*` `header`), onto `acc`.
template <uint BITS, uint GROUP>
inline float expert_affine_fold(device const uchar *step, uint header, thread const uint *w, device const float4 *x,
                                float acc) {
    #pragma clang fp contract(off)
    constexpr uint GROUPS = 128 / GROUP;
    constexpr uint CHUNKS = GROUP / 8;
    _Pragma("unroll") for (uint g = 0; g < GROUPS; ++g) {
        float qx = 0.0f;
        float xs = 0.0f;
        _Pragma("unroll") for (uint k = 0; k < CHUNKS; ++k) {
            const uint c = g * CHUNKS + k;
            const ulong packed = expert_affine_chunk<BITS>(w, (c % 2) * 8 + c / 2);
            const float4 x0 = x[2 * c];
            const float4 x1 = x[2 * c + 1];
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
                qx = fma(xv[j], float(expert_affine_code<BITS>(packed, j)), qx);
                xs += xv[j];
            }
        }
        const float2 pair = affine_pair(step, g, header);
        acc = fma(pair.x, qx, fma(pair.y, xs, acc));
    }
    return acc;
}

// Steps of a SIMD group whose input sums one call of `expert_row_sum` answers, a lane a sum.
template <uint GROUP>
constexpr constant uint EXPERT_SUMMED = 32 / (EXPERT_TOKENS * (128 / GROUP));

// **One input sum a lane, in the order a fold adds it**: four lanes a slot, theirs the groups of its row's steps from
// `first` on, `split` apart. All 32 output rows multiply the same sums, so each is added once.
template <uint GROUP>
inline float expert_row_sum(thread device const float *const *x, uint lane, uint count, uint first, uint split,
                            uint steps) {
    #pragma clang fp contract(off)
    constexpr uint GROUPS = 128 / GROUP;
    const uint of_slot = lane % (32 / EXPERT_TOKENS);
    const uint t = lane / (32 / EXPERT_TOKENS);
    const uint b = first + of_slot / GROUPS * split;
    if (t >= count || b >= steps) {
        return 0.0f;
    }
    device const float4 *own = (device const float4 *)(x[t] + b * 128 + of_slot % GROUPS * GROUP);
    float xs = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < GROUP / 4; ++i) {
        const float4 values = own[i];
        _Pragma("unroll") for (uint j = 0; j < 4; ++j) {
            xs += values[j];
        }
    }
    return xs;
}

// Eight values against the codes of chunk `stored`, onto `q`, value by value. Codes of four bits are converted four at a
// time.
template <uint BITS>
inline float expert_affine_dot(thread const uint *w, uint stored, thread const float *x, float q) {
    #pragma clang fp contract(off)
    if (BITS == 4) {
        const float4 even = float4(as_type<uchar4>(w[stored] & 0x0f0f0f0fu));
        const float4 odd = float4(as_type<uchar4>((w[stored] >> 4) & 0x0f0f0f0fu));
        _Pragma("unroll") for (uint j = 0; j < 4; ++j) {
            q = fma(x[2 * j], even[j], q);
            q = fma(x[2 * j + 1], odd[j], q);
        }
        return q;
    }
    const ulong packed = expert_affine_chunk<BITS>(w, stored);
    _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
        q = fma(x[j], float(expert_affine_code<BITS>(packed, j)), q);
    }
    return q;
}

// The same step of one slot's row against two planes' codes (the gate's and the up's) at once. Group `g`'s input sum lies
// in lane `at + g` of `sums`.
template <uint BITS, uint GROUP>
inline void expert_affine_fold_pair(device const uchar *gate_step, thread const uint *wg,
                                    device const uchar *up_step, thread const uint *wu, uint header,
                                    device const float4 *x, float sums, uint at, thread float &gate,
                                    thread float &up) {
    #pragma clang fp contract(off)
    constexpr uint GROUPS = 128 / GROUP;
    constexpr uint CHUNKS = GROUP / 8;
    _Pragma("unroll") for (uint g = 0; g < GROUPS; ++g) {
        float qg = 0.0f;
        float qu = 0.0f;
        const float xs = simd_shuffle(sums, at + g);
        _Pragma("unroll") for (uint k = 0; k < CHUNKS; ++k) {
            const uint c = g * CHUNKS + k;
            const uint stored = (c % 2) * 8 + c / 2;
            const float4 x0 = x[2 * c];
            const float4 x1 = x[2 * c + 1];
            const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
            qg = expert_affine_dot<BITS>(wg, stored, xv, qg);
            qu = expert_affine_dot<BITS>(wu, stored, xv, qu);
        }
        const float2 gate_pair = affine_pair(gate_step, g, header);
        const float2 up_pair = affine_pair(up_step, g, header);
        gate = fma(gate_pair.x, qg, fma(gate_pair.y, xs, gate));
        up = fma(up_pair.x, qu, fma(up_pair.y, xs, up));
    }
}

// **The grouped MLX affine gate and up products with their activation** (threadgroup (work item, 32-row group)):
// `activated[s][r] = (g * sigmoid(g)) * u` of each of the item's sorted positions, its input row `order[s] / top_k`.
template <uint BITS, uint GROUP>
kernel void stream_expert_gate_up_affine_t(device const uchar *gate_planes [[buffer(0)]],
                                           device const uchar *up_planes [[buffer(1)]],
                                           device const float *input [[buffer(2)]],
                                           device const uint *order [[buffer(3)]],
                                           device const uint *work [[buffer(4)]],
                                           device const uint *items [[buffer(5)]],
                                           device float *activated [[buffer(6)]],
                                           constant ExpertParams &params [[buffer(7)]],
                                           uint2 group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float gate_partial[EXPERT_AFFINE_SPLIT][EXPERT_TOKENS][32];
    threadgroup float up_partial[EXPERT_AFFINE_SPLIT][EXPERT_TOKENS][32];
    if (group.x >= items[0]) {
        return;
    }
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    constexpr uint WORDS = 4 * BITS;
    const uint split = min(EXPERT_AFFINE_SPLIT, params.steps);
    const uint expert = work[3 * group.x];
    const uint first = work[3 * group.x + 1];
    const uint count = min(work[3 * group.x + 2], EXPERT_TOKENS);
    const uint row = group.y * 32 + lane;
    device const uchar *gate = gate_planes + ulong(expert) * params.plane_bytes;
    device const uchar *up = up_planes + ulong(expert) * params.second_plane_bytes;
    device const float *x[EXPERT_TOKENS];
    float g[EXPERT_TOKENS];
    float u[EXPERT_TOKENS];
    _Pragma("unroll") for (uint t = 0; t < EXPERT_TOKENS; ++t) {
        const uint slot = order[first + (t < count ? t : 0)];
        x[t] = input + ulong(slot / params.top_k) * params.columns;
        g[t] = 0.0f;
        u[t] = 0.0f;
    }
    float sums = 0.0f;
    uint n = 0;
    for (uint b = simd_group; b < params.steps; b += split, ++n) {
        if (n % EXPERT_SUMMED<GROUP> == 0) {
            sums = expert_row_sum<GROUP>(x, lane, count, b, split, params.steps);
        }
        device const uchar *gs = gate + block_offset(row, b, params.steps, step_bytes, 5);
        device const uchar *us = up + block_offset(row, b, params.steps, step_bytes, 5);
        uint wg[WORDS + 2];
        uint wu[WORDS + 2];
        expert_affine_codes<BITS>(gs + header_bytes, wg);
        expert_affine_codes<BITS>(us + header_bytes, wu);
        _Pragma("unroll") for (uint t = 0; t < EXPERT_TOKENS; ++t) {
            if (t < count) {
                expert_affine_fold_pair<BITS, GROUP>(gs, wg, us, wu, header, (device const float4 *)(x[t] + b * 128),
                                                     sums, (t * EXPERT_SUMMED<GROUP> + n % EXPERT_SUMMED<GROUP>) *
                                                               (128 / GROUP),
                                                     g[t], u[t]);
            }
        }
    }
    _Pragma("unroll") for (uint t = 0; t < EXPERT_TOKENS; ++t) {
        gate_partial[simd_group][t][lane] = g[t];
        up_partial[simd_group][t][lane] = u[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // a plane's rows padded to whole groups of 32: a padding row reads its plane's padding and writes nothing
    for (uint t = simd_group; row < params.rows && t < count; t += split) {
        float gate_total = gate_partial[0][t][lane];
        float up_total = up_partial[0][t][lane];
        for (uint s = 1; s < EXPERT_AFFINE_SPLIT; ++s) {
            gate_total += s < split ? gate_partial[s][t][lane] : 0.0f;
            up_total += s < split ? up_partial[s][t][lane] : 0.0f;
        }
        activated[ulong(first + t) * params.rows + row] = (gate_total * stream_sigmoid(gate_total)) * up_total;
    }
}

// **The grouped MLX affine down product** (threadgroup (work item, 32-row group)): `outputs[s][r]` of each of the
// item's sorted positions from its activated row.
template <uint BITS, uint GROUP>
kernel void stream_expert_down_affine_t(device const uchar *planes [[buffer(0)]],
                                        device const float *activated [[buffer(1)]],
                                        device const uint *work [[buffer(2)]],
                                        device const uint *items [[buffer(3)]],
                                        device float *outputs [[buffer(4)]],
                                        constant ExpertParams &params [[buffer(5)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float partial[EXPERT_AFFINE_SPLIT][EXPERT_TOKENS][32];
    if (group.x >= items[0]) {
        return;
    }
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    constexpr uint WORDS = 4 * BITS;
    const uint split = min(EXPERT_AFFINE_SPLIT, params.steps);
    const uint expert = work[3 * group.x];
    const uint first = work[3 * group.x + 1];
    const uint count = min(work[3 * group.x + 2], EXPERT_TOKENS);
    const uint row = group.y * 32 + lane;
    device const uchar *down = planes + ulong(expert) * params.plane_bytes;
    float d[EXPERT_TOKENS];
    _Pragma("unroll") for (uint t = 0; t < EXPERT_TOKENS; ++t) {
        d[t] = 0.0f;
    }
    for (uint b = simd_group; b < params.steps; b += split) {
        device const uchar *step = down + block_offset(row, b, params.steps, step_bytes, 5);
        uint w[WORDS + 2];
        expert_affine_codes<BITS>(step + header_bytes, w);
        _Pragma("unroll") for (uint t = 0; t < EXPERT_TOKENS; ++t) {
            if (t < count) {
                d[t] = expert_affine_fold<BITS, GROUP>(
                    step, header, w,
                    (device const float4 *)(activated + ulong(first + t) * params.columns + b * 128), d[t]);
            }
        }
    }
    _Pragma("unroll") for (uint t = 0; t < EXPERT_TOKENS; ++t) {
        partial[simd_group][t][lane] = d[t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = simd_group; row < params.rows && t < count; t += split) {
        float total = partial[0][t][lane];
        for (uint s = 1; s < EXPERT_AFFINE_SPLIT; ++s) {
            total += s < split ? partial[s][t][lane] : 0.0f;
        }
        outputs[ulong(first + t) * params.rows + row] = total;
    }
}

// **A pass of one row's grouped MLX affine gate and up products** (threadgroup (work item, 32-row group), 2 x
// EXPERT_AFFINE_SPLIT SIMD groups: the gate's partial sums, then the up's): every item of one row's pass holds one slot,
// so each SIMD group folds one plane's steps for it, `expert_affine_fold` in the order `stream_expert_gate_up_affine`
// folds them, and the sums meet in group order the same way. `activated[s][r]` is that kernel's word for word.
template <uint BITS, uint GROUP>
kernel void stream_expert_gate_up_one_row_affine_t(device const uchar *gate_planes [[buffer(0)]],
                                                   device const uchar *up_planes [[buffer(1)]],
                                                   device const float *input [[buffer(2)]],
                                                   device const uint *order [[buffer(3)]],
                                                   device const uint *work [[buffer(4)]],
                                                   device const uint *items [[buffer(5)]],
                                                   device float *activated [[buffer(6)]],
                                                   constant ExpertParams &params [[buffer(7)]],
                                                   uint2 group [[threadgroup_position_in_grid]],
                                                   uint lane [[thread_index_in_simdgroup]],
                                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float partial[2 * EXPERT_AFFINE_SPLIT][32];
    if (group.x >= items[0]) {
        return;
    }
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    constexpr uint WORDS = 4 * BITS;
    const uint split = min(EXPERT_AFFINE_SPLIT, params.steps);
    const uint expert = work[3 * group.x];
    const uint first = work[3 * group.x + 1];
    const uint row = group.y * 32 + lane;
    const bool is_up = simd_group >= EXPERT_AFFINE_SPLIT;
    const uint g = simd_group % EXPERT_AFFINE_SPLIT;
    device const uchar *plane =
        is_up ? up_planes + ulong(expert) * params.second_plane_bytes : gate_planes + ulong(expert) * params.plane_bytes;
    device const float *x = input + ulong(order[first] / params.top_k) * params.columns;
    float acc = 0.0f;
    for (uint b = g; b < params.steps; b += split) {
        device const uchar *step = plane + block_offset(row, b, params.steps, step_bytes, 5);
        uint w[WORDS + 2];
        expert_affine_codes<BITS>(step + header_bytes, w);
        acc = expert_affine_fold<BITS, GROUP>(step, header, w, (device const float4 *)(x + b * 128), acc);
    }
    partial[simd_group][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0 && row < params.rows) {
        float gate_total = partial[0][lane];
        float up_total = partial[EXPERT_AFFINE_SPLIT][lane];
        for (uint s = 1; s < EXPERT_AFFINE_SPLIT; ++s) {
            gate_total += s < split ? partial[s][lane] : 0.0f;
            up_total += s < split ? partial[EXPERT_AFFINE_SPLIT + s][lane] : 0.0f;
        }
        activated[ulong(first) * params.rows + row] = (gate_total * stream_sigmoid(gate_total)) * up_total;
    }
}

// ---------------------------------------------------------------------------------------------
// **A pass of one row's routed block in fewer launches** (`lone-decode-row`, role 23; oMLX's
// `omlx_qwen35_moe_gate_up_topk_*` and `omlx_qwen35_moe_down_combine_decode_*` in structure), every word the launches'
// they replace:
// - `stream_route_gate_up_one_row_affine` (threadgroup (rank, 32-row group), 2 x EXPERT_AFFINE_SPLIT SIMD groups): every
//   threadgroup works out the row's route from its logits as `stream_route_order_one_row` does, on its first
//   ROUTE_THREADS threads (the others take no part in a sum: their thread index is past every expert), the threadgroup
//   (0, 0) writes that kernel's words, and each threadgroup's gate and up products of its rank's expert are
//   `stream_expert_gate_up_one_row_affine`'s;
// - `stream_down_combine_one_row_affine` (threadgroup a 32-row group of the output, 2 x EXPERT_AFFINE_SPLIT SIMD groups):
//   each rank's down product as `stream_expert_down_affine` sums it (a step's partial sum a SIMD group, those past
//   `min(8, steps)` +0, met in group order), then the combine as `stream_combine_f32` writes it.
// ---------------------------------------------------------------------------------------------
constant uint ROUTED_ONE_ROW_GROUPS = 2 * EXPERT_AFFINE_SPLIT;

template <uint BITS, uint GROUP>
kernel void stream_route_gate_up_one_row_affine_t(device const float *row_logits [[buffer(0)]],
                                                  device const uchar *gate_planes [[buffer(1)]],
                                                  device const uchar *up_planes [[buffer(2)]],
                                                  device const float *input [[buffer(3)]],
                                                  device uint *ids [[buffer(4)]],
                                                  device float *weights [[buffer(5)]],
                                                  device float *gates [[buffer(6)]],
                                                  device uint *order [[buffer(7)]],
                                                  device uint *slot_of [[buffer(8)]],
                                                  device uint *offsets [[buffer(9)]],
                                                  device uint *work [[buffer(10)]],
                                                  device uint *items [[buffer(11)]],
                                                  device float *activated [[buffer(12)]],
                                                  constant RouteParams &route [[buffer(13)]],
                                                  constant ExpertParams &params [[buffer(14)]],
                                                  uint2 group [[threadgroup_position_in_grid]],
                                                  uint tid [[thread_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]],
                                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float logits[ROUTE_MOST_EXPERTS + 1];
    threadgroup float chances[ROUTE_MOST_EXPERTS];
    threadgroup uint picked[ROUTE_MOST_TOP_K];
    threadgroup float sums[ROUTED_ONE_ROW_GROUPS];
    threadgroup float most[ROUTED_ONE_ROW_GROUPS];
    threadgroup uint winners[ROUTE_MOST_TOP_K];
    threadgroup float partial[ROUTED_ONE_ROW_GROUPS][32];
    const uint experts = route.experts;
    const uint k = stream_route_k(route);
    // the route's threads are the first ROUTE_THREADS; the others' index lies past every expert and every rank, so
    // every loop of the route (`e <= experts`, `rank < k`) skips them: inert only while `experts <= ROUTE_MOST_EXPERTS`,
    // the cap `RoutedShape::new` refuses past (`stream_shape::ROUTE_MOST_EXPERTS`, 512), and `k <= ROUTE_MOST_TOP_K`
    const uint route_tid = tid < ROUTE_THREADS ? tid : ROUTE_MOST_EXPERTS + ROUTE_THREADS;
    stream_route_chances(row_logits, route, 0, route_tid, lane, simd_group, logits, chances, sums, most);
    stream_route_top_k(chances, experts, k, route_tid, lane, simd_group, winners, picked);
    if (group.x == 0 && group.y == 0) {
        stream_route_answer(ids, weights, gates, route, 0, route_tid, logits, chances, picked);
        for (uint e = route_tid; e <= experts; e += ROUTE_THREADS) {
            uint below = 0;
            for (uint rank = 0; rank < k; ++rank) {
                below += picked[rank] < e ? 1u : 0u;
            }
            offsets[e] = below;
        }
        if (route_tid < k) {
            order[route_tid] = route_tid;
            slot_of[route_tid] = route_tid;
            work[3 * route_tid] = picked[route_tid];
            work[3 * route_tid + 1] = route_tid;
            work[3 * route_tid + 2] = 1;
        }
        if (route_tid == 0) {
            items[0] = k;
        }
    }
    if (group.x >= k) {
        return;
    }
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    constexpr uint WORDS = 4 * BITS;
    const uint split = min(EXPERT_AFFINE_SPLIT, params.steps);
    const uint expert = picked[group.x];
    const uint first = group.x;
    const uint row = group.y * 32 + lane;
    const bool is_up = simd_group >= EXPERT_AFFINE_SPLIT;
    const uint g = simd_group % EXPERT_AFFINE_SPLIT;
    device const uchar *plane =
        is_up ? up_planes + ulong(expert) * params.second_plane_bytes : gate_planes + ulong(expert) * params.plane_bytes;
    // the slot's row: `order[first] / top_k`, row zero of a pass of one row
    device const float *x = input;
    float acc = 0.0f;
    for (uint b = g; b < params.steps; b += split) {
        device const uchar *step = plane + block_offset(row, b, params.steps, step_bytes, 5);
        uint w[WORDS + 2];
        expert_affine_codes<BITS>(step + header_bytes, w);
        acc = expert_affine_fold<BITS, GROUP>(step, header, w, (device const float4 *)(x + b * 128), acc);
    }
    partial[simd_group][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0 && row < params.rows) {
        float gate_total = partial[0][lane];
        float up_total = partial[EXPERT_AFFINE_SPLIT][lane];
        for (uint s = 1; s < EXPERT_AFFINE_SPLIT; ++s) {
            gate_total += s < split ? partial[s][lane] : 0.0f;
            up_total += s < split ? partial[EXPERT_AFFINE_SPLIT + s][lane] : 0.0f;
        }
        activated[ulong(first) * params.rows + row] = (gate_total * stream_sigmoid(gate_total)) * up_total;
    }
}

template <uint BITS, uint GROUP>
kernel void stream_down_combine_one_row_affine_t(device const uchar *planes [[buffer(0)]],
                                                 device const float *activated [[buffer(1)]],
                                                 device const uint *ids [[buffer(2)]],
                                                 device const float *weights [[buffer(3)]],
                                                 device const float *shared [[buffer(4)]],
                                                 device const float *gates [[buffer(5)]],
                                                 device float *combined [[buffer(6)]],
                                                 constant ExpertParams &params [[buffer(7)]],
                                                 uint tile [[threadgroup_position_in_grid]],
                                                 uint lane [[thread_index_in_simdgroup]],
                                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float partial[ROUTE_MOST_TOP_K][EXPERT_AFFINE_SPLIT][32];
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    constexpr uint WORDS = 4 * BITS;
    const uint k = min(params.top_k, ROUTE_MOST_TOP_K);
    const uint split = min(EXPERT_AFFINE_SPLIT, params.steps);
    const uint row = tile * 32 + lane;
    for (uint unit = simd_group; unit < k * split; unit += ROUTED_ONE_ROW_GROUPS) {
        const uint rank = unit / split;
        const uint g = unit % split;
        device const uchar *down = planes + ulong(ids[rank]) * params.plane_bytes;
        float d = 0.0f;
        for (uint b = g; b < params.steps; b += split) {
            device const uchar *step = down + block_offset(row, b, params.steps, step_bytes, 5);
            uint w[WORDS + 2];
            expert_affine_codes<BITS>(step + header_bytes, w);
            d = expert_affine_fold<BITS, GROUP>(
                step, header, w, (device const float4 *)(activated + ulong(rank) * params.columns + b * 128), d);
        }
        partial[rank][g][lane] = d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0 && row < params.rows) {
        float sum = 0.0f;
        for (uint rank = 0; rank < k; ++rank) {
            float total = partial[rank][0][lane];
            for (uint s = 1; s < EXPERT_AFFINE_SPLIT; ++s) {
                total += s < split ? partial[rank][s][lane] : 0.0f;
            }
            float term = weights[rank] * total;
            sum += term;
        }
        float shared_term = gates[0] * shared[row];
        combined[row] = sum + shared_term;
    }
}

#define STREAM_ROUTED_ONE_ROW_INSTANCE(BITS_, GROUP_)                                                                  \
    template [[host_name("stream_route_gate_up_one_row_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                    \
    stream_route_gate_up_one_row_affine_t<BITS_, GROUP_>(                                                               \
        device const float *row_logits [[buffer(0)]], device const uchar *gate_planes [[buffer(1)]],                 \
        device const uchar *up_planes [[buffer(2)]], device const float *input [[buffer(3)]],                        \
        device uint *ids [[buffer(4)]], device float *weights [[buffer(5)]], device float *gates [[buffer(6)]],      \
        device uint *order [[buffer(7)]], device uint *slot_of [[buffer(8)]], device uint *offsets [[buffer(9)]],    \
        device uint *work [[buffer(10)]], device uint *items [[buffer(11)]], device float *activated [[buffer(12)]], \
        constant RouteParams &route [[buffer(13)]], constant ExpertParams &params [[buffer(14)]],                    \
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                     \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);                 \
    template [[host_name("stream_down_combine_one_row_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                     \
    stream_down_combine_one_row_affine_t<BITS_, GROUP_>(                                                                \
        device const uchar *planes [[buffer(0)]], device const float *activated [[buffer(1)]],                       \
        device const uint *ids [[buffer(2)]], device const float *weights [[buffer(3)]],                             \
        device const float *shared [[buffer(4)]], device const float *gates [[buffer(5)]],                           \
        device float *combined [[buffer(6)]], constant ExpertParams &params [[buffer(7)]],                           \
        uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                         \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
#define STREAM_ROUTED_ONE_ROW_WIDTH(bits)                                                                             \
    STREAM_ROUTED_ONE_ROW_INSTANCE(bits, 32)                                                                          \
    STREAM_ROUTED_ONE_ROW_INSTANCE(bits, 64)                                                                          \
    STREAM_ROUTED_ONE_ROW_INSTANCE(bits, 128)
STREAM_ROUTED_ONE_ROW_WIDTH(2)
STREAM_ROUTED_ONE_ROW_WIDTH(3)
STREAM_ROUTED_ONE_ROW_WIDTH(4)
STREAM_ROUTED_ONE_ROW_WIDTH(5)
STREAM_ROUTED_ONE_ROW_WIDTH(6)
STREAM_ROUTED_ONE_ROW_WIDTH(8)

#define STREAM_EXPERT_AFFINE_INSTANCE(BITS_, GROUP_)                                                                    \
    template [[host_name("stream_expert_gate_up_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                           \
    stream_expert_gate_up_affine_t<BITS_, GROUP_>(                                                                      \
        device const uchar *gate_planes [[buffer(0)]], device const uchar *up_planes [[buffer(1)]],                  \
        device const float *input [[buffer(2)]], device const uint *order [[buffer(3)]],                             \
        device const uint *work [[buffer(4)]], device const uint *items [[buffer(5)]],                               \
        device float *activated [[buffer(6)]], constant ExpertParams &params [[buffer(7)]],                          \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                       \
        uint simd_group [[simdgroup_index_in_threadgroup]]);                                                          \
    template [[host_name("stream_expert_gate_up_one_row_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                   \
    stream_expert_gate_up_one_row_affine_t<BITS_, GROUP_>(                                                              \
        device const uchar *gate_planes [[buffer(0)]], device const uchar *up_planes [[buffer(1)]],                  \
        device const float *input [[buffer(2)]], device const uint *order [[buffer(3)]],                             \
        device const uint *work [[buffer(4)]], device const uint *items [[buffer(5)]],                               \
        device float *activated [[buffer(6)]], constant ExpertParams &params [[buffer(7)]],                          \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                       \
        uint simd_group [[simdgroup_index_in_threadgroup]]);                                                          \
    template [[host_name("stream_expert_down_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                              \
    stream_expert_down_affine_t<BITS_, GROUP_>(                                                                         \
        device const uchar *planes [[buffer(0)]], device const float *activated [[buffer(1)]],                       \
        device const uint *work [[buffer(2)]], device const uint *items [[buffer(3)]],                               \
        device float *outputs [[buffer(4)]], constant ExpertParams &params [[buffer(5)]],                            \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                       \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
#define STREAM_EXPERT_AFFINE_WIDTH(bits)                                                                              \
    STREAM_EXPERT_AFFINE_INSTANCE(bits, 32)                                                                           \
    STREAM_EXPERT_AFFINE_INSTANCE(bits, 64)                                                                           \
    STREAM_EXPERT_AFFINE_INSTANCE(bits, 128)
STREAM_EXPERT_AFFINE_WIDTH(2)
STREAM_EXPERT_AFFINE_WIDTH(3)
STREAM_EXPERT_AFFINE_WIDTH(4)
STREAM_EXPERT_AFFINE_WIDTH(5)
STREAM_EXPERT_AFFINE_WIDTH(6)
STREAM_EXPERT_AFFINE_WIDTH(8)

// ---------------------------------------------------------------------------------------------
// **The Gated DeltaNet's output norm and gate in one launch** (threadgroup a value head's row, 256 threads):
// `rms_norm_f32`'s body as written in kernels.metal (outside this file's contract pragmas, so under the same rule as
// that kernel), each normed value then gated as `sigmoid_gate_f32` gates it, `y * (1 / (1 + exp(-g)))`, with `g` the
// gate's word at the value's own place. Every word is the two kernels' (a device test holds them so).
// ---------------------------------------------------------------------------------------------
// Under HALF each gated value is also written rounded to half at its place of `half_output` (`stream_norm_gate_f16`): the
// half copy the output product on the matrix units reads, the bits `f32_to_f16` gives the same float.
template <bool HALF, typename S = float>
inline void stream_norm_gate_body(device const S *input,
                                  device const float *weight,
                                  device const S *gate,
                                  device S *output,
                                  device half *half_output,
                                  constant RmsNormParams &params,
                                  uint row,
                                  uint thread_index,
                                  uint threads,
                                  uint lane,
                                  uint simd_group,
                                  uint simd_groups,
                                  threadgroup float *partial) {
    device const S *x = input + ulong(row) * params.input_stride;
    device S *y = output + ulong(row) * params.columns;
    device const S *g = gate + ulong(row) * params.columns;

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
        float normed = float(x[column]) * inverse * weight[column];
        float value = normed * (1.0f / (1.0f + exp(-float(g[column]))));
        y[column] = S(value);
        if (HALF) {
            half_output[ulong(row) * params.columns + column] = half(value);
        }
    }
}

kernel void stream_norm_gate_f32(device const float *input [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device const float *gate [[buffer(2)]],
                                 device float *output [[buffer(3)]],
                                 constant RmsNormParams &params [[buffer(4)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    stream_norm_gate_body<false>(input, weight, gate, output, nullptr, params, row, thread_index, threads, lane,
                                 simd_group, simd_groups, partial);
}

kernel void stream_norm_gate_f16(device const float *input [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device const float *gate [[buffer(2)]],
                                 device float *output [[buffer(3)]],
                                 device half *half_output [[buffer(4)]],
                                 constant RmsNormParams &params [[buffer(5)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    stream_norm_gate_body<true>(input, weight, gate, output, half_output, params, row, thread_index, threads, lane,
                                simd_group, simd_groups, partial);
}

// The bf16 activation road's gated output norm: the delta rule's rows and the gates bf16, the gated rows bf16 (the
// output product's operand), every sum `f32` (MLX's `RMSNormGated` over a bf16 model).
kernel void stream_norm_gate_bf16(device const bfloat *input [[buffer(0)]],
                                  device const float *weight [[buffer(1)]],
                                  device const bfloat *gate [[buffer(2)]],
                                  device bfloat *output [[buffer(3)]],
                                  constant RmsNormParams &params [[buffer(4)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint threads [[threads_per_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]],
                                  uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    stream_norm_gate_body<false, bfloat>(input, weight, gate, output, nullptr, params, row, thread_index, threads, lane,
                                         simd_group, simd_groups, partial);
}

// ---------------------------------------------------------------------------------------------
// **A lone decode row's Gated DeltaNet step in one launch** (oMLX's `omlx_qwen4_gdn_decode_step` in structure;
// threadgroup a value head, GDN_STEP_THREADS threads), every word the launches' it replaces, each part written as the
// kernel it stands for (outside this file's contract pragmas, under those kernels' rule):
// - the head's key row and query row L2-normed as `l2_norm_f32` norms a row (a SIMD group a row) into threadgroup memory;
// - the delta rule as `gated_delta_w128_h16_parts` or `gated_delta_w128_f32_parts` runs one token (the state `H`, half
//   or `f32`), its four 32-column blocks' threadgroups as four blocks of eight SIMD groups here, the parts' partials
//   meeting in threadgroup memory in that kernel's tree, the state read and written in its own type;
// - the head's output norm and gate as `stream_norm_gate_f32` writes them, its 256 threads the first 256 here.
// The width-128 state alone (the host refuses any other width).
// ---------------------------------------------------------------------------------------------
constant uint GDN_STEP_THREADS = 1024;
constant uint GDN_WIDTH = 128;

struct GdnStepParams {
    uint key_heads;
    uint value_heads;
    float query_scale;
    uint grouped;
    float l2_epsilon;
    float norm_epsilon;
};

template <typename H>
kernel void stream_gdn_step_t(device const float *convolved [[buffer(0)]],
                                device const float *alpha [[buffer(1)]],
                                device const float *beta_raw [[buffer(2)]],
                                device const float *dt_bias [[buffer(3)]],
                                device const float *decay_scale [[buffer(4)]],
                                device H *state [[buffer(5)]],
                                device const float *norm_weight [[buffer(6)]],
                                device const float *gate [[buffer(7)]],
                                device float *output [[buffer(8)]],
                                constant GdnStepParams &params [[buffer(9)]],
                                uint head [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float q_normed[GDN_WIDTH];
    threadgroup float k_normed[GDN_WIDTH];
    threadgroup float reads[GDN_WIDTH / 32][DELTA_LANES][32];
    threadgroup float writes[GDN_WIDTH / 32][DELTA_LANES][32];
    threadgroup float outs[GDN_WIDTH];
    threadgroup float partial[32];
    const uint width = GDN_WIDTH;
    const uint key_head =
        params.grouped != 0 ? head / (params.value_heads / params.key_heads) : head % params.key_heads;
    const ulong key_span = ulong(params.key_heads) * width;
    // the query row (SIMD group 0) and the key row (SIMD group 1), each `l2_norm_f32`'s row
    if (simd_group < 2) {
        device const float *x = convolved + (simd_group == 0 ? 0 : key_span) + ulong(key_head) * width;
        threadgroup float *normed = simd_group == 0 ? q_normed : k_normed;
        float sum = 0.0f;
        for (uint column = lane; column < width; column += 32) {
            sum += x[column] * x[column];
        }
        sum = simd_sum(sum);
        const float root = sqrt(sum);
        float scale = 1.0f / (root < params.l2_epsilon ? params.l2_epsilon : root);  // a NaN stays NaN
        for (uint column = lane; column < width; column += 32) {
            float value = x[column];
            value *= scale;
            normed[column] = value;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the delta rule: block `simd_group / 8`'s part `simd_group % 8`, a lane a column
    {
        const uint block = simd_group / DELTA_LANES;
        const uint part = simd_group % DELTA_LANES;
        const uint column = block * 32 + lane;
        device H *s = state + ulong(head) * width * width;
        float4 st[4];
        float4 kc[4];
        float4 qc[4];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint row = 4 * (part + 8 * i);
            st[i] = float4(float(s[ulong(row) * width + column]), float(s[ulong(row + 1) * width + column]),
                           float(s[ulong(row + 2) * width + column]), float(s[ulong(row + 3) * width + column]));
            kc[i] = *(threadgroup const float4 *)&k_normed[row];
            qc[i] = *(threadgroup const float4 *)&q_normed[row];
        }
        const float decay = delta_decay(alpha[head], dt_bias[head], decay_scale[head]);
        const float beta = delta_beta(beta_raw[head]);
        reads[block][part][lane] = delta_lane_read(st, kc, decay);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float p = delta_parts_met(&reads[block][0][lane], 32);
        const float v = convolved[2 * key_span + ulong(head) * width + column];
        writes[block][part][lane] = delta_lane_write(st, kc, qc, (v - p) * beta);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0) {
            outs[column] = delta_parts_met(&writes[block][0][lane], 32) * params.query_scale;
        }
        // the one token's state, rounded once to the state's own type (the parts kernel's round and store)
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            const uint row = 4 * (part + 8 * i);
            s[ulong(row) * width + column] = H(st[i].x);
            s[ulong(row + 1) * width + column] = H(st[i].y);
            s[ulong(row + 2) * width + column] = H(st[i].z);
            s[ulong(row + 3) * width + column] = H(st[i].w);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the output norm and gate: `stream_norm_gate_f32` on its 256 threads, the first here
    constexpr uint NORM_THREADS = 256;
    const bool norm_thread = tid < NORM_THREADS;
    float sum = 0.0f;
    if (norm_thread) {
        for (uint column = tid; column < width; column += NORM_THREADS) {
            float value = outs[column];
            sum += value * value;
        }
    }
    sum = simd_sum(sum);
    if (norm_thread && lane == 0) {
        partial[simd_group] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        float total = lane < NORM_THREADS / 32 ? partial[lane] : 0.0f;
        total = simd_sum(total);
        if (lane == 0) {
            partial[0] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (norm_thread) {
        float inverse = 1.0f / sqrt(partial[0] / float(width) + params.norm_epsilon);
        device const float *g = gate + ulong(head) * width;
        device float *y = output + ulong(head) * width;
        for (uint column = tid; column < width; column += NORM_THREADS) {
            float normed = outs[column] * inverse * norm_weight[column];
            y[column] = normed * (1.0f / (1.0f + exp(-g[column])));
        }
    }
}

#define STREAM_GDN_STEP_INSTANCE(NAME, H)                                                      \
    template [[host_name(NAME)]] kernel void stream_gdn_step_t<H>(                             \
        device const float *convolved [[buffer(0)]], device const float *alpha [[buffer(1)]],        \
        device const float *beta_raw [[buffer(2)]], device const float *dt_bias [[buffer(3)]],       \
        device const float *decay_scale [[buffer(4)]], device H *state [[buffer(5)]],                \
        device const float *norm_weight [[buffer(6)]], device const float *gate [[buffer(7)]],       \
        device float *output [[buffer(8)]], constant GdnStepParams &params [[buffer(9)]],            \
        uint head [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],        \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);
STREAM_GDN_STEP_INSTANCE("stream_gdn_step_h16", half)
STREAM_GDN_STEP_INSTANCE("stream_gdn_step_f32", float)

// ---------------------------------------------------------------------------------------------
// **A lone decode row's dense products in fewer launches** (`lone-decode-row`, role 23): the planes of a 32-row group
// layout (`shift` 5) that read one input row. `stream_lone_rows_affine` and `stream_lone_rows_conv_affine` (the
// attention's and the recurrent mixer's in-projections, and each out-projection of the Stream program as one plane) run
// each output row in MLX's `qmv` order (`lone_qmv_lanes`, the ADR-0050 amendment of 2026-12-14; their bits
// `test_support::lone_qmv_oracle`'s): a SIMD group answers LONE_QMV_ROWS rows, its lanes splitting each row's chunks of
// eight columns and meeting by the xor tree. `stream_lone_gated_affine` (the shared expert where the routed block's
// `qmv` launches do not take it) keeps `vec_decode_affine_lone_row`'s order (its bits
// `test_support::lone_row_affine_oracle`'s: a lane a row, LONE_SPLIT partial sums taking the steps
// `b = g, g + LONE_SPLIT, ...` in increasing order through `expert_affine_fold`, met in group order from the first).
// ---------------------------------------------------------------------------------------------
constant uint LONE_SPLIT = 8;
// The rows a SIMD group of `stream_lone_rows_affine` answers: a threadgroup's 32-row group over 32 / LONE_QMV_ROWS SIMD
// groups.
constant uint LONE_QMV_ROWS = 4;
constant uint LONE_MOST_PLANES = 4;

struct LoneRowsParams {
    uint columns;
    uint steps;
    uint planes;
    // each plane's rows, then the first threadgroup of each plane (the grid's last past the last plane)
    uint rows[LONE_MOST_PLANES];
    uint first[LONE_MOST_PLANES + 1];
    // the planes' step header (`AFFINE_HEADER_*`)
    uint header;
};

// (defined with the routed block's launches below)
template <uint BITS, uint GROUP, bool NAMED, uint ROWS, uint PLANES>
inline void lone_qmv_lanes(device const uchar *a, device const uchar *b, uint first, uint steps, uint header,
                           device const float *x, uint lane, thread float *sums);

// A SIMD group's LONE_QMV_ROWS rows from `first` of `plane` in the `qmv` order, each lane holding every row's value.
template <uint BITS, uint GROUP>
inline void lone_qmv_group(device const uchar *plane, device const float *input, uint first, uint steps, uint header,
                           uint lane, thread float *sums) {
    lone_qmv_lanes<BITS, GROUP, false, LONE_QMV_ROWS, 1>(plane, plane, first, steps, header, input, lane, sums);
}

// Row `r`'s value of a SIMD group's LONE_QMV_ROWS sums (`r` below LONE_QMV_ROWS), picked without indexing the array by a
// lane's own figure.
inline float lone_qmv_mine(thread const float *sums, uint r) {
    float mine = sums[0];
    _Pragma("unroll") for (uint k = 1; k < LONE_QMV_ROWS; ++k) {
        mine = r == k ? sums[k] : mine;
    }
    return mine;
}

// One lane's partial sum `g` of its row over a plane: the steps `b = g, g + LONE_SPLIT, ...` in increasing order.
template <uint BITS, uint GROUP>
inline float lone_partial(device const uchar *plane, device const float *input, uint row, uint g, uint steps,
                          uint header) {
    #pragma clang fp contract(off)
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    constexpr uint WORDS = 4 * BITS;
    float acc = 0.0f;
    for (uint b = g; b < steps; b += LONE_SPLIT) {
        device const uchar *step = plane + block_offset(row, b, steps, step_bytes, 5);
        uint w[WORDS + 2];
        expert_affine_codes<BITS>(step + header_bytes, w);
        acc = expert_affine_fold<BITS, GROUP>(step, header, w, (device const float4 *)(input + b * 128), acc);
    }
    return acc;
}

// **Up to four planes over one input row in one launch** (threadgroup a 32-row group of one plane, 32 / LONE_QMV_ROWS
// SIMD groups of LONE_QMV_ROWS rows): the planes' groups one after another in the grid, `first` naming each plane's first.
template <uint BITS, uint GROUP>
kernel void stream_lone_rows_affine_t(device const uchar *plane0 [[buffer(0)]],
                                      device const uchar *plane1 [[buffer(1)]],
                                      device const uchar *plane2 [[buffer(2)]],
                                      device const uchar *plane3 [[buffer(3)]],
                                      device const float *input [[buffer(4)]],
                                      device float *output0 [[buffer(5)]],
                                      device float *output1 [[buffer(6)]],
                                      device float *output2 [[buffer(7)]],
                                      device float *output3 [[buffer(8)]],
                                      constant LoneRowsParams &params [[buffer(9)]],
                                      uint2 tile [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint p = 0;
    while (p + 1 < params.planes && tile.x >= params.first[p + 1]) {
        ++p;
    }
    device const uchar *plane = p == 0 ? plane0 : p == 1 ? plane1 : p == 2 ? plane2 : plane3;
    device float *output = p == 0 ? output0 : p == 1 ? output1 : p == 2 ? output2 : output3;
    // the plane's whole 32-row groups are held, so a row past its last is read and never written
    const uint first = (tile.x - params.first[p]) * 32 + simd_group * LONE_QMV_ROWS;
    float sums[LONE_QMV_ROWS];
    lone_qmv_group<BITS, GROUP>(plane, input, first, params.steps, params.header, lane, sums);
    // lane r writes row r (every lane holds each row's value)
    const uint row = first + lane;
    if (lane < LONE_QMV_ROWS && row < params.rows[p]) {
        output[row] = lone_qmv_mine(sums, lane);
    }
}

// **The shared expert's gate and up products with its activation** (threadgroup a 32-row group of both planes,
// 2 x LONE_SPLIT SIMD groups: the gate's partial sums, then the up's): `act[r] = (g / (1 + exp(-g))) * u`, the
// activation `gated_silu_f32` writes, over the two lone rows' sums.
template <uint BITS, uint GROUP>
kernel void stream_lone_gated_affine_t(device const uchar *gate [[buffer(0)]],
                                       device const uchar *up [[buffer(1)]],
                                       device const float *input [[buffer(2)]],
                                       device float *activated [[buffer(3)]],
                                       constant LoneRowsParams &params [[buffer(4)]],
                                       uint2 tile [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float partial[2 * LONE_SPLIT][32];
    const uint row = tile.x * 32 + lane;
    const uint g = simd_group % LONE_SPLIT;
    partial[simd_group][lane] =
        lone_partial<BITS, GROUP>(simd_group < LONE_SPLIT ? gate : up, input, row, g, params.steps, params.header);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0 && row < params.rows[0]) {
        float gate_total = partial[0][lane];
        float up_total = partial[LONE_SPLIT][lane];
        for (uint s = 1; s < LONE_SPLIT; ++s) {
            gate_total += partial[s][lane];
            up_total += partial[LONE_SPLIT + s][lane];
        }
        activated[row] = (gate_total / (1.0f + exp(-gate_total))) * up_total;
    }
}

// **A lone decode row's causal convolution of one channel** (`causal_conv_silu_f32` of one token, outside this file's
// contract pragmas, so under that kernel's rule): the window of the history's rows and `x`, its sum over the taps in order
// from +0, SiLU, and the history left holding the window's last `taps - 1` rows. A channel's history is its thread's alone.
inline float lone_conv_silu(float x, uint channel, uint channels, uint taps, device const float *weight,
                            device float *history) {
    float window[CONV_MAX_KERNEL];
    for (uint tap = 0; tap + 1 < taps; ++tap) {
        window[tap] = history[ulong(tap) * channels + channel];
    }
    window[taps - 1] = x;
    float sum = 0.0f;
    for (uint tap = 0; tap < taps; ++tap) {
        sum += window[tap] * weight[ulong(channel) * taps + tap];
    }
    const float out = sum * (1.0f / (1.0f + exp(-sum)));
    for (uint tap = 0; tap + 1 < taps; ++tap) {
        history[ulong(tap) * channels + channel] = window[tap + 1];
    }
    return out;
}

// **The recurrent mixer's four products with the convolution of the first** (a lone decode row,
// `stream_lone_rows_affine` then `causal_conv_silu_f32` of plane 0's rows): plane 0's row r is channel r's product,
// passed through its convolution where it is summed (`lone_conv_silu`), the history of the channels written there.
template <uint BITS, uint GROUP>
kernel void stream_lone_rows_conv_affine_t(device const uchar *plane0 [[buffer(0)]],
                                           device const uchar *plane1 [[buffer(1)]],
                                           device const uchar *plane2 [[buffer(2)]],
                                           device const uchar *plane3 [[buffer(3)]],
                                           device const float *input [[buffer(4)]],
                                           device float *output0 [[buffer(5)]],
                                           device float *output1 [[buffer(6)]],
                                           device float *output2 [[buffer(7)]],
                                           device float *output3 [[buffer(8)]],
                                           constant LoneRowsParams &params [[buffer(9)]],
                                           device const float *conv_weight [[buffer(10)]],
                                           device float *history [[buffer(11)]],
                                           constant uint &taps [[buffer(12)]],
                                           uint2 tile [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint p = 0;
    while (p + 1 < params.planes && tile.x >= params.first[p + 1]) {
        ++p;
    }
    device const uchar *plane = p == 0 ? plane0 : p == 1 ? plane1 : p == 2 ? plane2 : plane3;
    device float *output = p == 0 ? output0 : p == 1 ? output1 : p == 2 ? output2 : output3;
    const uint first = (tile.x - params.first[p]) * 32 + simd_group * LONE_QMV_ROWS;
    float sums[LONE_QMV_ROWS];
    lone_qmv_group<BITS, GROUP>(plane, input, first, params.steps, params.header, lane, sums);
    // lane r writes row r (every lane holds each row's value), the rows' convolutions side by side
    const uint row = first + lane;
    if (lane < LONE_QMV_ROWS && row < params.rows[p]) {
        const float total = lone_qmv_mine(sums, lane);
        // `taps` within 2 ..= CONV_MAX_KERNEL, the window: the host refuses any other (`StreamKernels::lone_rows_conv`,
        // `ConvShape`'s rule), so no tap is cut here
        output[row] = p == 0 ? lone_conv_silu(total, row, params.rows[0], taps, conv_weight, history) : total;
    }
}

#define STREAM_LONE_INSTANCE(BITS_, GROUP_)                                                                             \
    template [[host_name("stream_lone_rows_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                                \
    stream_lone_rows_affine_t<BITS_, GROUP_>(                                                                           \
        device const uchar *plane0 [[buffer(0)]], device const uchar *plane1 [[buffer(1)]],                          \
        device const uchar *plane2 [[buffer(2)]], device const uchar *plane3 [[buffer(3)]],                          \
        device const float *input [[buffer(4)]], device float *output0 [[buffer(5)]],                                \
        device float *output1 [[buffer(6)]], device float *output2 [[buffer(7)]],                                    \
        device float *output3 [[buffer(8)]], constant LoneRowsParams &params [[buffer(9)]],                          \
        uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                        \
        uint simd_group [[simdgroup_index_in_threadgroup]]);                                                          \
    template [[host_name("stream_lone_rows_conv_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                           \
    stream_lone_rows_conv_affine_t<BITS_, GROUP_>(                                                                      \
        device const uchar *plane0 [[buffer(0)]], device const uchar *plane1 [[buffer(1)]],                          \
        device const uchar *plane2 [[buffer(2)]], device const uchar *plane3 [[buffer(3)]],                          \
        device const float *input [[buffer(4)]], device float *output0 [[buffer(5)]],                                \
        device float *output1 [[buffer(6)]], device float *output2 [[buffer(7)]],                                    \
        device float *output3 [[buffer(8)]], constant LoneRowsParams &params [[buffer(9)]],                          \
        device const float *conv_weight [[buffer(10)]], device float *history [[buffer(11)]],                        \
        constant uint &taps [[buffer(12)]], uint2 tile [[threadgroup_position_in_grid]],                             \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);                 \
    template [[host_name("stream_lone_gated_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                               \
    stream_lone_gated_affine_t<BITS_, GROUP_>(                                                                          \
        device const uchar *gate [[buffer(0)]], device const uchar *up [[buffer(1)]],                                \
        device const float *input [[buffer(2)]], device float *activated [[buffer(3)]],                              \
        constant LoneRowsParams &params [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],                  \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);
#define STREAM_LONE_WIDTH(bits)                                                                                       \
    STREAM_LONE_INSTANCE(bits, 32)                                                                                    \
    STREAM_LONE_INSTANCE(bits, 64)                                                                                    \
    STREAM_LONE_INSTANCE(bits, 128)
STREAM_LONE_WIDTH(2)
STREAM_LONE_WIDTH(3)
STREAM_LONE_WIDTH(4)
STREAM_LONE_WIDTH(5)
STREAM_LONE_WIDTH(6)
STREAM_LONE_WIDTH(8)

// ---------------------------------------------------------------------------------------------
// **A lone decode row's gated residual read split by branch** (`lone-decode-row`, role 23, ADR-0050 amendment of
// 2026-12-12; oMLX's `omlx_qwen4_hc_decode_write_norm_down` and `omlx_qwen4_hc_decode_up` in their partition, sums and
// meet): the five launches of a read (the block's write and the norm, the `[down | inject]` product, the mix's scalars,
// the `up` product, the mixed read) as two whose products run in an order of their own, lossy to the five launches', its
// bits `test_support::branch_read_down_oracle` and `branch_read_up_oracle`'s. A read's scalars land beside the previous
// read's (the caller alternates two places): the up kernel reads the one and writes the other.
// - The block's write and each branch's norm are the five launches' (`stream_write_norm_f32`'s sums), bit for bit.
// - A product's terms are its chunks of eight columns (one scale group's): `acc` one `fma` chain from +0 over the chunk's
//   activations against their codes in column order, `xs` the activations added one after another from +0, and the
//   chunk's term `fma(scale, acc, xs * bias)`.
// - `stream_read_down_by_branch_affine` (threadgroup (8-row group, branch b), 256 threads): the branch's normed values
//   and its chunks' `xs` in threadgroup memory; SIMD group j answers row `8 · group + j` of `[down | inject]` over the
//   branch's columns alone: lane l adds the terms of the branch's chunks l, l + 32, l + 64, ... in increasing order from
//   +0, and the lanes meet by the xor tree 16, 8, 4, 2, 1 into `partials[b]`; the threadgroup (0, b) writes the branch's
//   inverse. The stream is not written here (another threadgroup still reads it).
// - `stream_read_up_by_branch_affine` (threadgroup 8 columns of every branch, 256 threads): each `[down | inject]` row's
//   branch sums met in branch order from the first, the mix's activations and the next write's scalars as
//   `stream_mix_scalars_f32` writes them; each `up` row the terms of its chunks added in increasing order from +0; then
//   each column's write (stored), its normed values and the mixed read as `stream_mix_read_f32` sums them. A threadgroup
//   reads and writes its own columns of the stream alone.
// ---------------------------------------------------------------------------------------------
// The rank the two launches hold is the served model's (Qwen4-35B-A3B's 256), and the up's threadgroup arrays are sized
// to it, one pass of its chunks: activations held for a rank of 1,024 kept fewer threadgroups on a core, 9.74 against
// 9.19 us a launch (`branch_read_speed`, 2026-12-18). A read of a larger rank runs the five launches.
constant uint READ_MOST_BRANCHES = 4;
constant uint READ_MOST_RANK = 256;

struct ReadDownParams {
    uint hidden;
    uint branches;
    float epsilon;
    // nonzero: the block's write `R_b + y s_b` stands before the norm
    uint write;
    // the plane's rows (`rank + injects`), its 128-wide steps, and the partials' row stride (whole 32-row groups)
    uint rows;
    uint steps;
    uint row_stride;
    uint header;
};

struct ReadUpParams {
    uint hidden;
    uint branches;
    uint write;
    uint rank;
    uint injects;
    // the down partials' row stride, the `up` plane's 128-wide steps and header
    uint row_stride;
    uint steps;
    uint header;
};

constant uint READ_BRANCH_ROWS = 8;
constant uint READ_BRANCH_COLUMNS = 8;
constant uint READ_BRANCH_MOST_HIDDEN = 4096;
// The chunks of eight of the most rank, and the (output, chunk) units of `stream_read_up_by_branch_affine` a thread takes
// at most: READ_MOST_BRANCHES * READ_BRANCH_COLUMNS outputs of READ_MOST_CHUNKS chunks over its threads.
constant uint READ_MOST_CHUNKS = READ_MOST_RANK / 8;
constant uint READ_UP_UNITS = (READ_MOST_BRANCHES * READ_BRANCH_COLUMNS * READ_MOST_CHUNKS) / STREAM_NORM_THREADS;

// The eight codes of the chunk at `at` (its BITS bytes, code j at bits `j · BITS` of their little-endian word).
template <uint BITS>
inline void branch_chunk_codes(device const uchar *at, thread float *code) {
    if (BITS == 8) {
        const uint2 w = *((device const uint2 *)at);
        const float4 low = float4(as_type<uchar4>(w.x));
        const float4 high = float4(as_type<uchar4>(w.y));
        code[0] = low.x;
        code[1] = low.y;
        code[2] = low.z;
        code[3] = low.w;
        code[4] = high.x;
        code[5] = high.y;
        code[6] = high.z;
        code[7] = high.w;
    } else if (BITS == 4) {
        // byte j holds codes 2j (its low half) and 2j + 1 (its high half)
        const uint w = *((device const uint *)at);
        const float4 even = float4(as_type<uchar4>(w & 0x0f0f0f0fu));
        const float4 odd = float4(as_type<uchar4>((w >> 4) & 0x0f0f0f0fu));
        code[0] = even.x;
        code[1] = odd.x;
        code[2] = even.y;
        code[3] = odd.y;
        code[4] = even.z;
        code[5] = odd.z;
        code[6] = even.w;
        code[7] = odd.w;
    } else if (BITS == 2) {
        const uint w = uint(*((device const ushort *)at));
        _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
            code[j] = float((w >> (2 * j)) & 3u);
        }
    } else {
        ulong packed = 0;
        _Pragma("unroll") for (uint k = 0; k < BITS; ++k) {
            packed |= ulong(at[k]) << (8 * k);
        }
        _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
            code[j] = float(uint((packed >> (j * BITS)) & ((1ul << BITS) - 1ul)));
        }
    }
}

// One chunk's term: the chunk of `row` starting at `column` (a multiple of eight) against `x` (its eight activations)
// and `xs` (their sum).
template <uint BITS, uint GROUP>
inline float branch_chunk_term(device const uchar *plane, uint row, uint column, uint steps, uint header,
                               threadgroup const float *x, float xs) {
    #pragma clang fp contract(off)
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    device const uchar *step = plane + block_offset(row, column / 128, steps, step_bytes, 5);
    const uint chunk = (column % 128) / 8;
    float code[8];
    branch_chunk_codes<BITS>(step + header_bytes + ((chunk % 2) * 8 + chunk / 2) * BITS, code);
    float acc = 0.0f;
    _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
        acc = fma(x[j], code[j], acc);
    }
    const float2 pair = affine_pair(step, (column % 128) / GROUP, header);
    return fma(pair.x, acc, xs * pair.y);
}

template <uint BITS, uint GROUP>
kernel void stream_read_down_by_branch_affine_t(device const float *stream [[buffer(0)]],
                                                device const float *output [[buffer(1)]],
                                                device const float *scalars [[buffer(2)]],
                                                device const float *gain [[buffer(3)]],
                                                device const uchar *plane [[buffer(4)]],
                                                device float *partials [[buffer(5)]],
                                                device float *inverses [[buffer(6)]],
                                                constant ReadDownParams &params [[buffer(7)]],
                                                uint2 tile [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]],
                                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    threadgroup float normed[READ_BRANCH_MOST_HIDDEN];
    const uint hidden = min(params.hidden, READ_BRANCH_MOST_HIDDEN);
    const uint b = tile.y;
    const bool write = params.write != 0;
    device const float *x = stream + ulong(b) * hidden;
    // the branch's sum of squares of the written values (`stream_write_norm_body`, `stream_norm_body` with no write)
    const float s = write ? scalars[b] : 0.0f;
    // the norm's loops unrolled eight times, so a thread's loads are issued ahead of the sums that wait on them (the same
    // terms in the same order; 9.33 against 8.75 us a launch, `branch_read_speed`, 2026-12-18)
    float partial = 0.0f;
    _Pragma("unroll 8") for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        float value = x[i];
        if (write) {
            float term = output[i] * s;
            value = x[i] + term;
        }
        partial += value * value;
        normed[i] = value;
    }
    float group_total = simd_sum(partial);
    if (lane == 0) {
        sums[simd_group] = group_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < STREAM_NORM_THREADS / 32; ++g) {
        total += sums[g];
    }
    const float inverse = 1.0f / sqrt(total / float(hidden) + params.epsilon);
    _Pragma("unroll 8") for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        normed[i] = (normed[i] * inverse) * gain[ulong(b) * hidden + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // each chunk's `xs` made by the lane that takes the chunk (from +0 over its eight values)
    const uint chunks = hidden / 8;
    const uint row = tile.x * READ_BRANCH_ROWS + simd_group;
    if (row < params.rows) {
        float sum = 0.0f;
        for (uint c = lane; c < chunks; c += 32) {
            float xs = 0.0f;
            _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
                xs += normed[8 * c + j];
            }
            sum += branch_chunk_term<BITS, GROUP>(plane, row, b * hidden + 8 * c, params.steps, params.header,
                                                  normed + 8 * c, xs);
        }
        sum += simd_shuffle_xor(sum, ushort(16));
        sum += simd_shuffle_xor(sum, ushort(8));
        sum += simd_shuffle_xor(sum, ushort(4));
        sum += simd_shuffle_xor(sum, ushort(2));
        sum += simd_shuffle_xor(sum, ushort(1));
        if (lane == 0) {
            partials[ulong(b) * params.row_stride + row] = sum;
        }
    }
    if (tile.x == 0 && tid == 0) {
        inverses[b] = inverse;
    }
}

template <uint BITS, uint GROUP>
kernel void stream_read_up_by_branch_affine_t(device float *stream [[buffer(0)]],
                                              device const float *output [[buffer(1)]],
                                              device const float *scalars [[buffer(2)]],
                                              device const float *gain [[buffer(3)]],
                                              device const float *partials [[buffer(4)]],
                                              device const float *inverses [[buffer(5)]],
                                              device const uchar *plane [[buffer(6)]],
                                              device float *mixed [[buffer(7)]],
                                              device float *next_scalars [[buffer(8)]],
                                              constant ReadUpParams &params [[buffer(9)]],
                                              uint tile [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    #pragma clang fp contract(off)
    constexpr uint MOST_OUTPUTS = READ_MOST_BRANCHES * READ_BRANCH_COLUMNS;
    threadgroup float low[READ_MOST_RANK];
    threadgroup float terms[MOST_OUTPUTS][READ_MOST_CHUNKS + 1];
    const uint hidden = params.hidden;
    const uint branches = min(params.branches, READ_MOST_BRANCHES);
    const uint rank = min(params.rank, READ_MOST_RANK);
    const uint outputs = branches * READ_BRANCH_COLUMNS;
    // output j (branch `j / 8`, column `8 · tile + j % 8`) is thread j's, in the first SIMD group: its stream value,
    // the block's output, the branch's scalar, inverse and gain are read before anything waits on them
    const bool owner = tid < outputs;
    const uint own_branch = tid / READ_BRANCH_COLUMNS;
    const uint own_column = tile * READ_BRANCH_COLUMNS + tid % READ_BRANCH_COLUMNS;
    const ulong own_at = ulong(own_branch) * hidden + own_column;
    float own_value = 0.0f;
    float own_written = 0.0f;
    float own_inverse = 0.0f;
    float own_gain = 0.0f;
    if (owner) {
        own_value = stream[own_at];
        if (params.write != 0) {
            float term = output[own_column] * scalars[own_branch];
            own_written = own_value + term;
        }
        own_inverse = inverses[own_branch];
        own_gain = gain[own_at];
    }
    // each `[down | inject]` row's branch sums met in branch order, then the mix's activation or the next write's scalar
    // (the inject rows only where they are written, the first threadgroup: a rank is then one pass of the threads)
    const uint met_rows = tile == 0 ? rank + params.injects : rank;
    for (uint r = tid; r < met_rows; r += STREAM_NORM_THREADS) {
        float total = partials[r];
        for (uint b = 1; b < branches; ++b) {
            total += partials[ulong(b) * params.row_stride + r];
        }
        float v = total / float(params.branches);
        float sigmoid = stream_sigmoid(v);
        if (r < rank) {
            low[r] = v * sigmoid;
        } else if (tile == 0) {
            next_scalars[r - rank] = 2.0f * sigmoid;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // each (output, chunk) unit's term: thread t takes units t, t + 256, ... (a loop of a constant count, so a thread's
    // weight reads are issued together), a chunk's `xs` its eight activations added one after another from +0; then
    // output j's thread adds its chunks' terms one after another from +0 in increasing order
    const uint chunks = rank / 8;
    _Pragma("unroll") for (uint k = 0; k < READ_UP_UNITS; ++k) {
        const uint unit = tid + k * STREAM_NORM_THREADS;
        if (unit < outputs * chunks) {
            const uint j = unit / chunks;
            const uint c = unit % chunks;
            const uint row =
                (j / READ_BRANCH_COLUMNS) * hidden + tile * READ_BRANCH_COLUMNS + j % READ_BRANCH_COLUMNS;
            float xs = 0.0f;
            _Pragma("unroll") for (uint i = 0; i < 8; ++i) {
                xs += low[8 * c + i];
            }
            terms[j][c] = branch_chunk_term<BITS, GROUP>(plane, row, 8 * c, params.steps, params.header, low + 8 * c,
                                                         xs);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float acc = 0.0f;
    if (owner) {
        for (uint c = 0; c < chunks; ++c) {
            acc += terms[tid][c];
        }
    }
    if (tid >= 32) {
        return;
    }
    // each column's write (stored), its normed values and the mixed read: output j's term, the branches met in branch
    // order by the column's thread from the first SIMD group's lanes
    float value = own_value;
    if (owner && params.write != 0) {
        value = own_written;
        stream[own_at] = value;
    }
    const float normed = (value * own_inverse) * own_gain;
    const float term = owner ? stream_sigmoid(acc) * normed : 0.0f;
    float met[READ_MOST_BRANCHES];
    _Pragma("unroll") for (uint b = 0; b < READ_MOST_BRANCHES; ++b) {
        met[b] = simd_shuffle(term, ushort(b * READ_BRANCH_COLUMNS + lane % READ_BRANCH_COLUMNS));
    }
    if (tid < READ_BRANCH_COLUMNS) {
        float sum = met[0];
        _Pragma("unroll") for (uint b = 1; b < READ_MOST_BRANCHES; ++b) {
            if (b < branches) {
                sum = sum + met[b];
            }
        }
        mixed[tile * READ_BRANCH_COLUMNS + tid] = sum / float(params.branches);
    }
}

#define STREAM_BRANCH_READ_INSTANCE(BITS_, GROUP_)                                                                      \
    template [[host_name("stream_read_down_by_branch_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                      \
    stream_read_down_by_branch_affine_t<BITS_, GROUP_>(                                                                 \
        device const float *stream [[buffer(0)]], device const float *output [[buffer(1)]],                          \
        device const float *scalars [[buffer(2)]], device const float *gain [[buffer(3)]],                           \
        device const uchar *plane [[buffer(4)]], device float *partials [[buffer(5)]],                               \
        device float *inverses [[buffer(6)]], constant ReadDownParams &params [[buffer(7)]],                         \
        uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);                 \
    template [[host_name("stream_read_up_by_branch_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                        \
    stream_read_up_by_branch_affine_t<BITS_, GROUP_>(                                                                   \
        device float *stream [[buffer(0)]], device const float *output [[buffer(1)]],                                \
        device const float *scalars [[buffer(2)]], device const float *gain [[buffer(3)]],                           \
        device const float *partials [[buffer(4)]], device const float *inverses [[buffer(5)]],                      \
        device const uchar *plane [[buffer(6)]], device float *mixed [[buffer(7)]],                                  \
        device float *next_scalars [[buffer(8)]], constant ReadUpParams &params [[buffer(9)]],                       \
        uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                      \
        uint lane [[thread_index_in_simdgroup]]);
#define STREAM_BRANCH_READ_WIDTH(bits)                                                                                \
    STREAM_BRANCH_READ_INSTANCE(bits, 32)                                                                             \
    STREAM_BRANCH_READ_INSTANCE(bits, 64)                                                                             \
    STREAM_BRANCH_READ_INSTANCE(bits, 128)
STREAM_BRANCH_READ_WIDTH(2)
STREAM_BRANCH_READ_WIDTH(3)
STREAM_BRANCH_READ_WIDTH(4)
STREAM_BRANCH_READ_WIDTH(5)
STREAM_BRANCH_READ_WIDTH(6)
STREAM_BRANCH_READ_WIDTH(8)

// ---------------------------------------------------------------------------------------------
// **A lone decode row's routed block in MLX's `qmv` order** (`lone-decode-row`, role 23, ADR-0050 amendment of
// 2026-12-12, decision 3; oMLX's `omlx_qwen35_moe_router_gemv`, `omlx_qwen35_moe_gate_up_topk_*` and
// `omlx_qwen35_moe_down_combine_decode_*` in their partition): three launches whose products run in an order of their
// own, lossy to the one-row launches' (`stream_route_logits_f32`, `stream_route_gate_up_one_row_affine`,
// `stream_down_combine_one_row_affine` and the shared expert's lone products), their bits
// `test_support::lone_route_logits_oracle`'s and `lone_qmv_oracle`'s. The route (its chances, top k, weights and gate),
// each road's activation and the combine are those launches' own, bit for bit.
// - An affine product's row (`lone_qmv_lanes`): its terms are its chunks of eight columns as the read split by branch takes
//   them (`branch_chunk_term`'s: `acc` one `fma` chain from +0 over the chunk's activations against their codes in column
//   order, `xs` the activations added one after another from +0, the term `fma(scale, acc, xs * bias)`); lane l of 32
//   adds the terms of the row's chunks l, l + 32, l + 64, ... in increasing order from +0, and the lanes meet by the xor
//   tree 16, 8, 4, 2, 1. A SIMD group answers several rows over one load of each chunk's activations and one `xs` (MLX's
//   `x` sum shared by a SIMD group's rows).
// - `stream_lone_route_logits_f32` (threadgroup LONE_LOGIT_GROUPS SIMD groups, a logit row each: the experts', then the
//   shared expert's gate row past the last): lane l folds the columns `128 i + 4 l + t` (i ascending, then t = 0 to 3)
//   into one `fma` chain from +0 (MLX's one-row `gemv` partition), and the lanes meet by the xor tree.
// - `stream_lone_route_gate_up_affine` (threadgroup LONE_ROUTED_THREADS threads, LONE_ROUTED_ROWS activated rows a SIMD
//   group; the shared expert's threadgroups first in the grid, then each rank's): a shared threadgroup reads no route; a
//   rank's works the route out from the logits as `stream_route_gate_up_one_row_affine` does (its first ROUTE_THREADS
//   threads, `stream_route_order_one_row`'s words, written by the first rank's first threadgroup), and each SIMD group
//   answers its rows' gate and up products, then the activation: `(g * sigmoid(g)) * u` a rank's (the one-row launch's),
//   `(g / (1 + exp(-g))) * u` the shared expert's (`stream_lone_gated_affine`'s).
// - `stream_lone_down_combine_affine` (threadgroup LONE_DOWN_ROWS output rows, a SIMD group a rank, then one the shared
//   expert's): each SIMD group its rows' down product, then the combine as `stream_combine_f32` writes it.
// The shared expert's planes are of their own width and group (the kernel's second pair of template figures) and their
// own header, the one their words name (`affine_pair_named`), never the pipeline's.
// ---------------------------------------------------------------------------------------------
constant uint LONE_LOGIT_GROUPS = 4;
constant uint LONE_ROUTED_THREADS = 256;
constant uint LONE_ROUTED_ROWS = 2;
constant uint LONE_DOWN_ROWS = 2;

struct LonePlaneParams {
    uint rows;
    uint columns;
    uint steps;
    uint header;
};

// Bytes of a step's header at `group` values a pair, of the header `header` names.
inline uint affine_header_bytes_named(uint group, uint header) {
    return (header == AFFINE_HEADER_F32 ? 8u : 4u) * (128u / group);
}

// Group `g`'s `(scale, bias)` of the step at `step` as `f32`, of the header `header` names.
inline float2 affine_pair_named(device const uchar *step, uint g, uint header) {
    if (header == AFFINE_HEADER_F32) {
        return ((device const float2 *)step)[g];
    }
    const ushort2 kept = ((device const ushort2 *)step)[g];
    if (header == AFFINE_HEADER_BF16) {
        return float2(as_type<float>(uint(kept.x) << 16), as_type<float>(uint(kept.y) << 16));
    }
    return float2(as_type<half2>(kept));
}

// The lanes' sums met by the xor tree 16, 8, 4, 2, 1 (every lane holds the row's value).
inline float lone_lanes_met(float sum) {
    #pragma clang fp contract(off)
    sum += simd_shuffle_xor(sum, ushort(16));
    sum += simd_shuffle_xor(sum, ushort(8));
    sum += simd_shuffle_xor(sum, ushort(4));
    sum += simd_shuffle_xor(sum, ushort(2));
    sum += simd_shuffle_xor(sum, ushort(1));
    return sum;
}

// Lane `lane`'s sums of ROWS rows from `first` of each of PLANES planes (`a`'s, then `b`'s; 32-row groups, `steps`
// 128-wide steps a row) against `x`: the terms of the row's chunks lane, lane + 32, ... in increasing order from +0. The
// lane's chunk of every step it reads is the same, `lane % 16` of step `2 i + lane / 16`. Under NAMED the planes' header is
// `header`'s, else the pipeline's.
template <uint BITS, uint GROUP, bool NAMED, uint ROWS, uint PLANES>
inline void lone_qmv_lanes(device const uchar *a, device const uchar *b, uint first, uint steps, uint header,
                           device const float *x, uint lane, thread float *sums) {
    #pragma clang fp contract(off)
    const uint header_bytes = NAMED ? affine_header_bytes_named(GROUP, header) : affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    const uint within = lane % 16;
    const uint codes_at = header_bytes + ((within % 2) * 8 + within / 2) * BITS;
    const uint g = (within * 8) / GROUP;
    const ulong stride = ulong(2 * 32) * step_bytes;
    device const uchar *at[PLANES * ROWS];
    _Pragma("unroll") for (uint r = 0; r < PLANES * ROWS; ++r) {
        at[r] = (r < ROWS ? a : b) + block_offset(first + r % ROWS, lane / 16, steps, step_bytes, 5);
        sums[r] = 0.0f;
    }
    for (uint c = lane; c < 16 * steps; c += 32) {
        device const float4 *xv = (device const float4 *)(x + 8 * c);
        const float4 x0 = xv[0];
        const float4 x1 = xv[1];
        const float xc[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float xs = 0.0f;
        _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
            xs += xc[j];
        }
        _Pragma("unroll") for (uint r = 0; r < PLANES * ROWS; ++r) {
            float code[8];
            branch_chunk_codes<BITS>(at[r] + codes_at, code);
            float acc = 0.0f;
            _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
                acc = fma(xc[j], code[j], acc);
            }
            const float2 pair = NAMED ? affine_pair_named(at[r], g, header) : affine_pair(at[r], g, header);
            sums[r] += fma(pair.x, acc, xs * pair.y);
            at[r] += stride;
        }
    }
    _Pragma("unroll") for (uint r = 0; r < PLANES * ROWS; ++r) {
        sums[r] = lone_lanes_met(sums[r]);
    }
}

// One logit of a lone row: lane l's `fma` chain over the columns 128 i + 4 l + t, `w` a row of `T` widened as it is read.
template <typename T>
inline float stream_lone_logit(device const packed_float4 *x, device const T *w, uint blocks) {
    #pragma clang fp contract(off)
    float acc = 0.0f;
    uint i = 0;
    // four blocks' loads issued before their terms are added (the same terms in the same order)
    for (; i + 4 <= blocks; i += 4) {
        float4 xs[4];
        float4 ws[4];
        _Pragma("unroll") for (uint k = 0; k < 4; ++k) {
            xs[k] = float4(x[32 * (i + k)]);
            ws[k] = float4(w[32 * (i + k)]);
        }
        _Pragma("unroll") for (uint k = 0; k < 4; ++k) {
            acc = fma(ws[k].x, xs[k].x, acc);
            acc = fma(ws[k].y, xs[k].y, acc);
            acc = fma(ws[k].z, xs[k].z, acc);
            acc = fma(ws[k].w, xs[k].w, acc);
        }
    }
    for (; i < blocks; ++i) {
        const float4 xv = float4(x[32 * i]);
        const float4 wv = float4(w[32 * i]);
        acc = fma(wv.x, xv.x, acc);
        acc = fma(wv.y, xv.y, acc);
        acc = fma(wv.z, xv.z, acc);
        acc = fma(wv.w, xv.w, acc);
    }
    return lone_lanes_met(acc);
}

template <typename W>
kernel void stream_lone_route_logits_t(device const float *input [[buffer(0)]],
                                         device const W *router [[buffer(1)]],
                                         device const float *shared_gate [[buffer(2)]],
                                         device float *logits [[buffer(3)]],
                                         constant RouteParams &params [[buffer(4)]],
                                         uint group [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint experts = params.experts;
    const uint e = group * LONE_LOGIT_GROUPS + simd_group;
    if (e > experts) {
        return;
    }
    device const packed_float4 *x = (device const packed_float4 *)input + lane;
    const uint blocks = params.hidden / 128;
    // a SIMD group reads one row: an expert's of the router as stored, or the shared expert's gate (`f32`)
    const float acc = e < experts
        ? stream_lone_logit(x, (device const typename route_quad<W>::type *)(router + ulong(e) * params.hidden) + lane, blocks)
        : stream_lone_logit(x, (device const packed_float4 *)shared_gate + lane, blocks);
    if (lane == 0) {
        logits[e] = acc;
    }
}

// The router read as the release stores it (`f32`, or `bf16` widened exactly as it is read: the same terms).
#define LONE_ROUTE_LOGITS_INSTANCE(NAME, W)                                                           \
    template [[host_name(NAME)]] kernel void stream_lone_route_logits_t<W>(                          \
        device const float *input [[buffer(0)]], device const W *router [[buffer(1)]],               \
        device const float *shared_gate [[buffer(2)]], device float *logits [[buffer(3)]],           \
        constant RouteParams &params [[buffer(4)]], uint group [[threadgroup_position_in_grid]],     \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);
LONE_ROUTE_LOGITS_INSTANCE("stream_lone_route_logits_f32", float)
LONE_ROUTE_LOGITS_INSTANCE("stream_lone_route_logits_bf16r", bfloat)

template <uint BITS, uint GROUP, uint SBITS, uint SGROUP>
kernel void stream_lone_route_gate_up_affine_t(device const float *row_logits [[buffer(0)]],
                                               device const uchar *gate_planes [[buffer(1)]],
                                               device const uchar *up_planes [[buffer(2)]],
                                               device const float *input [[buffer(3)]],
                                               device uint *ids [[buffer(4)]],
                                               device float *weights [[buffer(5)]],
                                               device float *gates [[buffer(6)]],
                                               device uint *order [[buffer(7)]],
                                               device uint *slot_of [[buffer(8)]],
                                               device uint *offsets [[buffer(9)]],
                                               device uint *work [[buffer(10)]],
                                               device uint *items [[buffer(11)]],
                                               device float *activated [[buffer(12)]],
                                               device const uchar *shared_gate [[buffer(13)]],
                                               device const uchar *shared_up [[buffer(14)]],
                                               device float *shared_activated [[buffer(15)]],
                                               constant RouteParams &route [[buffer(16)]],
                                               constant ExpertParams &params [[buffer(17)]],
                                               constant LonePlaneParams &shared [[buffer(18)]],
                                               uint tile [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]],
                                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    constexpr uint ROWS = LONE_ROUTED_ROWS;
    constexpr uint TILE = (LONE_ROUTED_THREADS / 32) * ROWS;
    const uint shared_tiles = (shared.rows + TILE - 1) / TILE;
    float sums[2 * ROWS];
    if (tile < shared_tiles) {
        const uint first = tile * TILE + simd_group * ROWS;
        if (first >= shared.rows) {
            return;
        }
        lone_qmv_lanes<SBITS, SGROUP, true, ROWS, 2>(shared_gate, shared_up, first, shared.steps, shared.header, input,
                                                     lane, sums);
        if (lane == 0) {
            _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {
                const float g = sums[r];
                shared_activated[first + r] = (g / (1.0f + exp(-g))) * sums[ROWS + r];
            }
        }
        return;
    }
    threadgroup float logits[ROUTE_MOST_EXPERTS + 1];
    threadgroup float chances[ROUTE_MOST_EXPERTS];
    threadgroup uint picked[ROUTE_MOST_TOP_K];
    threadgroup float route_sums[ROUTE_THREADS / 32];
    threadgroup float most[ROUTE_THREADS / 32];
    threadgroup uint winners[ROUTE_MOST_TOP_K];
    const uint experts = route.experts;
    const uint k = stream_route_k(route);
    stream_route_chances(row_logits, route, 0, tid, lane, simd_group, logits, chances, route_sums, most);
    stream_route_top_k(chances, experts, k, tid, lane, simd_group, winners, picked);
    const uint routed = tile - shared_tiles;
    if (routed == 0) {
        stream_route_answer(ids, weights, gates, route, 0, tid, logits, chances, picked);
        for (uint e = tid; e <= experts; e += ROUTE_THREADS) {
            uint below = 0;
            for (uint rank = 0; rank < k; ++rank) {
                below += picked[rank] < e ? 1u : 0u;
            }
            offsets[e] = below;
        }
        if (tid < k) {
            order[tid] = tid;
            slot_of[tid] = tid;
            work[3 * tid] = picked[tid];
            work[3 * tid + 1] = tid;
            work[3 * tid + 2] = 1;
        }
        if (tid == 0) {
            items[0] = k;
        }
    }
    const uint per_rank = params.rows / TILE;
    const uint rank = routed / per_rank;
    if (rank >= k) {
        return;
    }
    const uint first = (routed % per_rank) * TILE + simd_group * ROWS;
    const ulong expert = ulong(picked[rank]);
    lone_qmv_lanes<BITS, GROUP, false, ROWS, 2>(gate_planes + expert * params.plane_bytes,
                                                up_planes + expert * params.second_plane_bytes, first, params.steps,
                                                params.header, input, lane, sums);
    if (lane == 0) {
        _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {
            const float g = sums[r];
            activated[ulong(rank) * params.rows + first + r] = (g * stream_sigmoid(g)) * sums[ROWS + r];
        }
    }
}

template <uint BITS, uint GROUP, uint SBITS, uint SGROUP>
kernel void stream_lone_down_combine_affine_t(device const uchar *planes [[buffer(0)]],
                                              device const float *activated [[buffer(1)]],
                                              device const uint *ids [[buffer(2)]],
                                              device const float *weights [[buffer(3)]],
                                              device const float *gates [[buffer(4)]],
                                              device const uchar *shared_down [[buffer(5)]],
                                              device const float *shared_activated [[buffer(6)]],
                                              device float *combined [[buffer(7)]],
                                              constant ExpertParams &params [[buffer(8)]],
                                              constant LonePlaneParams &shared [[buffer(9)]],
                                              uint tile [[threadgroup_position_in_grid]],
                                              uint lane [[thread_index_in_simdgroup]],
                                              uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    constexpr uint ROWS = LONE_DOWN_ROWS;
    threadgroup float part[ROUTE_MOST_TOP_K + 1][ROWS];
    const uint k = min(params.top_k, ROUTE_MOST_TOP_K);
    const uint first = tile * ROWS;
    float sums[ROWS];
    if (simd_group < k) {
        device const uchar *down = planes + ulong(ids[simd_group]) * params.plane_bytes;
        lone_qmv_lanes<BITS, GROUP, false, ROWS, 1>(down, down, first, params.steps, params.header,
                                                    activated + ulong(simd_group) * params.columns, lane, sums);
    } else {
        lone_qmv_lanes<SBITS, SGROUP, true, ROWS, 1>(shared_down, shared_down, first, shared.steps, shared.header,
                                                     shared_activated, lane, sums);
    }
    if (lane == 0 && simd_group <= k) {
        _Pragma("unroll") for (uint r = 0; r < ROWS; ++r) {
            part[simd_group][r] = sums[r];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0 && lane < ROWS && first + lane < params.rows) {
        float sum = 0.0f;
        for (uint rank = 0; rank < k; ++rank) {
            float term = weights[rank] * part[rank][lane];
            sum += term;
        }
        float shared_term = gates[0] * part[k][lane];
        combined[first + lane] = sum + shared_term;
    }
}

#define STREAM_LONE_ROUTED_INSTANCE(BITS_, GROUP_, SBITS_, SGROUP_)                                                     \
    template [[host_name("stream_lone_route_gate_up_affine_b" #BITS_ "_g" #GROUP_ "_s" #SBITS_ "_g" #SGROUP_)]]      \
    kernel void stream_lone_route_gate_up_affine_t<BITS_, GROUP_, SBITS_, SGROUP_>(                                   \
        device const float *row_logits [[buffer(0)]], device const uchar *gate_planes [[buffer(1)]],                 \
        device const uchar *up_planes [[buffer(2)]], device const float *input [[buffer(3)]],                        \
        device uint *ids [[buffer(4)]], device float *weights [[buffer(5)]], device float *gates [[buffer(6)]],      \
        device uint *order [[buffer(7)]], device uint *slot_of [[buffer(8)]], device uint *offsets [[buffer(9)]],    \
        device uint *work [[buffer(10)]], device uint *items [[buffer(11)]], device float *activated [[buffer(12)]], \
        device const uchar *shared_gate [[buffer(13)]], device const uchar *shared_up [[buffer(14)]],                \
        device float *shared_activated [[buffer(15)]], constant RouteParams &route [[buffer(16)]],                   \
        constant ExpertParams &params [[buffer(17)]], constant LonePlaneParams &shared [[buffer(18)]],               \
        uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);                 \
    template [[host_name("stream_lone_down_combine_affine_b" #BITS_ "_g" #GROUP_ "_s" #SBITS_ "_g" #SGROUP_)]]       \
    kernel void stream_lone_down_combine_affine_t<BITS_, GROUP_, SBITS_, SGROUP_>(                                    \
        device const uchar *planes [[buffer(0)]], device const float *activated [[buffer(1)]],                       \
        device const uint *ids [[buffer(2)]], device const float *weights [[buffer(3)]],                             \
        device const float *gates [[buffer(4)]], device const uchar *shared_down [[buffer(5)]],                      \
        device const float *shared_activated [[buffer(6)]], device float *combined [[buffer(7)]],                    \
        constant ExpertParams &params [[buffer(8)]], constant LonePlaneParams &shared [[buffer(9)]],                 \
        uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                         \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
// `stream_kernels::LONE_ROUTED_PAIRS`, in its order: the release's (Qwen4-35B-A3B's 4-bit experts at group 64 beside an
// 8-bit shared expert at group 128), then the pairs that hold every other width and group to the definition
STREAM_LONE_ROUTED_INSTANCE(4, 64, 8, 128)
STREAM_LONE_ROUTED_INSTANCE(8, 32, 4, 32)
STREAM_LONE_ROUTED_INSTANCE(3, 128, 6, 64)
STREAM_LONE_ROUTED_INSTANCE(5, 32, 2, 128)
STREAM_LONE_ROUTED_INSTANCE(6, 64, 5, 32)
STREAM_LONE_ROUTED_INSTANCE(2, 128, 3, 64)

struct CombineParams {
    uint rows;
    uint hidden;
    uint top_k;
};

// **The combine** (a thread an output; `tenta_schedule::routed::combine_row` bit for bit over the outputs it reads):
// `y = +0`, then for each rank in ascending order (so experts ascending) `y = y + w_rank * o[slot_of(row, rank)][c]`,
// then `y + gate * shared[c]`. `S` the shared expert's rows and the block output, `E` the experts' outputs (each widened
// exactly), every sum `f32`.
template <typename S, typename E>
kernel void stream_combine_t(device const E *outputs [[buffer(0)]],
                               device const uint *slot_of [[buffer(1)]],
                               device const float *weights [[buffer(2)]],
                               device const S *shared [[buffer(3)]],
                               device const float *gates [[buffer(4)]],
                               device S *combined [[buffer(5)]],
                               constant CombineParams &params [[buffer(6)]],
                               uint index [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (index >= params.rows * params.hidden) {
        return;
    }
    uint row = index / params.hidden;
    uint c = index % params.hidden;
    float sum = 0.0f;
    for (uint rank = 0; rank < params.top_k; ++rank) {
        uint slot = row * params.top_k + rank;
        float term = weights[slot] * float(outputs[ulong(slot_of[slot]) * params.hidden + c]);
        sum += term;
    }
    float shared_term = gates[row] * float(shared[index]);
    combined[index] = S(sum + shared_term);
}

#define STREAM_COMBINE_INSTANCE(NAME, S, E)                                                          \
    template [[host_name(NAME)]] kernel void stream_combine_t<S, E>(                                 \
        device const E *outputs [[buffer(0)]], device const uint *slot_of [[buffer(1)]],             \
        device const float *weights [[buffer(2)]], device const S *shared [[buffer(3)]],             \
        device const float *gates [[buffer(4)]], device S *combined [[buffer(5)]],                   \
        constant CombineParams &params [[buffer(6)]], uint index [[thread_position_in_grid]]);
STREAM_COMBINE_INSTANCE("stream_combine_f32", float, float)
// the bf16 road: the shared expert's rows, the experts' rows (the down tiles' bf16 words, series item (d)) and the
// block's output bf16, every sum `f32`
STREAM_COMBINE_INSTANCE("stream_combine_bf16", bfloat, bfloat)

// The routed experts a row of the joined combine, the release's.
constant uint STREAM_COMBINE_EXPERTS = 8;

// **The combine, the write and the next read's norm in one launch** (threadgroup (branch, row), 256 threads; rows of
// `STREAM_NORM_HELD * STREAM_NORM_THREADS`, eight experts a row): each branch's threadgroup makes its row's combine for itself as `stream_combine_f32` writes it,
// then runs `stream_write_norm_f16` over it. The words of the two launches; the combined rows are not written. Six rows took
// 4.9 against 6.8 us (M5 Max, 2026-12-26).
kernel void stream_combine_write_norm_f16(device float *stream [[buffer(0)]],
                                          device const float *outputs [[buffer(1)]],
                                          device const uint *slot_of [[buffer(2)]],
                                          device const float *weights [[buffer(3)]],
                                          device const float *shared [[buffer(4)]],
                                          device const float *gates [[buffer(5)]],
                                          device const float *scalars [[buffer(6)]],
                                          device const float *gain [[buffer(7)]],
                                          device float *normed [[buffer(8)]],
                                          device half *half_normed [[buffer(9)]],
                                          constant StreamNormParams &params [[buffer(10)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    const uint row = group.y;
    float weight[STREAM_COMBINE_EXPERTS];
    device const float *from[STREAM_COMBINE_EXPERTS];
    #pragma unroll
    for (uint rank = 0; rank < STREAM_COMBINE_EXPERTS; ++rank) {
        const uint slot = row * STREAM_COMBINE_EXPERTS + rank;
        weight[rank] = weights[slot];
        from[rank] = outputs + ulong(slot_of[slot]) * params.hidden + tid;
    }
    float y[STREAM_NORM_HELD];
    #pragma unroll
    for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
        y[k] = 0.0f;
    }
    #pragma unroll
    for (uint rank = 0; rank < STREAM_COMBINE_EXPERTS; ++rank) {
        #pragma unroll
        for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
            const float term = weight[rank] * from[rank][k * STREAM_NORM_THREADS];
            y[k] += term;
        }
    }
    device const float *own = shared + ulong(row) * params.hidden + tid;
    #pragma unroll
    for (uint k = 0; k < STREAM_NORM_HELD; ++k) {
        const float term = gates[row] * own[k * STREAM_NORM_THREADS];
        y[k] = y[k] + term;
    }
    const ulong at = (ulong(row) * params.branches + group.x) * params.hidden + tid;
    stream_write_norm_held<true, false>(y, stream + at, scalars[ulong(row) * params.scalar_stride + group.x],
                                        gain + ulong(group.x) * params.hidden + tid, normed + at,
                                        (device float *)nullptr, half_normed + at, params, tid, lane, simd_group, sums);
}


// ---------------------------------------------------------------------------------------------
// A pass's rows, as the indexer, the masked attention and the n-gram layer read them (slice 4): five words a row,
// `[position, first row, last row, record, table]`. A seat's rows in a pass are consecutive rows at consecutive
// positions; `first row` and `last row` are the pass rows of its first and last, `record` its seat's record (the
// indexer's ring and the n-gram history are records `record`) and `table` the word of its block table's first entry.
// ---------------------------------------------------------------------------------------------

constant uint STREAM_ROW_WORDS = 5;
// Positions of a pool block (the host's `METAL_BLOCK_POSITIONS`).
constant uint STREAM_POOL_POSITIONS = 16;

struct StreamRow {
    uint position;
    uint first_row;
    uint last_row;
    uint record;
    uint table;
};

inline StreamRow stream_row(device const uint *rows, uint row) {
    device const uint *w = rows + ulong(row) * STREAM_ROW_WORDS;
    StreamRow r;
    r.position = w[0];
    r.first_row = w[1];
    r.last_row = w[2];
    r.record = w[3];
    r.table = w[4];
    return r;
}

// ---------------------------------------------------------------------------------------------
// The QSA indexer (ADR-0068 §9; `tenta_schedule::qsa`, the oracle's `SparseAttention::select`): four index heads of 128
// and a raw key of 128 a token, blocks of four positions, a budget of 512 blocks.
//
// - `stream_qsa_prep_f32` (a row a threadgroup of 128, an element a thread): each query head normed
//   (`(x * inverse) * gain`, the squares' sum each SIMD group's `simd_sum`, the four added in ascending order from +0)
//   and turned by the host's angles at the row's position (`low c - high s`, `high c + low s`, each product rounded
//   apart); where the row closes its block (`(p + 1) % 4 == 0`) the block's four raw keys added from +0 in position
//   order (from the pass where they are its rows, else from the seat's ring), times 0.25, normed, turned by the angles
//   of the block's first position and stored in half: the block key of block `b` is slot `b % 4` of pool block
//   `table[p / 16]` of the index lane (`half[pool blocks][4][128]`).
// - `stream_qsa_ring_f32`: the raw keys of the rows in a seat's open block at the pass's end, into its ring
//   (`f32[records][ring_stride]`, slot `q % 4`), after the prep (which reads the ring the pass found); where every run
//   of the pass is one row the prep writes them itself (`ring_inside`) and no ring launch runs.
// - `stream_qsa_scores_f32`: `tenta_schedule::qsa::score` bit for bit, every complete block of every row: four fused
//   multiply-add chains over the 128 elements ascending from +0 (the key's half widened exactly), then `max(d, 0)`
//   added in head order from +0; unscaled, as AMD's (a positive scale moves no rank but by rounding). Eight rows of a
//   seat share each block key's reads where the grid stays wide (the host's `QsaShape::score_rows`), else a row a
//   threadgroup: the same bits either way.
// - `stream_qsa_select_u32`: `tenta_schedule::qsa::select_words` bit for bit, in integers: the 512th largest
//   `ordered` score found eight bits at a time (a histogram a byte, counted by integer atomics), every block above it
//   taken, the ties at it taken from the lowest block, and the open block; a row with no more complete blocks than the
//   budget takes every block it sees.
//
// A row's outputs are functions of its own position, its own inputs and its seat's keys alone.
// ---------------------------------------------------------------------------------------------

constant uint QSA_HEADS = 4;
constant uint QSA_WIDTH = 128;
constant uint QSA_PAIRS = 32;
constant uint QSA_BLOCK = 4;
constant uint QSA_BUDGET = 512;
constant uint QSA_KEYS_PER_POOL_BLOCK = STREAM_POOL_POSITIONS / QSA_BLOCK;
constant uint QSA_SCORE_THREADS = 256;
// Rows a score threadgroup takes (`QSA_SCORE_ROWS`).
constant uint QSA_SCORE_ROWS = 8;
constant uint QSA_SELECT_THREADS = 256;

struct QsaPrepParams {
    uint rows;
    // Values between two rows of the index product's output (its query heads, then its raw key).
    uint projected_stride;
    float epsilon;
    // Values between two records' rings.
    uint ring_stride;
    // nonzero (every run of the pass one row): each row whose block stays open writes its raw key into its ring here,
    // what `stream_qsa_ring_f32` writes after the prep (a one-row run's prep reads its ring only where its row closes the
    // block, and such a row writes none)
    uint ring_inside;
};

// The sum of every thread's `partial` over the prep's 128 threads: each SIMD group's `simd_sum`, the four added in
// ascending order from +0. Waits for every reader of `sums` first, so it may be called again.
inline float qsa_total(float partial, threadgroup float *sums, uint lane, uint simd_group) {
    #pragma clang fp contract(off)
    float group_total = simd_sum(partial);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        sums[simd_group] = group_total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < QSA_WIDTH / 32; ++g) {
        total += sums[g];
    }
    return total;
}

inline float qsa_norm(float x, float gain, float epsilon, threadgroup float *sums, uint lane, uint simd_group) {
    #pragma clang fp contract(off)
    float square = x * x;
    float total = qsa_total(square, sums, lane, simd_group);
    float inverse = 1.0f / sqrt(total / float(QSA_WIDTH) + epsilon);
    return (x * inverse) * gain;
}

// Element `t` of a head turned by `angles` (32 cosines, then 32 sines): pair `i < 32` is `i` with `i + 32`, the
// elements from 64 on pass unturned.
inline float qsa_rotate(float value, uint t, device const float *angles, threadgroup float *slab) {
    #pragma clang fp contract(off)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    slab[t] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < QSA_PAIRS) {
        float c = angles[t];
        float s = angles[QSA_PAIRS + t];
        float a = slab[t] * c;
        float b = slab[t + QSA_PAIRS] * s;
        return a - b;
    }
    if (t < 2 * QSA_PAIRS) {
        uint i = t - QSA_PAIRS;
        float c = angles[i];
        float s = angles[QSA_PAIRS + i];
        float a = slab[t] * c;
        float b = slab[i] * s;
        return a + b;
    }
    return value;
}

// **A pass's seats' own places** (the seats form of a decode step's kernels): place `r` of the table is the record buffer
// of the pass's run `r` (its ring, its convolution window or its recurrent state), written as each buffer's address by the
// host, which also marks each one used by the dispatch. At most a pass's rows (the host's `STREAM_MOST_PLACES`).
constant uint STREAM_MOST_PLACES = 128;

struct StreamPlaces {
    device uchar *at[STREAM_MOST_PLACES];
};

// One row of the prep (`stream_qsa_prep_t`), its seat's ring the record `ring_record`: the one body of the kernel and
// of its seats form, so a row's bits are the same in either.
template <typename P>
inline void qsa_prep_row(device const P *projected, device const uint *rows, device const float *turns,
                         device const float *query_gain, device const float *key_gain,
                         device float *ring_record, device const uint *table, device float *queries,
                         device half *index_keys, constant QsaPrepParams &params, StreamRow r, uint row, uint t,
                         uint lane, uint simd_group, threadgroup float *sums, threadgroup float *slab) {
    #pragma clang fp contract(off)
    device const float *angles = turns + ulong(row) * 4 * QSA_PAIRS;
    device const P *input = projected + ulong(row) * params.projected_stride;
    for (uint h = 0; h < QSA_HEADS; ++h) {
        float n = qsa_norm(float(input[h * QSA_WIDTH + t]), query_gain[t], params.epsilon, sums, lane, simd_group);
        queries[(ulong(row) * QSA_HEADS + h) * QSA_WIDTH + t] = qsa_rotate(n, t, angles, slab);
    }
    if ((r.position + 1) % QSA_BLOCK != 0) {
        if (params.ring_inside != 0u) {
            ring_record[(r.position % QSA_BLOCK) * QSA_WIDTH + t] = float(input[QSA_HEADS * QSA_WIDTH + t]);
        }
        return;
    }
    uint block_first = r.position + 1 - QSA_BLOCK;
    uint seat_first = r.position - (row - r.first_row);
    float sum = 0.0f;
    for (uint i = 0; i < QSA_BLOCK; ++i) {
        uint q = block_first + i;
        float value = q >= seat_first
            ? float(projected[ulong(r.first_row + (q - seat_first)) * params.projected_stride + QSA_HEADS * QSA_WIDTH + t])
            : ring_record[(q % QSA_BLOCK) * QSA_WIDTH + t];
        sum = sum + value;
    }
    float pooled = sum * 0.25f;
    float n = qsa_norm(pooled, key_gain[t], params.epsilon, sums, lane, simd_group);
    float key = qsa_rotate(n, t, angles + 2 * QSA_PAIRS, slab);
    uint block = r.position / QSA_BLOCK;
    uint entry = table[r.table + r.position / STREAM_POOL_POSITIONS];
    index_keys[(ulong(entry) * QSA_KEYS_PER_POOL_BLOCK + block % QSA_KEYS_PER_POOL_BLOCK) * QSA_WIDTH + t] = half(key);
}

// `turns`: four times 32 values a row, the cosines and sines at the row's position, then at its block's first.
template <typename P>
kernel void stream_qsa_prep_t(device const P *projected [[buffer(0)]],
                                device const uint *rows [[buffer(1)]],
                                device const float *turns [[buffer(2)]],
                                device const float *query_gain [[buffer(3)]],
                                device const float *key_gain [[buffer(4)]],
                                device float *ring [[buffer(5)]],
                                device const uint *table [[buffer(6)]],
                                device float *queries [[buffer(7)]],
                                device half *index_keys [[buffer(8)]],
                                constant QsaPrepParams &params [[buffer(9)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[QSA_WIDTH / 32];
    threadgroup float slab[QSA_WIDTH];
    StreamRow r = stream_row(rows, row);
    qsa_prep_row<P>(projected, rows, turns, query_gain, key_gain, ring + ulong(r.record) * params.ring_stride, table,
                    queries, index_keys, params, r, row, t, lane, simd_group, sums, slab);
}

// **The prep over several seats' runs in one launch**: a row's ring is its run's own record buffer (`places`, by the
// row's record), every other word the kernel's.
kernel void stream_qsa_prep_seats_f32(device const float *projected [[buffer(0)]],
                                      device const uint *rows [[buffer(1)]],
                                      device const float *turns [[buffer(2)]],
                                      device const float *query_gain [[buffer(3)]],
                                      device const float *key_gain [[buffer(4)]],
                                      constant StreamPlaces &places [[buffer(5)]],
                                      device const uint *table [[buffer(6)]],
                                      device float *queries [[buffer(7)]],
                                      device half *index_keys [[buffer(8)]],
                                      constant QsaPrepParams &params [[buffer(9)]],
                                      uint row [[threadgroup_position_in_grid]],
                                      uint t [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sums[QSA_WIDTH / 32];
    threadgroup float slab[QSA_WIDTH];
    StreamRow r = stream_row(rows, row);
    qsa_prep_row<float>(projected, rows, turns, query_gain, key_gain,
                        (device float *)places.at[r.record], table, queries, index_keys, params, r, row, t,
                        lane, simd_group, sums, slab);
}

#define QSA_PREP_INSTANCE(NAME, P)                                                                   \
    template [[host_name(NAME)]] kernel void stream_qsa_prep_t<P>(                                   \
        device const P *projected [[buffer(0)]], device const uint *rows [[buffer(1)]],              \
        device const float *turns [[buffer(2)]], device const float *query_gain [[buffer(3)]],       \
        device const float *key_gain [[buffer(4)]], device float *ring [[buffer(5)]],                \
        device const uint *table [[buffer(6)]], device float *queries [[buffer(7)]],                 \
        device half *index_keys [[buffer(8)]], constant QsaPrepParams &params [[buffer(9)]],         \
        uint row [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],           \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);
QSA_PREP_INSTANCE("stream_qsa_prep_f32", float)
// the bf16 road's projected index rows, widened exactly; the queries, the ring and every sum `f32`
QSA_PREP_INSTANCE("stream_qsa_prep_bf16", bfloat)

struct QsaRingParams {
    uint rows;
    uint projected_stride;
    uint ring_stride;
};

// A thread an element of a row: the raw key of a row whose block is still open at its seat's last row of the pass.
template <typename P>
kernel void stream_qsa_ring_t(device const P *projected [[buffer(0)]],
                                device const uint *rows [[buffer(1)]],
                                device float *ring [[buffer(2)]],
                                constant QsaRingParams &params [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * QSA_WIDTH) {
        return;
    }
    uint row = index / QSA_WIDTH;
    uint t = index % QSA_WIDTH;
    StreamRow r = stream_row(rows, row);
    uint last = r.position + (r.last_row - row);
    if ((last + 1) % QSA_BLOCK == 0 || r.position / QSA_BLOCK != last / QSA_BLOCK) {
        return;
    }
    ring[ulong(r.record) * params.ring_stride + (r.position % QSA_BLOCK) * QSA_WIDTH + t] =
        float(projected[ulong(row) * params.projected_stride + QSA_HEADS * QSA_WIDTH + t]);
}

#define QSA_RING_INSTANCE(NAME, P)                                                                   \
    template [[host_name(NAME)]] kernel void stream_qsa_ring_t<P>(                                   \
        device const P *projected [[buffer(0)]], device const uint *rows [[buffer(1)]],              \
        device float *ring [[buffer(2)]], constant QsaRingParams &params [[buffer(3)]],              \
        uint index [[thread_position_in_grid]]);
QSA_RING_INSTANCE("stream_qsa_ring_f32", float)
QSA_RING_INSTANCE("stream_qsa_ring_bf16", bfloat)

// **The rings over several seats' runs in one launch**: a row's ring is its run's own record buffer (`places`), every
// other word `stream_qsa_ring_f32`'s.
kernel void stream_qsa_ring_seats_f32(device const float *projected [[buffer(0)]],
                                      device const uint *rows [[buffer(1)]],
                                      constant StreamPlaces &places [[buffer(2)]],
                                      constant QsaRingParams &params [[buffer(3)]],
                                      uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * QSA_WIDTH) {
        return;
    }
    uint row = index / QSA_WIDTH;
    uint t = index % QSA_WIDTH;
    StreamRow r = stream_row(rows, row);
    uint last = r.position + (r.last_row - row);
    if ((last + 1) % QSA_BLOCK == 0 || r.position / QSA_BLOCK != last / QSA_BLOCK) {
        return;
    }
    ((device float *)places.at[r.record])[(r.position % QSA_BLOCK) * QSA_WIDTH + t] =
        projected[ulong(row) * params.projected_stride + QSA_HEADS * QSA_WIDTH + t];
}

// **A Gated DeltaNet layer's prework over several seats' runs in one launch** (`gdn_prework_f32` of each run, a run a
// grid row): every run of `params.tokens` rows, run `z`'s rows from row `z * tokens` of `input` and `output`, its window
// its own record (`places`).
kernel void gdn_prework_seats_f32(device const float *input [[buffer(0)]],
                                  device const float *weight [[buffer(1)]],
                                  constant StreamPlaces &places [[buffer(2)]],
                                  device float *output [[buffer(3)]],
                                  constant PreworkParams &params [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]],
                                  uint simd_groups [[simdgroups_per_threadgroup]]) {
    const ulong at = ulong(group.y) * params.tokens * params.channels;
    gdn_prework_item<float>(input + at, weight, (device float *)places.at[group.y], output + at, params, group.x, lane,
                            simd_group, simd_groups);
}

// **The delta rule's parts kernel over several seats' runs in one launch** (`gated_delta_w128_*_parts` of each run, a
// run a grid layer): every run of `params.tokens` rows, its state its own record (`places`).
template <typename H>
kernel void gated_delta_w128_parts_seats_t(device const float *mixed [[buffer(0)]],
                                           device const float *alpha [[buffer(1)]],
                                           device const float *beta_raw [[buffer(2)]],
                                           device const float *dt_bias [[buffer(3)]],
                                           device const float *decay_scale [[buffer(4)]],
                                           constant StreamPlaces &places [[buffer(5)]],
                                           device float *output [[buffer(6)]],
                                           constant DeltaParams &params [[buffer(7)]],
                                           uint3 group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup float reads[DELTA_LANES][32];
    threadgroup float outs[DELTA_LANES][32];
    const ulong rows = ulong(group.z) * params.tokens;
    const ulong channels = 2 * ulong(params.key_heads) * 128 + ulong(params.value_heads) * 128;
    gated_delta_parts_body<H>(mixed + rows * channels, alpha + rows * params.value_heads,
                              beta_raw + rows * params.value_heads, dt_bias, decay_scale,
                              (device H *)places.at[group.z], output + rows * params.value_heads * 128, params,
                              group.xy, lane, part, reads, outs);
}

#define GATED_DELTA_W128_PARTS_SEATS_INSTANCE(NAME, H)                                               \
    template [[host_name(NAME)]] kernel void gated_delta_w128_parts_seats_t<H>(                      \
        device const float *mixed [[buffer(0)]], device const float *alpha [[buffer(1)]],            \
        device const float *beta_raw [[buffer(2)]], device const float *dt_bias [[buffer(3)]],       \
        device const float *decay_scale [[buffer(4)]], constant StreamPlaces &places [[buffer(5)]],  \
        device float *output [[buffer(6)]], constant DeltaParams &params [[buffer(7)]],              \
        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],       \
        uint part [[simdgroup_index_in_threadgroup]]);
GATED_DELTA_W128_PARTS_SEATS_INSTANCE("gated_delta_w128_h16_parts_seats", half)
GATED_DELTA_W128_PARTS_SEATS_INSTANCE("gated_delta_w128_f32_parts_seats", float)

// **The key and value rows of every row of a pass into the paged half cache in one launch** (`kv_append_paged_f16` of
// each run's keys, then of its values, in one): eight elements a thread, the keys' elements first, each rounded to half
// from its `f32` (nearest, ties to even) at its row's position in its run's table row (the row's `table` word).
struct KvRowsParams {
    uint rows;
    uint row_elements;
};

kernel void stream_kv_append_rows_f16(device const float *keys [[buffer(0)]],
                                      device const float *values [[buffer(1)]],
                                      device const uint *table [[buffer(2)]],
                                      device const uint *rows [[buffer(3)]],
                                      device half *key_cache [[buffer(4)]],
                                      device half *value_cache [[buffer(5)]],
                                      constant KvRowsParams &params [[buffer(6)]],
                                      uint thread_index [[thread_position_in_grid]]) {
    const uint plane_elements = params.rows * params.row_elements;
    uint first = thread_index * 8;
    if (first >= 2 * plane_elements) {
        return;
    }
    const bool value = first >= plane_elements;
    first -= value ? plane_elements : 0;
    device const float *source = value ? values : keys;
    device half *cache = value ? value_cache : key_cache;
    const StreamRow r = stream_row(rows, first / params.row_elements);
    const ulong at = ulong(table[r.table + r.position / STREAM_POOL_POSITIONS]) * STREAM_POOL_POSITIONS
                     + r.position % STREAM_POOL_POSITIONS;
    device half *row = cache + at * params.row_elements + first % params.row_elements;
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        row[i] = half(float(source[first + i]));
    }
}

struct QsaScoreParams {
    uint rows;
    // Scores between two rows.
    uint score_stride;
    // Rows a threadgroup takes: `QSA_SCORE_ROWS`, or one (a grid too narrow to fill the device in groups of eight).
    uint group_rows;
};

// One row's score of one block from its turned queries `q` (four heads of 128) and the block key: four fused multiply-add
// chains over the elements ascending from +0, then `max(d, 0)` added in head order from +0.
inline float qsa_score_of(threadgroup const float *q, device const half *key) {
    #pragma clang fp contract(off)
    float d[QSA_HEADS] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < QSA_WIDTH; ++k) {
        float value = float(key[k]);
        for (uint h = 0; h < QSA_HEADS; ++h) {
            d[h] = fma(q[h * QSA_WIDTH + k], value, d[h]);
        }
    }
    float score = 0.0f;
    for (uint h = 0; h < QSA_HEADS; ++h) {
        score = score + max(d[h], 0.0f);
    }
    return score;
}

// Threadgroup (blocks of 256, `group_rows` rows): the rows' turned queries in threadgroup memory, a complete block a
// thread. **Eight rows of one seat read each block key once**: its elements go into every row's four chains together,
// each chain the same fused multiply-adds in the same order as a row alone (`qsa_score_of`), so a row's scores are its
// own bits whichever rows share its threadgroup and whichever tiling the host chose; a group of one row, fewer than
// eight or rows of several seats take `qsa_score_of` a row at a time.
kernel void stream_qsa_scores_f32(device const float *queries [[buffer(0)]],
                                  device const half *index_keys [[buffer(1)]],
                                  device const uint *table [[buffer(2)]],
                                  device const uint *rows [[buffer(3)]],
                                  device float *scores [[buffer(4)]],
                                  constant QsaScoreParams &params [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float q[QSA_SCORE_ROWS * QSA_HEADS * QSA_WIDTH];
    const uint group_rows = min(params.group_rows, QSA_SCORE_ROWS);
    const uint first_row = group.y * group_rows;
    const uint rows_here = min(group_rows, params.rows - first_row);
    // only the group's own rows: the tiled path below runs only where the group is whole
    for (uint i = t; i < rows_here * QSA_HEADS * QSA_WIDTH; i += QSA_SCORE_THREADS) {
        q[i] = queries[ulong(first_row) * QSA_HEADS * QSA_WIDTH + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint visible[QSA_SCORE_ROWS];
    uint seat_table[QSA_SCORE_ROWS];
    uint most = 0;
    bool one_seat = true;
    for (uint r = 0; r < QSA_SCORE_ROWS; ++r) {
        visible[r] = 0;
        seat_table[r] = 0;
        if (r < rows_here) {
            const StreamRow row = stream_row(rows, first_row + r);
            visible[r] = (row.position + 1) / QSA_BLOCK;
            seat_table[r] = row.table;
            most = max(most, visible[r]);
            one_seat = one_seat && row.table == seat_table[0];
        }
    }
    const uint block = group.x * QSA_SCORE_THREADS + t;
    if (block >= most || block >= params.score_stride) {
        return;
    }
    if (!one_seat || rows_here < QSA_SCORE_ROWS) {
        for (uint r = 0; r < rows_here; ++r) {
            if (block < visible[r]) {
                const uint entry = table[seat_table[r] + block / QSA_KEYS_PER_POOL_BLOCK];
                device const half *key = index_keys
                    + (ulong(entry) * QSA_KEYS_PER_POOL_BLOCK + block % QSA_KEYS_PER_POOL_BLOCK) * QSA_WIDTH;
                scores[ulong(first_row + r) * params.score_stride + block] =
                    qsa_score_of(q + r * QSA_HEADS * QSA_WIDTH, key);
            }
        }
        return;
    }
    const uint entry = table[seat_table[0] + block / QSA_KEYS_PER_POOL_BLOCK];
    device const half4 *key = (device const half4 *)(index_keys
        + (ulong(entry) * QSA_KEYS_PER_POOL_BLOCK + block % QSA_KEYS_PER_POOL_BLOCK) * QSA_WIDTH);
    float d[QSA_SCORE_ROWS][QSA_HEADS];
    for (uint r = 0; r < QSA_SCORE_ROWS; ++r) {
        for (uint h = 0; h < QSA_HEADS; ++h) {
            d[r][h] = 0.0f;
        }
    }
    for (uint k4 = 0; k4 < QSA_WIDTH / 4; ++k4) {
        const float4 value = float4(key[k4]);
        for (uint r = 0; r < QSA_SCORE_ROWS; ++r) {
            for (uint h = 0; h < QSA_HEADS; ++h) {
                const float4 qv = *(threadgroup const float4 *)(q + (r * QSA_HEADS + h) * QSA_WIDTH + 4 * k4);
                d[r][h] = fma(qv.x, value.x, d[r][h]);
                d[r][h] = fma(qv.y, value.y, d[r][h]);
                d[r][h] = fma(qv.z, value.z, d[r][h]);
                d[r][h] = fma(qv.w, value.w, d[r][h]);
            }
        }
    }
    for (uint r = 0; r < rows_here; ++r) {
        if (block < visible[r]) {
            float score = 0.0f;
            for (uint h = 0; h < QSA_HEADS; ++h) {
                score = score + max(d[r][h], 0.0f);
            }
            scores[ulong(first_row + r) * params.score_stride + block] = score;
        }
    }
}

// `tenta_schedule::qsa::ordered`: a larger key first, every NaN zero (below -inf).
inline uint qsa_ordered(float score) {
    if (isnan(score)) {
        return 0u;
    }
    uint bits = as_type<uint>(score);
    return (bits & 0x80000000u) == 0u ? (bits | 0x80000000u) : ~bits;
}

// The bits of word `w` below block `blocks`.
inline uint qsa_word_below(uint w, uint blocks) {
    if ((w + 1) * 32 <= blocks) {
        return 0xFFFFFFFFu;
    }
    if (w * 32 < blocks) {
        return (1u << (blocks - w * 32)) - 1u;
    }
    return 0u;
}

struct QsaSelectParams {
    uint rows;
    uint score_stride;
    // Mask words between two rows (at least `mask_words(attended_blocks(p))` for every row's `p`).
    uint mask_stride;
};

// A row a threadgroup of 256.
kernel void stream_qsa_select_u32(device const float *scores [[buffer(0)]],
                                  device const uint *rows [[buffer(1)]],
                                  device uint *mask [[buffer(2)]],
                                  constant QsaSelectParams &params [[buffer(3)]],
                                  uint row [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint histogram[256];
    threadgroup uint counts[QSA_SELECT_THREADS];
    threadgroup uint chosen[2];
    StreamRow r = stream_row(rows, row);
    uint visible = (r.position + 1) / QSA_BLOCK;
    uint attended = r.position / QSA_BLOCK + 1;
    uint words = (attended + 31) / 32;
    device const float *row_scores = scores + ulong(row) * params.score_stride;
    device uint *out = mask + ulong(row) * params.mask_stride;
    if (visible <= QSA_BUDGET) {
        for (uint w = t; w < params.mask_stride; w += QSA_SELECT_THREADS) {
            out[w] = qsa_word_below(w, attended);
        }
        return;
    }
    // the threshold: the largest key with at least the budget's keys at or above it, a byte at a time from the top
    uint prefix = 0u;
    uint prefix_mask = 0u;
    uint remaining = QSA_BUDGET;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = t; i < 256; i += QSA_SELECT_THREADS) {
            atomic_store_explicit(&histogram[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = t; j < visible; j += QSA_SELECT_THREADS) {
            uint key = qsa_ordered(row_scores[j]);
            if ((key & prefix_mask) == prefix) {
                atomic_fetch_add_explicit(&histogram[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint above = 0u;
            for (int digit = 255; digit >= 0; --digit) {
                uint count = atomic_load_explicit(&histogram[digit], memory_order_relaxed);
                if (above + count >= remaining) {
                    chosen[0] = uint(digit);
                    chosen[1] = remaining - above;
                    break;
                }
                above += count;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= chosen[0] << uint(shift);
        prefix_mask |= 255u << uint(shift);
        remaining = chosen[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // every key above the threshold, the `remaining` ties at it from the lowest block, the open block
    uint carry = 0u;
    for (uint base = 0; base < words; base += QSA_SELECT_THREADS) {
        uint w = base + t;
        uint bits = 0u;
        uint ties = 0u;
        if (w < words) {
            for (uint i = 0; i < 32; ++i) {
                uint j = w * 32 + i;
                if (j < visible) {
                    uint key = qsa_ordered(row_scores[j]);
                    if (key > prefix) {
                        bits |= 1u << i;
                    } else if (key == prefix) {
                        ties |= 1u << i;
                    }
                } else if (j < attended) {
                    bits |= 1u << i;
                }
            }
        }
        counts[t] = popcount(ties);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t == 0) {
            uint running = carry;
            for (uint i = 0; i < QSA_SELECT_THREADS; ++i) {
                uint count = counts[i];
                counts[i] = running;
                running += count;
            }
            chosen[0] = running;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint before = counts[t];
        carry = chosen[0];
        if (w < words) {
            uint take = remaining > before ? min(remaining - before, uint(popcount(ties))) : 0u;
            for (uint i = 0; i < take; ++i) {
                uint lowest = ties & (~ties + 1u);
                bits |= lowest;
                ties ^= lowest;
            }
            out[w] = bits;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint w = words + t; w < params.mask_stride; w += QSA_SELECT_THREADS) {
        out[w] = 0u;
    }
}

// ---------------------------------------------------------------------------------------------
// The attention over the selected blocks (the oracle's `attend`; the output gate `sigmoid_gate_f32`'s, applied to each
// output as it is written where the pass names the gate (`masked_gated`), else by that kernel after): a (query head, row) is walked by `S` threadgroups of 32 SIMD groups each; SIMD group
// `g` of split `z` walks the blocks `g + 32 k`, `k` of `z, z + S, ...`, up to the row's open block whose bit of the row's
// mask is set, each block's positions up to the row's own in ascending order, with a running maximum and sum. Lane `l`
// reads mask word `k` of the 32 next of the split's, and the ballot of their bits `g` names the blocks the SIMD group
// walks; a block's four keys and values are read before its first position is weighed. Lane `l` holds columns
// `l * per_lane + e` (a head of 256: eight halves in two loads of four), and every array is indexed by constants, so it
// stays in registers. A threadgroup's 32 are combined by the SIMD reductions (`simd_max`, `simd_sum`), a column's 32
// parts in one SIMD group's lanes. One split writes the row's output; several write their maxima, sums and unscaled
// columns to `partials`, and `stream_masked_combine_f32` adds them in split order. `S` (`masked_splits`) is a function
// of the row's attended blocks and the query heads alone, never of the pass: a split per 64 attended blocks, at most
// `32 / query heads` (clamped to 1..8), so a decode row past the indexer's budget (513 blocks walked at most) of 16 heads
// is 32 threadgroups whose walkers each take eight blocks or nine.
// The keys and values are the paged half cache of `kv_append_paged_f16` (position `q` at row `table[q / 16] * 16 +
// q % 16` of `kv_heads * width` halves). A row's order is a function of its position and its mask alone; an
// every-ones mask is the dense attention.
// ---------------------------------------------------------------------------------------------

constant uint MASKED_SIMD_GROUPS = 32;
constant uint MASKED_MOST_WIDTH = 256;
// Attended blocks a split stands for, the threadgroups a long row's heads fill, and the most splits a (head, row) takes
// (the host's `MASKED_SPLIT_THREADGROUPS` and `MASKED_MOST_SPLITS`).
constant uint MASKED_SPLIT_BLOCKS = 64;
constant uint MASKED_SPLIT_THREADGROUPS = 32;
constant uint MASKED_MOST_SPLITS = 8;

inline uint masked_most_splits(uint query_heads) {
    return clamp(MASKED_SPLIT_THREADGROUPS / query_heads, 1u, MASKED_MOST_SPLITS);
}

inline uint masked_splits(uint attended, uint query_heads) {
    return min(masked_most_splits(query_heads), max(1u, (attended + MASKED_SPLIT_BLOCKS - 1) / MASKED_SPLIT_BLOCKS));
}

struct MaskedAttentionParams {
    uint rows;
    uint query_heads;
    uint kv_heads;
    uint width;
    float scale;
    uint mask_stride;
    // nonzero: the output gate's values between two (row, head) of `gate` (the query product's rows past each head's
    // query), and each output written gated; zero: written ungated
    uint gate_stride;
    // nonzero: no row of the pass selects (`tenta_schedule::qsa::selects`), so every row walks every block it attends,
    // what the selection's mask of every block it sees gives, and the mask is not read
    uint every_block;
};

// **An output as the output gate leaves it** (`sigmoid_gate_f32`'s expression, `v * (1 / (1 + exp(-g)))`, on the value
// it would read back: the same bits), or as it stands where the pass is not gated here.
inline float masked_gated(float value, device const float *gate, constant MaskedAttentionParams &params, uint row,
                          uint head, uint column) {
    if (params.gate_stride == 0u) {
        return value;
    }
    const float g = gate[(ulong(row) * params.query_heads + head) * params.gate_stride + column];
    return value * (1.0f / (1.0f + exp(-g)));
}

kernel void stream_masked_attention_f16(device const float *query [[buffer(0)]],
                                        device const half *keys [[buffer(1)]],
                                        device const half *values [[buffer(2)]],
                                        device float *output [[buffer(3)]],
                                        device const uint *table [[buffer(4)]],
                                        device const uint *rows [[buffer(5)]],
                                        device const uint *mask [[buffer(6)]],
                                        constant MaskedAttentionParams &params [[buffer(7)]],
                                        device float *partials [[buffer(8)]],
                                        device const float *gate [[buffer(9)]],
                                        uint3 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float exchange[MASKED_SIMD_GROUPS * 32];
    threadgroup float partial_maxima[MASKED_SIMD_GROUPS];
    threadgroup float partial_denominators[MASKED_SIMD_GROUPS];
    uint head = group.x;
    uint row = group.y;
    uint split = group.z;
    StreamRow r = stream_row(rows, row);
    uint attended = r.position / QSA_BLOCK + 1;
    uint splits = masked_splits(attended, params.query_heads);
    if (split >= splits) {
        return;
    }
    uint width = params.width;
    uint per_lane = (width + 31) / 32;
    uint kv_head = head / (params.query_heads / params.kv_heads);
    ulong row_elements = ulong(params.kv_heads) * width;
    device const float *q = query + (ulong(row) * params.query_heads + head) * width;
    device const uint *row_mask = mask + ulong(row) * params.mask_stride;
    float q_lane[MASKED_MOST_WIDTH / 32];
    float accumulated[MASKED_MOST_WIDTH / 32];
    for (uint e = 0; e < MASKED_MOST_WIDTH / 32; ++e) {
        uint column = lane * per_lane + e;
        q_lane[e] = (e < per_lane && column < width) ? q[column] : 0.0f;
        accumulated[e] = 0.0f;
    }
    float maximum = -INFINITY;
    float denominator = 0.0f;
    uint mask_words = (attended + 31) / 32;
    // the split's words `z + S i`, 32 at a time: lane `l` reads word `z + S (c + l)`, and the ballot of their bits `g`
    // names the SIMD group's selected blocks among them, walked in ascending order
    uint split_words = mask_words > split ? (mask_words - split + splits - 1) / splits : 0u;
    for (uint chunk = 0; chunk < split_words; chunk += 32) {
        uint word = split + (chunk + lane) * splits;
        bool selected = chunk + lane < split_words
            && (params.every_block != 0u || ((row_mask[word] >> simd_group) & 1u) != 0u);
        uint chosen = uint(static_cast<simd_vote::vote_t>(simd_ballot(selected)));
        while (chosen != 0u) {
            uint k = split + (chunk + ctz(chosen)) * splits;
            chosen &= chosen - 1u;
            uint block = k * 32 + simd_group;
            if (block >= attended) {
                break;
            }
            uint first = block * QSA_BLOCK;
            uint count = min(first + QSA_BLOCK, r.position + 1) - first;
            // a block of four lies inside one pool block of sixteen: one table word, and its keys and values read
            // before the first of its positions is weighed
            ulong at = (ulong(table[r.table + first / STREAM_POOL_POSITIONS]) * STREAM_POOL_POSITIONS
                        + first % STREAM_POOL_POSITIONS) * row_elements + ulong(kv_head) * width;
            half key_lane[QSA_BLOCK][MASKED_MOST_WIDTH / 32];
            half value_lane[QSA_BLOCK][MASKED_MOST_WIDTH / 32];
            if (width == MASKED_MOST_WIDTH) {
                // the widest head: a lane's eight halves in two loads of four
                for (uint j = 0; j < QSA_BLOCK; ++j) {
                    ulong from = at + j * row_elements + lane * 8;
                    half4 k0 = j < count ? *(device const half4 *)(keys + from) : half4(0.0h);
                    half4 k1 = j < count ? *(device const half4 *)(keys + from + 4) : half4(0.0h);
                    half4 v0 = j < count ? *(device const half4 *)(values + from) : half4(0.0h);
                    half4 v1 = j < count ? *(device const half4 *)(values + from + 4) : half4(0.0h);
                    for (uint e = 0; e < 4; ++e) {
                        key_lane[j][e] = k0[e];
                        key_lane[j][4 + e] = k1[e];
                        value_lane[j][e] = v0[e];
                        value_lane[j][4 + e] = v1[e];
                    }
                }
            } else {
                for (uint j = 0; j < QSA_BLOCK; ++j) {
                    for (uint e = 0; e < MASKED_MOST_WIDTH / 32; ++e) {
                        uint column = lane * per_lane + e;
                        bool held = j < count && e < per_lane && column < width;
                        key_lane[j][e] = held ? keys[at + j * row_elements + column] : half(0.0h);
                        value_lane[j][e] = held ? values[at + j * row_elements + column] : half(0.0h);
                    }
                }
            }
            // every index below a constant, so the arrays stay in registers: a position past the row's own is
            // predicated off, never a break (the same terms; with the break the walk and its combine took 22 to 33
            // against 18.0 us at 1K and 44.3 against 35.8 after 32K, `the_masked_attention_rates`, 2026-12-18)
            for (uint j = 0; j < QSA_BLOCK; ++j) {
                if (j < count) {
                    float dot = 0.0f;
                    for (uint e = 0; e < MASKED_MOST_WIDTH / 32; ++e) {
                        uint column = lane * per_lane + e;
                        if (e < per_lane && column < width) {
                            float term = q_lane[e] * float(key_lane[j][e]);
                            dot += term;
                        }
                    }
                    float score = simd_sum(dot) * params.scale;
                    float next_maximum = max(maximum, score);
                    float rescale = exp(maximum - next_maximum);
                    float weight = exp(score - next_maximum);
                    denominator = denominator * rescale + weight;
                    for (uint e = 0; e < MASKED_MOST_WIDTH / 32; ++e) {
                        if (e < per_lane) {
                            float value = float(value_lane[j][e]);
                            float kept = accumulated[e] * rescale;
                            float term = weight * value;
                            accumulated[e] = kept + term;
                        }
                    }
                    maximum = next_maximum;
                }
            }
        }
    }
    if (lane == 0) {
        partial_maxima[simd_group] = maximum;
        partial_denominators[simd_group] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // lane `s` of every SIMD group holds SIMD group `s`'s maximum and its factor; a SIMD group that saw no position has
    // maximum -inf, and exp(-inf) is zero; a split none of whose SIMD groups saw a position (the row's open block is
    // always another split's) weighs nothing
    float overall = simd_max(partial_maxima[lane]);
    float factor = overall == -INFINITY ? 0.0f : exp(partial_maxima[lane] - overall);
    float total = simd_sum(partial_denominators[lane] * factor);
    // one split writes the row's columns; several write their maximum, sum and unscaled columns at
    // `((row * query_heads + head) * most + z) * (width + 2)`
    bool whole = splits == 1u;
    device float *destination = whole
        ? output + (ulong(row) * params.query_heads + head) * width
        : partials + ((ulong(row) * params.query_heads + head) * masked_most_splits(params.query_heads) + split)
              * (width + 2);
    if (!whole && simd_group == 0 && lane == 0) {
        destination[0] = overall;
        destination[1] = total;
    }
    // column `g + 32 e`: SIMD group `g`'s lanes read the 32 groups' parts of it, lane `s` group `s`'s (a column past
    // the head's lanes predicated off, uniformly over the threadgroup, never a break)
    for (uint e = 0; e < MASKED_MOST_WIDTH / 32; ++e) {
        if (e < per_lane) {
            exchange[lane * MASKED_SIMD_GROUPS + simd_group] = accumulated[e];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float term = exchange[simd_group * MASKED_SIMD_GROUPS + lane] * factor;
            float sum = simd_sum(term);
            uint column = simd_group * per_lane + e;
            if (lane == 0 && column < width) {
                if (whole) {
                    destination[column] = masked_gated(sum / total, gate, params, row, head, column);
                } else {
                    destination[2 + column] = sum;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// **The same walk for heads of 256**, the width of the release (`stream_masked_attention_f16`'s order, word for word): a lane's
// eight columns are two vectors of four, so a block's four positions stay in registers with no column predicated off. On
// the M5 Max six rows of sixteen heads took 49 against 56 us at 500 positions, 99 against 139 at 2,000 and 141 against 167 at
// 8,000 (with their combine, 2026-12-26). Tried there and left out: a block's four positions weighed side by side (65 to 67 us),
// and one read of a block for two, four or eight query heads (51, 74 and 326 us: the heads' sums leave the registers).
kernel void stream_masked_attention_w256_f16(device const float *query [[buffer(0)]],
                                             device const half *keys [[buffer(1)]],
                                             device const half *values [[buffer(2)]],
                                             device float *output [[buffer(3)]],
                                             device const uint *table [[buffer(4)]],
                                             device const uint *rows [[buffer(5)]],
                                             device const uint *mask [[buffer(6)]],
                                             constant MaskedAttentionParams &params [[buffer(7)]],
                                             device float *partials [[buffer(8)]],
                                             device const float *gate [[buffer(9)]],
                                             uint3 group [[threadgroup_position_in_grid]],
                                             uint lane [[thread_index_in_simdgroup]],
                                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float exchange[4][MASKED_SIMD_GROUPS * 32];
    threadgroup float partial_maxima[MASKED_SIMD_GROUPS];
    threadgroup float partial_denominators[MASKED_SIMD_GROUPS];
    const uint head = group.x;
    const uint row = group.y;
    const uint split = group.z;
    const StreamRow r = stream_row(rows, row);
    const uint attended = r.position / QSA_BLOCK + 1;
    const uint splits = masked_splits(attended, params.query_heads);
    if (split >= splits) {
        return;
    }
    const uint kv_head = head / (params.query_heads / params.kv_heads);
    const ulong row_elements = ulong(params.kv_heads) * MASKED_MOST_WIDTH;
    device const uint *row_mask = mask + ulong(row) * params.mask_stride;
    device const float *own = query + (ulong(row) * params.query_heads + head) * MASKED_MOST_WIDTH + lane * 8;
    const float4 q[2] = {float4(*(device const packed_float4 *)own), float4(*(device const packed_float4 *)(own + 4))};
    float4 accumulated[2] = {float4(0.0f), float4(0.0f)};
    float maximum = -INFINITY;
    float denominator = 0.0f;
    const uint mask_words = (attended + 31) / 32;
    const uint split_words = mask_words > split ? (mask_words - split + splits - 1) / splits : 0u;
    for (uint chunk = 0; chunk < split_words; chunk += 32) {
        const uint word = split + (chunk + lane) * splits;
        const bool selected = chunk + lane < split_words
            && (params.every_block != 0u || ((row_mask[word] >> simd_group) & 1u) != 0u);
        uint chosen = uint(static_cast<simd_vote::vote_t>(simd_ballot(selected)));
        while (chosen != 0u) {
            const uint k = split + (chunk + ctz(chosen)) * splits;
            chosen &= chosen - 1u;
            const uint block = k * 32 + simd_group;
            if (block >= attended) {
                break;
            }
            const uint first = block * QSA_BLOCK;
            const uint count = min(first + QSA_BLOCK, r.position + 1) - first;
            const ulong at = (ulong(table[r.table + first / STREAM_POOL_POSITIONS]) * STREAM_POOL_POSITIONS
                              + first % STREAM_POOL_POSITIONS) * row_elements
                + ulong(kv_head) * MASKED_MOST_WIDTH + lane * 8;
            half4 key[QSA_BLOCK][2];
            half4 value[QSA_BLOCK][2];
            #pragma unroll
            for (uint j = 0; j < QSA_BLOCK; ++j) {
                const ulong from = at + j * row_elements;
                const bool held = j < count;
                key[j][0] = held ? *(device const half4 *)(keys + from) : half4(0.0h);
                key[j][1] = held ? *(device const half4 *)(keys + from + 4) : half4(0.0h);
                value[j][0] = held ? *(device const half4 *)(values + from) : half4(0.0h);
                value[j][1] = held ? *(device const half4 *)(values + from + 4) : half4(0.0h);
            }
            #pragma unroll
            for (uint j = 0; j < QSA_BLOCK; ++j) {
                if (j < count) {
                    const float4 low = q[0] * float4(key[j][0]);
                    const float4 high = q[1] * float4(key[j][1]);
                    float dot = 0.0f;
                    #pragma unroll
                    for (uint e = 0; e < 4; ++e) {
                        dot += low[e];
                    }
                    #pragma unroll
                    for (uint e = 0; e < 4; ++e) {
                        dot += high[e];
                    }
                    const float score = simd_sum(dot) * params.scale;
                    const float next_maximum = max(maximum, score);
                    const float rescale = exp(maximum - next_maximum);
                    const float weight = exp(score - next_maximum);
                    denominator = denominator * rescale + weight;
                    #pragma unroll
                    for (uint e = 0; e < 2; ++e) {
                        const float4 kept = accumulated[e] * rescale;
                        const float4 term = weight * float4(value[j][e]);
                        accumulated[e] = kept + term;
                    }
                    maximum = next_maximum;
                }
            }
        }
    }
    if (lane == 0) {
        partial_maxima[simd_group] = maximum;
        partial_denominators[simd_group] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float overall = simd_max(partial_maxima[lane]);
    const float factor = overall == -INFINITY ? 0.0f : exp(partial_maxima[lane] - overall);
    const float total = simd_sum(partial_denominators[lane] * factor);
    const bool whole = splits == 1u;
    device float *destination = whole
        ? output + (ulong(row) * params.query_heads + head) * MASKED_MOST_WIDTH
        : partials + ((ulong(row) * params.query_heads + head) * masked_most_splits(params.query_heads) + split)
              * (MASKED_MOST_WIDTH + 2);
    if (!whole && simd_group == 0 && lane == 0) {
        destination[0] = overall;
        destination[1] = total;
    }
    // four columns behind a barrier: SIMD group `g`'s lanes read the 32 groups' parts of its own
    #pragma unroll
    for (uint part = 0; part < 2; ++part) {
        #pragma unroll
        for (uint e = 0; e < 4; ++e) {
            exchange[e][lane * MASKED_SIMD_GROUPS + simd_group] = accumulated[part][e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint e = 0; e < 4; ++e) {
            const float term = exchange[e][simd_group * MASKED_SIMD_GROUPS + lane] * factor;
            const float sum = simd_sum(term);
            const uint column = simd_group * 8 + 4 * part + e;
            if (lane == e) {
                if (whole) {
                    destination[column] = masked_gated(sum / total, gate, params, row, head, column);
                } else {
                    destination[2 + column] = sum;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The splits of a (query head, row) that took several (`stream_masked_attention_f16`), a column a thread: the maximum
// of their maxima, then the sum and each column's in split order, each part scaled by `exp(m_z - m)`.
kernel void stream_masked_combine_f32(device const float *partials [[buffer(0)]],
                                      device float *output [[buffer(1)]],
                                      device const uint *rows [[buffer(2)]],
                                      constant MaskedAttentionParams &params [[buffer(3)]],
                                      device const float *gate [[buffer(4)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint column [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    uint head = group.x;
    uint row = group.y;
    StreamRow r = stream_row(rows, row);
    uint splits = masked_splits(r.position / QSA_BLOCK + 1, params.query_heads);
    uint width = params.width;
    if (splits == 1u || column >= width) {
        return;
    }
    device const float *part = partials
        + (ulong(row) * params.query_heads + head) * masked_most_splits(params.query_heads) * (width + 2);
    float overall = -INFINITY;
    for (uint z = 0; z < splits; ++z) {
        overall = max(overall, part[z * (width + 2)]);
    }
    float total = 0.0f;
    float sum = 0.0f;
    for (uint z = 0; z < splits; ++z) {
        device const float *p = part + z * (width + 2);
        float factor = exp(p[0] - overall);
        float weighed = p[1] * factor;
        total = total + weighed;
        float term = p[2 + column] * factor;
        sum = sum + term;
    }
    output[(ulong(row) * params.query_heads + head) * width + column] =
        masked_gated(sum / total, gate, params, row, head, column);
}

// ---------------------------------------------------------------------------------------------
// The n-gram layer (the oracle's `Ple::mix`, after the host's gather: `embedded` is the staged side rows decoded to
// `f32`, and the key `W_k e` and value `W_v e` are the kernel set's products):
//   K_b = norm_k(k_b), Q_b = norm_q(R_b)            grouped zero-centred norms over `hidden`, the gains landed `1 + w`
//   g_b = (K_b . Q_b) / sqrt(hidden);  g_b = sqrt(max(|g_b|, 1e-6)) * sign(g_b)
//   u_b = sigmoid(g_b) * v;  n_b = norm_c(u_b)
//   R += u + silu(sum_tap conv[c][tap] * n[p - (taps - 1 - tap) * dilation][c])     zero before the sequence
// `stream_ngram_gate_f32` (a branch of a row a threadgroup of 256, each sum `stream_block_total`'s) writes `u` and `n`;
// `stream_ngram_conv_f32` (a thread four values, each its own sums) adds to the stream, the earlier rows' `n` from the pass where they are its
// rows, else from the seat's history (`f32[records][history_stride]`, position `q` at row `q % history_rows`);
// `stream_ngram_keep_f32` then writes the pass's last `history_rows` rows of each seat into its history.
// ---------------------------------------------------------------------------------------------

constant float NGRAM_GATE_FLOOR = 1e-6f;

struct NgramGateParams {
    uint hidden;
    uint branches;
    // Values between two rows of the key product's output and of the value product's.
    uint key_stride;
    uint value_stride;
    float epsilon;
    // `sqrt(hidden)` as the host rounds it.
    float root;
};

template <typename S>
kernel void stream_ngram_gate_t(device const S *stream [[buffer(0)]],
                                  device const S *keys [[buffer(1)]],
                                  device const S *values [[buffer(2)]],
                                  device const float *key_gain [[buffer(3)]],
                                  device const float *query_gain [[buffer(4)]],
                                  device const float *conv_gain [[buffer(5)]],
                                  device float *gated [[buffer(6)]],
                                  device float *normed [[buffer(7)]],
                                  constant NgramGateParams &params [[buffer(8)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    uint hidden = params.hidden;
    uint branch = group.x;
    uint row = group.y;
    ulong at = (ulong(row) * params.branches + branch) * hidden;
    ulong gain_at = ulong(branch) * hidden;
    device const S *x = stream + at;
    device const S *k = keys + ulong(row) * params.key_stride + gain_at;
    device const S *v = values + ulong(row) * params.value_stride;
    float partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        partial += float(k[i]) * float(k[i]);
    }
    float key_inverse = 1.0f / sqrt(stream_block_total(partial, sums, lane, simd_group) / float(hidden)
                                    + params.epsilon);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        partial += float(x[i]) * float(x[i]);
    }
    float query_inverse = 1.0f / sqrt(stream_block_total(partial, sums, lane, simd_group) / float(hidden)
                                      + params.epsilon);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        float key = (float(k[i]) * key_inverse) * key_gain[gain_at + i];
        float query = (float(x[i]) * query_inverse) * query_gain[gain_at + i];
        partial += key * query;
    }
    float gate = stream_block_total(partial, sums, lane, simd_group) / params.root;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate = sqrt(max(fabs(gate), NGRAM_GATE_FLOOR)) * sign(gate);
    float scale = stream_sigmoid(gate);
    partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        float u = scale * float(v[i]);
        partial += u * u;
    }
    float conv_inverse = 1.0f / sqrt(stream_block_total(partial, sums, lane, simd_group) / float(hidden)
                                     + params.epsilon);
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        float u = scale * float(v[i]);
        gated[at + i] = u;
        normed[at + i] = (u * conv_inverse) * conv_gain[gain_at + i];
    }
}

#define NGRAM_GATE_INSTANCE(NAME, S)                                                                 \
    template [[host_name(NAME)]] kernel void stream_ngram_gate_t<S>(                                 \
        device const S *stream [[buffer(0)]], device const S *keys [[buffer(1)]],                    \
        device const S *values [[buffer(2)]], device const float *key_gain [[buffer(3)]],            \
        device const float *query_gain [[buffer(4)]], device const float *conv_gain [[buffer(5)]],   \
        device float *gated [[buffer(6)]], device float *normed [[buffer(7)]],                       \
        constant NgramGateParams &params [[buffer(8)]], uint2 group [[threadgroup_position_in_grid]], \
        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],           \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
NGRAM_GATE_INSTANCE("stream_ngram_gate_f32", float)
// the bf16 road: the stream and the key and value products' rows bf16, the gated and normed rows (the history's) `f32`
NGRAM_GATE_INSTANCE("stream_ngram_gate_bf16", bfloat)

struct NgramConvParams {
    uint rows;
    // The stream's values a row.
    uint width;
    uint taps;
    uint dilation;
    uint history_rows;
    // Values between two records' histories.
    uint history_stride;
};

// A thread four consecutive values of a row (the stream's width whole fours, the host's check): each value's taps,
// products and sums those of a thread a value, in the same order, read four at a time (series 1 of 2026-12-14).
template <typename S>
kernel void stream_ngram_conv_t(device const float *normed [[buffer(0)]],
                                  device const float *gated [[buffer(1)]],
                                  device const float *history [[buffer(2)]],
                                  device const float *conv [[buffer(3)]],
                                  device const uint *rows [[buffer(4)]],
                                  device S *stream [[buffer(5)]],
                                  constant NgramConvParams &params [[buffer(6)]],
                                  uint index [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    const uint quads = params.width / 4;
    if (index >= params.rows * quads) {
        return;
    }
    uint row = index / quads;
    uint c = 4 * (index % quads);
    StreamRow r = stream_row(rows, row);
    uint seat_first = r.position - (row - r.first_row);
    float4 sum = float4(0.0f);
    for (uint tap = 0; tap < params.taps; ++tap) {
        uint back = (params.taps - 1 - tap) * params.dilation;
        float4 value = float4(0.0f);
        if (back <= r.position) {
            uint q = r.position - back;
            value = q >= seat_first
                ? *(device const float4 *)(normed + ulong(r.first_row + (q - seat_first)) * params.width + c)
                : *(device const float4 *)(history + ulong(r.record) * params.history_stride +
                                           ulong(q % params.history_rows) * params.width + c);
        }
        float4 weight = float4(conv[ulong(c) * params.taps + tap], conv[ulong(c + 1) * params.taps + tap],
                               conv[ulong(c + 2) * params.taps + tap], conv[ulong(c + 3) * params.taps + tap]);
        float4 term = weight * value;
        sum += term;
    }
    float4 activated = sum * float4(stream_sigmoid(sum.x), stream_sigmoid(sum.y), stream_sigmoid(sum.z),
                                    stream_sigmoid(sum.w));
    ulong at = ulong(row) * params.width + c;
    float4 added = *(device const float4 *)(gated + at) + activated;
    device vec<S, 4> *out = (device vec<S, 4> *)(stream + at);
    *out = vec<S, 4>(float4(*out) + added);
}

#define NGRAM_CONV_INSTANCE(NAME, S)                                                                 \
    template [[host_name(NAME)]] kernel void stream_ngram_conv_t<S>(                                 \
        device const float *normed [[buffer(0)]], device const float *gated [[buffer(1)]],           \
        device const float *history [[buffer(2)]], device const float *conv [[buffer(3)]],           \
        device const uint *rows [[buffer(4)]], device S *stream [[buffer(5)]],                       \
        constant NgramConvParams &params [[buffer(6)]], uint index [[thread_position_in_grid]]);
NGRAM_CONV_INSTANCE("stream_ngram_conv_f32", float)
NGRAM_CONV_INSTANCE("stream_ngram_conv_bf16", bfloat)

// A thread a value of a row among its seat's last `history_rows` of the pass.
kernel void stream_ngram_keep_f32(device const float *normed [[buffer(0)]],
                                  device const uint *rows [[buffer(1)]],
                                  device float *history [[buffer(2)]],
                                  constant NgramConvParams &params [[buffer(3)]],
                                  uint index [[thread_position_in_grid]]) {
    if (index >= params.rows * params.width) {
        return;
    }
    uint row = index / params.width;
    uint c = index % params.width;
    StreamRow r = stream_row(rows, row);
    if (r.last_row - row >= params.history_rows) {
        return;
    }
    history[ulong(r.record) * params.history_stride + ulong(r.position % params.history_rows) * params.width + c] =
        normed[index];
}

// ---------------------------------------------------------------------------------------------
// **A lone decode row's attention prep in one launch** (`lone-decode-row`, role 23): the query heads' norm and rotation,
// the key heads' norm and rotation, and the keys' and values' append to the half cache, the words of `rms_norm_f32`
// (the query's input every `2 · head_dim` values), `rotary_f32` (split pairs) and `kv_append_paged_f16` over one row.
// Threadgroup h < heads a query head, then a key head each (its value head's append beside it); RMS_NORM_THREADS
// threads, as `rms_norm_f32` runs, so a head's sum of squares meets in the same tree. The expressions are those
// kernels' own (the library's contraction rule takes them alike).
// ---------------------------------------------------------------------------------------------
constant uint ATTN_PREP_THREADS = 256;
constant uint ATTN_PREP_MOST_WIDTH = 512;

struct AttnPrepParams {
    uint heads;
    uint kv_heads;
    uint head_dim;
    uint pairs;
    float epsilon;
    uint position;
    uint block_positions;
};

kernel void stream_attn_prep_one_row_f32(device const float *projection [[buffer(0)]],
                                         device const float *key [[buffer(1)]],
                                         device const float *value [[buffer(2)]],
                                         device const float *query_weight [[buffer(3)]],
                                         device const float *key_weight [[buffer(4)]],
                                         device const float *table [[buffer(5)]],
                                         device float *query [[buffer(6)]],
                                         device float *key_normed [[buffer(7)]],
                                         device const uint *block_table [[buffer(8)]],
                                         device half *key_cache [[buffer(9)]],
                                         device half *value_cache [[buffer(10)]],
                                         constant AttnPrepParams &params [[buffer(11)]],
                                         uint head [[threadgroup_position_in_grid]],
                                         uint thread_index [[thread_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint simd_group [[simdgroup_index_in_threadgroup]],
                                         uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    threadgroup float normed[ATTN_PREP_MOST_WIDTH];
    const uint threads = ATTN_PREP_THREADS;
    const uint columns = min(params.head_dim, ATTN_PREP_MOST_WIDTH);
    const bool is_query = head < params.heads;
    const uint k = is_query ? 0 : head - params.heads;
    device const float *x = is_query ? projection + ulong(head) * 2 * params.head_dim : key + ulong(k) * params.head_dim;
    device const float *weight = is_query ? query_weight : key_weight;
    // `rms_norm_t`'s sum and its two meets
    float sum = 0.0f;
    for (uint column = thread_index; column < columns; column += threads) {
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
    float inverse = 1.0f / sqrt(partial[0] / float(columns) + params.epsilon);
    for (uint column = thread_index; column < columns; column += threads) {
        normed[column] = float(float(x[column]) * inverse * weight[column]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // `rotary_f32`'s turn of each split pair, then the head's values out (a key's also to the cache, rounded to half)
    for (uint pair = thread_index; pair < params.pairs; pair += threads) {
        float cosine = table[pair * 2];
        float sine = table[pair * 2 + 1];
        float low = normed[pair];
        float high = normed[pair + params.pairs];
        normed[pair] = low * cosine - high * sine;
        normed[pair + params.pairs] = low * sine + high * cosine;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (is_query) {
        device float *y = query + ulong(head) * params.head_dim;
        for (uint column = thread_index; column < columns; column += threads) {
            y[column] = normed[column];
        }
        return;
    }
    PagedCache paged = {block_table, params.block_positions};
    const ulong row_elements = ulong(params.kv_heads) * params.head_dim;
    const ulong at = paged.row(params.position) * row_elements + ulong(k) * params.head_dim;
    device float *y = key_normed + ulong(k) * params.head_dim;
    device const float *v = value + ulong(k) * params.head_dim;
    for (uint column = thread_index; column < columns; column += threads) {
        const float out = normed[column];
        y[column] = out;
        key_cache[at + column] = half(float(out));
        value_cache[at + column] = half(float(v[column]));
    }
}
