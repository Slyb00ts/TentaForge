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
// sum written here is rounded on its own, nothing fused, as `tenta_schedule::routed` writes the combine. The weight
// decoders are kernels.metal's (`q4k_weight`, `q6k_weight`, `q8_step_weight`, `fp_weight`, `affine_weight`) and keep
// their own arithmetic, so a weight is the value the gathers and the dense products read.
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
// eps)` and `n = (x * inverse) * g`.
kernel void stream_norm_f32(device const float *stream [[buffer(0)]],
                            device const float *gain [[buffer(1)]],
                            device float *normed [[buffer(2)]],
                            constant StreamNormParams &params [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    ulong at = (ulong(group.y) * params.branches + group.x) * params.hidden;
    device const float *x = stream + at;
    float partial = 0.0f;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        partial += x[i] * x[i];
    }
    float total = stream_block_total(partial, sums, lane, simd_group);
    float inverse = 1.0f / sqrt(total / float(params.hidden) + params.epsilon);
    device const float *g = gain + ulong(group.x) * params.hidden;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        normed[at + i] = (x[i] * inverse) * g[i];
    }
}

// **The write, then the next read's norm** (threadgroup (branch, row)): `R_b = R_b + y * s_b` for each element the
// thread owns, written back, and the norm of the written values as `stream_norm_f32` takes it.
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
    #pragma clang fp contract(off)
    threadgroup float sums[STREAM_NORM_THREADS / 32];
    ulong at = (ulong(group.y) * params.branches + group.x) * params.hidden;
    device float *x = stream + at;
    device const float *y = output + ulong(group.y) * params.hidden;
    float s = scalars[ulong(group.y) * params.scalar_stride + group.x];
    float partial = 0.0f;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        float term = y[i] * s;
        float value = x[i] + term;
        x[i] = value;
        partial += value * value;
    }
    float total = stream_block_total(partial, sums, lane, simd_group);
    float inverse = 1.0f / sqrt(total / float(params.hidden) + params.epsilon);
    device const float *g = gain + ulong(group.x) * params.hidden;
    for (uint i = tid; i < params.hidden; i += STREAM_NORM_THREADS) {
        normed[at + i] = (x[i] * inverse) * g[i];
    }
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
// `v = d[r] / branches`, and `s[b] = 2 * sigmoid(i[b] / branches)`.
kernel void stream_mix_scalars_f32(device const float *di [[buffer(0)]],
                                   device float *low [[buffer(1)]],
                                   device float *scalars [[buffer(2)]],
                                   constant MixScalarsParams &params [[buffer(3)]],
                                   uint index [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    uint per_row = params.rank + params.injects;
    if (index >= params.rows * per_row) {
        return;
    }
    uint row = index / per_row;
    uint i = index % per_row;
    float v = di[ulong(row) * params.di_stride + i] / params.branches;
    float sigmoid = stream_sigmoid(v);
    if (i < params.rank) {
        low[ulong(row) * params.rank + i] = v * sigmoid;
    } else {
        scalars[ulong(row) * params.injects + (i - params.rank)] = 2.0f * sigmoid;
    }
}

struct MixReadParams {
    uint rows;
    uint hidden;
    uint branches;
    // The `up` product's row (at least branches * hidden).
    uint up_stride;
};

// **The block input** (a thread an output): `x[c] = (sum_b sigmoid(u_b[c]) * n_b[c]) / branches`, branch 0 first.
kernel void stream_mix_read_f32(device const float *up [[buffer(0)]],
                                device const float *normed [[buffer(1)]],
                                device float *mixed [[buffer(2)]],
                                constant MixReadParams &params [[buffer(3)]],
                                uint index [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (index >= params.rows * params.hidden) {
        return;
    }
    uint row = index / params.hidden;
    uint c = index % params.hidden;
    device const float *u = up + ulong(row) * params.up_stride;
    device const float *n = normed + ulong(row) * params.branches * params.hidden;
    float sum = 0.0f;
    for (uint b = 0; b < params.branches; ++b) {
        float term = stream_sigmoid(u[b * params.hidden + c]) * n[b * params.hidden + c];
        sum = b == 0 ? term : sum + term;
    }
    mixed[index] = sum / float(params.branches);
}

// ---------------------------------------------------------------------------------------------
// The routed block (ADR-0068 amendment of 2026-12-08, decisions 3 and 6; `tenta_schedule::routed`):
//   the router rule, the slot order and the work list, the grouped expert products, the combine.
// ---------------------------------------------------------------------------------------------

constant uint ROUTE_THREADS = 256;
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

// **One row's route** (threadgroup a row, 256 threads):
// - the logits: SIMD group g scores experts g, g + 8, ..., and after them the shared expert's gate row; lane l sums
//   x[j] * w[j] over j = l, l + 32, ... in ascending order from +0, then `simd_sum`;
// - the largest logit `mx` (a NaN is never larger; exact in any order);
// - `e_i = exp(l_i - mx)`, `Z` thread t's e_t, e_{t+256}, ... from +0, then `stream_block_total`, `p_i = e_i / Z`;
// - the top k of the p_i by `route_ranks_above` (each expert counts the experts above it), in ascending expert order;
// - `Zk` the chosen p in ascending expert order from +0, each weight `p_i / Zk`;
// - the shared expert's gate `sigmoid(logit)`.
kernel void stream_route_f32(device const float *input [[buffer(0)]],
                             device const float *router [[buffer(1)]],
                             device const float *shared_gate [[buffer(2)]],
                             device uint *ids [[buffer(3)]],
                             device float *weights [[buffer(4)]],
                             device float *gates [[buffer(5)]],
                             constant RouteParams &params [[buffer(6)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float logits[ROUTE_MOST_EXPERTS + 1];
    threadgroup float chances[ROUTE_MOST_EXPERTS];
    threadgroup uint chosen[ROUTE_MOST_EXPERTS];
    threadgroup uint picked[ROUTE_MOST_TOP_K];
    threadgroup float sums[ROUTE_THREADS / 32];
    threadgroup float most[ROUTE_THREADS / 32];
    uint experts = params.experts;
    device const float *x = input + ulong(row) * params.hidden;
    for (uint e = simd_group; e <= experts; e += ROUTE_THREADS / 32) {
        device const float *w = e < experts ? router + ulong(e) * params.hidden : shared_gate;
        float partial = 0.0f;
        for (uint j = lane; j < params.hidden; j += 32) {
            partial += x[j] * w[j];
        }
        float total = simd_sum(partial);
        if (lane == 0) {
            logits[e] = total;
        }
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
    // an expert is chosen when fewer than k experts rank above it (the ranking is a strict total order)
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        uint above = 0;
        float mine = chances[e];
        for (uint other = 0; other < experts && above < params.top_k; ++other) {
            above += route_ranks_above(other, chances[other], e, mine) ? 1u : 0u;
        }
        chosen[e] = above < params.top_k ? 1u : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < experts; e += ROUTE_THREADS) {
        if (chosen[e] != 0) {
            uint rank = 0;
            for (uint below = 0; below < e; ++below) {
                rank += chosen[below];
            }
            picked[rank] = e;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < params.top_k) {
        float chosen_total = 0.0f;
        for (uint rank = 0; rank < params.top_k; ++rank) {
            chosen_total += chances[picked[rank]];
        }
        uint expert = picked[tid];
        ids[ulong(row) * params.top_k + tid] = expert;
        weights[ulong(row) * params.top_k + tid] = chances[expert] / chosen_total;
    }
    if (tid == 0) {
        gates[row] = stream_sigmoid(logits[experts]);
    }
}

struct OrderParams {
    uint slots;
    uint experts;
    // The work list's token tile.
    uint tokens;
};

// **The pass's slot order and work list** (one threadgroup of 256; `tenta_schedule::routed::routed_order` bit for bit):
// each expert counted, the offsets and each expert's first item a prefix in ascending expert order, then each expert's
// slots placed in ascending slot order (so by row inside an expert) and its items cut by the token tile. `work` holds
// `(expert, first position, count)` an item, `items[0]` the list's length. An id at or past `experts` is not placed.
kernel void stream_route_order(device const uint *ids [[buffer(0)]],
                               device uint *order [[buffer(1)]],
                               device uint *slot_of [[buffer(2)]],
                               device uint *offsets [[buffer(3)]],
                               device uint *work [[buffer(4)]],
                               device uint *items [[buffer(5)]],
                               constant OrderParams &params [[buffer(6)]],
                               uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint counts[ROUTE_MOST_EXPERTS];
    threadgroup uint firsts[ROUTE_MOST_EXPERTS];
    threadgroup uint first_items[ROUTE_MOST_EXPERTS];
    for (uint e = tid; e < params.experts; e += ROUTE_THREADS) {
        uint count = 0;
        for (uint s = 0; s < params.slots; ++s) {
            count += ids[s] == e ? 1u : 0u;
        }
        counts[e] = count;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint running = 0;
        uint running_items = 0;
        for (uint e = 0; e < params.experts; ++e) {
            firsts[e] = running;
            first_items[e] = running_items;
            offsets[e] = running;
            running += counts[e];
            running_items += (counts[e] + params.tokens - 1) / params.tokens;
        }
        offsets[params.experts] = running;
        items[0] = running_items;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = tid; e < params.experts; e += ROUTE_THREADS) {
        uint position = firsts[e];
        for (uint s = 0; s < params.slots; ++s) {
            if (ids[s] == e) {
                order[position] = s;
                slot_of[s] = position;
                ++position;
            }
        }
        uint count = counts[e];
        uint item = first_items[e];
        for (uint done = 0; done < count; done += params.tokens) {
            work[3 * item] = e;
            work[3 * item + 1] = firsts[e] + done;
            work[3 * item + 2] = min(params.tokens, count - done);
            ++item;
        }
    }
}

// The expert planes' encodings (`StreamKernels`' pipelines, one each).
constant uint EXPERT_FORMAT_Q4K = 0;
constant uint EXPERT_FORMAT_Q6K = 1;
constant uint EXPERT_FORMAT_Q8STEP = 2;
constant uint EXPERT_FORMAT_BF16 = 3;
constant uint EXPERT_FORMAT_AFFINE = 4;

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
};

template <uint Format>
inline float expert_weight(device const uchar *plane, uint row, uint column, constant ExpertParams &p) {
    if (Format == EXPERT_FORMAT_Q4K) {
        return q4k_weight(plane, row, column, p.steps, p.shift);
    } else if (Format == EXPERT_FORMAT_Q6K) {
        return q6k_weight(plane, row, column, p.steps, p.shift);
    } else if (Format == EXPERT_FORMAT_Q8STEP) {
        return q8_step_weight(plane, row, column, p.steps, p.shift);
    } else if (Format == EXPERT_FORMAT_BF16) {
        return fp_weight<FP_FORMAT_BF16>(plane, row, column, p.steps, p.shift);
    }
    return affine_weight(plane, row, column, p.steps, p.shift, p.bits, p.group);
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
STREAM_EXPERT_INSTANCES(EXPERT_FORMAT_AFFINE, "affine")

struct CombineParams {
    uint rows;
    uint hidden;
    uint top_k;
};

// **The combine** (a thread an output; `tenta_schedule::routed::combine_row` bit for bit): `y = +0`, then for each rank
// in ascending order (so experts ascending) `y = y + w_rank * o[slot_of(row, rank)][c]`, then `y + gate * shared[c]`.
kernel void stream_combine_f32(device const float *outputs [[buffer(0)]],
                               device const uint *slot_of [[buffer(1)]],
                               device const float *weights [[buffer(2)]],
                               device const float *shared [[buffer(3)]],
                               device const float *gates [[buffer(4)]],
                               device float *combined [[buffer(5)]],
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
        float term = weights[slot] * outputs[ulong(slot_of[slot]) * params.hidden + c];
        sum += term;
    }
    float shared_term = gates[row] * shared[index];
    combined[index] = sum + shared_term;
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
//   (`f32[records][ring_stride]`, slot `q % 4`), after the prep (which reads the ring the pass found).
// - `stream_qsa_scores_f32`: `tenta_schedule::qsa::score` bit for bit, every complete block of every row: four fused
//   multiply-add chains over the 128 elements ascending from +0 (the key's half widened exactly), then `max(d, 0)`
//   added in head order from +0; unscaled, as AMD's (a positive scale moves no rank but by rounding).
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
constant uint QSA_SELECT_THREADS = 256;

struct QsaPrepParams {
    uint rows;
    // Values between two rows of the index product's output (its query heads, then its raw key).
    uint projected_stride;
    float epsilon;
    // Values between two records' rings.
    uint ring_stride;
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

// `turns`: four times 32 values a row, the cosines and sines at the row's position, then at its block's first.
kernel void stream_qsa_prep_f32(device const float *projected [[buffer(0)]],
                                device const uint *rows [[buffer(1)]],
                                device const float *turns [[buffer(2)]],
                                device const float *query_gain [[buffer(3)]],
                                device const float *key_gain [[buffer(4)]],
                                device const float *ring [[buffer(5)]],
                                device const uint *table [[buffer(6)]],
                                device float *queries [[buffer(7)]],
                                device half *index_keys [[buffer(8)]],
                                constant QsaPrepParams &params [[buffer(9)]],
                                uint row [[threadgroup_position_in_grid]],
                                uint t [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float sums[QSA_WIDTH / 32];
    threadgroup float slab[QSA_WIDTH];
    StreamRow r = stream_row(rows, row);
    device const float *angles = turns + ulong(row) * 4 * QSA_PAIRS;
    device const float *input = projected + ulong(row) * params.projected_stride;
    for (uint h = 0; h < QSA_HEADS; ++h) {
        float n = qsa_norm(input[h * QSA_WIDTH + t], query_gain[t], params.epsilon, sums, lane, simd_group);
        queries[(ulong(row) * QSA_HEADS + h) * QSA_WIDTH + t] = qsa_rotate(n, t, angles, slab);
    }
    if ((r.position + 1) % QSA_BLOCK != 0) {
        return;
    }
    uint block_first = r.position + 1 - QSA_BLOCK;
    uint seat_first = r.position - (row - r.first_row);
    float sum = 0.0f;
    for (uint i = 0; i < QSA_BLOCK; ++i) {
        uint q = block_first + i;
        float value = q >= seat_first
            ? projected[ulong(r.first_row + (q - seat_first)) * params.projected_stride + QSA_HEADS * QSA_WIDTH + t]
            : ring[ulong(r.record) * params.ring_stride + (q % QSA_BLOCK) * QSA_WIDTH + t];
        sum = sum + value;
    }
    float pooled = sum * 0.25f;
    float n = qsa_norm(pooled, key_gain[t], params.epsilon, sums, lane, simd_group);
    float key = qsa_rotate(n, t, angles + 2 * QSA_PAIRS, slab);
    uint block = r.position / QSA_BLOCK;
    uint entry = table[r.table + r.position / STREAM_POOL_POSITIONS];
    index_keys[(ulong(entry) * QSA_KEYS_PER_POOL_BLOCK + block % QSA_KEYS_PER_POOL_BLOCK) * QSA_WIDTH + t] = half(key);
}

struct QsaRingParams {
    uint rows;
    uint projected_stride;
    uint ring_stride;
};

// A thread an element of a row: the raw key of a row whose block is still open at its seat's last row of the pass.
kernel void stream_qsa_ring_f32(device const float *projected [[buffer(0)]],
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
        projected[ulong(row) * params.projected_stride + QSA_HEADS * QSA_WIDTH + t];
}

struct QsaScoreParams {
    uint rows;
    // Scores between two rows.
    uint score_stride;
};

// Threadgroup (blocks of 256, row): the row's turned queries in threadgroup memory, a complete block a thread.
kernel void stream_qsa_scores_f32(device const float *queries [[buffer(0)]],
                                  device const half *index_keys [[buffer(1)]],
                                  device const uint *table [[buffer(2)]],
                                  device const uint *rows [[buffer(3)]],
                                  device float *scores [[buffer(4)]],
                                  constant QsaScoreParams &params [[buffer(5)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint t [[thread_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float q[QSA_HEADS * QSA_WIDTH];
    uint row = group.y;
    StreamRow r = stream_row(rows, row);
    uint visible = (r.position + 1) / QSA_BLOCK;
    for (uint i = t; i < QSA_HEADS * QSA_WIDTH; i += QSA_SCORE_THREADS) {
        q[i] = queries[ulong(row) * QSA_HEADS * QSA_WIDTH + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint block = group.x * QSA_SCORE_THREADS + t;
    if (block >= visible || block >= params.score_stride) {
        return;
    }
    uint entry = table[r.table + block / QSA_KEYS_PER_POOL_BLOCK];
    device const half *key = index_keys
        + (ulong(entry) * QSA_KEYS_PER_POOL_BLOCK + block % QSA_KEYS_PER_POOL_BLOCK) * QSA_WIDTH;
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
    scores[ulong(row) * params.score_stride + block] = score;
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
// The attention over the selected blocks (the oracle's `attend`, before the output gate, which `sigmoid_gate_f32` of
// the kernel set multiplies after): threadgroup (query head, row) of eight SIMD groups; SIMD group `g` walks the
// blocks `g, g + 8, ...` up to the row's open block whose bit of the row's mask is set, each block's positions up to
// the row's own in ascending order, with a running maximum and sum; the eight are combined in ascending group order.
// The keys and values are the paged half cache of `kv_append_paged_f16` (position `q` at row `table[q / 16] * 16 +
// q % 16` of `kv_heads * width` halves). A row's order is a function of its position and its mask alone; an
// every-ones mask is the dense attention.
// ---------------------------------------------------------------------------------------------

constant uint MASKED_SIMD_GROUPS = 8;
constant uint MASKED_MOST_WIDTH = 256;

struct MaskedAttentionParams {
    uint rows;
    uint query_heads;
    uint kv_heads;
    uint width;
    float scale;
    uint mask_stride;
};

kernel void stream_masked_attention_f16(device const float *query [[buffer(0)]],
                                        device const half *keys [[buffer(1)]],
                                        device const half *values [[buffer(2)]],
                                        device float *output [[buffer(3)]],
                                        device const uint *table [[buffer(4)]],
                                        device const uint *rows [[buffer(5)]],
                                        device const uint *mask [[buffer(6)]],
                                        constant MaskedAttentionParams &params [[buffer(7)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]],
                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    #pragma clang fp contract(off)
    threadgroup float partial_sums[MASKED_SIMD_GROUPS * MASKED_MOST_WIDTH];
    threadgroup float partial_maxima[MASKED_SIMD_GROUPS];
    threadgroup float partial_denominators[MASKED_SIMD_GROUPS];
    uint head = group.x;
    uint row = group.y;
    StreamRow r = stream_row(rows, row);
    uint width = params.width;
    uint per_lane = (width + 31) / 32;
    uint kv_head = head / (params.query_heads / params.kv_heads);
    ulong row_elements = ulong(params.kv_heads) * width;
    device const float *q = query + (ulong(row) * params.query_heads + head) * width;
    device const uint *row_mask = mask + ulong(row) * params.mask_stride;
    float q_lane[MASKED_MOST_WIDTH / 32];
    float accumulated[MASKED_MOST_WIDTH / 32];
    for (uint e = 0; e < MASKED_MOST_WIDTH / 32; ++e) {
        uint column = lane + 32 * e;
        q_lane[e] = (e < per_lane && column < width) ? q[column] : 0.0f;
        accumulated[e] = 0.0f;
    }
    float maximum = -INFINITY;
    float denominator = 0.0f;
    uint attended = r.position / QSA_BLOCK + 1;
    for (uint block = simd_group; block < attended; block += MASKED_SIMD_GROUPS) {
        if (((row_mask[block / 32] >> (block % 32)) & 1u) == 0u) {
            continue;
        }
        uint end = min(block * QSA_BLOCK + QSA_BLOCK, r.position + 1);
        for (uint position = block * QSA_BLOCK; position < end; ++position) {
            ulong at = (ulong(table[r.table + position / STREAM_POOL_POSITIONS]) * STREAM_POOL_POSITIONS
                        + position % STREAM_POOL_POSITIONS) * row_elements + ulong(kv_head) * width;
            float dot = 0.0f;
            for (uint e = 0; e < per_lane; ++e) {
                uint column = lane + 32 * e;
                if (column < width) {
                    float term = q_lane[e] * float(keys[at + column]);
                    dot += term;
                }
            }
            float score = simd_sum(dot) * params.scale;
            float next_maximum = max(maximum, score);
            float rescale = exp(maximum - next_maximum);
            float weight = exp(score - next_maximum);
            denominator = denominator * rescale + weight;
            for (uint e = 0; e < per_lane; ++e) {
                uint column = lane + 32 * e;
                float value = column < width ? float(values[at + column]) : 0.0f;
                float kept = accumulated[e] * rescale;
                float term = weight * value;
                accumulated[e] = kept + term;
            }
            maximum = next_maximum;
        }
    }
    for (uint e = 0; e < per_lane; ++e) {
        uint column = lane + 32 * e;
        if (column < width) {
            partial_sums[simd_group * MASKED_MOST_WIDTH + column] = accumulated[e];
        }
    }
    if (lane == 0) {
        partial_maxima[simd_group] = maximum;
        partial_denominators[simd_group] = denominator;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group != 0) {
        return;
    }
    float overall = -INFINITY;
    for (uint s = 0; s < MASKED_SIMD_GROUPS; ++s) {
        overall = max(overall, partial_maxima[s]);
    }
    float factors[MASKED_SIMD_GROUPS];
    float total = 0.0f;
    for (uint s = 0; s < MASKED_SIMD_GROUPS; ++s) {
        // a SIMD group that saw no position has maximum -inf, and exp(-inf) is zero
        factors[s] = exp(partial_maxima[s] - overall);
        float term = partial_denominators[s] * factors[s];
        total += term;
    }
    device float *destination = output + (ulong(row) * params.query_heads + head) * width;
    for (uint e = 0; e < per_lane; ++e) {
        uint column = lane + 32 * e;
        if (column < width) {
            float sum = 0.0f;
            for (uint s = 0; s < MASKED_SIMD_GROUPS; ++s) {
                float term = partial_sums[s * MASKED_MOST_WIDTH + column] * factors[s];
                sum += term;
            }
            destination[column] = sum / total;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The n-gram layer (the oracle's `Ple::mix`, after the host's gather: `embedded` is the staged side rows decoded to
// `f32`, and the key `W_k e` and value `W_v e` are the kernel set's products):
//   K_b = norm_k(k_b), Q_b = norm_q(R_b)            grouped zero-centred norms over `hidden`, the gains landed `1 + w`
//   g_b = (K_b . Q_b) / sqrt(hidden);  g_b = sqrt(max(|g_b|, 1e-6)) * sign(g_b)
//   u_b = sigmoid(g_b) * v;  n_b = norm_c(u_b)
//   R += u + silu(sum_tap conv[c][tap] * n[p - (taps - 1 - tap) * dilation][c])     zero before the sequence
// `stream_ngram_gate_f32` (a branch of a row a threadgroup of 256, each sum `stream_block_total`'s) writes `u` and `n`;
// `stream_ngram_conv_f32` (a thread a value) adds to the stream, the earlier rows' `n` from the pass where they are its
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

kernel void stream_ngram_gate_f32(device const float *stream [[buffer(0)]],
                                  device const float *keys [[buffer(1)]],
                                  device const float *values [[buffer(2)]],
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
    device const float *x = stream + at;
    device const float *k = keys + ulong(row) * params.key_stride + gain_at;
    device const float *v = values + ulong(row) * params.value_stride;
    float partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        partial += k[i] * k[i];
    }
    float key_inverse = 1.0f / sqrt(stream_block_total(partial, sums, lane, simd_group) / float(hidden)
                                    + params.epsilon);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        partial += x[i] * x[i];
    }
    float query_inverse = 1.0f / sqrt(stream_block_total(partial, sums, lane, simd_group) / float(hidden)
                                      + params.epsilon);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        float key = (k[i] * key_inverse) * key_gain[gain_at + i];
        float query = (x[i] * query_inverse) * query_gain[gain_at + i];
        partial += key * query;
    }
    float gate = stream_block_total(partial, sums, lane, simd_group) / params.root;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    gate = sqrt(max(fabs(gate), NGRAM_GATE_FLOOR)) * sign(gate);
    float scale = stream_sigmoid(gate);
    partial = 0.0f;
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        float u = scale * v[i];
        partial += u * u;
    }
    float conv_inverse = 1.0f / sqrt(stream_block_total(partial, sums, lane, simd_group) / float(hidden)
                                     + params.epsilon);
    for (uint i = tid; i < hidden; i += STREAM_NORM_THREADS) {
        float u = scale * v[i];
        gated[at + i] = u;
        normed[at + i] = (u * conv_inverse) * conv_gain[gain_at + i];
    }
}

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

kernel void stream_ngram_conv_f32(device const float *normed [[buffer(0)]],
                                  device const float *gated [[buffer(1)]],
                                  device const float *history [[buffer(2)]],
                                  device const float *conv [[buffer(3)]],
                                  device const uint *rows [[buffer(4)]],
                                  device float *stream [[buffer(5)]],
                                  constant NgramConvParams &params [[buffer(6)]],
                                  uint index [[thread_position_in_grid]]) {
    #pragma clang fp contract(off)
    if (index >= params.rows * params.width) {
        return;
    }
    uint row = index / params.width;
    uint c = index % params.width;
    StreamRow r = stream_row(rows, row);
    uint seat_first = r.position - (row - r.first_row);
    float sum = 0.0f;
    for (uint tap = 0; tap < params.taps; ++tap) {
        uint back = (params.taps - 1 - tap) * params.dilation;
        float value = 0.0f;
        if (back <= r.position) {
            uint q = r.position - back;
            value = q >= seat_first
                ? normed[ulong(r.first_row + (q - seat_first)) * params.width + c]
                : history[ulong(r.record) * params.history_stride + ulong(q % params.history_rows) * params.width + c];
        }
        float term = conv[ulong(c) * params.taps + tap] * value;
        sum += term;
    }
    float activated = sum * stream_sigmoid(sum);
    float added = gated[index] + activated;
    stream[index] = stream[index] + added;
}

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
