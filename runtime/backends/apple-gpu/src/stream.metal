// =============================================================================
// File: stream.metal
// Description: The Metal Stream program's own kernels for schedule class 5 (profile `qwen4-exp`, Qwen4-35B-A3B;
//              TF-P02-140 phase 3, slice 3): the gated residual (the stream's grouped norm, its write fused into the
//              next read's norm, the low-rank mix's scalars and the mixed read) and the routed block (the router rule
//              with the shared expert's gate, the slot order and work list, the grouped gate/up and down expert
//              products over each expert's own plane, and the combine).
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
