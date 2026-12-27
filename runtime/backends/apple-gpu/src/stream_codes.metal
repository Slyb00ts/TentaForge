// =============================================================================
// File: stream_codes.metal
// Description: The Stream program's expert products over the codes on the matrix units: one order for every pass that is neither a prompt chunk nor a lone decode row, of one row or of several.
// Example: compiled after kernels.metal, matrix_operation.metal and stream.metal where the matrix units take operands laid out by hand
// =============================================================================

// ---------------------------------------------------------------------------------------------
// **The expert products over the codes** (ADR-0050 amendment of 2026-12-27). A tile of CODES_SPLIT SIMD groups answers up to
// EXPERT_TOKENS positions of one expert by 16 activated columns, the gate and the up product of the same columns the two
// halves of one 16 x 32 x 16 operation, or by 32 rows of the down product. An operation multiplies the activations in half by
// `1024 + code`, a value half holds exactly, so no weight is rounded: a scale group's sum `q` enters the `f32` accumulator as
// `fma(scale, q, fma(bias - 1024 scale, xs, acc))`, `xs` the position's activations summed over the group. SIMD group `g` of a
// tile walks the 128-wide steps `g, g + CODES_SPLIT, ..`, and the partial sums meet in the order of `g`.
//
// A position's words are a function of its own row and its expert alone: the operation, the split and the order are the same
// in every launch below, whatever a tile's other positions hold and however many rows the pass has. The activated rows are
// half (their 64th), the down product's outputs `f32`.
// (That a tile reads the codes where they lie, unstaged, and that gate and up share one operation are Splash's ideas.)
//
// - `stream_codes_gate_up_affine`, `stream_codes_down_affine` (threadgroup (item, tile)): several rows' work items;
// - `stream_codes_route_gate_up_one_row_affine`, `stream_codes_down_combine_one_row_affine`: a pass of one row's routed block
//   with the route and the combine, as `stream_route_gate_up_one_row_affine` and `stream_down_combine_one_row_affine` place
//   them.
// (A lone decode row keeps the `qmv` order, `stream_lone_route_gate_up_affine`: an operation always multiplies 16 rows.)
// ---------------------------------------------------------------------------------------------
constant uint CODES_SPLIT = 2;
// An activated value is stored in half as its 64th, so half holds it up to 4.1 million (a value past half's own 65,504 is
// seen at large activations) and down to an absolute error of 2e-6; the down product's sums are multiplied back. Both are
// exact in `f32`. The input row needs none: it comes from a norm, no value past the root of its width times the gain.
constant float CODES_ACTIVATED_SCALE = 64.0f;
// The activated columns a threadgroup of the one-row routes answers (ROUTE_THREADS threads, a tile CODES_SPLIT groups).
constant uint CODES_ROUTED_COLUMNS = ROUTE_THREADS / (32 * CODES_SPLIT) * 16;

// The rows a tile's positions read: a slot's row of the pass's input, one row alone, or the activated rows from `first`.
struct CodesSlots {
    device const float *input;
    device const uint *order;
    uint top_k;
    uint columns;
    inline ulong row(uint position) const thread {
        return ulong(order[position] / top_k) * columns;
    }
    inline half4 four(ulong at) const thread {
        return half4(*(device const float4 *)(input + at));
    }
};
struct CodesRow {
    device const float *input;
    inline ulong row(uint) const thread {
        return 0;
    }
    inline half4 four(ulong at) const thread {
        return half4(*(device const float4 *)(input + at));
    }
};
struct CodesActivated {
    device const half *activated;
    uint columns;
    inline ulong row(uint position) const thread {
        return ulong(position) * columns;
    }
    inline half4 four(ulong at) const thread {
        return *(device const half4 *)(activated + at);
    }
};

// Where a lane's elements of the operation lie (`naxe_mma`): row `m` of each half and column `n` of the run of 16.
struct CodesLane {
    uint m;
    uint n;
};
inline CodesLane codes_lane(uint lane) {
    return CodesLane{(lane >> 2 & 4) | ((lane >> 1) & 3), ((lane >> 2 & 2) | (lane & 1)) * 4};
}

// Four codes of a run of eight as `1024 + code` in half: the code is the value's low mantissa bits.
template <uint BITS>
inline half4 codes_values(device const uchar *run, uint first) {
    if (BITS == 4) {
        const ushort word = ushort(*(device const uint *)run >> (4 * first));
        return as_type<half4>(((ushort4(word) >> ushort4(0, 4, 8, 12)) & ushort4(15)) | ushort4(0x6400));
    }
    const ulong packed = affine_chunk<BITS>(run);
    return as_type<half4>(ushort4(ushort(affine_code<BITS>(packed, first)), ushort(affine_code<BITS>(packed, first + 1)),
                                  ushort(affine_code<BITS>(packed, first + 2)), ushort(affine_code<BITS>(packed, first + 3))) |
                          ushort4(0x6400));
}

// SIMD group `split`'s partial sums of a tile: `acc[f][h]` the lane's position `m + 8 h` at the columns `n .. n + 3` of the
// 16 rows from `first_row` of `planes[f]`.
template <uint BITS, uint GROUP, typename Rows>
inline void codes_partial(thread float4 (&acc)[2][2], uint split, device const uchar *plane0, device const uchar *plane1,
                          uint first_row0, uint first_row1, thread const Rows &rows, uint first, uint count,
                          constant ExpertParams &params, uint lane) {
    #pragma clang fp contract(off)
    const CodesLane at = codes_lane(lane);
    const uint steps = params.steps;
    const uint header_bytes = affine_header_bytes(GROUP, params.header);
    const uint step_bytes = header_bytes + 16 * BITS;
    const ulong stride = ulong(step_bytes) << params.shift;
    constexpr uint OPS = GROUP / 16;
    ulong x[2];
    device const uchar *own[4];
    device const uchar *pairs[2];
    _Pragma("unroll") for (uint h = 0; h < 2; ++h) {
        x[h] = rows.row(first + min(at.m + 8 * h, count - 1)) + ulong(at.n);
        device const uchar *plane = (h == 0 ? plane0 : plane1) + stride * split;
        const uint row = h == 0 ? first_row0 : first_row1;
        own[2 * h] = plane + block_offset(row + at.m, 0, steps, step_bytes, params.shift) + header_bytes + (at.n & 8) * BITS;
        own[2 * h + 1] = own[2 * h] + 8 * step_bytes;
        pairs[h] = plane + block_offset(row + at.n, 0, steps, step_bytes, params.shift);
        acc[h][0] = float4(0.0f);
        acc[h][1] = float4(0.0f);
    }
    constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    // A scale group's sums stay in the operation's own registers until the group's last step: copied in and out at every step
    // (`naxe_mma`) they cost 4 % of a check of eight rows. The inner loop counts from zero: from `g * OPS` it is not unrolled.
    matmul2d<shape, execution_simdgroup> op;
    for (uint b = split; b < steps; b += CODES_SPLIT) {
        _Pragma("unroll") for (uint g = 0; g < 8 / OPS; ++g) {
            auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();
            auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();
            auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
            _Pragma("unroll") for (uint e = 0; e < 16; ++e) {
                ct_c[e] = 0.0f;
            }
            float2 xs = float2(0.0f);
            _Pragma("unroll") for (uint o = 0; o < OPS; ++o) {
                const uint i = g * OPS + o;
                _Pragma("unroll") for (uint h = 0; h < 2; ++h) {
                    const half4 v = rows.four(x[h] + ulong(b * 128 + 16 * i));
                    const half4 l = codes_values<BITS>(own[h] + i * BITS, at.n % 8);
                    const half4 r = codes_values<BITS>(own[2 + h] + i * BITS, at.n % 8);
                    const float4 wide = float4(v);
                    xs[h] += (wide.x + wide.y) + (wide.z + wide.w);
                    _Pragma("unroll") for (uint j = 0; j < 4; ++j) {
                        ct_a[4 * h + j] = v[j];
                        ct_b[4 * h + j] = l[j];
                        ct_b[8 + 4 * h + j] = r[j];
                    }
                }
                op.run(ct_a, ct_b, ct_c);
            }
            // the four lanes of a position hold its sum's four parts
            float2 sums = xs + simd_shuffle_xor(xs, ushort(1));
            sums += simd_shuffle_xor(sums, ushort(8));
            _Pragma("unroll") for (uint f = 0; f < 2; ++f) {
                float4 scale;
                float4 bias;
                _Pragma("unroll") for (uint j = 0; j < 4; ++j) {
                    const float2 pair = affine_pair(pairs[f] + j * step_bytes, g, params.header);
                    scale[j] = pair.x;
                    bias[j] = pair.y;
                }
                const float4 off = fma(float4(-1024.0f), scale, bias);
                _Pragma("unroll") for (uint h = 0; h < 2; ++h) {
                    const uint c = 8 * f + 4 * h;
                    acc[f][h] = fma(scale, float4(ct_c[c], ct_c[c + 1], ct_c[c + 2], ct_c[c + 3]), fma(off, float4(sums[h]), acc[f][h]));
                }
            }
        }
        _Pragma("unroll") for (uint h = 0; h < 4; ++h) {
            own[h] += stride * CODES_SPLIT;
        }
        pairs[0] += stride * CODES_SPLIT;
        pairs[1] += stride * CODES_SPLIT;
    }
}

// The tiles' partial sums met in the order of their SIMD groups, in each tile's first group: `partial` holds the tile's.
// Every thread of the threadgroup calls it.
inline void codes_meet(thread float4 (&acc)[2][2], threadgroup float4 (*partial)[32][2][2], uint split, uint lane) {
    #pragma clang fp contract(off)
    _Pragma("unroll") for (uint e = 0; e < 4; ++e) {
        partial[split][lane][e / 2][e % 2] = acc[e / 2][e % 2];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (split == 0) {
        _Pragma("unroll") for (uint g = 1; g < CODES_SPLIT; ++g) {
            _Pragma("unroll") for (uint e = 0; e < 4; ++e) {
                acc[e / 2][e % 2] += partial[g][lane][e / 2][e % 2];
            }
        }
    }
}

// A tile's activated values, `(g * sigmoid(g)) * u`, their 64th rounded to half once.
inline void codes_activate(thread const float4 (&acc)[2][2], device half *activated, uint first, uint count, uint column,
                           uint width, uint lane) {
    #pragma clang fp contract(off)
    const CodesLane at = codes_lane(lane);
    _Pragma("unroll") for (uint h = 0; h < 2; ++h) {
        const uint position = at.m + 8 * h;
        if (position < count) {
            const float4 g = acc[0][h];
            *(device half4 *)(activated + ulong(first + position) * width + column + at.n) =
                half4(((g * (1.0f / (1.0f + exp(-g)))) * acc[1][h]) * (1.0f / CODES_ACTIVATED_SCALE));
        }
    }
}

template <uint BITS, uint GROUP>
kernel void stream_codes_gate_up_affine_t(device const uchar *gate_planes [[buffer(0)]],
                                          device const uchar *up_planes [[buffer(1)]],
                                          device const float *input [[buffer(2)]],
                                          device const uint *order [[buffer(3)]],
                                          device const uint *work [[buffer(4)]],
                                          device const uint *items [[buffer(5)]],
                                          device half *activated [[buffer(6)]],
                                          constant ExpertParams &params [[buffer(7)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint simd_group [[simdgroup_index_in_threadgroup]],
                                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 partial[CODES_SPLIT][32][2][2];
    if (group.x >= items[0]) {
        return;
    }
    const ulong expert = ulong(work[3 * group.x]);
    const uint first = work[3 * group.x + 1];
    const uint count = work[3 * group.x + 2];
    const uint column = group.y * 16;
    const CodesSlots rows{input, order, params.top_k, params.columns};
    float4 acc[2][2];
    codes_partial<BITS, GROUP>(acc, simd_group, gate_planes + expert * params.plane_bytes,
                               up_planes + expert * params.second_plane_bytes, column, column, rows, first, count, params,
                               lane);
    codes_meet(acc, partial, simd_group, lane);
    if (simd_group == 0) {
        codes_activate(acc, activated, first, count, column, params.rows, lane);
    }
}

template <uint BITS, uint GROUP>
kernel void stream_codes_down_affine_t(device const uchar *planes [[buffer(0)]],
                                       device const half *activated [[buffer(1)]],
                                       device const uint *work [[buffer(2)]],
                                       device const uint *items [[buffer(3)]],
                                       device float *outputs [[buffer(4)]],
                                       constant ExpertParams &params [[buffer(5)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 partial[CODES_SPLIT][32][2][2];
    if (group.x >= items[0]) {
        return;
    }
    device const uchar *plane = planes + ulong(work[3 * group.x]) * params.plane_bytes;
    const uint first = work[3 * group.x + 1];
    const uint count = work[3 * group.x + 2];
    const uint row = group.y * 32;
    const CodesActivated rows{activated, params.columns};
    float4 acc[2][2];
    codes_partial<BITS, GROUP>(acc, simd_group, plane, plane, row, row + 16, rows, first, count, params, lane);
    codes_meet(acc, partial, simd_group, lane);
    if (simd_group == 0) {
        const CodesLane at = codes_lane(lane);
        _Pragma("unroll") for (uint h = 0; h < 2; ++h) {
            const uint position = at.m + 8 * h;
            if (position < count) {
                device float *own = outputs + ulong(first + position) * params.rows + row + at.n;
                *(device float4 *)own = acc[0][h] * CODES_ACTIVATED_SCALE;
                *(device float4 *)(own + 16) = acc[1][h] * CODES_ACTIVATED_SCALE;
            }
        }
    }
}

// A rank's threadgroup of a one-row route (ROUTE_THREADS threads): the route from the logits, its words written by the
// threadgroup (0, 0), then the CODES_ROUTED_COLUMNS activated columns from `column` of rank `rank`'s expert.
template <uint BITS, uint GROUP>
inline void codes_routed_row(device const float *row_logits, device const uchar *gate_planes, device const uchar *up_planes,
                             device const float *input, device uint *ids, device float *weights, device float *gates,
                             device uint *order, device uint *slot_of, device uint *offsets, device uint *work,
                             device uint *items, device half *activated, constant RouteParams &route,
                             constant ExpertParams &params, uint rank, uint column, uint tid, uint lane, uint simd_group,
                             threadgroup float *logits, threadgroup float *chances, threadgroup uint *picked,
                             threadgroup float *sums, threadgroup float *most, threadgroup uint *winners,
                             threadgroup float4 (*partial)[32][2][2]) {
    const uint experts = route.experts;
    const uint k = stream_route_k(route);
    stream_route_chances(row_logits, route, 0, tid, lane, simd_group, logits, chances, sums, most);
    stream_route_top_k(chances, experts, k, tid, lane, simd_group, winners, picked);
    if (rank == 0 && column == 0) {
        stream_route_answer(ids, weights, gates, route, 0, tid, logits, chances, picked);
        for (uint e = tid; e <= experts; e += ROUTE_THREADS) {
            uint below = 0;
            for (uint r = 0; r < k; ++r) {
                below += picked[r] < e ? 1u : 0u;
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
    if (rank >= k) {
        return;
    }
    const ulong expert = ulong(picked[rank]);
    const uint tile = simd_group / CODES_SPLIT;
    const uint split = simd_group % CODES_SPLIT;
    const uint own = column + 16 * tile;
    const CodesRow rows{input};
    float4 acc[2][2];
    codes_partial<BITS, GROUP>(acc, split, gate_planes + expert * params.plane_bytes,
                               up_planes + expert * params.second_plane_bytes, own, own, rows, 0, 1, params, lane);
    codes_meet(acc, partial + CODES_SPLIT * tile, split, lane);
    if (split == 0) {
        codes_activate(acc, activated, rank, 1, own, params.rows, lane);
    }
}

#define CODES_ROUTE_ROOM                                                                                               \
    threadgroup float logits[ROUTE_MOST_EXPERTS + 1];                                                                  \
    threadgroup float chances[ROUTE_MOST_EXPERTS];                                                                     \
    threadgroup uint picked[ROUTE_MOST_TOP_K];                                                                         \
    threadgroup float sums[ROUTE_THREADS / 32];                                                                        \
    threadgroup float most[ROUTE_THREADS / 32];                                                                        \
    threadgroup uint winners[ROUTE_MOST_TOP_K];                                                                        \
    threadgroup float4 partial[ROUTE_THREADS / 32][32][2][2];

template <uint BITS, uint GROUP>
kernel void stream_codes_route_gate_up_one_row_affine_t(device const float *row_logits [[buffer(0)]],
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
                                                        device half *activated [[buffer(12)]],
                                                        constant RouteParams &route [[buffer(13)]],
                                                        constant ExpertParams &params [[buffer(14)]],
                                                        uint2 group [[threadgroup_position_in_grid]],
                                                        uint tid [[thread_index_in_threadgroup]],
                                                        uint lane [[thread_index_in_simdgroup]],
                                                        uint simd_group [[simdgroup_index_in_threadgroup]]) {
    CODES_ROUTE_ROOM
    codes_routed_row<BITS, GROUP>(row_logits, gate_planes, up_planes, input, ids, weights, gates, order, slot_of, offsets, work,
                                  items, activated, route, params, group.x, group.y * CODES_ROUTED_COLUMNS, tid, lane,
                                  simd_group, logits, chances, picked, sums, most, winners, partial);
}

// SIMD group `simd_group`'s share of the ranks' down rows `first .. first + 31` of a pass of one row: `part[r][s][row]` rank
// `r`'s partial sum of split `s`, each lane that holds position 0 writing its eight rows.
template <uint BITS, uint GROUP>
inline void codes_down_row(device const uchar *planes, device const half *activated, device const uint *ids,
                           constant ExpertParams &params, uint first, uint simd_group, uint lane,
                           threadgroup float (*part)[CODES_SPLIT][32]) {
    const uint rank = simd_group / CODES_SPLIT;
    const uint split = simd_group % CODES_SPLIT;
    device const uchar *plane = planes + ulong(ids[rank]) * params.plane_bytes;
    const CodesActivated rows{activated, params.columns};
    float4 acc[2][2];
    codes_partial<BITS, GROUP>(acc, split, plane, plane, first, first + 16, rows, rank, 1, params, lane);
    const CodesLane at = codes_lane(lane);
    if (at.m == 0) {
        _Pragma("unroll") for (uint j = 0; j < 4; ++j) {
            part[rank][split][at.n + j] = acc[0][0][j] * CODES_ACTIVATED_SCALE;
            part[rank][split][16 + at.n + j] = acc[1][0][j] * CODES_ACTIVATED_SCALE;
        }
    }
}

// The ranks' weighted sum of one output row, as `stream_combine_f32` adds it.
inline float codes_combined(threadgroup const float (*part)[CODES_SPLIT][32], device const float *weights, uint k, uint row) {
    #pragma clang fp contract(off)
    float sum = 0.0f;
    for (uint rank = 0; rank < k; ++rank) {
        float total = part[rank][0][row];
        _Pragma("unroll") for (uint s = 1; s < CODES_SPLIT; ++s) {
            total += part[rank][s][row];
        }
        const float term = weights[rank] * total;
        sum += term;
    }
    return sum;
}

template <uint BITS, uint GROUP>
kernel void stream_codes_down_combine_one_row_affine_t(device const uchar *planes [[buffer(0)]],
                                                       device const half *activated [[buffer(1)]],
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
    threadgroup float part[ROUTE_MOST_TOP_K][CODES_SPLIT][32];
    const uint k = min(params.top_k, ROUTE_MOST_TOP_K);
    const uint first = tile * 32;
    if (simd_group < k * CODES_SPLIT) {
        codes_down_row<BITS, GROUP>(planes, activated, ids, params, first, simd_group, lane, part);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        const float shared_term = gates[0] * shared[first + lane];
        combined[first + lane] = codes_combined(part, weights, k, lane) + shared_term;
    }
}

#define STREAM_CODES_INSTANCE(BITS_, GROUP_)                                                                           \
    template [[host_name("stream_codes_gate_up_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                            \
    stream_codes_gate_up_affine_t<BITS_, GROUP_>(                                                                      \
        device const uchar *gate_planes [[buffer(0)]], device const uchar *up_planes [[buffer(1)]],                    \
        device const float *input [[buffer(2)]], device const uint *order [[buffer(3)]],                               \
        device const uint *work [[buffer(4)]], device const uint *items [[buffer(5)]],                                 \
        device half *activated [[buffer(6)]], constant ExpertParams &params [[buffer(7)]],                             \
        uint2 group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],              \
        uint lane [[thread_index_in_simdgroup]]);                                                                      \
    template [[host_name("stream_codes_down_affine_b" #BITS_ "_g" #GROUP_)]] kernel void                               \
    stream_codes_down_affine_t<BITS_, GROUP_>(                                                                         \
        device const uchar *planes [[buffer(0)]], device const half *activated [[buffer(1)]],                          \
        device const uint *work [[buffer(2)]], device const uint *items [[buffer(3)]],                                 \
        device float *outputs [[buffer(4)]], constant ExpertParams &params [[buffer(5)]],                              \
        uint2 group [[threadgroup_position_in_grid]], uint simd_group [[simdgroup_index_in_threadgroup]],              \
        uint lane [[thread_index_in_simdgroup]]);                                                                      \
    template [[host_name("stream_codes_route_gate_up_one_row_affine_b" #BITS_ "_g" #GROUP_)]] kernel void              \
    stream_codes_route_gate_up_one_row_affine_t<BITS_, GROUP_>(                                                        \
        device const float *row_logits [[buffer(0)]], device const uchar *gate_planes [[buffer(1)]],                   \
        device const uchar *up_planes [[buffer(2)]], device const float *input [[buffer(3)]],                          \
        device uint *ids [[buffer(4)]], device float *weights [[buffer(5)]], device float *gates [[buffer(6)]],        \
        device uint *order [[buffer(7)]], device uint *slot_of [[buffer(8)]], device uint *offsets [[buffer(9)]],      \
        device uint *work [[buffer(10)]], device uint *items [[buffer(11)]], device half *activated [[buffer(12)]],    \
        constant RouteParams &route [[buffer(13)]], constant ExpertParams &params [[buffer(14)]],                      \
        uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],                       \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);                  \
    template [[host_name("stream_codes_down_combine_one_row_affine_b" #BITS_ "_g" #GROUP_)]] kernel void               \
    stream_codes_down_combine_one_row_affine_t<BITS_, GROUP_>(                                                         \
        device const uchar *planes [[buffer(0)]], device const half *activated [[buffer(1)]],                          \
        device const uint *ids [[buffer(2)]], device const float *weights [[buffer(3)]],                               \
        device const float *shared [[buffer(4)]], device const float *gates [[buffer(5)]],                             \
        device float *combined [[buffer(6)]], constant ExpertParams &params [[buffer(7)]],                             \
        uint tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],                           \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
#define STREAM_CODES_WIDTH(bits)                                                                                       \
    STREAM_CODES_INSTANCE(bits, 32)                                                                                    \
    STREAM_CODES_INSTANCE(bits, 64)                                                                                    \
    STREAM_CODES_INSTANCE(bits, 128)
STREAM_CODES_WIDTH(2)
STREAM_CODES_WIDTH(3)
STREAM_CODES_WIDTH(4)
STREAM_CODES_WIDTH(5)
STREAM_CODES_WIDTH(6)
STREAM_CODES_WIDTH(8)
