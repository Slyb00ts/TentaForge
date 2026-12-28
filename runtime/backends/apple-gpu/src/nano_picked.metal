// =============================================================================
// File: nano_picked.metal
// Description: A prompt's sparse blocks on the matrix units: the index scores of its rows over the stored positions, and
//              their attention over the positions picked, both over the FP8 codes as the cache holds them.
// Example: compiled behind nano_math.metal and nano_turns.metal by NanoTurns::compile in nano/turns.rs.
// =============================================================================
#include <metal_tensor>
#include <metal_packed_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// A product of an FP16 value and an E4M3 code is exact in FP32, and a matrix unit adds a run of them in its own order
// (run_sum in nano/units.rs). The codes that are no number stay none. nano/turns_device_tests.rs states both kernels for
// the host.

using NanoStored = tensor<device metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
using NanoHeld = tensor<threadgroup metal_fp8_e4m3_format, dextents<int32_t, 2>, tensor_inline>;
using NanoHalves = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>;

// The index scores of eight rows, four heads each, over 128 neighbouring positions of an extent: as nano_score_rows has
// them, a head's dot product one run. The queries lie in FP16, and a tile reads its whole height, past the last row too.
kernel void nano_score_tiles(device const uchar *index [[buffer(0)]],
                             device half *query [[buffer(1)]],
                             device const packed_float4 *gate [[buffer(2)]],
                             device float *scores [[buffer(3)]],
                             constant NanoScore &args [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float dots[32][128];
    const uint row = 8 * group.y;
    constexpr auto shape = matmul2d_descriptor(32, 128, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroups<4>> unit;
    const auto steps = array<int32_t, 2>{1, 128};
    tensor<device half, dextents<int32_t, 2>, tensor_inline> rows(query + 512 * row, dextents<int32_t, 2>(128, 32), steps);
    NanoStored codes((typename NanoStored::data_handle_type)(index + 128 * 128 * group.x), dextents<int32_t, 2>(128, 128), steps);
    auto sums = unit.template get_destination_cooperative_tensor<decltype(rows), NanoStored, float>();
    unit.run(rows, codes, sums);
    NANO_EVERY for (uint e = 0; e < 32; ++e) {
        const auto at = sums.get_multidimensional_index(e);
        dots[at[1]][at[0]] = sums[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NANO_EVERY for (uint r = 0; r < 8; ++r) {
        const uint position = 128 * group.x + tid;
        if (row + r >= args.rows || position >= args.count) continue;
        const float4 weight = float4(gate[row + r]) * 0.044194173824159216f;
        float score = 0.0f;
        NANO_EVERY for (uint h = 0; h < 4; ++h) {
            const float dot = dots[4 * r + h][tid];
            score = fma(isfinite(dot) ? max(dot, 0.0f) : NAN, weight[h], score);
        }
        const bool seen = args.start + position <= args.base + row + r;
        scores[args.next * (row + r) + args.at + position] = seen ? score : -INFINITY;
    }
}

// The sixteen heads of a row over its positions, 32 of them a turn. A head's score is its dot product over 16; its shares,
// rounded to FP16, are taken against the best score so far, and what was gathered before is scaled down as the best grows.
// The answer is FP16, for the product behind it. One room holds a turn's keys and then its values: more memory a group
// lets fewer groups run at once, which cost more than the barrier. A thread looks a position up once for both: a quarter
// of four positions, a load of sixteen codes each.
kernel void nano_attend_rows(device half *query [[buffer(0)]],
                             constant NanoPlaces &extents [[buffer(1)]],
                             device const uint *picked [[buffer(2)]],
                             device half *out [[buffer(3)]],
                             device atomic_uint *status [[buffer(4)]],
                             constant NanoAttend &args [[buffer(5)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint part [[simdgroup_index_in_threadgroup]]) {
    threadgroup uint4 codes[32 * 16];
    threadgroup float scores[16][32];
    threadgroup half shares[16][32];
    threadgroup float factors[16];
    device const uint *list = picked + NANO_LIMIT * row;
    const uint seen = min(args.base + row + 1, NANO_LIMIT);
    constexpr auto asking = matmul2d_descriptor(16, 32, 256, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto adding = matmul2d_descriptor(16, 256, 32, false, false, false, matmul2d_descriptor::mode::multiply);
    matmul2d<asking, execution_simdgroups<4>> ask;
    matmul2d<adding, execution_simdgroups<4>> add;
    const auto steps = array<int32_t, 2>{1, 256};
    tensor<device half, dextents<int32_t, 2>, tensor_inline> asked(query + 4096 * row, dextents<int32_t, 2>(256, 16), steps);
    NanoHeld held((typename NanoHeld::data_handle_type)codes, dextents<int32_t, 2>(256, 32), steps);
    NanoHalves weights((threadgroup half *)shares, dextents<int32_t, 2>(32, 16), array<int32_t, 2>{1, 32});
    auto dots = ask.template get_destination_cooperative_tensor<decltype(asked), NanoHeld, float>();
    auto sums = add.template get_destination_cooperative_tensor<NanoHalves, NanoHeld, float>();
    float acc[32];
    float peak[4];
    float mass[4];
    NANO_EVERY for (uint e = 0; e < 32; ++e) acc[e] = 0.0f;
    NANO_EVERY for (uint h = 0; h < 4; ++h) {
        peak[h] = -INFINITY;
        mass[h] = 0.0f;
    }
    for (uint from = 0; from < seen; from += 32) {
        // a place past the last reads the last, and its share is nothing
        device const uint4 *records[4];
        uint positions[4];
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const uint at = min(from + 8 * i + tid / 16, seen - 1);
            positions[i] = nano_listed ? list[at] : at;
        }
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            device const uchar *extent = extents.at[positions[i] / NANO_LIMIT] + args.plane;
            records[i] = (device const uint4 *)(extent + positions[i] % NANO_LIMIT * NANO_RECORD) + tid % 16;
        }
        // read whole before the first is stored: the reads wait beside one another
        const auto gather = [&](uint side) {
            uint4 read[4];
            NANO_EVERY for (uint i = 0; i < 4; ++i) read[i] = records[i][side];
            NANO_EVERY for (uint i = 0; i < 4; ++i) codes[tid + 128 * i] = read[i];
        };
        gather(0);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ask.run(asked, held, dots);
        // two of the four groups hold the answers of so small a tile
        NANO_EVERY for (uint e = 0; e < 8; ++e) {
            const auto at = dots.get_multidimensional_index(e);
            if (dots.is_valid_element(e)) scores[at[1]][at[0]] = dots[e];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const bool own = from + lane < seen;
        NANO_EVERY for (uint h = 0; h < 4; ++h) {
            const uint head = 4 * part + h;
            const float score = own ? scores[head][lane] * (1.0f / 16.0f) : -INFINITY;
            const float next = max(peak[h], simd_max(score));
            const float shrink = nano_share(peak[h] - next);
            const half share = own ? half(nano_share(score - next)) : 0.0h;
            peak[h] = next;
            shares[head][lane] = share;
            mass[h] = mass[h] * shrink + nano_total(float(share));
            if (lane == 0) factors[head] = shrink;
        }
        gather(16);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        add.run(weights, held, sums);
        NANO_EVERY for (uint e = 0; e < 32; ++e) {
            acc[e] = fma(acc[e], factors[sums.get_multidimensional_index(e)[1]], sums[e]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    NANO_EVERY for (uint h = 0; h < 4; ++h) {
        if (lane == 0) factors[4 * part + h] = mass[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool finite = true;
    NANO_EVERY for (uint e = 0; e < 32; ++e) {
        const auto at = sums.get_multidimensional_index(e);
        const half value = half(acc[e] / factors[at[1]]);
        out[4096 * row + 256 * at[1] + at[0]] = value;
        finite = finite && isfinite(value);
    }
    if (!finite) nano_report(status + row, args.site);
}
