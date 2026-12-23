// =============================================================================
// File: nano_units.metal
// Description: NemoChonk Nano's prompt products on the matrix units: FP16 input rows times the codes a file stores, read
//              where they lie, for the matrices of a block and for the listed jobs of its experts.
// Example: compiled behind nano_math.metal by NanoUnits::compile in nano/units.rs.
// =============================================================================
#include <metal_tensor>
#include <metal_packed_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// The definition (nano/units.rs states it for the host): a matrix unit adds the 32 products of a block, each exact in
// FP32, into a sum of its own, and the answer takes that sum times the block's scale in one fma, blocks ascending.

// Whether an answer is an activation: clipped, squared and FP16, for the product behind it.
constant uint nano_answer [[function_constant(0)]];
constant bool nano_square = nano_answer != 0;

// Field for field the words NanoUnits lays out.
struct NanoUnit {
    uint width;
    uint rows;
    uint first;
    uint count;
};

// A run of an expert's jobs, whose input rows lie behind one another.
struct NanoTile {
    uint expert;
    uint first;
    uint count;
};

// The clipped squared activation, 16 tanh(sum / 16) squared: an odd series below one half, elsewhere one minus a
// quotient of the exponential.
inline float nano_clip(float sum) {
    if (sum <= 0.0f) return 0.0f;
    const float t = sum * (1.0f / 16.0f);
    float a;
    if (t < 0.5f) {
        const float s = t * t;
        float p = -8.86323552e-3f;
        p = fma(p, s, 2.18694885e-2f);
        p = fma(p, s, -5.39682540e-2f);
        p = fma(p, s, 1.33333333e-1f);
        p = fma(p, s, -3.33333333e-1f);
        a = fma(p * s, t, t);
    } else {
        a = 1.0f - 2.0f / (nano_exp(2.0f * min(t, 16.0f)) + 1.0f);
        // a sum that is no number stays none
        a = isnan(t) ? t : a;
    }
    a *= 16.0f;
    return a * a;
}

// The stored codes, their block's bytes and its scale.
struct NanoQ8 {
    using code = int8_t;
    static constant constexpr uint bytes = 34;
    static constant constexpr uint at = 2;
    static constant constexpr uint codes_a_byte = 1;
    static float scale(device const uchar *block) { return float(*(device const half *)block); }
};

struct NanoFp4 {
    using code = metal_fp4_e2m1_format;
    static constant constexpr uint bytes = 17;
    static constant constexpr uint at = 1;
    static constant constexpr uint codes_a_byte = 2;
    static float scale(device const uchar *block) {
        const uint e = block[0];
        return as_type<float>(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
    }
};

// BM input rows by BN matrix rows, G SIMD groups together. The scales of a block are staged for its rows.
template <typename W, uint BM, uint BN, uint G>
inline void nano_unit(device const uchar *base,
                      device const half *x,
                      uint width,
                      uint tid,
                      threadgroup float (&scales)[BN],
                      thread float (&acc)[BM * BN / (G * 32)],
                      thread ushort (&token)[BM * BN / (G * 32)],
                      thread ushort (&row)[BM * BN / (G * 32)]) {
    constexpr uint THREADS = G * 32;
    constexpr uint OWN = BM * BN / THREADS;
    constexpr auto shape = matmul2d_descriptor(BM, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroups<G>> unit;
    using Codes = tensor<device typename W::code, dextents<int32_t, 2>, tensor_inline>;
    using Handle = typename Codes::data_handle_type;
    const uint stride = width / 32 * W::bytes;
    const auto extent = dextents<int32_t, 2>(32, int(BN));
    const auto steps = array<int32_t, 2>{1, int(stride * W::codes_a_byte)};
    tensor<device half, dextents<int32_t, 2>, tensor_inline> inputs(
        (device half *)x, dextents<int32_t, 2>(int(width), int(BM)), array<int32_t, 2>{1, int(width)});
    Codes first((Handle)(base + W::at), extent, steps);
    auto head = inputs.slice(0, 0);
    auto sums = unit.template get_destination_cooperative_tensor<decltype(head), decltype(first), float>();
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        const auto at = sums.get_multidimensional_index(e);
        acc[e] = 0.0f;
        row[e] = ushort(at[0]);
        token[e] = ushort(at[1]);
    }
    for (uint b = 0; b < width / 32; ++b) {
        for (uint i = tid; i < BN; i += THREADS) scales[i] = W::scale(base + i * stride + b * W::bytes);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        Codes codes((Handle)(base + b * W::bytes + W::at), extent, steps);
        auto block = inputs.slice(32 * b, 0);
        unit.run(block, codes, sums);
        NANO_EVERY for (uint e = 0; e < OWN; ++e) acc[e] = fma(sums[e], scales[row[e]], acc[e]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Consecutive input rows from `first` on, `count` of them answered.
template <typename W, uint BM, uint BN, uint G>
kernel void nano_unit_rows(device const uchar *matrix [[buffer(0)]],
                           device const half *x [[buffer(1)]],
                           device uchar *y [[buffer(2)]],
                           constant NanoUnit &args [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint OWN = BM * BN / (G * 32);
    threadgroup float scales[BN];
    float acc[OWN];
    ushort token[OWN], row[OWN];
    const uint t0 = args.first + group.y * BM;
    const uint r0 = group.x * BN;
    device const uchar *base = matrix + r0 * (args.width / 32 * W::bytes);
    nano_unit<W, BM, BN, G>(base, x + t0 * args.width, args.width, tid, scales, acc, token, row);
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        const uint t = t0 + token[e];
        if (t >= args.first + args.count) continue;
        const uint at = t * args.rows + r0 + row[e];
        if (nano_square) {
            ((device half *)y)[at] = half(nano_clip(acc[e]));
        } else {
            ((device float *)y)[at] = acc[e];
        }
    }
}

// Listed tiles of jobs, a job's answer behind the one before it. An activation lies as the down projection reads it.
template <typename W, uint BM, uint BN, uint G>
kernel void nano_unit_jobs(device const uchar *matrices [[buffer(0)]],
                           device const half *x [[buffer(1)]],
                           device uchar *y [[buffer(2)]],
                           constant NanoUnit &args [[buffer(3)]],
                           device const NanoTile *tiles [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint OWN = BM * BN / (G * 32);
    threadgroup float scales[BN];
    float acc[OWN];
    ushort token[OWN], row[OWN];
    const NanoTile tile = tiles[args.first + group.y];
    const uint r0 = group.x * BN;
    device const uchar *base = matrices + (ulong(tile.expert) * args.rows + r0) * (args.width / 32 * W::bytes);
    nano_unit<W, BM, BN, G>(base, x + tile.first * args.width, args.width, tid, scales, acc, token, row);
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        if (token[e] >= tile.count) continue;
        const uint at = (tile.first + token[e]) * args.rows;
        const uint r = r0 + row[e];
        if (nano_square) {
            ((device half *)y)[at + nano_nibble(r)] = half(nano_clip(acc[e]));
        } else {
            ((device float *)y)[at + r] = acc[e];
        }
    }
}

#define NANO_ROWS(W, code, bm, bn, g)                                                                               \
    template [[host_name("nano_unit_rows_" #code "_" #bm)]] kernel void nano_unit_rows<W, bm, bn, g>(               \
        device const uchar *, device const half *, device uchar *, constant NanoUnit &, uint2, uint);
#define NANO_JOBS(W, code, bm, bn, g)                                                                               \
    template [[host_name("nano_unit_jobs_" #code "_" #bm)]] kernel void nano_unit_jobs<W, bm, bn, g>(               \
        device const uchar *, device const half *, device uchar *, constant NanoUnit &, device const NanoTile *,    \
        uint2, uint);

NANO_ROWS(NanoQ8, 8, 64, 64, 4)
NANO_ROWS(NanoQ8, 8, 16, 64, 2)
NANO_JOBS(NanoFp4, 39, 32, 64, 2)
NANO_JOBS(NanoFp4, 39, 16, 64, 2)
