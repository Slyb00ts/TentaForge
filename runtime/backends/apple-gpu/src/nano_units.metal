// =============================================================================
// File: nano_units.metal
// Description: NemoChonk Nano's prompt products on the matrix units: FP16 input rows times the codes a file stores, read
//              where they lie or decoded a tile at a time, for the matrices of a block and the listed jobs of its experts.
// Example: compiled behind nano_math.metal by NanoUnits::compile in nano/units.rs.
// =============================================================================
#include <metal_tensor>
#include <metal_packed_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// The definition (nano/units.rs states it for the host): a matrix unit adds the products of a run of columns, each exact
// in FP32, into a sum of its own, and the answer takes that sum times the run's scale in one fma, runs ascending.

// What an answer is: a sum, or an activation, clipped, squared and FP16, where the product behind it reads its channel: in
// order, or as MXFP4 codes lie.
constant uint nano_answer [[function_constant(0)]];
constant bool nano_square = nano_answer != 0;
constant bool nano_crossed = nano_answer > 1;
// Whether the type has a book: its literals and signs, as tenta_quant::packed_lanes lays them.
constant uint nano_books [[function_constant(1)]];
constant bool nano_booked = nano_books != 0;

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

// Codes the units read where they lie: the columns of a run and its bytes, where its codes begin and its scale.
struct NanoQ8 {
    using code = int8_t;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 32;
    static constant constexpr uint bytes = 34;
    static constant constexpr uint at = 2;
    static uint codes(uint bytes) { return bytes; }
    static float scale(device const uchar *run) { return float(*(device const half *)run); }
};

struct NanoFp4 {
    using code = metal_fp4_e2m1_format;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 32;
    static constant constexpr uint bytes = 17;
    static constant constexpr uint at = 1;
    static uint codes(uint bytes) { return 2 * bytes; }
    static float scale(device const uchar *run) {
        const uint e = run[0];
        return as_type<float>(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
    }
};

struct NanoBf16 {
    using code = bfloat;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 128;
    static constant constexpr uint bytes = 256;
    static constant constexpr uint at = 0;
    static uint codes(uint bytes) { return bytes / 2; }
    static float scale(device const uchar *) { return 1.0f; }
};

// Weights a tile decodes for its input rows, in runs of 128 columns: half of those that `bytes` bytes hold. A thread
// decodes sixteen neighbouring columns, the `part`th of the sixteen there.
struct NanoF32 {
    // rounded to BF16, which every router's weights are
    using held = bfloat;
    static constant constexpr bool decoded = true;
    static constant constexpr uint columns = 256;
    static constant constexpr uint bytes = 1024;
    static float scale(device const uchar *) { return 1.0f; }
    static void decode(device const uchar *unit, device const uchar *, uint part, threadgroup held *out) {
        device const packed_float4 *own = (device const packed_float4 *)unit + 4 * part;
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const bfloat4 four = bfloat4(float4(own[i]));
            NANO_EVERY for (uint j = 0; j < 4; ++j) out[4 * i + j] = four[j];
        }
    }
};

// BF16 rows too few for a tile to read where they lie.
struct NanoFewBf16 {
    using held = bfloat;
    static constant constexpr bool decoded = true;
    static constant constexpr uint columns = 256;
    static constant constexpr uint bytes = 512;
    static float scale(device const uchar *) { return 1.0f; }
    static void decode(device const uchar *unit, device const uchar *, uint part, threadgroup held *out) {
        device const bfloat *own = (device const bfloat *)unit + 16 * part;
        NANO_EVERY for (uint i = 0; i < 16; ++i) out[i] = own[i];
    }
};

// A run of a K type with minima: a unit's eight groups of 32 columns have a multiplier and a minimum of six bits each.
// The weights are taken over the power of two under the unit's largest, so FP16 holds every one to its last bit but the
// rounding.
inline float2 nano_span(device const uchar *unit, uint group) {
    device const uchar *packed = unit + 4;
    const uint k = group & 3;
    const uint own = packed[k], low = packed[k + 4], high = packed[k + 8];
    const uint step = group < 4 ? own & 63 : (high & 15) | ((own >> 6) << 4);
    const uint least = group < 4 ? low & 63 : (high >> 4) | ((low >> 6) << 4);
    return float2(*(device const packed_half2 *)unit) * float2(uint2(step, least));
}

inline float nano_power(device const uchar *unit, float most) {
    const float2 sides = fabs(float2(*(device const packed_half2 *)unit)) * float2(63.0f * most, 63.0f);
    const uint exponent = as_type<uint>(max(sides.x, sides.y)) >> 23;
    return as_type<float>((max(exponent, 11u) - 10) << 23);
}

template <uint CODE>
struct NanoK {
    using held = half;
    static constant constexpr bool decoded = true;
    static constant constexpr uint columns = 256;
    static constant constexpr uint bytes = CODE == 12 ? 144 : 176;
    static constant constexpr uint nibbles = CODE == 12 ? 16 : 48;
    static float scale(device const uchar *unit) { return nano_power(unit, CODE == 12 ? 15.0f : 31.0f); }
    static void decode(device const uchar *unit, device const uchar *, uint part, threadgroup held *out) {
        const uint group = part / 2;
        const uint column = 16 * (part & 1);
        const float2 span = nano_span(unit, group);
        const float inverse = 1.0f / scale(unit);
        const uint4 low = uint4(*(device const packed_uint4 *)(unit + nibbles + 32 * (group / 2) + column));
        uint4 codes = (low >> (4 * (group & 1))) & 0x0f0f0f0fu;
        if (CODE == 13) {
            const uint4 high = uint4(*(device const packed_uint4 *)(unit + 16 + column));
            codes |= ((high >> group) & 0x01010101u) << 4;
        }
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const float4 weights = fma(float4(as_type<uchar4>(codes[i])), float4(span.x), float4(-span.y));
            *(threadgroup half4 *)(out + 4 * i) = half4(weights * inverse);
        }
    }
};

// A code times its sixteen columns' multiplier: whole numbers up to 4096, of which FP16 rounds the odd ones past 2048.
struct NanoQ6K {
    using held = half;
    static constant constexpr bool decoded = true;
    static constant constexpr uint columns = 256;
    static constant constexpr uint bytes = 210;
    static float scale(device const uchar *unit) { return float(*(device const half *)(unit + 208)); }
    static void decode(device const uchar *unit, device const uchar *, uint part, threadgroup held *out) {
        const uint group = part / 2 & 3;
        const uint column = 16 * (part & 1);
        device const uchar *half_unit = unit + 64 * (part / 8);
        const float step = float(as_type<char>(unit[192 + part]));
        device const packed_uchar4 *lows = (device const packed_uchar4 *)(half_unit + 32 * (group & 1) + column);
        device const packed_uchar4 *highs = (device const packed_uchar4 *)(unit + 128 + 32 * (part / 8) + column);
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const uint digits = as_type<uint>(uchar4(lows[i])) >> (group < 2 ? 0 : 4) & 0x0f0f0f0fu;
            const uint tops = (as_type<uint>(uchar4(highs[i])) >> (2 * group) & 0x03030303u) << 4;
            *(threadgroup half4 *)(out + 4 * i) = half4((float4(as_type<uchar4>(digits | tops)) - 32.0f) * step);
        }
    }
};

// The IQ types: literals of eight or four columns out of the type's book, a multiplier, and signs. The products are
// exact in FP16 but for IQ4_XS's odd ones past 2048.
constant constexpr uint NANO_GRID = 4224;
constant constexpr uint NANO_SIGNS = 4096;

inline half4 nano_signed(uchar4 value, uint signs) {
    const bool4 negative = (uint4(signs) & uint4(1, 2, 4, 8)) != 0;
    return select(half4(value), -half4(value), negative);
}

template <uint CODE>
struct NanoIQ {
    using held = half;
    static constant constexpr bool decoded = true;
    static constant constexpr uint columns = 256;
    static constant constexpr uint bytes =
        CODE == 16 ? 66 : CODE == 17 ? 74 : CODE == 18 ? 98 : CODE == 19 ? 50 : CODE == 21 ? 110 : CODE == 22 ? 82 : 136;
    static float scale(device const uchar *unit) { return float(*(device const half *)unit); }
    static void decode(device const uchar *unit, device const uchar *book, uint part, threadgroup held *out) {
        const uint block = part / 2;
        const uint side = part & 1;
        device const uchar *grid = book + NANO_GRID;
        threadgroup half4 *to = (threadgroup half4 *)out;
        if (CODE == 23) {
            const uint high = uint(unit[2 + block / 4]) >> (2 * (block & 3)) & 3;
            const uint step = (uint(unit[4 + block / 2]) >> (4 * (block & 1)) & 15) | high << 4;
            const float by = float(int(step) - 32);
            // the low halves of sixteen bytes, then their high ones
            device const uchar *codes = unit + 8 + 16 * block;
            NANO_EVERY for (uint i = 0; i < 16; ++i) {
                const uint code = uint(codes[i]) >> (4 * side) & 15;
                out[i] = half(by * float(as_type<char>(grid[code])));
            }
            return;
        }
        if (CODE == 18 || CODE == 21) {
            // four literals of four columns, two of them a byte of signs
            device const uchar *index = unit + 2 + 8 * block + 4 * side;
            uint step, tops = 0, signs[2];
            half factor;
            if (CODE == 18) {
                const uint word = as_type<uint>(uchar4(*(device const packed_uchar4 *)(unit + 66 + 4 * block)));
                step = word >> 28;
                signs[0] = book[NANO_SIGNS + (word >> (14 * side) & 127)];
                signs[1] = book[NANO_SIGNS + (word >> (14 * side + 7) & 127)];
                factor = 0.25h;
            } else {
                step = uint(unit[106 + block / 2]) >> (4 * (block & 1)) & 15;
                tops = uint(unit[66 + block]) >> (4 * side);
                signs[0] = unit[74 + 4 * block + 2 * side];
                signs[1] = unit[75 + 4 * block + 2 * side];
                factor = 1.0h;
            }
            const half by = half(2 * step + 1) * factor;
            NANO_EVERY for (uint i = 0; i < 4; ++i) {
                const uint at = uint(index[i]) | (tops >> i & 1) << 8;
                const uchar4 value = uchar4(*(device const packed_uchar4 *)(grid + 4 * at));
                to[i] = by * nano_signed(value, signs[i / 2] >> (4 * (i & 1)));
            }
            return;
        }
        // two literals of eight columns
        NANO_EVERY for (uint i = 0; i < 2; ++i) {
            const uint l = 2 * side + i;
            uint at, step, signs = 0;
            if (CODE == 16) {
                device const uchar *own = unit + 2 + 8 * block;
                const uint word = as_type<uint>(uchar4(*(device const packed_uchar4 *)(own + 4)));
                at = own[l];
                step = word >> 28;
                signs = book[NANO_SIGNS + (word >> (7 * l) & 127)];
            } else if (CODE == 17) {
                const uint word = *(device const ushort *)(unit + 2 + 8 * block + 2 * l);
                at = word & 511;
                step = uint(unit[66 + block]) >> (4 * side) & 15;
                signs = book[NANO_SIGNS + (word >> 9)];
            } else if (CODE == 22) {
                at = uint(unit[2 + 4 * block + l]) | (uint(unit[66 + block]) >> (2 * l) & 3) << 8;
                step = uint(unit[74 + block]) >> (4 * side) & 15;
                signs = unit[34 + 4 * block + l];
            } else {
                const uint word = *(device const ushort *)(unit + 34 + 2 * block);
                at = uint(unit[2 + 4 * block + l]) | (word >> (3 * l) & 7) << 8;
                step = word >> 12 & 7;
                const half by = half(2 * step + 1);
                const half shift = (word & 0x8000) != 0 ? -0.125h : 0.125h;
                device const packed_char4 *own = (device const packed_char4 *)(grid + 8 * at);
                to[2 * i] = by * (half4(char4(own[0])) + shift);
                to[2 * i + 1] = by * (half4(char4(own[1])) + shift);
                continue;
            }
            const half by = half(2 * step + 1) * 0.125h;
            device const packed_uchar4 *own = (device const packed_uchar4 *)(grid + 8 * at);
            to[2 * i] = by * nano_signed(uchar4(own[0]), signs);
            to[2 * i + 1] = by * nano_signed(uchar4(own[1]), signs >> 4);
        }
    }
};

constant constexpr uint NANO_RUN = 128;

// The threadgroup rows of a tile: a scale a matrix row, and the codes it decodes.
template <typename W, uint BN>
constant constexpr uint nano_held = W::decoded ? BN * NANO_RUN : 1;

// The answers a thread holds. The unit deals them out in columns of sixteen matrix rows, so of a tile of twenty-four or
// eight some are none: their token is past every tile.
template <uint BM, uint BN, uint G>
constant constexpr uint nano_own = BM * ((BN + 15) / 16 * 16) / (G * 32);

// BM input rows by BN matrix rows, G SIMD groups together. A tile that decodes reads row `last` for those behind it.
template <typename W, uint BM, uint BN, uint G>
inline void nano_unit(device const uchar *base,
                      uint last,
                      device const uchar *book,
                      device const half *x,
                      uint width,
                      uint tid,
                      threadgroup float *scales,
                      threadgroup typename W::held *held,
                      thread float (&acc)[nano_own<BM, BN, G>],
                      thread ushort (&token)[nano_own<BM, BN, G>],
                      thread ushort (&row)[nano_own<BM, BN, G>]) {
    constexpr uint THREADS = G * 32;
    constexpr uint OWN = nano_own<BM, BN, G>;
    tensor<device half, dextents<int32_t, 2>, tensor_inline> inputs(
        (device half *)x, dextents<int32_t, 2>(int(width), int(BM)), array<int32_t, 2>{1, int(width)});
    if constexpr (W::decoded) {
        constexpr auto shape =
            matmul2d_descriptor(BM, BN, NANO_RUN, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<shape, execution_simdgroups<G>> unit;
        tensor<threadgroup typename W::held, dextents<int32_t, 2>, tensor_inline> codes(
            held, dextents<int32_t, 2>(int(NANO_RUN), int(BN)), array<int32_t, 2>{1, int(NANO_RUN)});
        auto head = inputs.slice(0, 0);
        auto sums = unit.template get_destination_cooperative_tensor<decltype(head), decltype(codes), float>();
        NANO_EVERY for (uint e = 0; e < OWN; ++e) {
            const auto at = sums.get_multidimensional_index(e);
            acc[e] = 0.0f;
            const bool valid = sums.is_valid_element(e);
            row[e] = valid ? ushort(at[0]) : 0;
            token[e] = valid ? ushort(at[1]) : 0xffff;
        }
        const uint stride = width / W::columns * W::bytes;
        constexpr uint PARTS = NANO_RUN / 16;
        for (uint n = 0; n < width / NANO_RUN; ++n) {
            device const uchar *run = base + n / 2 * W::bytes;
            for (uint i = tid; i < BN; i += THREADS) scales[i] = W::scale(run + min(i, last) * stride);
            for (uint i = tid; i < BN * PARTS; i += THREADS) {
                W::decode(run + min(i / PARTS, last) * stride, book, n % 2 * PARTS + i % PARTS, held + 16 * i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto block = inputs.slice(NANO_RUN * n, 0);
            unit.run(block, codes, sums);
            NANO_EVERY for (uint e = 0; e < OWN; ++e) acc[e] = fma(sums[e], scales[row[e]], acc[e]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    } else {
        constexpr auto shape =
            matmul2d_descriptor(BM, BN, W::columns, false, true, false, matmul2d_descriptor::mode::multiply);
        matmul2d<shape, execution_simdgroups<G>> unit;
        using Codes = tensor<device typename W::code, dextents<int32_t, 2>, tensor_inline>;
        using Handle = typename Codes::data_handle_type;
        const uint stride = width / W::columns * W::bytes;
        const auto extent = dextents<int32_t, 2>(int(W::columns), int(BN));
        const auto steps = array<int32_t, 2>{1, int(W::codes(stride))};
        Codes first((Handle)(base + W::at), extent, steps);
        auto head = inputs.slice(0, 0);
        auto sums = unit.template get_destination_cooperative_tensor<decltype(head), decltype(first), float>();
        NANO_EVERY for (uint e = 0; e < OWN; ++e) {
            const auto at = sums.get_multidimensional_index(e);
            acc[e] = 0.0f;
            const bool valid = sums.is_valid_element(e);
            row[e] = valid ? ushort(at[0]) : 0;
            token[e] = valid ? ushort(at[1]) : 0xffff;
        }
        for (uint b = 0; b < width / W::columns; ++b) {
            for (uint i = tid; i < BN; i += THREADS) scales[i] = W::scale(base + i * stride + b * W::bytes);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            Codes codes((Handle)(base + b * W::bytes + W::at), extent, steps);
            auto block = inputs.slice(int(W::columns * b), 0);
            unit.run(block, codes, sums);
            NANO_EVERY for (uint e = 0; e < OWN; ++e) acc[e] = fma(sums[e], scales[row[e]], acc[e]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Consecutive input rows from `first` on, `count` of them answered.
template <typename W, uint BM, uint BN, uint G>
kernel void nano_unit_rows(device const uchar *matrix [[buffer(0)]],
                           device const half *x [[buffer(1)]],
                           device uchar *y [[buffer(2)]],
                           constant NanoUnit &args [[buffer(3)]],
                           device const uchar *book [[buffer(4), function_constant(nano_booked)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint OWN = nano_own<BM, BN, G>;
    threadgroup float scales[BN];
    threadgroup typename W::held held[nano_held<W, BN>];
    float acc[OWN];
    ushort token[OWN], row[OWN];
    const uint t0 = args.first + group.y * BM;
    const uint r0 = group.x * BN;
    device const uchar *base = matrix + r0 * (args.width / W::columns * W::bytes);
    nano_unit<W, BM, BN, G>(base, args.rows - 1 - r0, nano_booked ? book : base, x + t0 * args.width, args.width, tid,
                            scales, held, acc, token, row);
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        const uint t = t0 + token[e];
        const uint r = r0 + row[e];
        if (t >= args.first + args.count || r >= args.rows) continue;
        const uint at = t * args.rows + r;
        if (nano_square) {
            ((device half *)y)[at] = half(nano_clip(acc[e]));
        } else {
            ((device float *)y)[at] = acc[e];
        }
    }
}

// Listed tiles of jobs, a job's answer behind the one before it.
template <typename W, uint BM, uint BN, uint G>
kernel void nano_unit_jobs(device const uchar *matrices [[buffer(0)]],
                           device const half *x [[buffer(1)]],
                           device uchar *y [[buffer(2)]],
                           constant NanoUnit &args [[buffer(3)]],
                           device const NanoTile *tiles [[buffer(4)]],
                           device const uchar *book [[buffer(5), function_constant(nano_booked)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint OWN = nano_own<BM, BN, G>;
    threadgroup float scales[BN];
    threadgroup typename W::held held[nano_held<W, BN>];
    float acc[OWN];
    ushort token[OWN], row[OWN];
    const NanoTile tile = tiles[args.first + group.y];
    const uint r0 = group.x * BN;
    device const uchar *base =
        matrices + (ulong(tile.expert) * args.rows + r0) * (args.width / W::columns * W::bytes);
    nano_unit<W, BM, BN, G>(base, args.rows - 1 - r0, nano_booked ? book : base, x + tile.first * args.width,
                            args.width, tid, scales, held, acc, token, row);
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        if (token[e] >= tile.count) continue;
        const uint at = (tile.first + token[e]) * args.rows;
        const uint r = r0 + row[e];
        if (nano_square) {
            ((device half *)y)[at + (nano_crossed ? nano_nibble(r) : r)] = half(nano_clip(acc[e]));
        } else {
            ((device float *)y)[at + r] = acc[e];
        }
    }
}

#define NANO_ROWS(W, code, bm, bn, g)                                                                               \
    template [[host_name("nano_unit_rows_" #code "_" #bm "_" #bn)]] kernel void nano_unit_rows<W, bm, bn, g>(       \
        device const uchar *, device const half *, device uchar *, constant NanoUnit &, device const uchar *, uint2, \
        uint);
#define NANO_JOBS(W, code, bm, bn, g)                                                                               \
    template [[host_name("nano_unit_jobs_" #code "_" #bm "_" #bn)]] kernel void nano_unit_jobs<W, bm, bn, g>(       \
        device const uchar *, device const half *, device uchar *, constant NanoUnit &, device const NanoTile *,    \
        device const uchar *, uint2, uint);
// The lines of a load's own forms stand behind this text: NanoUnits::compile writes them.
