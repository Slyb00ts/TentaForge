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

// What an answer is: a sum, or an activation, clipped, squared and FP16, where the product behind it reads its
// channel: in order, or as MXFP4 codes lie, or a sum in FP16. The vision tower's: a sum added to what stands in its
// place, a sum in FP16, the same turned with its neighbour by the row's place in the picture, a sum gated by the
// SiLU of another matrix's, and a sum. Those read two rows a row, the values rounded to FP16 and 2048 times what the
// rounding left, and a gated sum leaves two: a tile reads its weights once for both, and the sum holds to a few bits
// of FP32's.
constant uint nano_answer [[function_constant(0)]];
constant bool nano_square = nano_answer == 1 || nano_answer == 2;
constant bool nano_crossed = nano_answer == 2;
constant bool nano_added = nano_answer == 4;
constant bool nano_halved = nano_answer == 3 || nano_answer == 5;
constant bool nano_turned = nano_answer == 6;
constant bool nano_gated = nano_answer == 7;
constant bool nano_paired = nano_turned || nano_gated;
constant bool nano_two = nano_answer > 3;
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

// Codes the units read where they lie: the columns of a run and its bytes, where its codes begin and its scale. Where
// `near` holds a thread reads the scales of its own answers beside the codes, which spares a run two barriers. `next` is the
// bytes from a row of the tile to the one behind it, `run` where a run of the row begins and `at` its codes behind that, `size` the byte of the scale and
// `apart` the bytes from one to the next row's, and `lines` says that a line holds a column's codes and not a row's.
struct NanoQ8 {
    using code = int8_t;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 32;
    static constant constexpr uint bytes = 34;
    static uint at(uint) { return 2; }
    static constant constexpr bool near = true;
    static constant constexpr bool lines = false;
    static constant constexpr uint size = 0;
    static uint next(uint row) { return row; }
    static uint apart(uint next) { return next; }
    static uint run(uint b) { return b * bytes; }
    static uint codes(uint bytes) { return bytes; }
    static float scale(device const uchar *run) { return float(*(device const half *)run); }
};

// The same in tiles, as nano_order.rs lays them: of every four blocks a band's 64 scales each, then its rows' codes, a row's four
// blocks side by side.
struct NanoTiled {
    using code = int8_t;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 32;
    static constant constexpr uint bytes = 34;
    static uint at(uint b) { return 512 - 96 * (b % 4); }
    static constant constexpr bool near = true;
    static constant constexpr bool lines = false;
    static constant constexpr uint size = 0;
    static uint next(uint) { return 4 * columns; }
    static uint apart(uint) { return 2; }
    static uint run(uint b) { return b / 4 * (4 * 64 * bytes) + b % 4 * 128; }
    static uint codes(uint bytes) { return bytes; }
    static float scale(device const uchar *run) { return float(*(device const half *)run); }
};

// An expert's up matrix of MXFP4 as nano_order.rs lays it: a tile's 64 rows are a band, whose blocks lie together.
struct NanoBanded {
    using code = metal_fp4_e2m1_format;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 32;
    static constant constexpr uint bytes = 17;
    static uint at(uint) { return 1; }
    static constant constexpr bool near = false;
    static constant constexpr bool lines = false;
    static constant constexpr uint size = 0;
    static uint next(uint) { return bytes; }
    static uint apart(uint next) { return next; }
    static uint run(uint b) { return b * (64 * bytes); }
    static uint codes(uint bytes) { return 2 * bytes; }
    static float scale(device const uchar *run) {
        const uint e = run[0];
        return as_type<float>(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23);
    }
};

// A down matrix, whose bands are turned by columns: a line a column, then the scales.
struct NanoColumns {
    using code = metal_fp4_e2m1_format;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 32;
    static constant constexpr uint bytes = 17;
    static uint at(uint) { return 0; }
    static constant constexpr bool near = false;
    static constant constexpr bool lines = true;
    static constant constexpr uint size = 1024;
    static uint next(uint) { return 1; }
    static uint apart(uint next) { return next; }
    static uint run(uint b) { return b * (64 * bytes); }
    static uint codes(uint) { return 64; }
    static float scale(device const uchar *run) { return NanoBanded::scale(run); }
};

struct NanoBf16 {
    using code = bfloat;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 128;
    static constant constexpr uint bytes = 256;
    static uint at(uint) { return 0; }
    static constant constexpr bool near = true;
    static constant constexpr bool lines = false;
    static constant constexpr uint size = 0;
    static uint next(uint row) { return row; }
    static uint apart(uint next) { return next; }
    static uint run(uint b) { return b * bytes; }
    static uint codes(uint bytes) { return bytes / 2; }
    static float scale(device const uchar *) { return 1.0f; }
};

struct NanoF16 {
    using code = half;
    using held = uchar;
    static constant constexpr bool decoded = false;
    static constant constexpr uint columns = 128;
    static constant constexpr uint bytes = 256;
    static uint at(uint) { return 0; }
    static constant constexpr bool near = true;
    static constant constexpr bool lines = false;
    static constant constexpr uint size = 0;
    static uint next(uint row) { return row; }
    static uint apart(uint next) { return next; }
    static uint run(uint b) { return b * bytes; }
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
            matmul2d_descriptor(BM, BN, W::columns, false, !W::lines, false, matmul2d_descriptor::mode::multiply);
        matmul2d<shape, execution_simdgroups<G>> unit;
        using Codes = tensor<device typename W::code, dextents<int32_t, 2>, tensor_inline>;
        using Handle = typename Codes::data_handle_type;
        const uint stride = W::next(width / W::columns * W::bytes);
        const auto extent = W::lines ? dextents<int32_t, 2>(int(BN), int(W::columns))
                                     : dextents<int32_t, 2>(int(W::columns), int(BN));
        const auto steps = array<int32_t, 2>{1, int(W::codes(stride))};
        Codes first((Handle)(base + W::at(0)), extent, steps);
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
            device const uchar *run = base + W::run(b);
            if (!W::near) {
                for (uint i = tid; i < BN; i += THREADS) scales[i] = W::scale(run + W::size + i * W::apart(stride));
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            Codes codes((Handle)(run + W::at(b)), extent, steps);
            auto block = inputs.slice(int(W::columns * b), 0);
            unit.run(block, codes, sums);
            NANO_EVERY for (uint e = 0; e < OWN; ++e) {
                acc[e] = fma(sums[e], W::near ? W::scale(run + row[e] * W::apart(stride)) : scales[row[e]], acc[e]);
            }
            if (!W::near) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Where a row's patch lies in the picture: patches across, sides of the table of turns, pairs of a head, and the patch of
// row zero.
struct NanoPicture {
    uint across;
    uint sides;
    uint pairs;
    uint first;
};

// A sum over a row's values and one over what their rounding left, made one: the second kind, of the odd rows, comes
// to the threads of the first through `lows`.
template <uint BM, uint BN, uint OWN>
inline void nano_join(threadgroup float *lows,
                      thread float (&acc)[OWN],
                      thread const ushort (&token)[OWN],
                      thread const ushort (&row)[OWN]) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        if (token[e] < BM && (token[e] & 1) != 0) lows[token[e] / 2 * BN + row[e]] = acc[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        if ((token[e] & 1) == 0) acc[e] = fma(lows[token[e] / 2 * BN + row[e]], 1.0f / 2048.0f, acc[e]);
    }
}

// Consecutive input rows from `first` on, `count` of them answered. `beside` is what a gated or a turned answer reads
// besides: the gate's matrix, or (cos, sin) of the first half of a head's pairs for every row of patches, then of the
// second half for every column. A pair is two answers beside one another, 2j and 2j + 1, which one thread holds: the
// load's known question asks that of the device.
template <typename W, uint BM, uint BN, uint G>
kernel void nano_unit_rows(device const uchar *matrix [[buffer(0)]],
                           device const half *x [[buffer(1)]],
                           device uchar *y [[buffer(2)]],
                           constant NanoUnit &args [[buffer(3)]],
                           device const uchar *book [[buffer(4), function_constant(nano_booked)]],
                           device const uchar *beside [[buffer(5), function_constant(nano_paired)]],
                           constant NanoPicture &picture [[buffer(6), function_constant(nano_turned)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint OWN = nano_own<BM, BN, G>;
    threadgroup float scales[BN];
    threadgroup typename W::held held[nano_held<W, BN>];
    float acc[OWN];
    ushort token[OWN], row[OWN];
    const uint t0 = args.first + group.y * BM;
    const uint r0 = group.x * BN;
    const uint start = r0 * (args.width / W::columns * W::bytes);
    device const uchar *base = matrix + start;
    nano_unit<W, BM, BN, G>(base, args.rows - 1 - r0, nano_booked ? book : base, x + t0 * args.width, args.width, tid,
                            scales, held, acc, token, row);
    threadgroup float lows[BM / 2 * BN];
    if (nano_two) nano_join<BM, BN, OWN>(lows, acc, token, row);
    if (nano_turned) {
        device const float2 *turns = (device const float2 *)beside;
        const uint section = picture.pairs / 2;
        NANO_EVERY for (uint e = 0; e < OWN; e += 2) {
            const uint t = t0 + token[e];
            const uint r = r0 + row[e];
            if (t >= args.first + args.count || r >= args.rows || (t & 1) != 0) continue;
            const uint patch = picture.first + t / 2;
            const uint pair = r / 2 % picture.pairs;
            const float2 turn = turns[pair < section
                                          ? patch / picture.across * section + pair
                                          : (picture.sides + patch % picture.across) * section + pair - section];
            const float2 own = float2(acc[e], acc[e + 1]);
            device packed_half2 *out = (device packed_half2 *)((device half *)y + t / 2 * args.rows + r);
            *out = packed_half2(half2(own.x * turn.x - own.y * turn.y, own.x * turn.y + own.y * turn.x));
        }
        return;
    }
    float open[OWN];
    if (nano_gated) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        nano_unit<W, BM, BN, G>(beside + start, args.rows - 1 - r0, nano_booked ? book : base, x + t0 * args.width,
                                args.width, tid, scales, held, open, token, row);
        nano_join<BM, BN, OWN>(lows, open, token, row);
    }
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        const uint t = t0 + token[e];
        const uint r = r0 + row[e];
        if (t >= args.first + args.count || r >= args.rows) continue;
        if (nano_two && (t & 1) != 0) continue;
        const uint at = (nano_two ? t / 2 : t) * args.rows + r;
        if (nano_gated) {
            const float own = acc[e] * open[e] / (1.0f + exp(-open[e]));
            const half near = half(own);
            ((device half *)y)[t * args.rows + r] = near;
            ((device half *)y)[(t + 1) * args.rows + r] = half((own - float(near)) * 2048.0f);
        } else if (nano_square) {
            ((device half *)y)[at] = half(nano_clip(acc[e]));
        } else if (nano_halved) {
            ((device half *)y)[at] = half(acc[e]);
        } else {
            ((device float *)y)[at] = nano_added ? ((device float *)y)[at] + acc[e] : acc[e];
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

// ---- Q8_0 matrices over INT8 rows -------------------------------------------------

// Rows a slot has scales for: a block's lie side by side, a row's NANO_LAID apart.
constant constexpr uint NANO_LAID = 2112;

// Where a row's codes of its first block lie: 64 rows are a band, whose blocks lie one behind another, a block's 32 bytes of every row
// side by side. A tile reads whole cache lines, in the order they lie.
constant constexpr uint NANO_BYTE_BAND = 64 * 32;
inline uint nano_byte_row(uint row, uint width) { return row / 64 * 64 * width + row % 64 * 32; }

// Field for field the words of the quantizer.
struct NanoByteCoder {
    uint width;
    uint first;  // the first row it codes
    uint codes;  // the byte of the slot where the codes of its rows begin
    uint sizes;  // and the scales
};

// A row's INT8 codes behind the FP16 rows of its slot: the greatest magnitude of a block of 32 columns is 127, the nearest
// code, ties to even. A threadgroup a row; a thread takes four columns, then those THREADS places on.
kernel void nano_byte_codes(device uchar *room [[buffer(0)]],
                            constant NanoByteCoder &args [[buffer(1)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint THREADS = 256;
    const uint row = args.first + group;
    device const half4 *x = (device const half4 *)((device const half *)room + row * args.width);
    device char4 *codes = (device char4 *)(room + args.codes + nano_byte_row(row, args.width));
    device float *sizes = (device float *)(room + args.sizes);
    for (uint i = tid; i < args.width / 4; i += THREADS) {
        const float4 v = float4(x[i]);
        uint near = quad_max(nano_greatest(nano_magnitudes(v)));
        near = max(near, simd_shuffle_xor(near, 4));
        const NanoCodedBlock coded = nano_coded_block(near, 127.0f);
        if (i % 8 == 0) sizes[i / 8 * NANO_LAID + row] = coded.scale;
        codes[i / 8 * NANO_BYTE_BAND / 4 + i % 8] = char4(int4(nano_coded_four(v, coded.back)));
    }
}

// The same rows' answers by a matrix in tiles (NanoTiled): a block's products are whole numbers and so is their sum, which joins the answer in one fma with
// the matrix block's scale times the row's, blocks ascending.
template <uint BM, uint BN, uint G>
kernel void nano_unit_bytes(device const uchar *matrix [[buffer(0)]],
                            device const char *x [[buffer(1)]],
                            device uchar *y [[buffer(2)]],
                            constant NanoUnit &args [[buffer(3)]],
                            device const float *sizes [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint OWN = nano_own<BM, BN, G>;
    // a tile stands inside a band, so the first may begin before the first row
    const uint t0 = (args.first / BM + group.y) * BM;
    const uint r0 = group.x * BN;
    device const uchar *base = matrix + r0 * (args.width / 32 * 34);
    device int8_t *rows = (device int8_t *)x + nano_byte_row(t0, args.width);
    constexpr auto shape = matmul2d_descriptor(BM, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<shape, execution_simdgroups<G>> unit;
    using Codes = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    // 32 columns of a tile, the rows' codes a block a tile and the matrix's four
    const auto steps = array<int32_t, 2>{1, 32};
    const auto theirs = array<int32_t, 2>{1, int(NanoTiled::next(0))};
    const auto asked = dextents<int32_t, 2>(32, int(BM));
    const auto extent = dextents<int32_t, 2>(32, int(BN));
    Codes head(rows, asked, steps);
    Codes first((device int8_t *)(base + NanoTiled::at(0)), extent, theirs);
    auto sums = unit.template get_destination_cooperative_tensor<decltype(head), decltype(first), int32_t>();
    float4 acc[OWN / 4];
    ushort token[OWN], row[OWN];
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        const auto at = sums.get_multidimensional_index(e);
        acc[e / 4] = 0.0f;
        row[e] = ushort(at[0]);
        token[e] = ushort(at[1]);
    }
    // Of sixteen answers a thread holds eight matrix rows, two runs of four, of two tokens: a run of the one, the same of the
    // other, then the second run of both. The load's known question asks that of the device.
    for (uint b = 0; b < args.width / 32; ++b) {
        device const uchar *run = base + NanoTiled::run(b);
        Codes codes((device int8_t *)(run + NanoTiled::at(b)), extent, theirs);
        Codes block(rows + b * NANO_BYTE_BAND, asked, steps);
        unit.run(block, codes, sums);
        float4 scale[2];
        NANO_EVERY for (uint l = 0; l < 8; ++l) {
            scale[l / 4][l % 4] = float(((device const half *)run)[row[(l & 3) + 8 * (l / 4)]]);
        }
        float mine[OWN / 8];
        NANO_EVERY for (uint l = 0; l < OWN / 8; ++l) {
            mine[l] = sizes[b * NANO_LAID + t0 + token[16 * (l / 2) + 4 * (l & 1)]];
        }
        NANO_EVERY for (uint i = 0; i < OWN / 4; ++i) {
            const uint e = 4 * i;
            const float4 whole = float4(int4(sums[e], sums[e + 1], sums[e + 2], sums[e + 3]));
            acc[i] = fma(whole, scale[i / 2 % 2] * mine[i / 4 * 2 + i % 2], acc[i]);
        }
    }
    NANO_EVERY for (uint e = 0; e < OWN; ++e) {
        const uint t = t0 + token[e];
        if (t < args.first || t >= args.first + args.count) continue;
        const float sum = acc[e / 4][e % 4];
        const uint at = t * args.rows + r0 + row[e];
        if (nano_square) {
            ((device half *)y)[at] = half(nano_clip(sum));
        } else if (nano_halved) {
            ((device half *)y)[at] = half(sum);
        } else {
            ((device float *)y)[at] = sum;
        }
    }
}

#define NANO_BYTES(bm, bn, g)                                                                                       \
    template [[host_name("nano_unit_bytes_" #bm "_" #bn)]] kernel void nano_unit_bytes<bm, bn, g>(                  \
        device const uchar *, device const char *, device uchar *, constant NanoUnit &, device const float *, uint2);
#define NANO_ROWS(W, code, bm, bn, g)                                                                               \
    template [[host_name("nano_unit_rows_" #code "_" #bm "_" #bn)]] kernel void nano_unit_rows<W, bm, bn, g>(       \
        device const uchar *, device const half *, device uchar *, constant NanoUnit &, device const uchar *,        \
        device const uchar *, constant NanoPicture &, uint2, uint);
#define NANO_JOBS(W, code, bm, bn, g)                                                                               \
    template [[host_name("nano_unit_jobs_" #code "_" #bm "_" #bn)]] kernel void nano_unit_jobs<W, bm, bn, g>(       \
        device const uchar *, device const half *, device uchar *, constant NanoUnit &, device const NanoTile *,    \
        device const uchar *, uint2, uint);
// The lines of a load's own forms stand behind this text: NanoUnits::compile writes them.
