// =============================================================================
// File: nano_coded.metal
// Description: NemoChonk Nano's decode products over 16-bit codes: the quantizer that writes a row's codes in two halves,
//              the product of a few rows on the vector units and that of many on the matrix units, one definition.
// Example: compiled behind nano_math.metal by NanoCoded::compile in nano/coded.rs.
// =============================================================================
#include <metal_tensor>
#include <metal_packed_numeric>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// The definition is tenta_quant::block_int16: of every 32 columns the exact integer of the matrix codes with a row's
// codes, rounded once to FP32, times the row's scale, and one fma of that with the matrix's onto the sum, blocks
// ascending. The integers are exact in any order, so the kernels below take them as each device part is fastest and
// answer the same bits. A type with a minimum below its codes takes it off the block's integer times the matrix's scale, and
// the row's scale is what goes onto the sum.

// Field for field the words NanoCoded lays out.
struct NanoCodedShape {
    uint width;
    uint rows;    // of one matrix
    uint count;   // input rows, where they are consecutive
    uint sizes;   // the byte behind the codes where the rows' scales begin
    uint matrix;  // bytes from one expert's matrix to the next
    uint first;   // the first tile, where they are listed
    uint picks;   // listed inputs: slots an input row feeds, 1 where a slot is its own input
    uint square;  // the clipped squared activation on every answer
    uint behind;  // the byte behind the codes it leaves where their scales begin
    uint skips;   // the first slots of every listed tile, which another launch answers
};

// Field for field the words of a quantizer.
struct NanoCoder {
    uint width;
    uint rows;   // the byte where the rows it reads begin
    uint codes;  // the byte where their codes do
    uint sizes;  // and the scales behind the codes
    uint first;  // the first tile, where they are listed
    uint picks;  // slots an input row feeds
};

// The record of nano_tiles.metal: jobs of one expert by their slots.
struct NanoCodedTile {
    uint expert;
    uint count;
    uint slot[8];
};

constant uint nano_listing [[function_constant(0)]];
constant bool nano_listed = nano_listing != 0;
// What a listed product leaves: its answers, or the next product's codes of them: whole ones by slot, or a unit's by the
// tiles, whose list the next product shares.
constant uint nano_leaving [[function_constant(1)]];
constant bool nano_leaves_codes = nano_leaving != 0;
// Whether the type has a book: its literals and signs, as tenta_quant::packed_lanes lays them.
constant uint nano_books [[function_constant(2)]];
constant bool nano_booked = nano_books != 0;

// ---- the quantizer's kernels ----------------------------------------------------

// The codes of one or more rows' block of 32 answers, which lie in threadgroup memory row after row, a thread four of
// them: `row` is the block's in the codes it leaves and `block` its place in that row, of `blocks`.
inline void nano_leave(threadgroup const float *answers, uint tid, device uchar *out, uint behind, uint row, uint block,
                       uint blocks, bool square) {
    const uint i = tid % 8;
    const float4 sums = *(threadgroup const float4 *)(answers + 4 * tid);
    float4 v = square ? float4(nano_clip(sums.x), nano_clip(sums.y), nano_clip(sums.z), nano_clip(sums.w)) : sums;
    const uint near = quad_max(nano_greatest(nano_magnitudes(v)));
    const NanoCodedBlock coded = nano_coded_block(max(near, simd_shuffle_xor(near, 4)));
    v = nano_coded_four(v, coded.back);
    if (i == 0) ((device float *)(out + behind))[row * blocks + block] = coded.scale;
    if (nano_leaving == 1) {
        ((device short4 *)out)[(row * blocks + block) * 8 + i] = short4(v);
        return;
    }
    const int4 code = int4(v);
    const int4 high = (code + 128) >> 8;
    const int4 low = code - 256 * high;
    const uint at = (nano_upper(row) * blocks + block) * 32;
    const uint below = NANO_BAND * blocks * 32;
    if (nano_leaving == 2) {
        device char4 *own = (device char4 *)(out + at) + i;
        own[0] = char4(high);
        own[below / 4] = char4(low);
        return;
    }
    // columns c and 16 + c beside one another
    device half2 *own = (device half2 *)out + at / 2;
    const uint first = 4 * (i % 4);
    const uint side = i / 4;
    device half *halves = (device half *)own;
    NANO_EVERY for (uint c = 0; c < 4; ++c) {
        halves[2 * (first + c) + side] = half(high[c]);
        halves[below + 2 * (first + c) + side] = half(low[c]);
    }
}

// A thread a block of one row; the rows lie as they came, or the jobs of listed tiles, a tile's eight in a band of their
// own. Codes are whole for the vector units (CODE a short) and in halves for the matrix units: signed bytes, or the same
// whole numbers in FP16 where a unit takes no byte beside its codes: MXFP4, whose columns c and 16 + c are one byte, so
// there the two lie beside one another.
template <typename CODE>
kernel void nano_codes(device uchar *room [[buffer(0)]],
                       constant NanoCoder &coder [[buffer(1)]],
                       device const NanoCodedTile *tiles [[buffer(2), function_constant(nano_listed)]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_threadgroup]]) {
    const uint blocks = coder.width / 32;
    uint b = 32 * group.x + lane;
    uint row = group.y;
    uint from = row;
    if (nano_listed) {
        // a thread a block of the tile's eight rows
        row = 8 * group.y + b / blocks;
        if (b >= 8 * blocks) return;
        const uint slot = tiles[coder.first + group.y].slot[b / blocks];
        from = coder.picks == 1 ? slot : slot / 10;
        b %= blocks;
    } else if (b >= blocks) {
        return;
    }
    device const float4 *own = (device const float4 *)(room + coder.rows) + (from * blocks + b) * 8;
    float4 v[8];
    uint4 magnitudes = uint4(0);
    NANO_EVERY for (uint i = 0; i < 8; ++i) {
        v[i] = own[i];
        magnitudes = max(magnitudes, nano_magnitudes(v[i]));
    }
    const NanoCodedBlock coded = nano_coded_block(nano_greatest(magnitudes));
    device float *sizes = (device float *)(room + coder.sizes);
    sizes[row * blocks + b] = coded.scale;
    using Four = vec<CODE, 4>;
    constexpr bool whole = is_same_v<CODE, short>;
    device Four *upper = (device Four *)(room + coder.codes) + ((whole ? row : nano_upper(row)) * blocks + b) * 8;
    device Four *lower = upper + NANO_BAND * blocks * 8;
    NANO_EVERY for (uint i = 0; i < 8; ++i) {
        float4 own_columns = v[i];
        if (is_same_v<CODE, half>) {
            const float4 low = v[i / 2];
            const float4 high = v[4 + i / 2];
            own_columns = (i & 1) == 0 ? float4(low.x, high.x, low.y, high.y) : float4(low.z, high.z, low.w, high.w);
        }
        const int4 code = int4(nano_coded_four(own_columns, coded.back));
        if (whole) {
            upper[i] = Four(code);
            continue;
        }
        const int4 high = (code + 128) >> 8;
        upper[i] = Four(high);
        lower[i] = Four(code - 256 * high);
    }
}

template [[host_name("nano_codes_whole")]] kernel void nano_codes<short>(
    device uchar *, constant NanoCoder &, device const NanoCodedTile *, uint2, uint);
template [[host_name("nano_codes_bytes")]] kernel void nano_codes<char>(
    device uchar *, constant NanoCoder &, device const NanoCodedTile *, uint2, uint);
template [[host_name("nano_codes_pairs")]] kernel void nano_codes<half>(
    device uchar *, constant NanoCoder &, device const NanoCodedTile *, uint2, uint);

// ---- the stored types ----------------------------------------------------------

// What 32 columns of a matrix row are taken with: the scale, and the integer scales of the first and the last sixteen.
struct NanoCodedStep {
    float scale;
    int2 groups;
};

// A matrix row of so many blocks of 32 columns starts at byte `start`, the next one of a tile lies `next` bytes behind it, and
// `unit` is its block `b`, whose `step` a type takes by the row's number too; `four` answers columns 4 i to 4 i + 3 of a block in whole numbers. `Sum` holds a block's integer
// with a row's codes exactly: FP32 up to codes of 15, else 32 bits. A type
// with scales of sixteen columns has a sum for each.
struct NanoCodedQ8 {
    using Sum = int;
    static constant constexpr bool grouped = false;
    static uint start(uint r, uint blocks) { return r * blocks * 34; }
    static uint next(uint blocks) { return blocks * 34; }
    static device const uchar *unit(device const uchar *row, uint b) { return row + b * 34; }
    static float4 four(device const uchar *unit, uint, uint i, device const uchar *) {
        return float4(char4(*(device const packed_char4 *)(unit + 2 + 4 * i)));
    }
    static NanoCodedStep step(device const uchar *unit, uint, uint) {
        return {float(*(device const half *)unit), int2(1)};
    }
    // the units' side: bytes by bytes into 32 bits, the matrix's where they lie
    static constant constexpr bool decoded = false;
    using Stored = device int8_t;
    using Row = int8_t;
    using Answer = int32_t;
    static constant constexpr bool lines = false;
    static uint codes(uint r, uint blocks) { return start(r, blocks) + 2; }
    static uint steps(uint bytes) { return bytes; }
    static constant constexpr float share = 1.0f;
};

// The same in tiles, as nano_order.rs lays them: of every four blocks of a band of 64 rows their scales, a block's together, then
// their codes, where a row starts, its four blocks side by side.
struct NanoCodedTiled {
    using Sum = int;
    static constant constexpr bool grouped = false;
    static uint start(uint r, uint blocks) { return r / 64 * blocks * 2176 + 512 + r % 64 * 128; }
    static uint next(uint) { return 128; }
    static device const uchar *unit(device const uchar *row, uint b) { return row + b / 4 * 8704 + b % 4 * 32; }
    static float4 four(device const uchar *unit, uint, uint i, device const uchar *) {
        return float4(char4(*(device const packed_char4 *)(unit + 4 * i)));
    }
    static NanoCodedStep step(device const uchar *unit, uint b, uint r) {
        return {float(*(device const half *)(unit - 512 - r % 64 * 126 + b % 4 * 96)), int2(1)};
    }
    static constant constexpr bool decoded = false;
    using Stored = device int8_t;
    using Row = int8_t;
    using Answer = int32_t;
    static constant constexpr bool lines = false;
    static uint codes(uint r, uint blocks) { return start(r, blocks); }
    static uint steps(uint bytes) { return bytes; }
    static constant constexpr float share = 1.0f;
};

// MXFP4 as nano_order.rs lays an up bank: bands of 64 rows, a block of 32 columns of all of them behind the other.
struct NanoCodedBanded {
    using Sum = float;
    static constant constexpr bool grouped = false;
    static uint start(uint r, uint blocks) { return r / 64 * blocks * 1088 + r % 64 * 17; }
    static uint next(uint) { return 17; }
    static device const uchar *unit(device const uchar *row, uint b) { return row + b * 1088; }
    // Columns 0 to 15 are the low digits of the sixteen bytes. Three magnitude bits on a half's exponent are the digit
    // times 2^-14; an integer is twice the digit.
    static float4 four(device const uchar *unit, uint, uint i, device const uchar *) {
        const uchar4 pairs = uchar4(*(device const packed_uchar4 *)(unit + 1 + 4 * (i & 3)));
        const uint2 placed = as_type<uint2>(ushort4(pairs)) << (i < 4 ? 12 : 8);
        const uint2 bits = (placed & 0x80008000u) | ((placed >> 3) & 0x0e000e00u);
        return float4(as_type<half4>(bits) * 32768.0h);
    }
    static NanoCodedStep step(device const uchar *unit, uint, uint) {
        const uint e = unit[0];
        return {0.5f * as_type<float>(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : e << 23), int2(1)};
    }
    // the units take the digits themselves, half the integers: every sum is half the definition's and the scale twice,
    // which changes no bit of their product
    static constant constexpr bool decoded = false;
    using Stored = device metal_fp4_e2m1_format;
    using Row = half;
    using Answer = float;
    static constant constexpr bool lines = false;
    static uint codes(uint r, uint blocks) { return start(r, blocks) + 1; }
    static uint steps(uint bytes) { return 2 * bytes; }
    static constant constexpr float share = 2.0f;
};

// And a down bank: of every block 32 lines, a column's codes two rows a byte, then the 64 scales, where a row starts.
struct NanoCodedColumns {
    static constant constexpr bool grouped = false;
    static uint start(uint r, uint blocks) { return r / 64 * blocks * 1088 + 1024 + r % 64; }
    static uint next(uint) { return 1; }
    static device const uchar *unit(device const uchar *row, uint b) { return row + b * 1088; }
    static NanoCodedStep step(device const uchar *unit, uint b, uint r) { return NanoCodedBanded::step(unit, b, r); }
    static float4 four(device const uchar *, uint, uint, device const uchar *) { return float4(0.0f); }
    static constant constexpr bool decoded = false;
    using Stored = device metal_fp4_e2m1_format;
    using Row = half;
    using Answer = float;
    static constant constexpr bool lines = true;
    static uint codes(uint r, uint blocks) { return r / 64 * blocks * 1088 + r % 64 / 2; }
    static uint steps(uint) { return 64; }
    static constant constexpr float share = 2.0f;
};

// Where a book's sign masks and literals begin.
constant constexpr uint NANO_SIGNS = 4096;
constant constexpr uint NANO_GRID = 4224;

inline float4 nano_signed(uchar4 value, uint signs) {
    return select(float4(value), -float4(value), (uint4(signs) & uint4(1, 2, 4, 8)) != 0);
}

// The IQ types of the experts, whose units of 256 columns are eight blocks. No unit of the device reads them: a tile
// decodes them to bytes.
template <uint CODE>
struct NanoCodedPacked {
    static constant constexpr bool exact = CODE == 19 || CODE == 21;
    using Sum = conditional_t<exact, float, int>;
    static constant constexpr bool grouped = CODE == 17 || CODE == 22;
    static constant constexpr uint bytes = CODE == 16   ? 66
                                           : CODE == 17 ? 74
                                           : CODE == 18 ? 98
                                           : CODE == 19 ? 50
                                           : CODE == 21 ? 110
                                                        : 82;
    static uint start(uint r, uint blocks) { return r * next(blocks); }
    static uint next(uint blocks) { return blocks / 8 * bytes; }
    static device const uchar *unit(device const uchar *row, uint b) { return row + b / 8 * bytes; }
    static constant constexpr bool decoded = true;
    using Stored = threadgroup int8_t;
    using Row = int8_t;
    using Answer = int32_t;
    static constant constexpr bool lines = false;
    static uint codes(uint, uint) { return 0; }
    static uint steps(uint) { return 32; }
    static constant constexpr float share = 1.0f;

    static NanoCodedStep step(device const uchar *unit, uint b, uint) {
        b &= 7;
        const float d = float(*(device const half *)unit);
        if (CODE == 17 || CODE == 22) {
            const uint pair = unit[(CODE == 17 ? 66 : 74) + b];
            return {d * 0.125f, int2(2 * uint2(pair & 15, pair >> 4) + 1)};
        }
        const uint by = CODE == 16   ? unit[9 + 8 * b] >> 4
                        : CODE == 18 ? unit[69 + 4 * b] >> 4
                        : CODE == 21 ? uint(unit[106 + b / 2]) >> (4 * (b & 1)) & 15
                                     : unit[35 + 2 * b] >> 4 & 7;
        return {d * float(2 * by + 1) * (CODE == 21 ? 1.0f : CODE == 18 ? 0.25f : 0.125f), int2(1)};
    }

    static float4 four(device const uchar *unit, uint b, uint i, device const uchar *book) {
        b &= 7;
        device const uchar *grid = book + NANO_GRID;
        if (CODE == 18 || CODE == 21) {
            // a literal of four columns, two of them a byte of signs
            uint at = unit[2 + 8 * b + i], signs;
            if (CODE == 18) {
                const uint word = as_type<uint>(uchar4(*(device const packed_uchar4 *)(unit + 66 + 4 * b)));
                signs = book[NANO_SIGNS + (word >> (7 * (i / 2)) & 127)];
            } else {
                at |= (uint(unit[66 + b]) >> i & 1) << 8;
                signs = unit[74 + 4 * b + i / 2];
            }
            return nano_signed(uchar4(*(device const packed_uchar4 *)(grid + 4 * at)), signs >> (4 * (i & 1)));
        }
        // half a literal of eight columns
        const uint l = i / 2;
        uint at, signs = 0;
        float side = 0.0f;
        if (CODE == 16) {
            device const uchar *own = unit + 2 + 8 * b;
            const uint word = as_type<uint>(uchar4(*(device const packed_uchar4 *)(own + 4)));
            at = own[l];
            signs = book[NANO_SIGNS + (word >> (7 * l) & 127)];
        } else if (CODE == 17) {
            const uint word = *(device const ushort *)(unit + 2 + 8 * b + 2 * l);
            at = word & 511;
            signs = book[NANO_SIGNS + (word >> 9)];
        } else if (CODE == 22) {
            at = uint(unit[2 + 4 * b + l]) | (uint(unit[66 + b]) >> (2 * l) & 3) << 8;
            signs = unit[34 + 4 * b + l];
        } else {
            const uint word = *(device const ushort *)(unit + 34 + 2 * b);
            at = uint(unit[2 + 4 * b + l]) | (word >> (3 * l) & 7) << 8;
            side = (word & 0x8000) != 0 ? -1.0f : 1.0f;
        }
        device const uchar *value = grid + 8 * at + 4 * (i & 1);
        // eight times a literal of -1, 0 or 1, an eighth more or less
        if (CODE == 19) return fma(float4(char4(*(device const packed_char4 *)value)), 8.0f, side);
        return nano_signed(uchar4(*(device const packed_uchar4 *)value), signs >> (4 * (i & 1)));
    }
};

// ---- a few input rows ----------------------------------------------------------

// Eight lanes to a matrix row and G SIMD groups a threadgroup. A lane takes every eighth block whole, and behind each
// round of eight a lane of the row chains them in order, so a row waits for one eighth of its blocks and not for all of
// them behind one another. More blocks a round, or eight lanes to two matrix rows, are slower.
// Consecutive rows come as they are and a quad takes the codes of its own block: such a product waits for the matrix,
// and a quantizer before it would be a dispatch and a barrier of its own. Listed jobs share their rows among ten experts
// and read whole codes. Where a product leaves codes, the G SIMD groups hold a block of its answers.
template <typename W, uint INPUTS, uint G>
kernel void nano_coded_few(device const uchar *matrix [[buffer(0)]],
                           device const uchar *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant NanoCodedShape &shape [[buffer(3)]],
                           device const NanoCodedTile *tiles [[buffer(4), function_constant(nano_listed)]],
                           device const uchar *book [[buffer(5), function_constant(nano_booked)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint side [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float all_parts[G][4 * INPUTS * 8];
    threadgroup float all_scales[G][4 * 8];
    // the four lanes of a quad have one block, for matrix rows of their own
    const uint k = lane >> 2;
    const uint quarter = lane & 3;
    threadgroup float *parts = all_parts[side] + quarter * INPUTS * 8;
    threadgroup float *scales = all_scales[side] + quarter * 8;
    device const uchar *literals = nano_booked ? book : matrix;
    const uint r = 4 * (G * group.x + side) + quarter;
    const uint blocks = shape.width / 32;

    // An input past the count repeats another and writes nothing.
    uint input[INPUTS];
    uint count;
    if (nano_listed) {
        device const NanoCodedTile &tile = tiles[shape.first + group.y];
        matrix += tile.expert * shape.matrix;
        count = tile.count;
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
            input[j] = (shape.picks == 1 ? tile.slot[j] : tile.slot[j] / 10) * blocks;
        }
    } else {
        const uint start = group.y * INPUTS;
        count = shape.count - start;
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) input[j] = min(start + j, shape.count - 1) * blocks;
    }
    // a lane past the last row repeats that row and writes nothing
    const uint own_row = min(r, shape.rows - 1);
    device const uchar *row = matrix + W::start(own_row, blocks);
    float acc = 0.0f;

    for (uint round = 0; round < blocks; round += 8) {
        const uint b = round + k;
        float4 v[INPUTS][8];
        float size[INPUTS];
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
            if (nano_listed) {
                device const short4 *own = (device const short4 *)x + (input[j] + b) * 8;
                const short4 part[2] = {own[2 * quarter], own[2 * quarter + 1]};
                NANO_EVERY for (uint q = 0; q < 8; ++q) v[j][q] = float4(quad_broadcast(part[q & 1], q / 2));
                size[j] = ((device const float *)(x + shape.sizes))[input[j] + b];
                continue;
            }
            device const float4 *own = (device const float4 *)x + (input[j] + b) * 8;
            float4 part[2] = {own[2 * quarter], own[2 * quarter + 1]};
            const uint4 magnitudes = max(nano_magnitudes(part[0]), nano_magnitudes(part[1]));
            const NanoCodedBlock coded = nano_coded_block(quad_max(nano_greatest(magnitudes)));
            size[j] = coded.scale;
            NANO_EVERY for (uint i = 0; i < 2; ++i) part[i] = nano_coded_four(part[i], coded.back);
            NANO_EVERY for (uint q = 0; q < 8; ++q) v[j][q] = quad_broadcast(part[q & 1], q / 2);
        }
        vec<typename W::Sum, 2> sum[INPUTS];
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) sum[j] = 0;
        device const uchar *unit = W::unit(row, b);
        NANO_EVERY for (uint q = 0; q < 8; ++q) {
            const float4 a = W::four(unit, b, q, literals);
            const uint half_block = W::grouped ? q / 4 : 0;
            // four products of at most 2^22 are exact in FP32
            NANO_EVERY for (uint j = 0; j < INPUTS; ++j) sum[j][half_block] += typename W::Sum(dot(a, v[j][q]));
        }
        const NanoCodedStep own = W::step(unit, b, own_row);
        scales[k] = own.scale;
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
            // the two sums of a type with scales of its own hold 31 bits together
            const float whole = float(W::grouped ? sum[j].x * own.groups.x + sum[j].y * own.groups.y : sum[j].x);
            parts[8 * j + k] = whole * size[j];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (k < INPUTS) {
            NANO_EVERY for (uint n = 0; n < 8; ++n) acc = fma(parts[8 * k + n], scales[n], acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (nano_leaves_codes) {
        threadgroup float *answers = all_parts[0];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (k < INPUTS) answers[32 * k + 4 * side + quarter] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint j = lane / 8;
        if (side > 0 || j >= INPUTS) return;
        // a slot past the count repeats another's codes with the same bits
        const uint slot = tiles[shape.first + group.y].slot[j];
        nano_leave(answers, lane, (device uchar *)y, shape.behind, slot, group.x, shape.rows / 32, shape.square != 0);
        return;
    }
    if (k >= INPUTS || r >= shape.rows || k >= count) return;
    const uint slot = nano_listed ? tiles[shape.first + group.y].slot[k] : group.y * INPUTS + k;
    y[slot * shape.rows + r] = shape.square != 0 ? nano_clip(acc) : acc;
}

#define NANO_FEW(W, code, inputs, g)                                                                                \
    template [[host_name("nano_few_" #code "_" #inputs "_" #g)]] kernel void nano_coded_few<W, inputs, g>(           \
        device const uchar *, device const uchar *, device float *, constant NanoCodedShape &,                       \
        device const NanoCodedTile *, device const uchar *, uint2, uint, uint);

// The same of consecutive rows of Q8_0 whose whole codes lie ready: a lane has a block of its own for two matrix rows, and
// behind each round of 32 blocks a lane of every answer chains them in order.
template <typename W, uint INPUTS>
kernel void nano_coded_wide(device const uchar *matrix [[buffer(0)]],
                            device const uchar *x [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant NanoCodedShape &shape [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float parts[2 * INPUTS][32];
    threadgroup float scales[2][32];
    const uint blocks = shape.width / 32;
    const uint first = 2 * group;
    float acc = 0.0f;
    // the first INPUTS rows alone, and a row is whole rounds: another first row, or a lane that looks for its row's end, costs more
    // than the form gains
    for (uint b = lane; b < blocks; b += 32) {
        int whole[2][INPUTS];
        device const uchar *unit[2];
        NANO_EVERY for (uint r = 0; r < 2; ++r) {
            unit[r] = W::unit(matrix + W::start(first + r, blocks), b);
            NANO_EVERY for (uint j = 0; j < INPUTS; ++j) whole[r][j] = 0;
        }
        NANO_EVERY for (uint h = 0; h < 4; ++h) {
            float4 own[2][2];
            NANO_EVERY for (uint r = 0; r < 2; ++r) {
                NANO_EVERY for (uint i = 0; i < 2; ++i) own[r][i] = W::four(unit[r], b, 2 * h + i, matrix);
            }
            NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
                device const short4 *codes = (device const short4 *)x + (j * blocks + b) * 8 + 2 * h;
                const float4 v[2] = {float4(codes[0]), float4(codes[1])};
                // four products of at most 2^22 are exact in FP32
                NANO_EVERY for (uint r = 0; r < 2; ++r) whole[r][j] += int(dot(v[0], own[r][0])) + int(dot(v[1], own[r][1]));
            }
        }
        NANO_EVERY for (uint r = 0; r < 2; ++r) {
            scales[r][lane] = W::step(unit[r], b, first + r).scale;
            NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
                const float size = ((device const float *)(x + shape.sizes))[j * blocks + b];
                parts[2 * j + r][lane] = float(whole[r][j]) * size;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 2 * INPUTS) {
            NANO_EVERY for (uint n = 0; n < 32; ++n) acc = fma(parts[lane][n], scales[lane % 2][n], acc);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (lane >= 2 * INPUTS) return;
    y[lane / 2 * shape.rows + first + lane % 2] = shape.square != 0 ? nano_clip(acc) : acc;
}

#define NANO_WIDE(W, code, inputs)                                                                                  \
    template [[host_name("nano_wide_" #code "_" #inputs)]] kernel void nano_coded_wide<W, inputs>(                   \
        device const uchar *, device const uchar *, device float *, constant NanoCodedShape &, uint, uint);

// The same of a down bank by its lines: sixteen SIMD groups answer two bands and deal a row's blocks among themselves. A lane
// has four rows of every line whose column any of the inputs has a code in: behind an activation most have none, and a code
// of nothing adds nothing to a sum of whole numbers. A block with no number has a scale that is none.
template <uint INPUTS>
kernel void nano_coded_lines(device const uchar *matrix [[buffer(0)]],
                             device const uchar *x [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant NanoCodedShape &shape [[buffer(3)]],
                             device const NanoCodedTile *tiles [[buffer(4), function_constant(nano_listed)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint side [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint G = 16;
    threadgroup float4 parts[INPUTS][G][32];
    threadgroup float4 scales[G][32];
    const uint blocks = shape.width / 32;
    const uint r0 = 128 * group.x + 4 * lane;
    const uint place = r0 % 64;
    // the column whose codes the lane's line holds
    const uint column = lane / 2 + 16 * (lane & 1);
    uint input[INPUTS];
    uint slot[INPUTS];
    uint count;
    if (nano_listed) {
        device const NanoCodedTile &tile = tiles[shape.first + group.y];
        matrix += tile.expert * shape.matrix;
        count = max(tile.count, shape.skips) - shape.skips;
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
            slot[j] = tile.slot[min(shape.skips + j, 7u)];
            input[j] = (shape.picks == 1 ? slot[j] : slot[j] / 10) * blocks;
        }
    } else {
        const uint start = group.y * INPUTS;
        count = shape.count - start;
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
            slot[j] = start + j;
            input[j] = min(slot[j], shape.count - 1) * blocks;
        }
    }
    matrix += r0 / 64 * blocks * 1088;
    float4 acc = 0.0f;
    for (uint turn = 0; turn < blocks; turn += G) {
        const uint b = turn + side;
        device const uchar *lines = matrix + b * 1088;
        // the column of this lane's line, of every input
        short own[INPUTS];
        float size[INPUTS];
        short some = 0;
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
            if (nano_listed) {
                own[j] = ((device const short *)x)[(input[j] + b) * 32 + column];
                size[j] = ((device const float *)(x + shape.sizes))[input[j] + b];
            } else {
                const float v = ((device const float *)x)[(input[j] + b) * 32 + column];
                const NanoCodedBlock coded = nano_coded_block(simd_max(as_type<uint>(v) & 0x7fffffffu));
                own[j] = short(nano_coded_four(float4(v), coded.back).x);
                size[j] = coded.scale;
            }
            some |= own[j];
        }
        uint living = simd_or(some != 0 ? 1u << lane : 0u);
        const uint4 e = uint4(*(device const packed_uchar4 *)(lines + 1024 + place));
        const uint4 power = select(select(e << 23, uint4(0x7fc00000u), e == 255), uint4(0x00400000u), e == 0);
        float4 sum[INPUTS];
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) sum[j] = 0.0f;
        while (living != 0) {
            // four lines a turn, those past the last one taken by nothing
            uint at[4];
            float some_of[4];
            ushort codes[4];
            NANO_EVERY for (uint i = 0; i < 4; ++i) {
                some_of[i] = living != 0 ? 1.0f : 0.0f;
                at[i] = living != 0 ? ctz(living) : at[0];
                living &= living - 1;
                codes[i] = *(device const ushort *)(lines + 32 * at[i] + place / 2);
            }
            NANO_EVERY for (uint i = 0; i < 4; ++i) {
                const ushort4 digits = ushort4(codes[i]) << ushort4(12, 8, 4, 0);
                const ushort4 bits = (digits & ushort4(0x8000)) | ((digits >> 3) & ushort4(0x0e00));
                const float4 whole = float4(as_type<half4>(bits) * 32768.0h);
                NANO_EVERY for (uint j = 0; j < INPUTS; ++j) {
                    sum[j] = fma(whole, some_of[i] * float(simd_broadcast(own[j], ushort(at[i]))), sum[j]);
                }
            }
        }
        NANO_EVERY for (uint j = 0; j < INPUTS; ++j) parts[j][side][lane] = sum[j] * size[j];
        scales[side][lane] = 0.5f * as_type<float4>(power);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (side < INPUTS) {
            NANO_EVERY for (uint s = 0; s < G; ++s) acc = fma(parts[side][s][lane], scales[s][lane], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (side >= INPUTS || side >= count) return;
    NANO_EVERY for (uint i = 0; i < 4; ++i) {
        y[slot[side] * shape.rows + r0 + i] = shape.square != 0 ? nano_clip(acc[i]) : acc[i];
    }
}

#define NANO_LINES(inputs)                                                                                          \
    template [[host_name("nano_lines_" #inputs)]] kernel void nano_coded_lines<inputs>(                              \
        device const uchar *, device const uchar *, device float *, constant NanoCodedShape &,                       \
        device const NanoCodedTile *, uint2, uint, uint);

// ---- many input rows -----------------------------------------------------------

// BM halves of BM / 2 input rows by BN rows of Q8_0, bytes by bytes into 32 bits, G SIMD groups together.
template <typename W, uint BM, uint BN, uint G>
kernel void nano_coded_many(device const uchar *matrix [[buffer(0)]],
                            device const uchar *codes [[buffer(1)]],
                            device float *y [[buffer(2)]],
                            constant NanoCodedShape &shape [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]]) {
    constexpr uint OWN = BM * BN / (G * 32);
    const uint blocks = shape.width / 32;
    const uint r0 = group.x * BN;
    const uint t0 = group.y * (BM / 2);
    const uint stride = W::next(blocks);
    device const uchar *base = matrix + W::start(r0, blocks);
    device const uchar *stands = matrix + W::codes(r0, blocks);
    device const float *sizes = (device const float *)(codes + shape.sizes) + t0 * blocks;
    constexpr auto operation = matmul2d_descriptor(BM, BN, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<operation, execution_simdgroups<G>> unit;
    using Codes = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;
    Codes rows((device int8_t *)(codes + t0 * 2 * shape.width), dextents<int32_t, 2>(int(shape.width), int(BM)),
               array<int32_t, 2>{1, int(shape.width)});
    const auto extent = dextents<int32_t, 2>(32, int(BN));
    const auto steps = array<int32_t, 2>{1, int(stride)};
    Codes head((device int8_t *)stands, extent, steps);
    auto slice = rows.slice(0, 0);
    auto sums = unit.template get_destination_cooperative_tensor<decltype(slice), decltype(head), int32_t>();
    // eight answers a step: four matrix rows of token t, then the same four of token t + 8
    float acc[OWN / 2];
    ushort token[OWN / 8], row[OWN / 8];
    NANO_EVERY for (uint e = 0; e < OWN / 8; ++e) {
        const auto at = sums.get_multidimensional_index(8 * e);
        row[e] = ushort(at[0]);
        token[e] = ushort(at[1] / 16 * 8 + at[1] % 16);
        NANO_EVERY for (uint i = 0; i < 4; ++i) acc[4 * e + i] = 0.0f;
    }
    for (uint b = 0; b < blocks; ++b) {
        device const uchar *run = W::unit(base, b);
        Codes stored((device int8_t *)W::unit(stands, b), extent, steps);
        auto block = rows.slice(int(32 * b), 0);
        unit.run(block, stored, sums);
        NANO_EVERY for (uint e = 0; e < OWN / 8; ++e) {
            const float size = sizes[token[e] * blocks + b];
            NANO_EVERY for (uint i = 0; i < 4; ++i) {
                const float whole = fma(float(sums[8 * e + i]), 256.0f, float(sums[8 * e + 4 + i]));
                const uint r = row[e] + i;
                const float scale = W::step(run + r * stride, b, r0 + r).scale;
                acc[4 * e + i] = fma(whole * size, scale, acc[4 * e + i]);
            }
        }
    }
    NANO_EVERY for (uint e = 0; e < OWN / 8; ++e) {
        const uint t = t0 + token[e];
        if (t >= shape.count) continue;
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const float sum = acc[4 * e + i];
            y[t * shape.rows + r0 + row[e] + i] = shape.square != 0 ? nano_clip(sum) : sum;
        }
    }
}

#define NANO_MANY(W, code, bm, bn, g)                                                                               \
    template [[host_name("nano_many_" #code "_" #bm "_" #bn "_" #g)]] kernel void nano_coded_many<W, bm, bn, g>(     \
        device const uchar *, device const uchar *, device float *, constant NanoCodedShape &, uint2);
// The matrix's codes of a tile: where they lie, or sixteen or thirty-two columns the SIMD group decoded.
#define NANO_CODED_TENSOR(name, run, part)                                                                          \
    Codes name(nano_coded_handle<Handle, W::decoded>(run, decoded + 4 * (part)), extent, steps)

template <typename H, bool DECODED>
inline H nano_coded_handle(device const uchar *run, threadgroup char4 *decoded) {
    if constexpr (DECODED) return (H)decoded;
    else return (H)run;
}

// The same with the blocks of a row dealt to the threadgroup's S SIMD groups, each with an operation of its own: block
// S i + side of a turn of S TURN. Its parts wait in threadgroup memory and every thread chains its own answers of the
// turn in order, so a tile waits for one S-th of its blocks behind one another.
// A listed tile's rows lie in a band of their own, the tile's. A type no unit reads is decoded for the tile's input rows, a
// block at a time, and one with scales of sixteen columns runs so many.
template <typename W, uint BM, uint BN, uint S, uint TURN>
kernel void nano_coded_split(device const uchar *matrix [[buffer(0)]],
                             device const uchar *codes [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant NanoCodedShape &shape [[buffer(3)]],
                             device const NanoCodedTile *tiles [[buffer(4), function_constant(nano_listed)]],
                             device const uchar *book [[buffer(5), function_constant(nano_booked)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint side [[simdgroup_index_in_threadgroup]],
                             uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint OWN = BM * BN / 32;
    constexpr uint INPUTS = BM / 2;
    constexpr uint ANSWERS = INPUTS * BN;
    constexpr uint CHAINS = (ANSWERS + 32 * S - 1) / (32 * S);
    constexpr uint STEPS = S * TURN;
    constexpr uint COLUMNS = W::grouped ? 16 : 32;
    threadgroup float parts[ANSWERS * STEPS];
    threadgroup float scales[BN * STEPS];
    threadgroup int2 groups[W::grouped ? BN * S : 1];
    threadgroup char4 held[W::decoded ? BN * 8 * S : 1];
    const uint lane = tid & 31;
    const uint blocks = shape.width / 32;
    const uint stride = W::next(blocks);
    const uint r0 = group.x * BN;
    const uint t0 = group.y * INPUTS;
    device const uchar *literals = nano_booked ? book : matrix;
    if (nano_listed) matrix += tiles[shape.first + group.y].expert * shape.matrix;
    device const uchar *base = matrix + W::start(r0, blocks);
    device const uchar *stands = matrix + W::codes(r0, blocks);
    device const float *sizes = (device const float *)(codes + shape.sizes) + t0 * blocks;
    constexpr auto operation =
        matmul2d_descriptor(BM, BN, COLUMNS, false, !W::lines, false, matmul2d_descriptor::mode::multiply);
    matmul2d<operation, execution_simdgroup> unit;
    using Rows = tensor<device typename W::Row, dextents<int32_t, 2>, tensor_inline>;
    using Codes = tensor<typename W::Stored, dextents<int32_t, 2>, tensor_inline>;
    using Handle = typename Codes::data_handle_type;
    device typename W::Row *halves = (device typename W::Row *)codes + t0 * 2 * shape.width;
    Rows rows(halves, dextents<int32_t, 2>(int(shape.width), int(BM)), array<int32_t, 2>{1, int(shape.width)});
    const auto extent =
        W::lines ? dextents<int32_t, 2>(int(BN), int(COLUMNS)) : dextents<int32_t, 2>(int(COLUMNS), int(BN));
    const auto steps = array<int32_t, 2>{1, int(W::steps(stride))};
    threadgroup char4 *decoded = held + side * BN * 8;
    NANO_CODED_TENSOR(head, stands, 0);
    auto slice = rows.slice(0, 0);
    auto sums =
        unit.template get_destination_cooperative_tensor<decltype(slice), decltype(head), typename W::Answer>();
    ushort token[OWN / 8], row[OWN / 8];
    NANO_EVERY for (uint e = 0; e < OWN / 8; ++e) {
        const auto at = sums.get_multidimensional_index(8 * e);
        row[e] = ushort(at[0]);
        token[e] = ushort(at[1] / 16 * 8 + at[1] % 16);
    }
    float acc[CHAINS];
    NANO_EVERY for (uint i = 0; i < CHAINS; ++i) acc[i] = 0.0f;
    for (uint turn = 0; turn < blocks; turn += STEPS) {
        NANO_EVERY for (uint n = 0; n < TURN; ++n) {
            const uint step = S * n + side;
            const uint b = turn + step;
            if (lane < BN) {
                const NanoCodedStep own = W::step(W::unit(base + lane * stride, b), b, r0 + lane);
                scales[lane * STEPS + step] = own.scale * W::share;
                if (W::grouped) groups[lane * S + side] = own.groups;
            }
            if (W::decoded) {
                // sixteen columns of a matrix row
                NANO_EVERY for (uint part = 0; part < BN / 16; ++part) {
                    const uint i = 32 * part + lane;
                    device const uchar *own = W::unit(base + i / 2 * stride, b);
                    NANO_EVERY for (uint q = 0; q < 4; ++q) {
                        const uint at = 4 * (i & 1) + q;
                        decoded[i / 2 * 8 + at] = char4(W::four(own, b, at, literals));
                    }
                }
            }
            if (W::decoded) simdgroup_barrier(mem_flags::mem_threadgroup);
            device const uchar *run = W::decoded ? stands : W::unit(stands, b);
            float upper[OWN / 2], lower[OWN / 2];
            NANO_EVERY for (uint part = 0; part < 32 / COLUMNS; ++part) {
                NANO_CODED_TENSOR(stored, run, part);
                auto block = rows.slice(int(32 * b + COLUMNS * part), 0);
                unit.run(block, stored, sums);
                NANO_EVERY for (uint e = 0; e < OWN / 8; ++e) {
                    NANO_EVERY for (uint i = 0; i < 4; ++i) {
                        const float high = float(sums[8 * e + i]);
                        const float low = float(sums[8 * e + 4 + i]);
                        if (!W::grouped) {
                            upper[4 * e + i] = high;
                            lower[4 * e + i] = low;
                            continue;
                        }
                        // whole numbers of at most 2^24
                        const float by = float(groups[(row[e] + i) * S + side][part]);
                        upper[4 * e + i] = fma(high, by, part == 0 ? 0.0f : upper[4 * e + i]);
                        lower[4 * e + i] = fma(low, by, part == 0 ? 0.0f : lower[4 * e + i]);
                    }
                }
            }
            NANO_EVERY for (uint e = 0; e < OWN / 8; ++e) {
                const float size = sizes[token[e] * blocks + b];
                NANO_EVERY for (uint i = 0; i < 4; ++i) {
                    const float whole = fma(upper[4 * e + i], 256.0f, lower[4 * e + i]);
                    const uint r = row[e] + i;
                    threadgroup float &part = parts[(token[e] * BN + r) * STEPS + step];
                    part = whole * size;
                }
            }
            if (W::decoded && n + 1 < TURN) simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        NANO_EVERY for (uint i = 0; i < CHAINS; ++i) {
            const uint answer = i * 32 * S + tid;
            if (answer >= ANSWERS) continue;
            threadgroup const float *part = parts + answer * STEPS;
            threadgroup const float *scale = scales + answer % BN * STEPS;
            NANO_EVERY for (uint n = 0; n < STEPS; ++n) acc[i] = fma(part[n], scale[n], acc[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (nano_leaves_codes) {
        // a tile's rows are a band of the next product's codes
        NANO_EVERY for (uint i = 0; i < CHAINS; ++i) {
            const uint answer = i * 32 * S + tid;
            if (answer < ANSWERS) parts[answer] = acc[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid >= ANSWERS / 4) return;
        nano_leave(parts, tid, (device uchar *)y, shape.behind, t0 + tid / 8, group.x, shape.rows / 32,
                   shape.square != 0);
        return;
    }
    NANO_EVERY for (uint i = 0; i < CHAINS; ++i) {
        const uint answer = i * 32 * S + tid;
        if (answer >= ANSWERS) continue;
        uint t = t0 + answer / BN;
        if (nano_listed) {
            device const NanoCodedTile &tile = tiles[shape.first + group.y];
            if (answer / BN >= tile.count) continue;
            t = tile.slot[answer / BN];
        } else if (t >= shape.count) {
            continue;
        }
        y[t * shape.rows + r0 + answer % BN] = shape.square != 0 ? nano_clip(acc[i]) : acc[i];
    }
}

#define NANO_SPLIT(W, code, bm, bn, s, turn)                                                                        \
    template [[host_name("nano_split_" #code "_" #bm "_" #bn "_" #s "_" #turn)]] kernel void                         \
    nano_coded_split<W, bm, bn, s, turn>(device const uchar *, device const uchar *, device float *,                 \
                                         constant NanoCodedShape &, device const NanoCodedTile *, device const uchar *, uint2, \
                                         uint, uint);
// The lines of a load's own forms stand behind this text: NanoCoded::compile writes them.
