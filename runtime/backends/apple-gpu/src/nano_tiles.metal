// =============================================================================
// File: nano_tiles.metal
// Description: NemoChonk Nano matrix products over several input rows: one row, shared decodes, the matrix unit.
// Example: compiled by NanoTiles::compile in nano/products.rs, one pipeline an encoding and form.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

// Every fused multiply-add below is written as fma. Nothing else may fuse.
#pragma METAL fp contract(off)

// The GGUF type: 0, 8, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23, 30 or 39, or an order of nano_order.rs, 108, 139 or 239.
constant uint nano_code [[function_constant(0)]];
// Matrix rows a lane sums, or a threadgroup of nano_matrix.
constant uint nano_lane_rows [[function_constant(1)]];
// Input rows a lane sums, or a threadgroup of nano_matrix.
constant uint nano_lane_inputs [[function_constant(2)]];
// The inputs come from a list of expert jobs, not from consecutive rows.
constant uint nano_listing [[function_constant(3)]];
constant bool nano_listed = nano_listing != 0;
constant bool nano_booked = (nano_code >= 16 && nano_code <= 19) ||
                            (nano_code >= 21 && nano_code <= 23);

// Field for field the words NanoTiles::product lays out.
struct NanoBlock {
    uint units;  // 256 columns each
    uint stride; // bytes of a unit
    uint rows;   // of one matrix
    uint base;
    uint matrix; // bytes from one expert's matrix to the next
    uint pitch;  // floats from one answer row to the next
    uint count;  // input rows, where they are consecutive
    uint first;  // the first tile, where they are listed
    uint picks;  // listed inputs: slots an input row feeds, 1 where a slot is its own input
    uint square; // the clipped squared activation on every answer
};

// Up to eight jobs of one expert. A slot is an input row times ten plus the
// expert's place in that row's gate order.
struct NanoTile {
    uint expert;
    uint count;
    uint slot[8];
};

// The clipped squared activation: 16 tanh(sum / 16) squared, and zero for a sum below zero. A sum that is no number stays
// none, where Metal's max(0, sum) answers zero and the row would go on as if it held numbers.
inline float nano_positive_square(float sum) {
    const float a = 16.0f * precise::tanh((sum <= 0.0f ? 0.0f : sum) * (1.0f / 16.0f));
    return a * a;
}

// A K block starts at an even byte, so no wider element may be loaded.
inline uint nano_word(device const uchar *p) {
    return as_type<uint>(ushort2(*(device const packed_ushort2 *)p));
}

// Four bytes below 128 as floats, less a bias, all exact: a byte placed under
// this exponent is the half 1024 plus its value.
inline float4 nano_codes(uint bytes, half bias) {
    const half2 even = as_type<half2>((bytes & 0x00ff00ffu) | 0x64006400u) - bias;
    const half2 odd = as_type<half2>(((bytes >> 8) & 0x00ff00ffu) | 0x64006400u) - bias;
    return float4(half4(even.x, odd.x, even.y, odd.y));
}

// What a lane keeps of half a K unit: 128 columns, 16 of them its own.
struct NanoHalf {
    uint a;
    uint c;
    uint t;
    float4 s;
    float4 m;
};

inline NanoHalf nano_half(device const uchar *p, uint h, uint k) {
    NanoHalf half_unit;
    const uint codes = nano_code == 14 ? 0 : nano_code == 13 ? 48 : 16;
    half_unit.a = nano_word(p + codes + 64 * h + 4 * k);
    half_unit.c = nano_word(p + codes + 64 * h + 32 + 4 * k);
    half_unit.t = 0;
    half_unit.m = float4(0.0f);
    if (nano_code == 14) {
        const float scale = float(*(device const half *)(p + 208));
        const ushort4 pairs = ushort4(*(device const packed_ushort4 *)(p + 192 + 8 * h));
        const ushort side = k < 4 ? 8 : 0;
        half_unit.t = nano_word(p + 128 + 32 * h + 4 * k);
        half_unit.s = scale * float4(short4(pairs << side) >> 8);
        return half_unit;
    }
    // Eight six-bit multipliers, then eight minima, llama.cpp's packing.
    const float scale = float(*(device const half *)p);
    const float least = float(*(device const half *)(p + 2));
    const uint wide = nano_word(p + 4);
    const uint deep = nano_word(p + 8);
    const uint tail = nano_word(p + 12);
    const uint scales = h == 0 ? wide & 0x3f3f3f3fu
                               : (tail & 0x0f0f0f0fu) | ((wide >> 2) & 0x30303030u);
    const uint minima = h == 0 ? deep & 0x3f3f3f3fu
                               : ((tail >> 4) & 0x0f0f0f0fu) | ((deep >> 2) & 0x30303030u);
    half_unit.s = scale * nano_codes(scales, 1024.0h);
    half_unit.m = -(least * nano_codes(minima, 1024.0h));
    if (nano_code == 13) half_unit.t = nano_word(p + 16 + 4 * k) >> (4 * h);
    return half_unit;
}

// Four weights of round i of that half.
inline float4 nano_half_round(thread const NanoHalf &half_unit, uint i) {
    if (nano_code == 14) {
        // Low digits of both words, then their high digits.
        const uint word = ((i & 1) == 0 ? half_unit.a : half_unit.c) >> (i < 2 ? 0 : 4);
        const uint codes = word & 0x0f0f0f0fu;
        const uint t = half_unit.t;
        const uint upper = i == 0 ? t << 4 : i == 1 ? t << 2 : i == 2 ? t : t >> 2;
        return half_unit.s[i] * nano_codes(codes | (upper & 0x30303030u), 1056.0h);
    }
    // Both digits of the first word, then both of the second.
    uint q = ((i < 2 ? half_unit.a : half_unit.c) >> ((i & 1) == 0 ? 0 : 4)) & 0x0f0f0f0fu;
    if (nano_code == 13) q |= (half_unit.t << (4 - i)) & 0x10101010u;
    return fma(nano_codes(q, 1024.0h), float4(half_unit.s[i]), float4(half_unit.m[i]));
}

// The matrices nano_order.rs lays: bands of 64 rows, a block of 32 columns of all of them behind the other.
constant bool nano_laid = nano_code == 108 || nano_code == 139 || nano_code == 239;
constant uint NANO_BAND_BLOCK = 64 * (nano_code == 108 ? 34 : 17);

// Where matrix row `row` begins behind a matrix's first byte, and how far its next 256 columns are. Of a bank turned by
// columns and of a matrix in tiles every row of a band begins where the band does, and nano_round takes its place there.
inline uint nano_begins(uint row, uint units, uint stride) {
    if (!nano_laid) return row * units * stride;
    return row / 64 * units * 8 * NANO_BAND_BLOCK + (nano_code == 139 ? row % 64 * 17 : 0);
}

inline uint nano_next(uint stride) { return nano_laid ? 8 * NANO_BAND_BLOCK : stride; }

// The lane's four weights of 32 columns, for every encoding that is no K block.
// b counts them inside a unit, and `place` is the row's in its band.
inline float4 nano_round(device const uchar *p, uint b, uint k, uint place, device const uchar *book) {
    if (nano_code == 0) return float4(*(device const packed_float4 *)(p + 128 * b + 16 * k));
    if (nano_code == 30) {
        const ushort4 high = ushort4(*(device const packed_ushort4 *)(p + 64 * b + 8 * k));
        return as_type<float4>(uint4(high) << 16);
    }
    if (nano_code == 8) {
        device const uchar *block = p + 34 * b;
        const char4 q = char4(*(device const packed_char4 *)(block + 2 + 4 * k));
        return float(*(device const half *)block) * float4(q);
    }
    if (nano_code == 108) {
        // the scales of the band's four blocks, then its rows' codes, a row's four blocks side by side
        device const uchar *tile = p + 4 * NANO_BAND_BLOCK * (b / 4);
        const char4 q = char4(*(device const packed_char4 *)(tile + 512 + 128 * place + 32 * (b % 4) + 4 * k));
        return float(((device const half *)tile)[64 * (b % 4) + place]) * float4(q);
    }
    if (nano_code == 239) {
        // a line of 32 bytes a column, two rows a byte, columns c and 16 + c beside one another, then the scales
        device const uchar *lines = p + NANO_BAND_BLOCK * b;
        device const uchar *own = lines + 256 * (k & 3) + 32 * (k / 4) + place / 2;
        const ushort4 codes = ushort4(own[0], own[64], own[128], own[192]) >> (4 * (place & 1));
        const ushort4 bits = ((codes & 8) << 12) | ((codes & 7) << 9);
        const uint e = lines[1024 + place];
        const uint power = e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : (e << 23);
        return float4(as_type<half4>(bits) * 16384.0h) * as_type<float>(power);
    }
    if (nano_code == 39 || nano_code == 139) {
        // Columns 0 to 15 are the low digits of the sixteen bytes. Three
        // magnitude bits on a half's exponent are the digit times 2^-14, the
        // subnormal half of digit 1 included.
        device const uchar *block = p + (nano_laid ? NANO_BAND_BLOCK : 17) * b;
        const uchar4 pairs = uchar4(*(device const packed_uchar4 *)(block + 1 + 4 * (k & 3)));
        const uint2 placed = as_type<uint2>(ushort4(pairs)) << (k < 4 ? 12 : 8);
        const uint2 bits = (placed & 0x80008000u) | ((placed >> 3) & 0x0e000e00u);
        const half4 digit = as_type<half4>(bits) * 16384.0h;
        const uint e = block[0];
        const uint power = e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : (e << 23);
        return float4(digit) * as_type<float>(power);
    }
    const float d = float(*(device const half *)p);
    device const uchar *literals = book + 4224;
    if (nano_code == 23) {
        // Six bits of a scale, low digits apart from the high pairs, then the low digits of sixteen bytes and their
        // high ones.
        const uint high = (uint(p[2 + (b >> 2)]) >> (2 * (b & 3))) & 3;
        const uint low = (uint(p[4 + (b >> 1)]) >> (4 * (b & 1))) & 15;
        const uint codes = nano_word(p + 8 + 16 * b + 4 * (k & 3)) >> (k & 4);
        const uint4 at = (uint4(codes) >> uint4(0, 8, 16, 24)) & 15;
        const char4 value = char4(as_type<char>(literals[at.x]), as_type<char>(literals[at.y]),
                                  as_type<char>(literals[at.z]), as_type<char>(literals[at.w]));
        return (d * float(int(low | high << 4) - 32)) * float4(value);
    }
    if (nano_code != 18 && nano_code != 21) {
        // A literal is eight neighbouring columns, the lane's four one half of the block's literal l.
        const uint l = k >> 1;
        uint index, multiplier, signs = 0;
        bool up = false;
        if (nano_code == 16) {
            const uint word = nano_word(p + 6 + 8 * b);
            index = p[2 + 8 * b + l];
            multiplier = word >> 28;
            signs = book[4096 + ((word >> (7 * l)) & 127)];
        } else if (nano_code == 17) {
            const uint word = *(device const ushort *)(p + 2 + 8 * b + 2 * l);
            index = word & 511;
            multiplier = (uint(p[66 + b]) >> (2 * (l & 2))) & 15;
            signs = book[4096 + (word >> 9)];
        } else if (nano_code == 22) {
            index = uint(p[2 + 4 * b + l]) | ((uint(p[66 + b]) >> (2 * l)) & 3) << 8;
            multiplier = (uint(p[74 + b]) >> (2 * (l & 2))) & 15;
            signs = p[34 + 4 * b + l];
        } else {
            const uint word = *(device const ushort *)(p + 34 + 2 * b);
            index = uint(p[2 + 4 * b + l]) | ((word >> (3 * l)) & 7) << 8;
            multiplier = (word >> 12) & 7;
            up = (word & 0x8000) == 0;
        }
        const uchar4 value = uchar4(*(device const packed_uchar4 *)(literals + 8 * index + 4 * (k & 1)));
        const float scale = d * float(2 * multiplier + 1);
        if (nano_code == 19) return scale * (float4(as_type<char4>(value)) + (up ? 0.125f : -0.125f));
        const bool4 negative = (uint4(signs >> (4 * (k & 1))) & uint4(1, 2, 4, 8)) != 0;
        return scale * select(float4(0.125f), float4(-0.125f), negative) * float4(value);
    }
    // IQ3_XXS and IQ3_S. A literal of the book is four neighbouring columns,
    // and column group j is this lane's. The book is 256 lane words of 16
    // bytes, 128 sign masks and the literals, as packed_lanes::compile lays it.
    const uint j = 8 * b + k;
    uint index = p[2 + j];
    uint multiplier;
    uint signs;
    float factor;
    if (nano_code == 18) {
        const uint word = nano_word(p + 66 + 4 * b);
        multiplier = word >> 28;
        signs = book[4096 + ((word >> (7 * (k >> 1))) & 127)];
        factor = 0.25f;
    } else {
        index |= ((uint(p[66 + b]) >> k) & 1) << 8;
        multiplier = (uint(p[106 + (b >> 1)]) >> (4 * (b & 1))) & 15;
        signs = p[74 + (j >> 1)];
        factor = 1.0f;
    }
    signs >>= 4 * (k & 1);
    const uchar4 value = uchar4(*(device const packed_uchar4 *)(literals + 4 * index));
    const bool4 negative = (uint4(signs) & uint4(1, 2, 4, 8)) != 0;
    const float scale = d * float(2 * multiplier + 1);
    return scale * select(float4(factor), float4(-factor), negative) * float4(value);
}

// ---- one matrix row a lane group ----------------------------------------------

// A row of the answer is 32 sums, one for each column index modulo 32, each a
// chain of one fma a column in column order, then sums at distances 16, 8, 4, 2
// and 1. A lane decodes four neighbouring weights once and adds them to its sums
// of its input rows. No sum sees another input row, so neither the pass's size
// nor the form of the product can change an answer.
kernel void nano_block_product(device const uchar *raw [[buffer(0)]],
                               device const float4 *x [[buffer(1)]],
                               device float *y [[buffer(2)]],
                               constant NanoBlock &shape [[buffer(3)]],
                               device const NanoTile *tiles [[buffer(4), function_constant(nano_listed)]],
                               device const uchar *book [[buffer(5), function_constant(nano_booked)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const bool k_block = nano_code == 12 || nano_code == 13 || nano_code == 14;
    const uint k = lane & 7;
    const uint first = (4 * group.x + (lane >> 3)) * nano_lane_rows;
    const uint wide = 64 * shape.units;

    // Where each input row starts and each answer goes. A tile's inputs past
    // its count repeat a listed one, or walk rows the room holds. Neither
    // writes anything.
    uint from[8];
    uint to[8];
    uint count;
    uint base = shape.base;
    if (nano_listed) {
        device const NanoTile &tile = tiles[shape.first + group.y];
        base += tile.expert * shape.matrix;
        count = tile.count;
        #pragma unroll
        for (uint j = 0; j < nano_lane_inputs; ++j) {
            const uint slot = tile.slot[j];
            from[j] = slot / shape.picks * wide + k;
            to[j] = slot * shape.pitch;
        }
    } else {
        const uint start = group.y * nano_lane_inputs;
        count = shape.count - start;
        #pragma unroll
        for (uint j = 0; j < nano_lane_inputs; ++j) {
            from[j] = (start + j) * wide + k;
            to[j] = (start + j) * shape.pitch;
        }
    }

    device const uchar *p[4];
    uint place[4];
    #pragma unroll
    for (uint r = 0; r < nano_lane_rows; ++r) {
        // A lane past the last row repeats that row and writes nothing.
        const uint row = min(first + r, shape.rows - 1);
        p[r] = raw + base + nano_begins(row, shape.units, shape.stride);
        place[r] = row % 64;
    }
    float4 sum[16];
    #pragma unroll
    for (uint i = 0; i < nano_lane_rows * nano_lane_inputs; ++i) sum[i] = float4(0.0f);

    for (uint n = 0; n < shape.units; ++n) {
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            NanoHalf halves[4];
            if (k_block) {
                #pragma unroll
                for (uint r = 0; r < nano_lane_rows; ++r) halves[r] = nano_half(p[r], h, k);
            }
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                float4 w[4];
                #pragma unroll
                for (uint r = 0; r < nano_lane_rows; ++r) {
                    if (k_block) {
                        w[r] = nano_half_round(halves[r], i);
                    } else {
                        w[r] = nano_round(p[r], 4 * h + i, k, place[r], nano_booked ? book : raw);
                    }
                }
                const uint column = 64 * n + 32 * h + 8 * i;
                #pragma unroll
                for (uint j = 0; j < nano_lane_inputs; ++j) {
                    const float4 v = x[from[j] + column];
                    #pragma unroll
                    for (uint r = 0; r < nano_lane_rows; ++r) {
                        const uint at = r * nano_lane_inputs + j;
                        sum[at] = fma(w[r], v, sum[at]);
                    }
                }
            }
        }
        #pragma unroll
        for (uint r = 0; r < nano_lane_rows; ++r) p[r] += nano_next(shape.stride);
    }

    #pragma unroll
    for (uint r = 0; r < nano_lane_rows; ++r) {
        #pragma unroll
        for (uint j = 0; j < nano_lane_inputs; ++j) {
            // Distances 16, 8 and 4 cross lanes, 2 and 1 stay in the lane.
            float4 total = sum[r * nano_lane_inputs + j];
            total += simd_shuffle_xor(total, ushort(4));
            total += simd_shuffle_xor(total, ushort(2));
            total += simd_shuffle_xor(total, ushort(1));
            const float2 pair = total.xy + total.zw;
            if (k == 0 && first + r < shape.rows && j < count) {
                float answer = pair.x + pair.y;
                if (shape.square != 0) answer = nano_positive_square(answer);
                y[to[j] + first + r] = answer;
            }
        }
    }
}

// ---- one decode for several input rows ----------------------------------------

// A row of the answer is nano_block_product's in every bit: 32 sums, one for
// each column index modulo 32, each a chain of one fma a column in column
// order, then sums at distances 16, 8, 4, 2 and 1. There a lane held four
// neighbouring sums, and read an input row's four floats for every four fmas.
// Here a lane holds one sum of each answer, so a loaded float serves every
// matrix row of the group and a decoded weight every input row.

// One SIMD group a threadgroup, four matrix rows and 1 to 8 input rows: one
// answer a lane. Past 40 to 42 sums the compiler moves them to a stack.

// One round of 32 columns: this lane's weight of each row, its float of each
// input row, and their fmas.
inline void nano_shared_round(threadgroup const float *weights, device const float *x,
                              thread const uint *from, uint column, uint round,
                              thread float *sum) {
    float w[4];
    #pragma unroll
    for (uint r = 0; r < 4; ++r) w[r] = weights[256 * r + 32 * round];
    #pragma unroll
    for (uint j = 0; j < nano_lane_inputs; ++j) {
        const float v = x[from[j] + column + 32 * round];
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint at = r * nano_lane_inputs + j;
            sum[at] = fma(w[r], v, sum[at]);
        }
    }
}

kernel void nano_shared_four(device const uchar *raw [[buffer(0)]],
                             device const float *x [[buffer(1)]],
                             device float *y [[buffer(2)]],
                             constant NanoBlock &shape [[buffer(3)]],
                             device const NanoTile *tiles [[buffer(4), function_constant(nano_listed)]],
                             device const uchar *book [[buffer(5), function_constant(nano_booked)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    // 256 columns of four matrix rows.
    threadgroup float4 plane[256];
    const bool k_block = nano_code == 12 || nano_code == 13 || nano_code == 14;
    const uint first = group.x * 4;
    const uint own = group.y;
    const uint wide = 256 * shape.units;

    // Where this lane's column of each input row starts. A tile's inputs past
    // its count repeat a listed one, or walk rows the room holds. Neither
    // writes anything. The tiles of one threadgroup name one expert.
    uint from[8];
    uint count;
    uint base = shape.base;
    if (nano_listed) {
        device const NanoTile &tile = tiles[shape.first + own];
        base += tile.expert * shape.matrix;
        count = tile.count;
        #pragma unroll
        for (uint j = 0; j < nano_lane_inputs; ++j) {
            // Slots an input row feeds are ten or one. A division by a number
            // the compiler knows is a multiplication.
            const uint slot = tile.slot[j];
            from[j] = (shape.picks == 1 ? slot : slot / 10) * wide + lane;
        }
    } else {
        const uint start = own * nano_lane_inputs;
        count = start < shape.count ? shape.count - start : 0;
        #pragma unroll
        for (uint j = 0; j < nano_lane_inputs; ++j) from[j] = (start + j) * wide + lane;
    }

    // Eight lanes decode a unit of one row, four columns a lane and round.
    const uint k = lane & 7;
    const uint down = lane >> 3;
    // A row past the last one repeats it, and its answers are not written.
    const uint row = min(first + down, shape.rows - 1);
    device const uchar *p = raw + base + nano_begins(row, shape.units, shape.stride);
    float sum[32];
    #pragma unroll
    for (uint i = 0; i < 32; ++i) sum[i] = 0.0f;
    threadgroup const float *weights = reinterpret_cast<threadgroup const float *>(plane) + lane;

    for (uint n = 0; n < shape.units; ++n) {
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            threadgroup float4 *out = plane + 32 * (2 * down + h) + k;
            NanoHalf half_unit;
            if (k_block) half_unit = nano_half(p, h, k);
            #pragma unroll
            for (uint i = 0; i < 4; ++i) {
                if (k_block) {
                    out[8 * i] = nano_half_round(half_unit, i);
                } else {
                    out[8 * i] = nano_round(p, 4 * h + i, k, row % 64, nano_booked ? book : raw);
                }
            }
        }
        p += nano_next(shape.stride);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint b = 0; b < 8; ++b) nano_shared_round(weights, x, from, 256 * n, b, sum);
        // The next unit's weights replace these once every lane has read them.
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The butterfly over two sums at a time. Both lanes of a pair would hold
    // the same number, so one keeps the first sum's and the other the second's.
    // A sum with no partner stays in both.
    uint held = 4 * nano_lane_inputs;
    #pragma unroll
    for (ushort d = 16; d != 0; d >>= 1) {
        const bool upper = (lane & d) != 0;
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            if (2 * i < held) {
                const float a = sum[2 * i];
                const float b = 2 * i + 1 < held ? sum[2 * i + 1] : a;
                sum[i] = (upper ? b : a) + simd_shuffle_xor(upper ? a : b, d);
            }
        }
        held = (held + 1) / 2;
    }
    // Which sum a lane is left with: its number's five bits in reverse.
    const uint at = reverse_bits(lane) >> 27;
    const uint r = at / nano_lane_inputs;
    const uint j = at % nano_lane_inputs;
    if (at < 4 * nano_lane_inputs && j < count && first + r < shape.rows) {
        float answer = sum[0];
        if (shape.square != 0) answer = nano_positive_square(answer);
        const uint slot = nano_listed ? tiles[shape.first + own].slot[j] : own * nano_lane_inputs + j;
        y[slot * shape.pitch + first + r] = answer;
    }
}

// ---- the matrix unit -----------------------------------------------------------

// A row of the answer is nano_block_product's in every bit: 32 sums, one for
// each column index modulo 32, each a chain of one fma a column in column
// order, then sums at distances 16, 8, 4, 2 and 1. A chain takes eight columns
// of a unit of 256, which is the inner dimension of an 8 by 8 product: eight
// matrix rows by the unit's eight rounds, times those rounds by eight input
// rows, is one step of 64 chains of one column residue.
//
// The shared kernel loads twelve floats a lane for every 32 fmas, 96 for 256.
// Here the unit hands a lane's floats to the others.
//
// Metal does not say in which order the unit adds the eight products, nor that
// each is one fma onto the accumulator. NanoTiles::compile asks the device both
// and refuses the model by name where the bits are not the chain's.

// The same half of a K unit from its third round on: rounds 2 and 3 of the half
// are rounds 0 and 1 of the answer. nano_half_round masks what the shifts drag
// along.
inline NanoHalf nano_half_later(thread const NanoHalf &half_unit, bool later) {
    NanoHalf own = half_unit;
    if (nano_code == 14) {
        const uint past = later ? 4 : 0;
        own.a = half_unit.a >> past;
        own.c = half_unit.c >> past;
        own.t = half_unit.t >> past;
    } else {
        own.a = later ? half_unit.c : half_unit.a;
        own.t = half_unit.t >> (later ? 2 : 0);
    }
    own.s.xy = later ? half_unit.s.zw : half_unit.s.xy;
    own.m.xy = later ? half_unit.m.zw : half_unit.m.xy;
    return own;
}

// Every loop of the tile over registers is unrolled whole. The bounds are
// function constants, and under a bare `#pragma unroll` the native code of every
// form but 16 by 8 states 1.3 to 5.4 KB of scratch memory. Those forms ran 1.5 to
// 10 times slower a row. Unrolled whole, none states any.
#define NANO_WHOLE _Pragma("clang loop unroll(full)")

// **A few input rows by a matrix of plain values**, BF16 or F32, one SIMD group a matrix row and a residue a lane: the chain and the pairs of the other
// kernels. The rounds are unrolled by six. A lane that waits for each of its loads runs three times as long, and one with
// more under way runs out of registers. An input row past the last one repeats it, and its answers are not written.
kernel void nano_plain_rows(device const uchar *raw [[buffer(0)]],
                           device const float *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant NanoBlock &shape [[buffer(3)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *own = raw + shape.base + group.x * shape.units * shape.stride;
    device const ushort *halves = reinterpret_cast<device const ushort *>(own) + lane;
    device const float *wholes = reinterpret_cast<device const float *>(own) + lane;
    const uint start = group.y * nano_lane_inputs;
    uint from[4];
    float sum[4];
    NANO_WHOLE
    for (uint j = 0; j < nano_lane_inputs; ++j) {
        from[j] = 256 * shape.units * min(start + j, shape.count - 1) + lane;
        sum[j] = 0.0f;
    }
    _Pragma("clang loop unroll_count(6)")
    for (uint n = 0; n < 8 * shape.units; ++n) {
        const float weight = nano_code == 0 ? wholes[32 * n] : as_type<float>(uint(halves[32 * n]) << 16);
        NANO_WHOLE
        for (uint j = 0; j < nano_lane_inputs; ++j) sum[j] = fma(weight, x[from[j] + 32 * n], sum[j]);
    }
    NANO_WHOLE
    for (uint j = 0; j < nano_lane_inputs; ++j) {
        float answer = sum[j];
        NANO_WHOLE
        for (ushort d = 16; d != 0; d >>= 1) answer += simd_shuffle_xor(answer, d);
        if (shape.square != 0) answer = nano_positive_square(answer);
        if (lane == 0 && start + j < shape.count) y[(start + j) * shape.pitch + group.x] = answer;
    }
}

// **One job of a bank turned by columns**, by the lines its codes lie in: the chain and the pairs of nano_block_product.
// There a lane loads every code as a byte of its own. Here a word has one column's codes of eight neighbouring rows, a
// lane four columns, and a word's shift and masks place the codes of two rows. The loads of four blocks are under way
// before the first is waited for: one block at a time took 62 us where four take 43 and eight, out of registers, 78.
constant uint nano_ahead = 4;
kernel void nano_line_rows(device const uchar *raw [[buffer(0)]],
                           device const float4 *x [[buffer(1)]],
                           device float *y [[buffer(2)]],
                           constant NanoBlock &shape [[buffer(3)]],
                           device const NanoTile *tiles [[buffer(4), function_constant(nano_listed)]],
                           uint2 group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint k = lane & 7;
    const uint first = 8 * (4 * group.x + (lane >> 3));
    const uint place = first % 64;
    device const NanoTile &tile = tiles[shape.first + group.y];
    device const float4 *own = x + (shape.picks == 1 ? tile.slot[0] : tile.slot[0] / 10) * 64 * shape.units + k;
    device const uchar *band = raw + shape.base + tile.expert * shape.matrix + nano_begins(first, shape.units, 0);
    // columns c and 16 + c stand beside one another
    device const uint *codes = reinterpret_cast<device const uint *>(band + 256 * (k & 3) + 32 * (k / 4) + place / 2);
    device const uchar4 *scales = reinterpret_cast<device const uchar4 *>(band + 1024 + place);
    // of a column, the rows 0 to 3 and 4 to 7
    float4 sum[4][2];
    NANO_WHOLE
    for (uint c = 0; c < 4; ++c) sum[c][0] = sum[c][1] = 0.0f;
    for (uint b = 0; b < 8 * shape.units; b += nano_ahead) {
        float4 v[nano_ahead];
        uint word[nano_ahead][4];
        uchar4 size[nano_ahead][2];
        NANO_WHOLE
        for (uint n = 0; n < nano_ahead; ++n) {
            const uint at = NANO_BAND_BLOCK / 4 * (b + n);
            NANO_WHOLE
            for (uint c = 0; c < 4; ++c) word[n][c] = codes[at + 16 * c];
            size[n][0] = scales[at];
            size[n][1] = scales[at + 1];
            v[n] = own[8 * (b + n)];
        }
        NANO_WHOLE
        for (uint n = 0; n < nano_ahead; ++n) {
            float4 power[2];
            NANO_WHOLE
            for (uint i = 0; i < 2; ++i) {
                // nano_round's: 2^-127 and no number have the same bit beside their exponents
                const uint4 e = uint4(size[n][i]);
                power[i] = as_type<float4>(e << 23 | select(uint4(0), uint4(0x00400000u), e == 0 || e == 255));
            }
            NANO_WHOLE
            for (uint c = 0; c < 4; ++c) {
                // nano_round's digits: those of rows r and 4 + r end the halves of one word
                const uint4 placed = uint4(word[n][c]) << uint4(12, 8, 4, 0);
                const uint4 bits = (placed & 0x80008000u) | ((placed >> 3) & 0x0e000e00u);
                const half2 r0 = as_type<half2>(bits.x), r1 = as_type<half2>(bits.y);
                const half2 r2 = as_type<half2>(bits.z), r3 = as_type<half2>(bits.w);
                const float4 low = float4(half4(r0.x, r1.x, r2.x, r3.x) * 16384.0h) * power[0];
                const float4 high = float4(half4(r0.y, r1.y, r2.y, r3.y) * 16384.0h) * power[1];
                sum[c][0] = fma(low, float4(v[n][c]), sum[c][0]);
                sum[c][1] = fma(high, float4(v[n][c]), sum[c][1]);
            }
        }
    }
    NANO_WHOLE
    for (uint i = 0; i < 2; ++i) {
        // Distances 16, 8 and 4 cross lanes, 2 and 1 stay in the lane.
        float4 total[4];
        NANO_WHOLE
        for (uint c = 0; c < 4; ++c) {
            total[c] = sum[c][i];
            total[c] += simd_shuffle_xor(total[c], ushort(4));
            total[c] += simd_shuffle_xor(total[c], ushort(2));
            total[c] += simd_shuffle_xor(total[c], ushort(1));
        }
        const float4 answer = (total[0] + total[2]) + (total[1] + total[3]);
        if (k != 0) continue;
        NANO_WHOLE
        for (uint r = 0; r < 4; ++r) {
            y[tile.slot[0] * shape.pitch + first + 4 * i + r] =
                shape.square != 0 ? nano_positive_square(answer[r]) : answer[r];
        }
    }
}

// Input tiles of a band. Consecutive rows are taken a band of input tiles at a
// time with the matrix rows running across it, so a stored row is read from
// memory once a band and not once a tile. Only which threadgroup computes a
// tile moves (nax_gemm_run's NAX_TILE_BAND, for tiles an eighth as tall).
constant uint nano_band = 4;

// Eight SIMD groups a threadgroup. Group `side` owns the residues 4 side to
// 4 side + 3, so all of them read the same cache lines and none waits for
// another before the last sums.
kernel void nano_matrix(device const uchar *raw [[buffer(0)]],
                        device const float4 *x [[buffer(1)]],
                        device float *y [[buffer(2)]],
                        constant NanoBlock &shape [[buffer(3)]],
                        device const NanoTile *tiles [[buffer(4), function_constant(nano_listed)]],
                        device const uchar *book [[buffer(5), function_constant(nano_booked)]],
                        uint2 place_in_grid [[threadgroup_position_in_grid]],
                        uint side [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 boxes[1024];
    const bool k_block = nano_code == 12 || nano_code == 13 || nano_code == 14;
    const uint tall = nano_lane_rows / 8;
    const uint broad = nano_lane_inputs / 8;

    // Listed tiles keep the grid's order: neighbours name other experts.
    uint2 group = place_in_grid;
    if (!nano_listed) {
        const uint over = (shape.rows + nano_lane_rows - 1) / nano_lane_rows;
        const uint deep = (shape.count + nano_lane_inputs - 1) / nano_lane_inputs;
        const uint linear = group.y * over + group.x;
        const uint band = linear / (over * nano_band);
        const uint within = linear % (over * nano_band);
        const uint height = min(nano_band, deep - band * nano_band);
        group = uint2(within / height, band * nano_band + within % height);
    }

    // What a lane holds of an 8 by 8 matrix: two neighbours of one row.
    const uint down = ((lane >> 4) << 2) | ((lane >> 1) & 3);
    const uint across = (((lane >> 3) & 1) << 2) | ((lane & 1) << 1);
    // The rounds behind those two columns of the left matrix, always of one
    // half of a unit, and behind that row of the right one.
    const uint begun = across;
    const uint next = across + 1;

    // Where this lane's four columns of its two input rows start in each block
    // of eight. A tile's inputs past its count repeat a listed one, or walk rows
    // the room holds. Neither writes anything. The records of one tile name one
    // expert.
    const uint record = nano_listed ? shape.first + group.y * broad : 0;
    const uint start = group.y * nano_lane_inputs;
    const uint wide = 64 * shape.units;
    uint from[4][2];
    NANO_WHOLE
    for (uint j = 0; j < broad; ++j) {
        NANO_WHOLE
        for (uint e = 0; e < 2; ++e) {
            uint row = start + 8 * j + across + e;
            if (nano_listed) {
                // Slots an input row feeds are ten or one. A division by a
                // number the compiler knows is a multiplication.
                const uint slot = tiles[record + j].slot[across + e];
                row = shape.picks == 1 ? slot : slot / 10;
            }
            from[j][e] = row * wide + 8 * down + side;
        }
    }
    uint base = shape.base;
    if (nano_listed) base += tiles[record].expert * shape.matrix;
    const uint first = group.x * nano_lane_rows + down;
    device const uchar *p[4];
    uint band[4];
    NANO_WHOLE
    for (uint t = 0; t < tall; ++t) {
        // A row past the last one repeats it, and its answers are not written.
        const uint row = min(first + 8 * t, shape.rows - 1);
        p[t] = raw + base + nano_begins(row, shape.units, shape.stride);
        band[t] = row % 64;
    }

    // Four residues of each block, one accumulator each.
    simdgroup_float8x8 sum[16];
    NANO_WHOLE
    for (uint i = 0; i < 4 * tall * broad; ++i) sum[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint n = 0; n < shape.units; ++n) {
        float4 w[4][2];
        NANO_WHOLE
        for (uint t = 0; t < tall; ++t) {
            if (k_block) {
                const NanoHalf whole = nano_half(p[t], begun >> 2, side);
                const NanoHalf own = nano_half_later(whole, (begun & 2) != 0);
                w[t][0] = nano_half_round(own, 0);
                w[t][1] = nano_half_round(own, 1);
            } else {
                w[t][0] = nano_round(p[t], begun, side, band[t], nano_booked ? book : raw);
                w[t][1] = nano_round(p[t], next, side, band[t], nano_booked ? book : raw);
            }
            p[t] += nano_next(shape.stride);
        }
        float4 v[4][2];
        NANO_WHOLE
        for (uint j = 0; j < broad; ++j) {
            v[j][0] = x[from[j][0] + 64 * n];
            v[j][1] = x[from[j][1] + 64 * n];
        }
        NANO_WHOLE
        for (uint q = 0; q < 4; ++q) {
            simdgroup_float8x8 right[4];
            NANO_WHOLE
            for (uint j = 0; j < broad; ++j) {
                right[j].thread_elements()[0] = v[j][0][q];
                right[j].thread_elements()[1] = v[j][1][q];
            }
            NANO_WHOLE
            for (uint t = 0; t < tall; ++t) {
                simdgroup_float8x8 left;
                left.thread_elements()[0] = w[t][0][q];
                left.thread_elements()[1] = w[t][1][q];
                NANO_WHOLE
                for (uint j = 0; j < broad; ++j) {
                    const uint at = 4 * (t * broad + j) + q;
                    simdgroup_multiply_accumulate(sum[at], left, right[j], sum[at]);
                }
            }
        }
    }

    // Each item is four neighbouring sums of one answer.
    const uint items = 2 * tall * broad;
    float4 held[8];
    NANO_WHOLE
    for (uint i = 0; i < tall * broad; ++i) {
        held[2 * i] = float4(sum[4 * i].thread_elements()[0], sum[4 * i + 1].thread_elements()[0],
                             sum[4 * i + 2].thread_elements()[0], sum[4 * i + 3].thread_elements()[0]);
        held[2 * i + 1] = float4(sum[4 * i].thread_elements()[1], sum[4 * i + 1].thread_elements()[1],
                                 sum[4 * i + 2].thread_elements()[1], sum[4 * i + 3].thread_elements()[1]);
    }
    // Distances 16, 8 and 4 cross SIMD groups. Of a pair one keeps the first
    // half of its items and the other the second, and each hands over the rest.
    // An item with no partner stays in both. The box a SIMD group has read is
    // its own from then on: nobody else reads or writes it before the next
    // barrier, so one barrier a distance is enough.
    uint kept = items;
    uint box = side;
    NANO_WHOLE
    for (uint d = 4; d != 0; d >>= 1) {
        const bool upper = (side & d) != 0;
        const uint given = kept > 1 ? kept / 2 : 1;
        const uint above = kept > 1 ? kept / 2 : 0;
        NANO_WHOLE
        for (uint i = 0; i < given; ++i) {
            boxes[128 * box + 32 * i + lane] = upper ? held[i] : held[above + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        box ^= d;
        NANO_WHOLE
        for (uint i = 0; i < given; ++i) {
            const float4 mine = upper ? held[above + i] : held[i];
            held[i] = mine + boxes[128 * box + 32 * i + lane];
        }
        kept = given;
    }

    // The item a SIMD group is left with. Where there are fewer than eight, the
    // first group of those that hold one writes it.
    const uint item = side * items / 8;
    const bool writes = side * items % 8 == 0;
    const uint t = item / 2 / broad;
    const uint j = item / 2 % broad;
    const uint place = across + (item & 1);
    const uint row = first + 8 * t;
    uint slot = start + 8 * j + place;
    bool counted = slot < shape.count;
    if (nano_listed) {
        slot = tiles[record + j].slot[place];
        counted = place < tiles[record + j].count;
    }
    if (writes && counted && row < shape.rows) {
        // Distances 2 and 1 stay in the lane.
        const float2 pair = held[0].xy + held[0].zw;
        float answer = pair.x + pair.y;
        if (shape.square != 0) answer = nano_positive_square(answer);
        y[slot * shape.pitch + row] = answer;
    }
}
