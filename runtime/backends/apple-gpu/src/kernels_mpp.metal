// =============================================================================
// File: kernels_mpp.metal
// Description: Prefill products on the Apple matrix units (Metal Performance Primitives `matmul2d`): a block-quantised weight tile is dequantised to half in threadgroup memory and multiplied with the half input, read straight from device memory, the sums kept in float; and the float-to-half pass that makes that input.
// Example: compiled after kernels.metal, which supplies the block helpers and `GemmParams` it uses.
// =============================================================================

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// A threadgroup computes MPP_TILE_M tokens by MPP_TILE_N weight rows. K is walked in chunks of
// MPP_KC: the chunk's weights are dequantised to half into threadgroup memory and one `matmul2d`
// accumulates their product with the input's chunk into a cooperative tensor held in registers;
// the tile is stored once at the end, clipped to the output's real extents. Measured on the M5 Max
// (a 27B's shapes, 512 and 2048 tokens): 128 x 64 x 128 with eight SIMD groups holds 44-49 TFLOPS
// where the simdgroup kernel holds 6.4; 64 x 64, 128 x 128 and a 256-token tile were slower.
// The production kernel is `nax_gemm_h` below (MLX's qmm_nax layout), 59 TFLOPS at 128 x 64 x 128
// with a 4 x 2 SIMD group grid; `mpp_gemm_h` is the earlier one-operation-per-threadgroup form.
#ifndef MPP_TILE_M
#define MPP_TILE_M 128
#define MPP_TILE_N 64
#define MPP_KC 128
#define MPP_SIMDGROUPS 8
#endif
constant uint MPP_THREADS = MPP_SIMDGROUPS * 32;

constant uint MPP_FORMAT_Q4K = 0;
constant uint MPP_FORMAT_Q6K = 1;
constant uint MPP_FORMAT_Q8STEP = 2;
constant uint MPP_FORMAT_AFFINE = 3;
constant uint MPP_FORMAT_BF16 = 4;
constant uint MPP_FORMAT_MXFP4 = 5;
constant uint MPP_FORMAT_NVFP4 = 6;
constant uint MPP_FORMAT_Q5K = 7;
// The file's `Q4_0` as stored (Gemma 4's matrices): a 256-element step is eight 18-byte blocks, each a half scale `d`
// then sixteen bytes whose low nibbles are its elements 0-15 and high nibbles 16-31; a weight is `half(q - 8) * d`,
// rounded to half as the Q8 step's `half(q - 128) * scale` and the K-quants' `q * scale - min` are.
constant uint MPP_FORMAT_Q40 = 8;
// Row-major half-precision weights as the file stores them (Gemma 4's per-layer model projection): 512 bytes a
// 256-element step, each weight itself.
constant uint MPP_FORMAT_F16 = 9;
constant uint Q40_STEP_BYTES = 144;
constant uint F16_STEP_BYTES = 512;

// **An affine chunk's eight codes** (MLX 2-8 bit, `BITS` bytes a chunk, code j at bit `j * BITS`): the chunk read as
// words (a chunk of a 2-, 4- or 8-bit step lies on its own width, every step on 8 bytes), and code j taken out of a
// 32-bit word wherever the chunk or its half fits in one. Every reader of the affine step takes its codes through these
// two, so each reads the same integers.
template <uint BITS>
inline ulong affine_chunk(device const uchar *p) {
    if (BITS == 2) {
        return ulong(*(device const ushort *)p);
    }
    if (BITS == 4) {
        return ulong(*(device const uint *)p);
    }
    if (BITS == 8) {
        const uint2 pair = *(device const uint2 *)p;
        return ulong(pair.x) | (ulong(pair.y) << 32);
    }
    ulong packed = 0;
    _Pragma("unroll") for (uint c = 0; c < BITS; ++c) {
        packed |= ulong(p[c]) << (8 * c);
    }
    return packed;
}

template <uint BITS>
inline uint affine_code(ulong packed, uint j) {
    if (8 * BITS <= 32) {
        return (uint(packed) >> (j * BITS)) & ((1u << BITS) - 1u);
    }
    if (BITS == 8) {
        return j < 4 ? (uint(packed) >> (8 * j)) & 255u : (uint(packed >> 32) >> (8 * (j - 4))) & 255u;
    }
    return uint((packed >> (j * BITS)) & ((1ul << BITS) - 1ul));
}

// **An affine product's weight** (the prompt product `nax_affine_gemm_t` and the decode tile `nax_decode_affine_t`, one
// definition for both): `fma(half(code), scale, bias)` in half, the scale and bias of `f32` rounded to half first, as
// MLX dequantises (the owner's approval of 2026-12-07, the coordinator's choice of 2026-12-08). The gather and the lone
// decode row (`vec_decode_affine_lone_row_t`) keep their `f32` weights.
inline half affine_weight(uint code, half scale, half bias) { return fma(half(code), scale, bias); }

// One item dequantises 64 elements (Q4_K: a group of one row, the low nibbles of its 32 bytes
// being sub-block 2g and the high nibbles 2g + 1, so each byte is read once) or 32 (Q6_K: a
// quarter of a half of one row). MPP_KC / 64 or MPP_KC / 32 items a row.
template <uint Format>
inline void mpp_stage(threadgroup half *staged, device const uchar *weights, uint row, uint rows,
                      uint k0, uint blocks_per_row, uint shift, uint item,
                      uint kc = MPP_KC, uint ld = MPP_KC, uint bits = 0, uint group = 0) {
    constexpr uint span = (Format == MPP_FORMAT_Q4K || Format == MPP_FORMAT_Q5K) ? 64 : 32;
    uint r = item / (kc / span);
    uint part = item % (kc / span);
    uint absolute_row = row + r;
    threadgroup half *destination = staged + r * ld + part * span;
    if (absolute_row >= rows) {
        for (uint c = 0; c < span; ++c) {
            destination[c] = half(0.0f);
        }
        return;
    }
    uint k = k0 + part * span;
    uint block = k / 256;
    uint offset = k % 256;
    if (Format == MPP_FORMAT_Q40) {
        // One 18-byte block: its half scale, then the codes, read as half-words (a block lies on an even byte).
        device const uchar *source =
            weights + block_offset(absolute_row, block, blocks_per_row, Q40_STEP_BYTES, shift) + 18 * (offset / 32);
        const half d = as_type<half>(*(device const ushort *)source);
        device const ushort *codes = (device const ushort *)(source + 2);
        for (uint i = 0; i < 8; ++i) {
            // a code pair's nibbles under a half's exponent, two a half2 (the decode tile's form): `0x6400 | n` is the
            // half 1024 + n, less 1032 the exact n - 8, times d the rounding of `half(int(n) - 8) * d`
            const uint pair = codes[i];
            const uint low = (pair & 0x000Fu) | ((pair & 0x0F00u) << 8);
            const uint high = ((pair >> 4) & 0x000Fu) | ((pair & 0xF000u) << 4);
            const half2 lo = (as_type<half2>(low | 0x64006400u) - half2(1032.0h)) * d;
            const half2 hi = (as_type<half2>(high | 0x64006400u) - half2(1032.0h)) * d;
            destination[2 * i] = lo.x;
            destination[2 * i + 1] = lo.y;
            destination[16 + 2 * i] = hi.x;
            destination[16 + 2 * i + 1] = hi.y;
        }
        return;
    }
    if (Format == MPP_FORMAT_F16) {
        device const half4 *source = (device const half4 *)(
            weights + block_offset(absolute_row, block, blocks_per_row, F16_STEP_BYTES, shift) + 2 * offset);
        for (uint i = 0; i < 8; ++i) {
            *(threadgroup half4 *)(destination + 4 * i) = source[i];
        }
        return;
    }
    if (Format == MPP_FORMAT_Q4K) {
        device const uchar *source =
            weights + block_offset(absolute_row, block, blocks_per_row, Q4K_BLOCK_BYTES, shift);
        uint group = offset / 64;
        uchar2 low_scale_min = q4k_scale_min(source + 4, 2 * group);
        uchar2 high_scale_min = q4k_scale_min(source + 4, 2 * group + 1);
        float d = q4k_half(source);
        float dmin = q4k_half(source + 2);
        half low_scale = half(d * float(low_scale_min.x));
        half low_min = half(dmin * float(low_scale_min.y));
        half high_scale = half(d * float(high_scale_min.x));
        half high_min = half(dmin * float(high_scale_min.y));
        device const uchar4 *quants = (device const uchar4 *)(source + 16 + 32 * group);
        for (uint i = 0; i < 8; ++i) {
            uchar4 bytes = quants[i];
            half4 low = half4(bytes & uchar4(15));
            half4 high = half4(bytes >> 4);
            *(threadgroup half4 *)(destination + 4 * i) = low * low_scale - low_min;
            *(threadgroup half4 *)(destination + 32 + 4 * i) = high * high_scale - high_min;
        }
    } else if (Format == MPP_FORMAT_Q5K) {
        // Q5_K: a Q4_K group (low nibbles sub-block 2g, high nibbles 2g + 1) with the fifth bit of
        // each value in `qh` (32 bytes at 16; bit 2g for the low sub-block, 2g + 1 for the high one);
        // the nibbles are at 48. The same formula as `q5_k_gemv_f32`: (nibble + 16 * bit) * scale - min.
        device const uchar *source =
            weights + block_offset(absolute_row, block, blocks_per_row, Q5K_BLOCK_BYTES, shift);
        uint group = offset / 64;
        uchar2 low_scale_min = q4k_scale_min(source + 4, 2 * group);
        uchar2 high_scale_min = q4k_scale_min(source + 4, 2 * group + 1);
        float d = q4k_half(source);
        float dmin = q4k_half(source + 2);
        half low_scale = half(d * float(low_scale_min.x));
        half low_min = half(dmin * float(low_scale_min.y));
        half high_scale = half(d * float(high_scale_min.x));
        half high_min = half(dmin * float(high_scale_min.y));
        device const uchar4 *quants = (device const uchar4 *)(source + 48 + 32 * group);
        device const uchar4 *fifths = (device const uchar4 *)(source + 16);
        for (uint i = 0; i < 8; ++i) {
            uchar4 bytes = quants[i];
            uchar4 fifth = fifths[i];
            half4 low = half4(bytes & uchar4(15)) + half4((fifth >> (2 * group)) & uchar4(1)) * 16.0h;
            half4 high = half4(bytes >> 4) + half4((fifth >> (2 * group + 1)) & uchar4(1)) * 16.0h;
            *(threadgroup half4 *)(destination + 4 * i) = low * low_scale - low_min;
            *(threadgroup half4 *)(destination + 32 + 4 * i) = high * high_scale - high_min;
        }
    } else if (Format >= MPP_FORMAT_BF16 && Format <= MPP_FORMAT_NVFP4) {
        // 32 elements of a resident BF16, MXFP4 or NVFP4 step, each the value the one decode the
        // vector products use (`fp_step_weight`) gives, read here as words. Each is exact in half precision: a BF16 value in
        // half's range, an E2M1 code under an E8M0 scale in 104..=128 (the range the transcoder
        // admits) or under an E4M3 group scale.
        constexpr uint fp = Format >= MPP_FORMAT_BF16 && Format <= MPP_FORMAT_NVFP4 ? Format - MPP_FORMAT_BF16 : 0;
        device const uchar *source =
            weights + block_offset(absolute_row, block, blocks_per_row, FP_STEP_BYTES[fp], shift);
        if (Format == MPP_FORMAT_BF16) {
            // **Eight elements a 16-byte run** (`fp_step_weight`'s BF16 layout): elements e0 .. e0 + 7 of a step (e0 a
            // multiple of 8) are the run at 256 * ((e0 / 8) % 2) + 16 * (e0 / 16), stored in the order 0, 2, 1, 3, 4, 6,
            // 5, 7, so word w of the run holds two elements, its low half the first. Each element is widened to float
            // and rounded to half exactly as the scalar walk does, so the stage writes the same halves.
            #pragma unroll
            for (uint run = 0; run < 4; ++run) {
                const uint e0 = offset + 8 * run;
                const uint4 words = *(device const uint4 *)(source + 256 * ((e0 / 8) % 2) + 16 * (e0 / 16));
                const uint4 low = words << 16;
                const uint4 high = words & 0xFFFF0000u;
                *(threadgroup half4 *)(destination + 8 * run) = half4(
                    half(as_type<float>(low.x)), half(as_type<float>(low.y)),
                    half(as_type<float>(high.x)), half(as_type<float>(high.y)));
                *(threadgroup half4 *)(destination + 8 * run + 4) = half4(
                    half(as_type<float>(low.z)), half(as_type<float>(low.w)),
                    half(as_type<float>(high.z)), half(as_type<float>(high.w)));
            }
        } else {
            // The same weights, read as words: a group of 16 elements is two 32-bit code words
            // (elements 0-7 and 8-15), a nibble of each being a byte's low or high four codes. A
            // code is placed under a half exponent (`(n & 7) << 9` is its magnitude times 2^-14)
            // and meets its scale, carried as `scale * 2^14` in float: the product is the one
            // `fp_step_weight` rounds to half.
            constexpr uint codes_at = Format == MPP_FORMAT_MXFP4 ? 8 : 16;
#if !defined(MXFP4_STAGE_SCALAR)
            // **MXFP4, two codes a 32-bit word in half**: a code's half `code * 2^-14` (exact, a subnormal half for the
            // codes of magnitude 0.5) is built in a 16-bit lane, two lanes a word (`(n & 7) << 9` the magnitude,
            // `(n & 8) << 12` the sign), and meets the scale carried as `2^(e - 127) * 2^14` in half in one `half2`
            // multiply. For every `e` of the relay's `MXFP4_EXACT_SCALES` (104..=128) that scale is a normal half
            // (exponent field `e - 98`, 6..=30) and the product is the weight, exact in half (the comment above), so the
            // multiply writes the bits the float multiply rounded to half wrote. **The range is the relay's contract, not
            // the shader's**: the producer's `relay_mxfp4_step` refuses every other scale byte at load
            // (`an_mxfp4_block_with_an_inexact_scale_is_refused`), so no resident holds one and the shader checks none.
            // On the device: `the_mxfp4_stage_writes_the_scalar_bits_for_every_code_and_scale` (the scalar walk,
            // `MXFP4_STAGE_SCALAR`, bit for bit) and the open-time `selftest::mxfp4_stage`, which refuses a device that
            // flushes or rounds a subnormal half. The stage reads no layout define, so every layout class stages the
            // same halves.
            if (Format == MPP_FORMAT_MXFP4) {
                const half scale_h = as_type<half>(ushort((uint(source[offset / 32]) - 98u) << 10));
                #pragma unroll
                for (uint gi = 0; gi < 2; ++gi) {
                    const uint g = offset / 16 + gi;
                    #pragma unroll
                    for (uint h = 0; h < 2; ++h) {
                        const uint word = *(device const uint *)(source + codes_at + 64 * h + 4 * g);
                        #pragma unroll
                        for (uint q = 0; q < 2; ++q) {
                            // bytes 0..3 of `nibbles` are elements 4q .. 4q + 3; elements 4q, 4q + 1 go to the lanes
                            // of `p01`, 4q + 2, 4q + 3 to those of `p23`
                            const uint nibbles = (word >> (4 * q)) & 0x0F0F0F0Fu;
                            const uint p01 = (nibbles & 0xFFu) | ((nibbles & 0xFF00u) << 8);
                            const uint p23 = ((nibbles >> 16) & 0xFFu) | ((nibbles >> 8) & 0xFF0000u);
                            const uint b01 = ((p01 & 0x00070007u) << 9) | ((p01 & 0x00080008u) << 12);
                            const uint b23 = ((p23 & 0x00070007u) << 9) | ((p23 & 0x00080008u) << 12);
                            *(threadgroup half4 *)(destination + gi * 16 + 8 * h + 4 * q) =
                                half4(as_type<half2>(b01) * scale_h, as_type<half2>(b23) * scale_h);
                        }
                    }
                }
                return;
            }
#endif
            #pragma unroll
            for (uint gi = 0; gi < 2; ++gi) {
                const uint g = offset / 16 + gi;
                const float scale = Format == MPP_FORMAT_MXFP4
                    ? as_type<float>(uint(source[offset / 32]) << 23)
                    : ue4m3_value(uint(source[g]));
                const float scale_f = scale * 16384.0f;
                #pragma unroll
                for (uint h = 0; h < 2; ++h) {
                    const uint word = *(device const uint *)(source + codes_at + 64 * h + 4 * g);
                    #pragma unroll
                    for (uint q = 0; q < 2; ++q) {
                        const uint nibbles = (word >> (4 * q)) & 0x0F0F0F0Fu;
                        half4 four;
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            const uint n = (nibbles >> (8 * j)) & 15u;
                            const ushort bits = ushort(((n & 7u) << 9) | ((n & 8u) << 12));
                            four[j] = half(float(as_type<half>(bits)) * scale_f);
                        }
                        *(threadgroup half4 *)(destination + gi * 16 + 8 * h + 4 * q) = four;
                    }
                }
            }
        }
    } else if (Format == MPP_FORMAT_Q8STEP) {
        // One 32-wide sub-block of a 272-byte step: its half scale, then its values XOR 0x80.
        device const uchar *source =
            weights + block_offset(absolute_row, block, blocks_per_row, Q8_STEP_BYTES, shift);
        uint s = offset / 32;
        half scale = half(q4k_half(source + 2 * s));
        device const uchar4 *quants = (device const uchar4 *)(source + 16 + 32 * s);
        for (uint i = 0; i < 8; ++i) {
            half4 value = half4(short4(quants[i]) - short4(128));
            *(threadgroup half4 *)(destination + 4 * i) = value * scale;
        }
    } else {
        device const uchar *source =
            weights + block_offset(absolute_row, block, blocks_per_row, Q6K_BLOCK_BYTES, shift);
        uint h = offset / 128;
        uint quarter = (offset % 128) / 32;
        device const packed_uchar4 *low = (device const packed_uchar4 *)(source + 64 * h + (quarter % 2) * 32);
        device const packed_uchar4 *high = (device const packed_uchar4 *)(source + 128 + 32 * h);
        device const char *scales = (device const char *)(source + 192);
        float d = q4k_half(source + 208);
        half scale0 = half(d * float(scales[8 * h + 2 * quarter]));
        half scale1 = half(d * float(scales[8 * h + 2 * quarter + 1]));
        for (uint i = 0; i < 8; ++i) {
            uchar4 l = uchar4(low[i]);
            uchar4 hi = uchar4(high[i]);
            uchar4 nibble = quarter < 2 ? (l & uchar4(15)) : (l >> 4);
            uchar4 top = ((hi >> (2 * quarter)) & uchar4(3)) << 4;
            uchar4 quant = nibble | top;
            half4 value = half4(short4(quant) - short4(32));
            half scale = i < 4 ? scale0 : scale1;
            *(threadgroup half4 *)(destination + 4 * i) = value * scale;
        }
    }
}

template <uint Format>
kernel void mpp_gemm_h(device const uchar *weights [[buffer(0)]],
                       device half *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant GemmParams &params [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint thread_index [[thread_index_in_threadgroup]]) {
    threadgroup half staged_weights[MPP_TILE_N * MPP_KC];

    uint first_row = tile.x * MPP_TILE_N;
    uint first_token = tile.y * MPP_TILE_M;
    uint columns = params.columns;
    uint blocks_per_row = columns / 256;
    constexpr uint span = (Format == MPP_FORMAT_Q4K || Format == MPP_FORMAT_Q5K) ? 64 : 32;

    constexpr auto descriptor = matmul2d_descriptor(
        MPP_TILE_M, MPP_TILE_N, MPP_KC, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroups<MPP_SIMDGROUPS>> op;

    array<int32_t, 2> input_strides = {1, int32_t(columns)};
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tensor_input(
        input, dextents<int32_t, 2>(int32_t(columns), int32_t(params.tokens)), input_strides);
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tensor_b(
        staged_weights, dextents<int32_t, 2>(MPP_KC, MPP_TILE_N));
    auto tensor_a0 = tensor_input.slice(0, first_token);
    auto accumulator = op.get_destination_cooperative_tensor<decltype(tensor_a0), decltype(tensor_b), float>();
    for (uint i = 0; i < accumulator.get_capacity(); ++i) {
        accumulator[i] = 0.0f;
    }

    for (uint k0 = 0; k0 < columns; k0 += MPP_KC) {
#ifndef MPP_NO_STAGE
        for (uint item = thread_index; item < MPP_TILE_N * (MPP_KC / span); item += MPP_THREADS) {
            mpp_stage<Format>(staged_weights, weights, first_row, params.rows, k0,
                              blocks_per_row, params.group_shift, item);
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tensor_a = tensor_input.slice(k0, first_token);
#ifndef MPP_NO_MATMUL
        op.run(tensor_a, tensor_b, accumulator);
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *base = output + ulong(first_token) * params.rows + first_row;
    tensor<device float, dextents<int32_t, 2>, tensor_inline> tensor_c(
        base,
        dextents<int32_t, 2>(int32_t(min(uint(MPP_TILE_N), params.rows - first_row)),
                             int32_t(min(uint(MPP_TILE_M), params.tokens - first_token))),
        array<int32_t, 2>{1, int32_t(params.rows)});
    accumulator.store(tensor_c);
}

#define MPP_GEMM_INSTANCE(name, format)                                                           \
    template [[host_name(name)]] kernel void mpp_gemm_h<format>(                                  \
        device const uchar *weights [[buffer(0)]], device half *input [[buffer(1)]],              \
        device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],            \
        uint2 tile [[threadgroup_position_in_grid]],                                              \
        uint thread_index [[thread_index_in_threadgroup]]);

MPP_GEMM_INSTANCE("mpp_q4_k_gemm_h", MPP_FORMAT_Q4K)
MPP_GEMM_INSTANCE("mpp_q6_k_gemm_h", MPP_FORMAT_Q6K)

// `output[i] = half(input[i])` for `count` values: the half copy of a projection's input.
kernel void f32_to_f16(device const float4 *input [[buffer(0)]],
                       device half4 *output [[buffer(1)]],
                       constant uint &quads [[buffer(2)]],
                       uint index [[thread_position_in_grid]]) {
    if (index < quads) {
        output[index] = half4(input[index]);
    }
}

// `gated_silu_f32` and `f32_to_f16` in one pass: the activation is written as float (the products
// that read floats) and as the half copy the matrix-unit down product reads, the same bits the two
// kernels give in turn.
kernel void gated_silu_f16(device const float *gate [[buffer(0)]],
                           device const float *up [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           device half *copy [[buffer(3)]],
                           constant uint &count [[buffer(4)]],
                           uint index [[thread_position_in_grid]]) {
    if (index < count) {
        float g = gate[index];
        float value = (g / (1.0f + exp(-g))) * up[index];
        output[index] = value;
        copy[index] = half(value);
    }
}

// `mxfp4_qdq_f32` and `f32_to_f16` in one pass: each block of 32 activations is quantized in place
// (the f32 row stays what the in-place kernel leaves, for the products that read it) and its half
// copy is written beside it, the same bits the two kernels give in turn.
kernel void mxfp4_qdq_f16(device float *values [[buffer(0)]],
                          device half *copy [[buffer(1)]],
                          constant uint &blocks [[buffer(2)]],
                          uint element [[thread_position_in_grid]]) {
    if (element / 32 < blocks) {
        const float quantized = qdq_lane(values[element]);
        values[element] = quantized;
        copy[element] = half(quantized);
    }
}

constant uint NAX_SIMD_GROUPS = 4;

// Four E4M3 codes of a cache row at `column` as halves, each the code's value times the row's
// scale in float and then rounded. **The decode is a shift, not a branch** (an FP8 cache's prompt
// attention spent 8.7 of its 20.4 s at 32K decoding, evidence/TF-P02-104/
// apple-fp8-cache-decode-20261125.md): a code's seven magnitude bits placed at a half's bit 7 (its
// sign at bit 15) are a half of the code's value divided by 2^8, the subnormals included (an E4M3
// exponent field of e is a half exponent field of e, whose bias is 8 more), so the half times 256
// in float is the code's value exactly, as `e4m3_to_float` gives it, and the product with the
// scale and its rounding are the same bits (`fp8_cache_tests::a_shifted_code_is_the_e4m3_value`).
inline half4 fp8_half4(Fp8Ref ref, uint column) {
    const uint word = *(device const uint *)(ref.p + column);
    const ushort4 codes = ushort4(as_type<uchar4>(word));
    const half4 shifted = as_type<half4>(ushort4(((codes & ushort(0x80)) << 8) | ((codes & ushort(0x7F)) << 7)));
    return half4((float4(shifted) * 256.0f) * ref.scale);
}

// ---------------------------------------------------------------------------------------------
// The attention: ONE summation order for every row, whatever carries it.
//
// A row attending over `positions` cache positions cuts them into chunks of CHUNK_POSITIONS from
// position 0 (a property of the position alone). Each chunk is computed by `chunk_scores` /
// `chunk_values` below, on the matrix units, from the chunk's own maximum: S = Q K^T (16 x 16 x D
// steps in head-dimension order), P = exp2(S * scale - chunk maximum) rounded to half, the chunk
// denominator l summed in one fixed order, O = P V (two 32-position sub-blocks, sixteen keys a
// step). The chunks of a row are then merged strictly in order by `merge_chunk` and the sum is
// divided by the merged denominator once.
//
//   attention_prefill_paged_*: a SIMD group owns sixteen query rows of one head and walks the
//     chunks in order, merging in registers (the prompt, any number of rows).
//   attention_chunk_partials_paged_* + attention_chunk_combine_f32: a SIMD group owns the (up to
//     eight) query heads of a KV head as its sixteen rows and computes ONE chunk of ONE row; the
//     combine merges a row's chunk records in order. Parallel over chunks, for the rows of a decode
//     or verify pass.
// Both run the same chunk functions and the same merge, so a row has the same bits whichever of
// them computed it, alone or among others, as a prompt token or as a step.
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// **Hand-mapped fragments and the device's own layout.** The kernels below keep their operands and
// results in registers placed as `hand_place` says (lane `fm`, `fn`, runs of four). Where the
// device's cooperative tensors are laid out so (`MATRIX_HAND_LAYOUT`, asked of the device at open),
// a fragment is copied element by element; where they are not, it goes through the SIMD group's
// scratch: each lane writes its values at their (reduction position, row) and reads its own
// elements of the tensor from there. Everything else, the sums across lanes included, stays as
// written, so the results are the same bits on every layout.
// ---------------------------------------------------------------------------------------------
#ifndef MATRIX_HAND_LAYOUT
#define MATRIX_HAND_LAYOUT 1
#endif
// Whether the attention's scores take 32 dimensions an op: set at open by `wide_steps_of`, only where the unit was
// measured to give two 16-wide steps' sums from one 32-wide op.
#ifndef MATRIX_WIDE_STEPS
#define MATRIX_WIDE_STEPS 0
#endif
// Whether the 8-token decode tiles are compiled: set at open by `narrow_tile_of`.
#ifndef MATRIX_NARROW_TILE
#define MATRIX_NARROW_TILE 0
#endif
// Whether the affine decode tile of 16 weight rows is compiled: set at open by `short_tile_of`.
#ifndef MATRIX_SHORT_TILE
#define MATRIX_SHORT_TILE 0
#endif

constant uint OPERAND_A16 = 0;
constant uint OPERAND_A32 = 1;
constant uint OPERAND_B16 = 2;
constant uint OPERAND_B32 = 3;
constant uint OPERAND_C = 4;
// A value operand of 32 keys (`split_attend`'s P V op, not transposed): its first coordinate the column, its second the
// key, the elements of keys 16 .. 31 after those of keys 0 .. 15.
constant uint OPERAND_V32 = 5;

// Where the hand layout puts element `e` of an operand: (first coordinate, second coordinate).
inline uint2 hand_place(uint kind, uint e, uint fm, uint fn) {
    const uint j = e & 3;
    const uint ri = (e >> 2) & 1;
    const uint top = e >> 3;
    switch (kind) {
        case OPERAND_A16:
            return uint2(fn + j, fm + 8 * ri);
        case OPERAND_A32:
            return uint2(16 * top + fn + j, fm + 8 * ri);
        case OPERAND_B16:
            return uint2(fn + j, 16 * top + fm + 8 * ri);
        case OPERAND_B32:
            return uint2(16 * (top >> 1) + fn + j, 16 * (top & 1) + fm + 8 * ri);
        case OPERAND_V32:
            return uint2(16 * (top & 1) + fn + j, 16 * (top >> 1) + fm + 8 * ri);
        default:
            return uint2(16 * top + fn + j, fm + 8 * ri);
    }
}

// A SIMD group's scratch for the exchange: 1024 halves and 512 floats; empty where the layout is
// the hand layout.
struct Exchange {
    threadgroup half *halves;
    threadgroup float *floats;
};
#if MATRIX_HAND_LAYOUT
#define EXCHANGE_DECLARE(groups)
#define EXCHANGE_FOR(group) Exchange{nullptr, nullptr}
#else
#define EXCHANGE_DECLARE(groups)                                                                  \
    threadgroup half exchange_halves[groups][1024];                                               \
    threadgroup float exchange_floats[groups][512];
#define EXCHANGE_FOR(group) Exchange{exchange_halves[group], exchange_floats[group]}
#endif

// The tensor's elements from the lane's hand-laid values.
template <uint Kind, uint N, typename Tensor>
inline void operand_in(thread Tensor &tensor, thread const half (&hand)[N], Exchange exchange,
                       uint fm, uint fn) {
#if MATRIX_HAND_LAYOUT
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        tensor[e] = hand[e];
    }
#else
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        const uint2 at = hand_place(Kind, e, fm, fn);
        exchange.halves[at.y * 32 + at.x] = hand[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        const auto index = tensor.get_multidimensional_index(e);
        tensor[e] = tensor.is_valid_element(e) ? exchange.halves[uint(index[1]) * 32 + uint(index[0])]
                                               : half(0);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
}

// A float result tensor's elements from the lane's hand-laid values.
template <uint N, typename Tensor>
inline void result_in(thread Tensor &tensor, thread const float (&hand)[N], Exchange exchange,
                      uint fm, uint fn) {
#if MATRIX_HAND_LAYOUT
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        tensor[e] = hand[e];
    }
#else
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        const uint2 at = hand_place(OPERAND_C, e, fm, fn);
        exchange.floats[at.y * 32 + at.x] = hand[e];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        const auto index = tensor.get_multidimensional_index(e);
        tensor[e] = tensor.is_valid_element(e) ? exchange.floats[uint(index[1]) * 32 + uint(index[0])]
                                               : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
}

// The lane's hand-laid values from a float result tensor.
template <uint N, typename Tensor>
inline void result_out(thread Tensor &tensor, thread float (&hand)[N], Exchange exchange, uint fm,
                       uint fn) {
#if MATRIX_HAND_LAYOUT
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        hand[e] = tensor[e];
    }
#else
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        if (tensor.is_valid_element(e)) {
            const auto index = tensor.get_multidimensional_index(e);
            exchange.floats[uint(index[1]) * 32 + uint(index[0])] = tensor[e];
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint e = 0; e < N; ++e) {
        const uint2 at = hand_place(OPERAND_C, e, fm, fn);
        hand[e] = exchange.floats[at.y * 32 + at.x];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif
}

constant uint CHUNK_POSITIONS = 64;

struct ChunkParams {
    uint query_heads;
    uint kv_heads;
    uint width;
    uint history;
    float scale;
    uint rows;
    uint block_positions;
    // Partial records per (row, head): the chunks the longest row of the pass needs.
    uint chunks;
    // **The chunks this dispatch attends** (ADR-0069 B3: a span past the stream window, part by part): positions
    // `[part_begin, part_end)`, whole chunks; a chunk outside writes no record, so a part keeps the records the parts
    // before it wrote and the combine after the last reads every chunk's. A resident dispatch is `[0, UINT_MAX)`.
    uint part_begin;
    uint part_end;
};
constant float CHUNK_NEG = -1.0e30f;

// Four values of a cache row from `column`, as the halves the matrix units read.
inline half4 chunk_load4(ElementRef<half> ref, uint column) {
    return *(device const half4 *)(ref.p + column);
}
inline half4 chunk_load4(Fp8Ref ref, uint column) { return fp8_half4(ref, column); }
template <typename Ref>
inline half4 chunk_load4(Ref ref, uint column) {
    return half4(half(ref.at(column)), half(ref.at(column + 1)), half(ref.at(column + 2)),
                 half(ref.at(column + 3)));
}

// ---------------------------------------------------------------------------------------------
// **The FP8 cache's prompt rows read one decoded copy a threadgroup.** The four SIMD groups of a prompt threadgroup are
// one head's 64 rows over the same chunks, and each decoded every code of a chunk's keys and values itself. Here the
// threadgroup decodes each code once into threadgroup memory (`Fp8Stage`) and every SIMD group reads the halves from
// there (`StagedRows`): the same halves `fp8_half4` gives, into the same ops in the same order, so no bit moves. Keys
// are staged 32 positions (one sub-block) at a time, values 64 positions of half the head's columns at a time.
// ---------------------------------------------------------------------------------------------

// Halves a staged key row and a staged value row take (padded by eight halves against bank conflicts).
template <uint D>
constexpr uint staged_key_stride() { return D + 8; }
template <uint D>
constexpr uint staged_value_stride() { return D / 2 + 8; }
// The threadgroup memory of the staged rows, in halves: the larger of a sub-block's keys and half a chunk's values.
template <uint D>
constexpr uint staged_halves() {
    return 32 * staged_key_stride<D>() > CHUNK_POSITIONS * staged_value_stride<D>()
               ? 32 * staged_key_stride<D>()
               : CHUNK_POSITIONS * staged_value_stride<D>();
}

// A staged key row: every column of the head.
struct StagedKeyRef {
    threadgroup const half *row;
};
// A staged value row: the half of the head's columns staged now, a column read at its place in that half.
template <uint D>
struct StagedValueRef {
    threadgroup const half *row;
};
inline half4 chunk_load4(StagedKeyRef ref, uint column) {
    return *(threadgroup const half4 *)(ref.row + column);
}
template <uint D>
inline half4 chunk_load4(StagedValueRef<D> ref, uint column) {
    return *(threadgroup const half4 *)(ref.row + (column & (D / 2 - 1)));
}

// The staged rows as the chunk functions read them: a position's row is its place in the staged sub-block (keys) or
// chunk (values). A position the chunk functions clamp to the span's last reads that position's row, as the stager
// clamps it (sub-blocks and chunks start at multiples of 32 and 64).
template <uint D>
struct StagedRows {
    using KeyRef = StagedKeyRef;
    using ValueRef = StagedValueRef<D>;
    threadgroup const half *staged;
    KeyRef key(uint position, uint) const {
        return KeyRef{staged + (position % 32) * staged_key_stride<D>()};
    }
    ValueRef value(uint position, uint) const {
        return ValueRef{staged + (position % CHUNK_POSITIONS) * staged_value_stride<D>()};
    }
};

// No staging: the chunk functions read the cache themselves.
struct NoStage {
    void keys(uint) const {}
};

// The threadgroup's 128 threads (`index` the thread's) decode one sub-block's keys or half a chunk's values into `staged`, between two
// barriers: the first lets every SIMD group finish reading what was staged before.
template <uint D, typename Rows>
struct Fp8Stage {
    Rows rows;
    threadgroup half *staged;
    uint kv_head;
    uint total_positions;
    uint index;
    // The 32 key rows from `first_position`: four threads a row.
    void keys(uint first_position) const {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = index / 4;
        const Fp8Ref ref = rows.key(min(first_position + row, total_positions - 1), kv_head);
        threadgroup half *to = staged + row * staged_key_stride<D>();
        #pragma unroll
        for (uint j = 0; j < D / 16; ++j) {
            const uint column = ((index % 4) + 4 * j) * 4;
            *(threadgroup half4 *)(to + column) = fp8_half4(ref, column);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // The 64 value rows of the chunk at `chunk_first`, columns of half `which`: two threads a row.
    void values(uint chunk_first, uint which) const {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint row = index / 2;
        const Fp8Ref ref = rows.value(min(chunk_first + row, total_positions - 1), kv_head);
        threadgroup half *to = staged + row * staged_value_stride<D>();
        #pragma unroll
        for (uint j = 0; j < D / 16; ++j) {
            const uint column = ((index % 2) + 2 * j) * 4;
            *(threadgroup half4 *)(to + column) = fp8_half4(ref, which * (D / 2) + column);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
};

// Merge one chunk (maximum m, denominator l) into a row's running (M, L): the factors for the
// running accumulator and for the chunk's values. One definition, used by every kernel.
inline void merge_chunk(thread float &M, thread float &L, float m, float l, thread float &keep,
                        thread float &take) {
    const float next = max(M, m);
    keep = exp2(M - next);
    take = exp2(m - next);
    L = fma(l, take, L * keep);
    M = next;
}

// Key element group `at` (step h = at / 4 of the op, fragment row at % 4) of 32-dimension op w.
template <typename KeyRef>
inline half4 chunk_key4(thread const KeyRef (&key_ref)[4], uint w, uint at, uint fn) {
#ifndef ATTENTION_PROBE_NO_KEY_LOADS
    return chunk_load4(key_ref[at & 3], (2 * w + (at >> 2)) * 16 + fn);
#else
    return half4(half(fn), half(w), half(at >> 2), half(at & 3));
#endif
}

// The scores of the chunk starting at `chunk_first` for the sixteen rows of a fragment: fills the
// half probabilities p[2][16] (two 32-position sub-blocks) and returns the chunk maximum m and
// denominator l of this lane's two rows (all four lanes of a row hold the same values).
// `chunk_scores_within<.., true>` also masks every position below the row's `low` (a windowed row,
// the DSpine drafter's); `chunk_scores` is the form with no lower bound, the same instructions.
// `KeysAhead` loads the keys of the next op before an op runs (the decode partials, where the time is
// the cache's loads); the prompt rows keep their registers. Neither moves a bit. `InfiniteIsNan` makes a seen
// position's infinite score a NaN, so the row's head answers NaN (Gemma 4's rule, the CPU oracle's
// `infinite_score_is_nan`); without it a score of −∞ weighs zero. A finite score takes the same instructions either way.
template <uint D, typename Rows, bool Windowed, bool KeysAhead = false, typename Stage = NoStage,
          bool InfiniteIsNan = false>
inline void chunk_scores_within(thread const half (&q_frag)[D / 16][8], thread const Rows &rows,
                                uint kv_head, uint chunk_first, uint total_positions,
                                thread const uint (&low)[2], thread const uint (&visible)[2],
                                float scale2, uint fm, uint fn, Exchange exchange,
                                thread half (&p)[2][16], thread float (&m)[2],
                                thread float (&l)[2], thread const Stage &stage = Stage()) {
#if MATRIX_WIDE_STEPS
    constexpr auto descriptor_wide = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_wide, execution_simdgroup> op_wide;
#else
    constexpr auto descriptor_s = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_s, execution_simdgroup> op_s;
#endif
    float s[2][16];
    float local_max[2] = {CHUNK_NEG, CHUNK_NEG};
    #pragma unroll
    for (uint sb = 0; sb < 2; ++sb) {
        const uint first_position = chunk_first + 32 * sb;
        stage.keys(first_position);
        typename Rows::KeyRef key_ref[4];
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                uint position = min(first_position + nn * 16 + fm + 8 * ri, total_positions - 1);
                key_ref[nn * 2 + ri] = rows.key(position, kv_head);
            }
        }
#if MATRIX_WIDE_STEPS
        auto wide_a = op_wide.get_left_input_cooperative_tensor<half, half, float>();
        auto wide_b = op_wide.get_right_input_cooperative_tensor<half, half, float>();
        auto wide_c = op_wide.get_destination_cooperative_tensor<decltype(wide_a), decltype(wide_b), float>();
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            wide_c[i] = 0.0f;
        }
#else
        auto ct_a = op_s.get_left_input_cooperative_tensor<half, half, float>();
        auto ct_b = op_s.get_right_input_cooperative_tensor<half, half, float>();
        auto ct_c = op_s.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            ct_c[i] = 0.0f;
        }
#endif
#if MATRIX_WIDE_STEPS
        // Thirty-two dimensions an op: the fragments of the two sixteen-wide steps id = 2 * w, 2 * w + 1 side by side
        // (`hand_place`: A32 element 8 * h + e is A16 element e of step h, B32 element 8 * (2 * h + nn) + e is B16
        // element 8 * nn + e of step h), which this unit sums as it sums the two steps (the open-time probe).
        // Under `KeysAhead` the keys of op w + 1 are loaded before op w runs; otherwise each op's keys
        // just before it. The same loads either way.
        half4 key_next[8];
        if (KeysAhead) {
            #pragma unroll
            for (uint at = 0; at < 8; ++at) {
                key_next[at] = chunk_key4(key_ref, 0, at, fn);
            }
        }
        // **A count of four in the decode partials, not the plain whole unroll** (2026-11-20,
        // `evidence/TF-P02-104/apple-unmapped-graphics-pool-20261120.md`): under a plain `#pragma unroll` with
        // `KeysAhead`, the one-row kernel at width 256 and the verify kernel at widths 128 and 256 made the driver back
        // their frame with a pool of about 1.2 GB of unmapped graphics memory a process (150 regions of 8 MiB in
        // `footprint`, outside `currentAllocatedSize`), taken at the first dispatch. With the count they do not: at
        // width 256 the loop's eight ops run four at a time; at width 128 four is the loop's every trip and it is the
        // counted form itself that compiles to a kernel the driver does not pool (measured, not explained). The same
        // ops in the same order either way: no bit moves. The partials are faster up to 8K positions and within 1 % at
        // 64K. The prompt rows and the DSpine block attention (not `KeysAhead`) never took the pool and keep the plain
        // unroll's code, written as a count past the loop's most trips (8 at width 256): a count equal to the trips,
        // `D / 32`, left the prompt attention 20 to 40 % slower.
        #pragma unroll(KeysAhead ? 4 : 64)
        for (uint w = 0; w < D / 32; ++w) {
            half query_hand[16];
            half key_hand[32];
            half4 key_now[8];
            if (KeysAhead) {
                #pragma unroll
                for (uint at = 0; at < 8; ++at) {
                    key_now[at] = key_next[at];
                }
                if (w + 1 < D / 32) {
                    #pragma unroll
                    for (uint at = 0; at < 8; ++at) {
                        key_next[at] = chunk_key4(key_ref, w + 1, at, fn);
                    }
                }
            } else {
                #pragma unroll
                for (uint at = 0; at < 8; ++at) {
                    key_now[at] = chunk_key4(key_ref, w, at, fn);
                }
            }
            #pragma unroll
            for (uint h = 0; h < 2; ++h) {
                #pragma unroll
                for (uint e = 0; e < 8; ++e) {
                    query_hand[8 * h + e] = q_frag[2 * w + h][e];
                }
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        half4 k = key_now[h * 4 + nn * 2 + ri];
                        key_hand[(2 * h + nn) * 8 + ri * 4 + 0] = k.x;
                        key_hand[(2 * h + nn) * 8 + ri * 4 + 1] = k.y;
                        key_hand[(2 * h + nn) * 8 + ri * 4 + 2] = k.z;
                        key_hand[(2 * h + nn) * 8 + ri * 4 + 3] = k.w;
                    }
                }
            }
            operand_in<OPERAND_A32>(wide_a, query_hand, exchange, fm, fn);
            operand_in<OPERAND_B32>(wide_b, key_hand, exchange, fm, fn);
#ifndef ATTENTION_PROBE_NO_SCORE_OPS
            op_wide.run(wide_a, wide_b, wide_c);
#else
            wide_c[0] += float(wide_b[0]) + float(wide_a[0]);
#endif
        }
        float c_hand[16];
        result_out(wide_c, c_hand, exchange, fm, fn);
#else
        #pragma unroll
        for (uint id = 0; id < D / 16; ++id) {
            operand_in<OPERAND_A16>(ct_a, q_frag[id], exchange, fm, fn);
            half key_hand[16];
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    half4 k = chunk_load4(key_ref[nn * 2 + ri], id * 16 + fn);
                    key_hand[nn * 8 + ri * 4 + 0] = k.x;
                    key_hand[nn * 8 + ri * 4 + 1] = k.y;
                    key_hand[nn * 8 + ri * 4 + 2] = k.z;
                    key_hand[nn * 8 + ri * 4 + 3] = k.w;
                }
            }
            operand_in<OPERAND_B16>(ct_b, key_hand, exchange, fm, fn);
            op_s.run(ct_a, ct_b, ct_c);
        }
        float c_hand[16];
        result_out(ct_c, c_hand, exchange, fm, fn);
#endif
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    uint position = first_position + nn * 16 + fn + j;
                    const bool seen =
                        position < visible[ri] && (!Windowed || position >= low[ri]);
                    const float score = c_hand[nn * 8 + ri * 4 + j];
                    float value = seen ? (InfiniteIsNan && isinf(score) ? as_type<float>(0x7fc00000u)
                                                                         : score * scale2)
                                       : CHUNK_NEG;
                    s[sb][nn * 8 + ri * 4 + j] = value;
                    local_max[ri] = max(local_max[ri], value);
                }
            }
        }
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        float row_max = local_max[ri];
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(1)));
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(8)));
        m[ri] = row_max;
        // This lane's elements of row ri: for each sub-block, each 16-block nn, columns j.
        float sum = 0.0f;
        #pragma unroll
        for (uint sb = 0; sb < 2; ++sb) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint e = nn * 8 + ri * 4 + j;
                    float value = s[sb][e];
                    float probability = value <= -1.0e29f ? 0.0f : exp2(value - row_max);
                    p[sb][e] = half(probability);
                    sum += probability;
                }
            }
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        l[ri] = sum;
    }
}

// **One 32-position sub-block's scores** of the sixteen rows of a fragment, from `first_position`: this lane's sixteen
// scaled and masked scores (fragment row ri, sixteen-block nn, column j at nn * 8 + ri * 4 + j), a position a row does
// not see `CHUNK_NEG`. Each score is the ops of its own row and position alone, so the sub-blocks of a chunk may be
// computed by different SIMD groups ([`chunk_probabilities`] then gives every group the same bits). These two are
// `chunk_scores_within`'s sub-block and reduction written apart for Gemma 4's shared prompt walk; `chunk_scores_within`
// keeps its own body, since `chunk_scores_within` written over these two moved the bits of other kernels' decode partials
// (the compiler fuses a product into the sum after it in one shape of the code and not in the other, 2026-12-04). The
// Gemma 4 goldens hold the walk to the bits the whole-width walk over `chunk_scores_within` gave.
// A lane's query fragment: in its registers (`half[D / 16][8]`) or read where the query's half copy lies
// (`DeviceQuery`), each lane's eight halves of a sixteen-wide step (the same halves, so the same scores).
template <uint N>
inline half query_at(thread const half (&q)[N][8], uint step, uint e) {
    return q[step][e];
}
// **A lane's query fragments read where the query's half copy lies** (`chunk_query`'s halves of the same floats, written
// once by the query's norm and rotary): rows `fm` and `fm + 8`, columns `16 step + fn ..+ 4`.
struct DeviceQuery {
    device const half *rows[2];
    uint fn;
};
inline half query_at(thread const DeviceQuery &q, uint step, uint e) {
    return q.rows[e >> 2][step * 16 + q.fn + (e & 3)];
}

template <uint D, typename Rows, bool Windowed, bool KeysAhead = false, typename Stage = NoStage,
          bool InfiniteIsNan = false, typename Query = half[D / 16][8], uint Unroll = 0>
inline void chunk_score_block(thread const Query &q_frag, thread const Rows &rows, uint kv_head,
                              uint first_position, uint total_positions, thread const uint (&low)[2],
                              thread const uint (&visible)[2], float scale2, uint fm, uint fn, Exchange exchange,
                              thread float (&s)[16], thread const Stage &stage = Stage()) {
#if MATRIX_WIDE_STEPS
    constexpr auto descriptor_wide = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_wide, execution_simdgroup> op_wide;
#else
    constexpr auto descriptor_s = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_s, execution_simdgroup> op_s;
#endif
    stage.keys(first_position);
    typename Rows::KeyRef key_ref[4];
    #pragma unroll
    for (uint nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            uint position = min(first_position + nn * 16 + fm + 8 * ri, total_positions - 1);
#ifdef ATTENTION_PROBE_ONE_ROW
            position &= ~31u;
#endif
            key_ref[nn * 2 + ri] = rows.key(position, kv_head);
        }
    }
#if MATRIX_WIDE_STEPS
    auto wide_a = op_wide.get_left_input_cooperative_tensor<half, half, float>();
    auto wide_b = op_wide.get_right_input_cooperative_tensor<half, half, float>();
    auto wide_c = op_wide.get_destination_cooperative_tensor<decltype(wide_a), decltype(wide_b), float>();
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        wide_c[i] = 0.0f;
    }
#else
    auto ct_a = op_s.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op_s.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op_s.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        ct_c[i] = 0.0f;
    }
#endif
#if MATRIX_WIDE_STEPS
    // Thirty-two dimensions an op: the fragments of the two sixteen-wide steps id = 2 * w, 2 * w + 1 side by side
    // (`hand_place`: A32 element 8 * h + e is A16 element e of step h, B32 element 8 * (2 * h + nn) + e is B16
    // element 8 * nn + e of step h), which this unit sums as it sums the two steps (the open-time probe).
    // Under `KeysAhead` the keys of op w + 1 are loaded before op w runs; otherwise each op's keys
    // just before it. The same loads either way.
    half4 key_next[8];
    if (KeysAhead) {
        #pragma unroll
        for (uint at = 0; at < 8; ++at) {
            key_next[at] = chunk_key4(key_ref, 0, at, fn);
        }
    }
    // **A count of four in the decode partials, not the plain whole unroll** (2026-11-20,
    // `evidence/TF-P02-104/apple-unmapped-graphics-pool-20261120.md`): under a plain `#pragma unroll` with
    // `KeysAhead`, the one-row kernel at width 256 and the verify kernel at widths 128 and 256 made the driver back
    // their frame with a pool of about 1.2 GB of unmapped graphics memory a process (150 regions of 8 MiB in
    // `footprint`, outside `currentAllocatedSize`), taken at the first dispatch. With the count they do not: at
    // width 256 the loop's eight ops run four at a time; at width 128 four is the loop's every trip and it is the
    // counted form itself that compiles to a kernel the driver does not pool (measured, not explained). The same
    // ops in the same order either way: no bit moves. The partials are faster up to 8K positions and within 1 % at
    // 64K. The prompt rows and the DSpine block attention (not `KeysAhead`) never took the pool and keep the plain
    // unroll's code, written as a count past the loop's most trips (8 at width 256): a count equal to the trips,
    // `D / 32`, left the prompt attention 20 to 40 % slower. A caller's `Unroll` names its own count (Gemma 4's prompt
    // walk, `GEMMA4_PROMPT_SCORE_UNROLL`): the same ops in the same order, so no bit moves.
    #pragma unroll(Unroll != 0 ? Unroll : (KeysAhead ? 4 : 64))
    for (uint w = 0; w < D / 32; ++w) {
        half query_hand[16];
        half key_hand[32];
        half4 key_now[8];
        if (KeysAhead) {
            #pragma unroll
            for (uint at = 0; at < 8; ++at) {
                key_now[at] = key_next[at];
            }
            if (w + 1 < D / 32) {
                #pragma unroll
                for (uint at = 0; at < 8; ++at) {
                    key_next[at] = chunk_key4(key_ref, w + 1, at, fn);
                }
            }
        } else {
            #pragma unroll
            for (uint at = 0; at < 8; ++at) {
                key_now[at] = chunk_key4(key_ref, w, at, fn);
            }
        }
        #pragma unroll
        for (uint h = 0; h < 2; ++h) {
            #pragma unroll
            for (uint e = 0; e < 8; ++e) {
                query_hand[8 * h + e] = query_at(q_frag, 2 * w + h, e);
            }
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    half4 k = key_now[h * 4 + nn * 2 + ri];
                    key_hand[(2 * h + nn) * 8 + ri * 4 + 0] = k.x;
                    key_hand[(2 * h + nn) * 8 + ri * 4 + 1] = k.y;
                    key_hand[(2 * h + nn) * 8 + ri * 4 + 2] = k.z;
                    key_hand[(2 * h + nn) * 8 + ri * 4 + 3] = k.w;
                }
            }
        }
        operand_in<OPERAND_A32>(wide_a, query_hand, exchange, fm, fn);
        operand_in<OPERAND_B32>(wide_b, key_hand, exchange, fm, fn);
#ifndef ATTENTION_PROBE_NO_SCORE_OPS
        op_wide.run(wide_a, wide_b, wide_c);
#else
        wide_c[0] += float(wide_b[0]) + float(wide_a[0]);
#endif
    }
    float c_hand[16];
    result_out(wide_c, c_hand, exchange, fm, fn);
#else
    #pragma unroll
    for (uint id = 0; id < D / 16; ++id) {
        half query_step[8];
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            query_step[e] = query_at(q_frag, id, e);
        }
        operand_in<OPERAND_A16>(ct_a, query_step, exchange, fm, fn);
        half key_hand[16];
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                half4 k = chunk_load4(key_ref[nn * 2 + ri], id * 16 + fn);
                key_hand[nn * 8 + ri * 4 + 0] = k.x;
                key_hand[nn * 8 + ri * 4 + 1] = k.y;
                key_hand[nn * 8 + ri * 4 + 2] = k.z;
                key_hand[nn * 8 + ri * 4 + 3] = k.w;
            }
        }
        operand_in<OPERAND_B16>(ct_b, key_hand, exchange, fm, fn);
        op_s.run(ct_a, ct_b, ct_c);
    }
    float c_hand[16];
    result_out(ct_c, c_hand, exchange, fm, fn);
#endif
    #pragma unroll
    for (uint nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                uint position = first_position + nn * 16 + fn + j;
                const bool seen =
                    position < visible[ri] && (!Windowed || position >= low[ri]);
                const float score = c_hand[nn * 8 + ri * 4 + j];
                float value = seen ? (InfiniteIsNan && isinf(score) ? as_type<float>(0x7fc00000u)
                                                                     : score * scale2)
                                   : CHUNK_NEG;
                s[nn * 8 + ri * 4 + j] = value;
            }
        }
    }
}

// **A chunk's probabilities from its two sub-blocks' scores**: the half probabilities p[2][16], and the chunk maximum m
// and denominator l of this lane's two rows (all four lanes of a row hold the same values), the maximum taken over the
// sub-blocks, the sixteen-blocks and the columns in that order, and the sum in that order too.
inline void chunk_probabilities(thread const float (&s)[2][16], thread half (&p)[2][16], thread float (&m)[2],
                                thread float (&l)[2]) {
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        float local_max = CHUNK_NEG;
        #pragma unroll
        for (uint sb = 0; sb < 2; ++sb) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    local_max = max(local_max, s[sb][nn * 8 + ri * 4 + j]);
                }
            }
        }
        float row_max = local_max;
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(1)));
        row_max = max(row_max, simd_shuffle_xor(row_max, ushort(8)));
        m[ri] = row_max;
        // This lane's elements of row ri: for each sub-block, each 16-block nn, columns j.
        float sum = 0.0f;
        #pragma unroll
        for (uint sb = 0; sb < 2; ++sb) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const uint e = nn * 8 + ri * 4 + j;
                    float value = s[sb][e];
                    float probability = value <= -1.0e29f ? 0.0f : exp2(value - row_max);
                    p[sb][e] = half(probability);
                    sum += probability;
                }
            }
        }
        sum += simd_shuffle_xor(sum, ushort(1));
        sum += simd_shuffle_xor(sum, ushort(8));
        l[ri] = sum;
    }
}

template <uint D, typename Rows, bool KeysAhead = false>
inline void chunk_scores(thread const half (&q_frag)[D / 16][8], thread const Rows &rows,
                         uint kv_head, uint chunk_first, uint total_positions,
                         thread const uint (&visible)[2], float scale2, uint fm, uint fn,
                         Exchange exchange, thread half (&p)[2][16], thread float (&m)[2],
                         thread float (&l)[2]) {
    const uint unbounded[2] = {0u, 0u};
    chunk_scores_within<D, Rows, false, KeysAhead>(q_frag, rows, kv_head, chunk_first, total_positions,
                                                   unbounded, visible, scale2, fm, fn, exchange, p, m, l);
}

// The values of the chunk for the 32 columns of group `c`: O = P V over both sub-blocks, sixteen
// keys a step, from zero. The columns of a group are independent of every other group's.
// Where a lane's value rows of a chunk are: sub-block sb, sixteen-key step ik, fragment row ri (the cache's table read
// once a chunk, not once a column group).
template <typename Rows>
inline void chunk_value_refs(thread const Rows &rows, uint kv_head, uint chunk_first, uint total_positions,
                             uint fm, thread typename Rows::ValueRef (&refs)[2][2][2]) {
    #pragma unroll
    for (uint sb = 0; sb < 2; ++sb) {
        #pragma unroll
        for (uint ik = 0; ik < 2; ++ik) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                uint position = min(chunk_first + 32 * sb + ik * 16 + fm + 8 * ri, total_positions - 1);
#ifdef ATTENTION_PROBE_ONE_ROW
                position &= ~31u;
#endif
                refs[sb][ik][ri] = rows.value(position, kv_head);
            }
        }
    }
}

// The values of the chunk for the 32 columns of group `c`: O = P V over both sub-blocks, sixteen
// keys a step, from zero, the value rows where `refs` says. The columns of a group are independent of every other group's.
// The value operands of group `c`: element group ((sb * 2 + ik) * 2 + nn) * 2 + ri.
template <typename Ref>
inline void chunk_values_load(thread const Ref (&refs)[2][2][2], uint fn, uint c, thread half4 (&v)[16]) {
    #pragma unroll
    for (uint sb = 0; sb < 2; ++sb) {
        #pragma unroll
        for (uint ik = 0; ik < 2; ++ik) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
#ifndef ATTENTION_PROBE_NO_VALUE_LOADS
                    v[((sb * 2 + ik) * 2 + nn) * 2 + ri] = chunk_load4(refs[sb][ik][ri], c * 32 + nn * 16 + fn);
#else
                    v[((sb * 2 + ik) * 2 + nn) * 2 + ri] = half4(half(fn), half(c), half(nn), half(ri + ik));
#endif
                }
            }
        }
    }
}

// The ops of group `c` on its loaded value operands, from zero.
inline void chunk_values_ops(thread const half (&p)[2][16], thread const half4 (&v)[16], uint fm, uint fn,
                             Exchange exchange, thread float (&o)[16]) {
    constexpr auto descriptor_o = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_o, execution_simdgroup> op_o;
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        o[i] = 0.0f;
    }
    half value_hand[2][2][16];
    #pragma unroll
    for (uint sb = 0; sb < 2; ++sb) {
        #pragma unroll
        for (uint ik = 0; ik < 2; ++ik) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    const half4 e = v[((sb * 2 + ik) * 2 + nn) * 2 + ri];
                    value_hand[sb][ik][nn * 8 + ri * 4 + 0] = e.x;
                    value_hand[sb][ik][nn * 8 + ri * 4 + 1] = e.y;
                    value_hand[sb][ik][nn * 8 + ri * 4 + 2] = e.z;
                    value_hand[sb][ik][nn * 8 + ri * 4 + 3] = e.w;
                }
            }
        }
    }
    #pragma unroll
    for (uint sb = 0; sb < 2; ++sb) {
        #pragma unroll
        for (uint ik = 0; ik < 2; ++ik) {
            auto va = op_o.get_left_input_cooperative_tensor<half, half, float>();
            auto vb = op_o.get_right_input_cooperative_tensor<half, half, float>();
            auto vc = op_o.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>();
            half p_hand[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                p_hand[i] = p[sb][ik * 8 + i];
            }
            operand_in<OPERAND_A16>(va, p_hand, exchange, fm, fn);
            // The value operand is not transposed: its first coordinate is the column, its second the key.
            operand_in<OPERAND_C>(vb, value_hand[sb][ik], exchange, fm, fn);
#ifndef ATTENTION_PROBE_NO_VALUE_OPS
            result_in(vc, o, exchange, fm, fn);
            op_o.run(va, vb, vc);
            result_out(vc, o, exchange, fm, fn);
#else
            o[ik] += float(vb[0]) + float(va[0]);
#endif
        }
    }
}

// **The decode partials' values, two column groups at a time.** A cache line holds 64 columns of a row, the columns of
// groups `c` and `c + 1`; reading group `c`'s 32 columns of all 64 rows and only later group `c + 1`'s leaves every line
// half read. Over scrambled blocks that order, streamed alone, is a quarter slower than whole lines and cost the partials
// 9 % at 131,072 positions; over blocks in order it cost nothing measurable. So the decode partials take groups in
// pairs and walk them step by step (sub-block sb = step / 2, sixteen-key step ik = step % 2): a step reads both groups'
// value rows at once, and the next step's reads, across pairs too, are issued before the current step's ops. Each
// group's ops are `chunk_values_ops`' in its own order from zero, so no bit moves (`the_attention_keeps_its_bytes`).
//
// The value operands of one step of groups `c` and `c + 1`: element group (g * 2 + nn) * 2 + ri.
template <typename Ref>
inline void chunk_values_step_load(thread const Ref (&refs)[2][2][2], uint fn, uint c, uint step,
                                   thread half4 (&v)[8]) {
    const uint sb = step >> 1;
    const uint ik = step & 1;
    #pragma unroll
    for (uint g = 0; g < 2; ++g) {
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
#ifndef ATTENTION_PROBE_NO_VALUE_LOADS
                v[(g * 2 + nn) * 2 + ri] = chunk_load4(refs[sb][ik][ri], (c + g) * 32 + nn * 16 + fn);
#else
                v[(g * 2 + nn) * 2 + ri] = half4(half(fn), half(c + g), half(nn), half(ri + step));
#endif
            }
        }
    }
}

// The ops of one step of groups `c` and `c + 1` on that step's value operands, each into its group's accumulator: the
// operations `chunk_values_ops` runs for the step.
inline void chunk_values_step_ops(thread const half (&p)[2][16], thread const half4 (&v)[8], uint step, uint fm,
                                  uint fn, Exchange exchange, thread float (&o)[2][16]) {
    constexpr auto descriptor_o = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_o, execution_simdgroup> op_o;
    const uint sb = step >> 1;
    const uint ik = step & 1;
    half p_hand[8];
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        p_hand[i] = p[sb][ik * 8 + i];
    }
    #pragma unroll
    for (uint g = 0; g < 2; ++g) {
        auto va = op_o.get_left_input_cooperative_tensor<half, half, float>();
        auto vb = op_o.get_right_input_cooperative_tensor<half, half, float>();
        auto vc = op_o.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>();
        half value_hand[16];
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                const half4 e = v[(g * 2 + nn) * 2 + ri];
                value_hand[nn * 8 + ri * 4 + 0] = e.x;
                value_hand[nn * 8 + ri * 4 + 1] = e.y;
                value_hand[nn * 8 + ri * 4 + 2] = e.z;
                value_hand[nn * 8 + ri * 4 + 3] = e.w;
            }
        }
        operand_in<OPERAND_A16>(va, p_hand, exchange, fm, fn);
        operand_in<OPERAND_C>(vb, value_hand, exchange, fm, fn);
#ifndef ATTENTION_PROBE_NO_VALUE_OPS
        result_in(vc, o[g], exchange, fm, fn);
        op_o.run(va, vb, vc);
        result_out(vc, o[g], exchange, fm, fn);
#else
        o[g][ik] += float(vb[0]) + float(va[0]);
#endif
    }
}

// The values of group `c`: its four steps' value operands first, then their ops in order.
template <uint D, typename Ref>
inline void chunk_values_at(thread const half (&p)[2][16], thread const Ref (&refs)[2][2][2], uint fm, uint fn,
                            uint c, Exchange exchange, thread float (&o)[16]) {
    half4 v[16];
    chunk_values_load(refs, fn, c, v);
    chunk_values_ops(p, v, fm, fn, exchange, o);
}

// **Gemma 4's prompt walk reads a column group's values half a group ahead** (2026-12-04): the value operands of sub-block
// `sb` of group `c` (element group (ik * 2 + nn) * 2 + ri), loaded while the sub-block before them runs its ops
// (`chunk_values_sub_op`, `chunk_values_ops`' two ops of that sub-block in their order from zero), so no bit moves. The
// walk at the end of a 32K window went from 9.1-9.4 to 8.8-8.9 ms (`gemma4_prompt_walk_speed`). A whole group ahead, on
// four or eight SIMD groups, spilled and lost 20 to 25 %; the keys ahead in the scores (`KeysAhead`) lost 15 %.
template <typename Ref>
inline void chunk_values_sub_load(thread const Ref (&refs)[2][2][2], uint fn, uint c, uint sb, thread half4 (&v)[8]) {
    #pragma unroll
    for (uint ik = 0; ik < 2; ++ik) {
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
#ifndef ATTENTION_PROBE_NO_VALUE_LOADS
                v[(ik * 2 + nn) * 2 + ri] = chunk_load4(refs[sb][ik][ri], c * 32 + nn * 16 + fn);
#else
                v[(ik * 2 + nn) * 2 + ri] = half4(half(fn), half(c), half(nn), half(ri + ik + sb));
#endif
            }
        }
    }
}

// The two sixteen-key ops of sub-block `sb` into `o`, in their order.
inline void chunk_values_sub_op(thread const half (&p)[2][16], thread const half4 (&v)[8], uint sb, uint fm, uint fn,
                                Exchange exchange, thread float (&o)[16]) {
    constexpr auto descriptor_o = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_o, execution_simdgroup> op_o;
    #pragma unroll
    for (uint ik = 0; ik < 2; ++ik) {
        half value_hand[16];
        #pragma unroll
        for (uint i = 0; i < 4; ++i) {
            value_hand[i * 4 + 0] = v[ik * 4 + i].x;
            value_hand[i * 4 + 1] = v[ik * 4 + i].y;
            value_hand[i * 4 + 2] = v[ik * 4 + i].z;
            value_hand[i * 4 + 3] = v[ik * 4 + i].w;
        }
        half p_hand[8];
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            p_hand[i] = p[sb][ik * 8 + i];
        }
        auto va = op_o.get_left_input_cooperative_tensor<half, half, float>();
        auto vb = op_o.get_right_input_cooperative_tensor<half, half, float>();
        auto vc = op_o.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>();
        operand_in<OPERAND_A16>(va, p_hand, exchange, fm, fn);
        operand_in<OPERAND_C>(vb, value_hand, exchange, fm, fn);
#ifndef ATTENTION_PROBE_NO_VALUE_OPS
        result_in(vc, o, exchange, fm, fn);
        op_o.run(va, vb, vc);
        result_out(vc, o, exchange, fm, fn);
#else
        o[ik] += float(vb[0]) + float(va[0]);
#endif
    }
}

// The query fragment of a lane's two rows: row r of the fragment is the query `row_query(r)`
// points at (a token of a head for the prompt, a head of a KV head for a decode row), `float`s rounded to half or the
// half copy of the same floats.
template <uint D, typename T>
inline void chunk_query(device const T *const (&row_pointer)[2], uint fn,
                        thread half (&q_frag)[D / 16][8]) {
    #pragma unroll
    for (uint id = 0; id < D / 16; ++id) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            vec<T, 4> v = *(device const vec<T, 4> *)(row_pointer[ri] + id * 16 + fn);
            q_frag[id][ri * 4 + 0] = half(v.x);
            q_frag[id][ri * 4 + 1] = half(v.y);
            q_frag[id][ri * 4 + 2] = half(v.z);
            q_frag[id][ri * 4 + 3] = half(v.w);
        }
    }
}

// **The part of a seat's span a prompt dispatch attends** (ADR-0069 B3: a span past the stream window is attended part
// by part; the host's `PromptPart`): the positions `[chunk_begin, chunk_end)`, whole chunks, and whether the part is the
// span's first (its rows start from nothing) and its last (its rows' output is written). A resident dispatch is the one
// part `[0, UINT_MAX)` that is both.
struct PromptPart {
    uint chunk_begin;
    uint chunk_end;
    uint flags;
    uint token_groups;
};
constant uint PART_FIRST = 1;
constant uint PART_LAST = 2;

// The carry of one lane of one SIMD group between two parts: row_max[2], row_sum[2], then accumulated[D/32][16].
template <uint D>
inline device float *prompt_carry(device float *carry, constant PromptPart &part, uint head, uint first_token,
                                  uint lane) {
    const ulong record = (ulong(head) * part.token_groups + first_token / 16) * 32 + lane;
    return carry + record * (4 + D / 2);
}

// The prompt's sixteen query rows `first_token ..` of head `head`, the part's chunks in order: what every prompt
// attention kernel below runs for a SIMD group, whichever head and tokens the grid gives it. A part after the first
// resumes the running maximum, sum and accumulation a lane stored at the part before it, and a part before the last
// stores them instead of writing the output: every chunk runs the same instructions on the same floats in the same
// ascending order whatever the parts, so the rows have the resident run's bits.
template <uint D, int FORMAT>
inline void attention_prompt_rows(device const float *query, device const uchar *keys,
                                  device const uchar *values, device float *output,
                                  device const uint *table, constant PagedAttentionParams &params,
                                  constant PromptPart &part, device float *carry,
                                  uint head, uint first_token, Exchange exchange, uint lane) {
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint query_heads = params.query_heads;
    const uint kv_head = head / (query_heads / params.kv_heads);
    auto rows = PagedRows<FORMAT>::make(keys, values, table, params.block_positions,
                                        params.kv_heads, D);
    const uint total_positions = params.history + params.tokens;
    const uint own_limit = params.history + min(first_token + 16, params.tokens);

    uint row_token[2];
    uint visible[2];
    device const float *row_pointer[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        row_token[ri] = first_token + fm + 8 * ri;
        visible[ri] = params.history + row_token[ri] + 1;
        row_pointer[ri] =
            query + (ulong(min(row_token[ri], params.tokens - 1)) * query_heads + head) * D;
    }
    half q_frag[D / 16][8];
    chunk_query<D>(row_pointer, fn, q_frag);

    float accumulated[D / 32][16];
    float row_max[2] = {CHUNK_NEG, CHUNK_NEG};
    float row_sum[2] = {0.0f, 0.0f};
    if (part.flags & PART_FIRST) {
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                accumulated[c][e] = 0.0f;
            }
        }
    } else {
        device const float *from = prompt_carry<D>(carry, part, head, first_token, lane);
        row_max[0] = from[0];
        row_max[1] = from[1];
        row_sum[0] = from[2];
        row_sum[1] = from[3];
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                accumulated[c][e] = from[4 + c * 16 + e];
            }
        }
    }
    const float scale2 = params.scale * 1.44269504089f;
    const uint part_limit = min(own_limit, part.chunk_end);

    for (uint chunk_first = part.chunk_begin; chunk_first < part_limit; chunk_first += CHUNK_POSITIONS) {
        half p[2][16];
        float m[2];
        float l[2];
        chunk_scores<D>(q_frag, rows, kv_head, chunk_first, total_positions, visible, scale2, fm,
                        fn, exchange, p, m, l);
        float keep[2];
        float take[2];
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            merge_chunk(row_max[ri], row_sum[ri], m[ri], l[ri], keep[ri], take[ri]);
        }
        typename decltype(rows)::ValueRef value_refs[2][2][2];
        chunk_value_refs(rows, kv_head, chunk_first, total_positions, fm, value_refs);
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            float o[16];
#ifndef ATTENTION_PROBE_NO_VALUES
            chunk_values_at<D>(p, value_refs, fm, fn, c, exchange, o);
#else
            for (uint e = 0; e < 16; ++e) {
                o[e] = float(p[0][e]);
            }
#endif
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        const uint e = nn * 8 + ri * 4 + j;
                        accumulated[c][e] = fma(o[e], take[ri], accumulated[c][e] * keep[ri]);
                    }
                }
            }
        }
    }
    if (!(part.flags & PART_LAST)) {
        device float *to = prompt_carry<D>(carry, part, head, first_token, lane);
        to[0] = row_max[0];
        to[1] = row_max[1];
        to[2] = row_sum[0];
        to[3] = row_sum[1];
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                to[4 + c * 16 + e] = accumulated[c][e];
            }
        }
        return;
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (row_token[ri] < params.tokens) {
            const float inverse = row_sum[ri] > 0.0f ? 1.0f / row_sum[ri] : 0.0f;
            device float *destination = output + (ulong(row_token[ri]) * query_heads + head) * D;
            #pragma unroll
            for (uint c = 0; c < D / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    float4 v = float4(accumulated[c][nn * 8 + ri * 4 + 0],
                                      accumulated[c][nn * 8 + ri * 4 + 1],
                                      accumulated[c][nn * 8 + ri * 4 + 2],
                                      accumulated[c][nn * 8 + ri * 4 + 3]);
                    *(device float4 *)(destination + c * 32 + nn * 16 + fn) = v * inverse;
                }
            }
        }
    }
}


// **The FP8 cache's prompt rows over one decoded copy a threadgroup** (`Fp8Stage`): `attention_prompt_rows`' walk, with
// the chunk functions reading the staged halves. The staging is the threadgroup's, so every SIMD group walks every
// chunk the threadgroup's furthest row sees (`group_first_token` is its first row) and stages with the others; a chunk
// past a SIMD group's own last row, and every chunk of a SIMD group past the prompt's rows, is computed but neither
// merged nor accumulated, so each row merges exactly the chunks `attention_prompt_rows` merges, in the same order, on
// the same halves. A SIMD group past the prompt's rows reads no carry and writes nothing.
template <uint D>
inline void attention_prompt_rows_staged(device const float *query, device const uchar *keys,
                                         device const uchar *values, device float *output,
                                         device const uint *table, constant PagedAttentionParams &params,
                                         constant PromptPart &part, device float *carry, uint head,
                                         uint group_first_token, uint simd_group, threadgroup half *staged,
                                         Exchange exchange, uint lane) {
    const uint first_token = group_first_token + simd_group * 16;
    const bool live = first_token < params.tokens;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint query_heads = params.query_heads;
    const uint kv_head = head / (query_heads / params.kv_heads);
    const auto cache = PagedRows<1>::make(keys, values, table, params.block_positions, params.kv_heads, D);
    const StagedRows<D> rows{staged};
    const uint total_positions = params.history + params.tokens;
    const Fp8Stage<D, decltype(cache)> stage{cache, staged, kv_head, total_positions, simd_group * 32 + lane};
    const uint own_limit = params.history + min(first_token + 16, params.tokens);
    const uint group_limit = params.history + min(group_first_token + NAX_SIMD_GROUPS * 16, params.tokens);

    uint row_token[2];
    uint visible[2];
    device const float *row_pointer[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        row_token[ri] = first_token + fm + 8 * ri;
        visible[ri] = params.history + row_token[ri] + 1;
        row_pointer[ri] =
            query + (ulong(min(row_token[ri], params.tokens - 1)) * query_heads + head) * D;
    }
    half q_frag[D / 16][8];
    chunk_query<D>(row_pointer, fn, q_frag);

    float accumulated[D / 32][16];
    float row_max[2] = {CHUNK_NEG, CHUNK_NEG};
    float row_sum[2] = {0.0f, 0.0f};
    if ((part.flags & PART_FIRST) || !live) {
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                accumulated[c][e] = 0.0f;
            }
        }
    } else {
        device const float *from = prompt_carry<D>(carry, part, head, first_token, lane);
        row_max[0] = from[0];
        row_max[1] = from[1];
        row_sum[0] = from[2];
        row_sum[1] = from[3];
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                accumulated[c][e] = from[4 + c * 16 + e];
            }
        }
    }
    const float scale2 = params.scale * 1.44269504089f;
    const uint part_limit = min(own_limit, part.chunk_end);
    const uint walk_limit = min(group_limit, part.chunk_end);
    const uint unbounded[2] = {0u, 0u};

    for (uint chunk_first = part.chunk_begin; chunk_first < walk_limit; chunk_first += CHUNK_POSITIONS) {
        const bool merged = live && chunk_first < part_limit;
        half p[2][16];
        float m[2];
        float l[2];
        chunk_scores_within<D, StagedRows<D>, false, false, decltype(stage)>(
            q_frag, rows, kv_head, chunk_first, total_positions, unbounded, visible, scale2, fm, fn, exchange, p, m,
            l, stage);
        float keep[2];
        float take[2];
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            if (merged) {
                merge_chunk(row_max[ri], row_sum[ri], m[ri], l[ri], keep[ri], take[ri]);
            }
        }
        StagedValueRef<D> value_refs[2][2][2];
        chunk_value_refs(rows, kv_head, chunk_first, total_positions, fm, value_refs);
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            if (c % (D / 64) == 0) {
                stage.values(chunk_first, c / (D / 64));
            }
            float o[16];
#ifndef ATTENTION_PROBE_NO_VALUES
            chunk_values_at<D>(p, value_refs, fm, fn, c, exchange, o);
#else
            for (uint e = 0; e < 16; ++e) {
                o[e] = float(p[0][e]);
            }
#endif
            if (merged) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            const uint e = nn * 8 + ri * 4 + j;
                            accumulated[c][e] = fma(o[e], take[ri], accumulated[c][e] * keep[ri]);
                        }
                    }
                }
            }
        }
    }
    if (!live) {
        return;
    }
    if (!(part.flags & PART_LAST)) {
        device float *to = prompt_carry<D>(carry, part, head, first_token, lane);
        to[0] = row_max[0];
        to[1] = row_max[1];
        to[2] = row_sum[0];
        to[3] = row_sum[1];
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                to[4 + c * 16 + e] = accumulated[c][e];
            }
        }
        return;
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (row_token[ri] < params.tokens) {
            const float inverse = row_sum[ri] > 0.0f ? 1.0f / row_sum[ri] : 0.0f;
            device float *destination = output + (ulong(row_token[ri]) * query_heads + head) * D;
            #pragma unroll
            for (uint c = 0; c < D / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    float4 v = float4(accumulated[c][nn * 8 + ri * 4 + 0],
                                      accumulated[c][nn * 8 + ri * 4 + 1],
                                      accumulated[c][nn * 8 + ri * 4 + 2],
                                      accumulated[c][nn * 8 + ri * 4 + 3]);
                    *(device float4 *)(destination + c * 32 + nn * 16 + fn) = v * inverse;
                }
            }
        }
    }
}


// The prompt: sixteen query rows (tokens) of one head per SIMD group, four token groups a threadgroup.
template <uint D, int FORMAT>
kernel void attention_prefill_paged(device const float *query [[buffer(0)]],
                                    device const uchar *keys [[buffer(1)]],
                                    device const uchar *values [[buffer(2)]],
                                    device float *output [[buffer(3)]],
                                    device const uint *table [[buffer(4)]],
                                    constant PagedAttentionParams &params [[buffer(5)]],
                                    constant PromptPart &part [[buffer(6)]],
                                    device float *carry [[buffer(7)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(NAX_SIMD_GROUPS)
    // The FP8 cache's rows read one staged copy (`attention_prompt_rows_staged`); its threadgroup memory needs the hand
    // layout, whose exchange takes none. `ATTENTION_PROBE_FP8_UNSTAGED` compiles the walk without it (the bit test's
    // reference, `the_fp8_prompt_rows_read_one_staged_copy_bit_for_bit`).
#if MATRIX_HAND_LAYOUT && !defined(ATTENTION_PROBE_FP8_UNSTAGED)
    threadgroup half staged[FORMAT == 1 ? staged_halves<D>() : 1];
    if (FORMAT == 1) {
        attention_prompt_rows_staged<D>(query, keys, values, output, table, params, part, carry, group.x,
                                        group.y * NAX_SIMD_GROUPS * 16, simd_group, staged,
                                        EXCHANGE_FOR(simd_group), lane);
        return;
    }
#endif
    const uint first_token = (group.y * NAX_SIMD_GROUPS + simd_group) * 16;
    if (first_token >= params.tokens) {
        return;
    }
    attention_prompt_rows<D, FORMAT>(query, keys, values, output, table, params, part, carry, group.x, first_token,
                                     EXCHANGE_FOR(simd_group), lane);
}

// The SIMD groups of a decode chunk's threadgroup: the shared partials' KV heads of one chunk (so the threadgroup reads
// the chunk's whole cache rows), Gemma 4's value columns of one KV head's chunk; each (chunk, head) and each column is
// computed alone, so the count moves no bit (the host's `ATTENTION_CHUNK_GROUP`).
constant uint CHUNK_GROUP_SIMDS = 4;
// Decode rows of one chunk a threadgroup takes (the host's `ATTENTION_CHUNK_ROWS`): the rows of a verify run read each
// key and value tile of the chunk once for all of them, through the core's cache, instead of once a row.
constant uint CHUNK_ROW_GROUP = 8;

// One SIMD group's fragment of a chunk: its sixteen fragment rows are (decode row, query head) pairs of one KV head, two
// a lane (`ri`), each with the positions it sees; a pair past `owned` repeats the last one and is not written.
//
// - **One row** (`RowPiece`): the row's query heads are the fragment rows, the loads clamped to the row's own last
//   position: a step's row, and every row at the edge of a verify run's sight (a position some row does not see).
// - **Inside the rows' sight** (`PackedPiece`: every position of the chunk seen by the first row of the group, so by
//   all): the pairs (row, head) packed sixteen a fragment, rows outer, heads inner. Every position is seen and no load is
//   clamped, so each pair runs the instructions a one-row fragment runs on the same keys and values.
//
// A fragment row's results depend on its own query row and the chunk's keys and values alone, never on the other rows
// of its fragment (the prompt walk's sixteen tokens and a decode row's heads give the same bits,
// `attention_rows_have_one_answer_whichever_pass_carries_them`), so neither form moves a bit.
struct RowPiece {
    uint row_index;
    uint heads[2];
    uint visible[2];
    uint total_positions;
    uint per_group;
    uint fm;
    uint row(uint) const { return row_index; }
    uint head(uint ri) const { return heads[ri]; }
    bool owned(uint ri) const { return fm + 8 * ri < per_group; }
};

inline RowPiece row_piece(constant ChunkParams &params, uint kv_head, uint row, uint fm) {
    const uint per_group = params.query_heads / params.kv_heads;
    RowPiece piece;
    piece.row_index = row;
    piece.per_group = per_group;
    piece.fm = fm;
    piece.total_positions = params.history + row + 1;
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        piece.heads[ri] = kv_head * per_group + min(fm + 8 * ri, per_group - 1);
        piece.visible[ri] = piece.total_positions;
    }
    return piece;
}

struct PackedPiece {
    uint rows[2];
    uint heads[2];
    uint visible[2];
    bool owns[2];
    uint total_positions;
    uint row(uint ri) const { return rows[ri]; }
    uint head(uint ri) const { return heads[ri]; }
    bool owned(uint ri) const { return owns[ri]; }
};

// Fragment `f` of KV head `kv_head` over the rows `first_row .. first_row + rows_here` inside their sight.
inline PackedPiece packed_piece(constant ChunkParams &params, uint kv_head, uint first_row, uint rows_here, uint f,
                                uint fm) {
    const uint per_group = params.query_heads / params.kv_heads;
    const uint pairs = rows_here * per_group;
    PackedPiece piece;
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        const uint pair = f * 16 + fm + 8 * ri;
        const uint at = min(pair, pairs - 1);
        piece.rows[ri] = first_row + at / per_group;
        piece.heads[ri] = kv_head * per_group + at % per_group;
        piece.visible[ri] = params.history + piece.rows[ri] + 1;
        piece.owns[ri] = pair < pairs;
    }
    piece.total_positions = params.history + first_row + rows_here;
    return piece;
}

// One chunk of one fragment: its records [m, l, values[D]] a (row, head).
template <uint D, typename Rows, typename Piece>
inline void chunk_fragment_partials(device const float *query, device float *partials, thread const Rows &rows,
                                    constant ChunkParams &params, uint chunk, uint kv_head, thread const Piece &piece,
                                    Exchange exchange, uint fm, uint fn) {
    const uint chunk_first = chunk * CHUNK_POSITIONS;
    device const float *row_pointer[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        row_pointer[ri] = query + (ulong(piece.row(ri)) * params.query_heads + piece.head(ri)) * D;
    }
    half q_frag[D / 16][8];
    chunk_query<D>(row_pointer, fn, q_frag);
    const float scale2 = params.scale * 1.44269504089f;
    half p[2][16];
    float m[2];
    float l[2];
    chunk_scores<D, Rows, true>(q_frag, rows, kv_head, chunk_first, piece.total_positions, piece.visible, scale2,
                                fm, fn, exchange, p, m, l);
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        device float *record = partials + ((ulong(piece.row(ri)) * params.query_heads + piece.head(ri))
                                           * params.chunks + chunk) * (D + 2);
        if (piece.owned(ri) && fn == 0) {
            record[0] = m[ri];
            record[1] = l[ri];
        }
    }
    typename Rows::ValueRef value_refs[2][2][2];
    chunk_value_refs(rows, kv_head, chunk_first, piece.total_positions, fm, value_refs);
    // Column groups in pairs, step by step, the next step's value rows read ahead across pairs too
    // (`chunk_values_step_load`).
    half4 v_next[8];
    chunk_values_step_load(value_refs, fn, 0, 0, v_next);
    #pragma unroll
    for (uint c = 0; c < D / 32; c += 2) {
        float o[2][16];
        #pragma unroll
        for (uint g = 0; g < 2; ++g) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                o[g][i] = 0.0f;
            }
        }
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            half4 v_now[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                v_now[i] = v_next[i];
            }
            if (step + 1 < 4) {
                chunk_values_step_load(value_refs, fn, c, step + 1, v_next);
            } else if (c + 2 < D / 32) {
                chunk_values_step_load(value_refs, fn, c + 2, 0, v_next);
            }
            chunk_values_step_ops(p, v_now, step, fm, fn, exchange, o);
        }
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            if (piece.owned(ri)) {
                device float *record = partials + ((ulong(piece.row(ri)) * params.query_heads + piece.head(ri))
                                                   * params.chunks + chunk) * (D + 2);
                #pragma unroll
                for (uint g = 0; g < 2; ++g) {
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        *(device float4 *)(record + 2 + (c + g) * 32 + nn * 16 + fn) =
                            float4(o[g][nn * 8 + ri * 4 + 0], o[g][nn * 8 + ri * 4 + 1],
                                   o[g][nn * 8 + ri * 4 + 2], o[g][nn * 8 + ri * 4 + 3]);
                    }
                }
            }
        }
    }
}

// One chunk of one decode row (a step's: the host runs it for a pass of one row, `attention_verify_partials_paged`
// for more): the SIMD group's sixteen fragment rows are the query heads of the KV head (the rest repeat the last head
// and are not written), a threadgroup the KV heads of one chunk. Record: [m, l, values[D]].
template <uint D, int FORMAT>
kernel void attention_chunk_partials_paged(device const float *query [[buffer(0)]],
                                           device const uchar *keys [[buffer(1)]],
                                           device const uchar *values [[buffer(2)]],
                                           device float *partials [[buffer(3)]],
                                           device const uint *table [[buffer(4)]],
                                           constant ChunkParams &params [[buffer(5)]],
                                           uint3 group [[threadgroup_position_in_grid]],
                                           uint lane [[thread_index_in_simdgroup]],
                                           uint simd_group [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(CHUNK_GROUP_SIMDS)
    const uint chunk = group.x;
    const uint kv_head = group.y * CHUNK_GROUP_SIMDS + simd_group;
    const uint row_index = group.z;
    const uint positions = params.history + row_index + 1;
    const uint chunk_first = chunk * CHUNK_POSITIONS;
    if (chunk_first >= positions || kv_head >= params.kv_heads || chunk_first < params.part_begin
        || chunk_first >= params.part_end) {
        return;
    }
#ifdef ATTENTION_PROBE_STREAM
    {
        // A probe, not attention (width 256): the chunk's key and value bytes of this head only read, sixteen loads of eight
        // bytes a lane in flight, in whole lines (1: eight rows' 512 bytes one after another) or in the value order
        // the partials once had (2: 64 bytes of each of the chunk's rows, then the next 64 bytes).
        const ulong row_bytes = ulong(params.kv_heads) * D * 2;
        uint2 acc = uint2(0);
        for (uint plane = 0; plane < 2; ++plane) {
            device const uchar *base = (plane == 0 ? keys : values) + ulong(kv_head) * D * 2;
            for (uint i = 0; i < D / 32; ++i) {
                uint2 r[16];
                #pragma unroll
                for (uint k = 0; k < 16; ++k) {
#if ATTENTION_PROBE_STREAM == 1
                    const uint group8 = i;
                    const uint byte = 32 * k + (lane % 4) * 8;
#else
                    const uint group8 = k >> 1;
                    const uint byte = 64 * i + 32 * (k & 1) + (lane % 4) * 8;
#endif
                    const uint position = min(chunk_first + group8 * 8 + lane / 4, positions - 1);
                    const ulong row = ulong(table[position / params.block_positions]) * params.block_positions
                                      + position % params.block_positions;
                    r[k] = *(device const uint2 *)(base + row * row_bytes + byte);
                }
                #pragma unroll
                for (uint k = 0; k < 16; ++k) {
                    acc ^= r[k];
                }
            }
        }
        partials[(ulong(chunk) * params.kv_heads + kv_head) * 32 + lane] = float(acc.x ^ acc.y);
        return;
    }
#endif
    const Exchange exchange = EXCHANGE_FOR(simd_group);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint per_group = params.query_heads / params.kv_heads;
    auto rows = PagedRows<FORMAT>::make(keys, values, table, params.block_positions,
                                        params.kv_heads, D);
    uint fragment_head[2];
    uint visible[2];
    device const float *row_pointer[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        fragment_head[ri] = kv_head * per_group + min(fm + 8 * ri, per_group - 1);
        visible[ri] = positions;
        row_pointer[ri] = query + (ulong(row_index) * params.query_heads + fragment_head[ri]) * D;
    }
    half q_frag[D / 16][8];
    chunk_query<D>(row_pointer, fn, q_frag);
    const float scale2 = params.scale * 1.44269504089f;
    half p[2][16];
    float m[2];
    float l[2];
    chunk_scores<D, decltype(rows), true>(q_frag, rows, kv_head, chunk_first, positions, visible, scale2,
                                          fm, fn, exchange, p, m, l);
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        const bool owned = fm + 8 * ri < per_group;
        device float *record =
            partials + ((ulong(row_index) * params.query_heads + fragment_head[ri]) * params.chunks
                        + chunk) * (D + 2);
        if (owned && fn == 0) {
            record[0] = m[ri];
            record[1] = l[ri];
        }
    }
    typename decltype(rows)::ValueRef value_refs[2][2][2];
    chunk_value_refs(rows, kv_head, chunk_first, positions, fm, value_refs);
    // Column groups in pairs, step by step, the next step's value rows read ahead across pairs too
    // (`chunk_values_step_load`).
    half4 v_next[8];
    chunk_values_step_load(value_refs, fn, 0, 0, v_next);
    #pragma unroll
    for (uint c = 0; c < D / 32; c += 2) {
        float o[2][16];
        #pragma unroll
        for (uint g = 0; g < 2; ++g) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                o[g][i] = 0.0f;
            }
        }
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            half4 v_now[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                v_now[i] = v_next[i];
            }
            if (step + 1 < 4) {
                chunk_values_step_load(value_refs, fn, c, step + 1, v_next);
            } else if (c + 2 < D / 32) {
                chunk_values_step_load(value_refs, fn, c + 2, 0, v_next);
            }
            chunk_values_step_ops(p, v_now, step, fm, fn, exchange, o);
        }
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            if (fm + 8 * ri < per_group) {
                device float *record =
                    partials + ((ulong(row_index) * params.query_heads + fragment_head[ri])
                                    * params.chunks + chunk) * (D + 2);
                #pragma unroll
                for (uint g = 0; g < 2; ++g) {
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        *(device float4 *)(record + 2 + (c + g) * 32 + nn * 16 + fn) =
                            float4(o[g][nn * 8 + ri * 4 + 0], o[g][nn * 8 + ri * 4 + 1],
                                   o[g][nn * 8 + ri * 4 + 2], o[g][nn * 8 + ri * 4 + 3]);
                    }
                }
            }
        }
    }
}

// **A verify run's decode rows** (two or more; a step's one row is `attention_chunk_partials_paged`'s, and both give a
// row the same bits, `attention_rows_have_one_answer_whichever_pass_carries_them`): one chunk of up to `CHUNK_ROW_GROUP`
// rows over up to `CHUNK_GROUP_SIMDS` KV heads a threadgroup. Grid x is chunk-major (chunk, row group), so the
// threadgroups of a chunk run side by side; the SIMD groups take the (KV head, fragment) units in turn, a KV head's
// fragments next to one another, so the SIMD groups of a threadgroup read the same key and value tiles at once. Record:
// [m, l, values[D]] a (row, head, chunk); a chunk a row does not reach has no record.
template <uint D, int FORMAT>
kernel void attention_verify_partials_paged(device const float *query [[buffer(0)]],
                                            device const uchar *keys [[buffer(1)]],
                                            device const uchar *values [[buffer(2)]],
                                            device float *partials [[buffer(3)]],
                                            device const uint *table [[buffer(4)]],
                                            constant ChunkParams &params [[buffer(5)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(CHUNK_GROUP_SIMDS)
    const uint row_groups = (params.rows + CHUNK_ROW_GROUP - 1) / CHUNK_ROW_GROUP;
    const uint chunk = group.x / row_groups;
    const uint first_row = (group.x % row_groups) * CHUNK_ROW_GROUP;
    const uint rows_here = min(CHUNK_ROW_GROUP, params.rows - first_row);
    const uint first_kv = group.y * CHUNK_GROUP_SIMDS;
    const uint chunk_first = chunk * CHUNK_POSITIONS;
    // The last row of the group sees the most positions.
    if (chunk_first >= params.history + first_row + rows_here || first_kv >= params.kv_heads
        || chunk_first < params.part_begin || chunk_first >= params.part_end) {
        return;
    }
    const Exchange exchange = EXCHANGE_FOR(simd_group);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint per_group = params.query_heads / params.kv_heads;
    auto rows = PagedRows<FORMAT>::make(keys, values, table, params.block_positions, params.kv_heads, D);
    const uint kv_here = min(CHUNK_GROUP_SIMDS, params.kv_heads - first_kv);
    const bool inside = chunk_first + CHUNK_POSITIONS <= params.history + first_row + 1;
    const uint fragments = inside ? (rows_here * per_group + 15) / 16 : rows_here;
    for (uint unit = simd_group; unit < kv_here * fragments; unit += CHUNK_GROUP_SIMDS) {
        const uint kv_head = first_kv + unit / fragments;
        const uint f = unit % fragments;
        if (inside) {
            const PackedPiece piece = packed_piece(params, kv_head, first_row, rows_here, f, fm);
            chunk_fragment_partials<D>(query, partials, rows, params, chunk, kv_head, piece, exchange, fm, fn);
        } else if (chunk_first < params.history + first_row + f + 1) {
            // At the edge a row that does not reach the chunk has no record (uniform over the SIMD group).
            const RowPiece piece = row_piece(params, kv_head, first_row + f, fm);
            chunk_fragment_partials<D>(query, partials, rows, params, chunk, kv_head, piece, exchange, fm, fn);
        }
    }
}

// Chunk records a combine lane loads before it folds them: the loads of a block are issued together
// and the fold then runs over registers, in chunk order, so the order and every operation are
// unchanged. Blocks of 32 records (more spill: 48 and 64 were 8x slower), then of 8, then one by
// one, so a short row does not walk its records one load at a time.
template <uint N>
inline void combine_block(device const float *records, uint stride, uint column, bool active, uint c,
                          thread float &M, thread float &L, thread float &accumulated) {
    float ms[N];
    float ls[N];
    float vs[N];
    #pragma unroll
    for (uint k = 0; k < N; ++k) {
        device const float *record = records + (c + k) * stride;
        ms[k] = record[0];
        ls[k] = record[1];
        vs[k] = active ? record[2 + column] : 0.0f;
    }
    #pragma unroll
    for (uint k = 0; k < N; ++k) {
        float keep;
        float take;
        merge_chunk(M, L, ms[k], ls[k], keep, take);
        accumulated = fma(vs[k], take, accumulated * keep);
    }
}

// The merge of a row's chunk records, in chunk order; a threadgroup is one SIMD group, 32 columns
// of a (head, row), so a decode row's combine spreads over every core.
kernel void attention_chunk_combine_f32(device const float *partials [[buffer(0)]],
                                        device float *output [[buffer(1)]],
                                        constant ChunkParams &params [[buffer(2)]],
                                        uint2 group [[threadgroup_position_in_grid]],
                                        uint lane [[thread_index_in_simdgroup]]) {
    const uint width = params.width;
    const uint slices = (width + 31) / 32;
    const uint head = group.x / slices;
    const uint row_index = group.y;
    const uint column = lane + 32 * (group.x % slices);
    const uint positions = params.history + row_index + 1;
    const uint used = (positions + CHUNK_POSITIONS - 1) / CHUNK_POSITIONS;
    const ulong row = ulong(row_index) * params.query_heads + head;
    const uint stride = width + 2;
    device const float *records = partials + row * params.chunks * stride;
    const bool active = column < width;
    float M = CHUNK_NEG;
    float L = 0.0f;
    float accumulated = 0.0f;
    uint c = 0;
    for (; c + 32 <= used; c += 32) {
        combine_block<32>(records, stride, column, active, c, M, L, accumulated);
    }
    for (; c + 8 <= used; c += 8) {
        combine_block<8>(records, stride, column, active, c, M, L, accumulated);
    }
    for (; c < used; ++c) {
        combine_block<1>(records, stride, column, active, c, M, L, accumulated);
    }
    if (active) {
        output[row * width + column] = accumulated * (L > 0.0f ? 1.0f / L : 0.0f);
    }
}

#define CHUNK_INSTANCES(suffix, format, width)                                                       \
    template [[host_name("attention_prefill_paged_" suffix)]] kernel void                            \
    attention_prefill_paged<width, format>(                                                          \
        device const float *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],             \
        device const uchar *values [[buffer(2)]], device float *output [[buffer(3)]],                \
        device const uint *table [[buffer(4)]], constant PagedAttentionParams &params [[buffer(5)]], \
        constant PromptPart &part [[buffer(6)]], device float *carry [[buffer(7)]],                  \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],       \
        uint simd_group [[simdgroup_index_in_threadgroup]]);                                         \
    template [[host_name("attention_chunk_partials_paged_" suffix)]] kernel void                     \
    attention_chunk_partials_paged<width, format>(                                                   \
        device const float *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],             \
        device const uchar *values [[buffer(2)]], device float *partials [[buffer(3)]],              \
        device const uint *table [[buffer(4)]], constant ChunkParams &params [[buffer(5)]],          \
        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],      \
        uint simd_group [[simdgroup_index_in_threadgroup]]);                                         \
    template [[host_name("attention_verify_partials_paged_" suffix)]] kernel void                    \
    attention_verify_partials_paged<width, format>(                                                  \
        device const float *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],             \
        device const uchar *values [[buffer(2)]], device float *partials [[buffer(3)]],              \
        device const uint *table [[buffer(4)]], constant ChunkParams &params [[buffer(5)]],          \
        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],      \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
CHUNK_INSTANCES("f16_64", 0, 64)
CHUNK_INSTANCES("f16_128", 0, 128)
CHUNK_INSTANCES("f16_256", 0, 256)
CHUNK_INSTANCES("fp8_64", 1, 64)
CHUNK_INSTANCES("fp8_128", 1, 128)
CHUNK_INSTANCES("fp8_256", 1, 256)

// ---------------------------------------------------------------------------------------------
// **The prompt's attention of a QSA layer** (TF-P02-140; the oracle's `attend` before the output gate, which
// `sigmoid_gate_f32` multiplies after), in oMLX's organisation (2026-12-13). The mask is `stream_qsa_select_u32`'s,
// `mask_stride` words a row, bit `b % 32` of word `b / 32` block `b` (positions `4b .. 4b + 3`). A row takes one of two
// kernels by its position alone (the host's `SELECTED_LIST_FROM`, `tenta_schedule::qsa::DENSE_LAST_POSITION + 1`; a
// launch each over a run's rows):
//
// - **A row that selects nothing** (it sees no more complete blocks than the budget, so the rule gives it every block it
//   attends) **is plain causal attention** (`attention_prompt_causal_paged`, as oMLX runs MLX's steel NAX attention
//   there, `attention_nax_dsplit` of mlx/backend/metal/kernels/steel/attn/kernels/steel_attention_nax.h, MIT): a
//   threadgroup is sixteen consecutive rows of one query head, two SIMD groups splitting the head, the cache walked from
//   position 0 to the tile's last row, its mask not read. Steel's tile of 64 rows (four such pairs a threadgroup
//   reading the same keys) took 1,280 us for the 2,051 rows of `selected_prompt_attention_walk_speed`, two pairs 1,086,
//   one pair 1,045 (M5 Max, diagnostic, the same bits): the pairs share the cache's lines without a threadgroup.
// - **A row that selects** walks exactly its own blocks (`attention_prompt_selected_paged`, oMLX's `qsa_nax.py`,
//   omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qsa_nax.py, Apache-2.0): a threadgroup is one
//   row and one key head, its (up to sixteen) grouped query heads the rows of one fragment, two SIMD groups splitting
//   the head; it builds the ascending list of the blocks its mask sets (the budget's 512 and the open block at most) in
//   threadgroup memory and walks it eight blocks (32 keys) a step, the open block's positions past the row masked. A
//   mask past the list's room writes the row NaN.
//
// **One step of both** (`split_attend`): each SIMD group scores its 128 dimensions of the 32 keys (four 16 x 32 x 32 ops,
// a lane's eight dimensions of an op `2 fn .. 2 fn + 7` in query and key alike, the query's halves held in registers:
// read again at each step as oMLX does, the selected walk took 2,328 against 2,162 us), the two groups add each other's
// partial scores through threadgroup memory (a + b and b + a: the same bits on both), scale and mask them, and run an
// online softmax in `f32` (the row maximum over the step, the probabilities `exp2(s - max)` and their sum in one fixed
// order, the output rescaled only where a maximum moved). P V is two 16 x 32 x 32 ops a 32 dimensions over the step's
// 32 keys, one of the probabilities rounded to half and one of their remainders `half(p - half(p))` (oMLX's `half2`: the
// two sum to `p` within 2^-24). The probabilities in half alone (relative to the running maximum, 1,030 against 1,172 us
// for the causal walk) answered the causal rows of `the_selected_prompt_attention_answers_the_oracle_...` with a worst
// `|d|` of 2.42e-5 against the replaced walk's 2.23e-5, and both kernels are bound to be no less accurate than it was
// (`WALK_BEFORE`); the unit's `f32` operands (steel's) truncate to tf32 and answered 4.2e-5. The output is divided
// by the sum once at the end. The cache is the paged half pool, read through the block table. A row's bits are a function of its own position, its own mask and the cache: steps past a row's own
// position (its tile's later rows) are masked whole and leave it as it was, exactly; a key read past the pass's last
// written position reads that position instead (masked, but a probability of zero must not meet an unwritten value).
// ---------------------------------------------------------------------------------------------
constant uint SELECTED_BLOCK_POSITIONS = 4;
// A selected row's list: the budget's 512 blocks and the open one.
constant uint SELECTED_LIST_BLOCKS = 513;
// The dimensions a SIMD group owns of a head of 256, and its 32-wide score ops.
constant uint SPLIT_DIMS = 128;
constant uint SPLIT_OPS = SPLIT_DIMS / 32;
// The keys of a step: eight blocks of four.
constant uint SPLIT_STEP_KEYS = 32;

// **A fragment's query rows in registers**: element `8 h + 4 ri + j` of op `w` is dimension `32 w + 4 h + j` past the
// lane's first (`dh * 128 + 2 fn`) of fragment row `fm + 8 ri`, the `float` rounded to half.
struct SplitQuery {
    half held[SPLIT_OPS][16];
};
inline SplitQuery split_query(device const float *const (&rows)[2]) {
    SplitQuery query;
    #pragma unroll
    for (uint w = 0; w < SPLIT_OPS; ++w) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            const float4 low = *(device const float4 *)(rows[ri] + 32 * w);
            const float4 high = *(device const float4 *)(rows[ri] + 32 * w + 4);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                query.held[w][4 * ri + j] = half(low[j]);
                query.held[w][8 + 4 * ri + j] = half(high[j]);
            }
        }
    }
    return query;
}

// The element of the paged cache where position `position`'s row begins: blocks of `1 << shift` positions (the host
// admits a power of two).
inline ulong split_cache_row(device const uint *table, uint shift, uint row_elements, uint position) {
    const uint row = (table[position >> shift] << shift) | (position & ((1u << shift) - 1u));
    return ulong(row) * row_elements;
}

// **A selected row's steps**: its list of `count` blocks, eight a step. Key row `r` of a lane (key
// `16 (r / 2) + fm + 8 (r % 2)` of the step) is slot `4 (r / 2) + fm / 4 + 2 (r % 2)` of the step's eight, position
// `fm % 4` of its block; score column `16 f + fn + j` is slot `4 f + fn / 4`, position `j`.
struct SelectedSteps {
    threadgroup const uint *list;
    uint count;
    uint position;
    device const uint *table;
    uint shift;
    uint row_elements;
    uint column;
    uint fm;
    uint fn;
    void rows(uint step, thread ulong (&at)[4]) const {
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint slot = min(step * 8 + 4 * (r >> 1) + (fm >> 2) + 2 * (r & 1), count - 1);
            const uint p = min(uint(list[slot]) * SELECTED_BLOCK_POSITIONS + (fm & 3), position);
            at[r] = split_cache_row(table, shift, row_elements, p) + column;
        }
    }
    void seen(uint step, thread bool (&ok)[16]) const {
        #pragma unroll
        for (uint f = 0; f < 2; ++f) {
            const uint slot = step * 8 + 4 * f + (fn >> 2);
            const uint first = uint(list[min(slot, count - 1)]) * SELECTED_BLOCK_POSITIONS;
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                const bool visible = slot < count && first + j <= position;
                ok[8 * f + j] = visible;
                ok[8 * f + 4 + j] = visible;
            }
        }
    }
};

// **A causal tile's steps**: the cache's positions from 0, 32 a step; key row `r` of a lane is position
// `32 step + 16 (r / 2) + fm + 8 (r % 2)` (read at `last` past the pass's last written one), score column `16 f + fn + j`
// position `32 step + 16 f + fn + j`, seen by fragment row `ri` up to its own position.
struct CausalSteps {
    uint position[2];
    uint last;
    device const uint *table;
    uint shift;
    uint row_elements;
    uint column;
    uint fm;
    uint fn;
    void rows(uint step, thread ulong (&at)[4]) const {
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            const uint p = min(step * SPLIT_STEP_KEYS + 16 * (r >> 1) + fm + 8 * (r & 1), last);
            at[r] = split_cache_row(table, shift, row_elements, p) + column;
        }
    }
    void seen(uint step, thread bool (&ok)[16]) const {
        #pragma unroll
        for (uint f = 0; f < 2; ++f) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    ok[8 * f + 4 * ri + j] = step * SPLIT_STEP_KEYS + 16 * f + fn + j <= position[ri];
                }
            }
        }
    }
};

// One op's 32 dimensions of a fragment row's output over its sum, at `destination` (the lane's eight of them; element
// `8 h + 4 ri + j` of `o` is dimension `4 h + j` of row `ri`).
inline void split_store(thread const float (&o)[16], thread const float (&inverse)[2], thread const bool (&write)[2],
                        device float *const (&destination)[2], uint w) {
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (write[ri]) {
            *(device float4 *)(destination[ri] + 32 * w) =
                float4(o[4 * ri], o[4 * ri + 1], o[4 * ri + 2], o[4 * ri + 3]) * inverse[ri];
            *(device float4 *)(destination[ri] + 32 * w + 4) =
                float4(o[8 + 4 * ri], o[8 + 4 * ri + 1], o[8 + 4 * ri + 2], o[8 + 4 * ri + 3]) * inverse[ri];
        }
    }
}

// **The walk of one SIMD group's half of a head** over `steps` steps of 32 keys (see the section's head): `keys` and
// `values` the paged cache's halves, `Steps` where a step's key rows are and which scores a row sees, `mine` and `peer`
// the two halves' score scratch (256 floats each). Writes the rows `write` names at `destination`.
//
// The output stays in the lane's registers and enters and leaves each P V op's destination around it (steel's
// `NAXTile`s): a destination tensor held across the walk and rescaled only where a maximum moved (oMLX's) gave a row
// twice its value in some launches and not in others (the 2,051 causal rows of `selected_prompt_attention_walk_speed`,
// 2026-12-13), and rescaled at every step it was slower than this.
template <typename Steps>
inline void split_attend(thread const SplitQuery &query, device const half *keys, device const half *values, uint steps,
                         thread const Steps &walk, float scale2, threadgroup float *mine,
                         threadgroup const float *peer, Exchange exchange, uint lane, uint fm, uint fn,
                         thread const bool (&write)[2], device float *const (&destination)[2]) {
    constexpr auto score_descriptor = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<score_descriptor, execution_simdgroup> score_op;
    constexpr auto value_descriptor = matmul2d_descriptor(
        16, 32, 32, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<value_descriptor, execution_simdgroup> value_op;
    float o[SPLIT_OPS][16];
    #pragma unroll
    for (uint w = 0; w < SPLIT_OPS; ++w) {
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            o[w][i] = 0.0f;
        }
    }
    float row_max[2] = {CHUNK_NEG, CHUNK_NEG};
    float row_sum[2] = {0.0f, 0.0f};
    // a step's key rows found a step ahead (oMLX's `fetch`): the list and the table read before the keys wait on them
    ulong ahead[4];
    walk.rows(0, ahead);
    for (uint step = 0; step < steps; ++step) {
        ulong at[4];
        #pragma unroll
        for (uint r = 0; r < 4; ++r) {
            at[r] = ahead[r];
        }
        if (step + 1 < steps) {
            walk.rows(step + 1, ahead);
        }
        // S = Q K^T over this half: one 16 x 32 x 32 op each 32 dimensions
        float s[16];
        {
            auto qa = score_op.get_left_input_cooperative_tensor<half, half, float>();
            auto kb = score_op.get_right_input_cooperative_tensor<half, half, float>();
            auto sc = score_op.get_destination_cooperative_tensor<decltype(qa), decltype(kb), float>();
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                sc[i] = 0.0f;
            }
            #pragma unroll
            for (uint w = 0; w < SPLIT_OPS; ++w) {
                half q_hand[16];
                #pragma unroll
                for (uint e = 0; e < 16; ++e) {
                    q_hand[e] = query.held[w][e];
                }
                half k_hand[32];
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    const vec<half, 8> k = *(device const vec<half, 8> *)(keys + at[r] + 32 * w);
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        k_hand[8 * (r >> 1) + 4 * (r & 1) + j] = k[j];
                        k_hand[16 + 8 * (r >> 1) + 4 * (r & 1) + j] = k[4 + j];
                    }
                }
                operand_in<OPERAND_A32>(qa, q_hand, exchange, fm, fn);
                operand_in<OPERAND_B32>(kb, k_hand, exchange, fm, fn);
                score_op.run(qa, kb, sc);
            }
            result_out(sc, s, exchange, fm, fn);
        }
        // the other half's partial scores, eight a lane at a time (oMLX's)
        #pragma unroll
        for (uint g = 0; g < 2; ++g) {
            *(threadgroup float4 *)(mine + lane * 8) = float4(s[8 * g], s[8 * g + 1], s[8 * g + 2], s[8 * g + 3]);
            *(threadgroup float4 *)(mine + lane * 8 + 4) =
                float4(s[8 * g + 4], s[8 * g + 5], s[8 * g + 6], s[8 * g + 7]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float4 low = *(threadgroup const float4 *)(peer + lane * 8);
            const float4 high = *(threadgroup const float4 *)(peer + lane * 8 + 4);
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                s[8 * g + j] += low[j];
                s[8 * g + 4 + j] += high[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        bool ok[16];
        walk.seen(step, ok);
        #pragma unroll
        for (uint e = 0; e < 16; ++e) {
            s[e] = ok[e] ? s[e] * scale2 : CHUNK_NEG;
        }
        // the online softmax of fragment rows fm (ri 0) and fm + 8 (ri 1): element 8 f + 4 ri + j
        float factor[2];
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            float m = CHUNK_NEG;
            #pragma unroll
            for (uint f = 0; f < 2; ++f) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    m = max(m, s[8 * f + 4 * ri + j]);
                }
            }
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            const float next = max(row_max[ri], m);
            float sum = 0.0f;
            #pragma unroll
            for (uint f = 0; f < 2; ++f) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    const float p = exp2(s[8 * f + 4 * ri + j] - next);
                    s[8 * f + 4 * ri + j] = p;
                    sum += p;
                }
            }
            sum += simd_shuffle_xor(sum, ushort(1));
            sum += simd_shuffle_xor(sum, ushort(8));
            factor[ri] = exp2(row_max[ri] - next);
            row_max[ri] = next;
            row_sum[ri] = fma(row_sum[ri], factor[ri], sum);
        }
        // the output rescaled where a row's maximum moved (a factor of one is no change)
        if (simd_any(factor[0] != 1.0f || factor[1] != 1.0f)) {
            #pragma unroll
            for (uint w = 0; w < SPLIT_OPS; ++w) {
                #pragma unroll
                for (uint e = 0; e < 16; ++e) {
                    o[w][e] *= factor[(e >> 2) & 1];
                }
            }
        }
        // O += P V: the step's 32 keys' probabilities in half, then their remainders, one op each a 32 dimensions
        // over the same value rows
        {
            auto pa = value_op.get_left_input_cooperative_tensor<half, half, float>();
            auto pl = value_op.get_left_input_cooperative_tensor<half, half, float>();
            half p_hand[16];
            half p_low[16];
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                p_hand[i] = half(s[i]);
                p_low[i] = half(s[i] - float(p_hand[i]));
            }
            operand_in<OPERAND_A32>(pa, p_hand, exchange, fm, fn);
            operand_in<OPERAND_A32>(pl, p_low, exchange, fm, fn);
            #pragma unroll
            for (uint w = 0; w < SPLIT_OPS; ++w) {
                auto vb = value_op.get_right_input_cooperative_tensor<half, half, float>();
                auto oc = value_op.get_destination_cooperative_tensor<decltype(pa), decltype(vb), float>();
                vec<half, 8> v[4];
                #pragma unroll
                for (uint r = 0; r < 4; ++r) {
                    v[r] = *(device const vec<half, 8> *)(values + at[r] + 32 * w);
                }
                half v_hand[32];
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            v_hand[8 * (2 * kh + nn) + j] = v[2 * kh][4 * nn + j];
                            v_hand[8 * (2 * kh + nn) + 4 + j] = v[2 * kh + 1][4 * nn + j];
                        }
                    }
                }
                operand_in<OPERAND_V32>(vb, v_hand, exchange, fm, fn);
                result_in(oc, o[w], exchange, fm, fn);
                value_op.run(pa, vb, oc);
                value_op.run(pl, vb, oc);
                result_out(oc, o[w], exchange, fm, fn);
            }
        }
    }
    float inverse[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        inverse[ri] = row_sum[ri] > 0.0f ? 1.0f / row_sum[ri] : 0.0f;
    }
    #pragma unroll
    for (uint w = 0; w < SPLIT_OPS; ++w) {
        split_store(o[w], inverse, write, destination, w);
    }
}

// **The causal rows' launch**: `query_heads` times `ceil(tokens / 16)` threadgroups of two SIMD groups, sixteen rows of
// one query head each, SIMD group `g` the head's half `g`.
template <uint D>
kernel void attention_prompt_causal_paged(device const float *query [[buffer(0)]],
                                          device const uchar *keys [[buffer(1)]],
                                          device const uchar *values [[buffer(2)]],
                                          device float *output [[buffer(3)]],
                                          device const uint *table [[buffer(4)]],
                                          constant PagedAttentionParams &params [[buffer(5)]],
                                          uint2 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
    static_assert(D == 2 * SPLIT_DIMS, "two SIMD groups split a head of 256");
    EXCHANGE_DECLARE(2)
    threadgroup float scores[2][8 * 32];
    const uint dh = simd_group;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint head = group.x;
    const uint query_heads = params.query_heads;
    const uint kv_head = head / (query_heads / params.kv_heads);
    const uint tile_first = group.y * 16;
    const uint tile_last = min(tile_first + 16, params.tokens) - 1;
    const uint column = kv_head * D + dh * SPLIT_DIMS + 2 * fn;
    CausalSteps walk;
    walk.last = params.history + params.tokens - 1;
    walk.table = table;
    walk.shift = ctz(params.block_positions);
    walk.row_elements = params.kv_heads * D;
    walk.column = column;
    walk.fm = fm;
    walk.fn = fn;
    device const float *query_rows[2];
    bool write[2];
    device float *destination[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        const uint token = tile_first + fm + 8 * ri;
        const uint clamped = min(token, params.tokens - 1);
        walk.position[ri] = params.history + clamped;
        write[ri] = token < params.tokens;
        query_rows[ri] = query + (ulong(clamped) * query_heads + head) * D + dh * SPLIT_DIMS + 2 * fn;
        destination[ri] = output + (ulong(clamped) * query_heads + head) * D + dh * SPLIT_DIMS + 2 * fn;
    }
    const SplitQuery held = split_query(query_rows);
    const uint steps = (params.history + tile_last) / SPLIT_STEP_KEYS + 1;
    split_attend(held, (device const half *)keys, (device const half *)values, steps, walk,
                        params.scale * 1.44269504089f, scores[dh], scores[1 - dh],
                 EXCHANGE_FOR(simd_group), lane, fm, fn, write, destination);
}

// **The selected rows' launch**: `kv_heads` times `tokens` threadgroups of two SIMD groups, one row and one key head
// each, `mask_stride` the mask's words a row.
template <uint D>
kernel void attention_prompt_selected_paged(device const float *query [[buffer(0)]],
                                            device const uchar *keys [[buffer(1)]],
                                            device const uchar *values [[buffer(2)]],
                                            device float *output [[buffer(3)]],
                                            device const uint *table [[buffer(4)]],
                                            constant PagedAttentionParams &params [[buffer(5)]],
                                            device const uint *mask [[buffer(6)]],
                                            constant uint &mask_stride [[buffer(7)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    static_assert(D == 2 * SPLIT_DIMS, "two SIMD groups split a head of 256");
    EXCHANGE_DECLARE(2)
    threadgroup uint list[SELECTED_LIST_BLOCKS];
    threadgroup uint listed;
    threadgroup float scores[2][16 * 32];
    const uint kv_head = group.x;
    const uint token = group.y;
    const uint dh = simd_group;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint query_heads = params.query_heads;
    const uint heads = query_heads / params.kv_heads;
    const uint position = params.history + token;
    // the list (the first SIMD group's): each lane a word of 32 blocks, its set bits in ascending order after the lanes
    // and words before it
    if (dh == 0) {
        const uint attended = position / SELECTED_BLOCK_POSITIONS + 1;
        const uint words = (attended + 31) / 32;
        device const uint *row_mask = mask + ulong(token) * mask_stride;
        uint count = 0;
        for (uint first_word = 0; first_word < words; first_word += 32) {
            const uint w = first_word + lane;
            uint word = w < words ? row_mask[w] : 0u;
            if (w + 1 == words && attended % 32 != 0) {
                word &= (1u << (attended % 32)) - 1u;
            }
            const uint set = popcount(word);
            uint at = count + simd_prefix_exclusive_sum(set);
            while (word != 0u) {
                if (at < SELECTED_LIST_BLOCKS) {
                    list[at] = w * 32 + ctz(word);
                }
                ++at;
                word &= word - 1u;
            }
            count += simd_sum(set);
        }
        if (lane == 0) {
            listed = count;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = listed;
    if (count > SELECTED_LIST_BLOCKS) {
        // a list the shared rule never makes (its budget and the open block are 513): the row's heads are written NaN,
        // so the host's no-number rule names the row, never a walk cut short
        for (uint h = 0; h < heads; ++h) {
            device float *poisoned =
                output + (ulong(token) * query_heads + kv_head * heads + h) * D + dh * SPLIT_DIMS + lane * 4;
            *(device float4 *)poisoned = float4(NAN);
        }
        return;
    }
    const uint column = kv_head * D + dh * SPLIT_DIMS + 2 * fn;
    const SelectedSteps walk{list, max(count, 1u), position, table, ctz(params.block_positions), params.kv_heads * D,
                             column, fm, fn};
    device const float *query_rows[2];
    bool write[2];
    device float *destination[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        const uint head = kv_head * heads + (fm + 8 * ri) % heads;
        write[ri] = fm + 8 * ri < heads;
        query_rows[ri] = query + (ulong(token) * query_heads + head) * D + dh * SPLIT_DIMS + 2 * fn;
        destination[ri] = output + (ulong(token) * query_heads + head) * D + dh * SPLIT_DIMS + 2 * fn;
    }
    const uint steps = (count + 7) / 8;
    const SplitQuery held = split_query(query_rows);
    split_attend(held, (device const half *)keys, (device const half *)values, steps, walk,
                       params.scale * 1.44269504089f, scores[dh], scores[1 - dh], EXCHANGE_FOR(simd_group), lane, fm, fn,
                 write, destination);
}

template [[host_name("attention_prompt_causal_paged_f16_256")]] kernel void attention_prompt_causal_paged<256>(
    device const float *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
    device const uchar *values [[buffer(2)]], device float *output [[buffer(3)]],
    device const uint *table [[buffer(4)]], constant PagedAttentionParams &params [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]);
template [[host_name("attention_prompt_selected_paged_f16_256")]] kernel void attention_prompt_selected_paged<256>(
    device const float *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],
    device const uchar *values [[buffer(2)]], device float *output [[buffer(3)]],
    device const uint *table [[buffer(4)]], constant PagedAttentionParams &params [[buffer(5)]],
    device const uint *mask [[buffer(6)]], constant uint &mask_stride [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
    uint simd_group [[simdgroup_index_in_threadgroup]]);

// ---------------------------------------------------------------------------------------------
// **Gemma 4's attention** (ADR-0016 amendment of 2026-12-02, slice 7): the dense engine's chunk walk over a pool laid
// out by `tenta_pool_runtime::KvRows`, its instances Gemma's own.
// - **The layer's place in a row.** A pool row is `row_elements` halves; a layer reads its keys and values at `offset`
//   within it (two sliding layers share a row of 512 at 0 and 256, a full layer takes it whole), its key heads `width`
//   apart from there.
// - **The window.** A sliding layer's row at position `p` sees `max(0, p + 1 − window) ..= p`; `window` 0 sees every
//   position. The prompt walk of sixteen rows starts at the chunk that holds its first row's lowest position, and a
//   decode row's partials write no record for a chunk wholly below its window, the combine starting at the row's own
//   first chunk. A later row of the walk skips a chunk wholly below its own window (its merge and its accumulation),
//   as its decode never computes that chunk, so the prompt and the decode give a row the same bits.
// - **An infinite score answers a NaN head** (`chunk_scores_within`'s `InfiniteIsNan`).
// Every chunk runs `chunk_scores_within`, `chunk_value_refs` and the value ops in the dense engine's order.
// ---------------------------------------------------------------------------------------------

struct Gemma4Reading {
    uint row_elements;
    uint offset;
    uint window;
};

inline uint gemma4_low(uint visible, uint window) {
    return window != 0 && visible > window ? visible - window : 0;
}

inline ElementRows<half, PagedCache> gemma4_rows(device const uchar *keys, device const uchar *values,
                                                 device const uint *table, uint block_positions,
                                                 constant Gemma4Reading &reading, uint width) {
    return ElementRows<half, PagedCache>{(device const half *)keys + reading.offset,
                                         (device const half *)values + reading.offset,
                                         PagedCache{table, block_positions}, ulong(reading.row_elements), width};
}

// **The carry of one lane of one SIMD group of Gemma 4's prompt walk between two parts of a span** (ADR-0069 B3; the
// host's `gemma4_prompt_carry_bytes`): row_max[2], row_sum[2], then the group's share of the accumulation,
// accumulated[OWN_GROUPS][16] (OWN_GROUPS = D / 32 / NAX_SIMD_GROUPS): a row group's sixteen rows of a head, its
// NAX_SIMD_GROUPS SIMD groups of 32 lanes.
template <uint D>
inline device float *gemma4_prompt_carry(device float *carry, constant PromptPart &part, uint head, uint first_token,
                                         uint simd_group, uint lane) {
    const ulong record =
        ((ulong(head) * part.token_groups + first_token / 16) * NAX_SIMD_GROUPS + simd_group) * 32 + lane;
    return carry + record * (4 + D / 32 / NAX_SIMD_GROUPS * 16);
}

// **The prompt: row groups of sixteen query rows (consecutive positions of one seat) of one head a threadgroup, each
// row group's four SIMD groups sharing its rows** (2026-12-04; `ROW_GROUPS` 2026-12-09). The walk takes the chunks two at
// a time: each SIMD group computes the scores of one 32-position sub-block of the pair (`chunk_score_block`) into
// threadgroup memory, then every group of its row group reads all four and takes each chunk's probabilities, maximum and
// denominator (`chunk_probabilities`), merges the chunk and accumulates the values of its own quarter of the columns. A
// score is the ops of its own row and position wherever it is computed, every group reduces the same scores in the same
// order, and a column group's values are independent of every other's, so each element has the bits a SIMD group
// walking all the columns gave it, and a row's prompt bits stay its decode's.
// A lane holds a quarter of the accumulators (64 floats at width 512, where the whole width held 256 and spilled).
// **The query is read as its half copy** (2026-12-09): the query's norm and rotary write it beside the `float`s
// (`gemma4_head_norm_rotary_half_f32`, the same rounding of the same floats `chunk_query` made), and each lane reads its
// fragments where the copy lies (`DeviceQuery`) instead of reading `float`s and converting them at every score op: the
// same halves, so the same scores, at half the bytes read. Held in every lane's registers they took 128 of them, and the
// walk at 32K positions ran 2.2 times slower; held once in threadgroup memory (16 KB at width 512) they cost the core
// threadgroups, and the walk at the 32K end ran 6 % slower (`gemma4_prompt_walk_speed`).
// **`ROW_GROUPS` row groups a threadgroup** (two where the head layout's row of `GEMMA4_PROMPT_TWO_ROW_GROUPS` says, as
// mlx's 32-row tile at width 512; hand layout alone, since eight groups' exchange scratch passes the threadgroup memory):
// each row group runs exactly the work of a threadgroup of sixteen rows (its own scores, probabilities, merges and
// quarter columns, its own carry record), and the row groups walk one grid of chunk pairs from the first row group's
// first chunk, so a chunk's keys and values are read by all of them while they are in the cache. A row group takes a
// chunk only between its own first chunk and its own end, as it did alone (a chunk before its first is wholly below
// every row's window and was never merged), and a row group past the pass's last row takes none and stores nothing, so
// every row keeps its bits.
// Under HALF each output value is also written as the half copy the output product reads (`f32_to_f16`'s rounding of
// the same float), at the same element of `half_output`.
// **The prompt walk's score loop runs two ops an unrolled trip** (2026-12-15): each 32-wide op's keys loaded just before
// it, as the whole unroll loads them, but the compiler holds two ops' loads in flight where the whole unroll hoisted all
// sixteen (width 512) and waited on them together. The same loads and ops in the same order: the bits are the whole
// unroll's. Measured on the walk (`gemma4_prompt_walk_speed`, the row "the whole unroll" keeps the old count): the 31B's
// full layers 1 to 5 % faster (most at short range), its sliding layers 5 to 6 %; four (and keys loaded an op ahead)
// were 7 to 15 % slower.
#ifndef GEMMA4_PROMPT_SCORE_UNROLL
#define GEMMA4_PROMPT_SCORE_UNROLL 2
#endif
template <uint D, bool HALF, uint ROW_GROUPS>
kernel void gemma4_attention_prompt(device const half *query [[buffer(0)]],
                                    device const uchar *keys [[buffer(1)]],
                                    device const uchar *values [[buffer(2)]],
                                    device float *output [[buffer(3)]],
                                    device const uint *table [[buffer(4)]],
                                    constant PagedAttentionParams &params [[buffer(5)]],
                                    constant Gemma4Reading &reading [[buffer(6)]],
                                    device half *half_output [[buffer(7)]],
                                    constant PromptPart &part [[buffer(8)]],
                                    device float *carry [[buffer(9)]],
                                    uint2 group [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint threadgroup_simd [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(NAX_SIMD_GROUPS * ROW_GROUPS)
    threadgroup float shared_scores[ROW_GROUPS][NAX_SIMD_GROUPS][32][16];
    // a threadgroup's tile: uniform over its groups, so every barrier below is reached by all of them
    const uint tile_first = group.y * 16 * ROW_GROUPS;
    if (tile_first >= params.tokens) {
        return;
    }
    const uint row_group = threadgroup_simd / NAX_SIMD_GROUPS;
    const uint first_token = tile_first + 16 * row_group;
    // a row group past the pass's last row walks the barriers alone
    const bool rows_here = first_token < params.tokens;
    const Exchange exchange = EXCHANGE_FOR(threadgroup_simd);
    // the SIMD group's place within its row group
    const uint simd_group = threadgroup_simd % NAX_SIMD_GROUPS;
    constexpr uint OWN_GROUPS = D / 32 / NAX_SIMD_GROUPS;
    const uint own_first = simd_group * OWN_GROUPS;
    const uint head = group.x;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint query_heads = params.query_heads;
    const uint kv_head = head / (query_heads / params.kv_heads);
    const auto rows = gemma4_rows(keys, values, table, params.block_positions, reading, D);
    const uint total_positions = params.history + params.tokens;
    const uint own_limit = params.history + min(first_token + 16, params.tokens);

    uint row_token[2];
    uint visible[2];
    uint low[2];
    device const half *row_pointer[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        row_token[ri] = first_token + fm + 8 * ri;
        visible[ri] = params.history + row_token[ri] + 1;
        low[ri] = gemma4_low(visible[ri], reading.window);
        row_pointer[ri] = query + (ulong(min(row_token[ri], params.tokens - 1)) * query_heads + head) * D;
    }
#if MATRIX_HAND_LAYOUT
    const DeviceQuery q_frag{{row_pointer[0], row_pointer[1]}, fn};
    typedef DeviceQuery PromptQuery;
#else
    half q_frag[D / 16][8];
    chunk_query<D>(row_pointer, fn, q_frag);
    typedef half PromptQuery[D / 16][8];
#endif

    float accumulated[OWN_GROUPS][16];
    #pragma unroll
    for (uint c = 0; c < OWN_GROUPS; ++c) {
        #pragma unroll
        for (uint e = 0; e < 16; ++e) {
            accumulated[c][e] = 0.0f;
        }
    }
    float row_max[2] = {CHUNK_NEG, CHUNK_NEG};
    float row_sum[2] = {0.0f, 0.0f};
    // **a part after the first resumes** what this lane stored at the part before it (`gemma4_prompt_carry`)
    if (rows_here && !(part.flags & PART_FIRST)) {
        device const float *from = gemma4_prompt_carry<D>(carry, part, head, first_token, simd_group, lane);
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            row_max[ri] = from[ri];
            row_sum[ri] = from[2 + ri];
        }
        #pragma unroll
        for (uint c = 0; c < OWN_GROUPS; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                accumulated[c][e] = from[4 + c * 16 + e];
            }
        }
    }
    const float scale2 = params.scale * 1.44269504089f;
    // the walk's first chunk: the one that holds the lowest position its first row sees, or the part's first; its end
    // the part's (a resident dispatch's part is every chunk)
    const uint walk_first = max(
        gemma4_low(params.history + first_token + 1, reading.window) / CHUNK_POSITIONS * CHUNK_POSITIONS,
        part.chunk_begin);
    const uint part_limit = rows_here ? min(own_limit, part.chunk_end) : 0;
    // the threadgroup's walk: from its first row group's first chunk to its last row's end
    const uint tile_walk_first = max(
        gemma4_low(params.history + tile_first + 1, reading.window) / CHUNK_POSITIONS * CHUNK_POSITIONS,
        part.chunk_begin);
    const uint tile_limit = min(params.history + min(tile_first + 16 * ROW_GROUPS, params.tokens), part.chunk_end);
    for (uint pair_first = tile_walk_first; pair_first < tile_limit; pair_first += 2 * CHUNK_POSITIONS) {
        // this group's sub-block of the pair: chunk simd_group / 2, sub-block simd_group % 2
        const uint job_chunk = pair_first + (simd_group >> 1) * CHUNK_POSITIONS;
        if (job_chunk >= walk_first && job_chunk < part_limit) {
            float s[16];
            chunk_score_block<D, decltype(rows), true, false, NoStage, true, PromptQuery, GEMMA4_PROMPT_SCORE_UNROLL>(
                q_frag, rows, kv_head, job_chunk + 32 * (simd_group & 1), total_positions, low, visible, scale2, fm,
                fn, exchange, s);
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                shared_scores[row_group][simd_group][lane][e] = s[e];
            }
        }
#ifndef ATTENTION_PROBE_NO_BARRIERS
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
        for (uint taken = 0; taken < 2; ++taken) {
            const uint chunk_first = pair_first + taken * CHUNK_POSITIONS;
            if (chunk_first >= part_limit) {
                break;
            }
            if (chunk_first < walk_first) {
                continue;
            }
            float s[2][16];
            #pragma unroll
            for (uint sb = 0; sb < 2; ++sb) {
                #pragma unroll
                for (uint e = 0; e < 16; ++e) {
                    s[sb][e] = shared_scores[row_group][taken * 2 + sb][lane][e];
                }
            }
            half p[2][16];
            float m[2];
            float l[2];
#ifndef ATTENTION_PROBE_NO_SOFTMAX
            chunk_probabilities(s, p, m, l);
#else
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                p[0][e] = half(s[0][e]);
                p[1][e] = half(s[1][e]);
            }
            m[0] = s[0][0];
            m[1] = s[1][0];
            l[0] = 1.0f;
            l[1] = 1.0f;
#endif
            float keep[2];
            float take[2];
            // a chunk wholly below a row's window is not that row's: its decode never computes it either
            bool merged[2];
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                merged[ri] = chunk_first + CHUNK_POSITIONS > low[ri];
                if (merged[ri]) {
                    merge_chunk(row_max[ri], row_sum[ri], m[ri], l[ri], keep[ri], take[ri]);
                }
            }
            // **a row group's values are read to its own last row, never past it** (2026-12-16): a position past
            // it weighs zero in every row of the group, and zero times a later row's NaN value is NaN, so a load past
            // it would make a row's bits depend on a later row's values and on where the pass is cut; clamped at the
            // group's end, as a decode row clamps at its own, it reads a value the group sees
            typename decltype(rows)::ValueRef value_refs[2][2][2];
            chunk_value_refs(rows, kv_head, chunk_first, own_limit, fm, value_refs);
            half4 v_next[8];
            chunk_values_sub_load(value_refs, fn, own_first, 0, v_next);
            #pragma unroll
            for (uint c = 0; c < OWN_GROUPS; ++c) {
                float o[16];
                #pragma unroll
                for (uint e = 0; e < 16; ++e) {
                    o[e] = 0.0f;
                }
                #pragma unroll
                for (uint sb = 0; sb < 2; ++sb) {
                    half4 v_now[8];
                    #pragma unroll
                    for (uint i = 0; i < 8; ++i) {
                        v_now[i] = v_next[i];
                    }
                    if (sb == 0) {
                        chunk_values_sub_load(value_refs, fn, own_first + c, 1, v_next);
                    } else if (c + 1 < OWN_GROUPS) {
                        chunk_values_sub_load(value_refs, fn, own_first + c + 1, 0, v_next);
                    }
                    chunk_values_sub_op(p, v_now, sb, fm, fn, exchange, o);
                }
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        if (merged[ri]) {
                            #pragma unroll
                            for (uint j = 0; j < 4; ++j) {
                                const uint e = nn * 8 + ri * 4 + j;
                                accumulated[c][e] = fma(o[e], take[ri], accumulated[c][e] * keep[ri]);
                            }
                        }
                    }
                }
            }
        }
        // the next pair's scores overwrite these only after every group has read them
#ifndef ATTENTION_PROBE_NO_BARRIERS
        threadgroup_barrier(mem_flags::mem_threadgroup);
#endif
    }
    // **a part before the last stores** its running maximum, sum and accumulation in place of the output
    if (!(part.flags & PART_LAST)) {
        if (!rows_here) {
            return;
        }
        device float *to = gemma4_prompt_carry<D>(carry, part, head, first_token, simd_group, lane);
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            to[ri] = row_max[ri];
            to[2 + ri] = row_sum[ri];
        }
        #pragma unroll
        for (uint c = 0; c < OWN_GROUPS; ++c) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                to[4 + c * 16 + e] = accumulated[c][e];
            }
        }
        return;
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (row_token[ri] < params.tokens) {
            const float inverse = row_sum[ri] > 0.0f ? 1.0f / row_sum[ri] : 0.0f;
            device float *destination = output + (ulong(row_token[ri]) * query_heads + head) * D;
            #pragma unroll
            for (uint c = 0; c < OWN_GROUPS; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    float4 v = float4(accumulated[c][nn * 8 + ri * 4 + 0], accumulated[c][nn * 8 + ri * 4 + 1],
                                      accumulated[c][nn * 8 + ri * 4 + 2], accumulated[c][nn * 8 + ri * 4 + 3]);
                    const float4 value = v * inverse;
                    *(device float4 *)(destination + (own_first + c) * 32 + nn * 16 + fn) = value;
                    if (HALF) {
                        *(device half4 *)(half_output + (ulong(row_token[ri]) * query_heads + head) * D +
                                          (own_first + c) * 32 + nn * 16 + fn) = half4(value);
                    }
                }
            }
        }
    }
}

// One chunk of decode row `group.z` (row `r` at position `history + r`): a SIMD group's sixteen fragment rows are the
// query heads of a KV head (the rest repeat the last head and are not written). A threadgroup takes the KV heads of one
// chunk, one a SIMD group; under SPREAD it takes KV head `group.y` alone: SIMD groups 0 and 1 score one 32-position
// sub-block each (`chunk_score_block`, each score the ops of its own row and position alone) and hand the scores to every
// group through threadgroup memory, every group takes the chunk's probabilities from them (`chunk_probabilities`, the
// order `chunk_scores_within` keeps), and every SIMD group answers its own pairs of 32 value columns, so a one-row pass,
// whose lone KV head left three of four groups idle, spreads a chunk's scores and columns over the threadgroup. Each
// score and each column's sum is the same either way. A chunk wholly below the row's window, or past its position, writes no record. Record: [m, l,
// values[D]].
template <uint D, bool SPREAD>
kernel void gemma4_attention_partials(device const float *query [[buffer(0)]],
                                      device const uchar *keys [[buffer(1)]],
                                      device const uchar *values [[buffer(2)]],
                                      device float *partials [[buffer(3)]],
                                      device const uint *table [[buffer(4)]],
                                      constant ChunkParams &params [[buffer(5)]],
                                      constant Gemma4Reading &reading [[buffer(6)]],
                                      uint3 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint simd_group [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(CHUNK_GROUP_SIMDS)
    const uint chunk = group.x;
    const uint kv_head = SPREAD ? group.y : group.y * CHUNK_GROUP_SIMDS + simd_group;
    const uint row_index = group.z;
    const uint positions = params.history + row_index + 1;
    const uint chunk_first = chunk * CHUNK_POSITIONS;
    const uint row_low = gemma4_low(positions, reading.window);
    if (chunk_first >= positions || chunk_first + CHUNK_POSITIONS <= row_low || kv_head >= params.kv_heads ||
        chunk_first < params.part_begin || chunk_first >= params.part_end) {
        return;
    }
    const Exchange exchange = EXCHANGE_FOR(simd_group);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint per_group = params.query_heads / params.kv_heads;
    const auto rows = gemma4_rows(keys, values, table, params.block_positions, reading, D);
    uint fragment_head[2];
    uint visible[2];
    uint low[2];
    device const float *row_pointer[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        fragment_head[ri] = kv_head * per_group + min(fm + 8 * ri, per_group - 1);
        visible[ri] = positions;
        low[ri] = row_low;
        row_pointer[ri] = query + (ulong(row_index) * params.query_heads + fragment_head[ri]) * D;
    }
    const float scale2 = params.scale * 1.44269504089f;
    half p[2][16];
    float m[2];
    float l[2];
    // under SPREAD: SIMD groups 0 and 1 score a 32-position sub-block each, a lane's sixteen scores at
    // `(sub-block * 32 + lane) * 16`, and every SIMD group takes the chunk's probabilities from both alike
    threadgroup float shared_scores[SPREAD ? 2 * 32 * 16 : 1];
    if (!SPREAD) {
        half q_frag[D / 16][8];
        chunk_query<D>(row_pointer, fn, q_frag);
        chunk_scores_within<D, decltype(rows), true, true, NoStage, true>(
            q_frag, rows, kv_head, chunk_first, positions, low, visible, scale2, fm, fn, exchange, p, m, l);
    } else {
        if (simd_group < 2) {
            half q_frag[D / 16][8];
            chunk_query<D>(row_pointer, fn, q_frag);
            float own[16];
            chunk_score_block<D, decltype(rows), true, true, NoStage, true>(
                q_frag, rows, kv_head, chunk_first + 32 * simd_group, positions, low, visible, scale2, fm, fn,
                exchange, own);
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                shared_scores[(simd_group * 32 + lane) * 16 + i] = own[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scores[2][16];
        #pragma unroll
        for (uint sb = 0; sb < 2; ++sb) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                scores[sb][i] = shared_scores[(sb * 32 + lane) * 16 + i];
            }
        }
        chunk_probabilities(scores, p, m, l);
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        device float *record =
            partials + ((ulong(row_index) * params.query_heads + fragment_head[ri]) * params.chunks + chunk) * (D + 2);
        if (fm + 8 * ri < per_group && fn == 0 && (!SPREAD || simd_group == 0)) {
            record[0] = m[ri];
            record[1] = l[ri];
        }
    }
    typename decltype(rows)::ValueRef value_refs[2][2][2];
    chunk_value_refs(rows, kv_head, chunk_first, positions, fm, value_refs);
    // the pairs of value columns this SIMD group answers: every pair, or under SPREAD `2 * simd_group`, then every
    // `2 * CHUNK_GROUP_SIMDS` on
    const uint first_pair = SPREAD ? 2 * simd_group : 0;
    constexpr uint pair_step = SPREAD ? 2 * CHUNK_GROUP_SIMDS : 2;
    if (first_pair >= D / 32) {
        return;
    }
    half4 v_next[8];
    chunk_values_step_load(value_refs, fn, first_pair, 0, v_next);
    #pragma unroll
    for (uint c = first_pair; c < D / 32; c += pair_step) {
        float o[2][16];
        #pragma unroll
        for (uint g = 0; g < 2; ++g) {
            #pragma unroll
            for (uint i = 0; i < 16; ++i) {
                o[g][i] = 0.0f;
            }
        }
        #pragma unroll
        for (uint step = 0; step < 4; ++step) {
            half4 v_now[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                v_now[i] = v_next[i];
            }
            if (step + 1 < 4) {
                chunk_values_step_load(value_refs, fn, c, step + 1, v_next);
            } else if (c + pair_step < D / 32) {
                chunk_values_step_load(value_refs, fn, c + pair_step, 0, v_next);
            }
            chunk_values_step_ops(p, v_now, step, fm, fn, exchange, o);
        }
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            if (fm + 8 * ri < per_group) {
                device float *record =
                    partials + ((ulong(row_index) * params.query_heads + fragment_head[ri]) * params.chunks + chunk)
                                   * (D + 2);
                #pragma unroll
                for (uint g = 0; g < 2; ++g) {
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        *(device float4 *)(record + 2 + (c + g) * 32 + nn * 16 + fn) =
                            float4(o[g][nn * 8 + ri * 4 + 0], o[g][nn * 8 + ri * 4 + 1], o[g][nn * 8 + ri * 4 + 2],
                                   o[g][nn * 8 + ri * 4 + 3]);
                    }
                }
            }
        }
    }
}

// The merge of a decode row's chunk records in chunk order from the row's first chunk (the one that holds the lowest
// position its window sees): `attention_chunk_combine_f32`'s fold, a threadgroup one SIMD group of 32 columns.
kernel void gemma4_attention_combine(device const float *partials [[buffer(0)]],
                                     device float *output [[buffer(1)]],
                                     constant ChunkParams &params [[buffer(2)]],
                                     constant Gemma4Reading &reading [[buffer(3)]],
                                     uint2 group [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    const uint width = params.width;
    const uint slices = (width + 31) / 32;
    const uint head = group.x / slices;
    const uint row_index = group.y;
    const uint column = lane + 32 * (group.x % slices);
    const uint positions = params.history + row_index + 1;
    const uint used = (positions + CHUNK_POSITIONS - 1) / CHUNK_POSITIONS;
    const ulong row = ulong(row_index) * params.query_heads + head;
    const uint stride = width + 2;
    device const float *records = partials + row * params.chunks * stride;
    const bool active = column < width;
    float M = CHUNK_NEG;
    float L = 0.0f;
    float accumulated = 0.0f;
    uint c = gemma4_low(positions, reading.window) / CHUNK_POSITIONS;
    for (; c + 32 <= used; c += 32) {
        combine_block<32>(records, stride, column, active, c, M, L, accumulated);
    }
    for (; c + 8 <= used; c += 8) {
        combine_block<8>(records, stride, column, active, c, M, L, accumulated);
    }
    for (; c < used; ++c) {
        combine_block<1>(records, stride, column, active, c, M, L, accumulated);
    }
    if (active) {
        output[row * width + column] = accumulated * (L > 0.0f ? 1.0f / L : 0.0f);
    }
}

#define GEMMA4_ATTENTION_PARTIALS(name, width, spread)                                               \
    template [[host_name(name)]] kernel void gemma4_attention_partials<width, spread>(               \
        device const float *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],             \
        device const uchar *values [[buffer(2)]], device float *partials [[buffer(3)]],              \
        device const uint *table [[buffer(4)]], constant ChunkParams &params [[buffer(5)]],          \
        constant Gemma4Reading &reading [[buffer(6)]], uint3 group [[threadgroup_position_in_grid]], \
        uint lane [[thread_index_in_simdgroup]], uint simd_group [[simdgroup_index_in_threadgroup]]);
#define GEMMA4_ATTENTION_PROMPT(name, width, halves, row_groups)                                     \
    template [[host_name(name)]] kernel void gemma4_attention_prompt<width, halves, row_groups>(     \
        device const half *query [[buffer(0)]], device const uchar *keys [[buffer(1)]],              \
        device const uchar *values [[buffer(2)]], device float *output [[buffer(3)]],                \
        device const uint *table [[buffer(4)]], constant PagedAttentionParams &params [[buffer(5)]], \
        constant Gemma4Reading &reading [[buffer(6)]], device half *half_output [[buffer(7)]],       \
        constant PromptPart &part [[buffer(8)]], device float *carry [[buffer(9)]],                  \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],       \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
#define GEMMA4_ATTENTION_INSTANCES(width)                                                            \
    GEMMA4_ATTENTION_PROMPT("gemma4_attention_prompt_" #width, width, false, 1)                     \
    GEMMA4_ATTENTION_PROMPT("gemma4_attention_prompt_f16_" #width, width, true, 1)                  \
    GEMMA4_ATTENTION_PARTIALS("gemma4_attention_partials_" #width, width, false)                    \
    GEMMA4_ATTENTION_PARTIALS("gemma4_attention_partials_spread_" #width, width, true)
GEMMA4_ATTENTION_INSTANCES(128)
GEMMA4_ATTENTION_INSTANCES(256)
GEMMA4_ATTENTION_INSTANCES(512)
// the walks of two row groups a threadgroup: the hand layout's alone (`ROW_GROUPS`)
#if MATRIX_HAND_LAYOUT
#define GEMMA4_ATTENTION_TWO_ROW_GROUPS(width)                                                       \
    GEMMA4_ATTENTION_PROMPT("gemma4_attention_prompt_32_" #width, width, false, 2)                  \
    GEMMA4_ATTENTION_PROMPT("gemma4_attention_prompt_32_f16_" #width, width, true, 2)
GEMMA4_ATTENTION_TWO_ROW_GROUPS(128)
GEMMA4_ATTENTION_TWO_ROW_GROUPS(256)
GEMMA4_ATTENTION_TWO_ROW_GROUPS(512)
#endif

// ---------------------------------------------------------------------------------------------
// The DSpine drafter's block attention (TF-P02-104; `tenta_reference::dspine::block_attention` is
// the definition): a draft block of `block` rows at logical positions first .. first + block - 1
// over its seat's ring of half keys and values, causal and windowed: row i sees the keys at
// max(first + i + 1 - window, base) ..= first + i, the block's own earlier rows included. A ring
// holds a seat's positions from logical `base` at its row `origin` of the layer's rings buffer.
//
// One summation order a row, a function of its own position alone: the logical positions are cut
// into splits of DSPINE_SPLIT_POSITIONS from position 0, and each split into the chunks of
// CHUNK_POSITIONS the decode and prompt attention cut (`chunk_scores_within` / `chunk_values`,
// merged in order by `merge_chunk`). dspine_attention_partials_f16: a threadgroup takes one split
// of one key head of one seat, a SIMD group per query head of that key head, its sixteen fragment
// rows the block's rows (so the four heads of a key head read the split's keys and values once
// through the cache); each writes a (maximum, denominator, values) record a (row, head, split).
// dspine_attention_combine_f32 merges a row's records in split order and divides once. A split or
// chunk no row of the block sees is skipped, which changes no bit: merged first, a chunk of nothing
// but masked positions is the identity. Nothing depends on the other seats of the dispatch.
// ---------------------------------------------------------------------------------------------

constant uint DSPINE_SPLIT_POSITIONS = 1024;

// A seat's ring: logical `position` at row origin + position - base (a position below base, which
// no row sees, reads base's row).
struct RingCache {
    ulong origin;
    uint base;
    ulong row(uint position) const { return origin + ulong(max(position, base) - base); }
};

struct DspineAttentionParams {
    uint heads;
    uint kv_heads;
    uint block;
    uint window;
    // Records a (row, head): the splits the widest block can reach.
    uint splits;
    float scale;
};

// The first position any row of a seat's block sees, and the split it lies in.
inline uint dspine_low(uint first, uint window, uint base) {
    return max(first + 1 > window ? first + 1 - window : 0u, base);
}

template <uint D>
kernel void dspine_attention_partials_f16(device const float *query [[buffer(0)]],
                                          device const half *keys [[buffer(1)]],
                                          device const half *values [[buffer(2)]],
                                          device float *partials [[buffer(3)]],
                                          device const uint4 *seats [[buffer(4)]],
                                          constant DspineAttentionParams &params [[buffer(5)]],
                                          uint3 group [[threadgroup_position_in_grid]],
                                          uint lane [[thread_index_in_simdgroup]],
                                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(NAX_SIMD_GROUPS)
    const uint4 seat = seats[group.z];
    const uint kv_head = group.y;
    const uint first = seat.y;
    const uint base = seat.z;
    const uint end = first + params.block;
    const uint low_all = dspine_low(first, params.window, base);
    const uint split = low_all / DSPINE_SPLIT_POSITIONS + group.x;
    const uint split_first = split * DSPINE_SPLIT_POSITIONS;
    if (split_first >= end) {
        return;
    }
    const uint per_group = params.heads / params.kv_heads;
    const uint head = kv_head * per_group + simd_group;
    const Exchange exchange = EXCHANGE_FOR(simd_group);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const ulong stride = ulong(params.kv_heads) * D;
    const ElementRows<half, RingCache> rows{keys, values, RingCache{ulong(seat.x), base}, stride,
                                            D};
    const ulong seat_row = ulong(group.z) * params.block;
    uint row_index[2];
    uint low[2];
    uint visible[2];
    device const float *row_pointer[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        row_index[ri] = min(fm + 8 * ri, params.block - 1);
        const uint position = first + row_index[ri];
        visible[ri] = position + 1;
        low[ri] = dspine_low(position, params.window, base);
        row_pointer[ri] = query + ((seat_row + row_index[ri]) * params.heads + head) * D;
    }
    half q_frag[D / 16][8];
    chunk_query<D>(row_pointer, fn, q_frag);
    float accumulated[D / 32][16];
    #pragma unroll
    for (uint c = 0; c < D / 32; ++c) {
        #pragma unroll
        for (uint e = 0; e < 16; ++e) {
            accumulated[c][e] = 0.0f;
        }
    }
    float row_max[2] = {CHUNK_NEG, CHUNK_NEG};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale2 = params.scale * 1.44269504089f;
    const uint split_end = min(split_first + DSPINE_SPLIT_POSITIONS, end);
    const uint start = max(split_first, low_all / CHUNK_POSITIONS * CHUNK_POSITIONS);
    for (uint chunk_first = start; chunk_first < split_end; chunk_first += CHUNK_POSITIONS) {
        half p[2][16];
        float m[2];
        float l[2];
        chunk_scores_within<D, ElementRows<half, RingCache>, true>(
            q_frag, rows, kv_head, chunk_first, end, low, visible, scale2, fm, fn, exchange, p, m,
            l);
        float keep[2];
        float take[2];
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            merge_chunk(row_max[ri], row_sum[ri], m[ri], l[ri], keep[ri], take[ri]);
        }
        typename decltype(rows)::ValueRef value_refs[2][2][2];
        chunk_value_refs(rows, kv_head, chunk_first, end, fm, value_refs);
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            float o[16];
            chunk_values_at<D>(p, value_refs, fm, fn, c, exchange, o);
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        const uint e = nn * 8 + ri * 4 + j;
                        accumulated[c][e] = fma(o[e], take[ri], accumulated[c][e] * keep[ri]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (fm + 8 * ri >= params.block) {
            continue;
        }
        device float *record =
            partials + (((seat_row + row_index[ri]) * params.heads + head) * params.splits + group.x)
                           * (D + 2);
        if (fn == 0) {
            record[0] = row_max[ri];
            record[1] = row_sum[ri];
        }
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                *(device float4 *)(record + 2 + c * 32 + nn * 16 + fn) =
                    float4(accumulated[c][nn * 8 + ri * 4 + 0], accumulated[c][nn * 8 + ri * 4 + 1],
                           accumulated[c][nn * 8 + ri * 4 + 2], accumulated[c][nn * 8 + ri * 4 + 3]);
            }
        }
    }
}

// The merge of a row's split records, in split order: one thread a column of a (head, row).
kernel void dspine_attention_combine_f32(device const float *partials [[buffer(0)]],
                                         device float *output [[buffer(1)]],
                                         device const uint4 *seats [[buffer(2)]],
                                         constant DspineAttentionParams &params [[buffer(3)]],
                                         constant uint &width [[buffer(4)]],
                                         uint2 group [[threadgroup_position_in_grid]],
                                         uint column [[thread_index_in_threadgroup]]) {
    const uint head = group.x;
    const uint row = group.y;
    if (column >= width) {
        return;
    }
    const uint4 seat = seats[row / params.block];
    const uint first = seat.y;
    const uint low_all = dspine_low(first, params.window, seat.z);
    const uint used = (first + params.block - 1) / DSPINE_SPLIT_POSITIONS
                      - low_all / DSPINE_SPLIT_POSITIONS + 1;
    const ulong at = ulong(row) * params.heads + head;
    device const float *records = partials + at * params.splits * (width + 2);
    float M = CHUNK_NEG;
    float L = 0.0f;
    float accumulated = 0.0f;
    for (uint s = 0; s < used; ++s) {
        device const float *record = records + s * (width + 2);
        float keep;
        float take;
        merge_chunk(M, L, record[0], record[1], keep, take);
        accumulated = fma(record[2 + column], take, accumulated * keep);
    }
    output[at * width + column] = accumulated * (L > 0.0f ? 1.0f / L : 0.0f);
}

#define DSPINE_ATTENTION_INSTANCE(name, width)                                                       \
    template [[host_name(name)]] kernel void dspine_attention_partials_f16<width>(                   \
        device const float *query [[buffer(0)]], device const half *keys [[buffer(1)]],              \
        device const half *values [[buffer(2)]], device float *partials [[buffer(3)]],               \
        device const uint4 *seats [[buffer(4)]],                                                     \
        constant DspineAttentionParams &params [[buffer(5)]],                                        \
        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],       \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
DSPINE_ATTENTION_INSTANCE("dspine_attention_partials_f16_128", 128)


// The cache rows of the keys (and values) a lane reads in a step of 32 positions from `first_position`: positions
// fm and fm + 8 of both 16-key halves, each clamped to the last position. A cache block of a power of two of at least
// sixteen positions (every served pool's) holds each aligned half whole, so a step away from the input's end finds a
// half's rows by one table read and a shift: the rows `cache.row` gives, at half the table reads.
inline void encoder_key_rows(thread ulong (&base)[4], PagedCache cache, uint first_position, uint total_positions,
                             uint fm, ulong stride, ulong head_offset) {
#if defined(ATTN_PROBE_FLAT_ROWS)
    // a timing probe's library reads the cache as one block (`diagnostic_encoder_attention_at_long_inputs`)
    #pragma unroll
    for (uint nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            uint position = min(first_position + nn * 16 + fm + 8 * ri, total_positions - 1);
            base[nn * 2 + ri] = ulong(position) * stride + head_offset;
        }
    }
#else
    const uint block = cache.block_positions;
    if (block >= 16 && popcount(block) == 1 && first_position + 32 <= total_positions) {
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            const uint start = first_position + nn * 16;
            const ulong row = ulong(cache.table[start >> ctz(block)]) * block + (start & (block - 1));
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                base[nn * 2 + ri] = (row + fm + 8 * ri) * stride + head_offset;
            }
        }
        return;
    }
    #pragma unroll
    for (uint nn = 0; nn < 2; ++nn) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            uint position = min(first_position + nn * 16 + fm + 8 * ri, total_positions - 1);
            base[nn * 2 + ri] = cache.row(position) * stride + head_offset;
        }
    }
#endif
}

// encoder_attention_nax_f16<D>: the same kernel for a whole-input encoder (bidirectional, an optional
// sliding radius, or causal), over a window of query rows starting at params.first.
template <uint D>
kernel void encoder_attention_nax_f16(device const float *shared_query [[buffer(0)]],
                                            device const half *keys [[buffer(1)]],
                                            device const half *values [[buffer(2)]],
                                            device float *shared_output [[buffer(3)]],
                                            device const uint *shared_table [[buffer(4)]],
                                            constant EncoderAttentionParams &shared_params [[buffer(5)]],
                                            constant EncoderTile *tiles [[buffer(6)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(NAX_SIMD_GROUPS)
    // The grid is (head, tile): the tile is up to 64 query rows of one input of the pass.
    const constant EncoderTile &tile = tiles[group.y];
    const EncoderAttentionParams params = encoder_tile_params(shared_params, tile);
    device const float *query = shared_query + long(tile.row_base) * long(params.query_heads * D);
    device float *output = shared_output + long(tile.row_base) * long(params.query_heads * D);
    device const uint *table = shared_table + tile.block_base;
    const uint head = group.x;
    const uint local_first = simd_group * 16;
    if (local_first >= params.rows) {
        return;
    }
    const uint first_token = params.first + local_first;
    const uint last_token = params.first + min(local_first + 16, params.rows) - 1;
    const Exchange exchange = EXCHANGE_FOR(simd_group);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint query_heads = params.query_heads;
    const uint kv_head = head / (query_heads / params.kv_heads);
    const ulong stride = ulong(params.kv_heads) * D;
    PagedCache cache = {table, params.block_positions};
    const uint total_positions = params.tokens;
    const bool unlimited = params.radius == 0xffffffffu;
    const uint window_start = unlimited ? 0 : first_token - min(first_token, params.radius);
    uint own_limit = unlimited ? params.tokens
                               : last_token + min(params.tokens - 1 - last_token, params.radius) + 1;
    if (params.causal != 0) {
        own_limit = min(own_limit, last_token + 1);
    }

    constexpr auto descriptor_s = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_o = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_s, execution_simdgroup> op_s;
    matmul2d<descriptor_o, execution_simdgroup> op_o;

    // This lane's two query rows.
    uint row_token[2];
    bool row_valid[2];
    for (uint ri = 0; ri < 2; ++ri) {
        row_token[ri] = first_token + fm + 8 * ri;
        row_valid[ri] = row_token[ri] <= last_token;
    }
    half q_frag[D / 16][8];
    #pragma unroll
    for (uint id = 0; id < D / 16; ++id) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            uint token = min(row_token[ri], last_token);
            float4 v = *(device const float4 *)(
                query + (ulong(token) * query_heads + head) * D + id * 16 + fn);
            q_frag[id][ri * 4 + 0] = half(v.x);
            q_frag[id][ri * 4 + 1] = half(v.y);
            q_frag[id][ri * 4 + 2] = half(v.z);
            q_frag[id][ri * 4 + 3] = half(v.w);
        }
    }
    float o[D / 32][16];
    #pragma unroll
    for (uint c = 0; c < D / 32; ++c) {
        #pragma unroll
        for (uint e = 0; e < 16; ++e) {
            o[c][e] = 0.0f;
        }
    }
    constexpr float NEG = -1.0e30f;
    float row_max[2] = {NEG, NEG};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale2 = params.scale * 1.44269504089f;

    // The table entries of a step's two 16-key halves are read a step ahead, so a step's key rows wait on no
    // table read (a block of a power of two of at least sixteen positions; any other block reads `encoder_key_rows`).
    const uint block = params.block_positions;
#if defined(ATTN_PROBE_FLAT_ROWS)
    const bool shifted = false;
#else
    const bool shifted = block >= 16 && popcount(block) == 1;
#endif
    const uint block_shift = ctz(block);
    const uint last_block = (total_positions - 1) >> block_shift;
    uint ahead[2] = {0, 0};
    if (shifted) {
        const uint at = window_start & ~31u;
        ahead[0] = table[min(at >> block_shift, last_block)];
        ahead[1] = table[min((at + 16) >> block_shift, last_block)];
    }
    for (uint first_position = window_start & ~31u; first_position < own_limit; first_position += 32) {
        // The cache rows of the keys this lane reads: positions fm and fm + 8 of both 16-blocks.
        ulong base[4];
#if !defined(ATTN_PROBE_FLAT_ROWS)
        if (shifted && first_position + 32 <= total_positions) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                const uint start = first_position + nn * 16;
                const ulong row = ulong(ahead[nn]) * block + (start & (block - 1));
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    base[nn * 2 + ri] = (row + fm + 8 * ri) * stride + ulong(kv_head) * D;
                }
            }
        } else
#endif
        {
            encoder_key_rows(base, cache, first_position, total_positions, fm, stride, ulong(kv_head) * D);
        }
        if (shifted) {
            const uint next = first_position + 32;
            ahead[0] = table[min(next >> block_shift, last_block)];
            ahead[1] = table[min((next + 16) >> block_shift, last_block)];
        }
        // S = Q K^T over the head dimension.
        auto ct_a = op_s.get_left_input_cooperative_tensor<half, half, float>();
        auto ct_b = op_s.get_right_input_cooperative_tensor<half, half, float>();
        auto ct_c = op_s.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            ct_c[i] = 0.0f;
        }
        #pragma unroll
        for (uint id = 0; id < D / 16; ++id) {
            operand_in<OPERAND_A16>(ct_a, q_frag[id], exchange, fm, fn);
            half key_hand[16];
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
// `ATTN_PROBE_NO_KV`: a timing probe's library reads no key or value (`diagnostic_encoder_attention_at_long_inputs`)
#if defined(ATTN_PROBE_NO_KV)
                    const half4 k = half4(half(id), half(nn), half(ri), half(fn));
#else
                    half4 k = *(device const half4 *)(keys + base[nn * 2 + ri] + id * 16 + fn);
#endif
                    key_hand[nn * 8 + ri * 4 + 0] = k.x;
                    key_hand[nn * 8 + ri * 4 + 1] = k.y;
                    key_hand[nn * 8 + ri * 4 + 2] = k.z;
                    key_hand[nn * 8 + ri * 4 + 3] = k.w;
                }
            }
            operand_in<OPERAND_B16>(ct_b, key_hand, exchange, fm, fn);
            op_s.run(ct_a, ct_b, ct_c);
        }
        float c_hand[16];
        result_out(ct_c, c_hand, exchange, fm, fn);
        // Scale, mask, and the online softmax in exp2.
        float s[16];
        float local_max[2] = {NEG, NEG};
        // **A step every row sees whole computes no mask** (no radius, the step inside the input, and under the causal
        // mask the step's last position at or before the SIMD group's first row): each value is the score scaled, as
        // the mask below would have kept it, so the bits are the same. At 32K causal rows that is all but the steps on
        // the diagonal (`evidence/TF-P02-104/apple-attention-whole-steps-20261203.md`: 3 to 5 % of the kernel).
        const bool whole = unlimited && first_position + 32 <= params.tokens
                           && (params.causal == 0 || first_position + 31 <= first_token);
        if (whole) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                const float value = c_hand[e] * scale2;
                s[e] = value;
                local_max[(e >> 2) & 1] = max(local_max[(e >> 2) & 1], value);
            }
        } else
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    uint position = first_position + nn * 16 + fn + j;
                    uint distance = position > row_token[ri] ? position - row_token[ri]
                                                              : row_token[ri] - position;
                    bool visible = position < params.tokens && (unlimited || distance <= params.radius)
                                   && (params.causal == 0 || position <= row_token[ri]);
                    float value = visible ? c_hand[nn * 8 + ri * 4 + j] * scale2 : NEG;
                    s[nn * 8 + ri * 4 + j] = value;
                    local_max[ri] = max(local_max[ri], value);
                }
            }
        }
        float factor[2];
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            float m = local_max[ri];
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            float next = max(row_max[ri], m);
            factor[ri] = exp2(row_max[ri] - next);
            row_max[ri] = next;
        }
        float sum_now[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    float value = s[nn * 8 + ri * 4 + j];
// `ATTN_PROBE_NO_EXP`: a timing probe's library takes no exponent
#if defined(ATTN_PROBE_NO_EXP)
                    float p = value <= -1.0e29f ? 0.0f : value - row_max[ri];
#else
                    float p = value <= -1.0e29f ? 0.0f : exp2(value - row_max[ri]);
#endif
                    s[nn * 8 + ri * 4 + j] = p;
                    sum_now[ri] += p;
                }
            }
        }
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            row_sum[ri] = row_sum[ri] * factor[ri] + sum_now[ri];
        }
        // A step where no row's maximum moved rescales nothing: every factor is exactly one, and a product with
        // one is the accumulator itself (a subnormal one included: what follows adds a P V of at least 2^-48 or
        // nothing, and the output's own product flushes it as a product with one would have).
// `ATTN_PROBE_NO_RESCALE`: a timing probe's library never rescales (a bound, not the bits)
#if defined(ATTN_PROBE_NO_RESCALE)
        if (false)
#else
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f))
#endif
        {
            #pragma unroll
            for (uint c = 0; c < D / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            o[c][nn * 8 + ri * 4 + j] *= factor[ri];
                        }
                    }
                }
            }
        }
// `ATTN_PROBE_NO_PV`: a timing probe's library runs no P V product
#if defined(ATTN_PROBE_NO_PV)
        o[0][0] += s[0] + s[15];
        continue;
#endif
        // O += P V, sixteen keys at a time: the two halves accumulate into one destination in turn,
        // so each 32-column block of O crosses the exchange once for both.
        auto pa0 = op_o.get_left_input_cooperative_tensor<half, half, float>();
        auto pa1 = op_o.get_left_input_cooperative_tensor<half, half, float>();
        {
            half p_hand[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                p_hand[i] = half(s[i]);
            }
            operand_in<OPERAND_A16>(pa0, p_hand, exchange, fm, fn);
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                p_hand[i] = half(s[8 + i]);
            }
            operand_in<OPERAND_A16>(pa1, p_hand, exchange, fm, fn);
        }
        #pragma unroll
        for (uint c = 0; c < D / 32; ++c) {
            auto vb = op_o.get_right_input_cooperative_tensor<half, half, float>();
            auto vc = op_o.get_destination_cooperative_tensor<decltype(pa0), decltype(vb), float>();
            result_in(vc, o[c], exchange, fm, fn);
            #pragma unroll
            for (uint ik = 0; ik < 2; ++ik) {
                half value_hand[16];
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
// `ATTN_PROBE_NO_V`: a timing probe's library reads no value (the keys are read)
#if defined(ATTN_PROBE_NO_KV) || defined(ATTN_PROBE_NO_V)
                        const half4 v = half4(half(c), half(nn), half(ri), half(ik));
#else
                        half4 v = *(device const half4 *)(
                            values + base[ik * 2 + ri] + c * 32 + nn * 16 + fn);
#endif
                        value_hand[nn * 8 + ri * 4 + 0] = v.x;
                        value_hand[nn * 8 + ri * 4 + 1] = v.y;
                        value_hand[nn * 8 + ri * 4 + 2] = v.z;
                        value_hand[nn * 8 + ri * 4 + 3] = v.w;
                    }
                }
                // Not transposed: the first coordinate is the column, the second the key.
                operand_in<OPERAND_C>(vb, value_hand, exchange, fm, fn);
                if (ik == 0) {
                    op_o.run(pa0, vb, vc);
                } else {
                    op_o.run(pa1, vb, vc);
                }
            }
            result_out(vc, o[c], exchange, fm, fn);
        }
    }
    float inverse[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        float total = row_sum[ri];
        total += simd_shuffle_xor(total, ushort(1));
        total += simd_shuffle_xor(total, ushort(8));
        inverse[ri] = total > 0.0f ? 1.0f / total : 0.0f;
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (row_valid[ri]) {
            device float *destination = output + (ulong(row_token[ri]) * query_heads + head) * D;
            #pragma unroll
            for (uint c = 0; c < D / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    float4 v = float4(o[c][nn * 8 + ri * 4 + 0], o[c][nn * 8 + ri * 4 + 1],
                                      o[c][nn * 8 + ri * 4 + 2], o[c][nn * 8 + ri * 4 + 3]);
                    *(device float4 *)(destination + c * 32 + nn * 16 + fn) = v * inverse[ri];
                }
            }
        }
    }
}

#define ENCODER_NAX_INSTANCE(name, width)                                                         \
    template [[host_name(name)]] kernel void encoder_attention_nax_f16<width>(                    \
        device const float *query [[buffer(0)]], device const half *keys [[buffer(1)]],           \
        device const half *values [[buffer(2)]], device float *output [[buffer(3)]],              \
        device const uint *table [[buffer(4)]], constant EncoderAttentionParams &params [[buffer(5)]], \
        constant EncoderTile *tiles [[buffer(6)]],                                                \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],    \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
ENCODER_NAX_INSTANCE("encoder_attention_nax_f16_64", 64)
ENCODER_NAX_INSTANCE("encoder_attention_nax_f16_128", 128)
ENCODER_NAX_INSTANCE("encoder_attention_nax_f16_256", 256)

// encoder_attention_nax_wide_f16<D>: the same kernel for a whole-input encoder (bidirectional, an
// optional sliding radius, or causal), over a window of query rows starting at params.first, for a
// head too wide for the registers (Gemma's attention, 512): the threadgroup's NAX_SIMD_GROUPS SIMD
// groups work on the same sixteen query rows and each owns D / NAX_SIMD_GROUPS of the output
// columns. The score S = Q K^T of a block of 32 keys is computed once, by the SIMD group whose
// turn the block is (the four groups take four consecutive blocks), and goes through threadgroup
// memory to all four; each then runs the online softmax over the blocks in order and adds P V
// into its columns. Every value is the one the kernel that had each group compute the whole
// score gave: the score of a block is the same operations in the same order, and the softmax and
// the sums over blocks run in the same order in every group.
template <uint D>
kernel void encoder_attention_nax_wide_f16(device const float *shared_query [[buffer(0)]],
                                            device const half *keys [[buffer(1)]],
                                            device const half *values [[buffer(2)]],
                                            device float *shared_output [[buffer(3)]],
                                            device const uint *shared_table [[buffer(4)]],
                                            constant EncoderAttentionParams &shared_params [[buffer(5)]],
                                            constant EncoderTile *tiles [[buffer(6)]],
                                            uint3 group [[threadgroup_position_in_grid]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint simd_group [[simdgroup_index_in_threadgroup]]) {
    EXCHANGE_DECLARE(NAX_SIMD_GROUPS)
    threadgroup float shared_scores[NAX_SIMD_GROUPS * 32 * 16];
    const constant EncoderTile &tile = tiles[group.y];
    const EncoderAttentionParams params = encoder_tile_params(shared_params, tile);
    device const float *query = shared_query + long(tile.row_base) * long(params.query_heads * D);
    device float *output = shared_output + long(tile.row_base) * long(params.query_heads * D);
    device const uint *table = shared_table + tile.block_base;
    const uint head = group.x;
    const uint part = simd_group;
    constexpr uint OD = D / NAX_SIMD_GROUPS;
    // The grid's third dimension is the sixteen-row groups of the tile.
    const uint local_first = group.z * 16;
    if (local_first >= params.rows) {
        return;
    }
    const uint first_token = params.first + local_first;
    const uint last_token = params.first + min(local_first + 16, params.rows) - 1;
    const Exchange exchange = EXCHANGE_FOR(simd_group);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const uint query_heads = params.query_heads;
    const uint kv_head = head / (query_heads / params.kv_heads);
    const ulong stride = ulong(params.kv_heads) * D;
    PagedCache cache = {table, params.block_positions};
    const uint total_positions = params.tokens;
    const bool unlimited = params.radius == 0xffffffffu;
    const uint window_start = unlimited ? 0 : first_token - min(first_token, params.radius);
    uint own_limit = unlimited ? params.tokens
                               : last_token + min(params.tokens - 1 - last_token, params.radius) + 1;
    if (params.causal != 0) {
        own_limit = min(own_limit, last_token + 1);
    }

    constexpr auto descriptor_s = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_o = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_s, execution_simdgroup> op_s;
    matmul2d<descriptor_o, execution_simdgroup> op_o;

    // This lane's two query rows.
    uint row_token[2];
    bool row_valid[2];
    for (uint ri = 0; ri < 2; ++ri) {
        row_token[ri] = first_token + fm + 8 * ri;
        row_valid[ri] = row_token[ri] <= last_token;
    }
    float o[OD / 32][16];
    #pragma unroll
    for (uint c = 0; c < OD / 32; ++c) {
        #pragma unroll
        for (uint e = 0; e < 16; ++e) {
            o[c][e] = 0.0f;
        }
    }
    constexpr float NEG = -1.0e30f;
    float row_max[2] = {NEG, NEG};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale2 = params.scale * 1.44269504089f;

    for (uint group_position = window_start & ~31u; group_position < own_limit;
         group_position += 32 * NAX_SIMD_GROUPS) {
        // The score of the block this group's turn is: keys group_position + 32 * simd_group ...
        {
            const uint first_position = group_position + 32 * simd_group;
            if (first_position < own_limit) {
                ulong key_base[4];
                encoder_key_rows(key_base, cache, first_position, total_positions, fm, stride, ulong(kv_head) * D);
                auto ct_a = op_s.get_left_input_cooperative_tensor<half, half, float>();
                auto ct_b = op_s.get_right_input_cooperative_tensor<half, half, float>();
                auto ct_c = op_s.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    ct_c[i] = 0.0f;
                }
                #pragma unroll
                for (uint id = 0; id < D / 16; ++id) {
                    half query_hand[8];
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        uint token = min(row_token[ri], last_token);
                        float4 v = *(device const float4 *)(
                            query + (ulong(token) * query_heads + head) * D + id * 16 + fn);
                        query_hand[ri * 4 + 0] = half(v.x);
                        query_hand[ri * 4 + 1] = half(v.y);
                        query_hand[ri * 4 + 2] = half(v.z);
                        query_hand[ri * 4 + 3] = half(v.w);
                    }
                    operand_in<OPERAND_A16>(ct_a, query_hand, exchange, fm, fn);
                    half key_hand[16];
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            half4 k = *(device const half4 *)(keys + key_base[nn * 2 + ri] + id * 16 + fn);
                            key_hand[nn * 8 + ri * 4 + 0] = k.x;
                            key_hand[nn * 8 + ri * 4 + 1] = k.y;
                            key_hand[nn * 8 + ri * 4 + 2] = k.z;
                            key_hand[nn * 8 + ri * 4 + 3] = k.w;
                        }
                    }
                    operand_in<OPERAND_B16>(ct_b, key_hand, exchange, fm, fn);
                    op_s.run(ct_a, ct_b, ct_c);
                }
                float scores[16];
                result_out(ct_c, scores, exchange, fm, fn);
                #pragma unroll
                for (uint e = 0; e < 16; ++e) {
                    shared_scores[(simd_group * 32 + lane) * 16 + e] = scores[e];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // The four blocks in order, each softmaxed and added in this group's columns.
        for (uint block = 0; block < NAX_SIMD_GROUPS; ++block) {
            const uint first_position = group_position + 32 * block;
            if (first_position >= own_limit) {
                break;
            }
            ulong base[4];
            encoder_key_rows(base, cache, first_position, total_positions, fm, stride, ulong(kv_head) * D);
            float c_hand[16];
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                c_hand[e] = shared_scores[(block * 32 + lane) * 16 + e];
            }
        // Scale, mask, and the online softmax in exp2.
        float s[16];
        float local_max[2] = {NEG, NEG};
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    uint position = first_position + nn * 16 + fn + j;
                    uint distance = position > row_token[ri] ? position - row_token[ri]
                                                              : row_token[ri] - position;
                    bool visible = position < params.tokens && (unlimited || distance <= params.radius)
                                   && (params.causal == 0 || position <= row_token[ri]);
                    float value = visible ? c_hand[nn * 8 + ri * 4 + j] * scale2 : NEG;
                    s[nn * 8 + ri * 4 + j] = value;
                    local_max[ri] = max(local_max[ri], value);
                }
            }
        }
        float factor[2];
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            float m = local_max[ri];
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            float next = max(row_max[ri], m);
            factor[ri] = exp2(row_max[ri] - next);
            row_max[ri] = next;
        }
        float sum_now[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    float value = s[nn * 8 + ri * 4 + j];
                    float p = value <= -1.0e29f ? 0.0f : exp2(value - row_max[ri]);
                    s[nn * 8 + ri * 4 + j] = p;
                    sum_now[ri] += p;
                }
            }
        }
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            row_sum[ri] = row_sum[ri] * factor[ri] + sum_now[ri];
        }
        // A step where no row's maximum moved rescales nothing: every factor is exactly one, and a product with
        // one is the accumulator itself (a subnormal one included: what follows adds a P V of at least 2^-48 or
        // nothing, and the output's own product flushes it as a product with one would have).
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma unroll
            for (uint c = 0; c < OD / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            o[c][nn * 8 + ri * 4 + j] *= factor[ri];
                        }
                    }
                }
            }
        }
        // O += P V, sixteen keys at a time.
        #pragma unroll
        for (uint ik = 0; ik < 2; ++ik) {
            auto va = op_o.get_left_input_cooperative_tensor<half, half, float>();
            auto vb = op_o.get_right_input_cooperative_tensor<half, half, float>();
            auto vc = op_o.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>();
            half p_hand[8];
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                p_hand[i] = half(s[ik * 8 + i]);
            }
            operand_in<OPERAND_A16>(va, p_hand, exchange, fm, fn);
            #pragma unroll
            for (uint c = 0; c < OD / 32; ++c) {
                half value_hand[16];
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        half4 v = *(device const half4 *)(
                            values + base[ik * 2 + ri] + part * OD + c * 32 + nn * 16 + fn);
                        value_hand[nn * 8 + ri * 4 + 0] = v.x;
                        value_hand[nn * 8 + ri * 4 + 1] = v.y;
                        value_hand[nn * 8 + ri * 4 + 2] = v.z;
                        value_hand[nn * 8 + ri * 4 + 3] = v.w;
                    }
                }
                // Not transposed: the first coordinate is the column, the second the key.
                operand_in<OPERAND_C>(vb, value_hand, exchange, fm, fn);
                result_in(vc, o[c], exchange, fm, fn);
                op_o.run(va, vb, vc);
                result_out(vc, o[c], exchange, fm, fn);
            }
        }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float inverse[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        float total = row_sum[ri];
        total += simd_shuffle_xor(total, ushort(1));
        total += simd_shuffle_xor(total, ushort(8));
        inverse[ri] = total > 0.0f ? 1.0f / total : 0.0f;
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (row_valid[ri]) {
            device float *destination = output + (ulong(row_token[ri]) * query_heads + head) * D;
            #pragma unroll
            for (uint c = 0; c < OD / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    float4 v = float4(o[c][nn * 8 + ri * 4 + 0], o[c][nn * 8 + ri * 4 + 1],
                                      o[c][nn * 8 + ri * 4 + 2], o[c][nn * 8 + ri * 4 + 3]);
                    *(device float4 *)(destination + part * OD + c * 32 + nn * 16 + fn) = v * inverse[ri];
                }
            }
        }
    }
}

#define ENCODER_NAX_WIDE_INSTANCE(name, width)                                              \
    template [[host_name(name)]] kernel void encoder_attention_nax_wide_f16<width>(          \
        device const float *query [[buffer(0)]], device const half *keys [[buffer(1)]],           \
        device const half *values [[buffer(2)]], device float *output [[buffer(3)]],              \
        device const uint *table [[buffer(4)]], constant EncoderAttentionParams &params [[buffer(5)]], \
        constant EncoderTile *tiles [[buffer(6)]],                                                \
        uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],    \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
ENCODER_NAX_WIDE_INSTANCE("encoder_attention_nax_f16_512", 512)


// ---------------------------------------------------------------------------------------------
// nax_gemm_h<Format>: the product on the matrix units laid out as MLX's `qmm_t_nax` does. Only the
// dequantised weights go through threadgroup memory (BK + 8 halves a row, so a fragment read does
// not hit one bank); the half activations are read from device memory straight into fragments;
// each SIMD group of a WM x WN grid owns an (BM / WM) x (BN / WN) block of the output in
// registers and drives it with 16 x 32 x 16 `matmul2d` operations, SK = 32 of K at a time.
// ---------------------------------------------------------------------------------------------

#ifndef NAX_WN


// **Where an element of a cooperative tensor sits**, as the device's own map gives it: `major` is
// the tensor's first coordinate (the reduction position of an input, the column of the product),
// `minor` the second (the row). The maps differ between GPU generations; nothing here assumes one.
template <uint Capacity>
struct OperandMap {
    uchar major[Capacity];
    uchar minor[Capacity];
    bool valid[Capacity];
    // Whether elements 4q .. 4q + 3 are four consecutive k of one row starting at a multiple of
    // four: one 8-byte access reads them (true for every run of the M5 map; where a device's runs
    // are shorter, the elements are read one by one).
    bool run4[Capacity / 4];
    template <typename Tensor>
    inline void read(thread Tensor &tensor) {
        #pragma unroll
        for (uint e = 0; e < Capacity; ++e) {
            valid[e] = tensor.is_valid_element(e);
            const auto index = tensor.get_multidimensional_index(e);
            major[e] = uchar(index[0]);
            minor[e] = uchar(index[1]);
        }
        #pragma unroll
        for (uint q = 0; q < Capacity / 4; ++q) {
            bool whole = (major[4 * q] & 3) == 0;
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                whole = whole && valid[4 * q + t] && major[4 * q + t] == major[4 * q] + t
                    && minor[4 * q + t] == minor[4 * q];
            }
            run4[q] = whole;
        }
    }
};

// The k a reduction position of the 32-wide tile holds: positions come in sixteens (`u >> 4`),
// fours (`(u >> 2) & 3`) and ones; the run of eight consecutive k a lane reads in two halves.
inline uint matrix_k(uint position) {
    return 4 * (position >> 4) + 8 * ((position >> 2) & 3) + (position & 3);
}

#define NAX_WN 2
#endif
constant uint NAX_BN = MPP_TILE_N;
constant uint NAX_BK = MPP_KC;
constant uint NAX_BKP = MPP_KC + 8;
// The token tiles of a band of the prompt product's grid (`nax_gemm_run`), for a pass of at least NAX_TILE_BAND_TOKENS
// rows; a shorter pass keeps the grid's own order (a band of one). On the M5 Max, Qwen3-Reranker 4B's BF16 products at
// 8,192 rows (`diagnostic_reranker_products_at_8192_rows`) ran 7 to 16 % faster at 8 than in the grid's order (q and gate/up 7 %, down 16 %), and
// slower at 2, 16 and 32 than at 8; the decoders' products at 256 and 512 rows (`gemm_speed`) gained nothing, some
// were slower, so they keep the grid's order. Either order gives every tile the same sums
// (`the_tile_band_writes_the_grid_orders_bits` holds a banded pass with a short last band to the grid's order).
constant uint NAX_TILE_BAND = 8;
constant uint NAX_TILE_BAND_TOKENS = 4096;

// Every loop of the tile over registers is unrolled whole (`clang loop unroll(full)`): under a bare `#pragma unroll` some
// stayed loops over arrays in memory. The same sums in the same order; served rested, Bielik 11B and Qwen3.8 27B 0 to
// 1.8 % sooner to the first token, the same texts (`evidence/TF-P02-104/apple-gguf-tile-unroll-20261208.md`). The
// step-order twin (`nax_gemm_steps_run`, the M4 class) keeps the bare pragma, unmeasured; Gemma 4's prompt attention ran
// slower under it.
template <uint Format, bool Quads, uint BM>
inline void nax_gemm_run(threadgroup half *staged, device const uchar *weights,
                         device const half *input,
                         device float *output, constant GemmParams &params, uint2 tile,
                         uint thread_index, uint simd_gid, uint lane,
                         thread const OperandMap<16> &map_a, thread const OperandMap<32> &map_b,
                         thread const OperandMap<16> &map_c) {
    // A SIMD group owns 32 token rows whatever the tile: a tile of BM tokens is BM / 32 groups of
    // two (the weight columns), so a narrower tile is fewer groups and the same arithmetic a row.
    constexpr uint SM = 32;
    constexpr uint SN = NAX_BN / NAX_WN;
    constexpr uint THREADS = (BM / SM) * NAX_WN * 32;
    constexpr uint TM = SM / 16;
    constexpr uint TN = SN / 32;
    constexpr uint span = (Format == MPP_FORMAT_Q4K || Format == MPP_FORMAT_Q5K) ? 64 : 32;
    static_assert(SM % 16 == 0 && SN % 32 == 0, "a SIMD group's block is whole fragments");

    // **The tiles in bands** (`NAX_TILE_BAND`): a long pass's threadgroups are taken a band of token tiles at a time, the
    // row tiles across the band, so the tiles in flight share their activation rows and weight rows in the cache. Only
    // which threadgroup computes a tile moves; every tile's sums are the same.
    {
        const uint across = (params.rows + NAX_BN - 1) / NAX_BN;
        const uint down = (params.tokens + BM - 1) / BM;
        const uint linear = tile.y * across + tile.x;
        const uint tall = params.tokens >= NAX_TILE_BAND_TOKENS ? NAX_TILE_BAND : 1;
        const uint band = linear / (across * tall);
        const uint within = linear % (across * tall);
        const uint height = min(tall, down - band * tall);
        tile = uint2(within / height, band * tall + within % height);
    }
    const uint first_row = tile.x * NAX_BN;
    const uint first_token = tile.y * BM;
    const uint columns = params.columns;
    // The product's order is the decode tile's (`nax_decode_*`), one order for every row of every
    // pass: K is cut into blocks of `block_k` (a 256-wide super-block); the
    // block b belongs to virtual group b % split; a group accumulates its blocks in order, in runs
    // of 32 k (one matmul2d each, the k of a run placed 4 * half + 2 * fn + j on the tensor), from
    // zero; the groups' sums are added in group order.
    constexpr uint block_k = 256;
    const uint blocks_per_row = columns / block_k;
    const uint split = params.split;
    const uint tm = SM * (simd_gid / NAX_WN);
    const uint tn = SN * (simd_gid % NAX_WN);

    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();

    // **The lane's place in each operand, asked of the cooperative tensors** and not assumed: the
    // element `e` of an operand sits at the tensor coordinates the device's own map gives, which
    // differ between GPU generations. The k position `u` of an element holds the product's k
    // `matrix_k(u)`, the same function for both operands, so the order the matrix unit sums in is
    // the same on every device.
    float total[TM][TN][16];
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < TM; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < TN; ++j) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < 16; ++e) {
                total[i][j][e] = 0.0f;
            }
        }
    }
    // Where each element of a lane's operands is, which does not change with k: the element of the
    // activation row `a_offset` (from the start of the input; plus the step's k) and the element of
    // the staged weight tile `b_offset` (plus the step's kk). A device whose elements are not whole
    // runs of four reads them one by one, and the address of an element is worked out once here
    // instead of at every step.
    uint a_offset[Quads ? 1 : TM][Quads ? 1 : 16];
    uint b_offset[Quads ? 1 : TN][Quads ? 1 : 32];
    if (!Quads) {
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < (Quads ? 1 : TM); ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < (Quads ? 1 : 16); ++e) {
                const uint at = min(first_token + tm + i * 16 + map_a.minor[e], params.tokens - 1);
                a_offset[i][e] = at * columns + matrix_k(map_a.major[e]);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < (Quads ? 1 : TN); ++j) {
            _Pragma("clang loop unroll(full)")
            for (uint e = 0; e < (Quads ? 1 : 32); ++e) {
                b_offset[j][e] = (tn + j * 32 + map_b.minor[e]) * NAX_BKP + matrix_k(map_b.major[e]);
            }
        }
    }
    for (uint group = 0; group < split; ++group) {
        float acc[TM][TN][16];
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < TM; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < TN; ++j) {
                _Pragma("clang loop unroll(full)")
                for (uint e = 0; e < 16; ++e) {
                    acc[i][j][e] = 0.0f;
                }
            }
        }
        for (uint block = group; block < blocks_per_row; block += split) {
            for (uint chunk = 0; chunk < block_k; chunk += NAX_BK) {
                const uint k0 = block * block_k + chunk;
                threadgroup_barrier(mem_flags::mem_threadgroup);
// `NAX_PROBE_NO_STAGE`: a timing probe's library stages nothing (`prefill_product_throughput_by_format`)
#if !defined(NAX_PROBE_NO_STAGE)
                for (uint item = thread_index; item < NAX_BN * (NAX_BK / span);
                     item += THREADS) {
                    mpp_stage<Format>(staged, weights, first_row, params.rows, k0, blocks_per_row,
                                      params.group_shift, item, NAX_BK, NAX_BKP, params.bits,
                                      params.group);
                }
#endif
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint kk = 0; kk < NAX_BK; kk += 32) {
                    half a[TM][16];
                    _Pragma("clang loop unroll(full)")
                    for (uint i = 0; i < TM; ++i) {
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0; q < 4; ++q) {
                            const uint token = min(
                                first_token + tm + i * 16 + map_a.minor[4 * q], params.tokens - 1);
                            device const half *row = input + ulong(token) * columns + k0 + kk;
// `NAX_PROBE_NO_A`: a timing probe's library reads no activation (`encoder_pass_products_at_8192_rows`)
#if defined(NAX_PROBE_NO_A)
                            if (Quads) {
                                const half4 run = half4(half(kk), half(q), half(i), half(token & 7));
#elif defined(NAX_PROBE_BLOCKED_A)
                            // a timing probe: the activation laid out as [k / 128][token][128]
                            if (Quads) {
                                (void)row;
                                const half4 run = *(device const half4 *)(
                                    input + ulong(k0 / 128) * params.tokens * 128 + ulong(token) * 128 + kk
                                    + matrix_k(map_a.major[4 * q]));
#else
                            if (Quads) {
                                const half4 run = *(device const half4 *)(
                                    row + matrix_k(map_a.major[4 * q]));
#endif
                                a[i][4 * q + 0] = run.x;
                                a[i][4 * q + 1] = run.y;
                                a[i][4 * q + 2] = run.z;
                                a[i][4 * q + 3] = run.w;
                            } else {
                                _Pragma("clang loop unroll(full)")
                                for (uint t = 0; t < 4; ++t) {
                                    const uint e = 4 * q + t;
                                    a[i][e] = map_a.valid[e]
                                        ? input[ulong(a_offset[i][e]) + k0 + kk]
                                        : half(0);
                                }
                            }
                        }
                    }
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0; j < TN; ++j) {
                        half b[32];
                        _Pragma("clang loop unroll(full)")
                        for (uint q = 0; q < 8; ++q) {
                            threadgroup const half *row =
                                staged + (tn + j * 32 + map_b.minor[4 * q]) * NAX_BKP + kk;
                            if (Quads) {
                                const half4 run = *(threadgroup const half4 *)(
                                    row + matrix_k(map_b.major[4 * q]));
                                b[4 * q + 0] = run.x;
                                b[4 * q + 1] = run.y;
                                b[4 * q + 2] = run.z;
                                b[4 * q + 3] = run.w;
                            } else {
                                _Pragma("clang loop unroll(full)")
                                for (uint t = 0; t < 4; ++t) {
                                    const uint e = 4 * q + t;
                                    b[e] = map_b.valid[e] ? staged[b_offset[j][e] + kk] : half(0);
                                }
                            }
                        }
                        _Pragma("clang loop unroll(full)")
                        for (uint i = 0; i < TM; ++i) {
                            _Pragma("clang loop unroll(full)")
                            for (uint e = 0; e < 16; ++e) {
                                ct_c[e] = acc[i][j][e];
                                ct_a[e] = a[i][e];
                            }
                            _Pragma("clang loop unroll(full)")
                            for (uint e = 0; e < 32; ++e) {
                                ct_b[e] = b[e];
                            }
                            op.run(ct_a, ct_b, ct_c);
                            _Pragma("clang loop unroll(full)")
                            for (uint e = 0; e < 16; ++e) {
                                acc[i][j][e] = ct_c[e];
                            }
                        }
                    }
                }
            }
        }
        _Pragma("clang loop unroll(full)")
        for (uint i = 0; i < TM; ++i) {
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < TN; ++j) {
                _Pragma("clang loop unroll(full)")
                for (uint e = 0; e < 16; ++e) {
                    total[i][j][e] += acc[i][j][e];
                }
            }
        }
    }
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < TM; ++i) {
        _Pragma("clang loop unroll(full)")
        for (uint j = 0; j < TN; ++j) {
            _Pragma("clang loop unroll(full)")
            for (uint q = 0; q < 4; ++q) {
                const uint token = first_token + tm + i * 16 + map_c.minor[4 * q];
                const uint column = first_row + tn + j * 32 + map_c.major[4 * q];
                if (Quads) {
                    if (token < params.tokens) {
                        device float *destination = output + ulong(token) * params.rows + column;
                        if (column + 4 <= params.rows) {
                            *(device float4 *)destination = float4(
                                total[i][j][4 * q + 0], total[i][j][4 * q + 1],
                                total[i][j][4 * q + 2], total[i][j][4 * q + 3]);
                        } else {
                            _Pragma("clang loop unroll(full)")
                            for (uint t = 0; t < 4; ++t) {
                                if (column + t < params.rows) {
                                    destination[t] = total[i][j][4 * q + t];
                                }
                            }
                        }
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (uint t = 0; t < 4; ++t) {
                        const uint e = 4 * q + t;
                        const uint at = first_token + tm + i * 16 + map_c.minor[e];
                        const uint col = first_row + tn + j * 32 + map_c.major[e];
                        if (map_c.valid[e] && at < params.tokens && col < params.rows) {
                            output[ulong(at) * params.rows + col] = total[i][j][e];
                        }
                    }
                }
            }
        }
    }
}

template <uint Format, uint BM>
kernel void nax_gemm_h(device const uchar *weights [[buffer(0)]],
                       device const half *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant GemmParams &params [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint thread_index [[thread_index_in_threadgroup]],
                       uint simd_gid [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    // **Where each lane's elements sit, asked of the cooperative tensors** and not assumed: the
    // element `e` of an operand is at the tensor coordinates the device's own map gives, which
    // differ between GPU generations. The k position `u` of an element holds the product's k
    // `matrix_k(u)`, the same function for both operands and every device, so the sums the matrix
    // unit makes run over the same k in the same positions everywhere. Where every element comes
    // in runs of four consecutive k (the M5 map) the runs are read whole; where a device's runs
    // are shorter, the elements one by one: the same values either way.
    threadgroup half staged[NAX_BN * NAX_BKP];
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    OperandMap<16> map_a;
    OperandMap<32> map_b;
    OperandMap<16> map_c;
    map_a.read(ct_a);
    map_b.read(ct_b);
    map_c.read(ct_c);
    bool quads = true;
    for (uint q = 0; q < 4; ++q) {
        quads = quads && map_a.run4[q] && map_c.run4[q];
    }
    for (uint q = 0; q < 8; ++q) {
        quads = quads && map_b.run4[q];
    }
    if (simd_all(quads)) {
        nax_gemm_run<Format, true, BM>(staged, weights, input, output, params, tile, thread_index, simd_gid,
                                   lane, map_a, map_b, map_c);
    } else {
        nax_gemm_run<Format, false, BM>(staged, weights, input, output, params, tile, thread_index, simd_gid,
                                    lane, map_a, map_b, map_c);
    }
}

#define NAX_GEMM_INSTANCE(name, format, token_tile)                                                           \
    template [[host_name(name)]] kernel void nax_gemm_h<format, token_tile>(                                  \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],        \
        device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],            \
        uint2 tile [[threadgroup_position_in_grid]],                                              \
        uint thread_index [[thread_index_in_threadgroup]],                                        \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
NAX_GEMM_INSTANCE("nax_q4_k_gemm_h", MPP_FORMAT_Q4K, 128)
NAX_GEMM_INSTANCE("nax_q5_k_gemm_h", MPP_FORMAT_Q5K, 128)
NAX_GEMM_INSTANCE("nax_q6_k_gemm_h", MPP_FORMAT_Q6K, 128)
NAX_GEMM_INSTANCE("nax_q8_step_gemm_h", MPP_FORMAT_Q8STEP, 128)
NAX_GEMM_INSTANCE("nax_bf16_gemm_h", MPP_FORMAT_BF16, 128)
NAX_GEMM_INSTANCE("nax_mxfp4_gemm_h", MPP_FORMAT_MXFP4, 128)
NAX_GEMM_INSTANCE("nax_nvfp4_gemm_h", MPP_FORMAT_NVFP4, 128)
NAX_GEMM_INSTANCE("nax_q4_0_gemm_h", MPP_FORMAT_Q40, 128)
NAX_GEMM_INSTANCE("nax_f16_gemm_h", MPP_FORMAT_F16, 128)
// The narrow tile: 64 tokens a threadgroup (four SIMD groups), for a pass whose tokens would leave the
// last wave of 128-token tiles mostly empty; the same sums in the same order a row.
NAX_GEMM_INSTANCE("nax_q4_k_gemm_h_64", MPP_FORMAT_Q4K, 64)
NAX_GEMM_INSTANCE("nax_q5_k_gemm_h_64", MPP_FORMAT_Q5K, 64)
NAX_GEMM_INSTANCE("nax_q6_k_gemm_h_64", MPP_FORMAT_Q6K, 64)
NAX_GEMM_INSTANCE("nax_q8_step_gemm_h_64", MPP_FORMAT_Q8STEP, 64)
NAX_GEMM_INSTANCE("nax_bf16_gemm_h_64", MPP_FORMAT_BF16, 64)
NAX_GEMM_INSTANCE("nax_mxfp4_gemm_h_64", MPP_FORMAT_MXFP4, 64)
NAX_GEMM_INSTANCE("nax_q4_0_gemm_h_64", MPP_FORMAT_Q40, 64)
NAX_GEMM_INSTANCE("nax_f16_gemm_h_64", MPP_FORMAT_F16, 64)
NAX_GEMM_INSTANCE("nax_nvfp4_gemm_h_64", MPP_FORMAT_NVFP4, 64)

// **The affine prompt product** (MLX 2-8 bit) in the order of its matrix (`product_split`, a table of the matrix's
// width and shape): K is cut in 128-wide steps, step b belongs to K group b % split (`params.split`); a K group walks
// its steps in order, each step four runs of 32 k, a run two `matmul2d` operations of 16 x 32 x 16 (k 0-15, then
// 16-31, each sixteen in its own place), into one accumulator from +0.0; the groups' sums are added in group order to a
// total from +0.0 (a group with no step adds nothing, which adding its +0.0 would not change). Under `ONE` (split 1,
// `nax_affine_gemm_one_*`, MLX's own order of `qmm_t_nax_staged`) there is one group, and the accumulator itself is
// written, never `+0.0 + acc`, so a sum of -0.0 stays -0.0. The decode tiles sum in the same order and write the same
// form (`nax_decode_affine_t` for a split of 4 or 8, `nax_decode_affine_one_t` for one), so a row's bits are the same
// whichever ran it. The weight is `affine_weight`, dequantised in half.
//
// The loop follows MLX's staged quantized product (`qmm_t_nax_staged_impl` and `QuantizedBlockLoaderStaged` of
// mlx/backend/metal/kernels/quantized_nax.h, and `BaseNAXFrag` of steel/gemm/nax.h; Copyright (c) 2023-2025 Apple Inc.,
// MIT License: "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and
// associated documentation files (the "Software"), to deal in the Software without restriction, including without
// limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the
// Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The
// above copyright notice and this permission notice shall be included in all copies or substantial portions of the
// Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED
// TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
// TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE."): a threadgroup of four SIMD groups owns 64 tokens and 64 weight rows, a SIMD group 16 tokens and all 64
// rows; the weights are staged 64 k at a time in two buffers, the next stage's codes read into registers before this
// stage's operations and written after them, one barrier a stage; the activations of the next stage are read while this
// one runs. Every loop over registers is unrolled in full (`clang loop unroll(full)`): under a bare `#pragma unroll` the
// compiler kept some of them as loops over arrays in memory, and the kernel ran 47.5 TFLOPS where it runs 58.3 (Gemma 4
// 31B's 43008 x 5376 at 4 bits, 2,048 tokens, M5 Max, diagnostic; the 32-deep order's tile held 54.3).
constant uint NAXA_BM = 64;
constant uint NAXA_BK = 64;
constant uint NAXA_LD = NAXA_BK + 8;
constant uint NAXA_TILE = NAX_BN * NAXA_LD;

// A thread's part of a stage: one weight row's even or odd 8-code chunks of the stage's 64 k. A step stores its even
// chunks before its odd ones, so the stage half `h` of a step keeps its even chunks as stored chunks 4h .. 4h + 3 and its
// odd ones as 8 + 4h .. 8 + 4h + 3: one run of 4 BITS bytes, read as BITS words. Chunk j of the run holds k
// `16 j + 8 odd` on of the stage; its scale group is the one of its first k (a group is at least 32 wide, so chunks
// 2i and 2i + 1 of the stage share theirs: `scale[j / 2]`). A row past the matrix stages the last row's weights again:
// its sums are never written. The group is a template argument and every index signed, so the compiler folds the
// addresses (unsigned indices and a group read at run time held the product at 58 TFLOPS against 61.4).
template <uint BITS, uint GROUP>
struct NaxaLoader {
    device const uchar *weights;
    const int row;
    const int odd;
    const int steps;
    // the step's `AFFINE_HEADER_*` and the bytes it takes
    const uint header;
    const int header_bytes;
    const int step_bytes;
    static constant constexpr int shift = GROUP == 32 ? 5 : GROUP == 64 ? 6 : 7;
    // the step's header, read whole at its first stage (`fetch_at` at `within` 0) and kept for its second: a pair is a
    // word of a half header and two of an `f32` one
    static constant constexpr int PAIRS = 128 / GROUP;
    uint head[PAIRS == 1 ? 1 : 2 * PAIRS];
    uint run[BITS];
    float scale[2];
    float bias[2];

    NaxaLoader(device const uchar *weights_, int row_, int rows, int odd_, int steps_, uint header_) thread
        : weights(weights_), row(min(row_, rows - 1)), odd(odd_), steps(steps_), header(header_),
          header_bytes(int(affine_header_bytes(GROUP, header_))), step_bytes(header_bytes + 16 * int(BITS)) {}

    void fetch(int k, int group_shift) thread {
        fetch_at(weights + block_offset(row, k / 128, steps, step_bytes, group_shift), k % 128);
    }

    // The stage at `within` of the step at `step` (the row's step, wherever the caller found it). A step's stages are
    // fetched in order, its first (`within` 0) before its second, so the header read at the first serves the second:
    // one load of it a step, where a pair a stage half was two dependent loads a stage (6 % of Qwen4-35B-A3B's 8-bit
    // prompt products, M5 Max, diagnostic).
    void fetch_at(device const uchar *step, const int within) thread {
        const uint kind = affine_header_of(header);
        if (PAIRS == 1) {
            // a group of 128 is the whole step: its pair, read at the first stage, is both halves' at the second too
            if (within == 0) {
                const float2 pair = affine_pair(step, 0u, header);
                scale[0] = scale[1] = pair.x;
                bias[0] = bias[1] = pair.y;
            }
        } else {
            if (within == 0) {
                if (kind == AFFINE_HEADER_F32) {
                    _Pragma("clang loop unroll(full)")
                    for (int w = 0; w < 2 * PAIRS; w += 2) {
                        const uint2 pair = ((device const uint2 *)step)[w / 2];
                        head[w] = pair.x;
                        head[w + 1] = pair.y;
                    }
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (int w = 0; w < PAIRS; ++w) {
                        head[w] = ((device const uint *)step)[w];
                    }
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int h = 0; h < 2; ++h) {
                const int g = (within + 32 * h + 8 * odd) >> shift;
                uint first = head[0];
                uint second = kind == AFFINE_HEADER_F32 ? head[1] : 0u;
                _Pragma("clang loop unroll(full)")
                for (int i = 1; i < PAIRS; ++i) {
                    if (i == g) {
                        first = kind == AFFINE_HEADER_F32 ? head[2 * i] : head[i];
                        second = kind == AFFINE_HEADER_F32 ? head[2 * i + 1] : 0u;
                    }
                }
                float2 pair;
                if (kind == AFFINE_HEADER_F32) {
                    pair = float2(as_type<float>(first), as_type<float>(second));
                } else if (kind == AFFINE_HEADER_BF16) {
                    pair = float2(as_type<float>(first << 16), as_type<float>(first & 0xffff0000u));
                } else {
                    pair = float2(as_type<half2>(first));
                }
                scale[h] = pair.x;
                bias[h] = pair.y;
            }
        }
        device const uint *at = (device const uint *)(step + header_bytes + (8 * odd + within / 16) * BITS);
        _Pragma("clang loop unroll(full)")
        for (int w = 0; w < int(BITS); ++w) {
            run[w] = at[w];
        }
    }

    // Chunk j's eight weights at `16 j` of `destination` (the row's place, `8 odd` in).
    void store(threadgroup half *destination) const thread {
        if (BITS == 8) {
            // two codes of a word a half2 at once: a byte b under the exponent of 1024 is the half 1024 + b, exactly, so
            // less 1024 it is `half(b)`, and each weight is `affine_weight`'s `fma(half(b), scale, bias)`
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                const half2 s = half2(half(scale[j / 2]));
                const half2 b = half2(half(bias[j / 2]));
                half2 w[4];
                _Pragma("clang loop unroll(full)")
                for (int i = 0; i < 2; ++i) {
                    const uint word = run[2 * j + i];
                    // bytes 0 and 2, then 1 and 3
                    const half2 even = as_type<half2>((word & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                    const half2 odd = as_type<half2>(((word >> 8) & 0x00ff00ffu) | 0x64006400u) - half2(1024.0h);
                    const half2 we = fma(even, s, b);
                    const half2 wo = fma(odd, s, b);
                    w[2 * i] = half2(we.x, wo.x);
                    w[2 * i + 1] = half2(we.y, wo.y);
                }
                *(threadgroup uint4 *)(destination + 16 * j) =
                    uint4(as_type<uint>(w[0]), as_type<uint>(w[1]), as_type<uint>(w[2]), as_type<uint>(w[3]));
            }
            return;
        }
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            const int from = j * BITS;
            const ulong low = run[from / 4];
            const ulong high = from / 4 + 1 < int(BITS) ? ulong(run[from / 4 + 1]) : 0ul;
            const ulong packed = ((high << 32) | low) >> (8 * (from % 4));
            const half s = half(scale[j / 2]);
            const half b = half(bias[j / 2]);
            const half4 lo = half4(affine_weight(affine_code<BITS>(packed, 0), s, b),
                                   affine_weight(affine_code<BITS>(packed, 1), s, b),
                                   affine_weight(affine_code<BITS>(packed, 2), s, b),
                                   affine_weight(affine_code<BITS>(packed, 3), s, b));
            const half4 hi = half4(affine_weight(affine_code<BITS>(packed, 4), s, b),
                                   affine_weight(affine_code<BITS>(packed, 5), s, b),
                                   affine_weight(affine_code<BITS>(packed, 6), s, b),
                                   affine_weight(affine_code<BITS>(packed, 7), s, b));
            *(threadgroup uint4 *)(destination + 16 * j) = uint4(as_type<uint2>(lo), as_type<uint2>(hi));
        }
    }
};

// One 16 x 32 x 16 operation, `c0` and `c1` the two 16-row halves of the destination (`BaseNAXFrag::mma`). On the hand
// layout (`matrix_layout_probe`) a lane's elements are, with `fm` and `fn` of the lane: `a[4 ri + j]` token row
// `fm + 8 ri` at k `fn + j`; `b0[4 ri + j]` and `b1` weight rows `fm + 8 ri` and `16 + fm + 8 ri` at k `fn + j`;
// `c0[4 ri + j]` and `c1` token row `fm + 8 ri` at weight rows `fn + j` and `16 + fn + j`. Elsewhere the caller fills
// them by the device's own maps (`naxa_mapped`), in the device's element order.
inline void naxa_mma(thread float (&c0)[8], thread float (&c1)[8], thread const half (&a)[8],
                     thread const half (&b0)[8], thread const half (&b1)[8]) {
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
        ct_a[i] = a[i];
        ct_b[i] = b0[i];
        ct_b[8 + i] = b1[i];
        ct_c[i] = c0[i];
        ct_c[8 + i] = c1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
        c0[i] = ct_c[i];
        c1[i] = ct_c[8 + i];
    }
}

// One 16 x 32 x 16 operation over `T` operands (bfloat), as `naxa_mma` lays them out.
template <typename T>
inline void naxe_mma(thread float (&c0)[8], thread float (&c1)[8], thread const T (&a)[8], thread const T (&b0)[8],
                     thread const T (&b1)[8]) {
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<T, T, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<T, T, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
        ct_a[i] = a[i];
        ct_b[i] = b0[i];
        ct_b[8 + i] = b1[i];
        ct_c[i] = c0[i];
        ct_c[8 + i] = c1[i];
    }
    op.run(ct_a, ct_b, ct_c);
    _Pragma("clang loop unroll(full)")
    for (uint i = 0; i < 8; ++i) {
        c0[i] = ct_c[i];
        c1[i] = ct_c[8 + i];
    }
}

// **The bf16 operation** (the Stream program's bf16 activation road, ADR-0050 amendment of 2026-12-13): `naxa_mma` over
// bfloat operands.
inline void naxa_mma(thread float (&c0)[8], thread float (&c1)[8], thread const bfloat (&a)[8],
                     thread const bfloat (&b0)[8], thread const bfloat (&b1)[8]) {
    naxe_mma<bfloat>(c0, c1, a, b0, b1);
}

// A loader's stage as `T` weights (`NaxaLoader::store`'s places): the `f32` weight `fma(code, scale, bias)` rounded once,
// as MLX dequantises to bf16.
template <typename T, uint BITS, uint GROUP>
inline void naxe_store(thread const NaxaLoader<BITS, GROUP> &loader, threadgroup T *destination) {
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        const int from = j * BITS;
        const ulong low = loader.run[from / 4];
        const ulong high = from / 4 + 1 < int(BITS) ? ulong(loader.run[from / 4 + 1]) : 0ul;
        const ulong packed = ((high << 32) | low) >> (8 * (from % 4));
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 8; ++e) {
            destination[16 * j + e] = T(fma(float(affine_code<BITS>(packed, e)), loader.scale[j / 2], loader.bias[j / 2]));
        }
    }
}

// A loader's stage in the walk's operand word: half as `NaxaLoader::store` always staged it, or bfloat as MLX
// dequantises (`naxe_store`).
template <uint BITS, uint GROUP>
inline void naxa_stage(thread const NaxaLoader<BITS, GROUP> &loader, threadgroup half *destination) {
    loader.store(destination);
}

template <uint BITS, uint GROUP>
inline void naxa_stage(thread const NaxaLoader<BITS, GROUP> &loader, threadgroup bfloat *destination) {
    naxe_store<bfloat, BITS, GROUP>(loader, destination);
}

#if !MATRIX_HAND_LAYOUT
// Off the hand layout: where element e of the 16 x 32 x 16 operands and destination sit, read from the device.
struct NaxaMap {
    uchar a_k[8], a_row[8];
    uchar b_k[16], b_row[16];
    uchar c_col[16], c_row[16];
    bool a_valid[8], b_valid[16], c_valid[16];
};
inline NaxaMap naxa_map() {
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    NaxaMap map;
    for (uint e = 0; e < 8; ++e) {
        map.a_valid[e] = ct_a.is_valid_element(e);
        const auto i = ct_a.get_multidimensional_index(e);
        map.a_k[e] = uchar(i[0]);
        map.a_row[e] = uchar(i[1]);
    }
    for (uint e = 0; e < 16; ++e) {
        map.b_valid[e] = ct_b.is_valid_element(e);
        const auto i = ct_b.get_multidimensional_index(e);
        map.b_k[e] = uchar(i[0]);
        map.b_row[e] = uchar(i[1]);
        map.c_valid[e] = ct_c.is_valid_element(e);
        const auto c = ct_c.get_multidimensional_index(e);
        map.c_col[e] = uchar(c[0]);
        map.c_row[e] = uchar(c[1]);
    }
    return map;
}
#endif

// **The walk of the affine prompt product** (`nax_affine_gemm_t`'s, shared with the block input's product
// `nax_affine_mix_read_t`): the sums of the tile's 64 tokens from `first_token` over 64 weight rows, the thread staging
// weight row `loader_row` as the tile's row `thread_index / 2`, left in `sum` (`sum[j][e]`: operation column j's
// destination, element e in the device's order). Which weight rows a tile holds moves no sum: each is its own row's K
// walk in the same order. Answers whether the SIMD group holds tokens of the tile.
template <uint BITS, uint GROUP, bool ONE, typename T = half>
inline bool naxa_walk(device const uchar *weights,
                      device const T *input,
                      constant AffineGemmParams &params,
                      threadgroup T *staged,
                      const int first_token,
                      const int loader_row,
                      uint thread_index,
                      uint simd_gid,
                      uint lane,
                      thread float (&sum)[4][8]) {
    const int columns = int(params.columns);
    const int rows = int(params.rows);
    const int steps = columns / 128;
    const int split = ONE ? 1 : int(params.split);
    const int tile_tokens = min(int(NAXA_BM), int(params.tokens) - first_token);
    const int sm = 16 * int(simd_gid);
    const bool busy = sm < tile_tokens;
    NaxaLoader<BITS, GROUP> loader(weights, loader_row, rows, int(thread_index % 2), steps, params.header);
    threadgroup T *own = staged + (thread_index / 2) * NAXA_LD + 8 * (thread_index % 2);
#if MATRIX_HAND_LAYOUT
    const int fm = (lane >> 2 & 4) | ((lane >> 1) & 3);
    const int fn = ((lane >> 2 & 2) | (lane & 1)) * 4;
    device const T *x0 = input + ulong(first_token + min(sm + fm, tile_tokens - 1)) * columns + fn;
    device const T *x1 = input + ulong(first_token + min(sm + fm + 8, tile_tokens - 1)) * columns + fn;
    vec<T, 4> a_now[4][2];
    vec<T, 4> a_next[4][2];
#else
    const NaxaMap map = naxa_map();
#endif
    float total[4][8];
    float acc[4][8];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 8; ++e) {
            total[j][e] = 0.0f;
            acc[j][e] = 0.0f;
        }
    }
    // every step of the loader's row lies a fixed stride past the one before (`block_offset`'s groups of rows)
    device const uchar *row_steps =
        weights + block_offset(loader.row, 0, steps, loader.step_bytes, params.group_shift);
    const ulong step_stride =
        block_offset(loader.row, 1, steps, loader.step_bytes, params.group_shift) -
        block_offset(loader.row, 0, steps, loader.step_bytes, params.group_shift);
    loader.fetch_at(row_steps, 0);
    naxa_stage(loader, own);
#if MATRIX_HAND_LAYOUT
    if (busy) {
        _Pragma("clang loop unroll(full)")
        for (int s = 0; s < 4; ++s) {
            a_now[s][0] = *(device const vec<T, 4> *)(x0 + 16 * s);
            a_now[s][1] = *(device const vec<T, 4> *)(x1 + 16 * s);
        }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // the walk: group g's steps g, g + split, ... each as two stages of 64 k
    int g = 0;
    int b = 0;
    int h = 0;
    int k = 0;
    const int stages = 2 * steps;
    for (int stage = 0; stage < stages; ++stage) {
        int ng = g;
        int nb = b;
        int nh = h + 1;
        if (nh == 2) {
            nh = 0;
            nb = b + split;
            if (nb >= steps) {
                ng = g + 1;
                nb = ng;
            }
        }
        const bool more = stage + 1 < stages;
        const int k_next = ONE ? k + 64 : nb * 128 + nh * 64;
        if (more) {
            // the next stage lies a fixed stride on, but a split walk over bfloat operands measured faster taking its
            // address from `block_offset` (M5 Max, diagnostic, 2,048 rows: the shared expert's g128 gate 92.7 against
            // 98.5 us and down 85.9 against 93.6; the same over half operands 2 to 3 % slower, so they keep the stride)
            if (ONE || is_same<T, half>::value) {
                loader.fetch_at(row_steps + ulong(k_next / 128) * step_stride, k_next % 128);
            } else {
                loader.fetch(k_next, int(params.group_shift));
            }
        }
        if (busy) {
            threadgroup const T *tile_now = staged + (stage & 1) * NAXA_TILE;
#if MATRIX_HAND_LAYOUT
            const int kn = more ? k_next : k;
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                a_next[s][0] = *(device const vec<T, 4> *)(x0 + kn + 16 * s);
                a_next[s][1] = *(device const vec<T, 4> *)(x1 + kn + 16 * s);
            }
            threadgroup const T *ws = tile_now + fm * NAXA_LD + fn;
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                T a[8];
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; ++c) {
                    a[c] = a_now[s][0][c];
                    a[4 + c] = a_now[s][1][c];
                }
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; j += 2) {
                    threadgroup const T *p0 = ws + (j * 16) * NAXA_LD + 16 * s;
                    threadgroup const T *p1 = p0 + 16 * NAXA_LD;
                    T b0[8];
                    T b1[8];
                    _Pragma("clang loop unroll(full)")
                    for (int r = 0; r < 2; ++r) {
                        const vec<T, 4> u0 = *(threadgroup const vec<T, 4> *)(p0 + r * 8 * NAXA_LD);
                        const vec<T, 4> u1 = *(threadgroup const vec<T, 4> *)(p1 + r * 8 * NAXA_LD);
                        _Pragma("clang loop unroll(full)")
                        for (int c = 0; c < 4; ++c) {
                            b0[4 * r + c] = u0[c];
                            b1[4 * r + c] = u1[c];
                        }
                    }
                    naxa_mma(acc[j], acc[j + 1], a, b0, b1);
                }
            }
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                a_now[s][0] = a_next[s][0];
                a_now[s][1] = a_next[s][1];
            }
#else
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                T a[8];
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 8; ++e) {
                    const int token = first_token + min(sm + map.a_row[e], tile_tokens - 1);
                    a[e] = map.a_valid[e] ? input[ulong(token) * columns + k + 16 * s + map.a_k[e]] : T(0.0f);
                }
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; j += 2) {
                    T b0[8];
                    T b1[8];
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 8; ++e) {
                        b0[e] = map.b_valid[e] ? tile_now[(j * 16 + map.b_row[e]) * NAXA_LD + 16 * s + map.b_k[e]]
                                               : T(0.0f);
                        b1[e] = map.b_valid[8 + e]
                            ? tile_now[(j * 16 + map.b_row[8 + e]) * NAXA_LD + 16 * s + map.b_k[8 + e]]
                            : T(0.0f);
                    }
                    naxa_mma(acc[j], acc[j + 1], a, b0, b1);
                }
            }
#endif
        }
        // a group's last stage: its sum joins the total (under ONE the accumulator is the sum)
        if (!ONE && (!more || ng != g)) {
            _Pragma("clang loop unroll(full)")
            for (int j = 0; j < 4; ++j) {
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 8; ++e) {
                    total[j][e] += acc[j][e];
                    acc[j][e] = 0.0f;
                }
            }
        }
        if (more) {
            naxa_stage(loader, own + ((stage + 1) & 1) * NAXA_TILE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        k = k_next;
        g = ng;
        b = nb;
        h = nh;
    }
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 8; ++e) {
            sum[j][e] = ONE ? acc[j][e] : total[j][e];
        }
    }
    return busy;
}

template <uint BITS, uint GROUP, bool ONE, typename T = half, typename O = float>
kernel void nax_affine_gemm_t(device const uchar *weights [[buffer(0)]],
                              device const T *input [[buffer(1)]],
                              device O *output [[buffer(2)]],
                              constant AffineGemmParams &params [[buffer(3)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]],
                              uint simd_gid [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup T staged[2 * NAXA_TILE];
    const int first_row = int(tile.x * NAX_BN);
    const int first_token = int(tile.y * NAXA_BM);
    const int rows = int(params.rows);
    const int tile_tokens = min(int(NAXA_BM), int(params.tokens) - first_token);
    const int sm = 16 * int(simd_gid);
    float sum[4][8];
    if (!naxa_walk<BITS, GROUP, ONE, T>(weights, input, params, staged, first_token, first_row + int(thread_index / 2),
                                     thread_index, simd_gid, lane, sum)) {
        return;
    }
#if MATRIX_HAND_LAYOUT
    const int fm = (lane >> 2 & 4) | ((lane >> 1) & 3);
    const int fn = ((lane >> 2 & 2) | (lane & 1)) * 4;
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        _Pragma("clang loop unroll(full)")
        for (int r = 0; r < 2; ++r) {
            const int token = sm + fm + 8 * r;
            const int column = first_row + 16 * j + fn;
            if (token < tile_tokens) {
                device O *destination = output + ulong(first_token + token) * rows + column;
                if (column + 4 <= rows) {
                    *(device vec<O, 4> *)destination = vec<O, 4>(float4(sum[j][4 * r + 0], sum[j][4 * r + 1],
                                                                        sum[j][4 * r + 2], sum[j][4 * r + 3]));
                } else {
                    _Pragma("clang loop unroll(full)")
                    for (int c = 0; c < 4; ++c) {
                        if (column + c < rows) {
                            destination[c] = O(sum[j][4 * r + c]);
                        }
                    }
                }
            }
        }
    }
#else
    const NaxaMap map = naxa_map();
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; j += 2) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) {
            const int token = sm + map.c_row[e];
            const int column = first_row + 16 * j + map.c_col[e];
            if (map.c_valid[e] && token < tile_tokens && column < rows) {
                output[ulong(first_token + token) * rows + column] = O(e < 8 ? sum[j][e] : sum[j + 1][e - 8]);
            }
        }
    }
#endif
}

#define NAXA_TYPED(name, bits, group, one, T, O)                                                     \
    template [[host_name(name)]] kernel void nax_affine_gemm_t<bits, group, one, T, O>(               \
        device const uchar *weights [[buffer(0)]], device const T *input [[buffer(1)]],           \
        device O *output [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],          \
        uint2 tile [[threadgroup_position_in_grid]],                                              \
        uint thread_index [[thread_index_in_threadgroup]],                                        \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
#define NAXA_NAMED(name, bits, group, one) NAXA_TYPED(name, bits, group, one, half, float)
// The bf16 road's product (ADR-0050 amendment of 2026-12-13): bf16 operand and bf16 output, as MLX's `qmm_t` over a
// bf16 model, the sums `f32`.
#define NAXA_BF16_INSTANCE(bits, group)                                                              \
    NAXA_TYPED("nax_affine_gemm_bf16_b" #bits "_g" #group, bits, group, false, bfloat, bfloat)
#define NAXA_ONE_BF16_INSTANCE(bits, group)                                                          \
    NAXA_TYPED("nax_affine_gemm_one_bf16_b" #bits "_g" #group, bits, group, true, bfloat, bfloat)
#define NAXA_INSTANCE(bits, group) NAXA_NAMED("nax_affine_gemm_b" #bits "_g" #group, bits, group, false)
// The one-accumulator product, for the widths `product_split` gives a split of one (`AFFINE_ONE_BITS`).
#define NAXA_ONE_INSTANCE(bits, group) NAXA_NAMED("nax_affine_gemm_one_b" #bits "_g" #group, bits, group, true)
NAXA_INSTANCE(2, 32)
NAXA_INSTANCE(2, 64)
NAXA_INSTANCE(2, 128)
NAXA_INSTANCE(3, 32)
NAXA_INSTANCE(3, 64)
NAXA_INSTANCE(3, 128)
NAXA_INSTANCE(4, 32)
NAXA_INSTANCE(4, 64)
NAXA_INSTANCE(4, 128)
NAXA_INSTANCE(5, 32)
NAXA_INSTANCE(5, 64)
NAXA_INSTANCE(5, 128)
NAXA_INSTANCE(6, 32)
NAXA_INSTANCE(6, 64)
NAXA_INSTANCE(6, 128)
NAXA_INSTANCE(8, 32)
NAXA_INSTANCE(8, 64)
NAXA_INSTANCE(8, 128)
NAXA_ONE_INSTANCE(4, 32)
NAXA_ONE_INSTANCE(4, 64)
NAXA_ONE_INSTANCE(4, 128)
NAXA_ONE_INSTANCE(8, 32)
NAXA_ONE_INSTANCE(8, 64)
NAXA_ONE_INSTANCE(8, 128)
NAXA_BF16_INSTANCE(2, 32)
NAXA_BF16_INSTANCE(2, 64)
NAXA_BF16_INSTANCE(2, 128)
NAXA_BF16_INSTANCE(3, 32)
NAXA_BF16_INSTANCE(3, 64)
NAXA_BF16_INSTANCE(3, 128)
NAXA_BF16_INSTANCE(4, 32)
NAXA_BF16_INSTANCE(4, 64)
NAXA_BF16_INSTANCE(4, 128)
NAXA_BF16_INSTANCE(5, 32)
NAXA_BF16_INSTANCE(5, 64)
NAXA_BF16_INSTANCE(5, 128)
NAXA_BF16_INSTANCE(6, 32)
NAXA_BF16_INSTANCE(6, 64)
NAXA_BF16_INSTANCE(6, 128)
NAXA_BF16_INSTANCE(8, 32)
NAXA_BF16_INSTANCE(8, 64)
NAXA_BF16_INSTANCE(8, 128)
NAXA_ONE_BF16_INSTANCE(4, 32)
NAXA_ONE_BF16_INSTANCE(4, 64)
NAXA_ONE_BF16_INSTANCE(4, 128)
NAXA_ONE_BF16_INSTANCE(8, 32)
NAXA_ONE_BF16_INSTANCE(8, 64)
NAXA_ONE_BF16_INSTANCE(8, 128)

// ---------------------------------------------------------------------------------------------
// **The gated residual's `up` product with the block input in its epilogue** (the Stream program's prompt read;
// `stream_mix_read_f32` and `f32_to_f16` folded in): a threadgroup owns 64 tokens and 16 hidden columns `c` of every
// one of the four branches, its weight rows `b · hidden + c` as the four 16-row columns of the operations, so each lane
// holds `u_b` of its own (token, column) for every branch b. Every `u_b` is the sum `nax_affine_gemm_t` writes for it
// (`naxa_walk`, the same K walk a row). The epilogue is the mixed read's `f32` expression, word for word
// (`stream_mix_read_value`: `x = (sum_b sigmoid(u_b) · n_b) / branches`, branch 0 first, each product and sum rounded
// on its own), written as the block input, its half copy (the bits `f32_to_f16` gives it, the operand of the products
// that read the block input on the matrix units) and, where `copy` is set, its bf16 copy (`stream_mix_read_bf16`'s, the
// prompt expert tiles' operand). The `up` rows themselves are never written. Off the hand layout the sums meet in
// threadgroup memory first. `nax_affine_mix_read_stream_*` reads `n_b` from the stream itself, `(x · inverse) · gain`
// with the inverse `stream_norm_inverse_f16`/`stream_write_norm_inverse_f16` kept for its (row, branch): the words of
// the normed rows the `f32` norms write, which a pass that folds every read never writes.
// ---------------------------------------------------------------------------------------------
constant uint NAXA_MIX_BRANCHES = 4;

struct NaxaMixParams {
    uint hidden;
    // nonzero: the bf16 copy is written too
    uint copy;
};

inline float naxa_mix_sigmoid(float x) {
    #pragma clang fp contract(off)
    return 1.0f / (1.0f + exp(-x));
}

// `stream_mix_read_value` of one (token, column): `u` the branches' `up` sums, `n` the token's normed value of the
// column in branch 0, the other branches `hidden` apart. FROM_STREAM: `n` is the stream's value instead, and each normed
// value is made again as the norm made it, `(x · inverse_b) · g_b` (`stream_norm_body`), `g` the gain at the column in
// branch 0.
template <bool FROM_STREAM, typename N = float>
inline float naxa_mix_value(thread const float (&u)[NAXA_MIX_BRANCHES], device const N *n, device const float *g,
                            thread const float (&inverse)[NAXA_MIX_BRANCHES], int hidden) {
    #pragma clang fp contract(off)
    float sum = 0.0f;
    _Pragma("clang loop unroll(full)")
    for (int b = 0; b < int(NAXA_MIX_BRANCHES); ++b) {
        const float normed = FROM_STREAM ? (float(n[b * hidden]) * inverse[b]) * g[b * hidden] : float(n[b * hidden]);
        float term = naxa_mix_sigmoid(u[b]) * normed;
        sum = b == 0 ? term : sum + term;
    }
    return sum / float(NAXA_MIX_BRANCHES);
}

// The folded read's body: `rows` the normed stream, or under FROM_STREAM the stream with `gain` (branch-major) and
// `inverses` (`branches` a token) beside it. On the bf16 activation road (`T` and `N` bfloat) the operand and the normed
// rows are bf16 and the block input is written once, as bf16, at `copy` (no `f32` rows, no half copy).
template <uint BITS, uint GROUP, bool FROM_STREAM, typename T = half, typename N = float>
inline void naxa_mix_read_body(device const uchar *weights,
                               device const T *input,
                               device const N *rows,
                               device const float *gain,
                               device const float *inverses,
                               constant AffineGemmParams &params,
                               device float *mixed,
                               device half *half_mixed,
                               device bfloat *copy,
                               constant NaxaMixParams &mix,
                               threadgroup T *staged,
                               uint2 tile,
                               uint thread_index,
                               uint simd_gid,
                               uint lane) {
    const int hidden = int(mix.hidden);
    const int first_column = int(tile.x) * 16;
    const int first_token = int(tile.y * NAXA_BM);
    const int tile_tokens = min(int(NAXA_BM), int(params.tokens) - first_token);
    const int sm = 16 * int(simd_gid);
    const int own = int(thread_index / 2);
    float sum[4][8];
    constexpr bool BF16_ROAD = !is_same_v<N, float>;
    const bool busy = naxa_walk<BITS, GROUP, false, T>(weights, input, params, staged, first_token,
                                                    (own / 16) * hidden + first_column + own % 16, thread_index,
                                                    simd_gid, lane, sum);
#if MATRIX_HAND_LAYOUT
    if (!busy) {
        return;
    }
    const int fm = (lane >> 2 & 4) | ((lane >> 1) & 3);
    const int fn = ((lane >> 2 & 2) | (lane & 1)) * 4;
    _Pragma("clang loop unroll(full)")
    for (int r = 0; r < 2; ++r) {
        const int token = sm + fm + 8 * r;
        if (token < tile_tokens) {
            const ulong row = ulong(first_token + token);
            const int column = first_column + fn;
            device const N *n = rows + row * NAXA_MIX_BRANCHES * ulong(hidden) + column;
            float inverse[NAXA_MIX_BRANCHES] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (FROM_STREAM) {
                const float4 held = *(device const float4 *)(inverses + row * NAXA_MIX_BRANCHES);
                _Pragma("clang loop unroll(full)")
                for (int b = 0; b < int(NAXA_MIX_BRANCHES); ++b) {
                    inverse[b] = held[b];
                }
            }
            float4 x;
            _Pragma("clang loop unroll(full)")
            for (int c = 0; c < 4; ++c) {
                const float u[NAXA_MIX_BRANCHES] = {sum[0][4 * r + c], sum[1][4 * r + c], sum[2][4 * r + c],
                                                    sum[3][4 * r + c]};
                x[c] = naxa_mix_value<FROM_STREAM, N>(u, n + c, gain + column + c, inverse, hidden);
            }
            const ulong at = row * ulong(hidden) + column;
            if (BF16_ROAD) {
                *(device bfloat4 *)(copy + at) = bfloat4(x);
                continue;
            }
            *(device float4 *)(mixed + at) = x;
            *(device half4 *)(half_mixed + at) = half4(x);
            if (mix.copy != 0) {
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; ++c) {
                    copy[at + c] = bfloat(x[c]);
                }
            }
        }
    }
#else
    // the staged weights' place, free after the walk's last barrier: 64 tokens by the tile's 64 weight rows
    threadgroup float *sums = (threadgroup float *)staged;
    if (busy) {
        const NaxaMap map = naxa_map();
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; j += 2) {
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 16; ++e) {
                if (map.c_valid[e]) {
                    sums[(sm + map.c_row[e]) * int(NAX_BN) + 16 * j + map.c_col[e]] =
                        e < 8 ? sum[j][e] : sum[j + 1][e - 8];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(thread_index); i < int(NAXA_BM) * 16; i += 128) {
        const int token = i / 16;
        const int c = i % 16;
        if (token < tile_tokens) {
            const ulong row = ulong(first_token + token);
            const float u[NAXA_MIX_BRANCHES] = {sums[token * int(NAX_BN) + c], sums[token * int(NAX_BN) + 16 + c],
                                                sums[token * int(NAX_BN) + 32 + c], sums[token * int(NAX_BN) + 48 + c]};
            float inverse[NAXA_MIX_BRANCHES] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (FROM_STREAM) {
                _Pragma("clang loop unroll(full)")
                for (int b = 0; b < int(NAXA_MIX_BRANCHES); ++b) {
                    inverse[b] = inverses[row * NAXA_MIX_BRANCHES + b];
                }
            }
            const float value = naxa_mix_value<FROM_STREAM, N>(
                u, rows + row * NAXA_MIX_BRANCHES * ulong(hidden) + first_column + c, gain + first_column + c, inverse,
                hidden);
            const ulong at = row * ulong(hidden) + first_column + c;
            if (BF16_ROAD) {
                copy[at] = bfloat(value);
                continue;
            }
            mixed[at] = value;
            half_mixed[at] = half(value);
            if (mix.copy != 0) {
                copy[at] = bfloat(value);
            }
        }
    }
#endif
}

// Over the normed stream (a pass cut at its layers, whose segments keep the normed rows).
template <uint BITS, uint GROUP>
kernel void nax_affine_mix_read_t(device const uchar *weights [[buffer(0)]],
                                  device const half *input [[buffer(1)]],
                                  device const float *normed [[buffer(2)]],
                                  constant AffineGemmParams &params [[buffer(3)]],
                                  device float *mixed [[buffer(4)]],
                                  device half *half_mixed [[buffer(5)]],
                                  device bfloat *copy [[buffer(6)]],
                                  constant NaxaMixParams &mix [[buffer(7)]],
                                  uint2 tile [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint simd_gid [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half staged[2 * NAXA_TILE];
    naxa_mix_read_body<BITS, GROUP, false>(weights, input, normed, nullptr, nullptr, params, mixed, half_mixed, copy, mix,
                                           staged, tile, thread_index, simd_gid, lane);
}

// Over the stream, its norm's gain and inverses (`stream_norm_inverse_f16`, `stream_write_norm_inverse_f16`).
template <uint BITS, uint GROUP>
kernel void nax_affine_mix_read_stream_t(device const uchar *weights [[buffer(0)]],
                                         device const half *input [[buffer(1)]],
                                         device const float *stream [[buffer(2)]],
                                         constant AffineGemmParams &params [[buffer(3)]],
                                         device float *mixed [[buffer(4)]],
                                         device half *half_mixed [[buffer(5)]],
                                         device bfloat *copy [[buffer(6)]],
                                         constant NaxaMixParams &mix [[buffer(7)]],
                                         device const float *gain [[buffer(8)]],
                                         device const float *inverses [[buffer(9)]],
                                         uint2 tile [[threadgroup_position_in_grid]],
                                         uint thread_index [[thread_index_in_threadgroup]],
                                         uint simd_gid [[simdgroup_index_in_threadgroup]],
                                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half staged[2 * NAXA_TILE];
    naxa_mix_read_body<BITS, GROUP, true>(weights, input, stream, gain, inverses, params, mixed, half_mixed, copy, mix,
                                          staged, tile, thread_index, simd_gid, lane);
}

// The bf16 activation road's read (ADR-0050 amendment of 2026-12-13): the mix's activations and the normed rows bf16, the
// block input written as bf16 alone (`mixed`).
template <uint BITS, uint GROUP>
kernel void nax_affine_mix_read_bf16_t(device const uchar *weights [[buffer(0)]],
                                       device const bfloat *input [[buffer(1)]],
                                       device const bfloat *normed [[buffer(2)]],
                                       constant AffineGemmParams &params [[buffer(3)]],
                                       device bfloat *mixed [[buffer(4)]],
                                       constant NaxaMixParams &mix [[buffer(5)]],
                                       uint2 tile [[threadgroup_position_in_grid]],
                                       uint thread_index [[thread_index_in_threadgroup]],
                                       uint simd_gid [[simdgroup_index_in_threadgroup]],
                                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat staged[2 * NAXA_TILE];
    naxa_mix_read_body<BITS, GROUP, false, bfloat, bfloat>(weights, input, normed, nullptr, nullptr, params, nullptr,
                                                           nullptr, mixed, mix, staged, tile, thread_index, simd_gid,
                                                           lane);
}

#define NAXA_MIX_BF16_INSTANCE(bits, group)                                                               \
    template [[host_name("nax_affine_mix_read_bf16_b" #bits "_g" #group)]] kernel void                    \
    nax_affine_mix_read_bf16_t<bits, group>(                                                              \
        device const uchar *weights [[buffer(0)]], device const bfloat *input [[buffer(1)]],              \
        device const bfloat *normed [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],       \
        device bfloat *mixed [[buffer(4)]], constant NaxaMixParams &mix [[buffer(5)]],                    \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],   \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
NAXA_MIX_BF16_INSTANCE(2, 32)
NAXA_MIX_BF16_INSTANCE(2, 64)
NAXA_MIX_BF16_INSTANCE(2, 128)
NAXA_MIX_BF16_INSTANCE(3, 32)
NAXA_MIX_BF16_INSTANCE(3, 64)
NAXA_MIX_BF16_INSTANCE(3, 128)
NAXA_MIX_BF16_INSTANCE(4, 32)
NAXA_MIX_BF16_INSTANCE(4, 64)
NAXA_MIX_BF16_INSTANCE(4, 128)
NAXA_MIX_BF16_INSTANCE(5, 32)
NAXA_MIX_BF16_INSTANCE(5, 64)
NAXA_MIX_BF16_INSTANCE(5, 128)
NAXA_MIX_BF16_INSTANCE(6, 32)
NAXA_MIX_BF16_INSTANCE(6, 64)
NAXA_MIX_BF16_INSTANCE(6, 128)
NAXA_MIX_BF16_INSTANCE(8, 32)
NAXA_MIX_BF16_INSTANCE(8, 64)
NAXA_MIX_BF16_INSTANCE(8, 128)

#define NAXA_MIX_INSTANCE(bits, group)                                                                    \
    template [[host_name("nax_affine_mix_read_b" #bits "_g" #group)]] kernel void                         \
    nax_affine_mix_read_t<bits, group>(                                                                   \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],                \
        device const float *normed [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],        \
        device float *mixed [[buffer(4)]], device half *half_mixed [[buffer(5)]],                         \
        device bfloat *copy [[buffer(6)]], constant NaxaMixParams &mix [[buffer(7)]],                     \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],   \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);         \
    template [[host_name("nax_affine_mix_read_stream_b" #bits "_g" #group)]] kernel void                  \
    nax_affine_mix_read_stream_t<bits, group>(                                                            \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],                \
        device const float *stream [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],        \
        device float *mixed [[buffer(4)]], device half *half_mixed [[buffer(5)]],                         \
        device bfloat *copy [[buffer(6)]], constant NaxaMixParams &mix [[buffer(7)]],                     \
        device const float *gain [[buffer(8)]], device const float *inverses [[buffer(9)]],               \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],   \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
NAXA_MIX_INSTANCE(2, 32)
NAXA_MIX_INSTANCE(2, 64)
NAXA_MIX_INSTANCE(2, 128)
NAXA_MIX_INSTANCE(3, 32)
NAXA_MIX_INSTANCE(3, 64)
NAXA_MIX_INSTANCE(3, 128)
NAXA_MIX_INSTANCE(4, 32)
NAXA_MIX_INSTANCE(4, 64)
NAXA_MIX_INSTANCE(4, 128)
NAXA_MIX_INSTANCE(5, 32)
NAXA_MIX_INSTANCE(5, 64)
NAXA_MIX_INSTANCE(5, 128)
NAXA_MIX_INSTANCE(6, 32)
NAXA_MIX_INSTANCE(6, 64)
NAXA_MIX_INSTANCE(6, 128)
NAXA_MIX_INSTANCE(8, 32)
NAXA_MIX_INSTANCE(8, 64)
NAXA_MIX_INSTANCE(8, 128)

// ---------------------------------------------------------------------------------------------
// **A prompt chunk's grouped MLX affine expert products on the matrix units** (the Stream program's routed block; the
// delta rule: a prompt token's bits are its own, never a decode token's). The loop is MLX's `affine_gather_qmm_rhs_nax`
// (mlx/backend/metal/kernels/quantized_nax.h, and `schedule_row_tile` of its utils.h; Copyright (c) 2023-2025 Apple Inc.,
// MIT License, the notice quoted at `nax_affine_gemm_t`) over the pass's slots sorted by expert
// (`stream_route_order`'s offsets): tile `y` of the grid is the y-th run of up to NAXE_BM consecutive sorted positions of
// one expert (experts ascending, each expert's positions cut from its first), and the tile reads that expert's plane(s)
// through the affine prompt product's staging (`NaxaLoader`, 64 k a stage in two buffers, the weight `affine_weight` in
// half). The gate and up tiles read the block input's bf16 copy (`stream_mix_read_bf16`, each value's one rounding, the
// bits the tiles once gave the `f32` input as they read it: half the bytes a tile reads); the down tiles read the activated
// rows in bf16; the sums are kept in `f32`.
//
// **One order for a row**: an output element is one accumulator from +0.0 over every 16 x 32 x 16 operation in
// increasing k (the product's K walked from its first column to its last), as `nax_affine_gemm_one_*`'s; it reads its
// own row of the activations and its expert's weight row alone. Which tile, which threadgroup and which rows share the
// tile move no bit, so a slot's output is a function of its own input row and its expert, alone or in any pass.
//
// The gate and up product answers 32 gate rows and the same 32 up rows a tile (its staged rows 0-31 the gate's, 32-63
// the up's) and writes `(g * sigmoid(g)) * u` of each in half, the down product's input; the down product answers 64 of
// its rows a tile from that half row and writes `f32`.
struct ExpertPromptParams {
    // The product's output rows (the width for the gate and up product, the hidden size for the down product), its
    // input columns, its 128-wide steps and its interleave shift.
    uint rows;
    uint columns;
    uint steps;
    uint shift;
    // An expert's plane bytes of the first and the second stack (the down product reads the first).
    uint plane_bytes;
    uint second_plane_bytes;
    uint bits;
    uint group;
    // The pass's experts a row (a slot's input row is its index over it) and the layer's experts.
    uint top_k;
    uint experts;
    // The planes' step header (`AFFINE_HEADER_*`).
    uint header;
};

// The exact road's tile (`naxf_product`): runs of up to 64 sorted positions.
constant uint NAXE_BM = 64;

// **Tile `tile`'s run** (MLX's `schedule_row_tile`): its expert, its first sorted position and its positions, runs of up
// to `BM` positions; false past the pass's last run. Every lane of a SIMD group answers the same.
template <uint BM = NAXE_BM>
inline bool naxe_run(device const uint *offsets, uint experts, uint tile, uint lane, thread uint &expert,
                     thread uint &first, thread uint &count) {
    uint before = 0;
    for (uint e = 0; e < experts; e += 32) {
        const uint g = e + lane;
        uint start = 0;
        uint end = 0;
        if (g < experts) {
            start = offsets[g];
            end = offsets[g + 1];
        }
        const uint runs = (end - start + BM - 1) / BM;
        const uint through = before + simd_prefix_inclusive_sum(runs);
        const uint owner = simd_sum(through <= tile ? 1u : 0u);
        if (owner < 32) {
            expert = e + owner;
            first = simd_shuffle(start, owner) + (tile - simd_shuffle(through - runs, owner)) * BM;
            count = min(BM, simd_shuffle(end, owner) - first);
            return true;
        }
        before = simd_shuffle(through, 31);
    }
    return false;
}

// The `I` row of the block's input a gate and up tile's position reads (its slot's row of the bf16 copy), or the `T`
// activated row a down tile's position reads (the position's own).
template <bool GATE_UP, typename T, typename I>
struct NaxeRows {
    device const I *input;
    device const T *activated;
    device const uint *order;
    uint first;
    uint top_k;
    uint columns;

    inline ulong row(uint position) const thread {
        return GATE_UP ? ulong(order[first + position] / top_k) * columns : ulong(first + position) * columns;
    }
    inline vec<T, 4> four(ulong at) const thread {
        if (GATE_UP) {
            return vec<T, 4>(*(device const vec<I, 4> *)(input + at));
        }
        return *(device const vec<T, 4> *)(activated + at);
    }
    inline T one(ulong at) const thread {
        return GATE_UP ? T(input[at]) : activated[at];
    }
};

inline float naxe_swiglu(float g, float u) {
    #pragma clang fp contract(off)
    return (g * (1.0f / (1.0f + exp(-g)))) * u;
}

// **The matrix-unit tile's geometry** (series item (d), 2026-12-13): MLX's `gather_qmm` tile of oMLX's
// `m5_gather_qmm_nax.py` (Apache-2.0; its `Geo`, `pair_row`, `tile_of` and `gather_db`, over MLX's `BaseNAXFrag`, MIT, the
// notice quoted at `nax_affine_gemm_t`): `BM` sorted positions by 64 staged weight rows a threadgroup, `BM / (16 RF)` row
// SIMD groups by `WN` column SIMD groups (`2 BM WN / RF` threads), SIMD group `g` holding positions `16 RF (g / WN)` to
// `+ 16 RF - 1` by the staged rows `(64 / WN) (g % WN)` to `+ 64 / WN - 1`: `RF` 16-row fragments of positions, each the
// destination of one 16 x 32 x 16 operation a 32 staged rows. The engine's tile (`ExpertTile::MATRIX` on the host) is 64
// positions by four SIMD groups of one fragment over all 64 staged rows, laid tile-on-x (`naxe_place`); MLX's 2 x 2 SIMD
// groups of 32 by 32 and oMLX's heights of 96 and 128 measured slower on the M5 Max and stay test-only
// (`NAXE_TILE_TUNING`). The weights are staged 64 k at a time in two buffers by the first 128
// threads (`NaxaLoader`, a staged row's even or odd chunks a thread, as every 64-row tile stages them), the next stage's
// codes read before this stage's operations, one barrier a stage; the activations are read where they lie, as
// `gather_db` reads them; a fragment of no position runs no operation. A gate and up tile stages its 16-row blocks
// alternating the gate's and the up's rows of the same 16 activated columns (`pair_row`), so the two halves of one
// operation hold the gate and the up of 16 columns in the same lanes. Each output is the one accumulator of every
// 16 x 32 x 16 operation in increasing k over its own position's row and its own weight row, the operations every 64-row
// tile ran: neither the height nor the layout moves a bit (`the_prompt_expert_tiles_answer_one_word_at_every_height`).
template <typename T, typename I, uint BITS, uint GROUP, bool GATE_UP, uint BM, uint RF, uint WN, typename O>
inline void naxe_product(threadgroup T *staged, device const uchar *first_planes, device const uchar *second_planes,
                         thread const NaxeRows<GATE_UP, T, I> &rows, uint expert, uint first, uint count,
                         device T *activated, device O *outputs, constant ExpertPromptParams &params,
                         uint column_tile, uint thread_index, uint simd_gid, uint lane) {
    static_assert(BM % 32 == 0 && BM >= 64 && BM <= 128 && (RF == 1 || RF == 2) && (WN == 1 || WN == 2) &&
                      BM % (16 * RF) == 0 && BM * WN / RF >= 64,
                  "a tile of 64 to 128 positions, one or two fragments by one or two column groups, 128 loaders");
    // the 32-row operations a SIMD group runs on each fragment
    constexpr int NP = 2 / int(WN);
    const int columns = int(params.columns);
    const int out_rows = int(params.rows);
    const int steps = columns / 128;
    const int first_row = int(column_tile) * (GATE_UP ? 32 : 64);
    const int tile_tokens = int(count);
    const int sm = 16 * int(RF) * (int(simd_gid) / int(WN));
    const int wn = int(simd_gid) % int(WN);
    // the fragments of positions: the first where the SIMD group holds any, the second where it holds more than 16
    const bool live0 = sm < tile_tokens;
    const bool live1 = RF > 1 && sm + 16 < tile_tokens;
    const bool loads = thread_index < 128;
    const int r = int(thread_index / 2) % 64;
    device const uchar *plane = first_planes + ulong(expert) * params.plane_bytes;
    int plane_row = first_row + r;
    if (GATE_UP) {
        // `pair_row`: blocks 0 and 2 the gate's columns 0-15 and 16-31, blocks 1 and 3 the up's
        if (((r >> 4) & 1) != 0) {
            plane = second_planes + ulong(expert) * params.second_plane_bytes;
        }
        plane_row = first_row + ((r >> 5) << 4) + (r & 15);
    }
    NaxaLoader<BITS, GROUP> loader(plane, plane_row, out_rows, int(thread_index % 2), steps, params.header);
    threadgroup T *own = staged + r * NAXA_LD + 8 * (thread_index % 2);
#if MATRIX_HAND_LAYOUT
    const int fm = (lane >> 2 & 4) | ((lane >> 1) & 3);
    const int fn = ((lane >> 2 & 2) | (lane & 1)) * 4;
    // fragment i's rows fm and fm + 8 of the lane
    ulong x[RF][2];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < int(RF); ++i) {
        _Pragma("clang loop unroll(full)")
        for (int h = 0; h < 2; ++h) {
            x[i][h] = rows.row(uint(min(sm + 16 * i + fm + 8 * h, tile_tokens - 1))) + ulong(fn);
        }
    }
#else
    const NaxaMap map = naxa_map();
    ulong a_rows[RF][8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < int(RF); ++i) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 8; ++e) {
            a_rows[i][e] = rows.row(uint(min(sm + 16 * i + int(map.a_row[e]), tile_tokens - 1)));
        }
    }
#endif
    // acc[i][p][f]: fragment i, operation p, half f
    float acc[RF][NP][2][8];
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < int(RF); ++i) {
        _Pragma("clang loop unroll(full)")
        for (int p = 0; p < NP; ++p) {
            _Pragma("clang loop unroll(full)")
            for (int f = 0; f < 2; ++f) {
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 8; ++e) {
                    acc[i][p][f][e] = 0.0f;
                }
            }
        }
    }
    const int shift = int(params.shift);
    if (loads) {
        loader.fetch(0, shift);
        naxe_store<T>(loader, own);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int stages = 2 * steps;
    for (int stage = 0; stage < stages; ++stage) {
        const bool more = stage + 1 < stages;
        const int k = 64 * stage;
        if (more && loads) {
            loader.fetch(k + 64, shift);
        }
        if (live0) {
            threadgroup const T *tile_now = staged + (stage & 1) * NAXA_TILE + (64 / int(WN)) * wn * NAXA_LD;
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < NP; ++p) {
                    T b0[8];
                    T b1[8];
#if MATRIX_HAND_LAYOUT
                    threadgroup const T *p0 = tile_now + (32 * p + fm) * NAXA_LD + fn + 16 * s;
                    threadgroup const T *p1 = p0 + 16 * NAXA_LD;
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < 2; ++q) {
                        const vec<T, 4> u0 = *(threadgroup const vec<T, 4> *)(p0 + q * 8 * NAXA_LD);
                        const vec<T, 4> u1 = *(threadgroup const vec<T, 4> *)(p1 + q * 8 * NAXA_LD);
                        _Pragma("clang loop unroll(full)")
                        for (int c = 0; c < 4; ++c) {
                            b0[4 * q + c] = u0[c];
                            b1[4 * q + c] = u1[c];
                        }
                    }
#else
                    threadgroup const T *pair = tile_now + 32 * p * NAXA_LD + 16 * s;
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 8; ++e) {
                        b0[e] = map.b_valid[e] ? pair[map.b_row[e] * NAXA_LD + map.b_k[e]] : T(0);
                        b1[e] = map.b_valid[8 + e] ? pair[map.b_row[8 + e] * NAXA_LD + map.b_k[8 + e]] : T(0);
                    }
#endif
                    _Pragma("clang loop unroll(full)")
                    for (int i = 0; i < int(RF); ++i) {
                        if (i == 0 || live1) {
                            T a[8];
#if MATRIX_HAND_LAYOUT
                            // the fragment's activations read where they lie, as `gather_db` reads them
                            const vec<T, 4> u0 = rows.four(x[i][0] + ulong(k + 16 * s));
                            const vec<T, 4> u1 = rows.four(x[i][1] + ulong(k + 16 * s));
                            _Pragma("clang loop unroll(full)")
                            for (int c = 0; c < 4; ++c) {
                                a[c] = u0[c];
                                a[4 + c] = u1[c];
                            }
#else
                            _Pragma("clang loop unroll(full)")
                            for (int e = 0; e < 8; ++e) {
                                a[e] = map.a_valid[e] ? rows.one(a_rows[i][e] + ulong(k + 16 * s + map.a_k[e])) : T(0);
                            }
#endif
                            naxe_mma<T>(acc[i][p][0], acc[i][p][1], a, b0, b1);
                        }
                    }
                }
            }
        }
        if (more && loads) {
            naxe_store<T>(loader, own + ((stage + 1) & 1) * NAXA_TILE);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // operation p of SIMD group wn: activated columns `16 (NP wn + p)` on (gate and up), output rows `32 (NP wn + p)` on
#if MATRIX_HAND_LAYOUT
    if (!live0) {
        return;
    }
    _Pragma("clang loop unroll(full)")
    for (int i = 0; i < int(RF); ++i) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < 2; ++q) {
            const int token = sm + 16 * i + fm + 8 * q;
            if (token < tile_tokens) {
                const ulong at = ulong(int(first) + token) * ulong(out_rows);
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < NP; ++p) {
                    const int pair = NP * wn + p;
                    if (GATE_UP) {
                        *(device vec<T, 4> *)(activated + at + ulong(first_row + 16 * pair + fn)) = vec<T, 4>(
                            float4(naxe_swiglu(acc[i][p][0][4 * q + 0], acc[i][p][1][4 * q + 0]),
                                   naxe_swiglu(acc[i][p][0][4 * q + 1], acc[i][p][1][4 * q + 1]),
                                   naxe_swiglu(acc[i][p][0][4 * q + 2], acc[i][p][1][4 * q + 2]),
                                   naxe_swiglu(acc[i][p][0][4 * q + 3], acc[i][p][1][4 * q + 3])));
                    } else {
                        _Pragma("clang loop unroll(full)")
                        for (int f = 0; f < 2; ++f) {
                            *(device vec<O, 4> *)(outputs + at + ulong(first_row + 32 * pair + 16 * f + fn)) =
                                vec<O, 4>(float4(acc[i][p][f][4 * q + 0], acc[i][p][f][4 * q + 1],
                                                 acc[i][p][f][4 * q + 2], acc[i][p][f][4 * q + 3]));
                        }
                    }
                }
            }
        }
    }
#else
    if (GATE_UP) {
        // off the hand layout a lane need not hold a gate's up: each operation's fragment goes through threadgroup
        // memory (the stages are done), 16 positions by its 32 staged rows, the gate's at 0-15 and the up's at 16-31
        threadgroup float *pairs = (threadgroup float *)staged + 512 * simd_gid;
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < int(RF); ++i) {
            const bool live = i == 0 ? live0 : live1;
            _Pragma("clang loop unroll(full)")
            for (int p = 0; p < NP; ++p) {
                if (live) {
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 16; ++e) {
                        if (map.c_valid[e]) {
                            pairs[int(map.c_row[e]) * 32 + int(map.c_col[e])] =
                                e < 8 ? acc[i][p][0][e] : acc[i][p][1][e - 8];
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (live) {
                    for (int m = 0; m < 8; ++m) {
                        const int at = int(lane) + 32 * m;
                        const int token = sm + 16 * i + at / 16;
                        if (token < tile_tokens) {
                            activated[ulong(int(first) + token) * ulong(out_rows) +
                                      ulong(first_row + 16 * (NP * wn + p) + at % 16)] =
                                T(naxe_swiglu(pairs[(at / 16) * 32 + at % 16], pairs[(at / 16) * 32 + 16 + at % 16]));
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else if (live0) {
        _Pragma("clang loop unroll(full)")
        for (int i = 0; i < int(RF); ++i) {
            if (i == 0 || live1) {
                _Pragma("clang loop unroll(full)")
                for (int p = 0; p < NP; ++p) {
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 16; ++e) {
                        const int token = sm + 16 * i + int(map.c_row[e]);
                        if (map.c_valid[e] && token < tile_tokens) {
                            outputs[ulong(int(first) + token) * ulong(out_rows) +
                                    ulong(first_row + 32 * (NP * wn + p) + map.c_col[e])] =
                                O(e < 8 ? acc[i][p][0][e] : acc[i][p][1][e - 8]);
                        }
                    }
                }
            }
        }
    }
#endif
}

// **The tile and column a threadgroup takes** (oMLX's `tile_of`): under `GX` 0 the grid is (columns, tiles), MLX's own;
// else tile `t` lies at x `t % GX` and (t / GX, column) at y, so the threadgroups of one row tile share an x and a tile's
// columns run `GX` threadgroups apart.
template <uint GX>
inline void naxe_place(uint2 group, uint column_tiles, thread uint &tile, thread uint &column) {
    if (GX > 0) {
        tile = (group.y / column_tiles) * GX + group.x;
        column = group.y % column_tiles;
    } else {
        tile = group.y;
        column = group.x;
    }
}

template <typename T, typename I, uint BITS, uint GROUP, uint BM, uint RF, uint WN, uint GX>
kernel void nax_expert_gate_up_affine_prompt_t(device const uchar *gate_planes [[buffer(0)]],
                                               device const uchar *up_planes [[buffer(1)]],
                                               device const I *input [[buffer(2)]],
                                               device const uint *order [[buffer(3)]],
                                               device const uint *offsets [[buffer(4)]],
                                               device T *activated [[buffer(5)]],
                                               constant ExpertPromptParams &params [[buffer(6)]],
                                               uint2 group [[threadgroup_position_in_grid]],
                                               uint thread_index [[thread_index_in_threadgroup]],
                                               uint simd_gid [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup T staged[2 * NAXA_TILE];
    uint tile = 0;
    uint column = 0;
    naxe_place<GX>(group, params.rows / 32, tile, column);
    uint expert = 0;
    uint first = 0;
    uint count = 0;
    if (!naxe_run<BM>(offsets, params.experts, tile, lane, expert, first, count)) {
        return;
    }
    const NaxeRows<true, T, I> rows{input, nullptr, order, first, params.top_k, params.columns};
    naxe_product<T, I, BITS, GROUP, true, BM, RF, WN, float>(staged, gate_planes, up_planes, rows, expert, first, count,
                                                     activated, nullptr, params, column, thread_index, simd_gid, lane);
}

template <typename T, uint BITS, uint GROUP, uint BM, uint RF, uint WN, uint GX, typename O>
kernel void nax_expert_down_affine_prompt_t(device const uchar *planes [[buffer(0)]],
                                            device const T *activated [[buffer(1)]],
                                            device const uint *offsets [[buffer(2)]],
                                            device O *outputs [[buffer(3)]],
                                            constant ExpertPromptParams &params [[buffer(4)]],
                                            uint2 group [[threadgroup_position_in_grid]],
                                            uint thread_index [[thread_index_in_threadgroup]],
                                            uint simd_gid [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup T staged[2 * NAXA_TILE];
    uint tile = 0;
    uint column = 0;
    naxe_place<GX>(group, params.rows / 64, tile, column);
    uint expert = 0;
    uint first = 0;
    uint count = 0;
    if (!naxe_run<BM>(offsets, params.experts, tile, lane, expert, first, count)) {
        return;
    }
    const NaxeRows<false, T, T> rows{nullptr, activated, nullptr, first, params.top_k, params.columns};
    naxe_product<T, T, BITS, GROUP, false, BM, RF, WN, O>(staged, planes, planes, rows, expert, first, count, nullptr, outputs,
                                                  params, column, thread_index, simd_gid, lane);
}

// `name`'s gate and up tile and its down tiles writing `f32` (the default road's) and bf16 (the bf16 road's)
#define NAXE_INSTANCE(gate_up_name, down_name, down_bf16_name, BITS_, GROUP_, BM_, RF_, WN_, GX_)                                       \
    template [[host_name(gate_up_name)]] kernel void nax_expert_gate_up_affine_prompt_t<bfloat, bfloat, BITS_, GROUP_, BM_, RF_, WN_, GX_>( \
        device const uchar *gate_planes [[buffer(0)]], device const uchar *up_planes [[buffer(1)]],                  \
        device const bfloat *input [[buffer(2)]], device const uint *order [[buffer(3)]],                            \
        device const uint *offsets [[buffer(4)]], device bfloat *activated [[buffer(5)]],                            \
        constant ExpertPromptParams &params [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],             \
        uint thread_index [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]],         \
        uint lane [[thread_index_in_simdgroup]]);                                                                     \
    template [[host_name(down_name)]] kernel void nax_expert_down_affine_prompt_t<bfloat, BITS_, GROUP_, BM_, RF_, WN_, GX_, float>(   \
        device const uchar *planes [[buffer(0)]], device const bfloat *activated [[buffer(1)]],                      \
        device const uint *offsets [[buffer(2)]], device float *outputs [[buffer(3)]],                               \
        constant ExpertPromptParams &params [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],             \
        uint thread_index [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]],         \
        uint lane [[thread_index_in_simdgroup]]);                                                                     \
    template [[host_name(down_bf16_name)]] kernel void nax_expert_down_affine_prompt_t<bfloat, BITS_, GROUP_, BM_, RF_, WN_, GX_, bfloat>( \
        device const uchar *planes [[buffer(0)]], device const bfloat *activated [[buffer(1)]],                      \
        device const uint *offsets [[buffer(2)]], device bfloat *outputs [[buffer(3)]],                              \
        constant ExpertPromptParams &params [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],             \
        uint thread_index [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]],         \
        uint lane [[thread_index_in_simdgroup]]);
#define NAXE_GROUP(bits, group)                                                                                         \
    NAXE_INSTANCE("nax_expert_gate_up_affine_prompt_bf16_b" #bits "_g" #group,                                         \
                  "nax_expert_down_affine_prompt_bf16_b" #bits "_g" #group,                                            \
                  "nax_expert_down_affine_prompt_bf16_out_b" #bits "_g" #group, bits, group, NAXE_TILE_BM, NAXE_TILE_RF, NAXE_TILE_WN, NAXE_TILE_GX)
#define NAXE_WIDTH(bits)                                                                                                \
    NAXE_GROUP(bits, 32)                                                                                                \
    NAXE_GROUP(bits, 64)                                                                                                \
    NAXE_GROUP(bits, 128)
// TUNING_PLACEHOLDER
NAXE_WIDTH(2)
NAXE_WIDTH(3)
NAXE_WIDTH(4)
NAXE_WIDTH(5)
NAXE_WIDTH(6)
NAXE_WIDTH(8)
#ifdef NAXE_TILE_TUNING
// (a test's definition, never compiled into an engine's library) **every tile height and layout at 4-bit group 64**:
// the tiles whose words the engine's must answer, and whose times chose it (the engine's own tile is its own pipelines)
#define NAXE_TUNE(bm, rf, wn, gx)                                                                                       \
    NAXE_INSTANCE("naxe_tune_gate_up_m" #bm "_r" #rf "_n" #wn "_x" #gx, "naxe_tune_down_m" #bm "_r" #rf "_n" #wn "_x" #gx, \
                  "naxe_tune_down_out_m" #bm "_r" #rf "_n" #wn "_x" #gx, 4, 64, bm, rf, wn, gx)
#if !(NAXE_TILE_BM == 64 && NAXE_TILE_RF == 1 && NAXE_TILE_WN == 1 && NAXE_TILE_GX == 0)
NAXE_TUNE(64, 1, 1, 0)
#endif
#if !(NAXE_TILE_BM == 96 && NAXE_TILE_RF == 1 && NAXE_TILE_WN == 1 && NAXE_TILE_GX == 0)
NAXE_TUNE(96, 1, 1, 0)
#endif
#if !(NAXE_TILE_BM == 128 && NAXE_TILE_RF == 1 && NAXE_TILE_WN == 1 && NAXE_TILE_GX == 0)
NAXE_TUNE(128, 1, 1, 0)
#endif
#if !(NAXE_TILE_BM == 64 && NAXE_TILE_RF == 2 && NAXE_TILE_WN == 2 && NAXE_TILE_GX == 0)
NAXE_TUNE(64, 2, 2, 0)
#endif
#if !(NAXE_TILE_BM == 96 && NAXE_TILE_RF == 2 && NAXE_TILE_WN == 2 && NAXE_TILE_GX == 0)
NAXE_TUNE(96, 2, 2, 0)
#endif
#if !(NAXE_TILE_BM == 128 && NAXE_TILE_RF == 2 && NAXE_TILE_WN == 2 && NAXE_TILE_GX == 0)
NAXE_TUNE(128, 2, 2, 0)
#endif
#if !(NAXE_TILE_BM == 64 && NAXE_TILE_RF == 1 && NAXE_TILE_WN == 1 && NAXE_TILE_GX == 32)
NAXE_TUNE(64, 1, 1, 32)
#endif
#if !(NAXE_TILE_BM == 96 && NAXE_TILE_RF == 1 && NAXE_TILE_WN == 1 && NAXE_TILE_GX == 32)
NAXE_TUNE(96, 1, 1, 32)
#endif
#if !(NAXE_TILE_BM == 128 && NAXE_TILE_RF == 1 && NAXE_TILE_WN == 1 && NAXE_TILE_GX == 32)
NAXE_TUNE(128, 1, 1, 32)
#endif
#if !(NAXE_TILE_BM == 64 && NAXE_TILE_RF == 2 && NAXE_TILE_WN == 2 && NAXE_TILE_GX == 32)
NAXE_TUNE(64, 2, 2, 32)
#endif
#if !(NAXE_TILE_BM == 96 && NAXE_TILE_RF == 2 && NAXE_TILE_WN == 2 && NAXE_TILE_GX == 32)
NAXE_TUNE(96, 2, 2, 32)
#endif
#if !(NAXE_TILE_BM == 128 && NAXE_TILE_RF == 2 && NAXE_TILE_WN == 2 && NAXE_TILE_GX == 32)
NAXE_TUNE(128, 2, 2, 32)
#endif
#endif
#ifdef NAXE_F32_INPUT_DEFINITION
// (a test's definition, never compiled into an engine's library) **the gate and up tiles over the `f32` block input**,
// each value rounded to bf16 as a lane reads it: the road before the block input's bf16 copy (`stream_mix_read_bf16`),
// which the copy's tiles answer word for word
template [[host_name("nax_expert_gate_up_affine_prompt_f32_input_b4_g64")]] kernel void
nax_expert_gate_up_affine_prompt_t<bfloat, float, 4, 64, NAXE_TILE_BM, NAXE_TILE_RF, NAXE_TILE_WN, NAXE_TILE_GX>(
    device const uchar *gate_planes [[buffer(0)]], device const uchar *up_planes [[buffer(1)]],
    device const float *input [[buffer(2)]], device const uint *order [[buffer(3)]],
    device const uint *offsets [[buffer(4)]], device bfloat *activated [[buffer(5)]],
    constant ExpertPromptParams &params [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]);
#endif

// ---------------------------------------------------------------------------------------------
// **A prompt chunk's router logits on the bf16 road on the matrix units** (series item (d), 2026-12-13; the ADR-0050
// amendment of 2026-12-13's road): the block input's bf16 rows against the release's bf16 router (its `f32` promotion,
// rounded back exactly), as oMLX's router reads them (`self.gate(x)` over bf16, MLX's steel product), the sums `f32`
// and the logits written `f32`. A threadgroup of four SIMD groups answers 64 rows by 64 experts' logits, SIMD group g
// rows 16 g to 16 g + 15 as two 16 x 32 x 16 operations a 16 k; the router's 64 rows are staged 64 k at a time in two
// buffers (each thread a row's 32 values, read as `f32` and rounded to bf16 as it stages them), the next stage read
// before this stage's operations, one barrier a stage, as `naxa_walk` stages a product's weights (MLX's
// `qmm_t_nax_staged`, the notice quoted at `nax_affine_gemm_t`). Each logit is one accumulator from +0.0 over every
// operation in increasing k over its own row and its own expert's row: a row's logits are its own in any pass. The
// threadgroups past the experts' (x = experts / 64) answer the shared expert's gate logit in `f32` over the bf16 row
// widened, a SIMD group a row: lane l sums x[j] w[j] over j = l, l + 32, ... ascending from +0, then `simd_sum` (the
// gate's 8-bit plane keeps its `f32` dequantised values, which bf16 would round).
struct RouterParams {
    uint hidden;
    uint experts;
    uint top_k;
    uint rows;
};

constant uint NAXR_BM = 64;

// A router's four values as one load of its own element alignment (a vector arena's view keeps four bytes): `f32` or a
// release's `bf16`.
template <typename W> struct naxr_quad;
template <> struct naxr_quad<float> {
    typedef packed_float4 type;
};
template <> struct naxr_quad<bfloat> {
    typedef packed_bfloat4 type;
};
constant uint NAXR_BN = 64;

template <typename W>
kernel void nax_route_logits_t(device const bfloat *input [[buffer(0)]],
                                  device const W *router [[buffer(1)]],
                                  device const float *shared_gate [[buffer(2)]],
                                  device float *logits [[buffer(3)]],
                                  constant RouterParams &params [[buffer(4)]],
                                  uint2 tile [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint simd_gid [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    threadgroup bfloat staged[2 * NAXA_TILE];
    const int hidden = int(params.hidden);
    const int rows = int(params.rows);
    const int logit_count = int(params.experts) + 1;
    const int first_token = int(tile.y * NAXR_BM);
    if (tile.x * NAXR_BN >= params.experts) {
        // the shared expert's gate logit, a SIMD group a row
        #pragma clang fp contract(off)
        for (int t = int(simd_gid); t < int(NAXR_BM); t += 4) {
            const int row = first_token + t;
            if (row >= rows) {
                break;
            }
            device const bfloat *x = input + ulong(row) * ulong(hidden);
            float partial = 0.0f;
            // sixteen terms' reads in flight at once, added in the increasing j of one at a time (series 1 of
            // 2026-12-14: read one at a time, these threadgroups' chain of reads was the launch's tail, 167 -> 67 us at
            // 2,048 rows, 415 -> 240 us at 8,192, the same words)
            const int whole = hidden - hidden % 512;
            for (int base = 0; base < whole; base += 512) {
                float terms[16];
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < 16; ++u) {
                    const int j = base + 32 * u + int(lane);
                    terms[u] = float(x[j]) * shared_gate[j];
                }
                _Pragma("clang loop unroll(full)")
                for (int u = 0; u < 16; ++u) {
                    partial += terms[u];
                }
            }
            for (int j = whole + int(lane); j < hidden; j += 32) {
                partial += float(x[j]) * shared_gate[j];
            }
            const float total = simd_sum(partial);
            if (lane == 0) {
                logits[ulong(row) * ulong(logit_count) + params.experts] = total;
            }
        }
        return;
    }
    const int first_expert = int(tile.x * NAXR_BN);
    const int sm = 16 * int(simd_gid);
    const int tile_tokens = min(int(NAXR_BM), rows - first_token);
    const bool busy = sm < tile_tokens;
    // thread t stages router row t / 2's 32 values from 32 (t % 2) of each stage
    device const W *w_row = router + ulong(first_expert + int(thread_index / 2)) * ulong(hidden) + 32 * (thread_index % 2);
    threadgroup bfloat *own = staged + (thread_index / 2) * NAXA_LD + 32 * (thread_index % 2);
    typename naxr_quad<W>::type held[8];
    _Pragma("clang loop unroll(full)")
    for (int v = 0; v < 8; ++v) {
        held[v] = *(device const typename naxr_quad<W>::type *)(w_row + 4 * v);
    }
    _Pragma("clang loop unroll(full)")
    for (int v = 0; v < 8; ++v) {
        *(threadgroup vec<bfloat, 4> *)(own + 4 * v) = vec<bfloat, 4>(float4(held[v]));
    }
#if MATRIX_HAND_LAYOUT
    const int fm = (lane >> 2 & 4) | ((lane >> 1) & 3);
    const int fn = ((lane >> 2 & 2) | (lane & 1)) * 4;
    device const bfloat *x0 = input + ulong(first_token + min(sm + fm, tile_tokens - 1)) * ulong(hidden) + fn;
    device const bfloat *x1 = input + ulong(first_token + min(sm + fm + 8, tile_tokens - 1)) * ulong(hidden) + fn;
#else
    const NaxaMap map = naxa_map();
#endif
    float acc[4][8];
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 8; ++e) {
            acc[j][e] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int stages = hidden / 64;
    for (int stage = 0; stage < stages; ++stage) {
        const bool more = stage + 1 < stages;
        const int k = 64 * stage;
        if (more) {
            _Pragma("clang loop unroll(full)")
            for (int v = 0; v < 8; ++v) {
                held[v] = *(device const typename naxr_quad<W>::type *)(w_row + k + 64 + 4 * v);
            }
        }
        if (busy) {
            threadgroup const bfloat *tile_now = staged + (stage & 1) * NAXA_TILE;
            _Pragma("clang loop unroll(full)")
            for (int s = 0; s < 4; ++s) {
                bfloat a[8];
#if MATRIX_HAND_LAYOUT
                const vec<bfloat, 4> u0 = *(device const vec<bfloat, 4> *)(x0 + k + 16 * s);
                const vec<bfloat, 4> u1 = *(device const vec<bfloat, 4> *)(x1 + k + 16 * s);
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; ++c) {
                    a[c] = u0[c];
                    a[4 + c] = u1[c];
                }
#else
                _Pragma("clang loop unroll(full)")
                for (int e = 0; e < 8; ++e) {
                    const int token = first_token + min(sm + int(map.a_row[e]), tile_tokens - 1);
                    a[e] = map.a_valid[e] ? input[ulong(token) * ulong(hidden) + ulong(k + 16 * s + map.a_k[e])]
                                          : bfloat(0.0f);
                }
#endif
                _Pragma("clang loop unroll(full)")
                for (int j = 0; j < 4; j += 2) {
                    bfloat b0[8];
                    bfloat b1[8];
#if MATRIX_HAND_LAYOUT
                    threadgroup const bfloat *p0 = tile_now + (16 * j + fm) * NAXA_LD + fn + 16 * s;
                    threadgroup const bfloat *p1 = p0 + 16 * NAXA_LD;
                    _Pragma("clang loop unroll(full)")
                    for (int q = 0; q < 2; ++q) {
                        const vec<bfloat, 4> v0 = *(threadgroup const vec<bfloat, 4> *)(p0 + q * 8 * NAXA_LD);
                        const vec<bfloat, 4> v1 = *(threadgroup const vec<bfloat, 4> *)(p1 + q * 8 * NAXA_LD);
                        _Pragma("clang loop unroll(full)")
                        for (int c = 0; c < 4; ++c) {
                            b0[4 * q + c] = v0[c];
                            b1[4 * q + c] = v1[c];
                        }
                    }
#else
                    _Pragma("clang loop unroll(full)")
                    for (int e = 0; e < 8; ++e) {
                        b0[e] = map.b_valid[e] ? tile_now[(16 * j + map.b_row[e]) * NAXA_LD + 16 * s + map.b_k[e]]
                                               : bfloat(0.0f);
                        b1[e] = map.b_valid[8 + e]
                            ? tile_now[(16 * j + map.b_row[8 + e]) * NAXA_LD + 16 * s + map.b_k[8 + e]]
                            : bfloat(0.0f);
                    }
#endif
                    naxe_mma<bfloat>(acc[j], acc[j + 1], a, b0, b1);
                }
            }
        }
        if (more) {
            threadgroup bfloat *next = own + ((stage + 1) & 1) * NAXA_TILE;
            _Pragma("clang loop unroll(full)")
            for (int v = 0; v < 8; ++v) {
                *(threadgroup vec<bfloat, 4> *)(next + 4 * v) = vec<bfloat, 4>(float4(held[v]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!busy) {
        return;
    }
#if MATRIX_HAND_LAYOUT
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; ++j) {
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < 2; ++q) {
            const int token = sm + fm + 8 * q;
            if (token < tile_tokens) {
                device float *destination =
                    logits + ulong(first_token + token) * ulong(logit_count) + ulong(first_expert + 16 * j + fn);
                _Pragma("clang loop unroll(full)")
                for (int c = 0; c < 4; ++c) {
                    destination[c] = acc[j][4 * q + c];
                }
            }
        }
    }
#else
    _Pragma("clang loop unroll(full)")
    for (int j = 0; j < 4; j += 2) {
        _Pragma("clang loop unroll(full)")
        for (int e = 0; e < 16; ++e) {
            const int token = sm + int(map.c_row[e]);
            if (map.c_valid[e] && token < tile_tokens) {
                logits[ulong(first_token + token) * ulong(logit_count) + ulong(first_expert + 16 * j + map.c_col[e])] =
                    e < 8 ? acc[j][e] : acc[j + 1][e - 8];
            }
        }
    }
#endif
}

// The router read as the release stores it: `f32` rounded to bf16 as it stages, or the release's `bf16` as stored (the
// same staged values: a release's bf16 widened to `f32` rounds back to itself).
#define NAX_ROUTE_LOGITS_INSTANCE(NAME, W)                                                                   \
    template [[host_name(NAME)]] kernel void nax_route_logits_t<W>(                                        \
        device const bfloat *input [[buffer(0)]], device const W *router [[buffer(1)]],                    \
        device const float *shared_gate [[buffer(2)]], device float *logits [[buffer(3)]],                 \
        constant RouterParams &params [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],          \
        uint thread_index [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]]);
NAX_ROUTE_LOGITS_INSTANCE("nax_route_logits_bf16", float)
NAX_ROUTE_LOGITS_INSTANCE("nax_route_logits_bf16_bf16r", bfloat)

// **The exact road of the expert prompt tiles** (`--prompt-precision exact`): the same tiles in the same schedule
// (`naxe_run`), every operand `f32`: the slot's `f32` row, the weight `fma(code, scale, bias)` in `f32`, products on the
// SIMD groups' `simdgroup_float8x8` (the matrix units round a float operand: measured 2.2e-3 of the scale against the half
// road's 5.3e-4 on the routed test's 300 rows, TF-P02-140). A stage is 64 k: the tile's 64 rows of activations and its 64 weight
// rows, each 64 floats (32 KiB in all); each output is one accumulator over K in increasing stages, eight k a product.
template <uint BITS, uint GROUP, bool GATE_UP>
inline void naxf_product(threadgroup float *a_tile, threadgroup float *w_tile, device const float *rows_in,
                         device const uint *order, uint expert, uint first, uint count,
                         device const uchar *first_planes, device const uchar *second_planes,
                         device float *activated, device float *outputs, constant ExpertPromptParams &params,
                         uint2 tile, uint thread_index, uint simd_gid) {
    const int columns = int(params.columns);
    const int out_rows = int(params.rows);
    const int steps = columns / 128;
    const int first_row = int(tile.x) * (GATE_UP ? 32 : 64);
    const int r = int(thread_index / 2);
    const int odd = int(thread_index % 2);
    device const uchar *plane = first_planes + ulong(expert) * params.plane_bytes;
    int plane_row = first_row + r;
    if (GATE_UP) {
        plane = r < 32 ? plane : second_planes + ulong(expert) * params.second_plane_bytes;
        plane_row = first_row + r % 32;
    }
    NaxaLoader<BITS, GROUP> loader(plane, plane_row, out_rows, odd, steps, params.header);
    threadgroup float *w_own = w_tile + r * 64 + 8 * odd;
    // thread t stages position t / 2's k 32 (t % 2) .. + 32 of the stage (a position past the run its last one's)
    const uint p = min(uint(r), count - 1);
    const ulong source = GATE_UP ? ulong(order[first + p] / params.top_k) : ulong(first + p);
    device const float *x = rows_in + source * ulong(columns) + 32 * odd;
    threadgroup float *a_own = a_tile + r * 64 + 32 * odd;
    const bool busy = 16 * simd_gid < count;
    simdgroup_float8x8 acc[2][8];
    for (uint i = 0; i < 2; ++i) {
        for (uint c = 0; c < 8; ++c) {
            acc[i][c] = simdgroup_float8x8(0.0f);
        }
    }
    const int shift = int(params.shift);
    for (int k = 0; k < columns; k += 64) {
        loader.fetch(k, shift);
        _Pragma("clang loop unroll(full)")
        for (int j = 0; j < 4; ++j) {
            const int from = j * BITS;
            const ulong low = loader.run[from / 4];
            const ulong high = from / 4 + 1 < int(BITS) ? ulong(loader.run[from / 4 + 1]) : 0ul;
            const ulong packed = ((high << 32) | low) >> (8 * (from % 4));
            const float scale = loader.scale[j / 2];
            const float bias = loader.bias[j / 2];
            _Pragma("clang loop unroll(full)")
            for (int e = 0; e < 8; ++e) {
                w_own[16 * j + e] = fma(float(affine_code<BITS>(packed, e)), scale, bias);
            }
        }
        _Pragma("clang loop unroll(full)")
        for (int q = 0; q < 8; ++q) {
            *(threadgroup float4 *)(a_own + 4 * q) = *(device const float4 *)(x + k + 4 * q);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (busy) {
            for (uint kk = 0; kk < 64; kk += 8) {
                simdgroup_float8x8 a0;
                simdgroup_float8x8 a1;
                simdgroup_load(a0, a_tile + (16 * simd_gid) * 64 + kk, 64);
                simdgroup_load(a1, a_tile + (16 * simd_gid + 8) * 64 + kk, 64);
                for (uint c = 0; c < 8; ++c) {
                    simdgroup_float8x8 b;
                    simdgroup_load(b, w_tile + (8 * c) * 64 + kk, 64, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc[0][c], a0, b, acc[0][c]);
                    simdgroup_multiply_accumulate(acc[1][c], a1, b, acc[1][c]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint c = 0; c < 8; ++c) {
            simdgroup_store(acc[i][c], a_tile + (16 * simd_gid + 8 * i) * 64 + 8 * c, 64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint width = GATE_UP ? 32 : 64;
    for (uint at = thread_index; at < 64 * width; at += 128) {
        const uint position = at / width;
        const uint column = at % width;
        if (position < count) {
            const ulong to = ulong(first + position) * ulong(out_rows) + ulong(first_row + int(column));
            if (GATE_UP) {
                activated[to] = naxe_swiglu(a_tile[position * 64 + column], a_tile[position * 64 + 32 + column]);
            } else {
                outputs[to] = a_tile[position * 64 + column];
            }
        }
    }
}

template <uint BITS, uint GROUP>
kernel void simd_expert_gate_up_affine_prompt_t(device const uchar *gate_planes [[buffer(0)]],
                                                device const uchar *up_planes [[buffer(1)]],
                                                device const float *input [[buffer(2)]],
                                                device const uint *order [[buffer(3)]],
                                                device const uint *offsets [[buffer(4)]],
                                                device float *activated [[buffer(5)]],
                                                constant ExpertPromptParams &params [[buffer(6)]],
                                                uint2 tile [[threadgroup_position_in_grid]],
                                                uint thread_index [[thread_index_in_threadgroup]],
                                                uint simd_gid [[simdgroup_index_in_threadgroup]],
                                                uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a_tile[64 * 64];
    threadgroup float w_tile[64 * 64];
    uint expert = 0;
    uint first = 0;
    uint count = 0;
    if (!naxe_run(offsets, params.experts, tile.y, lane, expert, first, count)) {
        return;
    }
    naxf_product<BITS, GROUP, true>(a_tile, w_tile, input, order, expert, first, count, gate_planes, up_planes,
                                    activated, nullptr, params, tile, thread_index, simd_gid);
}

template <uint BITS, uint GROUP>
kernel void simd_expert_down_affine_prompt_t(device const uchar *planes [[buffer(0)]],
                                             device const float *activated [[buffer(1)]],
                                             device const uint *offsets [[buffer(2)]],
                                             device float *outputs [[buffer(3)]],
                                             constant ExpertPromptParams &params [[buffer(4)]],
                                             uint2 tile [[threadgroup_position_in_grid]],
                                             uint thread_index [[thread_index_in_threadgroup]],
                                             uint simd_gid [[simdgroup_index_in_threadgroup]],
                                             uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float a_tile[64 * 64];
    threadgroup float w_tile[64 * 64];
    uint expert = 0;
    uint first = 0;
    uint count = 0;
    if (!naxe_run(offsets, params.experts, tile.y, lane, expert, first, count)) {
        return;
    }
    naxf_product<BITS, GROUP, false>(a_tile, w_tile, activated, nullptr, expert, first, count, planes, planes,
                                     nullptr, outputs, params, tile, thread_index, simd_gid);
}

#define NAXF_INSTANCE(bits, group)                                                                                      \
    template [[host_name("simd_expert_gate_up_affine_prompt_b" #bits "_g" #group)]] kernel void                       \
    simd_expert_gate_up_affine_prompt_t<bits, group>(                                                                   \
        device const uchar *gate_planes [[buffer(0)]], device const uchar *up_planes [[buffer(1)]],                  \
        device const float *input [[buffer(2)]], device const uint *order [[buffer(3)]],                             \
        device const uint *offsets [[buffer(4)]], device float *activated [[buffer(5)]],                             \
        constant ExpertPromptParams &params [[buffer(6)]], uint2 tile [[threadgroup_position_in_grid]],              \
        uint thread_index [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]],         \
        uint lane [[thread_index_in_simdgroup]]);                                                                     \
    template [[host_name("simd_expert_down_affine_prompt_b" #bits "_g" #group)]] kernel void                          \
    simd_expert_down_affine_prompt_t<bits, group>(                                                                      \
        device const uchar *planes [[buffer(0)]], device const float *activated [[buffer(1)]],                       \
        device const uint *offsets [[buffer(2)]], device float *outputs [[buffer(3)]],                               \
        constant ExpertPromptParams &params [[buffer(4)]], uint2 tile [[threadgroup_position_in_grid]],              \
        uint thread_index [[thread_index_in_threadgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]],         \
        uint lane [[thread_index_in_simdgroup]]);
#define NAXF_WIDTH(bits)                                                                                                \
    NAXF_INSTANCE(bits, 32)                                                                                             \
    NAXF_INSTANCE(bits, 64)                                                                                             \
    NAXF_INSTANCE(bits, 128)
NAXF_WIDTH(2)
NAXF_WIDTH(3)
NAXF_WIDTH(4)
NAXF_WIDTH(5)
NAXF_WIDTH(6)
NAXF_WIDTH(8)

// The step order's group count (TF-P02-077, owner decisions of 2026-11-14 and 2026-11-15): on a device whose matrix
// unit adds a step's products one after another (the M4 class), a Q4_K or Q6_K row's K is four groups, group g two
// 32-wide steps of every 256-wide block (`q4k_order_step`, `q6k_order_step`), each one chain, the groups added in
// group order from +0.0; the few-row vector product (`vec_decode_*_steps_t`), the decode tile
// (`nax_decode_*_t<4, true>`) and the prompt product (`nax_gemm_steps_h`) all sum in it.
constant uint STEP_ORDER_GROUPS = 4;

// Step j (0 or 1, ascending) of group g: the two steps whose codes share their bytes, so a group reads each byte it
// needs once. Q4_K: the low and high nibbles of the 32-byte run g (steps 2g, 2g + 1). Q6_K: the low and high nibbles
// of one 32-byte `ql` run under the same `qh` run (steps s and s + 2 of half g / 2, s = 4 (g / 2) + g % 2).
inline uint q4k_order_step(uint g, uint j) {
    return 2 * g + j;
}

inline uint q6k_order_step(uint g, uint j) {
    return 4 * (g >> 1) + (g & 1) + 2 * j;
}

// ---------------------------------------------------------------------------------------------
// **The prompt product in the step order** (devices whose matrix unit adds a step's products one after another,
// the M4 class; Q4_K and Q6_K): `nax_gemm_h`'s tile and arithmetic, its passes cut by the step order's groups in
// place of the K groups by blocks, so a prompt row is the decode row of the same token
// (`the_step_order_answers_its_definition_on_every_road`).
// ---------------------------------------------------------------------------------------------
// The k of slot `q`'s first element in pass `pass` (the step order's group) of its prompt product: a slot is one
// 32-wide step of one block, `8 / STEP_ORDER_GROUPS` slots a block.
template <uint Format>
inline uint step_slot_k(uint block, uint q, uint pass) {
    constexpr uint per_block = 8 / STEP_ORDER_GROUPS;
    const uint j = q % per_block;
    const uint step = Format == MPP_FORMAT_Q4K ? q4k_order_step(pass, j) : q6k_order_step(pass, j);
    return (block + q / per_block) * 256 + 32 * step;
}

template <uint Format, bool Quads, uint BM>
inline void nax_gemm_steps_run(threadgroup half *staged, device const uchar *weights,
                         device const half *input,
                         device float *output, constant GemmParams &params, uint2 tile,
                         uint thread_index, uint simd_gid, uint lane,
                         thread const OperandMap<16> &map_a, thread const OperandMap<32> &map_b,
                         thread const OperandMap<16> &map_c) {
    // A SIMD group owns 32 token rows whatever the tile: a tile of BM tokens is BM / 32 groups of
    // two (the weight columns), so a narrower tile is fewer groups and the same arithmetic a row.
    constexpr uint SM = 32;
    constexpr uint SN = NAX_BN / NAX_WN;
    constexpr uint THREADS = (BM / SM) * NAX_WN * 32;
    constexpr uint TM = SM / 16;
    constexpr uint TN = SN / 32;
    static_assert(SM % 16 == 0 && SN % 32 == 0, "a SIMD group's block is whole fragments");

    const uint first_row = tile.x * NAX_BN;
    const uint first_token = tile.y * BM;
    const uint columns = params.columns;
    // The step order (`STEP_ORDER_GROUPS`): group g is two 32-wide steps of every block, one chain each, blocks
    // ascending, the groups' sums added in group order. A pass runs one group (one chain measured faster than two
    // groups a pass, and than the groups on SIMD groups, on every M4 shape but the narrowest,
    // `evidence/TF-P02-077/m4-q4k-q6k-step-split-order-20261114.md`). A round stages four 32-wide slots side by side
    // (128 k, the order by blocks' round): slot q is the pass's step j = q % (8 / G) in block `block + q / (8 / G)`;
    // a Q4_K group's two steps are one 32-byte run of codes, staged by one item as the order by blocks stages it.
    constexpr uint block_k = 256;
    constexpr uint W = 32;
    constexpr uint SLOTS = NAX_BK / W;
    constexpr uint PER_BLOCK = 8 / STEP_ORDER_GROUPS;
    static_assert(SLOTS % PER_BLOCK == 0, "a round holds whole blocks' slots");
    const uint blocks_per_row = columns / block_k;
    const uint tm = SM * (simd_gid / NAX_WN);
    const uint tn = SN * (simd_gid % NAX_WN);

    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();

    // **The lane's place in each operand, asked of the cooperative tensors** and not assumed: the
    // element `e` of an operand sits at the tensor coordinates the device's own map gives, which
    // differ between GPU generations. The k position `u` of an element holds the product's k
    // `matrix_k(u)`, the same function for both operands, so the order the matrix unit sums in is
    // the same on every device.
    float total[TM][TN][16];
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < TN; ++j) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                total[i][j][e] = 0.0f;
            }
        }
    }
    // Where each element of a lane's operands is, which does not change with k: the element of the
    // activation row `a_offset` (from the start of the input; plus the step's k) and the element of
    // the staged weight tile `b_offset` (plus the step's kk). A device whose elements are not whole
    // runs of four reads them one by one, and the address of an element is worked out once here
    // instead of at every step.
    uint a_offset[Quads ? 1 : TM][Quads ? 1 : 16];
    uint b_offset[Quads ? 1 : TN][Quads ? 1 : 32];
    if (!Quads) {
        #pragma unroll
        for (uint i = 0; i < (Quads ? 1 : TM); ++i) {
            #pragma unroll
            for (uint e = 0; e < (Quads ? 1 : 16); ++e) {
                const uint at = min(first_token + tm + i * 16 + map_a.minor[e], params.tokens - 1);
                a_offset[i][e] = at * columns + matrix_k(map_a.major[e]);
            }
        }
        #pragma unroll
        for (uint j = 0; j < (Quads ? 1 : TN); ++j) {
            #pragma unroll
            for (uint e = 0; e < (Quads ? 1 : 32); ++e) {
                b_offset[j][e] = (tn + j * 32 + map_b.minor[e]) * NAX_BKP + matrix_k(map_b.major[e]);
            }
        }
    }
    for (uint pass = 0; pass < STEP_ORDER_GROUPS; ++pass) {
        float acc[TM][TN][16];
        #pragma unroll
        for (uint i = 0; i < TM; ++i) {
            #pragma unroll
            for (uint j = 0; j < TN; ++j) {
                #pragma unroll
                for (uint e = 0; e < 16; ++e) {
                    acc[i][j][e] = 0.0f;
                }
            }
        }
        for (uint block = 0; block < blocks_per_row; block += SLOTS / PER_BLOCK) {
            {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                constexpr uint per_slot = NAX_BN;
                if (Format == MPP_FORMAT_Q4K) {
                    // a block's two steps of the pass: 64 contiguous k from the 32-byte run `pass`
                    for (uint item = thread_index; item < (SLOTS / PER_BLOCK) * per_slot; item += THREADS) {
                        const uint m = item / per_slot;
                        if (block + m < blocks_per_row) {
                            mpp_stage<Format>(staged + m * PER_BLOCK * W, weights, first_row, params.rows,
                                              step_slot_k<Format>(block + m, 0, pass), blocks_per_row,
                                              params.group_shift, item % per_slot, PER_BLOCK * W, NAX_BKP);
                        }
                    }
                } else {
                    for (uint item = thread_index; item < SLOTS * per_slot; item += THREADS) {
                        const uint q = item / per_slot;
                        if (block + q / PER_BLOCK < blocks_per_row) {
                            mpp_stage<Format>(staged + q * W, weights, first_row, params.rows,
                                              step_slot_k<Format>(block, q, pass), blocks_per_row,
                                              params.group_shift, item % per_slot, W, NAX_BKP);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint kk = 0; kk < NAX_BK; kk += 32) {
                    if (block + kk / W / PER_BLOCK >= blocks_per_row) {
                        continue;
                    }
                    const uint ka = step_slot_k<Format>(block, kk / W, pass) + kk % W;
                    half a[TM][16];
                    #pragma unroll
                    for (uint i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (uint q = 0; q < 4; ++q) {
                            const uint token = min(
                                first_token + tm + i * 16 + map_a.minor[4 * q], params.tokens - 1);
                            device const half *row = input + ulong(token) * columns + ka;
                            if (Quads) {
                                const half4 run = *(device const half4 *)(
                                    row + matrix_k(map_a.major[4 * q]));
                                a[i][4 * q + 0] = run.x;
                                a[i][4 * q + 1] = run.y;
                                a[i][4 * q + 2] = run.z;
                                a[i][4 * q + 3] = run.w;
                            } else {
                                #pragma unroll
                                for (uint t = 0; t < 4; ++t) {
                                    const uint e = 4 * q + t;
                                    a[i][e] = map_a.valid[e]
                                        ? input[ulong(a_offset[i][e]) + ka]
                                        : half(0);
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (uint j = 0; j < TN; ++j) {
                        half b[32];
                        #pragma unroll
                        for (uint q = 0; q < 8; ++q) {
                            threadgroup const half *row =
                                staged + (tn + j * 32 + map_b.minor[4 * q]) * NAX_BKP + kk;
                            if (Quads) {
                                const half4 run = *(threadgroup const half4 *)(
                                    row + matrix_k(map_b.major[4 * q]));
                                b[4 * q + 0] = run.x;
                                b[4 * q + 1] = run.y;
                                b[4 * q + 2] = run.z;
                                b[4 * q + 3] = run.w;
                            } else {
                                #pragma unroll
                                for (uint t = 0; t < 4; ++t) {
                                    const uint e = 4 * q + t;
                                    b[e] = map_b.valid[e] ? staged[b_offset[j][e] + kk] : half(0);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint i = 0; i < TM; ++i) {
                            #pragma unroll
                            for (uint e = 0; e < 16; ++e) {
                                ct_c[e] = acc[i][j][e];
                                ct_a[e] = a[i][e];
                            }
                            #pragma unroll
                            for (uint e = 0; e < 32; ++e) {
                                ct_b[e] = b[e];
                            }
                            op.run(ct_a, ct_b, ct_c);
                            #pragma unroll
                            for (uint e = 0; e < 16; ++e) {
                                acc[i][j][e] = ct_c[e];
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint i = 0; i < TM; ++i) {
            #pragma unroll
            for (uint j = 0; j < TN; ++j) {
                #pragma unroll
                for (uint e = 0; e < 16; ++e) {
                    total[i][j][e] += acc[i][j][e];
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < TN; ++j) {
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                const uint token = first_token + tm + i * 16 + map_c.minor[4 * q];
                const uint column = first_row + tn + j * 32 + map_c.major[4 * q];
                if (Quads) {
                    if (token < params.tokens) {
                        device float *destination = output + ulong(token) * params.rows + column;
                        if (column + 4 <= params.rows) {
                            *(device float4 *)destination = float4(
                                total[i][j][4 * q + 0], total[i][j][4 * q + 1],
                                total[i][j][4 * q + 2], total[i][j][4 * q + 3]);
                        } else {
                            #pragma unroll
                            for (uint t = 0; t < 4; ++t) {
                                if (column + t < params.rows) {
                                    destination[t] = total[i][j][4 * q + t];
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll
                    for (uint t = 0; t < 4; ++t) {
                        const uint e = 4 * q + t;
                        const uint at = first_token + tm + i * 16 + map_c.minor[e];
                        const uint col = first_row + tn + j * 32 + map_c.major[e];
                        if (map_c.valid[e] && at < params.tokens && col < params.rows) {
                            output[ulong(at) * params.rows + col] = total[i][j][e];
                        }
                    }
                }
            }
        }
    }
}

template <uint Format, uint BM>
kernel void nax_gemm_steps_h(device const uchar *weights [[buffer(0)]],
                       device const half *input [[buffer(1)]],
                       device float *output [[buffer(2)]],
                       constant GemmParams &params [[buffer(3)]],
                       uint2 tile [[threadgroup_position_in_grid]],
                       uint thread_index [[thread_index_in_threadgroup]],
                       uint simd_gid [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    // **Where each lane's elements sit, asked of the cooperative tensors** and not assumed: the
    // element `e` of an operand is at the tensor coordinates the device's own map gives, which
    // differ between GPU generations. The k position `u` of an element holds the product's k
    // `matrix_k(u)`, the same function for both operands and every device, so the sums the matrix
    // unit makes run over the same k in the same positions everywhere. Where every element comes
    // in runs of four consecutive k (the M5 map) the runs are read whole; where a device's runs
    // are shorter, the elements one by one: the same values either way.
    threadgroup half staged[NAX_BN * NAX_BKP];
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    OperandMap<16> map_a;
    OperandMap<32> map_b;
    OperandMap<16> map_c;
    map_a.read(ct_a);
    map_b.read(ct_b);
    map_c.read(ct_c);
    bool quads = true;
    for (uint q = 0; q < 4; ++q) {
        quads = quads && map_a.run4[q] && map_c.run4[q];
    }
    for (uint q = 0; q < 8; ++q) {
        quads = quads && map_b.run4[q];
    }
    if (simd_all(quads)) {
        nax_gemm_steps_run<Format, true, BM>(staged, weights, input, output, params, tile, thread_index, simd_gid,
                                   lane, map_a, map_b, map_c);
    } else {
        nax_gemm_steps_run<Format, false, BM>(staged, weights, input, output, params, tile, thread_index, simd_gid,
                                    lane, map_a, map_b, map_c);
    }
}

#define NAX_GEMM_STEPS_INSTANCE(name, format, token_tile)                                             \
    template [[host_name(name)]] kernel void nax_gemm_steps_h<format, token_tile>(                       \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],        \
        device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],            \
        uint2 tile [[threadgroup_position_in_grid]],                                              \
        uint thread_index [[thread_index_in_threadgroup]],                                        \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);
NAX_GEMM_STEPS_INSTANCE("nax_q4_k_gemm_steps", MPP_FORMAT_Q4K, 128)
NAX_GEMM_STEPS_INSTANCE("nax_q4_k_gemm_steps_64", MPP_FORMAT_Q4K, 64)
NAX_GEMM_STEPS_INSTANCE("nax_q6_k_gemm_steps", MPP_FORMAT_Q6K, 128)
NAX_GEMM_STEPS_INSTANCE("nax_q6_k_gemm_steps_64", MPP_FORMAT_Q6K, 64)

// ---------------------------------------------------------------------------------------------
// nax_decode_q4k, nax_decode_q6k: the decode product on the matrix units (TF-P02-096). Every
// weight is dequantised straight into the operand fragment the unit reads (no threadgroup
// memory), so the work a weight costs does not depend on how many tokens use it, and a token's
// result does not depend on the others: the single decode step, a verify pass and a batch of
// seats run the same arithmetic and agree bit for bit.
//
// A threadgroup is NAXD_SPLIT SIMD groups on the same 32 weight rows, each taking every
// NAXD_SPLIT-th super-block of K and walking it in 16 x 32 x 32 `matmul2d` operations (16 tokens x
// 32 rows x 32 of K); their sums meet in threadgroup memory in group order. Grid x is the weight
// row tiles, grid y the tiles of 16 tokens. Activations are half (`f32_to_f16` made them once for
// all the products that share them),
// weights are dequantised to half (4-bit values as exact half pairs: 1024 + q is exact, so the
// nibble OR-ed into the mantissa of 1024 minus 1024 is q), sums are float.
// ---------------------------------------------------------------------------------------------

// The K split of a decode tile is a template parameter: 4 SIMD groups for large matrices, 16 (more
// loads in flight) for small ones, which a tile of four groups leaves latency-bound.

// The rows of the fragment this lane holds: tokens fm + 8 * ri, weight rows (nn * 16 + fm + 8 * ri).
// A tile is 16 tokens (`NAXD_PROLOGUE`, ri = 0, 1) or 8 (`NAXD_PROLOGUE_TOKENS(8)`, ri = 0: an 8 x 32 x 32 op, its
// activations read from threadgroup memory, `NAXD_RUN_NARROW`; where the unit adds one product after another, the M4
// class, it costs half the 16-token op for the same weights). Either token count leaves every output's sum as it was:
// the same products, in the same order, the same groups.
//
// A threadgroup runs `simd_groups` SIMD groups (`params.bits`, 0 for SPLIT; a divisor of SPLIT): SIMD
// group w computes K groups w, w + simd_groups, ... one after another, each from a zero accumulator
// over the same blocks in the same order into its own partial, so every partial, and their sum in
// group order, is the one a SIMD group a group gives: the count moves no bit
// (`the_decode_tile_spread_moves_no_bit`).
#if MATRIX_HAND_LAYOUT
// The tile's fragments are filled in the layout the loads are written for, which is the unit's own.
#define NAXD_FRAGMENTS
#define NAXD_A ct_a
#define NAXD_B ct_b
#define NAXD_RUN                                                                                  \
    if constexpr (naxd_ri == 1) {                                                                 \
        NAXD_RUN_NARROW                                                                           \
    } else {                                                                                      \
        op.run(ct_a, ct_b, ct_c);                                                                 \
    }
#define NAXD_GROUP_EXCHANGE
#define NAXD_RESULT                                                                               \
    _Pragma("unroll") for (uint nn = 0; nn < 2; ++nn) {                                           \
        _Pragma("unroll") for (uint ri = 0; ri < naxd_ri; ++ri) {                                 \
            _Pragma("unroll") for (uint j = 0; j < 4; ++j) {                                      \
                partial[kgroup][fm + 8 * ri][nn * 16 + fn + j] = ct_c[(nn * naxd_ri + ri) * 4 + j]; \
            }                                                                                     \
        }                                                                                         \
    }
#else
// This device's cooperative tensors are laid out otherwise: the loads fill hand-laid arrays, which
// reach the tensors through the K group's scratch (the group's own 2 KB of `partial`, free until
// its result; only the SIMD group computing the group touches it) at the tensor positions the
// layout names; `matrix_k` and the hand coordinates agree, so the position of every k, and with it
// the order of the unit's sums, is the one the hand layout has. The result is written straight into
// `partial` by the tensor's own coordinates.
#define NAXD_FRAGMENTS                                                                            \
    half hand_a[8 * naxd_ri];                                                                     \
    half hand_b[32];
#define NAXD_GROUP_EXCHANGE                                                                       \
    const Exchange exchange = Exchange{                                                           \
        reinterpret_cast<threadgroup half *>(&partial[kgroup][0][0]), nullptr};
#define NAXD_A hand_a
#define NAXD_B hand_b
#define NAXD_RUN                                                                                  \
    if constexpr (naxd_ri == 1) {                                                                 \
        operand_in<OPERAND_B32>(ct_b, hand_b, exchange, fm, fn);                                  \
        NAXD_RUN_NARROW                                                                           \
    } else {                                                                                      \
        operand_in<OPERAND_A32>(ct_a, hand_a, exchange, fm, fn);                                  \
        operand_in<OPERAND_B32>(ct_b, hand_b, exchange, fm, fn);                                  \
        op.run(ct_a, ct_b, ct_c);                                                                 \
    }
#define NAXD_RESULT                                                                               \
    _Pragma("unroll") for (uint e = 0; e < 8 * naxd_ri; ++e) {                                    \
        if (ct_c.is_valid_element(e)) {                                                           \
            const auto index = ct_c.get_multidimensional_index(e);                                \
            partial[kgroup][uint(index[1])][uint(index[0])] = ct_c[e];                            \
        }                                                                                         \
    }                                                                                             \
    simdgroup_barrier(mem_flags::mem_threadgroup);
#endif

// The 8-token op: the unit takes 8 rows only with the left operand in memory, so the K group's 8 x 32 activations
// (`naxd_shared.left`, written by `NAXD_LOAD_A` at the hand layout's places of the 16-token op's top rows) are read
// from there.
#define NAXD_RUN_NARROW                                                                           \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                                \
    {                                                                                             \
        tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> left(                       \
            naxd_shared.left[kgroup], dextents<int32_t, 2>(32, 8), array<int32_t, 2>{1, 32});     \
        op.run(left, ct_b, ct_c);                                                                 \
    }                                                                                             \
    simdgroup_barrier(mem_flags::mem_threadgroup);

// A decode tile's threadgroup memory: the K groups' partials and, at 8 tokens only, their activations (a 16-token tile
// of 16 K groups fills the 32 KB partials alone).
template <uint SPLIT, uint TOKENS>
struct NaxdShared {
    float partial[SPLIT][16][32];
};
template <uint SPLIT>
struct NaxdShared<SPLIT, 8> {
    float partial[SPLIT][16][32];
    half left[SPLIT][8 * 32];
};

// The SIMD groups of a tile: `params.bits` names them (0 for SPLIT).
#define NAXD_SIMD_GROUPS (params.bits == 0 ? SPLIT : params.bits)

// `partial` keeps 16 token rows at either token count: off the hand layout a K group's 2 KB of it are the scratch its
// 32 x 32 weight operand passes through.
#define NAXD_PROLOGUE_TOKENS(tt)                                                                  \
    constexpr uint naxd_tokens = (tt);                                                            \
    constexpr uint naxd_ri = naxd_tokens / 8;                                                     \
    const uint simd_groups = NAXD_SIMD_GROUPS;                                                    \
    threadgroup NaxdShared<SPLIT, naxd_tokens> naxd_shared;                                       \
    threadgroup float(&partial)[SPLIT][16][32] = naxd_shared.partial;                             \
    const uint n0 = tile.x * 32;                                                                  \
    const uint token0 = tile.y * naxd_tokens;                                                     \
    const uint tokens_here = min(naxd_tokens, params.tokens - token0);                            \
    const uint qid = lane >> 2;                                                                   \
    const uint fm = (qid & 4) | ((lane >> 1) & 3);                                                \
    const uint fn = ((qid & 2) | (lane & 1)) * 4;                                                 \
    const uint columns = params.columns;                                                          \
    const uint blocks_per_row = columns / 256;                                                    \
    constexpr auto descriptor = matmul2d_descriptor(                                              \
        naxd_tokens, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);  \
    matmul2d<descriptor, execution_simdgroup> op;                                                 \
    auto ct_a = op.template get_left_input_cooperative_tensor<half, half, float>();               \
    auto ct_b = op.template get_right_input_cooperative_tensor<half, half, float>();              \
    auto ct_c = op.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>(); \
    NAXD_FRAGMENTS                                                                                \
    uint a_row[naxd_ri];                                                                          \
    _Pragma("unroll") for (uint ri = 0; ri < naxd_ri; ++ri) {                                     \
        a_row[ri] = token0 + min(fm + 8 * ri, tokens_here - 1);                                   \
    }                                                                                             \
    uint w_row[4];                                                                                \
    _Pragma("unroll") for (uint nn = 0; nn < 2; ++nn) {                                           \
        _Pragma("unroll") for (uint ri = 0; ri < 2; ++ri) {                                       \
            w_row[nn * 2 + ri] = min(n0 + nn * 16 + fm + 8 * ri, params.rows - 1);                \
        }                                                                                         \
    }
#define NAXD_PROLOGUE NAXD_PROLOGUE_TOKENS(16)

// Starts K group `kgroup` of this SIMD group: a zero accumulator.
#define NAXD_GROUP_START                                                                          \
    _Pragma("unroll") for (uint i = 0; i < 8 * naxd_ri; ++i) {                                    \
        ct_c[i] = 0.0f;                                                                           \
    }                                                                                             \
    NAXD_GROUP_EXCHANGE

// Four activations of a row as half: a half row as it lies, a float row each rounded to half on the load, the rounding
// `f32_to_f16` makes, so a product that reads the float row answers the bits of one that reads its half copy.
inline half4 naxd_half4(device const half *at) { return *(device const half4 *)at; }
inline half4 naxd_half4(device const float *at) { return half4(*(device const float4 *)at); }

// The lane's four activations of each token row `a_row[ri]` at k, into the A fragment's half `kh` of K (at 8 tokens,
// into `naxd_shared.left` where the hand layout puts them: K position 16 * kh + fn + j, row fm).
#define NAXD_LOAD_A(k, kh)                                                                        \
    if constexpr (naxd_ri == 1) {                                                                 \
        *(threadgroup half4 *)(&naxd_shared.left[kgroup][fm * 32 + 16 * (kh) + fn]) =             \
            naxd_half4(input + ulong(a_row[0]) * columns + (k) + fn);                             \
    } else {                                                                                      \
        _Pragma("unroll") for (uint ri = 0; ri < naxd_ri; ++ri) {                                 \
            half4 a = naxd_half4(input + ulong(a_row[ri]) * columns + (k) + fn);                  \
            const uint at = ((kh) * naxd_ri + ri) * 4;                                            \
            NAXD_A[at + 0] = a.x;                                                                 \
            NAXD_A[at + 1] = a.y;                                                                 \
            NAXD_A[at + 2] = a.z;                                                                 \
            NAXD_A[at + 3] = a.w;                                                                 \
        }                                                                                         \
    }

// Stores the token rows of this tile: the split's partials summed in group order.
#define NAXD_EPILOGUE                                                                             \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                              \
    for (uint index = thread_index; index < tokens_here * 32; index += simd_groups * 32) {        \
        const uint token = index / 32;                                                            \
        const uint column = index % 32;                                                           \
        float sum = 0.0f;                                                                         \
        _Pragma("unroll") for (uint split = 0; split < SPLIT; ++split) {                          \
            sum += partial[split][token][column];                                                 \
        }                                                                                         \
        if (n0 + column < params.rows) {                                                          \
            output[ulong(token0 + token) * params.rows + n0 + column] = sum;                      \
        }                                                                                         \
    }

template <uint SPLIT, bool STEPS = false, uint TOKENS = 16>
kernel void nax_decode_q4k_t(device const uchar *weights [[buffer(0)]],
                           device const half *input [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant GemmParams &params [[buffer(3)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE_TOKENS(TOKENS)
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        // the order by blocks (block b in group b % SPLIT) or, under STEPS, the step order (group g the steps
        // `q4k_order_step(g, 0)`, `(g, 1)` of every block, SPLIT being G = STEP_ORDER_GROUPS)
        for (uint b = STEPS ? 0 : kgroup; b < blocks_per_row; b += STEPS ? 1 : SPLIT) {
            device const uchar *block[4];
            float d[4];
            float dmin[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, Q4K_BLOCK_BYTES,
                                                  params.group_shift);
                d[t] = q4k_half(block[t]);
                dmin[t] = q4k_half(block[t] + 2);
            }
            // under STEPS the group's two steps are the nibbles of one run: the lane's 8 bytes of it are read once
            uint2 run[4];
            if (STEPS) {
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
                    run[t] = *(device const uint2 *)(block[t] + 16 + 32 * kgroup + fn * 2);
                }
            }
            #pragma unroll
            for (uint j = 0; j < (STEPS ? 8 / STEP_ORDER_GROUPS : 8); ++j) {
                const uint s = STEPS ? q4k_order_step(kgroup, j) : j;
                half scale_h[4];
                half least_h[4];
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
                    uchar2 sm = q4k_scale_min(block[t] + 4, s);
                    scale_h[t] = half(d[t] * float(sm.x));
                    // fma(q, scale, -least): the minimum enters negated.
                    least_h[t] = half(-(dmin[t] * float(sm.y)));
                }
                const uint group = s / 2;
                const uint shift = 4 * (s % 2);
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    // The lane's eight k of the sub-block are contiguous (2 * fn .. 2 * fn + 7): one
                    // 8-byte weight load serves both halves; the activations follow the same order.
                    NAXD_LOAD_A(b * 256 + s * 32 + kh * 4 + fn * 2 - fn, kh)
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            const uint t = nn * 2 + ri;
                            uint2 pair = STEPS ? run[t] : *(device const uint2 *)(block[t] + 16 + 32 * group + fn * 2);
                            uint word = kh == 0 ? pair.x : pair.y;
                            uint even = (word >> shift) & 0x000F000Fu;
                            uint odd = (word >> (shift + 8)) & 0x000F000Fu;
                            half2 q02 = as_type<half2>(even | 0x64006400u) - half2(1024.0h);
                            half2 q13 = as_type<half2>(odd | 0x64006400u) - half2(1024.0h);
                            half2 w02 = fma(q02, half2(scale_h[t]), half2(least_h[t]));
                            half2 w13 = fma(q13, half2(scale_h[t]), half2(least_h[t]));
                            const uint at = (2 * kh + nn) * 8 + ri * 4;
                            NAXD_B[at + 0] = w02.x;
                            NAXD_B[at + 1] = w13.x;
                            NAXD_B[at + 2] = w02.y;
                            NAXD_B[at + 3] = w13.y;
                        }
                    }
                }
                NAXD_RUN
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

template <uint SPLIT>
kernel void nax_decode_q5k_t(device const uchar *weights [[buffer(0)]],
                           device const half *input [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant GemmParams &params [[buffer(3)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        for (uint b = kgroup; b < blocks_per_row; b += SPLIT) {
            device const uchar *block[4];
            float d[4];
            float dmin[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, Q5K_BLOCK_BYTES,
                                                  params.group_shift);
                d[t] = q4k_half(block[t]);
                dmin[t] = q4k_half(block[t] + 2);
            }
            #pragma unroll
            for (uint s = 0; s < 8; ++s) {
                half scale_h[4];
                half least_h[4];
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
                    uchar2 sm = q4k_scale_min(block[t] + 4, s);
                    scale_h[t] = half(d[t] * float(sm.x));
                    // fma(q, scale, -least): the minimum enters negated.
                    least_h[t] = half(-(dmin[t] * float(sm.y)));
                }
                const uint group = s / 2;
                const uint shift = 4 * (s % 2);
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    // The lane's eight k of the sub-block are contiguous (2 * fn .. 2 * fn + 7): one
                    // 8-byte weight load serves both halves; the activations follow the same order.
                    NAXD_LOAD_A(b * 256 + s * 32 + kh * 4 + fn * 2 - fn, kh)
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            const uint t = nn * 2 + ri;
                            uint2 pair = *(device const uint2 *)(block[t] + 48 + 32 * group + fn * 2);
                            uint2 fifths = *(device const uint2 *)(block[t] + 16 + fn * 2);
                            uint word = kh == 0 ? pair.x : pair.y;
                            uint fifth = kh == 0 ? fifths.x : fifths.y;
                            // The fifth bit of each of the four bytes (bit s of the byte), moved to bit 4 of
                            // the nibble's half: 1024 + q stays exact for q up to 31.
                            uint even = ((word >> shift) & 0x000F000Fu) | (((fifth >> s) & 0x00010001u) << 4);
                            uint odd = ((word >> (shift + 8)) & 0x000F000Fu) | (((fifth >> (s + 8)) & 0x00010001u) << 4);
                            half2 q02 = as_type<half2>(even | 0x64006400u) - half2(1024.0h);
                            half2 q13 = as_type<half2>(odd | 0x64006400u) - half2(1024.0h);
                            half2 w02 = fma(q02, half2(scale_h[t]), half2(least_h[t]));
                            half2 w13 = fma(q13, half2(scale_h[t]), half2(least_h[t]));
                            const uint at = (2 * kh + nn) * 8 + ri * 4;
                            NAXD_B[at + 0] = w02.x;
                            NAXD_B[at + 1] = w13.x;
                            NAXD_B[at + 2] = w02.y;
                            NAXD_B[at + 3] = w13.y;
                        }
                    }
                }
                NAXD_RUN
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

template <uint SPLIT>
kernel void nax_decode_q8step_t(device const uchar *weights [[buffer(0)]],
                              device const half *input [[buffer(1)]],
                              device float *output [[buffer(2)]],
                              constant GemmParams &params [[buffer(3)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE
    // A step is 256 elements: eight half scales, then 256 values stored XOR 0x80. Eight 32-wide
    // sub-blocks, each with its own scale; a 16-wide chunk kh is half of one.
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        for (uint b = kgroup; b < blocks_per_row; b += SPLIT) {
            device const uchar *block[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, Q8_STEP_BYTES,
                                                  params.group_shift);
            }
            #pragma unroll
            for (uint s = 0; s < 8; ++s) {
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    NAXD_LOAD_A(b * 256 + s * 32 + kh * 4 + fn, kh)
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            const uint t = nn * 2 + ri;
                            const half scale_h = half(q4k_half(block[t] + 2 * s));
                            // Eight contiguous values a lane, one 8-byte load (see nax_decode_q4k).
                            uint2 pair = *(device const uint2 *)(block[t] + 16 + 32 * s + fn * 2);
                            uchar4 q = as_type<uchar4>(kh == 0 ? pair.x : pair.y);
                            const uint at = (2 * kh + nn) * 8 + ri * 4;
                            NAXD_B[at + 0] = half(int(q.x) - 128) * scale_h;
                            NAXD_B[at + 1] = half(int(q.y) - 128) * scale_h;
                            NAXD_B[at + 2] = half(int(q.z) - 128) * scale_h;
                            NAXD_B[at + 3] = half(int(q.w) - 128) * scale_h;
                        }
                    }
                }
                NAXD_RUN
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

// The file's `Q4_0` step (`MPP_FORMAT_Q40`): eight 18-byte blocks, a 32-wide sub-block `s` the block at `18 * s`. A
// lane's four values of a `kh` are elements `e0 .. e0 + 3` (`e0 = 2 * fn + 4 * kh`), the low nibbles of codes `e0 ..`
// below 16 and the high nibbles of codes `e0 - 16 ..` from 16; each is `half(q - 8) * d`, the prompt product's stage.
// `In` is the activations' type: half (`nax_decode_q40`, the copy `f32_to_f16` made) or float (`nax_decode_q40_f32`,
// rounded on the load by `naxd_half4`, so no conversion runs before the product; the same bits).
template <uint SPLIT, typename In = half>
kernel void nax_decode_q40_t(device const uchar *weights [[buffer(0)]],
                             device const In *input [[buffer(1)]],
                             device float *output [[buffer(2)]],
                             constant GemmParams &params [[buffer(3)]],
                             uint2 tile [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        for (uint b = kgroup; b < blocks_per_row; b += SPLIT) {
            device const uchar *block[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, Q40_STEP_BYTES,
                                                  params.group_shift);
            }
            #pragma unroll
            for (uint s = 0; s < 8; ++s) {
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    NAXD_LOAD_A(b * 256 + s * 32 + kh * 4 + fn, kh)
                    const uint e0 = 2 * fn + 4 * kh;
                    const uint nibble = e0 >= 16 ? 4 : 0;
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            const uint t = nn * 2 + ri;
                            device const uchar *sub = block[t] + 18 * s;
                            const half d = as_type<half>(*(device const ushort *)sub);
                            device const ushort *codes = (device const ushort *)(sub + 2 + (e0 & 15));
                            // the four codes' nibbles under a half's exponent, two a half2: `0x6400 | n` is the
                            // half 1024 + n, less 1032 the exact n - 8, times d the same rounding as
                            // `half(int(n) - 8) * d`
                            const uint word = (uint(codes[0]) | (uint(codes[1]) << 16)) >> nibble;
                            const half2 even = (as_type<half2>((word & 0x000F000Fu) | 0x64006400u) - half2(1032.0h)) * d;
                            const half2 odd =
                                (as_type<half2>(((word >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1032.0h)) * d;
                            const uint at = (2 * kh + nn) * 8 + ri * 4;
                            NAXD_B[at + 0] = even.x;
                            NAXD_B[at + 1] = odd.x;
                            NAXD_B[at + 2] = even.y;
                            NAXD_B[at + 3] = odd.y;
                        }
                    }
                }
                NAXD_RUN
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

// Row-major half-precision weights (`MPP_FORMAT_F16`): a lane's four values of a `kh` read as one `half4`.
template <uint SPLIT>
kernel void nax_decode_f16_t(device const uchar *weights [[buffer(0)]],
                             device const half *input [[buffer(1)]],
                             device float *output [[buffer(2)]],
                             constant GemmParams &params [[buffer(3)]],
                             uint2 tile [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        for (uint b = kgroup; b < blocks_per_row; b += SPLIT) {
            device const uchar *block[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, F16_STEP_BYTES,
                                                  params.group_shift);
            }
            #pragma unroll
            for (uint s = 0; s < 8; ++s) {
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    NAXD_LOAD_A(b * 256 + s * 32 + kh * 4 + fn, kh)
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            const uint t = nn * 2 + ri;
                            const half4 w = *(device const half4 *)(block[t] + 2 * (s * 32 + 2 * fn + 4 * kh));
                            const uint at = (2 * kh + nn) * 8 + ri * 4;
                            NAXD_B[at + 0] = w.x;
                            NAXD_B[at + 1] = w.y;
                            NAXD_B[at + 2] = w.z;
                            NAXD_B[at + 3] = w.w;
                        }
                    }
                }
                NAXD_RUN
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

// The resident BF16, MXFP4 and NVFP4 steps: a lane's eight contiguous values of each 32-wide
// sub-block (`2 * fn` into it, `4 * kh` for the second four), formed by `fp_step_weight`.
template <uint Format, uint SPLIT>
kernel void nax_decode_fp_t(device const uchar *weights [[buffer(0)]],
                            device const half *input [[buffer(1)]],
                            device float *output [[buffer(2)]],
                            constant GemmParams &params [[buffer(3)]],
                            uint2 tile [[threadgroup_position_in_grid]],
                            uint thread_index [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        for (uint b = kgroup; b < blocks_per_row; b += SPLIT) {
            device const uchar *block[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, FP_STEP_BYTES[Format],
                                                  params.group_shift);
            }
            #pragma unroll
            for (uint s = 0; s < 8; ++s) {
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    NAXD_LOAD_A(b * 256 + s * 32 + kh * 4 + fn, kh)
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            const uint t = nn * 2 + ri;
                            const uint at = (2 * kh + nn) * 8 + ri * 4;
                            #pragma unroll
                            for (uint j = 0; j < 4; ++j) {
                                NAXD_B[at + j] = half(
                                    fp_step_weight<Format>(block[t], s * 32 + 2 * fn + 4 * kh + j));
                            }
                        }
                    }
                }
                NAXD_RUN
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

// **The MXFP4 and NVFP4 decode product**, the weights of a lane read as words. In a resident step
// (136 or 144 bytes: 8 E8M0 scales or 16 E4M3 scales, then 128 code bytes) the code byte
// `step_codes + 64 * h + 4 * g + j` holds element `16 * g + 8 * h + j` in its low nibble and element
// `16 * g + 8 * h + 4 + j` in its high one, so the four contiguous values a lane needs for one
// `kh` are one nibble of the four bytes of a single 32-bit word, and both `kh` of a sub-block share
// the word. A 4-bit code `n` is formed as a half by placing its three magnitude bits under the
// half's exponent (`(n & 7) << 9` is the half `magnitude * 2^-14`, exactly, subnormal step
// included) and its sign at bit 15; the scale carries the `2^14` back (`scale * 16384`, a float
// that never overflows), so the float product is exactly `code * scale` and the half it rounds to
// is the one `half(fp_step_weight)` gave.
template <uint Format, uint SPLIT>
kernel void nax_decode_fp4_t(device const uchar *weights [[buffer(0)]],
                             device const half *input [[buffer(1)]],
                             device float *output [[buffer(2)]],
                             constant GemmParams &params [[buffer(3)]],
                             uint2 tile [[threadgroup_position_in_grid]],
                             uint thread_index [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE
    constexpr uint codes_at = Format == FP_FORMAT_MXFP4 ? 8 : 16;
    // the 16-element group of this lane's values within a sub-block, and the half of it
    const uint group_in_sub = fn >> 3;
    const uint half_of_group = (fn >> 2) & 1;
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        for (uint b = kgroup; b < blocks_per_row; b += SPLIT) {
            device const uchar *block[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, FP_STEP_BYTES[Format],
                                                  params.group_shift);
            }
            #pragma unroll
            for (uint s = 0; s < 8; ++s) {
                const uint group = 2 * s + group_in_sub;
                uint word[4];
                half2 scale2[4];
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
                    word[t] = *(device const uint *)(block[t] + codes_at + 64 * half_of_group + 4 * group);
                    const float scale = Format == FP_FORMAT_MXFP4
                        ? as_type<float>(uint(block[t][s]) << 23)
                        : ue4m3_value(uint(block[t][group]));
                    scale2[t] = half2(half(scale));
                }
                #pragma unroll
                for (uint kh = 0; kh < 2; ++kh) {
                    NAXD_LOAD_A(b * 256 + s * 32 + kh * 4 + fn, kh)
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            const uint t = nn * 2 + ri;
                            const uint at = (2 * kh + nn) * 8 + ri * 4;
                            const uint nibbles = (word[t] >> (4 * kh)) & 0x0F0F0F0Fu;
                            // codes 0 and 2 of the word's four, then 1 and 3, as the halves' low and
                            // high lanes: the magnitude under the exponent (`2^-14` of the value), the
                            // sign at bit 15; `2^14` and the scale are two exact half products
                            const uint even = nibbles & 0x000F000Fu;
                            const uint odd = (nibbles >> 8) & 0x000F000Fu;
                            const uint bits_even = ((even & 0x00070007u) << 9) | ((even & 0x00080008u) << 12);
                            const uint bits_odd = ((odd & 0x00070007u) << 9) | ((odd & 0x00080008u) << 12);
                            const half2 w_even = (as_type<half2>(bits_even) * half2(16384.0h)) * scale2[t];
                            const half2 w_odd = (as_type<half2>(bits_odd) * half2(16384.0h)) * scale2[t];
                            NAXD_B[at + 0] = w_even.x;
                            NAXD_B[at + 1] = w_odd.x;
                            NAXD_B[at + 2] = w_even.y;
                            NAXD_B[at + 3] = w_odd.y;
                        }
                    }
                }
                NAXD_RUN
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

#define NAXD_FP_INSTANCE(name, format, split)                                                     \
    template [[host_name(name)]] kernel void nax_decode_fp_t<format, split>(                      \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],        \
        device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],            \
        uint2 tile [[threadgroup_position_in_grid]],                                              \
        uint thread_index [[thread_index_in_threadgroup]],                                        \
        uint lane [[thread_index_in_simdgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]]);
#define NAXD_FP4_INSTANCE(name, format, split)                                                    \
    template [[host_name(name)]] kernel void nax_decode_fp4_t<format, split>(                     \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],        \
        device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],            \
        uint2 tile [[threadgroup_position_in_grid]],                                              \
        uint thread_index [[thread_index_in_threadgroup]],                                        \
        uint lane [[thread_index_in_simdgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]]);

NAXD_FP_INSTANCE("nax_decode_bf16", FP_FORMAT_BF16, 4)
NAXD_FP_INSTANCE("nax_decode_bf16_s16", FP_FORMAT_BF16, 16)
NAXD_FP4_INSTANCE("nax_decode_mxfp4", FP_FORMAT_MXFP4, 4)
NAXD_FP4_INSTANCE("nax_decode_mxfp4_s8", FP_FORMAT_MXFP4, 8)
NAXD_FP4_INSTANCE("nax_decode_nvfp4", FP_FORMAT_NVFP4, 4)
NAXD_FP4_INSTANCE("nax_decode_nvfp4_s8", FP_FORMAT_NVFP4, 8)

template <uint SPLIT, bool STEPS = false, uint TOKENS = 16>
kernel void nax_decode_q6k_t(device const uchar *weights [[buffer(0)]],
                           device const half *input [[buffer(1)]],
                           device float *output [[buffer(2)]],
                           constant GemmParams &params [[buffer(3)]],
                           uint2 tile [[threadgroup_position_in_grid]],
                           uint thread_index [[thread_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    NAXD_PROLOGUE_TOKENS(TOKENS)
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        NAXD_GROUP_START
        // the order by blocks or, under STEPS, the step order (as `nax_decode_q4k_t`)
        for (uint b = STEPS ? 0 : kgroup; b < blocks_per_row; b += STEPS ? 1 : SPLIT) {
            device const uchar *block[4];
            float d[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                block[t] = weights + block_offset(w_row[t], b, blocks_per_row, Q6K_BLOCK_BYTES,
                                                  params.group_shift);
                d[t] = q4k_half(block[t] + 208);
            }
            // under STEPS the group's two steps are the nibbles of one `ql` run under one `qh` run: read once
            packed_ushort4 run_low[4];
            packed_ushort4 run_high[4];
            if (STEPS) {
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
                    run_low[t] = *(device const packed_ushort4 *)(
                        block[t] + 64 * (kgroup >> 1) + 32 * (kgroup & 1) + fn * 2);
                    run_high[t] = *(device const packed_ushort4 *)(block[t] + 128 + 32 * (kgroup >> 1) + fn * 2);
                }
            }
            // A block is 128 elements of two halves h, each four quarters q of 32; a 32-wide step is
            // one (h, q), its two 16-wide chunks kh = 0, 1.
            #pragma unroll
            for (uint j = 0; j < (STEPS ? 8 / STEP_ORDER_GROUPS : 8); ++j) {
                {
                    const uint s = STEPS ? q6k_order_step(kgroup, j) : j;
                    const uint h = s >> 2;
                    const uint q = s & 3;
                    const uint nibble_shift = q < 2 ? 0 : 4;
                    #pragma unroll
                    for (uint kh = 0; kh < 2; ++kh) {
                        NAXD_LOAD_A(b * 256 + h * 128 + q * 32 + kh * 4 + fn, kh)
                        #pragma unroll
                        for (uint nn = 0; nn < 2; ++nn) {
                            #pragma unroll
                            for (uint ri = 0; ri < 2; ++ri) {
                                const uint t = nn * 2 + ri;
                                // The block is 2-byte aligned only: four half-words a load, eight
                                // contiguous values a lane (see nax_decode_q4k).
                                const packed_ushort4 low_pair = STEPS ? run_low[t] : *(device const packed_ushort4 *)(
                                    block[t] + 64 * h + 32 * (q % 2) + fn * 2);
                                const packed_ushort4 high_pair = STEPS ? run_high[t] : *(device const packed_ushort4 *)(
                                    block[t] + 128 + 32 * h + fn * 2);
                                uint low = uint(low_pair[2 * kh]) | (uint(low_pair[2 * kh + 1]) << 16);
                                uint high = uint(high_pair[2 * kh]) | (uint(high_pair[2 * kh + 1]) << 16);
                                uint even = ((low >> nibble_shift) & 0x000F000Fu)
                                            | (((high >> (2 * q)) & 0x00030003u) << 4);
                                uint odd = ((low >> (nibble_shift + 8)) & 0x000F000Fu)
                                           | (((high >> (2 * q + 8)) & 0x00030003u) << 4);
                                // 1024 + quant is exact in half; minus 1056 is quant - 32.
                                half2 q02 = as_type<half2>(even | 0x64006400u) - half2(1056.0h);
                                half2 q13 = as_type<half2>(odd | 0x64006400u) - half2(1056.0h);
                                const char scale = ((device const char *)(block[t] + 192))[8 * h + 2 * q + ((fn * 2 + kh * 4) >> 4)];
                                const half scale_h = half(d[t] * float(scale));
                                half2 w02 = q02 * half2(scale_h);
                                half2 w13 = q13 * half2(scale_h);
                                const uint at = (2 * kh + nn) * 8 + ri * 4;
                                NAXD_B[at + 0] = w02.x;
                                NAXD_B[at + 1] = w13.x;
                                NAXD_B[at + 2] = w02.y;
                                NAXD_B[at + 3] = w13.y;
                            }
                        }
                    }
                    NAXD_RUN
                }
            }
        }
        NAXD_RESULT
    }
    NAXD_EPILOGUE
}

template [[host_name("nax_decode_q4k_steps")]] kernel void nax_decode_q4k_t<4, true>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q4k")]] kernel void nax_decode_q4k_t<4>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q4k_s8")]] kernel void nax_decode_q4k_t<8>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q5k")]] kernel void nax_decode_q5k_t<4>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q5k_s8")]] kernel void nax_decode_q5k_t<8>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q8step")]] kernel void nax_decode_q8step_t<4>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q8step_s16")]] kernel void nax_decode_q8step_t<16>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q40")]] kernel void nax_decode_q40_t<4>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q40_s16")]] kernel void nax_decode_q40_t<16>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q40_f32")]] kernel void nax_decode_q40_t<4, float>(device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q40_s16_f32")]] kernel void nax_decode_q40_t<16, float>(device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
// **A lone decode row's Q4_0 product** (the owner's exception of 2026-12-05, ADR-0050 amendment of 2026-12-05): the
// order of one row alone, `f32` throughout, the form of llama.cpp's `kernel_mul_mv_q4_0_f32`. A SIMD group answers
// `LONE_ROW_WEIGHT_ROWS` weight rows of the one token row; lane `l` takes half of every sixteenth 32-element block from
// block `l / 2` (codes `il .. il + 7` of it, `il = 8 (l % 2)`: elements `il .. il + 7` and `16 + il .. 23 + il`). For each
// of its blocks in increasing order, the lane sums its sixteen activations one after another (`sumy`), scales the odd
// and high-nibble ones by the exact powers 2^-8, 2^-4 and 2^-12 the masked codes carry, folds the sixteen products in one
// `fma` chain from +0.0 (`acc`), and adds `d * (acc - 8 sumy)` by `fma(d, fma(sumy, -8, acc), sum)`. The lanes' sums are
// added by the xor tree 16, 8, 4, 2, 1. Every bit is a function of the row, the weights and the library's safe math
// alone: `lone_row_product_oracle` is its definition on the host.
constant uint LONE_ROW_WEIGHT_ROWS = 4;
kernel void vec_decode_q40_lone_row(device const uchar *weights [[buffer(0)]],
                                    device const float *input [[buffer(1)]],
                                    device float *output [[buffer(2)]],
                                    constant GemmParams &params [[buffer(3)]],
                                    uint2 tile [[threadgroup_position_in_grid]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = (tile.x * 2 + simd_gid) * LONE_ROW_WEIGHT_ROWS;
    const uint columns = params.columns;
    const uint blocks = columns / 32;
    const uint steps = columns / 256;
    const uint il = (lane % 2) * 8;
    device const float *x = input + il;
    device const uchar *w_row[LONE_ROW_WEIGHT_ROWS];
    _Pragma("unroll") for (uint r = 0; r < LONE_ROW_WEIGHT_ROWS; ++r) {
        w_row[r] = weights + block_offset(min(row0 + r, params.rows - 1), 0, steps, Q40_STEP_BYTES, params.group_shift);
    }
    const ulong step_stride = block_offset(0, 1, steps, Q40_STEP_BYTES, params.group_shift);
    float sum[LONE_ROW_WEIGHT_ROWS];
    _Pragma("unroll") for (uint r = 0; r < LONE_ROW_WEIGHT_ROWS; ++r) {
        sum[r] = 0.0f;
    }
    for (uint block = lane / 2; block < blocks; block += 16) {
        device const float *y = x + block * 32;
        const float4 a0 = *(device const float4 *)(y);
        const float4 a1 = *(device const float4 *)(y + 4);
        const float4 b0 = *(device const float4 *)(y + 16);
        const float4 b1 = *(device const float4 *)(y + 20);
        const float sumy = (((((((((((((((a0.x + a0.y) + a0.z) + a0.w) + a1.x) + a1.y) + a1.z) + a1.w) + b0.x) + b0.y)
            + b0.z) + b0.w) + b1.x) + b1.y) + b1.z) + b1.w);
        const float yl[16] = {a0.x, a0.y * (1.0f / 256.0f), a0.z, a0.w * (1.0f / 256.0f),
                              a1.x, a1.y * (1.0f / 256.0f), a1.z, a1.w * (1.0f / 256.0f),
                              b0.x * (1.0f / 16.0f), b0.y * (1.0f / 4096.0f), b0.z * (1.0f / 16.0f), b0.w * (1.0f / 4096.0f),
                              b1.x * (1.0f / 16.0f), b1.y * (1.0f / 4096.0f), b1.z * (1.0f / 16.0f), b1.w * (1.0f / 4096.0f)};
        const ulong at = ulong(block / 8) * step_stride + 18 * (block % 8);
        _Pragma("unroll") for (uint r = 0; r < LONE_ROW_WEIGHT_ROWS; ++r) {
            device const uchar *sub = w_row[r] + at;
            const float d = float(as_type<half>(*(device const ushort *)sub));
            device const ushort *qs = (device const ushort *)(sub + 2 + il);
            float acc = 0.0f;
            _Pragma("unroll") for (uint i = 0; i < 4; ++i) {
                const uint q = qs[i];
                acc = fma(yl[2 * i], float(q & 0x000Fu), acc);
                acc = fma(yl[2 * i + 1], float(q & 0x0F00u), acc);
                acc = fma(yl[8 + 2 * i], float(q & 0x00F0u), acc);
                acc = fma(yl[8 + 2 * i + 1], float(q & 0xF000u), acc);
            }
            sum[r] = fma(d, fma(sumy, -8.0f, acc), sum[r]);
        }
    }
    _Pragma("unroll") for (uint r = 0; r < LONE_ROW_WEIGHT_ROWS; ++r) {
        float v = sum[r];
        v += simd_shuffle_xor(v, ushort(16));
        v += simd_shuffle_xor(v, ushort(8));
        v += simd_shuffle_xor(v, ushort(4));
        v += simd_shuffle_xor(v, ushort(2));
        v += simd_shuffle_xor(v, ushort(1));
        if (lane == 0 && row0 + r < params.rows) {
            output[row0 + r] = v;
        }
    }
}
// **A lone decode row's affine product** (the owner's word of 2026-12-07 through the coordinator, the exception of
// 2026-12-05 widened to the MLX affine step): the order of one row alone, `f32` throughout. A threadgroup answers 32,
// 16 or 8 rows of a 32-row group of the resident layout (`group_shift` 5), one, two or four lanes a weight row, so the
// lanes' steps lie back to back; a row's `params.split` partial sums (8, 16 or 32, the host's table by the plane's
// shape) take its 128-wide steps `b = p, p + split, ...` in increasing order. In a step,
// for each scale group in column order, the lane folds the group's activations against its codes in column order in one
// `fma` chain from +0.0 (`qx`) and adds the activations one after another from +0.0 (`xs`), then
// `acc = fma(scale, qx, fma(bias, xs, acc))`. The partial sums meet in their order. Every bit is a function of the
// row, the weights and the library's safe math alone: `lone_row_affine_oracle` is its definition on the host.
constant uint LONE_AFFINE_SPLIT = 8;

// A step's codes (`16 * BITS` bytes) as words, read in 8-byte loads (a step's codes start on 8 bytes at every group),
// and the BITS bytes of chunk `stored` taken out of them with constant shifts once the loops are unrolled.
template <uint BITS>
inline ulong lone_affine_chunk(thread const uint *w, uint stored) {
    const uint at = stored * BITS;
    const uint word = at / 4;
    const uint shift = (at % 4) * 8;
    const ulong low = ulong(w[word]) | (ulong(w[word + 1]) << 32);
    ulong packed = shift == 0 ? low : (low >> shift) | (ulong(w[word + 2]) << (64 - shift));
    return BITS == 8 ? packed : packed & ((1ul << (8 * BITS)) - 1ul);
}

template <uint BITS, uint GROUP>
kernel void vec_decode_affine_lone_row_t(device const uchar *weights [[buffer(0)]],
                                         device const float *input [[buffer(1)]],
                                         device float *output [[buffer(2)]],
                                         constant AffineGemmParams &params [[buffer(3)]],
                                         uint2 tile [[threadgroup_position_in_grid]],
                                         uint lane [[thread_index_in_simdgroup]],
                                         uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[4 * LONE_AFFINE_SPLIT][32];
    constexpr uint GROUPS = 128 / GROUP;
    constexpr uint CHUNKS = GROUP / 8;
    constexpr uint WORDS = 4 * BITS;
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    // `params.split` partial sums (8, 16 or 32): a row's lanes, `split / LONE_AFFINE_SPLIT` of them, take the partial
    // sums `simd_gid * lanes + 0, 1, ...`, so a threadgroup answers `32 / lanes` rows of a 32-row group
    const uint lanes = params.split / LONE_AFFINE_SPLIT;
    const uint answered = 32 / lanes;
    const uint local = lane % answered;
    const uint row = tile.x * answered + local;
    const uint sum_index = simd_gid * lanes + lane / answered;
    const uint steps = params.columns / 128;
    float acc = 0.0f;
    for (uint b = sum_index; b < steps; b += params.split) {
        device const uchar *step = weights + block_offset(row, b, steps, step_bytes, 5);
        device const uint2 *codes = (device const uint2 *)(step + header_bytes);
        uint w[WORDS + 2];
        _Pragma("unroll") for (uint i = 0; i < WORDS / 2; ++i) {
            const uint2 pair = codes[i];
            w[2 * i] = pair.x;
            w[2 * i + 1] = pair.y;
        }
        w[WORDS] = 0;
        w[WORDS + 1] = 0;
        device const float4 *x = (device const float4 *)(input + b * 128);
        _Pragma("unroll") for (uint g = 0; g < GROUPS; ++g) {
            float qx = 0.0f;
            float xs = 0.0f;
            _Pragma("unroll") for (uint k = 0; k < CHUNKS; ++k) {
                const uint c = g * CHUNKS + k;
                const ulong packed = lone_affine_chunk<BITS>(w, (c % 2) * 8 + c / 2);
                const float4 x0 = x[2 * c];
                const float4 x1 = x[2 * c + 1];
                const float xv[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
                _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
                    qx = fma(xv[j], float(affine_code<BITS>(packed, j)), qx);
                    xs += xv[j];
                }
            }
            const float2 pair = affine_pair(step, g, header);
            acc = fma(pair.x, qx, fma(pair.y, xs, acc));
        }
    }
    partial[sum_index][local] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_gid == 0 && lane < answered && row < params.rows) {
        float total = partial[0][lane];
        for (uint g = 1; g < params.split; ++g) {
            total += partial[g][lane];
        }
        output[row] = total;
    }
}

#define LONE_AFFINE_INSTANCE(bits, group)                                                          \
    template [[host_name("vec_decode_affine_lone_row_b" #bits "_g" #group)]] kernel void          \
    vec_decode_affine_lone_row_t<bits, group>(                                                     \
        device const uchar *weights [[buffer(0)]], device const float *input [[buffer(1)]],        \
        device float *output [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],       \
        uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],      \
        uint simd_gid [[simdgroup_index_in_threadgroup]]);
#define LONE_AFFINE_WIDTH(bits)                                                                    \
    LONE_AFFINE_INSTANCE(bits, 32)                                                                 \
    LONE_AFFINE_INSTANCE(bits, 64)                                                                 \
    LONE_AFFINE_INSTANCE(bits, 128)
LONE_AFFINE_WIDTH(2)
LONE_AFFINE_WIDTH(3)
LONE_AFFINE_WIDTH(4)
LONE_AFFINE_WIDTH(5)
LONE_AFFINE_WIDTH(6)
LONE_AFFINE_WIDTH(8)
template [[host_name("nax_decode_f16")]] kernel void nax_decode_f16_t<4>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_f16_s16")]] kernel void nax_decode_f16_t<16>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
// The resident affine step (MLX 2-8 bit): the decode tile of the prompt product's order (`nax_affine_gemm_t`). K is
// cut in 128-wide steps, step b belongs to K group b % SPLIT (`product_split`, the prompt product's `params.split`), a
// group walks its steps in order, each step four runs of 32 k, a run two 16 x 32 x 16 operations (`naxa_mma`; k 0-15,
// then 16-31) into one accumulator from +0.0, and the groups' sums meet in group order from +0.0, so a row's bits do
// not depend on which of the two ran it. A tile is 16 tokens by 32 weight rows; SPLIT SIMD groups, one a K group. On
// the hand layout a lane's four codes of an operation are four of one 8-code chunk (`fn % 8` into chunk
// `(k + fn) / 8`); the weight is the one the prompt product stages, `affine_weight`.
template <uint SPLIT, uint BITS>
kernel void nax_decode_affine_t(device const uchar *weights [[buffer(0)]],
                              device const half *input [[buffer(1)]],
                              device float *output [[buffer(2)]],
                              constant AffineGemmParams &params [[buffer(3)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint thread_index [[thread_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]],
                              uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    const uint simd_groups = SPLIT;
    threadgroup NaxdShared<SPLIT, 16> naxd_shared;
    threadgroup float(&partial)[SPLIT][16][32] = naxd_shared.partial;
    const uint n0 = tile.x * 32;
    const uint token0 = tile.y * 16;
    const uint tokens_here = min(16u, params.tokens - token0);
    const uint columns = params.columns;
    const uint shift = ctz(params.group);
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(params.group, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    const uint steps_per_row = columns / 128;
#if MATRIX_HAND_LAYOUT
    const uint fm = (lane >> 2 & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2 & 2) | (lane & 1)) * 4;
    uint a_row[2];
    uint w_row[4];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        a_row[ri] = token0 + min(fm + 8 * ri, tokens_here - 1);
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            w_row[nn * 2 + ri] = min(n0 + nn * 16 + fm + 8 * ri, params.rows - 1);
        }
    }
#else
    const NaxaMap map = naxa_map();
#endif
    for (uint kgroup = simd_gid; kgroup < SPLIT; kgroup += simd_groups) {
        float c0[8];
        float c1[8];
        #pragma unroll
        for (uint e = 0; e < 8; ++e) {
            c0[e] = 0.0f;
            c1[e] = 0.0f;
        }
        for (uint b = kgroup; b < steps_per_row; b += SPLIT) {
#if MATRIX_HAND_LAYOUT
            device const uchar *step[4];
            #pragma unroll
            for (uint t = 0; t < 4; ++t) {
                step[t] = weights + block_offset(w_row[t], b, steps_per_row, step_bytes, params.group_shift);
            }
#endif
            #pragma unroll
            for (uint s = 0; s < 4; ++s) {
#if MATRIX_HAND_LAYOUT
                // the lane's two chunks of this run (one an operation), and their scale and bias, for each of its four
                // weight rows: a scale group is at least 32 wide, so one run lies in one
                ulong packed[2][4];
                half scale[4];
                half bias[4];
                #pragma unroll
                for (uint t = 0; t < 4; ++t) {
                    const float2 pair = affine_pair(step[t], (s * 32) >> shift, header);
                    scale[t] = half(pair.x);
                    bias[t] = half(pair.y);
                    #pragma unroll
                    for (uint u = 0; u < 2; ++u) {
                        const uint chunk = s * 4 + 2 * u + fn / 8;
                        packed[u][t] = affine_chunk<BITS>(step[t] + header_bytes + ((chunk % 2) * 8 + chunk / 2) * BITS);
                    }
                }
#endif
                #pragma unroll
                for (uint u = 0; u < 2; ++u) {
                    const uint k0 = s * 32 + 16 * u;
                    half a[8];
                    half b0[8];
                    half b1[8];
#if MATRIX_HAND_LAYOUT
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        const half4 x = *(device const half4 *)(input + ulong(a_row[ri]) * columns + b * 128 + k0 + fn);
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            a[4 * ri + j] = x[j];
                        }
                    }
                    #pragma unroll
                    for (uint t = 0; t < 4; ++t) {
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            const half w = affine_weight(affine_code<BITS>(packed[u][t], fn % 8 + j), scale[t], bias[t]);
                            if (t < 2) {
                                b0[4 * t + j] = w;
                            } else {
                                b1[4 * (t - 2) + j] = w;
                            }
                        }
                    }
#else
                    #pragma unroll
                    for (uint e = 0; e < 8; ++e) {
                        const uint token = token0 + min(uint(map.a_row[e]), tokens_here - 1);
                        a[e] = map.a_valid[e] ? input[ulong(token) * columns + b * 128 + k0 + map.a_k[e]] : 0.0h;
                    }
                    #pragma unroll
                    for (uint e = 0; e < 16; ++e) {
                        half w = 0.0h;
                        if (map.b_valid[e]) {
                            const uint row = min(n0 + map.b_row[e], params.rows - 1);
                            device const uchar *step =
                                weights + block_offset(row, b, steps_per_row, step_bytes, params.group_shift);
                            const uint k = k0 + map.b_k[e];
                            const uint chunk = k / 8;
                            const ulong packed =
                                affine_chunk<BITS>(step + header_bytes + ((chunk % 2) * 8 + chunk / 2) * BITS);
                            const float2 pair = affine_pair(step, k >> shift, header);
                            w = affine_weight(affine_code<BITS>(packed, k % 8), half(pair.x), half(pair.y));
                        }
                        if (e < 8) {
                            b0[e] = w;
                        } else {
                            b1[e - 8] = w;
                        }
                    }
#endif
                    naxa_mma(c0, c1, a, b0, b1);
                }
            }
        }
#if MATRIX_HAND_LAYOUT
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                partial[kgroup][fm + 8 * ri][fn + j] = c0[4 * ri + j];
                partial[kgroup][fm + 8 * ri][16 + fn + j] = c1[4 * ri + j];
            }
        }
#else
        #pragma unroll
        for (uint e = 0; e < 16; ++e) {
            if (map.c_valid[e]) {
                partial[kgroup][map.c_row[e]][map.c_col[e]] = e < 8 ? c0[e] : c1[e - 8];
            }
        }
#endif
    }
    NAXD_EPILOGUE
}

#define NAXD_AFFINE_INSTANCE(name, split, bits)                                                    \
    template [[host_name(name)]] kernel void nax_decode_affine_t<split, bits>(                     \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],         \
        device float *output [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],       \
        uint2 tile [[threadgroup_position_in_grid]],                                               \
        uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],\
        uint simd_gid [[simdgroup_index_in_threadgroup]]);
#define NAXD_AFFINE_WIDTH(bits)                                                                    \
    NAXD_AFFINE_INSTANCE("nax_decode_affine_b" #bits, 4, bits)                                     \
    NAXD_AFFINE_INSTANCE("nax_decode_affine_s8_b" #bits, 8, bits)
NAXD_AFFINE_WIDTH(2)
NAXD_AFFINE_WIDTH(3)
NAXD_AFFINE_WIDTH(4)
NAXD_AFFINE_WIDTH(5)
NAXD_AFFINE_WIDTH(6)
NAXD_AFFINE_WIDTH(8)

#if MATRIX_SHORT_TILE
// One 16 x 16 x 32 operation on the hand layout (`short_tile_probe`): with `fm` and `fn` of the lane, `a[8 u + 4 ri + j]`
// token row `fm + 8 ri` and `b[8 u + 4 ri + j]` weight row `fm + 8 ri` at k `16 u + fn + j`, `c[4 ri + j]` token row
// `fm + 8 ri` at weight row `fn + j`.
inline void naxa_mma_short(thread float (&c)[8], thread const half (&a)[16], thread const half (&b)[16]) {
    constexpr auto descriptor = matmul2d_descriptor(
        16, 16, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    #pragma unroll
    for (uint i = 0; i < 16; ++i) {
        ct_a[i] = a[i];
        ct_b[i] = b[i];
    }
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        ct_c[i] = c[i];
    }
    op.run(ct_a, ct_b, ct_c);
    #pragma unroll
    for (uint i = 0; i < 8; ++i) {
        c[i] = ct_c[i];
    }
}

// **A K group's sums over a tile of 16 weight rows** from `n0` by the 16 tokens from `token0`: the order of
// `nax_decode_affine_t` (step b in group b % SPLIT, a group's steps in order, k ascending). One 32-wide operation adds as
// two 16-wide ones in order (`wide_steps_of`), and an operation's 16 weight rows as half of 32 (`short_tile_of`), so
// `sums[4 ri + j]`, token `fm + 8 ri` at weight row `fn + j`, holds the 32-row tile's bits.
template <uint SPLIT, uint BITS>
inline void naxd_short_walk(thread float (&sums)[8], device const uchar *weights, device const half *input,
                            constant AffineGemmParams &params, uint n0, uint token0, uint tokens_here, uint kgroup,
                            uint fm, uint fn) {
    const uint columns = params.columns;
    const uint shift = ctz(params.group);
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(params.group, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    const uint steps_per_row = columns / 128;
    const ulong stride = ulong(step_bytes) << params.group_shift;
    device const half *activation[2];
    device const uchar *first_step[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        activation[ri] = input + ulong(token0 + min(fm + 8 * ri, tokens_here - 1)) * columns + fn;
        first_step[ri] = weights + block_offset(min(n0 + fm + 8 * ri, params.rows - 1), 0, steps_per_row, step_bytes,
                                                params.group_shift);
    }
    #pragma unroll
    for (uint e = 0; e < 8; ++e) {
        sums[e] = 0.0f;
    }
    for (uint b = kgroup; b < steps_per_row; b += SPLIT) {
        #pragma unroll
        for (uint s = 0; s < 4; ++s) {
            half a[16];
            half w[16];
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                device const uchar *step = first_step[ri] + b * stride;
                const float2 pair = affine_pair(step, (s * 32) >> shift, header);
                const half scale = half(pair.x);
                const half bias = half(pair.y);
                #pragma unroll
                for (uint u = 0; u < 2; ++u) {
                    const uint chunk = s * 4 + 2 * u + fn / 8;
                    const ulong packed = affine_chunk<BITS>(step + header_bytes + ((chunk % 2) * 8 + chunk / 2) * BITS);
                    const half4 x = *(device const half4 *)(activation[ri] + b * 128 + s * 32 + 16 * u);
                    #pragma unroll
                    for (uint j = 0; j < 4; ++j) {
                        a[8 * u + 4 * ri + j] = x[j];
                        w[8 * u + 4 * ri + j] = affine_weight(affine_code<BITS>(packed, fn % 8 + j), scale, bias);
                    }
                }
            }
            naxa_mma_short(sums, a, w);
        }
    }
}

// A lane's place on the hand layout, and its K group's sums over the tile of weight rows from N0 into PARTIAL.
#define NAXD_SHORT_PARTIAL(SPLIT, N0, KGROUP, PARTIAL)                                             \
    const uint token0 = tile.y * 16;                                                               \
    const uint tokens_here = min(16u, params.tokens - token0);                                     \
    const uint fm = (lane >> 2 & 4) | ((lane >> 1) & 3);                                           \
    const uint fn = ((lane >> 2 & 2) | (lane & 1)) * 4;                                            \
    float sums[8];                                                                                 \
    naxd_short_walk<SPLIT, BITS>(sums, weights, input, params, N0, token0, tokens_here, KGROUP, fm, fn); \
    _Pragma("unroll") for (uint ri = 0; ri < 2; ++ri) {                                            \
        _Pragma("unroll") for (uint j = 0; j < 4; ++j) {                                           \
            PARTIAL[fm + 8 * ri][fn + j] = sums[4 * ri + j];                                       \
        }                                                                                          \
    }                                                                                              \
    threadgroup_barrier(mem_flags::mem_threadgroup);

// **The short affine decode tile**: the order of `nax_decode_affine_t` over tiles of 16 weight rows. A K group's chain is
// as long as in the 32-row tile and each of its operations half as wide, so a matrix of few rows, whose launch lasts as
// long as one chain, ends sooner; a matrix of many rows only pays the second threadgroup (`AFFINE_SHORT_TILES`,
// `kernels.rs`).
template <uint SPLIT, uint BITS>
kernel void nax_decode_affine_short_t(device const uchar *weights [[buffer(0)]],
                                      device const half *input [[buffer(1)]],
                                      device float *output [[buffer(2)]],
                                      constant AffineGemmParams &params [[buffer(3)]],
                                      uint2 tile [[threadgroup_position_in_grid]],
                                      uint thread_index [[thread_index_in_threadgroup]],
                                      uint lane [[thread_index_in_simdgroup]],
                                      uint kgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[SPLIT][16][16];
    const uint n0 = tile.x * 16;
    NAXD_SHORT_PARTIAL(SPLIT, n0, kgroup, partial[kgroup])
    for (uint index = thread_index; index < tokens_here * 16; index += SPLIT * 32) {
        const uint token = index / 16;
        const uint row = index % 16;
        float sum = 0.0f;
        #pragma unroll
        for (uint split = 0; split < SPLIT; ++split) {
            sum += partial[split][token][row];
        }
        if (n0 + row < params.rows) {
            output[ulong(token0 + token) * params.rows + n0 + row] = sum;
        }
    }
}

// **A few decode rows' read of the gated residual in two launches** (`stream.metal`'s read): each product over tiles of
// 16 weight rows with the launch behind it as its epilogue, so neither waits behind the other's barrier and the product's
// own rows are never written.
struct ShortReadParams {
    uint rank;
    uint injects;
    uint hidden;
    float branches;
};

// The `[down | inject]` product and `stream_mix_scalars_f16`: the activations as the `up` product's half operand, and
// the write scalars.
template <uint SPLIT, uint BITS>
kernel void nax_short_read_down_t(device const uchar *weights [[buffer(0)]],
                                  device const half *input [[buffer(1)]],
                                  device half *low [[buffer(2)]],
                                  device float *scalars [[buffer(3)]],
                                  constant AffineGemmParams &params [[buffer(4)]],
                                  constant ShortReadParams &read [[buffer(5)]],
                                  uint2 tile [[threadgroup_position_in_grid]],
                                  uint thread_index [[thread_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint kgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[SPLIT][16][16];
    const uint n0 = tile.x * 16;
    NAXD_SHORT_PARTIAL(SPLIT, n0, kgroup, partial[kgroup])
    for (uint index = thread_index; index < tokens_here * 16; index += SPLIT * 32) {
        #pragma clang fp contract(off)
        const ulong token = token0 + index / 16;
        const uint row = n0 + index % 16;
        float sum = 0.0f;
        #pragma unroll
        for (uint split = 0; split < SPLIT; ++split) {
            sum += partial[split][index / 16][index % 16];
        }
        if (row >= params.rows) {
            continue;
        }
        const float v = sum / read.branches;
        const float sigmoid = naxa_mix_sigmoid(v);
        if (row < read.rank) {
            const float activation = v * sigmoid;
            low[token * read.rank + row] = half(activation);
        } else {
            scalars[token * read.injects + (row - read.rank)] = 2.0f * sigmoid;
        }
    }
}

// The `up` product and `stream_mix_read_f16`: a threadgroup owns 16 hidden columns of every branch, eight SIMD groups the
// two K groups of the eight that hold a step (K of 256; the other six sums are +0.0, which adding leaves as they are) by
// the four branches. The block input and its half copy.
constant uint SHORT_READ_GROUPS = 2;
template <uint SPLIT, uint BITS>
kernel void nax_short_read_up_t(device const uchar *weights [[buffer(0)]],
                                device const half *input [[buffer(1)]],
                                device const float *normed [[buffer(2)]],
                                device float *mixed [[buffer(3)]],
                                device half *copy [[buffer(4)]],
                                constant AffineGemmParams &params [[buffer(5)]],
                                constant ShortReadParams &read [[buffer(6)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    threadgroup float partial[NAXA_MIX_BRANCHES][SHORT_READ_GROUPS][16][16];
    const uint kgroup = simd_gid % SHORT_READ_GROUPS;
    const uint branch = simd_gid / SHORT_READ_GROUPS;
    const uint column0 = tile.x * 16;
    NAXD_SHORT_PARTIAL(SPLIT, branch * read.hidden + column0, kgroup, partial[branch][kgroup])
    const float unread[NAXA_MIX_BRANCHES] = {};
    for (uint index = thread_index; index < tokens_here * 16; index += NAXA_MIX_BRANCHES * SHORT_READ_GROUPS * 32) {
        const ulong token = token0 + index / 16;
        const uint column = column0 + index % 16;
        float u[NAXA_MIX_BRANCHES];
        #pragma unroll
        for (uint b = 0; b < NAXA_MIX_BRANCHES; ++b) {
            u[b] = 0.0f;
            #pragma unroll
            for (uint g = 0; g < SHORT_READ_GROUPS; ++g) {
                u[b] += partial[b][g][index / 16][index % 16];
            }
        }
        const float value = naxa_mix_value<false>(u, normed + token * NAXA_MIX_BRANCHES * read.hidden + column, nullptr,
                                                  unread, int(read.hidden));
        mixed[token * read.hidden + column] = value;
        copy[token * read.hidden + column] = half(value);
    }
}

#define NAXD_AFFINE_SHORT_INSTANCE(bits)                                                           \
    template [[host_name("nax_decode_affine_short_b" #bits)]] kernel void                         \
    nax_decode_affine_short_t<8, bits>(                                                            \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],         \
        device float *output [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],       \
        uint2 tile [[threadgroup_position_in_grid]],                                               \
        uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],\
        uint kgroup [[simdgroup_index_in_threadgroup]]);                                           \
    template [[host_name("nax_short_read_down_b" #bits)]] kernel void                             \
    nax_short_read_down_t<8, bits>(                                                                \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],         \
        device half *low [[buffer(2)]], device float *scalars [[buffer(3)]],                       \
        constant AffineGemmParams &params [[buffer(4)]], constant ShortReadParams &read [[buffer(5)]], \
        uint2 tile [[threadgroup_position_in_grid]],                                               \
        uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],\
        uint kgroup [[simdgroup_index_in_threadgroup]]);                                           \
    template [[host_name("nax_short_read_up_b" #bits)]] kernel void                               \
    nax_short_read_up_t<8, bits>(                                                                  \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],         \
        device const float *normed [[buffer(2)]], device float *mixed [[buffer(3)]],               \
        device half *copy [[buffer(4)]], constant AffineGemmParams &params [[buffer(5)]],          \
        constant ShortReadParams &read [[buffer(6)]],                                              \
        uint2 tile [[threadgroup_position_in_grid]],                                               \
        uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],\
        uint simd_gid [[simdgroup_index_in_threadgroup]]);
NAXD_AFFINE_SHORT_INSTANCE(4)
NAXD_AFFINE_SHORT_INSTANCE(6)
NAXD_AFFINE_SHORT_INSTANCE(8)
#endif

// **The one-accumulator decode tile** (MLX 2-8 bit, a matrix whose `product_split` is one): the order of
// `nax_affine_gemm_t<.., true>`, one accumulator from +0.0 over every 16 x 32 x 16 operation in k order, the accumulator
// itself written. A tile is 16 tokens by 32 weight rows and a threadgroup of NAXO_SIMD_GROUPS SIMD groups: all its threads
// read and dequantise a 128-wide step of the 32 rows into threadgroup memory (two buffers; the next step's codes read
// into registers after this step's are stored, one barrier a step), and SIMD group 0 runs the operations over the
// staged step. A thread holds one row's half of a step's stored chunks: the even chunks (q 0) or the odd (q 1), 8 BITS
// bytes, each chunk's scale and bias its own group's. The weight is `affine_weight`, the prompt product's. A one-chain
// tile spreads its loads across SIMD groups instead of splitting K, and keeps up with the split tile only where K is
// long over few rows: the matrices of `AFFINE_ONE_ACCUMULATOR` (`kernels.rs`), whose doc holds the measured figures (on
// the M5 Max, Gemma 4 31B's 8-bit down 5376 x 21504 at 2 to 16 tokens 266.7-278.3 us against 292.3-308.0 for the split
// tile; sustained, alternated, diagnostic, 2026-12-09).
constant uint NAXO_SIMD_GROUPS = 2;
constant uint NAXO_LD = 128 + 8;
template <uint BITS, uint GROUP>
kernel void nax_decode_affine_one_t(device const uchar *weights [[buffer(0)]],
                                    device const half *input [[buffer(1)]],
                                    device float *output [[buffer(2)]],
                                    constant AffineGemmParams &params [[buffer(3)]],
                                    uint2 tile [[threadgroup_position_in_grid]],
                                    uint thread_index [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    constexpr uint CHUNKS = 16 / NAXO_SIMD_GROUPS;
    constexpr uint BYTES = CHUNKS * BITS;
    constexpr uint WORDS = BYTES / 4;
    constexpr uint PAIRS = 128 / GROUP;
    constexpr uint SHIFT = GROUP == 32 ? 5 : GROUP == 64 ? 6 : 7;
    threadgroup half staged[2 * 32 * NAXO_LD];
    const uint n0 = tile.x * 32;
    const uint token0 = tile.y * 16;
    const uint tokens_here = min(16u, params.tokens - token0);
    const uint columns = params.columns;
    const uint header = params.header;
    const uint header_bytes = affine_header_bytes(GROUP, header);
    const uint step_bytes = header_bytes + 16 * BITS;
    const uint steps = columns / 128;
    const uint own_row = thread_index % 32;
    const uint odd = thread_index / 32;
    const uint weight_row = min(n0 + own_row, params.rows - 1);
    uint code[WORDS];
    float2 pair[PAIRS];
    auto fetch = [&](uint b) {
        device const uchar *step = weights + block_offset(weight_row, b, steps, step_bytes, params.group_shift);
        _Pragma("clang loop unroll(full)")
        for (uint g = 0; g < PAIRS; ++g) {
            pair[g] = affine_pair(step, g, header);
        }
        device const uint *at = (device const uint *)(step + header_bytes + odd * BYTES);
        _Pragma("clang loop unroll(full)")
        for (uint w = 0; w < WORDS; ++w) {
            code[w] = at[w];
        }
    };
    auto store = [&](threadgroup half *buffer) {
        _Pragma("clang loop unroll(full)")
        for (uint m = 0; m < CHUNKS; ++m) {
            // stored chunk 8 odd + m is chunk 2 m + odd of the step, k 8 (2 m + odd) on
            const uint chunk = 2 * m + odd;
            const uint first = m * BITS;
            const ulong low = code[first / 4];
            const ulong high = first / 4 + 1 < WORDS ? ulong(code[first / 4 + 1]) : 0ul;
            const ulong packed = ((high << 32) | low) >> (8 * (first % 4));
            const float2 sb = pair[(8 * chunk) >> SHIFT];
            const half s = half(sb.x);
            const half b = half(sb.y);
            const half4 lo = half4(affine_weight(affine_code<BITS>(packed, 0), s, b),
                                   affine_weight(affine_code<BITS>(packed, 1), s, b),
                                   affine_weight(affine_code<BITS>(packed, 2), s, b),
                                   affine_weight(affine_code<BITS>(packed, 3), s, b));
            const half4 hi = half4(affine_weight(affine_code<BITS>(packed, 4), s, b),
                                   affine_weight(affine_code<BITS>(packed, 5), s, b),
                                   affine_weight(affine_code<BITS>(packed, 6), s, b),
                                   affine_weight(affine_code<BITS>(packed, 7), s, b));
            *(threadgroup uint4 *)(buffer + own_row * NAXO_LD + 8 * chunk) =
                uint4(as_type<uint2>(lo), as_type<uint2>(hi));
        }
    };
#if MATRIX_HAND_LAYOUT
    const uint fm = (lane >> 2 & 4) | ((lane >> 1) & 3);
    const uint fn = ((lane >> 2 & 2) | (lane & 1)) * 4;
    device const half *x0 = input + ulong(token0 + min(fm, tokens_here - 1)) * columns + fn;
    device const half *x1 = input + ulong(token0 + min(fm + 8, tokens_here - 1)) * columns + fn;
#else
    const NaxaMap map = naxa_map();
#endif
    float c0[8];
    float c1[8];
    _Pragma("clang loop unroll(full)")
    for (uint e = 0; e < 8; ++e) {
        c0[e] = 0.0f;
        c1[e] = 0.0f;
    }
    fetch(0);
    store(staged);
    fetch(min(1u, steps - 1));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint b = 0; b < steps; ++b) {
        if (simd_gid == 0) {
            threadgroup const half *tile_now = staged + (b & 1) * 32 * NAXO_LD;
            _Pragma("clang loop unroll(full)")
            for (uint s = 0; s < 8; ++s) {
                half a[8];
                half b0[8];
                half b1[8];
#if MATRIX_HAND_LAYOUT
                const half4 u = *(device const half4 *)(x0 + b * 128 + 16 * s);
                const half4 v = *(device const half4 *)(x1 + b * 128 + 16 * s);
                threadgroup const half *ws = tile_now + fm * NAXO_LD + fn + 16 * s;
                _Pragma("clang loop unroll(full)")
                for (uint j = 0; j < 4; ++j) {
                    a[j] = u[j];
                    a[4 + j] = v[j];
                }
                _Pragma("clang loop unroll(full)")
                for (uint r = 0; r < 2; ++r) {
                    const half4 w0 = *(threadgroup const half4 *)(ws + (8 * r) * NAXO_LD);
                    const half4 w1 = *(threadgroup const half4 *)(ws + (16 + 8 * r) * NAXO_LD);
                    _Pragma("clang loop unroll(full)")
                    for (uint j = 0; j < 4; ++j) {
                        b0[4 * r + j] = w0[j];
                        b1[4 * r + j] = w1[j];
                    }
                }
#else
                _Pragma("clang loop unroll(full)")
                for (uint e = 0; e < 8; ++e) {
                    const uint token = token0 + min(uint(map.a_row[e]), tokens_here - 1);
                    a[e] = map.a_valid[e] ? input[ulong(token) * columns + b * 128 + 16 * s + map.a_k[e]] : 0.0h;
                    b0[e] = map.b_valid[e] ? tile_now[map.b_row[e] * NAXO_LD + 16 * s + map.b_k[e]] : 0.0h;
                    b1[e] = map.b_valid[8 + e] ? tile_now[map.b_row[8 + e] * NAXO_LD + 16 * s + map.b_k[8 + e]]
                                               : 0.0h;
                }
#endif
                naxa_mma(c0, c1, a, b0, b1);
            }
        }
        if (b + 1 < steps) {
            store(staged + ((b + 1) & 1) * 32 * NAXO_LD);
            fetch(min(b + 2, steps - 1));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (simd_gid != 0) {
        return;
    }
#if MATRIX_HAND_LAYOUT
    _Pragma("clang loop unroll(full)")
    for (uint r = 0; r < 2; ++r) {
        const uint token = fm + 8 * r;
        if (token < tokens_here) {
            device float *y = output + ulong(token0 + token) * params.rows;
            _Pragma("clang loop unroll(full)")
            for (uint j = 0; j < 4; ++j) {
                if (n0 + fn + j < params.rows) {
                    y[n0 + fn + j] = c0[4 * r + j];
                }
                if (n0 + 16 + fn + j < params.rows) {
                    y[n0 + 16 + fn + j] = c1[4 * r + j];
                }
            }
        }
    }
#else
    _Pragma("clang loop unroll(full)")
    for (uint e = 0; e < 16; ++e) {
        const uint token = map.c_row[e];
        const uint column = n0 + map.c_col[e];
        if (map.c_valid[e] && token < tokens_here && column < params.rows) {
            output[ulong(token0 + token) * params.rows + column] = e < 8 ? c0[e] : c1[e - 8];
        }
    }
#endif
}

#define NAXO_INSTANCE(bits, group)                                                                  \
    template [[host_name("nax_decode_affine_one_b" #bits "_g" #group)]] kernel void                \
    nax_decode_affine_one_t<bits, group>(                                                          \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],         \
        device float *output [[buffer(2)]], constant AffineGemmParams &params [[buffer(3)]],       \
        uint2 tile [[threadgroup_position_in_grid]],                                               \
        uint thread_index [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],\
        uint simd_gid [[simdgroup_index_in_threadgroup]]);
NAXO_INSTANCE(4, 32)
NAXO_INSTANCE(4, 64)
NAXO_INSTANCE(4, 128)
NAXO_INSTANCE(8, 32)
NAXO_INSTANCE(8, 64)
NAXO_INSTANCE(8, 128)

template [[host_name("nax_decode_q6k_steps")]] kernel void nax_decode_q6k_t<4, true>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
#if MATRIX_NARROW_TILE
// The step order's decode tiles of 8 tokens (`MATRIX_NARROW_TILE`: compiled where two 8 x 32 x 32 ops give the 16-token
// op's bits and, on the hand layout, keep its elements where the hand-laid fragments put them, asked at open by
// `narrow_tile_of`).
template [[host_name("nax_decode_q4k_steps_t8")]] kernel void nax_decode_q4k_t<4, true, 8>(
    device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q6k_steps_t8")]] kernel void nax_decode_q6k_t<4, true, 8>(
    device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint simd_gid [[simdgroup_index_in_threadgroup]]);
#endif
template [[host_name("nax_decode_q6k")]] kernel void nax_decode_q6k_t<4>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);
template [[host_name("nax_decode_q6k_s8")]] kernel void nax_decode_q6k_t<8>(device const uchar *weights [[buffer(0)]],
    device const half *input [[buffer(1)]],
    device float *output [[buffer(2)]],
    constant GemmParams &params [[buffer(3)]],
    uint2 tile [[threadgroup_position_in_grid]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]]);

// The 6-bit scale and minimum of sub-block `j` from the block's first sixteen bytes as words
// (`q4k_scale_min` on bytes 4..15).
inline uint2 header_scale_min_words(uint4 head, uint j) {
    const uint w1 = head[1];
    const uint w2 = head[2];
    const uint w3 = head[3];
    if (j < 4) {
        return uint2((w1 >> (8 * j)) & 63, (w2 >> (8 * j)) & 63);
    }
    const uint jj = j - 4;
    const uint low = (w3 >> (8 * jj)) & 0xFFu;
    return uint2((low & 15) | (((w1 >> (8 * jj + 6)) & 3) << 4),
                 (low >> 4) | (((w2 >> (8 * jj + 6)) & 3) << 4));
}

// ---------------------------------------------------------------------------------------------
// **The few-row Q4_K and Q6_K products in the step order** (`STEP_ORDER_GROUPS`; devices whose matrix unit adds a
// step's products one after another, the M4 class). Group g of a row is one chain over its two steps of every block
// (`q4k_order_step`, `q6k_order_step`), blocks ascending, a step's positions `u` ascending (`k = matrix_k(u)`), each `acc = fma(w, a, acc)` with the
// unit's own operand (Q4_K `fma(q - 1024, scale_h, least_h)` in half, Q6_K `half(q - 32) * half(d * scale)`); the
// groups are added in group order from +0.0. That is the unit's own sum in the decode tile and the prompt product, so
// a row's bits are the same whichever serves it. Four lanes share a row (lane g owns group g), eight rows a SIMD
// group, `SG` SIMD groups a threadgroup: the lanes of a row read its block whole and a SIMD group eight adjacent blocks
// of the resident interleave (llama.cpp's `kernel_mul_mv_q4_K` reads a row by eight lanes too, but sums them by
// `simd_sum`, which no matrix unit follows). A lane decodes its weights once for the `R` token rows of a threadgroup,
// each token its own chain (`acc[t]`), and walks a step four positions at a time: positions `u = 4c .. 4c + 3` are
// `k = 4m .. 4m + 3`, m = c / 4 + 2 (c % 4) (`matrix_k`), the four code bytes of word m, bytes 0 and 2 decoded as one
// `half2` operation and bytes 1 and 3 as another (each lane holds four weights and a token's `half4`, not a step's 32
// weights and eight `half4`s; on the M4 2-4 rows 9-21 % faster than the whole-step form, 2026-11-15). At five and eight
// rows this form was no faster than the decode tile on Q4_K and slower on Q6_K, so wider steps run the tile
// (`kernels::VECTOR_STEP_ROWS_Q4K`, `_Q6K`).
// ---------------------------------------------------------------------------------------------
// The groups of a row added in group order from +0.0 (lane g of the row holds group g).
inline float step_order_total(float acc, uint lane) {
    float total = 0.0f;
    const uint first = lane & ~(STEP_ORDER_GROUPS - 1);
    _Pragma("unroll") for (uint g = 0; g < STEP_ORDER_GROUPS; ++g) {
        total += simd_shuffle(acc, ushort(first + g));
    }
    return total;
}

template <uint SG, uint R>
kernel void vec_decode_q4k_steps_t(device const uchar *weights [[buffer(0)]],
                                   device const half *input [[buffer(1)]],
                                   device float *output [[buffer(2)]],
                                   constant GemmParams &params [[buffer(3)]],
                                   uint2 tile [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    constexpr uint G = STEP_ORDER_GROUPS;
    constexpr uint STEPS = 8 / G;
    const uint g = lane & (G - 1);
    const uint row_here = (tile.x * SG + simd_gid) * (32 / G) + lane / G;
    const uint row = min(row_here, params.rows - 1);
    const uint columns = params.columns;
    const uint blocks_per_row = columns / 256;
    const uint token0 = tile.y * R;
    device const half4 *xs = (device const half4 *)input;
    uint row4[R];
    float acc[R];
    _Pragma("unroll") for (uint t = 0; t < R; ++t) {
        row4[t] = min(token0 + t, params.tokens - 1) * (columns / 4);
        acc[t] = 0.0f;
    }
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = weights + block_offset(row, b, blocks_per_row, Q4K_BLOCK_BYTES,
                                                           params.group_shift);
        const uint4 head = uint4(*(device const packed_uint4 *)block);
        const uint4 low = uint4(*(device const packed_uint4 *)(block + 16 + 32 * g));
        const uint4 high = uint4(*(device const packed_uint4 *)(block + 16 + 32 * g + 16));
        const float d = float(as_type<half>(ushort(head[0] & 0xFFFFu)));
        const float dmin = float(as_type<half>(ushort(head[0] >> 16)));
        const uint word[8] = {low[0], low[1], low[2], low[3], high[0], high[1], high[2], high[3]};
        _Pragma("unroll") for (uint j = 0; j < STEPS; ++j) {
            const uint s = q4k_order_step(g, j);
            const uint2 sm = header_scale_min_words(head, s);
            const half2 scale = half2(half(d * float(sm.x)));
            const half2 least = half2(half(-(dmin * float(sm.y))));
            const uint at = b * 64 + s * 8;
            _Pragma("unroll") for (uint c = 0; c < 8; ++c) {
                const uint m = (c >> 2) + 2 * (c & 3);
                const uint bits = word[m] >> (4 * j);
                const half2 even = fma(as_type<half2>(0x64006400u | (bits & 0x000F000Fu)) - half2(1024.0h), scale, least);
                const half2 odd =
                    fma(as_type<half2>(0x64006400u | ((bits >> 8) & 0x000F000Fu)) - half2(1024.0h), scale, least);
                _Pragma("unroll") for (uint t = 0; t < R; ++t) {
                    const half4 a = xs[row4[t] + at + m];
                    acc[t] = fma(float(even.x), float(a.x), acc[t]);
                    acc[t] = fma(float(odd.x), float(a.y), acc[t]);
                    acc[t] = fma(float(even.y), float(a.z), acc[t]);
                    acc[t] = fma(float(odd.y), float(a.w), acc[t]);
                }
            }
        }
    }
    _Pragma("unroll") for (uint t = 0; t < R; ++t) {
        const float total = step_order_total(acc[t], lane);
        if (g == 0 && row_here < params.rows && token0 + t < params.tokens) {
            output[ulong(token0 + t) * params.rows + row_here] = total;
        }
    }
}

template <uint SG, uint R>
kernel void vec_decode_q6k_steps_t(device const uchar *weights [[buffer(0)]],
                                   device const half *input [[buffer(1)]],
                                   device float *output [[buffer(2)]],
                                   constant GemmParams &params [[buffer(3)]],
                                   uint2 tile [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    constexpr uint G = STEP_ORDER_GROUPS;
    constexpr uint STEPS = 8 / G;
    const uint g = lane & (G - 1);
    const uint h = g >> 1;
    const uint row_here = (tile.x * SG + simd_gid) * (32 / G) + lane / G;
    const uint row = min(row_here, params.rows - 1);
    const uint columns = params.columns;
    const uint blocks_per_row = columns / 256;
    const uint token0 = tile.y * R;
    device const half4 *xs = (device const half4 *)input;
    uint row4[R];
    float acc[R];
    _Pragma("unroll") for (uint t = 0; t < R; ++t) {
        row4[t] = min(token0 + t, params.tokens - 1) * (columns / 4);
        acc[t] = 0.0f;
    }
    for (uint b = 0; b < blocks_per_row; ++b) {
        device const uchar *block = weights + block_offset(row, b, blocks_per_row, Q6K_BLOCK_BYTES,
                                                           params.group_shift);
        // the group's two steps are the low and high nibbles of one `ql` run (g % 2 of half g / 2) under the half's
        // `qh` run
        uint low[8];
        uint high[8];
        _Pragma("unroll") for (uint w = 0; w < 4; ++w) {
            const packed_ushort4 l4 = *(device const packed_ushort4 *)(block + 64 * h + 32 * (g & 1) + 8 * w);
            low[2 * w] = uint(l4[0]) | (uint(l4[1]) << 16);
            low[2 * w + 1] = uint(l4[2]) | (uint(l4[3]) << 16);
            const packed_ushort4 h4 = *(device const packed_ushort4 *)(block + 128 + 32 * h + 8 * w);
            high[2 * w] = uint(h4[0]) | (uint(h4[1]) << 16);
            high[2 * w + 1] = uint(h4[2]) | (uint(h4[3]) << 16);
        }
        const float d = float(*(device const half *)(block + 208));
        _Pragma("unroll") for (uint j = 0; j < STEPS; ++j) {
            const uint s = q6k_order_step(g, j);
            const uint q = s & 3;
            const char2 sc = as_type<char2>(*(device const ushort *)(block + 192 + 8 * h + 2 * q));
            const half2 scale[2] = {half2(half(d * float(sc[0]))), half2(half(d * float(sc[1])))};
            const uint at = b * 64 + s * 8;
            _Pragma("unroll") for (uint c = 0; c < 8; ++c) {
                const uint m = (c >> 2) + 2 * (c & 3);
                const uint lo = low[m] >> (4 * j);
                const uint hi = high[m] >> (2 * q);
                const half2 even = (as_type<half2>(0x64006400u | (lo & 0x000F000Fu) | ((hi & 0x00030003u) << 4))
                                    - half2(1056.0h))
                                   * scale[m >> 2];
                const half2 odd = (as_type<half2>(0x64006400u | ((lo >> 8) & 0x000F000Fu)
                                                  | (((hi >> 8) & 0x00030003u) << 4))
                                   - half2(1056.0h))
                                  * scale[m >> 2];
                _Pragma("unroll") for (uint t = 0; t < R; ++t) {
                    const half4 a = xs[row4[t] + at + m];
                    acc[t] = fma(float(even.x), float(a.x), acc[t]);
                    acc[t] = fma(float(odd.x), float(a.y), acc[t]);
                    acc[t] = fma(float(even.y), float(a.z), acc[t]);
                    acc[t] = fma(float(odd.y), float(a.w), acc[t]);
                }
            }
        }
    }
    _Pragma("unroll") for (uint t = 0; t < R; ++t) {
        const float total = step_order_total(acc[t], lane);
        if (g == 0 && row_here < params.rows && token0 + t < params.tokens) {
            output[ulong(token0 + t) * params.rows + row_here] = total;
        }
    }
}

#define VEC_STEPS_INSTANCE(kernel_name, name, sg, rows)                                              \
    template [[host_name(name)]] kernel void kernel_name<sg, rows>(                                \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],       \
        device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],           \
        uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],     \
        uint simd_gid [[simdgroup_index_in_threadgroup]]);
// Two SIMD groups; 1, 2 or 4 token rows a threadgroup for either format (8 rows were no faster than the tile for Q4_K
// and slower for Q6_K, measured on the M4, 2026-11-15).
VEC_STEPS_INSTANCE(vec_decode_q4k_steps_t, "vec_decode_q4k_steps", 2, 1)
VEC_STEPS_INSTANCE(vec_decode_q4k_steps_t, "vec_decode_q4k_steps_r2", 2, 2)
VEC_STEPS_INSTANCE(vec_decode_q4k_steps_t, "vec_decode_q4k_steps_r4", 2, 4)
VEC_STEPS_INSTANCE(vec_decode_q6k_steps_t, "vec_decode_q6k_steps", 2, 1)
VEC_STEPS_INSTANCE(vec_decode_q6k_steps_t, "vec_decode_q6k_steps_r2", 2, 2)
VEC_STEPS_INSTANCE(vec_decode_q6k_steps_t, "vec_decode_q6k_steps_r4", 2, 4)

// ---------------------------------------------------------------------------------------------
// **The matrix-vector Q4_K decode product** (`vec_mv_q4k_t`, a diagnostic: no engine dispatches it): a SIMD group owns
// R weight rows, its lanes cover a block of 256 by sixteen-byte chunks (eight lanes a block, four blocks at once), so a
// SIMD instruction reads 128 contiguous bytes of one row's quants. A lane forms, per block and row, the integer-weight
// dot with its 16 low-nibble and 16 high-nibble activations and their sums, applies the sub-block scale and minimum in
// float (`d * (sc_l * dot_l + sc_h * dot_h) - dmin * (mn_l * sum_l + mn_h * sum_h)`, each step one correctly rounded
// operation) and adds the block into the row's lane partial; the 32 lane partials meet in `simd_sum`. A row's value is
// a function of the row and its activations alone, whatever the batch (TOK token rows a threadgroup). NOT the matrix
// unit's order, so not the prompt product's bits. One row: 11-18 % under the tile on the 27B's shapes (46 % at 1,024
// rows); 4 rows 33-43 % over it, 8 and 16 rows 2-6 times over (the ALU cost grows with the rows, the tile's does not).
// ---------------------------------------------------------------------------------------------
template <uint R, uint SG, uint TOK>
kernel void vec_mv_q4k_t(device const uchar *weights [[buffer(0)]],
                         device const half *input [[buffer(1)]],
                         device float *output [[buffer(2)]],
                         constant GemmParams &params [[buffer(3)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simd_gid [[simdgroup_index_in_threadgroup]]) {
    const uint columns = params.columns;
    const uint blocks_per_row = columns / 256;
    const uint row0 = (group.x * SG + simd_gid) * R;
    const uint token0 = group.y * TOK;
    const uint tokens_here = min(TOK, params.tokens - token0);
    const uint chunk = lane & 7;
    const uint slot = lane >> 3;
    const uint quarter = chunk >> 1;
    const uint within = (chunk & 1) * 16;
    float acc[TOK][R];
    uint rows_at[R];
    _Pragma("unroll") for (uint r = 0; r < R; ++r) {
        rows_at[r] = min(row0 + r, params.rows - 1);
        _Pragma("unroll") for (uint t = 0; t < TOK; ++t) {
            acc[t][r] = 0.0f;
        }
    }
    for (uint b = slot; b < blocks_per_row; b += 4) {
        uint4 head[R];
        uint4 qs[R];
        _Pragma("unroll") for (uint r = 0; r < R; ++r) {
            device const uchar *block = weights + block_offset(rows_at[r], b, blocks_per_row,
                                                               Q4K_BLOCK_BYTES, params.group_shift);
            head[r] = uint4(*(device const packed_uint4 *)block);
            qs[r] = uint4(*(device const packed_uint4 *)(block + 16 + 16 * chunk));
        }
        _Pragma("unroll") for (uint t = 0; t < TOK; ++t) {
            // a token past the pass reads the last real one's activations and is not stored
            device const half4 *xs = (device const half4 *)(input
                + ulong(token0 + min(t, tokens_here - 1)) * columns + b * 256 + quarter * 64 + within);
            float4 xl[4];
            float4 xh[4];
            float sum_l = 0.0f;
            float sum_h = 0.0f;
            _Pragma("unroll") for (uint i = 0; i < 4; ++i) {
                xl[i] = float4(xs[i]);
                xh[i] = float4(xs[8 + i]);
                sum_l += (xl[i].x + xl[i].y) + (xl[i].z + xl[i].w);
                sum_h += (xh[i].x + xh[i].y) + (xh[i].z + xh[i].w);
            }
            _Pragma("unroll") for (uint r = 0; r < R; ++r) {
                const float d = float(as_type<half>(ushort(head[r][0] & 0xFFFFu)));
                const float dmin = float(as_type<half>(ushort(head[r][0] >> 16)));
                const uint2 sm_l = header_scale_min_words(head[r], 2 * quarter);
                const uint2 sm_h = header_scale_min_words(head[r], 2 * quarter + 1);
                float dot_l = 0.0f;
                float dot_h = 0.0f;
                _Pragma("unroll") for (uint w = 0; w < 4; ++w) {
                    const uint word = qs[r][w];
                    dot_l = fma(float(word & 0xFu), xl[w].x, dot_l);
                    dot_l = fma(float((word >> 8) & 0xFu), xl[w].y, dot_l);
                    dot_l = fma(float((word >> 16) & 0xFu), xl[w].z, dot_l);
                    dot_l = fma(float((word >> 24) & 0xFu), xl[w].w, dot_l);
                    dot_h = fma(float((word >> 4) & 0xFu), xh[w].x, dot_h);
                    dot_h = fma(float((word >> 12) & 0xFu), xh[w].y, dot_h);
                    dot_h = fma(float((word >> 20) & 0xFu), xh[w].z, dot_h);
                    dot_h = fma(float((word >> 28) & 0xFu), xh[w].w, dot_h);
                }
                // d * (sc_l * dot_l + sc_h * dot_h) - dmin * (mn_l * sum_l + mn_h * sum_h), each step one
                // correctly rounded operation, in this order, whatever TOK is
                const float scaled = fma(float(sm_h.x), dot_h, float(sm_l.x) * dot_l);
                const float shifted = fma(float(sm_h.y), sum_h, float(sm_l.y) * sum_l);
                acc[t][r] = fma(d, scaled, fma(-dmin, shifted, acc[t][r]));
            }
        }
    }
    _Pragma("unroll") for (uint t = 0; t < TOK; ++t) {
        _Pragma("unroll") for (uint r = 0; r < R; ++r) {
            const float total = simd_sum(acc[t][r]);
            if (lane == 0 && t < tokens_here && row0 + r < params.rows) {
                output[ulong(token0 + t) * params.rows + row0 + r] = total;
            }
        }
    }
}

#define VEC_MV_INSTANCE(name, r, sg, tok)                                                         \
    template [[host_name(name)]] kernel void vec_mv_q4k_t<r, sg, tok>(                            \
        device const uchar *weights [[buffer(0)]], device const half *input [[buffer(1)]],       \
        device float *output [[buffer(2)]], constant GemmParams &params [[buffer(3)]],           \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],   \
        uint simd_gid [[simdgroup_index_in_threadgroup]]);
VEC_MV_INSTANCE("vec_mv_q4k_t1", 1, 2, 1)
VEC_MV_INSTANCE("vec_mv_q4k_t2", 1, 2, 2)
VEC_MV_INSTANCE("vec_mv_q4k_t4", 1, 2, 4)
VEC_MV_INSTANCE("vec_mv_q4k_t8", 1, 2, 8)
VEC_MV_INSTANCE("vec_mv_q4k_t16", 1, 2, 16)

// ---------------------------------------------------------------------------------------------
// The W8A8 prompt product's NaN-keeping maxima.
// ---------------------------------------------------------------------------------------------

// The largest magnitude with a NaN kept: a NaN operand answers NaN (the library `max` returns the other
// operand), so a row holding one is not quantized as if it were finite. `peak` starts at zero, a lane
// owning no element feeds zero, and a NaN stays NaN through every later step.
static inline float nan_max(float a, float b) {
    return (isnan(a) || isnan(b)) ? as_type<float>(0x7fc00000u) : (a > b ? a : b);
}

static inline float nan_simd_max(float x) {
    const bool bad = simd_any(isnan(x));
    const float largest = simd_max(isnan(x) ? 0.0f : x);
    return bad ? as_type<float>(0x7fc00000u) : largest;
}

// ---------------------------------------------------------------------------------------------
// **The W8A8 prompt product over the weights' own blocks** (2026-12-07, llama.cpp's integer product on the matrix
// units): the activations quantised to int8 a 32-column block of a token at a time (`quantize_act_q8_blocks`, Q8_0's
// rule: the block's largest magnitude over 127, the scale kept as its half), the weights read as their own integer
// codes under their own block scales (`Q4_0` `q - 8` under `d`; `Q4_K` `q` under `d * sc` less `dmin * m`; `Q6_K`
// `q - 32` under `d * sc` a sixteen; MLX affine `q` under its group's scale plus its bias, an 8-bit code as `q - 128`),
// never re-rounded. Each K block's int8 product runs on the matrix units into int32 and is exact; the block's sums are
// scaled into the `f32` accumulator in K order by the token's and the row's block scales, and a biased format adds its
// bias times the token's block sum. A row's sums are its own and in one order whatever the pass or the batch.
// ---------------------------------------------------------------------------------------------

struct QuantActBlocksParams {
    uint tokens;
    uint columns;
};

// One SIMD group a 32-column block of one token; eight blocks a threadgroup.
kernel void quantize_act_q8_blocks(device const float *input [[buffer(0)]],
                                   device char *codes [[buffer(1)]],
                                   device float *scales [[buffer(2)]],
                                   device float *sums [[buffer(3)]],
                                   constant QuantActBlocksParams &params [[buffer(4)]],
                                   uint2 group [[threadgroup_position_in_grid]],
                                   uint lane [[thread_index_in_simdgroup]],
                                   uint simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint blocks = params.columns / 32;
    const uint block = group.x * 8 + simd_group;
    const uint token = group.y;
    if (block >= blocks || token >= params.tokens) {
        return;
    }
    const ulong at = ulong(token) * params.columns + block * 32 + lane;
    const float x = input[at];
    const float peak = nan_simd_max(abs(x));
    const float d = peak / 127.0f;
    const float inverse = d != 0.0f ? 1.0f / d : 0.0f;
    // a block with no number carries it in its scale, so every sum it meets is not a number
    const int code = isnan(peak) ? 0 : int(clamp(round(x * inverse), -127.0f, 127.0f));
    codes[at] = char(code);
    const float stored = isnan(peak) ? peak : float(half(d));
    const int total = simd_sum(code);
    if (lane == 0) {
        scales[ulong(token) * blocks + block] = stored;
        sums[ulong(token) * blocks + block] = stored * float(total);
    }
}

struct I8BlockGemmParams {
    uint tokens;
    uint rows;
    uint columns;
    uint shift;
    uint bits;
    uint group;
    // an affine step's `AFFINE_HEADER_*` (zero for every other format)
    uint header;
};

constant uint I8_BK = 128;
// a staged weight row's bytes: 128 codes and 16 of padding, so the rows a fragment reads fall in different banks
constant uint I8_BKP = 144;

template <uint BITS>
inline void affine_i8_codes(threadgroup char *destination, device const uchar *source, uint header_bytes,
                            uint within, int offset) {
    if (BITS == 4) {
        // a chunk is one word, code j its nibble j: the low nibbles are codes 0, 2, 4, 6, the high ones 1, 3, 5, 7
        _Pragma("unroll") for (uint c = 0; c < 4; ++c) {
            const uint chunk = within / 8 + c;
            const uint stored = (chunk % 2) * 8 + chunk / 2;
            const uchar4 bytes = *(device const uchar4 *)(source + header_bytes + stored * 4);
            const uchar4 low = bytes & uchar4(15);
            const uchar4 high = bytes >> 4;
            *(threadgroup uchar4 *)(destination + c * 8) = uchar4(low.x, high.x, low.y, high.y);
            *(threadgroup uchar4 *)(destination + c * 8 + 4) = uchar4(low.z, high.z, low.w, high.w);
        }
        return;
    }
    if (BITS == 8) {
        // a chunk is two words, code j its byte j: `q - 128` is the byte with its top bit flipped
        _Pragma("unroll") for (uint c = 0; c < 4; ++c) {
            const uint chunk = within / 8 + c;
            const uint stored = (chunk % 2) * 8 + chunk / 2;
            device const uint *words = (device const uint *)(source + header_bytes + stored * 8);
            *(threadgroup uint *)(destination + c * 8) = words[0] ^ 0x80808080u;
            *(threadgroup uint *)(destination + c * 8 + 4) = words[1] ^ 0x80808080u;
        }
        return;
    }
    _Pragma("unroll") for (uint c = 0; c < 4; ++c) {
        const uint chunk = within / 8 + c;
        const uint stored = (chunk % 2) * 8 + chunk / 2;
        const ulong packed = affine_chunk<BITS>(source + header_bytes + stored * BITS);
        _Pragma("unroll") for (uint j = 0; j < 8; ++j) {
            destination[c * 8 + j] = char(int(affine_code<BITS>(packed, j)) - offset);
        }
    }
}

// One item stages 32 columns of one weight row: its integer codes, its scale (two for `Q6_K`, a sixteen each) and
// its bias. `scales` and `biases` are laid out slot by slot, 64 rows a slot, so four consecutive rows are one read.
template <uint Format>
inline void i8_stage(threadgroup char *codes, threadgroup float *scales, threadgroup float *biases,
                     device const uchar *weights, uint first_row, uint k0, uint item,
                     constant I8BlockGemmParams &params) {
    constexpr uint SUBS = Format == MPP_FORMAT_Q6K ? 2 : 1;
    const uint r = item / (I8_BK / 32);
    const uint part = item % (I8_BK / 32);
    const uint row = first_row + r;
    threadgroup char *destination = codes + r * I8_BKP + part * 32;
    if (row >= params.rows) {
        for (uint c = 0; c < 32; ++c) {
            destination[c] = 0;
        }
        for (uint s = 0; s < SUBS; ++s) {
            scales[(part * SUBS + s) * 64 + r] = 0.0f;
        }
        biases[part * 64 + r] = 0.0f;
        return;
    }
    const uint k = k0 + part * 32;
    if (Format == MPP_FORMAT_AFFINE) {
        const uint header_bytes = affine_header_bytes(params.group, params.header);
        const uint step_bytes = header_bytes + 16 * params.bits;
        device const uchar *source =
            weights + block_offset(row, k / 128, params.columns / 128, step_bytes, params.shift);
        const uint within = k % 128;
        const float2 pair = affine_pair(source, within / params.group, params.header);
        const float scale = pair.x;
        const int offset = params.bits == 8 ? 128 : 0;
        switch (params.bits) {
        case 2: affine_i8_codes<2>(destination, source, header_bytes, within, offset); break;
        case 3: affine_i8_codes<3>(destination, source, header_bytes, within, offset); break;
        case 4: affine_i8_codes<4>(destination, source, header_bytes, within, offset); break;
        case 5: affine_i8_codes<5>(destination, source, header_bytes, within, offset); break;
        case 6: affine_i8_codes<6>(destination, source, header_bytes, within, offset); break;
        default: affine_i8_codes<8>(destination, source, header_bytes, within, offset); break;
        }
        scales[part * 64 + r] = scale;
        biases[part * 64 + r] = fma(scale, float(offset), pair.y);
        return;
    }
    const uint block = k / 256;
    const uint offset = k % 256;
    const uint blocks_per_row = params.columns / 256;
    if (Format == MPP_FORMAT_Q40) {
        device const uchar *source =
            weights + block_offset(row, block, blocks_per_row, Q40_STEP_BYTES, params.shift) + 18 * (offset / 32);
        const float d = float(as_type<half>(*(device const ushort *)source));
        device const ushort *pairs = (device const ushort *)(source + 2);
        // four codes a word: a nibble `n` becomes the byte `n - 8` by `((n | 0x80) - 8) ^ 0x80`, no borrow between bytes
        for (uint i = 0; i < 4; ++i) {
            const uint word = uint(pairs[2 * i]) | (uint(pairs[2 * i + 1]) << 16);
            const uint low = ((word & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u;
            const uint high = (((word >> 4) & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u;
            *(threadgroup uint *)(destination + 4 * i) = low ^ 0x80808080u;
            *(threadgroup uint *)(destination + 16 + 4 * i) = high ^ 0x80808080u;
        }
        scales[part * 64 + r] = d;
        biases[part * 64 + r] = 0.0f;
    } else if (Format == MPP_FORMAT_Q4K) {
        device const uchar *source =
            weights + block_offset(row, block, blocks_per_row, Q4K_BLOCK_BYTES, params.shift);
        const uint sub = offset / 32;
        const uchar2 scale_min = q4k_scale_min(source + 4, sub);
        const float d = q4k_half(source);
        const float dmin = q4k_half(source + 2);
        device const uchar *quants = source + 16 + 32 * (sub / 2);
        const uint shift = 4 * (sub % 2);
        for (uint i = 0; i < 32; ++i) {
            destination[i] = char((quants[i] >> shift) & 15u);
        }
        scales[part * 64 + r] = d * float(scale_min.x);
        biases[part * 64 + r] = -dmin * float(scale_min.y);
    } else {
        device const uchar *source =
            weights + block_offset(row, block, blocks_per_row, Q6K_BLOCK_BYTES, params.shift);
        const uint h = offset / 128;
        const uint quarter = (offset % 128) / 32;
        device const uchar *low = source + 64 * h + (quarter % 2) * 32;
        device const uchar *high = source + 128 + 32 * h;
        device const char *sixteens = (device const char *)(source + 192);
        const float d = q4k_half(source + 208);
        for (uint i = 0; i < 32; ++i) {
            const uint nibble = quarter < 2 ? (low[i] & 15u) : (low[i] >> 4);
            const uint top = ((high[i] >> (2 * quarter)) & 3u) << 4;
            destination[i] = char(int(nibble | top) - 32);
        }
        scales[(part * 2) * 64 + r] = d * float(sixteens[8 * h + 2 * quarter]);
        scales[(part * 2 + 1) * 64 + r] = d * float(sixteens[8 * h + 2 * quarter + 1]);
        biases[part * 64 + r] = 0.0f;
    }
}

// A threadgroup computes BM tokens by 64 weight rows as one matrix operation of BM / 16 SIMD groups, its operands read
// as tensors: the tokens' codes from device memory, the weights' codes staged a chunk of 128 columns at a time with
// their scales and biases and the tokens' four block scales and sums. Each 32-column block (`Q6_K`: each sixteen) is
// one call of the operation into int32, its sums scaled into the float sums element by element. Measured on the M5 Max
// (the 31B's gate shape, 512 tokens, rested, 2026-12-07): 60.6 TFLOPS. A SIMD group's own 16 x 32 x 32 operations on
// cooperative operands ran it at 34.6; two destinations in turn (a block scaled while the next one's operation runs)
// at 54.4; a 256-token tile at 57.4. The calls' K of 32 is the ceiling: staged once and scaled once a chunk, the tile
// reads 74.2, where one call over the whole K (the per-row int8 copy this product replaced) read 122.
template <uint Format, uint BM>
kernel void i8_block_gemm(device const uchar *weights [[buffer(0)]],
                          device const char *act [[buffer(1)]],
                          device const float *act_scales [[buffer(2)]],
                          device const float *act_sums [[buffer(3)]],
                          device float *output [[buffer(4)]],
                          constant I8BlockGemmParams &params [[buffer(5)]],
                          uint2 tile [[threadgroup_position_in_grid]],
                          uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint KS = Format == MPP_FORMAT_Q6K ? 16 : 32;
    constexpr bool BIASED = Format == MPP_FORMAT_Q4K || Format == MPP_FORMAT_AFFINE;
    constexpr uint GROUPS = BM / 16;
    constexpr uint THREADS = GROUPS * 32;
    constexpr uint BLOCKS = I8_BK / 32;
    constexpr uint CAP = BM * 64 / THREADS;
    threadgroup char staged[64 * I8_BKP];
    threadgroup float scales[64 * (I8_BK / KS)];
    threadgroup float biases[64 * BLOCKS];
    threadgroup float token_scales[BM * BLOCKS];
    threadgroup float token_sums[BIASED ? BM * BLOCKS : 1];

    const uint first_row = tile.x * 64;
    const uint first_token = tile.y * BM;
    const uint columns = params.columns;
    const uint act_blocks = columns / 32;

    constexpr auto descriptor =
        matmul2d_descriptor(BM, 64, KS, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<GROUPS>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tokens_codes(
        (device int8_t *)act, dextents<int32_t, 2>(int32_t(columns), int32_t(params.tokens)),
        array<int32_t, 2>{1, int32_t(columns)});
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> weights_codes(
        (threadgroup int8_t *)staged, dextents<int32_t, 2>(int32_t(I8_BK), 64), array<int32_t, 2>{1, int32_t(I8_BKP)});
    auto a0 = tokens_codes.slice(0, first_token);
    auto b0 = weights_codes.slice(0, 0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), int32_t>();
    // each element's token and weight row in the tile, as the device's own map gives them
    ushort token_of[CAP];
    ushort row_of[CAP];
    float acc[CAP];
    #pragma unroll
    for (uint e = 0; e < CAP; ++e) {
        const auto index = sums.get_multidimensional_index(e);
        row_of[e] = ushort(index[0]);
        token_of[e] = ushort(index[1]);
        acc[e] = 0.0f;
    }
    for (uint k0 = 0; k0 < columns; k0 += I8_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint item = thread_index; item < 64 * BLOCKS; item += THREADS) {
            i8_stage<Format>(staged, scales, biases, weights, first_row, k0, item, params);
        }
        for (uint item = thread_index; item < BM * BLOCKS; item += THREADS) {
            const uint token = min(first_token + item / BLOCKS, params.tokens - 1);
            const ulong at = ulong(token) * act_blocks + k0 / 32 + item % BLOCKS;
            token_scales[item] = act_scales[at];
            if (BIASED) {
                token_sums[item] = act_sums[at];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < I8_BK; kk += KS) {
            auto a = tokens_codes.slice(k0 + kk, first_token);
            auto b = weights_codes.slice(kk, 0);
            op.run(a, b, sums);
            const uint j = kk / 32;
            #pragma unroll
            for (uint e = 0; e < CAP; ++e) {
                const float token_scale = token_scales[token_of[e] * BLOCKS + j];
                acc[e] = fma(float(sums[e]), token_scale * scales[(kk / KS) * 64 + row_of[e]], acc[e]);
                if (BIASED && kk % 32 == 0) {
                    acc[e] = fma(biases[j * 64 + row_of[e]], token_sums[token_of[e] * BLOCKS + j], acc[e]);
                }
            }
        }
    }
    #pragma unroll
    for (uint e = 0; e < CAP; ++e) {
        const uint token = first_token + token_of[e];
        const uint row = first_row + row_of[e];
        if (sums.is_valid_element(e) && token < params.tokens && row < params.rows) {
            output[ulong(token) * params.rows + row] = acc[e];
        }
    }
}

#define I8_BLOCK_GEMM(name, format, bm)                                                                       \
    template [[host_name(name)]] kernel void i8_block_gemm<format, bm>(                                       \
        device const uchar *weights [[buffer(0)]], device const char *act [[buffer(1)]],                      \
        device const float *act_scales [[buffer(2)]], device const float *act_sums [[buffer(3)]],             \
        device float *output [[buffer(4)]], constant I8BlockGemmParams &params [[buffer(5)]],                 \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]);
I8_BLOCK_GEMM("i8_block_gemm_q40_64", MPP_FORMAT_Q40, 64)
I8_BLOCK_GEMM("i8_block_gemm_q40_128", MPP_FORMAT_Q40, 128)
I8_BLOCK_GEMM("i8_block_gemm_q4k_64", MPP_FORMAT_Q4K, 64)
I8_BLOCK_GEMM("i8_block_gemm_q4k_128", MPP_FORMAT_Q4K, 128)
I8_BLOCK_GEMM("i8_block_gemm_q6k_64", MPP_FORMAT_Q6K, 64)
I8_BLOCK_GEMM("i8_block_gemm_q6k_128", MPP_FORMAT_Q6K, 128)
I8_BLOCK_GEMM("i8_block_gemm_affine_64", MPP_FORMAT_AFFINE, 64)
I8_BLOCK_GEMM("i8_block_gemm_affine_128", MPP_FORMAT_AFFINE, 128)

