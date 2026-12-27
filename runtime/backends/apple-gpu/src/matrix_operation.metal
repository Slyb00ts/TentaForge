// =============================================================================
// File: matrix_operation.metal
// Description: The matrix units' 16 x 32 x 16 operation over operands laid out by hand, and an affine chunk's codes: what the prefill products and the Stream program's expert tiles share.
// Example: compiled after kernels.metal, before kernels_mpp.metal and before stream_codes.metal
// =============================================================================

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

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

// One 16 x 32 x 16 operation over `T` operands (half or bfloat) laid out by hand, for lane `(fm, fn)`: `a[4 ri + j]` token row
// `fm + 8 ri` at k `fn + j`; `b0[4 ri + j]` and `b1` weight rows `fm + 8 ri` and `16 + fm + 8 ri` at k `fn + j`;
// `c0[4 ri + j]` and `c1` token row `fm + 8 ri` at weight rows `fn + j` and `16 + fn + j`.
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
