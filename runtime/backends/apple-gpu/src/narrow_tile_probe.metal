// =============================================================================
// File: narrow_tile_probe.metal
// Description: The open-time probe of the 8-token decode tile: whether two 8x32x32 matrix ops, the left operand in
//              threadgroup memory and the right one a cooperative tensor (the unit takes 8 rows only so), give the bits
//              of one 16x32x32 op on cooperative tensors over the same halves (each threadgroup, one SIMD group,
//              multiplies a 16 x 32 block by a 32 x 32 one and adds the product of the same block by the next trial's
//              32 x 32 into the same sums, as a decode tile chains its K steps; K contiguous, the right operand
//              transposed), and where the 8-token op's cooperative tensors keep each lane's elements.
// Example: compiled and run once by `narrow_tile_of` before the kernels are compiled.
// =============================================================================

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// A lane's element of a cooperative tensor as one word: the valid bit, the second coordinate, the first.
template <typename Tensor>
inline uint element_word(thread Tensor &tensor, uint e) {
    if (e >= tensor.get_capacity()) {
        return 0xFFFFFFFFu;
    }
    const auto index = tensor.get_multidimensional_index(e);
    return (tensor.is_valid_element(e) ? 0x80000000u : 0u) | (uint(index[1]) << 12) | uint(index[0]);
}

kernel void narrow_tile_probe(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                              device float *whole [[buffer(2)]], device float *halves [[buffer(3)]],
                              device uint *layout [[buffer(4)]], uint trial [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> ta(a + trial * 16 * 32, dextents<int32_t, 2>(32, 16),
                                                                array<int32_t, 2>{1, 32});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tb(b + trial * 32 * 32, dextents<int32_t, 2>(32, 32),
                                                                array<int32_t, 2>{1, 32});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tb_next(b + (trial ^ 1) * 32 * 32,
                                                                     dextents<int32_t, 2>(32, 32),
                                                                     array<int32_t, 2>{1, 32});
    constexpr auto d16 = matmul2d_descriptor(16, 32, 32, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d8 = matmul2d_descriptor(8, 32, 32, false, true, true,
                                            matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d16, execution_simdgroup> op16;
    matmul2d<d8, execution_simdgroup> op8;
    auto a16 = op16.get_left_input_cooperative_tensor<half, half, float>();
    auto b16 = op16.get_right_input_cooperative_tensor<half, half, float>();
    auto c16 = op16.get_destination_cooperative_tensor<decltype(a16), decltype(b16), float>();
    a16.load(ta);
    for (uint i = 0; i < c16.get_capacity(); ++i) {
        c16[i] = 0.0f;
    }
    b16.load(tb);
    op16.run(a16, b16, c16);
    b16.load(tb_next);
    op16.run(a16, b16, c16);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> t16(whole + trial * 16 * 32,
                                                                  dextents<int32_t, 2>(32, 16),
                                                                  array<int32_t, 2>{1, 32});
    c16.store(t16);
    threadgroup half left[8 * 32];
    tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline> tl(left, dextents<int32_t, 2>(32, 8),
                                                                     array<int32_t, 2>{1, 32});
    // the result typed as the decode tile types it, from the cooperative left operand
    auto a8 = op8.get_left_input_cooperative_tensor<half, half, float>();
    auto b8 = op8.get_right_input_cooperative_tensor<half, half, float>();
    auto c8 = op8.get_destination_cooperative_tensor<decltype(a8), decltype(b8), float>();
    for (uint top = 0; top < 2; ++top) {
        for (uint i = lane; i < 8 * 32; i += 32) {
            left[i] = a[trial * 16 * 32 + top * 8 * 32 + i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0; i < c8.get_capacity(); ++i) {
            c8[i] = 0.0f;
        }
        b8.load(tb);
        op8.run(tl, b8, c8);
        b8.load(tb_next);
        op8.run(tl, b8, c8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        tensor<device float, dextents<int32_t, 2>, tensor_inline> t8(halves + trial * 16 * 32 + top * 8 * 32,
                                                                     dextents<int32_t, 2>(32, 8),
                                                                     array<int32_t, 2>{1, 32});
        c8.store(t8);
    }
    if (trial == 0) {
        device uint *words = layout + lane * 48;
        for (uint e = 0; e < 32; ++e) {
            words[e] = element_word(b8, e);
        }
        for (uint e = 0; e < 16; ++e) {
            words[32 + e] = element_word(c8, e);
        }
    }
}
