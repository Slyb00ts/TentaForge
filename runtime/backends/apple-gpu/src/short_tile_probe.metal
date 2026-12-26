// =============================================================================
// File: short_tile_probe.metal
// Description: The open-time probe of the 16-row affine decode tile: whether two 16x16x32 matrix ops give the bits of
//              one 16x32x32 op over the same halves (each threadgroup, one SIMD group, multiplies a 16 x 32 block by a
//              32 x 32 one and adds the product of the same block by the next trial's 32 x 32 into the same sums, as a
//              decode tile chains its K steps; K contiguous, the right operand transposed), and where the 16-row op's
//              cooperative tensors keep each lane's elements.
// Example: compiled and run once by `short_tile_of` before the kernels are compiled.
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

kernel void short_tile_probe(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                             device float *whole [[buffer(2)]], device float *halves [[buffer(3)]],
                             device uint *layout [[buffer(4)]], uint trial [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]]) {
    using Operand = tensor<device half, dextents<int32_t, 2>, tensor_inline>;
    using Sums = tensor<device float, dextents<int32_t, 2>, tensor_inline>;
    const array<int32_t, 2> stride{1, 32};
    const uint next = trial ^ 1;
    Operand ta(a + trial * 16 * 32, dextents<int32_t, 2>(32, 16), stride);
    constexpr auto d32 = matmul2d_descriptor(16, 32, 32, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d16 = matmul2d_descriptor(16, 16, 32, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d32, execution_simdgroup> op32;
    matmul2d<d16, execution_simdgroup> op16;
    auto a32 = op32.get_left_input_cooperative_tensor<half, half, float>();
    auto b32 = op32.get_right_input_cooperative_tensor<half, half, float>();
    auto c32 = op32.get_destination_cooperative_tensor<decltype(a32), decltype(b32), float>();
    a32.load(ta);
    for (uint i = 0; i < c32.get_capacity(); ++i) {
        c32[i] = 0.0f;
    }
    for (uint step = 0; step < 2; ++step) {
        Operand tb(b + (step == 0 ? trial : next) * 32 * 32, dextents<int32_t, 2>(32, 32), stride);
        b32.load(tb);
        op32.run(a32, b32, c32);
    }
    Sums t32(whole + trial * 16 * 32, dextents<int32_t, 2>(32, 16), stride);
    c32.store(t32);
    auto a16 = op16.get_left_input_cooperative_tensor<half, half, float>();
    auto b16 = op16.get_right_input_cooperative_tensor<half, half, float>();
    auto c16 = op16.get_destination_cooperative_tensor<decltype(a16), decltype(b16), float>();
    a16.load(ta);
    for (uint top = 0; top < 2; ++top) {
        for (uint i = 0; i < c16.get_capacity(); ++i) {
            c16[i] = 0.0f;
        }
        for (uint step = 0; step < 2; ++step) {
            Operand tb(b + (step == 0 ? trial : next) * 32 * 32 + top * 16 * 32, dextents<int32_t, 2>(32, 16), stride);
            b16.load(tb);
            op16.run(a16, b16, c16);
        }
        Sums t16(halves + trial * 16 * 32 + top * 16, dextents<int32_t, 2>(16, 16), stride);
        c16.store(t16);
    }
    if (trial == 0) {
        device uint *words = layout + lane * 48;
        for (uint e = 0; e < 16; ++e) {
            words[e] = element_word(a16, e);
            words[16 + e] = element_word(b16, e);
            words[32 + e] = element_word(c16, e);
        }
    }
}
