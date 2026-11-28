// =============================================================================
// File: wide_steps_probe.metal
// Description: The open-time probe of whether one 16x32x32 matrix op gives the bits of two 16x32x16 ops accumulated in
//              order: each threadgroup (one SIMD group) multiplies a 16 x 32 block of halves by a 32 x 32 one (K
//              contiguous, the right operand transposed) both ways and writes both results.
// Example: compiled and run once by `wide_steps_of` before the kernels are compiled.
// =============================================================================

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

kernel void wide_steps_probe(device half *a [[buffer(0)]], device half *b [[buffer(1)]],
                             device float *wide [[buffer(2)]], device float *steps [[buffer(3)]],
                             uint trial [[threadgroup_position_in_grid]]) {
    tensor<device half, dextents<int32_t, 2>, tensor_inline> ta(a + trial * 16 * 32, dextents<int32_t, 2>(32, 16),
                                                                array<int32_t, 2>{1, 32});
    tensor<device half, dextents<int32_t, 2>, tensor_inline> tb(b + trial * 32 * 32, dextents<int32_t, 2>(32, 32),
                                                                array<int32_t, 2>{1, 32});
    constexpr auto d32 = matmul2d_descriptor(16, 32, 32, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto d16 = matmul2d_descriptor(16, 32, 16, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<d32, execution_simdgroup> op32;
    matmul2d<d16, execution_simdgroup> op16;
    auto c32 = op32.get_destination_cooperative_tensor<decltype(ta), decltype(tb), float>();
    for (uint i = 0; i < c32.get_capacity(); ++i) {
        c32[i] = 0.0f;
    }
    op32.run(ta, tb, c32);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> t32(wide + trial * 16 * 32,
                                                                  dextents<int32_t, 2>(32, 16),
                                                                  array<int32_t, 2>{1, 32});
    c32.store(t32);
    auto a0 = ta.slice(0, 0);
    auto b0 = tb.slice(0, 0);
    auto a1 = ta.slice(16, 0);
    auto b1 = tb.slice(16, 0);
    auto c16 = op16.get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    for (uint i = 0; i < c16.get_capacity(); ++i) {
        c16[i] = 0.0f;
    }
    op16.run(a0, b0, c16);
    op16.run(a1, b1, c16);
    tensor<device float, dextents<int32_t, 2>, tensor_inline> t16(steps + trial * 16 * 32,
                                                                  dextents<int32_t, 2>(32, 16),
                                                                  array<int32_t, 2>{1, 32});
    c16.store(t16);
}
