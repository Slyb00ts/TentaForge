// =============================================================================
// File: matrix_probe.metal
// Description: Asks the device whether its cooperative tensors have the layout the hand-mapped matrix-unit kernels are written for.
// Example: compiled alone at open; its answer becomes `MATRIX_HAND_LAYOUT` in the main source.
// =============================================================================

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// **Whether this device's cooperative tensors have the layout the hand-mapped kernels (decode tile,
// attention) are written for**, element by element: the product's columns in runs of four
// consecutive values at `fn`, the rows at `fm + 8 * ri`, the second sixteen of the reduction
// after the first. One word a lane: 1 when all of the lane's elements are where the formulas put
// them. Where it is 0 the host serves those products by the kernels that read the maps.
kernel void matrix_layout_probe(device uint *answer [[buffer(0)]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    bool ok = ct_a.get_capacity() == 16 && ct_b.get_capacity() == 32 && ct_c.get_capacity() == 16;
    if (ok) {
        for (uint kh = 0; kh < 2; ++kh) {
            for (uint ri = 0; ri < 2; ++ri) {
                for (uint j = 0; j < 4; ++j) {
                    const uint ea = kh * 8 + ri * 4 + j;
                    const auto ia = ct_a.get_multidimensional_index(ea);
                    ok = ok && ct_a.is_valid_element(ea) && uint(ia[0]) == 16 * kh + fn + j
                        && uint(ia[1]) == fm + 8 * ri;
                    for (uint nn = 0; nn < 2; ++nn) {
                        const uint eb = (2 * kh + nn) * 8 + ri * 4 + j;
                        const auto ib = ct_b.get_multidimensional_index(eb);
                        ok = ok && ct_b.is_valid_element(eb) && uint(ib[0]) == 16 * kh + fn + j
                            && uint(ib[1]) == 16 * nn + fm + 8 * ri;
                    }
                }
            }
        }
        for (uint nn = 0; nn < 2; ++nn) {
            for (uint ri = 0; ri < 2; ++ri) {
                for (uint j = 0; j < 4; ++j) {
                    const uint ec = nn * 8 + ri * 4 + j;
                    const auto ic = ct_c.get_multidimensional_index(ec);
                    ok = ok && ct_c.is_valid_element(ec) && uint(ic[0]) == 16 * nn + fn + j
                        && uint(ic[1]) == fm + 8 * ri;
                }
            }
        }
    }
    answer[lane] = ok ? 1u : 0u;
}
