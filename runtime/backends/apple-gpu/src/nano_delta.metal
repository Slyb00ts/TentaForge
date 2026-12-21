// =============================================================================
// File: nano_delta.metal
// Description: Nano GDP recurrence after normalization and rate preparation.
// Example: compiled by NanoDelta::compile for the selected Metal device.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

// One SIMD group owns one [value, 128] state row. Input projections
// are Q, K0..K2, V0..V2 after convolution, with normalized Q and K.
// The rate plane is log_decay, beta0, beta1, beta2 in head-major runs.
kernel void nano_delta_f32(device const float *mixed [[buffer(0)]],
                           device const float *rates [[buffer(1)]],
                           device float *state [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           constant uint2 &shape [[buffer(4)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = shape.y;
    const uint h = row / 64;
    const uint col = row % 64;
    const uint k = lane * 4;
    device float4 *cell = (device float4 *)(state + row * 128 + k);
    float4 s = *cell;
    for (uint t = 0; t < shape.x; ++t) {
        device const float *x = mixed + t * heads * 704;
        device const float *r = rates + t * heads * 4;
        s *= exp(r[h]);
        for (uint i = 0; i < 3; ++i) {
            uint head = i * heads + h;
            float4 key = *(device const float4 *)(x + (heads + head) * 128 + k);
            float value = x[heads * 512 + head * 64 + col];
            float residual = value - simd_sum(dot(s, key));
            s += (r[heads + head] * residual) * key;
        }
        float4 q = *(device const float4 *)(x + h * 128 + k);
        float y = simd_sum(dot(s, q)) * 0.08838834764831845f;
        if (lane == 0) output[t * heads * 64 + row] = y;
    }
    *cell = s;
}
