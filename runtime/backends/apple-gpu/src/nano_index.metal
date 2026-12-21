// =============================================================================
// File: nano_index.metal
// Description: Score the normalized Nano index over the local causal prefix.
// Example: one 32-thread group per visible row.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

inline float nano_e4m3(uint code) {
    if ((code & 127u) == 127u) return as_type<float>(0x7fc00000u);
    uint exp = (code >> 3) & 15u;
    uint frac = code & 7u;
    float mag = exp == 0 ? float(frac) * (1.0f / 512.0f)
                         : as_type<float>(((exp + 120u) << 23) | (frac << 20));
    return (code & 128u) ? -mag : mag;
}

kernel void nano_index_f32(device const uchar *keys [[buffer(0)]],
                           device const float *queries [[buffer(1)]],
                           device const float *weights [[buffer(2)]],
                           device float *scores [[buffer(3)]],
                           uint row [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    float x[4];
    for(uint i = 0; i < 4; ++i) x[i] = nano_e4m3(keys[128*row + 4*lane + i]);
    float sum = 0.f;
    for(uint h = 0; h < 4; ++h) {
        uint at = h*128 + 4*lane;
        float v = queries[at] * x[0];
        for(uint i = 1; i < 4; ++i) v = fma(queries[at+i], x[i], v);
        for(ushort d = 16; d != 0; d >>= 1) v += simd_shuffle_xor(v,d);
        float part = isfinite(v) ? max(0.f,v) : as_type<float>(0x7fc00000u);
        sum = fma(part, weights[h] * as_type<float>(0x3d3504f3u), sum);
    }
    if (lane == 0) scores[row] = sum;
}
