// =============================================================================
// File: nano_product.metal
// Description: Nano packed matrix times an FP32 vector on a single SIMD group per row.
// Example: compiled by NanoProduct::compile on the selected Metal device.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

// Only the checked up projection sets the top bit. Activate once, after
// the complete warp reduction, without a temporary host-visible vector.
constant uint nano_up_bit = 0x80000000u;

inline float nano_finish(float sum, uint mode) {
    if ((mode & nano_up_bit) == 0) return sum;
    if (sum <= 0.0f) return 0.0f;
    const float a = 16.0f * precise::tanh(sum * (1.0f / 16.0f));
    return a * a;
}

kernel void nano_product(device const uchar *raw [[buffer(0)]],
                         device const float *x [[buffer(1)]],
                         device float *y [[buffer(2)]],
                         constant uint4 &shape [[buffer(3)]],
                         uint row [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    const uint code = shape.x & ~nano_up_bit;
    const uint blocks = shape.y;
    const uint stride = shape.z;
    device const uchar *p = raw + shape.w + row * blocks * stride;
    float sum = 0.0f;
    for (uint b = 0; b < blocks; b++, p += stride) {
        float w;
        if (code == 0) {
            w = ((device const float *)p)[lane];
        } else if (code == 30) {
            w = as_type<float>(uint(((device const ushort *)p)[lane]) << 16);
        } else if (code == 8) {
            w = float(*(device const half *)p) * float(as_type<char>(p[2 + lane]));
        } else {
            const uint e = p[0];
            const uint bits = (p[1 + (lane & 15)] >> ((lane >> 4) * 4)) & 15;
            const uint magnitude = (0xc8643210u >> (4 * (bits & 7))) & 15;
            const uint scale = e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u : (e << 23);
            w = float(magnitude) * ((bits & 8) ? -0.5f : 0.5f) * as_type<float>(scale);
        }
        sum = fma(w, x[32 * b + lane], sum);
    }
    for (uint step = 16; step != 0; step >>= 1) {
        sum += simd_shuffle_xor(sum, ushort(step));
    }
    if (lane == 0) y[row] = nano_finish(sum, shape.x);
}

// The field map is derived from the registry by packed_lanes::compile.
// Some K fields are split across a low plane and a separate high plane.
inline uint nano_bits(device const uchar *p, uint run) {
    const uint bit = run & 7;
    const uint byte = (run >> 3) & 255;
    const uint n = (run >> 11) & 15;
    uint pair = p[byte];
    if (bit + n > 8) pair |= uint(p[byte + 1]) << 8;
    return (pair >> bit) & ((1u << n) - 1);
}

inline uint nano_field(device const uchar *p, uint spec) {
    return nano_bits(p, spec) | (nano_bits(p, spec >> 16) << ((spec >> 11) & 15));
}

inline float nano_mapped_weight(device const uchar *p, uint code,
                                device const uchar *book, uint4 fields) {
    const int q = int(nano_field(p, fields.x));
    const int m = int(nano_field(p, fields.y));
    const uint a = nano_field(p, fields.z);
    const float d = float(*(device const half *)(p + (code == 14 ? 208 : 0)));
    if (code == 12 || code == 13) {
        const float minimum = float(*(device const half *)(p + 2));
        return fma(d, float(q * m), -minimum * float(a));
    }
    if (code == 14) return d * float(as_type<char>(uchar(m))) * float(q - 32);
    device const uchar *grid = book + 4224;
    if (code == 23) return d * float(m - 32) * float(as_type<char>(grid[q]));
    const uint size = code == 18 || code == 21 ? 4 : 8;
    const uchar value = grid[uint(q) * size + (fields.w & 255)];
    const float scale = d * float(2 * m + 1);
    if (code == 19) return scale * (float(as_type<char>(value)) + (a ? -0.125f : 0.125f));
    const uint neg = code <= 18 ? ((book[4096 + a] >> (fields.w >> 8)) & 1) : a;
    const float factor = code == 21 ? 1.0f : (code == 18 ? 0.25f : 0.125f);
    return scale * (neg ? -factor : factor) * float(value);
}

kernel void nano_indexed_product(device const uchar *raw [[buffer(0)]],
                                 device const float *x [[buffer(1)]],
                                 device float *y [[buffer(2)]],
                                 constant uint4 &shape [[buffer(3)]],
                                 device const uchar *book [[buffer(4)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    device const uchar *p = raw + shape.w + row * shape.y * shape.z;
    device const uint4 *map = (device const uint4 *)book;
    float sum = 0.0f;
    for (uint b = 0; b < shape.y; b++, p += shape.z) {
        for (uint i = lane; i < 256; i += 32) {
            const float w = nano_mapped_weight(p, shape.x & ~nano_up_bit, book, map[i]);
            sum = fma(w, x[256 * b + i], sum);
        }
    }
    for (uint step = 16; step != 0; step >>= 1) {
        sum += simd_shuffle_xor(sum, ushort(step));
    }
    if (lane == 0) y[row] = nano_finish(sum, shape.x);
}
