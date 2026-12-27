// =============================================================================
// File: nano_math.metal
// Description: The arithmetic NemoChonk Nano's kernels share, in steps the host repeats to the bit.
// Example: compiled in front of nano_rows.metal, nano_units.metal and nano_turns.metal.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

// Every product and every sum rounds apart, in the order written, and every fused multiply-add is an fma. A
// contraction would answer other bits.
#pragma METAL fp contract(off)
#define NANO_EVERY _Pragma("clang loop unroll(full)")

// A sum over a SIMD group: a fixed butterfly.
inline float nano_total(float sum) {
    for (ushort d = 16; d != 0; d >>= 1) sum += simd_shuffle_xor(sum, d);
    return sum;
}

// The lowest site wins, and sites grow in execution order: the host reads the
// first operation of the pass that left the finite numbers.
inline void nano_report(device atomic_uint *status, uint site) {
    atomic_fetch_min_explicit(status, site, memory_order_relaxed);
}

// e^x for x from -80 to 80, within two units in the last place. A number that is none stays none.
inline float nano_exp(float x) {
    const float n = rint(x * 1.44269504f);
    float r = fma(n, -0.693359375f, x);
    r = fma(n, 2.12194440e-4f, r);
    float p = 1.38888889e-3f;
    p = fma(p, r, 8.33333333e-3f);
    p = fma(p, r, 4.16666667e-2f);
    p = fma(p, r, 1.66666667e-1f);
    p = fma(p, r, 0.5f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    return p * as_type<float>(uint(int(n) + 127) << 23);
}

// A softmax share before its division: a score 80 below the best weighs nothing.
inline float nano_share(float below) {
    return below < -80.0f ? 0.0f : nano_exp(below);
}

// Where channel i of a row lies for a product that reads MXFP4: a block's byte i holds the codes of channels i and
// 16 + i, so its thirty-two nibbles lie in the order 0, 16, 1, 17 and on.
inline uint nano_nibble(uint i) {
    const uint at = i & 31;
    return (i & ~31u) + (at < 16 ? 2 * at : 2 * at - 31);
}

// The clipped squared activation, 16 tanh(sum / 16) squared: an odd series below one half, elsewhere one minus a
// quotient of the exponential.
inline float nano_clip(float sum) {
    if (sum <= 0.0f) return 0.0f;
    const float t = sum * (1.0f / 16.0f);
    float a;
    if (t < 0.5f) {
        const float s = t * t;
        float p = -8.86323552e-3f;
        p = fma(p, s, 2.18694885e-2f);
        p = fma(p, s, -5.39682540e-2f);
        p = fma(p, s, 1.33333333e-1f);
        p = fma(p, s, -3.33333333e-1f);
        a = fma(p * s, t, t);
    } else {
        a = 1.0f - 2.0f / (nano_exp(2.0f * min(t, 16.0f)) + 1.0f);
        // a sum that is no number stays none
        a = isnan(t) ? t : a;
    }
    a *= 16.0f;
    return a * a;
}

// ---- the quantizer: a row's INT16 codes ------------------------------------------

// A unit's codes lie in bands of eight rows: the band's upper halves, then its lower ones. The unit gives a thread the
// answers of tokens t and t + 8 for the same matrix rows, so a thread joins its own halves.
constant constexpr uint NANO_BAND = 8;

inline uint nano_upper(uint row) { return row / NANO_BAND * (2 * NANO_BAND) + row % NANO_BAND; }

// A block of a row: its scale, and what a column is multiplied by before it is rounded to its code. Below 2^-100 a block
// is zero; one that holds no number has a scale that is none, and codes of zero.
struct NanoCodedBlock {
    float scale;
    float back;
};

inline uint4 nano_magnitudes(float4 v) { return as_type<uint4>(v) & 0x7fffffffu; }

inline uint nano_greatest(uint4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }

// `bits` are the greatest magnitude's, `top` the code it takes.
inline NanoCodedBlock nano_coded_block(uint bits, float top = 32639.0f) {
    const float most = as_type<float>(bits);
    const bool number = bits < 0x7f800000u;
    const bool some = number && bits >= 0x0d800000u;
    return {some ? most / top : number ? 0.0f : as_type<float>(0x7fc00000u), some ? top / most : 0.0f};
}

// A zero factor leaves codes of zero, also of a column that holds no number.
inline float4 nano_coded_four(float4 v, float back) { return back == 0.0f ? float4(0.0f) : rint(v * back); }

// Four columns of a row's codes in halves, signed bytes for the matrix units: `own` is their place among the upper halves of
// a row of `blocks` blocks, whose band's lower ones lie behind them.
inline void nano_halve(device char4 *own, float4 codes, uint blocks) {
    const int4 code = int4(codes);
    const int4 high = (code + 128) >> 8;
    own[0] = char4(high);
    own[NANO_BAND * blocks * 8] = char4(code - 256 * high);
}
