// =============================================================================
// File: nano_correct.metal
// Description: The arithmetic of Nano's delta rule on two neighbouring rows of a head's state, for the kernels that run it.
// Example: compiled in front of nano_delta.metal, and of nano_rows.metal with nano_math.metal between them.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

// These stand before nano_math.metal, which turns contraction off for what follows it: the state's products contract, in
// either kernel alike.

// The state of a token begins with its decay.
inline void nano_decay(thread float4 (&s)[2], float logarithm) {
    const float decay = exp(logarithm);
    s[0] *= decay;
    s[1] *= decay;
}

// One of a token's three corrections: what the state answers to the key moves towards the value.
inline void nano_correct(thread float4 (&s)[2], float4 key, float2 value, float rate) {
    const float read[2] = {simd_sum(dot(s[0], key)), simd_sum(dot(s[1], key))};
    s[0] += (rate * (value[0] - read[0])) * key;
    s[1] += (rate * (value[1] - read[1])) * key;
}

// What the two rows answer to the query, over the root of its 128 channels.
inline float2 nano_ask(thread const float4 (&s)[2], float4 query) {
    return float2(simd_sum(dot(s[0], query)) * 0.08838834764831845f, simd_sum(dot(s[1], query)) * 0.08838834764831845f);
}
