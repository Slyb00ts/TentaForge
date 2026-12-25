// =============================================================================
// File: nano_delta.metal
// Description: Nano GDP recurrence after normalization and rate preparation.
// Example: compiled by NanoDelta::compile for the selected Metal device.
// =============================================================================
#include <metal_stdlib>
using namespace metal;

// Whether rows of the seat that no state holds yet run before the pass's own: a verify's, whose kept ones the state takes.
constant uint nano_waited [[function_constant(0)]];
constant bool nano_waits = nano_waited != 0;

struct NanoDeltaRows {
    uint tokens;
    uint heads;
    // the rows that wait, which `mixed` begins with, and behind how many rows the state is stored
    uint waiting;
    uint stored;
    // where the rates of the waiting rows begin in `kept`, and where those of the rows left waiting go
    uint from;
    uint to;
};

// One SIMD group owns two neighbouring [value, 128] state rows, whose sums
// overlap, and reads their head's keys once for both; four such groups stand
// together, so that a key is near for all of them. Input projections
// are Q, K0..K2, V0..V2 after convolution, with normalized Q and K.
// The rate plane is log_decay, beta0, beta1, beta2 in head-major runs.
// A row that waits answers nothing: it only moves the state. The rates of the rows behind the stored ones are
// kept beside those it reads: every group of a head reads them, so they are not written over here.
kernel void nano_delta_f32(device const float *mixed [[buffer(0)]],
                           device const float *rates [[buffer(1)]],
                           device float *state [[buffer(2)]],
                           device float *output [[buffer(3)]],
                           constant NanoDeltaRows &args [[buffer(4)]],
                           device float *kept [[buffer(5), function_constant(nano_waits)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint part [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint heads = args.heads;
    const uint waiting = nano_waits ? args.waiting : 0;
    const uint row = 2 * (4 * group + part);
    const uint h = row / 64;
    const uint col = row % 64;
    const uint k = lane * 4;
    device float4 *cells[2] = {(device float4 *)(state + row * 128 + k), (device float4 *)(state + (row + 1) * 128 + k)};
    float4 s[2] = {*cells[0], *cells[1]};
    for (uint t = 0; t < waiting + args.tokens; ++t) {
        device const float *x = mixed + t * heads * 704;
        device const float *r = nano_waits && t < waiting ? kept + args.from + t * heads * 4
                                                          : rates + (t - waiting) * heads * 4;
        const float decay = exp(r[h]);
        s[0] *= decay;
        s[1] *= decay;
        for (uint i = 0; i < 3; ++i) {
            const uint head = i * heads + h;
            const float4 key = *(device const float4 *)(x + (heads + head) * 128 + k);
            device const float *value = x + heads * 512 + head * 64 + col;
            const float read[2] = {simd_sum(dot(s[0], key)), simd_sum(dot(s[1], key))};
            s[0] += (r[heads + head] * (value[0] - read[0])) * key;
            s[1] += (r[heads + head] * (value[1] - read[1])) * key;
        }
        if (nano_waits) {
            if (t + 1 == args.stored) {
                *cells[0] = s[0];
                *cells[1] = s[1];
            }
            if (t >= args.stored && col == 0 && lane == 0) {
                for (uint i = 0; i < 4; ++i) kept[args.to + (t - args.stored) * heads * 4 + i * heads + h] = r[i * heads + h];
            }
            if (t < waiting) continue;
        }
        const float4 q = *(device const float4 *)(x + h * 128 + k);
        const float y[2] = {simd_sum(dot(s[0], q)) * 0.08838834764831845f, simd_sum(dot(s[1], q)) * 0.08838834764831845f};
        if (lane < 2) output[(t - waiting) * heads * 64 + row + lane] = y[lane];
    }
    if (!nano_waits) {
        *cells[0] = s[0];
        *cells[1] = s[1];
    }
}
