// =============================================================================
// File: graph.metal
// Description: The tensor-graph kernels of the Apple GPU backend (ADR-0045, group 21): f32 operators over caller-sized tensors, one dispatch per node of the admitted program. Every value lives in one of four buffers (the seat's arena, the request's outputs, the load's weights, the request's inputs) and is named by a space and a byte offset.
// Example: compiled by `graph_engine::GraphPipelines::compile`; a dispatch binds arena, outputs, weights, inputs, geometry, then a parameter block of 64 words.
// =============================================================================

// The reference adds products one rounding at a time; a fused multiply-add would differ in the last bit.
#pragma METAL fp contract(off)
#include <metal_stdlib>
using namespace metal;

struct G {
    uint w[64];
};

// A value's home: 0 the arena, 1 the outputs (both writable), 2 the weights, 3 the inputs.
inline device const float *src_ptr(device uchar *arena, device uchar *outputs, device const uchar *weights,
                                   device const uchar *inputs, uint space, uint offset) {
    device const uchar *base = space == 0 ? (device const uchar *)arena
        : space == 1 ? (device const uchar *)outputs
        : space == 2 ? weights : inputs;
    return (device const float *)(base + offset);
}

inline device float *dst_ptr(device uchar *arena, device uchar *outputs, uint space, uint offset) {
    return (device float *)((space == 0 ? arena : outputs) + offset);
}

#define GRAPH_ARGS \
    device uchar *arena [[buffer(0)]], device uchar *outputs [[buffer(1)]], \
    device const uchar *weights [[buffer(2)]], device const uchar *inputs [[buffer(3)]], \
    device const uint *geometry [[buffer(4)]], constant G &g [[buffer(5)]], \
    uint id [[thread_position_in_grid]]

#define SRC(space_word, offset_word) src_ptr(arena, outputs, weights, inputs, g.w[space_word], g.w[offset_word])
#define DST(space_word, offset_word) dst_ptr(arena, outputs, g.w[space_word], g.w[offset_word])

// The operand terms of a Conv, a ConvTranspose and a MatMul (ADR-0050 amendment of 2026-12-01, a speech graph's plan), fixed
// when the library is compiled (`GraphEngine::new`): ONE_TERM 0, each operand as it is (f32); ONE_TERM 1, each operand one binary16
// term, the value clamped to binary16's range and rounded to nearest even, so every product of two terms is exact in f32 and the
// sums stay f32 in the kernel's own order. A NaN stays a NaN. The f32 library has no trace of the rounding.
#ifndef ONE_TERM
#define ONE_TERM 0
#endif
inline float one_term(float v) {
    const float clamped = v > 65504.0f ? 65504.0f : (v < -65504.0f ? -65504.0f : v);
    return float(half(clamped));
}
inline void one_term_matrix(thread simdgroup_float8x8 &matrix) {
    thread auto &elements = matrix.thread_elements();
    elements[0] = one_term(elements[0]);
    elements[1] = one_term(elements[1]);
}
#if ONE_TERM
#define OPERAND(value) one_term(value)
#define OPERAND_LOAD(matrix, ...) \
    do { \
        simdgroup_load(matrix, __VA_ARGS__); \
        one_term_matrix(matrix); \
    } while (0)
#else
#define OPERAND(value) (value)
#define OPERAND_LOAD(matrix, ...) simdgroup_load(matrix, __VA_ARGS__)
#endif
// The taps of an output channel whose filter value makes the padding's product a NaN (`tap_weights`' word): every value
// that is not finite for f32 operands (the low half), a NaN alone under one term (the high half: an infinity is clamped).
inline uint padding_nan(uint word) {
    return ONE_TERM ? word >> 16 : word & 0xFFFFu;
}


// tenta-erf v2: binary32, every step one rounded operation, the reference's coefficients.
constant uint ERF_NEAR[10] = {0x3F7728F6u, 0xBE0FE8B1u, 0x3CA2A1B4u, 0xBB15C816u, 0x39641552u,
                              0xB7931CC9u, 0x35A4326Cu, 0xB3A14F68u, 0x318E34B9u, 0xAF6050A4u};
constant uint ERF_FAR[15] = {0x3F7FDF03u, 0x3B7E27E8u, 0xBC643668u, 0x3CFAAC72u, 0xBD388367u,
                             0x3D38C34Du, 0xBCE90C2Bu, 0x3BD4B623u, 0x3BF0D391u, 0xBC13DC7Bu,
                             0x3B5A7FFCu, 0x3ACF644Cu, 0xBAD4CBBEu, 0x37747A27u, 0x3964B69Fu};

inline float tenta_erf(float x) {
    if (isnan(x)) {
        return x;
    }
    const uint bits = as_type<uint>(x);
    const uint sign = bits & 0x80000000u;
    const float a = as_type<float>(bits & 0x7FFFFFFFu);
    float y;
    if (a >= as_type<float>(0x407AE148u)) {
        y = 1.0f;
    } else if (a < 1.0f) {
        const float z = a * a;
        const float t = z * 2.0f - 1.0f;
        float acc = as_type<float>(ERF_NEAR[9]);
        for (int i = 8; i >= 0; --i) {
            acc = acc * t;
            acc = acc + as_type<float>(ERF_NEAR[i]);
        }
        y = a * acc;
    } else {
        const float t = a * as_type<float>(0x3F2F57ACu) - as_type<float>(0x3FD7ABD6u);
        float acc = as_type<float>(ERF_FAR[14]);
        for (int i = 13; i >= 0; --i) {
            acc = acc * t;
            acc = acc + as_type<float>(ERF_FAR[i]);
        }
        y = acc > 1.0f ? 1.0f : acc;
    }
    return as_type<float>(as_type<uint>(y) | sign);
}

// The parameterless unary operators of g_unary, one expression each (a chain runs them in a thread).
inline float chain_unary(uint code, float x) {
    switch (code) {
        case 1: return (x > 0.0f || isnan(x)) ? x : 0.0f;
        case 4: return precise::sqrt(x);
        case 5: return x * x;
        case 6: return tenta_erf(x);
        case 7: return precise::tanh(x);
        case 8: return precise::sin(x);
        case 9: return precise::cos(x);
        case 10: return precise::exp(x);
        case 11: return 1.0f / x;
        case 12: {
            float t = precise::exp(x);
            float u = 1.0f + t;
            return x > 38.0f ? x : (u == 1.0f ? t : precise::log(u) * (t / (u - 1.0f)));
        }
        default: return isnan(x) ? x : 1.0f / (1.0f + precise::exp(-x));
    }
}

// A chain of elementwise operations on the value `x` of element `i` of the result, the intermediate
// results kept in registers. The block at word `base`: +0 the operation count | hold the first value
// back << 8; operation k at base + 1 + 4k: +0 code (below 20 a unary operator of g_unary, 13 Clip with its bounds in +2/+3, 3 HardSigmoid
// with alpha and beta in +2/+3 as f32 bits; 21 Add, 22 Sub, 23 Mul, 24 Div) | stream is a << 8 | side
// indexing << 9 (0 same element, 1 one scalar, 2 i % p1, 3 (i / p1) % p2, 4 the value held back) | side
// space << 12 | hold the result back << 15, +1 side offset, +2 p1, +3 p2. A convolution's epilogue names
// its output channel `co` of `m` over planes of `plane` elements, so the (i / p1) % p2 of a per-channel
// side is `co` there (the same index, without the division); `plane` 0 names none.
// Where a thread's chain values lie: value r * PX + p (r < ROWS, p < PX) is element at0 + r * at_step + p
// of the result, of channel ch0 + r * ch_step; a column p at or past `live` is outside the result (it
// reads no side and the caller does not store it). `plane` and `m` are a convolution's (0: none).
struct ChainSpan {
    uint at0, at_step, ch0, ch_step, live, plane, m;
};

// `chain_values` runs the chain on a thread's ROWS * PX values at once, each operation decoded once for
// all of them.
// A chain as its kernel's function constants: constant 0 the head word, constant 1 + k word 0 of operation k
// without its operand's space (bits 12 and 13, which the dispatch's word still carries). A pipeline built
// with them runs that one chain with no operation decoded by a thread; a pipeline built without them reads
// the words. Either way every expression is the same one.
#define CHAIN_FIXED(n) \
    constant uint chain_given_##n [[function_constant(n)]]; \
    constant uint chain_fixed_##n = is_function_constant_defined(chain_given_##n) ? chain_given_##n : 0u;
CHAIN_FIXED(0)
CHAIN_FIXED(1)
CHAIN_FIXED(2)
CHAIN_FIXED(3)
CHAIN_FIXED(4)
CHAIN_FIXED(5)
CHAIN_FIXED(6)
CHAIN_FIXED(7)
CHAIN_FIXED(8)
CHAIN_FIXED(9)
CHAIN_FIXED(10)
CHAIN_FIXED(11)
CHAIN_FIXED(12)
CHAIN_FIXED(13)
CHAIN_FIXED(14)
constant bool chain_is_fixed = is_function_constant_defined(chain_given_0);

inline uint chain_fixed_op(uint k) {
    switch (k) {
        case 0: return chain_fixed_1;
        case 1: return chain_fixed_2;
        case 2: return chain_fixed_3;
        case 3: return chain_fixed_4;
        case 4: return chain_fixed_5;
        case 5: return chain_fixed_6;
        case 6: return chain_fixed_7;
        case 7: return chain_fixed_8;
        case 8: return chain_fixed_9;
        case 9: return chain_fixed_10;
        case 10: return chain_fixed_11;
        case 11: return chain_fixed_12;
        case 12: return chain_fixed_13;
        default: return chain_fixed_14;
    }
}

template <uint ROWS, uint PX>
inline void chain_values(constant G &g, uint base, thread float *x, ChainSpan span, device uchar *arena,
                         device uchar *outputs, device const uchar *weights, device const uchar *inputs) {
    const uint head = chain_is_fixed ? chain_fixed_0 : g.w[base];
    const uint count = head & 255u;
    // A SiLU (the first value held back, a Sigmoid, a Mul by the held value: what follows most convolutions)
    // runs as its two expressions with no operation decoded: the Sigmoid's own expression and the product,
    // whose two operands the Mul takes in either order to the same bits.
    if (head == (256u | 2u) && (g.w[base + 1] & 0xFFFFu) == (2u | 256u)
        && (g.w[base + 5] & 0x8EFFu) == (23u | (4u << 9))) {
        for (uint n = 0; n < ROWS * PX; ++n) {
            const float v = x[n];
            const float t = isnan(v) ? v : 1.0f / (1.0f + precise::exp(-v));
            x[n] = t * v;
        }
        return;
    }
    float held[ROWS * PX];
    if ((head & 256u) != 0) {
        for (uint n = 0; n < ROWS * PX; ++n) {
            held[n] = x[n];
        }
    }
    for (uint k = 0; k < count; ++k) {
        const uint at_word = base + 1 + 4 * k;
        const uint op = chain_is_fixed ? (chain_fixed_op(k) | (g.w[at_word] & 0x3000u)) : g.w[at_word];
        const uint code = op & 255u;
        if (code == 1u) {
            for (uint n = 0; n < ROWS * PX; ++n) {
                x[n] = (x[n] > 0.0f || isnan(x[n])) ? x[n] : 0.0f;
            }
        } else if (code == 2u) {
            for (uint n = 0; n < ROWS * PX; ++n) {
                x[n] = isnan(x[n]) ? x[n] : 1.0f / (1.0f + precise::exp(-x[n]));
            }
        } else if (code == 3u) {
            const float alpha = as_type<float>(g.w[at_word + 2]), beta = as_type<float>(g.w[at_word + 3]);
            for (uint n = 0; n < ROWS * PX; ++n) {
                const float v = alpha * x[n] + beta;
                const float t = (v > 1.0f || isnan(v)) ? 1.0f : v;
                x[n] = t > 0.0f ? t : 0.0f;
            }
        } else if (code == 13u) {
            // Clip: g_unary's expression, a missing bound written as an infinity
            const float lo = as_type<float>(g.w[at_word + 2]), hi = as_type<float>(g.w[at_word + 3]);
            for (uint n = 0; n < ROWS * PX; ++n) {
                float r = x[n];
                if (!isnan(r)) {
                    if (r < lo) {
                        r = lo;
                    }
                    if (r > hi) {
                        r = hi;
                    }
                }
                x[n] = r;
            }
        } else if (code < 20u) {
            for (uint n = 0; n < ROWS * PX; ++n) {
                x[n] = chain_unary(code, x[n]);
            }
        } else {
            // The operation's other operand for every value first, then the operation over them all. One
            // scalar is read once a thread and a convolution's per-channel operand once a row of the
            // thread's values (a column outside the result takes the row's value too: it is not stored).
            const uint mode = (op >> 9) & 7u;
            float y[ROWS * PX];
            if (mode == 4u) {
                for (uint n = 0; n < ROWS * PX; ++n) {
                    y[n] = held[n];
                }
            } else {
                const uint p1 = g.w[at_word + 2], p2 = g.w[at_word + 3];
                device const float *side =
                    src_ptr(arena, outputs, weights, inputs, (op >> 12) & 3u, g.w[at_word + 1]);
                if (mode == 1u) {
                    const float one = side[0];
                    for (uint n = 0; n < ROWS * PX; ++n) {
                        y[n] = one;
                    }
                } else if (mode == 3u && p1 == span.plane && p2 == span.m) {
                    for (uint r = 0; r < ROWS; ++r) {
                        const float of_row = side[span.ch0 + r * span.ch_step];
                        for (uint p = 0; p < PX; ++p) {
                            y[r * PX + p] = of_row;
                        }
                    }
                } else {
                    for (uint r = 0; r < ROWS; ++r) {
                        // element `at` of the result is (at / p1) % p2 of a mode 3 side: divided once a
                        // row, then counted along it
                        const uint at = span.at0 + r * span.at_step;
                        uint inner = mode == 3u ? at % p1 : 0u, outer = mode == 3u ? (at / p1) % p2 : 0u;
                        for (uint p = 0; p < PX; ++p) {
                            const uint i = mode == 0u ? at + p : mode == 2u ? (at + p) % p1 : outer;
                            y[r * PX + p] = p < span.live ? side[i] : 0.0f;
                            if (mode == 3u && ++inner == p1) {
                                inner = 0;
                                outer = outer + 1 == p2 ? 0 : outer + 1;
                            }
                        }
                    }
                }
            }
            const bool stream_is_a = ((op >> 8) & 1u) != 0;
            if (code == 21u) {
                for (uint n = 0; n < ROWS * PX; ++n) {
                    x[n] = stream_is_a ? x[n] + y[n] : y[n] + x[n];
                }
            } else if (code == 22u) {
                for (uint n = 0; n < ROWS * PX; ++n) {
                    x[n] = stream_is_a ? x[n] - y[n] : y[n] - x[n];
                }
            } else if (code == 23u) {
                for (uint n = 0; n < ROWS * PX; ++n) {
                    x[n] = stream_is_a ? x[n] * y[n] : y[n] * x[n];
                }
            } else {
                for (uint n = 0; n < ROWS * PX; ++n) {
                    x[n] = stream_is_a ? x[n] / y[n] : y[n] / x[n];
                }
            }
        }
        if ((op & (1u << 15)) != 0) {
            for (uint n = 0; n < ROWS * PX; ++n) {
                held[n] = x[n];
            }
        }
    }
}

// Conv-11 on NCHW f32. w: 0/1 destination, 2/3 x, 4/5 w, 6/7 bias, 8 has_bias, 9 n, 10 c, 11 h, 12 w,
// 13 m, 14 c per group, 15 kh, 16 kw, 17 ho, 18 wo, 19 sh, 20 sw, 21 pad top, 22 pad left,
// 23 dilation h, 24 dilation w, 25 outputs per group, 26 total.
// This is the REFERENCE kernel (one thread per output value): the engine no longer dispatches it, the
// tests run it beside `g_conv_tiled` and demand the same bits.
kernel void g_conv_ref(GRAPH_ARGS) {
    if (id >= g.w[26]) {
        return;
    }
    const uint n = g.w[9], c = g.w[10], h = g.w[11], width = g.w[12], m = g.w[13], cg = g.w[14];
    const uint kh = g.w[15], kw = g.w[16], ho = g.w[17], wo = g.w[18];
    const uint ox = id % wo;
    const uint oy = (id / wo) % ho;
    const uint co = (id / (wo * ho)) % m;
    const uint batch = id / (wo * ho * m);
    device const float *x = SRC(2, 3);
    device const float *w = SRC(4, 5);
    const uint first_input = (co / g.w[25]) * cg;
    const int row_start = int(oy * g.w[19]) - int(g.w[21]);
    const int col_start = int(ox * g.w[20]) - int(g.w[22]);
    float acc = 0.0f;
    for (uint channel = 0; channel < cg; ++channel) {
        device const float *plane = x + ulong((batch * c + first_input + channel)) * h * width;
        device const float *filter = w + ulong(co * cg + channel) * kh * kw;
        for (uint i = 0; i < kh; ++i) {
            const int row = row_start + int(i * g.w[23]);
            for (uint j = 0; j < kw; ++j) {
                const int col = col_start + int(j * g.w[24]);
                float value = 0.0f;
                if (row >= 0 && row < int(h) && col >= 0 && col < int(width)) {
                    value = OPERAND(plane[row * int(width) + col]);
                }
                acc += value * OPERAND(filter[i * kw + j]);
            }
        }
    }
    if (g.w[8] != 0) {
        acc += SRC(6, 7)[co];
    }
    DST(0, 1)[id] = acc;
    (void)n;
}

// Conv-11 register tile: one thread computes CO output channels by PX consecutive output columns of
// one row, so each loaded weight serves PX outputs and each loaded input CO outputs. Every output
// still adds its products one at a time in g_conv_ref's order (channel, kernel row, kernel column;
// contraction is off for the file) and takes its bias last, so the bits are g_conv_ref's. The host
// dispatches it only when the CO channels of a tile share a group (outputs per group % CO == 0).
// Same words as g_conv_ref; the thread count is n * (m / CO) * ho * ceil(wo / PX).
// The `_chained` instantiation (CHAINED) runs the chain of words 31..63 (chain_values) on the tile's values
// before it stores them; the plain one is the kernel without it. Every tile has both.
template <uint CO, uint PX, bool CHAINED>
kernel void g_conv_tiled(GRAPH_ARGS) {
    const uint c = g.w[10], h = g.w[11], width = g.w[12], m = g.w[13], cg = g.w[14];
    const uint kh = g.w[15], kw = g.w[16], ho = g.w[17], wo = g.w[18];
    const uint sw = g.w[20], dh = g.w[23], dw = g.w[24];
    const uint blocks_x = (wo + PX - 1) / PX;
    const uint blocks_m = m / CO;
    if (id >= g.w[9] * blocks_m * ho * blocks_x) {
        return;
    }
    const uint xb = id % blocks_x;
    const uint oy = (id / blocks_x) % ho;
    const uint cb = (id / (blocks_x * ho)) % blocks_m;
    const uint batch = id / (blocks_x * ho * blocks_m);
    const uint ox0 = xb * PX;
    const uint co0 = cb * CO;
    device const float *x = SRC(2, 3);
    device const float *w = SRC(4, 5);
    const uint first_input = (co0 / g.w[25]) * cg;
    const int row_start = int(oy * g.w[19]) - int(g.w[21]);
    int col_start[PX];
    for (uint p = 0; p < PX; ++p) {
        col_start[p] = int((ox0 + p) * sw) - int(g.w[22]);
    }
    float acc[CO][PX];
    for (uint k = 0; k < CO; ++k) {
        for (uint p = 0; p < PX; ++p) {
            acc[k][p] = 0.0f;
        }
    }
    const uint taps = kh * kw;
    for (uint channel = 0; channel < cg; ++channel) {
        device const float *plane = x + ulong((batch * c + first_input + channel)) * h * width;
        device const float *filter = w + ulong(co0 * cg + channel) * taps;
        for (uint i = 0; i < kh; ++i) {
            const int row = row_start + int(i * dh);
            const bool row_in = row >= 0 && row < int(h);
            device const float *line = plane + row * int(width);
            for (uint j = 0; j < kw; ++j) {
                float wv[CO];
                for (uint k = 0; k < CO; ++k) {
                    wv[k] = OPERAND(filter[ulong(k) * cg * taps + i * kw + j]);
                }
                for (uint p = 0; p < PX; ++p) {
                    const int col = col_start[p] + int(j * dw);
                    float value = 0.0f;
                    if (row_in && col >= 0 && col < int(width)) {
                        value = OPERAND(line[col]);
                    }
                    for (uint k = 0; k < CO; ++k) {
                        acc[k][p] += value * wv[k];
                    }
                }
            }
        }
    }
    device float *out = DST(0, 1);
    if (CHAINED) {
        // The chain of this convolution's epilogue (words 31..63, chain_values) on the tile's values.
        float v[CO * PX];
        for (uint k = 0; k < CO; ++k) {
            const float bias = g.w[8] != 0 ? SRC(6, 7)[co0 + k] : 0.0f;
            for (uint p = 0; p < PX; ++p) {
                v[k * PX + p] = g.w[8] != 0 ? acc[k][p] + bias : acc[k][p];
            }
        }
        const uint first = ((batch * m + co0) * ho + oy) * wo + ox0;
        const ChainSpan span{first, ho * wo, co0, 1, wo - ox0, ho * wo, m};
        chain_values<CO, PX>(g, 31, v, span, arena, outputs, weights, inputs);
        for (uint k = 0; k < CO; ++k) {
            for (uint p = 0; p < PX; ++p) {
                if (ox0 + p < wo) {
                    out[first + k * ho * wo + p] = v[k * PX + p];
                }
            }
        }
        return;
    }
    for (uint k = 0; k < CO; ++k) {
        const uint co = co0 + k;
        if (g.w[8] != 0) {
            const float bias = SRC(6, 7)[co];
            for (uint p = 0; p < PX; ++p) {
                acc[k][p] += bias;
            }
        }
        for (uint p = 0; p < PX; ++p) {
            if (ox0 + p < wo) {
                out[((ulong(batch) * m + co) * ho + oy) * wo + ox0 + p] = acc[k][p];
            }
        }
    }
}

#define GRAPH_ARGS_TYPES \
    device uchar *, device uchar *, device const uchar *, device const uchar *, device const uint *, \
    constant G &, uint
template [[host_name("g_conv_c8p4")]] kernel void g_conv_tiled<8, 4, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c8p4_chained")]] kernel void g_conv_tiled<8, 4, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c8p2")]] kernel void g_conv_tiled<8, 2, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c8p2_chained")]] kernel void g_conv_tiled<8, 2, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c4p4")]] kernel void g_conv_tiled<4, 4, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c4p4_chained")]] kernel void g_conv_tiled<4, 4, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c4p2")]] kernel void g_conv_tiled<4, 2, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c4p2_chained")]] kernel void g_conv_tiled<4, 2, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c4p1")]] kernel void g_conv_tiled<4, 1, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c4p1_chained")]] kernel void g_conv_tiled<4, 1, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c2p4")]] kernel void g_conv_tiled<2, 4, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c2p4_chained")]] kernel void g_conv_tiled<2, 4, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c2p2")]] kernel void g_conv_tiled<2, 2, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c2p2_chained")]] kernel void g_conv_tiled<2, 2, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c2p1")]] kernel void g_conv_tiled<2, 1, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c2p1_chained")]] kernel void g_conv_tiled<2, 1, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p8")]] kernel void g_conv_tiled<1, 8, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p8_chained")]] kernel void g_conv_tiled<1, 8, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p4")]] kernel void g_conv_tiled<1, 4, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p4_chained")]] kernel void g_conv_tiled<1, 4, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p2")]] kernel void g_conv_tiled<1, 2, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p2_chained")]] kernel void g_conv_tiled<1, 2, true>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p1")]] kernel void g_conv_tiled<1, 1, false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_c1p1_chained")]] kernel void g_conv_tiled<1, 1, true>(GRAPH_ARGS_TYPES);

// A Conv-11 whose plane is one position (a 1x1 kernel, no padding, input and output planes 1x1: the reduce and
// the expand of a squeeze-and-excitation block) as the row product it is: out[n][co] = sum over c of
// x[n][first + c] * w[co][c] + bias[co], one thread an output. The products are added one at a time in channel
// order from 0.0 (four are multiplied side by side, then added in order; contraction is off for the file) and
// the bias last: g_conv_ref's order, so the bits are the register tiles'. Words as g_conv_ref; the thread count
// is n * m. `g_conv_row_chained` runs the chain of words 31..63 (chain_values) on the value before it is stored.
template <bool CHAINED>
kernel void g_conv_row(GRAPH_ARGS) {
    const uint c = g.w[10], m = g.w[13], cg = g.w[14];
    if (id >= g.w[9] * m) {
        return;
    }
    const uint co = id % m;
    const uint batch = id / m;
    device const float *x = SRC(2, 3) + ulong(batch) * c + (co / g.w[25]) * cg;
    device const float *w = SRC(4, 5) + ulong(co) * cg;
    float acc = 0.0f;
    uint k = 0;
    for (; k + 4 <= cg; k += 4) {
        const float4 p = float4(OPERAND(x[k]), OPERAND(x[k + 1]), OPERAND(x[k + 2]), OPERAND(x[k + 3])) *
                         float4(OPERAND(w[k]), OPERAND(w[k + 1]), OPERAND(w[k + 2]), OPERAND(w[k + 3]));
        acc += p.x;
        acc += p.y;
        acc += p.z;
        acc += p.w;
    }
    for (; k < cg; ++k) {
        acc += OPERAND(x[k]) * OPERAND(w[k]);
    }
    float v = g.w[8] != 0 ? acc + SRC(6, 7)[co] : acc;
    if (CHAINED) {
        const ChainSpan span{batch * m + co, 0, co, 0, 1, 1, m};
        chain_values<1, 1>(g, 31, &v, span, arena, outputs, weights, inputs);
    }
    DST(0, 1)[id] = v;
}

template [[host_name("g_conv_row")]] kernel void g_conv_row<false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_row_chained")]] kernel void g_conv_row<true>(GRAPH_ARGS_TYPES);

// Pointwise Conv-11 (1x1, stride 1, no padding, one group) as a matrix product on the matrix units:
// out[n][co][p] = sum over c of w[co][c] * x[n][c][p] + bias[co], p over the h * w positions. The sum is
// not in the reference's order (Conv is held to its dot bound, not to the bit). One threadgroup is eight
// SIMD groups in a 4 (co) by 2 (p) arrangement of 16 by 16 tiles: 64 outputs channels by 32 positions;
// co and p are multiples of 16, c of 8. w as g_conv, 27: tiles over p, 28: tiles over co.
template <bool CHAINED>
kernel void g_conv_pw(GRAPH_ARGS) {
    const uint group = id / 256;
    const uint simd = (id % 256) / 32;
    const uint lane = id % 32;
    const uint c = g.w[10], m = g.w[13], positions = g.w[11] * g.w[12];
    const uint tiles_p = g.w[27], tiles_m = g.w[28];
    const uint tile_p = group % tiles_p;
    const uint tile_m = (group / tiles_p) % tiles_m;
    const uint batch = group / (tiles_p * tiles_m);
    const uint co0 = tile_m * 64 + (simd % 4) * 16;
    const uint p0 = tile_p * 32 + (simd / 4) * 16;
    if (batch >= g.w[9] || co0 >= m || p0 >= positions) {
        return;
    }
    device const float *x = SRC(2, 3) + ulong(batch) * c * positions;
    device const float *w = SRC(4, 5);
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    uint k = 0;
    // Sixteen channels a turn: all eight operand tiles are loaded before the first product, so the
    // loads of the second half are in flight while the first half multiplies (the order of the sum
    // is the same as eight at a time).
    for (; k + 16 <= c; k += 16) {
        simdgroup_float8x8 a[2][2], b[2][2];
        for (uint h = 0; h < 2; ++h) {
            OPERAND_LOAD(a[h][0], w + ulong(co0) * c + k + 8 * h, c);
            OPERAND_LOAD(a[h][1], w + ulong(co0 + 8) * c + k + 8 * h, c);
            OPERAND_LOAD(b[h][0], x + ulong(k + 8 * h) * positions + p0, positions);
            OPERAND_LOAD(b[h][1], x + ulong(k + 8 * h) * positions + p0 + 8, positions);
        }
        for (uint h = 0; h < 2; ++h) {
            for (uint i = 0; i < 2; ++i) {
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[h][i], b[h][j], acc[i][j]);
                }
            }
        }
    }
    for (; k < c; k += 8) {
        simdgroup_float8x8 a[2], b[2];
        OPERAND_LOAD(a[0], w + ulong(co0) * c + k, c);
        OPERAND_LOAD(a[1], w + ulong(co0 + 8) * c + k, c);
        OPERAND_LOAD(b[0], x + ulong(k) * positions + p0, positions);
        OPERAND_LOAD(b[1], x + ulong(k) * positions + p0 + 8, positions);
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 2; ++j) {
                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
            }
        }
    }
    device float *out = DST(0, 1) + ulong(batch) * m * positions;
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], out + ulong(co0 + 8 * i) * positions + p0 + 8 * j, positions);
        }
    }
    // The chained kernel (`g_conv_pw_chained`) runs the chain of words 31..63 (chain_values): a
    // lane rereads its eight elements as the bias pass does, takes the bias, runs the chain and stores the
    // results over them (the host gives the chain's result no byte a thread of this step reads).
    if (CHAINED) {
        simdgroup_barrier(mem_flags::mem_device);
        device const float *bias = SRC(6, 7);
        // Lane l holds the elements l + 32 n (n < 8): row co0 + l / 16 + 2 n, column p0 + l % 16.
        const uint row0 = co0 + lane / 16, column = p0 + lane % 16;
        float v[8];
        for (uint n = 0; n < 8; ++n) {
            const float stored = out[ulong(row0 + 2 * n) * positions + column];
            v[n] = g.w[8] != 0 ? stored + bias[row0 + 2 * n] : stored;
        }
        const ChainSpan span{(batch * m + row0) * positions + column, 2 * positions, row0, 2, 1, positions, m};
        chain_values<8, 1>(g, 31, v, span, arena, outputs, weights, inputs);
        for (uint n = 0; n < 8; ++n) {
            out[ulong(row0 + 2 * n) * positions + column] = v[n];
        }
    } else if (g.w[8] != 0) {
        simdgroup_barrier(mem_flags::mem_device);
        device const float *bias = SRC(6, 7);
        for (uint e = lane; e < 256; e += 32) {
            const uint row = co0 + e / 16;
            out[ulong(row) * positions + p0 + e % 16] += bias[row];
        }
    }
}

template [[host_name("g_conv_pw")]] kernel void g_conv_pw<false>(GRAPH_ARGS_TYPES);
template [[host_name("g_conv_pw_chained")]] kernel void g_conv_pw<true>(GRAPH_ARGS_TYPES);

// A 1-D Conv-11 (kernel 1 by kw, one group, stride 1, height 1) as the same matrix product with the taps
// folded into the sum: out[co][p] = sum over (c, j) of w[co][c][j] * x[c][p + j * dilation - pad], the
// weights read as the matrix [m][cg * kw] they are and the input as the matrix [cg * kw][p] of shifted
// rows (zero outside the signal). Both are staged in threadgroup memory, 16 of the folded k at a time.
// Held to Conv's dot bound, not to the bit. w as g_conv_pw; the extents m and wo are multiples of 16.
kernel void g_conv_tap(GRAPH_ARGS) {
    threadgroup float a_tile[64][16];
    threadgroup float b_tile[16][32];
    const uint group = id / 256;
    const uint t = id % 256;
    const uint simd = t / 32;
    const uint lane = t % 32;
    const uint c_total = g.w[10], width = g.w[12], m = g.w[13], cg = g.w[14], kw = g.w[16], wo = g.w[18];
    const uint pad = g.w[22], dilation = g.w[24];
    const uint tiles_p = g.w[27], tiles_m = g.w[28];
    const uint tile_p = group % tiles_p;
    const uint tile_m = (group / tiles_p) % tiles_m;
    const uint batch = group / (tiles_p * tiles_m);
    const uint co_base = tile_m * 64, p_base = tile_p * 32;
    const uint co0 = co_base + (simd % 4) * 16;
    const uint p0 = p_base + (simd / 4) * 16;
    const bool active = batch < g.w[9] && co0 < m && p0 < wo;
    const uint depth = cg * kw;
    device const float *x = SRC(2, 3) + ulong(batch) * c_total * width;
    device const float *w = SRC(4, 5);
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint k0 = 0; k0 < depth; k0 += 16) {
        for (uint e = t; e < 64 * 16; e += 256) {
            const uint r = e / 16, c = e % 16;
            const uint co = co_base + r, kk = k0 + c;
            a_tile[r][c] = (co < m && kk < depth) ? w[ulong(co) * depth + kk] : 0.0f;
        }
        for (uint e = t; e < 16 * 32; e += 256) {
            const uint r = e / 32, c = e % 32;
            const uint kk = k0 + r, p = p_base + c;
            float v = 0.0f;
            if (kk < depth && p < wo) {
                const int col = int(p) + int((kk % kw) * dilation) - int(pad);
                if (col >= 0 && col < int(width)) {
                    v = x[ulong(kk / kw) * width + col];
                }
            }
            b_tile[r][c] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active) {
            for (uint half_step = 0; half_step < 2; ++half_step) {
                simdgroup_float8x8 a[2], b[2];
                const uint row = (simd % 4) * 16, col = (simd / 4) * 16;
                OPERAND_LOAD(a[0], &a_tile[row][half_step * 8], 16);
                OPERAND_LOAD(a[1], &a_tile[row + 8][half_step * 8], 16);
                OPERAND_LOAD(b[0], &b_tile[half_step * 8][col], 32);
                OPERAND_LOAD(b[1], &b_tile[half_step * 8][col + 8], 32);
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!active) {
        return;
    }
    device float *out = DST(0, 1) + ulong(batch) * m * wo;
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], out + ulong(co0 + 8 * i) * wo + p0 + 8 * j, wo);
        }
    }
    if (g.w[8] != 0) {
        simdgroup_barrier(mem_flags::mem_device);
        device const float *bias = SRC(6, 7);
        for (uint e = lane; e < 256; e += 32) {
            const uint row = co0 + e / 16;
            out[ulong(row) * wo + p0 + e % 16] += bias[row];
        }
    }
}

// A Conv-11 of one group at stride 1 and dilation 1 as a matrix product on the matrix units, its operands
// loaded where they lie: out[co][oy][ox] = sum over (tap, c) of wt[co][tap][c] * x[c][oy + ky - pad top]
// [ox + kx - pad left] + bias[co]. `wt` is the filter with the taps outermost, [m][kh * kw][c] (word 29
// of the tap weights, buffer 6; a 1x1 kernel's filter is that already and is read at word 4/5), so eight
// channels of one tap are eight neighbours in it, and
// eight channels of the input at eight neighbouring columns of one row are a strided tile of x. c is a
// multiple of 8 under a 1x1 kernel; m and wo are any extents the host's rule admits
// (`conv_on_the_matrix_units`). Under a 3x3 kernel c may be a count that is no multiple of 8: the filter's copy holds a
// tap's channels in whole blocks of eight with zeros after the last channel, and the channels past the last
// whole block are gathered into the threadgroup's memory with zeros after them, so the block's padding is
// zero times zero (a padded zero against a value read where it lies could meet an infinity and form a NaN
// the definition never forms).
//
// A SIMD group answers one cell: 16 output channels by 16 columns of one output row, as two by two tiles
// of eight. A tile that would pass the last channel or the last column starts eight before it instead,
// and a thread stores only the elements of its cell's own 16 by 16: every element is stored once, by the
// cell it lies in.
//
// A tap whose row lies on the padding is skipped. A tap whose columns pass a row's end by one (the
// padding's column) is summed apart, in a pass of its own that reads both tiles one column inward: a
// cell runs up to three passes over the same accumulators (the taps inside the row, those past its left
// end, those past its right end), and an element's value is the first pass's sum, then the left pass's
// one column apart, then the right pass's, then the bias (and the chain of words 31..63 in
// `g_conv_mu_chained`). The order of an element's sum is a function of the convolution's shape and the
// element's column alone. It is not the reference's order: held to Conv's dot bound, not to the bit.
// w as g_conv, 27: cells a row, 28: cells over co.
template <bool CHAINED>
kernel void g_conv_mu(GRAPH_ARGS, device const uchar *taps [[buffer(6)]]) {
    threadgroup float sums[8][3][256];
    threadgroup float tail[8][128];
    const uint simd = (id % 256) / 32;
    const uint lane = id % 32;
    const uint cell = id / 32;
    const uint c = g.w[10], h = g.w[11], width = g.w[12], m = g.w[13];
    const uint kh = g.w[15], kw = g.w[16], ho = g.w[17], wo = g.w[18];
    const uint pad_top = g.w[21], pad_left = g.w[22];
    const uint cells_x = g.w[27], cells_m = g.w[28];
    const uint cx = cell % cells_x;
    const uint oy = (cell / cells_x) % ho;
    const uint cm = (cell / (cells_x * ho)) % cells_m;
    const uint batch = cell / (cells_x * ho * cells_m);
    if (batch >= g.w[9]) {
        return;
    }
    // the filter's copy holds a tap's channels in whole blocks of eight
    const uint held = (c + 7) / 8 * 8;
    const uint depth = kh * kw * held;
    const uint plane = h * width;
    const uint co_cell = cm * 16, ox_cell = cx * 16;
    const uint co_tile[2] = {min(co_cell, m - 8), min(co_cell + 8, m - 8)};
    const uint ox_tile[2] = {min(ox_cell, wo - 8), min(ox_cell + 8, wo - 8)};
    device const float *x = SRC(2, 3) + ulong(batch) * c * plane;
    device const float *wt = kh * kw == 1 ? SRC(4, 5) : (device const float *)(taps + g.w[29]);
    // The pass a tap is summed in: 0 inside the row, 1 past its left end, 2 past its right end.
    const bool has_left = ox_tile[0] < pad_left;
    const bool has_right = ox_tile[1] + kw - 1 + 8 > width + pad_left;
    for (uint pass = 0; pass < 3; ++pass) {
        if ((pass == 1 && !has_left) || (pass == 2 && !has_right)) {
            continue;
        }
        const int inward = pass == 1 ? 1 : (pass == 2 ? -1 : 0);
        simdgroup_float8x8 acc[2][2];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 2; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        for (uint ky = 0; ky < kh; ++ky) {
            const int iy = int(oy + ky) - int(pad_top);
            if (iy < 0 || iy >= int(h)) {
                continue;
            }
            for (uint kx = 0; kx < kw; ++kx) {
                const uint of_tap = ox_tile[0] + kx < pad_left ? 1u
                    : (ox_tile[1] + kx + 8 > width + pad_left ? 2u : 0u);
                if (of_tap != pass) {
                    continue;
                }
                device const float *wk = wt + (ky * kw + kx) * held;
                device const float *row = x + uint(iy) * width + kx - pad_left + inward;
                for (uint c0 = 0; c0 + 8 <= c; c0 += 8) {
                    simdgroup_float8x8 a[2], b[2];
                    OPERAND_LOAD(a[0], wk + ulong(co_tile[0]) * depth + c0, depth);
                    OPERAND_LOAD(a[1], wk + ulong(co_tile[1]) * depth + c0, depth);
                    OPERAND_LOAD(b[0], row + ulong(c0) * plane + ox_tile[0], plane);
                    OPERAND_LOAD(b[1], row + ulong(c0) * plane + ox_tile[1], plane);
                    for (uint i = 0; i < 2; ++i) {
                        for (uint j = 0; j < 2; ++j) {
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                        }
                    }
                }
                if (c % 8 != 0) {
                    // The channels past the last whole block: gathered with zeros after them (the
                    // filter's copy holds zeros there too), so the block adds exact zeros.
                    const uint c0 = c - c % 8;
                    for (uint e = lane; e < 128; e += 32) {
                        const uint ch = c0 + (e % 64) / 8;
                        tail[simd][e] = ch < c ? row[ulong(ch) * plane + ox_tile[e / 64] + e % 8] : 0.0f;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    simdgroup_float8x8 a[2], b[2];
                    OPERAND_LOAD(a[0], wk + ulong(co_tile[0]) * depth + c0, depth);
                    OPERAND_LOAD(a[1], wk + ulong(co_tile[1]) * depth + c0, depth);
                    OPERAND_LOAD(b[0], &tail[simd][0], 8);
                    OPERAND_LOAD(b[1], &tail[simd][64], 8);
                    for (uint i = 0; i < 2; ++i) {
                        for (uint j = 0; j < 2; ++j) {
                            simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 2; ++j) {
                simdgroup_store(acc[i][j], &sums[simd][pass][128 * i + 8 * j], 16);
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float *out = DST(0, 1) + ulong(batch) * m * ho * wo;
    device const float *bias = SRC(6, 7);
    // Lane l holds the elements l + 32 n (n < 8) of the 16 by 16: row (l + 32 n) / 16, column l % 16.
    const uint j = (lane % 16) / 8;
    const uint ox = ox_tile[j] + lane % 8;
    if (ox < ox_cell + 8 * j) {
        return;
    }
    // Where the side passes hold this column: the left pass's tiles lie one output column to the right
    // of the cell's, the right pass's one to the left; the column a row's end leaves out has none.
    const uint none = 16;
    uint from_left = none, from_right = none;
    if (has_left && ox >= 1) {
        from_left = ox - 1 >= ox_tile[1] ? 8 + (ox - 1 - ox_tile[1]) : ox - 1 - ox_tile[0];
    }
    if (has_right && ox + 1 < wo) {
        from_right = ox + 1 >= ox_tile[1] ? 8 + (ox + 1 - ox_tile[1]) : ox + 1 - ox_tile[0];
    }
    // The taps this element's window has on the padding (a 2-D kernel alone has any): the reference
    // multiplies the padding's zeros by the filter, so a filter value that is not finite there makes
    // the output a NaN. The word after a filter's tap weights names such taps for each output channel.
    uint on_padding = 0;
    for (uint ky = 0; ky < kh; ++ky) {
        const int iy = int(oy + ky) - int(pad_top);
        for (uint kx = 0; kx < kw; ++kx) {
            const int ix = int(ox + kx) - int(pad_left);
            if (iy < 0 || iy >= int(h) || ix < 0 || ix >= int(width)) {
                on_padding |= 1u << (ky * kw + kx);
            }
        }
    }
    device const uint *not_finite = (device const uint *)(wt + ulong(m) * depth);
    for (uint n = 0; n < 8; ++n) {
        const uint r = (lane + 32 * n) / 16;
        const uint i = r / 8;
        const uint co = co_tile[i] + r % 8;
        if (co < co_cell + 8 * i) {
            continue;
        }
        float v = sums[simd][0][lane + 32 * n];
        if (on_padding != 0 && (padding_nan(not_finite[co]) & on_padding) != 0) {
            v = as_type<float>(0x7FC00000u);
        }
        if (from_left != none) {
            v = v + sums[simd][1][r * 16 + from_left];
        }
        if (from_right != none) {
            v = v + sums[simd][2][r * 16 + from_right];
        }
        if (g.w[8] != 0) {
            v = v + bias[co];
        }
        const uint at = (co * ho + oy) * wo + ox;
        if (CHAINED) {
            const ChainSpan span{batch * m * ho * wo + at, 0, co, 0, 1, ho * wo, m};
            chain_values<1, 1>(g, 31, &v, span, arena, outputs, weights, inputs);
        }
        out[at] = v;
    }
}

template [[host_name("g_conv_mu")]] kernel void g_conv_mu<false>(GRAPH_ARGS_TYPES, device const uchar *);
template [[host_name("g_conv_mu_chained")]] kernel void g_conv_mu<true>(GRAPH_ARGS_TYPES, device const uchar *);

// g_conv_mu for a 3x3 kernel at stride 2 (`conv_strided_on_the_matrix_units`): the same cells of 16
// output channels by 16 columns of one output row. A matrix unit loads eight neighbours and a stride
// leaves none, so the cell's SIMD group gathers each block (eight input channels by the cell's 16
// columns, every second column of the input, a column on the padding a zero) into the threadgroup's
// memory and loads its two tiles from there. One pass over the taps inside the rows: an element's
// value is its blocks' sum in tap order, then the bias (and the chain of words 31..63 in
// `g_conv_mu_s2_chained`). The order is a function of the convolution's shape and the element alone;
// it is not the reference's: held to Conv's dot bound, not to the bit. A zero times a filter value
// that is not finite is a NaN, as the reference's padding gives; the word after the tap weights says
// the same for a tap whose row lies on the padding, which is skipped. Words as g_conv_mu.
template <bool CHAINED>
kernel void g_conv_mu_s2(GRAPH_ARGS, device const uchar *taps [[buffer(6)]]) {
    threadgroup float sums[8][256];
    threadgroup float gathered[8][128];
    const uint simd = (id % 256) / 32;
    const uint lane = id % 32;
    const uint cell = id / 32;
    const uint c = g.w[10], h = g.w[11], width = g.w[12], m = g.w[13];
    const uint kh = g.w[15], kw = g.w[16], ho = g.w[17], wo = g.w[18];
    const uint sy = g.w[19], sx = g.w[20];
    const uint pad_top = g.w[21], pad_left = g.w[22];
    const uint cells_x = g.w[27], cells_m = g.w[28];
    const uint cx = cell % cells_x;
    const uint oy = (cell / cells_x) % ho;
    const uint cm = (cell / (cells_x * ho)) % cells_m;
    const uint batch = cell / (cells_x * ho * cells_m);
    if (batch >= g.w[9]) {
        return;
    }
    const uint depth = kh * kw * c;
    const uint plane = h * width;
    const uint co_cell = cm * 16, ox_cell = cx * 16;
    const uint co_tile[2] = {min(co_cell, m - 8), min(co_cell + 8, m - 8)};
    const uint ox_tile[2] = {min(ox_cell, wo - 8), min(ox_cell + 8, wo - 8)};
    device const float *x = SRC(2, 3) + ulong(batch) * c * plane;
    device const float *wt = (device const float *)(taps + g.w[29]);
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint ky = 0; ky < kh; ++ky) {
        const int iy = int(oy * sy + ky) - int(pad_top);
        if (iy < 0 || iy >= int(h)) {
            continue;
        }
        for (uint kx = 0; kx < kw; ++kx) {
            device const float *wk = wt + (ky * kw + kx) * c;
            for (uint c0 = 0; c0 < c; c0 += 8) {
                for (uint n = 0; n < 4; ++n) {
                    const uint e = lane + 32 * n;
                    const uint q = e % 16;
                    const uint ox = ox_tile[q / 8] + q % 8;
                    const int ix = int(ox * sx + kx) - int(pad_left);
                    float v = 0.0f;
                    if (ix >= 0 && ix < int(width)) {
                        v = x[ulong(c0 + e / 16) * plane + uint(iy) * width + uint(ix)];
                    }
                    gathered[simd][e] = v;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 a[2], b[2];
                OPERAND_LOAD(a[0], wk + ulong(co_tile[0]) * depth + c0, depth);
                OPERAND_LOAD(a[1], wk + ulong(co_tile[1]) * depth + c0, depth);
                OPERAND_LOAD(b[0], &gathered[simd][0], 16);
                OPERAND_LOAD(b[1], &gathered[simd][8], 16);
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], &sums[simd][128 * i + 8 * j], 16);
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device float *out = DST(0, 1) + ulong(batch) * m * ho * wo;
    device const float *bias = SRC(6, 7);
    const uint j = (lane % 16) / 8;
    const uint ox = ox_tile[j] + lane % 8;
    if (ox < ox_cell + 8 * j) {
        return;
    }
    uint on_padding = 0;
    for (uint ky = 0; ky < kh; ++ky) {
        const int iy = int(oy * sy + ky) - int(pad_top);
        for (uint kx = 0; kx < kw; ++kx) {
            const int ix = int(ox * sx + kx) - int(pad_left);
            if (iy < 0 || iy >= int(h) || ix < 0 || ix >= int(width)) {
                on_padding |= 1u << (ky * kw + kx);
            }
        }
    }
    device const uint *not_finite = (device const uint *)(wt + ulong(m) * depth);
    for (uint n = 0; n < 8; ++n) {
        const uint r = (lane + 32 * n) / 16;
        const uint i = r / 8;
        const uint co = co_tile[i] + r % 8;
        if (co < co_cell + 8 * i) {
            continue;
        }
        float v = sums[simd][lane + 32 * n];
        if (on_padding != 0 && (padding_nan(not_finite[co]) & on_padding) != 0) {
            v = as_type<float>(0x7FC00000u);
        }
        if (g.w[8] != 0) {
            v = v + bias[co];
        }
        const uint at = (co * ho + oy) * wo + ox;
        if (CHAINED) {
            const ChainSpan span{batch * m * ho * wo + at, 0, co, 0, 1, ho * wo, m};
            chain_values<1, 1>(g, 31, &v, span, arena, outputs, weights, inputs);
        }
        out[at] = v;
    }
}

template [[host_name("g_conv_mu_s2")]] kernel void g_conv_mu_s2<false>(GRAPH_ARGS_TYPES, device const uchar *);
template [[host_name("g_conv_mu_s2_chained")]] kernel void g_conv_mu_s2<true>(GRAPH_ARGS_TYPES, device const uchar *);

// g_conv_mu for a convolution of few cells and long sums (`conv_cells_are_split`, the shape alone): a
// SIMD group a cell leaves the device idle there, so a threadgroup answers ONE cell and its eight SIMD
// groups each sum an eighth of the blocks (a tap's eight input channels), block t = tap * blocks + block
// going to group t % 8. The partial sums meet in the threadgroup's memory and an element's value is the
// inside pass's eight partials in the order of the groups, then the left pass's, then the right pass's,
// then the bias (and the chain of words 31..63 in `g_conv_mu_split_chained`). Held to Conv's dot bound,
// as g_conv_mu. Words as g_conv_mu.
template <bool CHAINED>
kernel void g_conv_mu_split(GRAPH_ARGS, device const uchar *taps [[buffer(6)]]) {
    threadgroup float sums[8][3][256];
    threadgroup float tail[8][128];
    const uint part = (id % 256) / 32;
    const uint cell = id / 256;
    const uint c = g.w[10], h = g.w[11], width = g.w[12], m = g.w[13];
    const uint kh = g.w[15], kw = g.w[16], ho = g.w[17], wo = g.w[18];
    const uint pad_top = g.w[21], pad_left = g.w[22];
    const uint cells_x = g.w[27], cells_m = g.w[28];
    const uint cx = cell % cells_x;
    const uint oy = (cell / cells_x) % ho;
    const uint cm = (cell / (cells_x * ho)) % cells_m;
    const uint batch = cell / (cells_x * ho * cells_m);
    if (batch >= g.w[9]) {
        return;
    }
    const uint held = (c + 7) / 8 * 8;
    const uint depth = kh * kw * held;
    const uint plane = h * width;
    const uint blocks = held / 8;
    const uint co_cell = cm * 16, ox_cell = cx * 16;
    const uint co_tile[2] = {min(co_cell, m - 8), min(co_cell + 8, m - 8)};
    const uint ox_tile[2] = {min(ox_cell, wo - 8), min(ox_cell + 8, wo - 8)};
    device const float *x = SRC(2, 3) + ulong(batch) * c * plane;
    device const float *wt = kh * kw == 1 ? SRC(4, 5) : (device const float *)(taps + g.w[29]);
    const bool has_left = ox_tile[0] < pad_left;
    const bool has_right = ox_tile[1] + kw - 1 + 8 > width + pad_left;
    for (uint pass = 0; pass < 3; ++pass) {
        simdgroup_float8x8 acc[2][2];
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 2; ++j) {
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
        if (!((pass == 1 && !has_left) || (pass == 2 && !has_right))) {
            const int inward = pass == 1 ? 1 : (pass == 2 ? -1 : 0);
            for (uint ky = 0; ky < kh; ++ky) {
                const int iy = int(oy + ky) - int(pad_top);
                if (iy < 0 || iy >= int(h)) {
                    continue;
                }
                for (uint kx = 0; kx < kw; ++kx) {
                    const uint of_tap = ox_tile[0] + kx < pad_left ? 1u
                        : (ox_tile[1] + kx + 8 > width + pad_left ? 2u : 0u);
                    if (of_tap != pass) {
                        continue;
                    }
                    const uint tap = ky * kw + kx;
                    device const float *wk = wt + tap * held;
                    device const float *row = x + uint(iy) * width + kx - pad_left + inward;
                    // this group's blocks of the tap: t = tap * blocks + block, t % 8 == part
                    const uint first = (part + 8 - (tap * blocks) % 8) % 8;
                    for (uint block = first; block < blocks; block += 8) {
                        const uint c0 = block * 8;
                        simdgroup_float8x8 a[2], b[2];
                        OPERAND_LOAD(a[0], wk + ulong(co_tile[0]) * depth + c0, depth);
                        OPERAND_LOAD(a[1], wk + ulong(co_tile[1]) * depth + c0, depth);
                        if (c0 + 8 <= c) {
                            OPERAND_LOAD(b[0], row + ulong(c0) * plane + ox_tile[0], plane);
                            OPERAND_LOAD(b[1], row + ulong(c0) * plane + ox_tile[1], plane);
                        } else {
                            // the channels past the last whole block, gathered with zeros after them
                            for (uint e = id % 32; e < 128; e += 32) {
                                const uint ch = c0 + (e % 64) / 8;
                                tail[part][e] =
                                    ch < c ? row[ulong(ch) * plane + ox_tile[e / 64] + e % 8] : 0.0f;
                            }
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                            OPERAND_LOAD(b[0], &tail[part][0], 8);
                            OPERAND_LOAD(b[1], &tail[part][64], 8);
                        }
                        for (uint i = 0; i < 2; ++i) {
                            for (uint j = 0; j < 2; ++j) {
                                simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                            }
                        }
                        if (c0 + 8 > c) {
                            simdgroup_barrier(mem_flags::mem_threadgroup);
                        }
                    }
                }
            }
        }
        for (uint i = 0; i < 2; ++i) {
            for (uint j = 0; j < 2; ++j) {
                simdgroup_store(acc[i][j], &sums[part][pass][128 * i + 8 * j], 16);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *out = DST(0, 1) + ulong(batch) * m * ho * wo;
    device const float *bias = SRC(6, 7);
    // Thread e of the threadgroup holds element e of the 16 by 16: row e / 16, column e % 16.
    const uint e = id % 256;
    const uint r = e / 16;
    const uint i = r / 8, j = (e % 16) / 8;
    const uint co = co_tile[i] + r % 8;
    const uint ox = ox_tile[j] + e % 8;
    if (ox < ox_cell + 8 * j || co < co_cell + 8 * i) {
        return;
    }
    const uint none = 16;
    uint from_left = none, from_right = none;
    if (has_left && ox >= 1) {
        from_left = ox - 1 >= ox_tile[1] ? 8 + (ox - 1 - ox_tile[1]) : ox - 1 - ox_tile[0];
    }
    if (has_right && ox + 1 < wo) {
        from_right = ox + 1 >= ox_tile[1] ? 8 + (ox + 1 - ox_tile[1]) : ox + 1 - ox_tile[0];
    }
    uint on_padding = 0;
    for (uint ky = 0; ky < kh; ++ky) {
        const int iy = int(oy + ky) - int(pad_top);
        for (uint kx = 0; kx < kw; ++kx) {
            const int ix = int(ox + kx) - int(pad_left);
            if (iy < 0 || iy >= int(h) || ix < 0 || ix >= int(width)) {
                on_padding |= 1u << (ky * kw + kx);
            }
        }
    }
    device const uint *not_finite = (device const uint *)(wt + ulong(m) * depth);
    float v = 0.0f;
    for (uint p = 0; p < 8; ++p) {
        v = v + sums[p][0][e];
    }
    if (on_padding != 0 && (padding_nan(not_finite[co]) & on_padding) != 0) {
        v = as_type<float>(0x7FC00000u);
    }
    if (from_left != none) {
        for (uint p = 0; p < 8; ++p) {
            v = v + sums[p][1][r * 16 + from_left];
        }
    }
    if (from_right != none) {
        for (uint p = 0; p < 8; ++p) {
            v = v + sums[p][2][r * 16 + from_right];
        }
    }
    if (g.w[8] != 0) {
        v = v + bias[co];
    }
    const uint at = (co * ho + oy) * wo + ox;
    if (CHAINED) {
        const ChainSpan span{batch * m * ho * wo + at, 0, co, 0, 1, ho * wo, m};
        chain_values<1, 1>(g, 31, &v, span, arena, outputs, weights, inputs);
    }
    out[at] = v;
}

template [[host_name("g_conv_mu_split")]] kernel void g_conv_mu_split<false>(GRAPH_ARGS_TYPES, device const uchar *);
template [[host_name("g_conv_mu_split_chained")]] kernel void g_conv_mu_split<true>(GRAPH_ARGS_TYPES, device const uchar *);

// g_conv_mu_s2 for a convolution of few cells, split as g_conv_mu_split: a threadgroup answers one cell
// and SIMD group `part` gathers and sums the blocks t = tap * blocks + block with t % 8 == part; an
// element's value is the eight partial sums in the order of the groups, then the bias.
template <bool CHAINED>
kernel void g_conv_mu_s2_split(GRAPH_ARGS, device const uchar *taps [[buffer(6)]]) {
    threadgroup float sums[8][256];
    threadgroup float gathered[8][128];
    const uint part = (id % 256) / 32;
    const uint lane = id % 32;
    const uint cell = id / 256;
    const uint c = g.w[10], h = g.w[11], width = g.w[12], m = g.w[13];
    const uint kh = g.w[15], kw = g.w[16], ho = g.w[17], wo = g.w[18];
    const uint sy = g.w[19], sx = g.w[20];
    const uint pad_top = g.w[21], pad_left = g.w[22];
    const uint cells_x = g.w[27], cells_m = g.w[28];
    const uint cx = cell % cells_x;
    const uint oy = (cell / cells_x) % ho;
    const uint cm = (cell / (cells_x * ho)) % cells_m;
    const uint batch = cell / (cells_x * ho * cells_m);
    if (batch >= g.w[9]) {
        return;
    }
    const uint depth = kh * kw * c;
    const uint plane = h * width;
    const uint blocks = c / 8;
    const uint co_cell = cm * 16, ox_cell = cx * 16;
    const uint co_tile[2] = {min(co_cell, m - 8), min(co_cell + 8, m - 8)};
    const uint ox_tile[2] = {min(ox_cell, wo - 8), min(ox_cell + 8, wo - 8)};
    device const float *x = SRC(2, 3) + ulong(batch) * c * plane;
    device const float *wt = (device const float *)(taps + g.w[29]);
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    for (uint ky = 0; ky < kh; ++ky) {
        const int iy = int(oy * sy + ky) - int(pad_top);
        if (iy < 0 || iy >= int(h)) {
            continue;
        }
        for (uint kx = 0; kx < kw; ++kx) {
            const uint tap = ky * kw + kx;
            device const float *wk = wt + tap * c;
            const uint first = (part + 8 - (tap * blocks) % 8) % 8;
            for (uint block = first; block < blocks; block += 8) {
                const uint c0 = block * 8;
                for (uint n = 0; n < 4; ++n) {
                    const uint e = lane + 32 * n;
                    const uint q = e % 16;
                    const uint ox = ox_tile[q / 8] + q % 8;
                    const int ix = int(ox * sx + kx) - int(pad_left);
                    float v = 0.0f;
                    if (ix >= 0 && ix < int(width)) {
                        v = x[ulong(c0 + e / 16) * plane + uint(iy) * width + uint(ix)];
                    }
                    gathered[part][e] = v;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                simdgroup_float8x8 a[2], b[2];
                OPERAND_LOAD(a[0], wk + ulong(co_tile[0]) * depth + c0, depth);
                OPERAND_LOAD(a[1], wk + ulong(co_tile[1]) * depth + c0, depth);
                OPERAND_LOAD(b[0], &gathered[part][0], 16);
                OPERAND_LOAD(b[1], &gathered[part][8], 16);
                for (uint i = 0; i < 2; ++i) {
                    for (uint j = 0; j < 2; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 2; ++j) {
            simdgroup_store(acc[i][j], &sums[part][128 * i + 8 * j], 16);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float *out = DST(0, 1) + ulong(batch) * m * ho * wo;
    device const float *bias = SRC(6, 7);
    // Thread e of the threadgroup holds element e of the 16 by 16: row e / 16, column e % 16.
    const uint e = id % 256;
    const uint r = e / 16;
    const uint i = r / 8, j = (e % 16) / 8;
    const uint co = co_tile[i] + r % 8;
    const uint ox = ox_tile[j] + e % 8;
    if (ox < ox_cell + 8 * j || co < co_cell + 8 * i) {
        return;
    }
    uint on_padding = 0;
    for (uint ky = 0; ky < kh; ++ky) {
        const int iy = int(oy * sy + ky) - int(pad_top);
        for (uint kx = 0; kx < kw; ++kx) {
            const int ix = int(ox * sx + kx) - int(pad_left);
            if (iy < 0 || iy >= int(h) || ix < 0 || ix >= int(width)) {
                on_padding |= 1u << (ky * kw + kx);
            }
        }
    }
    device const uint *not_finite = (device const uint *)(wt + ulong(m) * depth);
    float v = 0.0f;
    for (uint p = 0; p < 8; ++p) {
        v = v + sums[p][e];
    }
    if (on_padding != 0 && (padding_nan(not_finite[co]) & on_padding) != 0) {
        v = as_type<float>(0x7FC00000u);
    }
    if (g.w[8] != 0) {
        v = v + bias[co];
    }
    const uint at = (co * ho + oy) * wo + ox;
    if (CHAINED) {
        const ChainSpan span{batch * m * ho * wo + at, 0, co, 0, 1, ho * wo, m};
        chain_values<1, 1>(g, 31, &v, span, arena, outputs, weights, inputs);
    }
    out[at] = v;
}

template [[host_name("g_conv_mu_s2_split")]] kernel void g_conv_mu_s2_split<false>(GRAPH_ARGS_TYPES, device const uchar *);
template [[host_name("g_conv_mu_s2_split_chained")]] kernel void g_conv_mu_s2_split<true>(GRAPH_ARGS_TYPES, device const uchar *);

// MaxPool-8 on NCHW f32 (a NaN in the window gives NaN). w: 0/1 destination, 2/3 x, 4 planes (n * c),
// 5 h, 6 w, 7 ho, 8 wo, 9 kh, 10 kw, 11 sh, 12 sw, 13 pad top, 14 pad left, 15 total.
kernel void g_maxpool(GRAPH_ARGS) {
    if (id >= g.w[15]) {
        return;
    }
    const uint h = g.w[5], width = g.w[6], ho = g.w[7], wo = g.w[8], kh = g.w[9], kw = g.w[10];
    const uint ox = id % wo;
    const uint oy = (id / wo) % ho;
    const uint plane_index = id / (wo * ho);
    device const float *plane = SRC(2, 3) + ulong(plane_index) * h * width;
    const int row_start = int(oy * g.w[11]) - int(g.w[13]);
    const int col_start = int(ox * g.w[12]) - int(g.w[14]);
    float best = -INFINITY;
    bool nan = false;
    for (uint i = 0; i < kh; ++i) {
        const int row = row_start + int(i);
        if (row < 0 || row >= int(h)) {
            continue;
        }
        for (uint j = 0; j < kw; ++j) {
            const int col = col_start + int(j);
            if (col < 0 || col >= int(width)) {
                continue;
            }
            const float value = plane[row * int(width) + col];
            if (isnan(value)) {
                nan = true;
            } else if (value > best) {
                best = value;
            }
        }
    }
    DST(0, 1)[id] = nan ? NAN : best;
}

// The linear Resize of a plane (profile version 8; the host's taps, `tenta_schedule::graph::resize_linear_axis`), one
// result element a thread: (a00 * wx0 + a01 * wx1) * wy0 + (a10 * wx0 + a11 * wx1) * wy1, each product and each sum
// one binary32 rounding (the file contracts nothing), the first tap's term the left operand of every sum. w: 0/1
// destination, 2/3 source, 6 result rows, 7 result columns, 8 a source plane's elements, 9 total, 10 the taps of the
// result rows in geometry (four words a row: the first tap's element offset, already a row of the source's width, the
// second's, the first weight's bits, the second's), 11 the taps of the result columns (the same four words, offsets
// in elements).
// A product and a sum that answer their first NaN operand, quieted, as the host's binary32 does (the Apple GPU's own
// arithmetic answers one NaN whatever its operands carry); a NaN they make of numbers is the device's.
inline float resize_product(float a, float w) {
    return isnan(a) ? as_type<float>(as_type<uint>(a) | 0x00400000u) : a * w;
}
inline float resize_sum(float a, float b) {
    return isnan(a) ? a : (isnan(b) ? b : a + b);
}

kernel void g_resize_linear(GRAPH_ARGS) {
    if (id >= g.w[9]) {
        return;
    }
    const uint columns = g.w[7];
    const uint per_plane = g.w[6] * columns;
    const uint plane = id / per_plane;
    const uint at = id - plane * per_plane;
    const uint row = at / columns;
    const uint column = at - row * columns;
    device const uint *y = geometry + g.w[10] + 4u * row;
    device const uint *x = geometry + g.w[11] + 4u * column;
    device const float *src = SRC(2, 3) + plane * g.w[8];
    const float wx0 = as_type<float>(x[2]);
    const float wx1 = as_type<float>(x[3]);
    const float upper = resize_sum(resize_product(src[y[0] + x[0]], wx0), resize_product(src[y[0] + x[1]], wx1));
    const float lower = resize_sum(resize_product(src[y[1] + x[0]], wx0), resize_product(src[y[1] + x[1]], wx1));
    DST(0, 1)[id] = resize_sum(resize_product(upper, as_type<float>(y[2])), resize_product(lower, as_type<float>(y[3])));
}

// One element a thread, read through per-axis offset maps: element i of the result has the
// multi-index (i_0 .. i_{r-1}) over the result extents, and reads the source at the sum of
// geometry[map_k + i_k]. w: 0/1 destination, 2/3 source a, 4/5 source b, 6 rank, 7 total, 8 op
// (0 copy of a, 1 a + b, 2 a - b, 3 a * b, 4 a / b), 9..16 extents, 17..24 map starts of a,
// 25..32 map starts of b, 33..40 map starts of the destination (read when w[42] is 1: the result
// goes to w[43] + the sum of its maps, a scatter, as a Concat operand needs; otherwise to the
// thread's own index), 41 the element offset added to a's index.
kernel void g_map(GRAPH_ARGS) {
    if (id >= g.w[7]) {
        return;
    }
    const uint rank = g.w[6];
    uint rest = id;
    uint a_at = g.w[41], b_at = 0, d_at = g.w[43];
    for (uint k = rank; k > 0; --k) {
        const uint axis = k - 1;
        const uint extent = g.w[9 + axis];
        const uint index = rest % extent;
        rest /= extent;
        if (g.w[44] != 0) {
            // 44: the maps are strides (the axes were merged on the host), not tables.
            a_at += index * g.w[17 + axis];
            b_at += index * g.w[25 + axis];
        } else {
            a_at += geometry[g.w[17 + axis] + index];
            b_at += geometry[g.w[25 + axis] + index];
        }
        if (g.w[42] != 0) {
            d_at += geometry[g.w[33 + axis] + index];
        }
    }
    const float a = SRC(2, 3)[a_at];
    float r;
    switch (g.w[8]) {
        case 0: r = a; break;
        case 1: r = a + SRC(4, 5)[b_at]; break;
        case 2: r = a - SRC(4, 5)[b_at]; break;
        case 3: r = a * SRC(4, 5)[b_at]; break;
        case 5: {
            const float slope = SRC(4, 5)[b_at];
            r = a < 0.0f ? slope * a : a;
            break;
        }
        case 6:
            ((device uchar *)DST(0, 1))[g.w[42] != 0 ? d_at : id] = a == SRC(4, 5)[b_at] ? 1 : 0;
            return;
        default: r = a / SRC(4, 5)[b_at]; break;
    }
    DST(0, 1)[g.w[42] != 0 ? d_at : id] = r;
}

// Elementwise on one operand. w: 0/1 destination, 2/3 source, 4 count, 5 op (0 copy, 1 Relu,
// 2 Sigmoid, 3 HardSigmoid with alpha in w[6] and beta in w[7] as f32 bits, 4 Sqrt, 5 x * x, 6 Erf, 7 Tanh, 8 Sin, 9 Cos, 10 Exp, 11 Reciprocal, 12 Softplus,
// 13 Clip with the bounds in w[6] (lo) and w[7] (hi) as f32 bits and w[8] bit 0 'has lo', bit 1 'has hi', 14 fill with the f32 bits in w[6],
// 15 a constant list read from the geometry at w[6]; both ignore the source).
kernel void g_unary(GRAPH_ARGS) {
    if (id >= g.w[4]) {
        return;
    }
    const float x = SRC(2, 3)[id];
    float r;
    switch (g.w[5]) {
        case 0: r = x; break;
        case 1: r = (x > 0.0f || isnan(x)) ? x : 0.0f; break;
        case 3: {
            const float v = as_type<float>(g.w[6]) * x + as_type<float>(g.w[7]);
            const float t = (v > 1.0f || isnan(v)) ? 1.0f : v;
            r = t > 0.0f ? t : 0.0f;
            break;
        }
        case 4: r = precise::sqrt(x); break;
        case 5: r = x * x; break;
        case 6: r = tenta_erf(x); break;
        case 7: r = precise::tanh(x); break;
        case 8: r = precise::sin(x); break;
        case 9: r = precise::cos(x); break;
        case 10: r = precise::exp(x); break;
        case 11: r = 1.0f / x; break;
        case 12: {
            float t = precise::exp(x);
            float u = 1.0f + t;
            r = x > 38.0f ? x : (u == 1.0f ? t : precise::log(u) * (t / (u - 1.0f)));
            break;
        }
        case 13: {
            r = x;
            if (!isnan(x)) {
                if ((g.w[8] & 1) != 0 && x < as_type<float>(g.w[6])) {
                    r = as_type<float>(g.w[6]);
                }
                if ((g.w[8] & 2) != 0 && r > as_type<float>(g.w[7])) {
                    r = as_type<float>(g.w[7]);
                }
            }
            break;
        }
        case 14: r = as_type<float>(g.w[6]); break;
        case 15: r = as_type<float>(geometry[g.w[6] + id]); break;
        default: r = isnan(x) ? x : 1.0f / (1.0f + precise::exp(-x)); break;
    }
    DST(0, 1)[id] = r;
}

// A chain of elementwise operations, CHAIN_RUN consecutive elements a thread (`graph_engine::chain::CHAIN_RUN`). w: 0/1 destination, 2/3 stream source,
// 4 count, the chain block (chain_values) at 6.
#define CHAIN_RUN 4u
kernel void g_chain(GRAPH_ARGS) {
    const uint total = g.w[4], at = id * CHAIN_RUN;
    if (at >= total) {
        return;
    }
    const uint live = min(CHAIN_RUN, total - at);
    device const float *stream = SRC(2, 3);
    float x[CHAIN_RUN];
    for (uint p = 0; p < CHAIN_RUN; ++p) {
        x[p] = p < live ? stream[at + p] : 0.0f;
    }
    chain_values<1, CHAIN_RUN>(g, 6, x, ChainSpan{at, 0, 0, 0, live, 0, 0}, arena, outputs, weights, inputs);
    device float *out = DST(0, 1);
    for (uint p = 0; p < live; ++p) {
        out[at + p] = x[p];
    }
}

// The byte input (ADR-0045 amendment of 2026-11-30, decision 7): a tensor of bytes [N, C, H, W] through a
// table of 256 f32 a channel the host computed, `table[c * 256 + byte]` for the byte of channel c. The
// table is the load's, among the geometry words (f32 bits). BYTE_RUN consecutive elements a thread
// (`graph_engine::BYTE_RUN`), the channel divided once a thread and counted along them. w: 0/1
// destination, 2/3 the bytes, 4 the table's first geometry word, 6 channels, 7 the plane H * W, 8 the
// element count.
#define BYTE_RUN 8u
kernel void g_byte_table(GRAPH_ARGS) {
    const uint channels = g.w[6], plane = g.w[7], total = g.w[8], at = id * BYTE_RUN;
    if (at >= total) {
        return;
    }
    const device uchar *bytes = (const device uchar *)SRC(2, 3);
    device const uint *table = geometry + g.w[4];
    device float *out = DST(0, 1);
    const uint live = min(BYTE_RUN, total - at);
    uint inner = at % plane, channel = (at / plane) % channels;
    for (uint p = 0; p < live; ++p) {
        out[at + p] = as_type<float>(table[channel * 256u + bytes[at + p]]);
        if (++inner == plane) {
            inner = 0;
            channel = channel + 1 == channels ? 0 : channel + 1;
        }
    }
}

// BatchNormalization-9, inference form, each operation rounded. w: 0/1 destination, 2/3 x, 4/5 scale,
// 6/7 bias, 8/9 mean, 10/11 variance, 12 epsilon bits, 13 channels, 14 plane, 15 total.
kernel void g_batchnorm(GRAPH_ARGS) {
    if (id >= g.w[15]) {
        return;
    }
    const uint c = (id / max(g.w[14], 1u)) % max(g.w[13], 1u);
    const float d = SRC(2, 3)[id] - SRC(8, 9)[c];
    const float t = sqrt(SRC(10, 11)[c] + as_type<float>(g.w[12]));
    const float q = d / t;
    DST(0, 1)[id] = q * SRC(4, 5)[c] + SRC(6, 7)[c];
}

// GlobalAveragePool-1, the serial reference: one thread a plane, the sum in row-major order from +0.0, one
// division. Only the tests build it (graph_gap_tests.rs); the engine does not.
// w: 0/1 destination, 2/3 x, 4 planes, 5 plane size.
kernel void g_gap_serial(GRAPH_ARGS) {
    if (id >= g.w[4]) {
        return;
    }
    device const float *plane = SRC(2, 3) + ulong(id) * g.w[5];
    float sum = 0.0f;
    for (uint i = 0; i < g.w[5]; ++i) {
        sum += plane[i];
    }
    DST(0, 1)[id] = g.w[6] != 0 ? sum : sum / float(g.w[5]);
}

// GlobalAveragePool-1 as a fixed reduction (owner decision 2026-11-05, TF-P02-104: a numerics exception for the Apple
// GPU graph engine). The definition is the single written one in
// evidence/TF-P02-104/graph-globalavgpool-fixed-order-sm86-20261105.md ("Reduction definition"), which the NVIDIA
// kernel and the CPU executor implement too; the AMD kernel still sums one ascending chain (as `g_gap_serial` does), so
// bit equality with it is claimed only once it lands the definition. Apple matches the shared golden file
// (globalavgpool-reduction-golden.txt) except where subnormals enter the sum: this GPU flushes them to zero. All
// binary32 adds and one
// division, so it is the same on every Apple GPU: 256 partials, partial p the ascending-order sum from +0.0 of the elements i with i % 256 == p (empty
// partials stay +0.0); partials 32 w .. 32 w + 31 are warp w's lanes, reduced by the xor-shuffle tree 16, 8, 4, 2, 1;
// the eight warp sums are added left to right; one division by f32(N). One SIMD group does a whole plane here: lane l
// keeps the eight partials 32 w + l (w = 0..7), which are independent chains, then each warp's tree is run on its
// own value, so every addition is the 256-thread kernel's. A function of the plane size only. w: 0/1 destination,
// 2/3 x, 4 planes, 5 plane size, 6 sum only (no division).
kernel void g_gap(GRAPH_ARGS) {
    const uint plane_id = id / 32;
    const uint lane = id % 32;
    if (plane_id >= g.w[4]) {
        return;
    }
    const uint n = g.w[5];
    device const float *plane = SRC(2, 3) + ulong(plane_id) * n;
    float part[8];
    for (uint w = 0; w < 8; ++w) {
        part[w] = 0.0f;
    }
    uint base = 0;
    for (; base + 256 <= n; base += 256) {
        for (uint w = 0; w < 8; ++w) {
            part[w] += plane[base + w * 32 + lane];
        }
    }
    if (base < n) {
        for (uint w = 0; w < 8; ++w) {
            const uint at = base + w * 32 + lane;
            if (at < n) {
                part[w] += plane[at];
            }
        }
    }
    float sum = 0.0f;
    for (uint w = 0; w < 8; ++w) {
        float v = part[w];
        v += simd_shuffle_xor(v, 16);
        v += simd_shuffle_xor(v, 8);
        v += simd_shuffle_xor(v, 4);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 1);
        sum = w == 0 ? v : sum + v;
    }
    if (lane == 0) {
        DST(0, 1)[plane_id] = g.w[6] != 0 ? sum : sum / float(n);
    }
}

// ConvTranspose-11, kernel equal to stride, one group, no padding. w: 0/1 destination, 2/3 x, 4/5 w,
// 6/7 bias, 8 has_bias, 9 c, 10 h, 11 w, 12 m, 13 kh, 14 kw, 15 ho, 16 wo, 17 total.
kernel void g_convt(GRAPH_ARGS) {
    if (id >= g.w[17]) {
        return;
    }
    const uint c_ = g.w[9], h_ = g.w[10], w_ = g.w[11], m_ = g.w[12], kh = g.w[13], kw = g.w[14];
    const uint ho = g.w[15], wo = g.w[16];
    const uint ow = id % wo;
    const uint oh = (id / wo) % ho;
    const uint m = (id / (wo * ho)) % m_;
    const uint n = id / (wo * ho * m_);
    const uint ih = oh / kh, iw = ow / kw, th = oh % kh, tw = ow % kw;
    device const float *x = SRC(2, 3);
    device const float *w = SRC(4, 5);
    float acc = 0.0f;
    for (uint c = 0; c < c_; ++c) {
        const float xv = OPERAND(x[ulong((n * c_ + c) * h_ + ih) * w_ + iw]);
        const float wv = OPERAND(w[ulong((c * m_ + m) * kh + th) * kw + tw]);
        acc += xv * wv;
    }
    if (g.w[8] != 0) {
        acc += SRC(6, 7)[m];
    }
    DST(0, 1)[id] = acc;
}

// ReduceMean over the last axis: one thread a row, the sum ascending from +0.0, one division (none when w[6] is 1: ReduceSum).
// w: 0/1 destination, 2/3 x, 4 rows, 5 extent, 6 sum only.
kernel void g_reduce_mean(GRAPH_ARGS) {
    if (id >= g.w[4]) {
        return;
    }
    device const float *row = SRC(2, 3) + ulong(id) * g.w[5];
    float sum = 0.0f;
    for (uint i = 0; i < g.w[5]; ++i) {
        sum += row[i];
    }
    DST(0, 1)[id] = g.w[6] != 0 ? sum : sum / float(g.w[5]);
}

// ArgMax and ReduceMax over the last axis (ADR-0045 amendment of 2026-11-04): one threadgroup of 256 threads a row. The elements are
// compared as integers (the sign-magnitude order of the bits, both zeros one key), so a device that flushes subnormal operands in
// float compares cannot change an answer: the comparison is exact, and a pick is a copy of one element. Each thread walks its strided
// elements ascending and keeps the first element whose key is strictly larger than what it holds (a NaN never wins); the threads of
// a SIMD group are then merged by key, the lowest index among equal keys, and the eight groups the same way through threadgroup
// memory. Maximum and lowest-index-among-equal are exact in any order, so no summation order is involved. A row of nothing but NaN
// gives index 4294967295 and value negative infinity. w: 0/1 destination, 2/3 x, 4 rows, 5 extent, 6 index (an int64 result) or value.
inline int pick_key(uint bits) {
    const uint magnitude = bits & 0x7FFFFFFFu;
    return (bits >> 31) != 0u ? -int(magnitude) : int(magnitude);
}

struct Pick {
    int key;
    uint bits;
    uint at;
};

inline bool pick_beats(Pick a, Pick b) {
    return a.at != 0xFFFFFFFFu && (b.at == 0xFFFFFFFFu || a.key > b.key || (a.key == b.key && a.at < b.at));
}

kernel void g_pick_row(GRAPH_ARGS) {
    threadgroup Pick staged[8];
    const uint row_id = id / 256;
    const uint local = id % 256;
    const uint lane = local % 32;
    if (row_id >= g.w[4]) {
        return;
    }
    const uint n = g.w[5];
    device const uint *row = (device const uint *)(SRC(2, 3) + ulong(row_id) * n);
    Pick mine = {0, 0xFF800000u, 0xFFFFFFFFu};
    for (uint i = local; i < n; i += 256) {
        const uint bits = row[i];
        if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
            continue;
        }
        const int key = pick_key(bits);
        if (mine.at == 0xFFFFFFFFu || key > mine.key) {
            mine = {key, bits, i};
        }
    }
    Pick top = mine;
    for (uint other = 0; other < 32; ++other) {
        const Pick candidate = {simd_shuffle(mine.key, other), simd_shuffle(mine.bits, other), simd_shuffle(mine.at, other)};
        if (pick_beats(candidate, top)) {
            top = candidate;
        }
    }
    if (lane == 0) {
        staged[local / 32] = top;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (local == 0) {
        Pick best = staged[0];
        for (uint group = 1; group < 8; ++group) {
            if (pick_beats(staged[group], best)) {
                best = staged[group];
            }
        }
        if (g.w[6] != 0) {
            ((device ulong *)DST(0, 1))[row_id] = ulong(best.at);
        } else {
            ((device uint *)DST(0, 1))[row_id] = best.bits;
        }
    }
}

// The thread-a-row softmax: the reference arithmetic `g_softmax` reproduces bit for bit
// (graph_softmax_tests.rs). The engine runs it where rows are many (`softmax_rows_take_a_thread`). One thread a row. The maximum, e = exp(x - max) stored, the sum of the
// e ascending, then each e divided by it. w: 0/1 destination, 2/3 x, 4 rows, 5 extent.
kernel void g_softmax_serial(GRAPH_ARGS) {
    if (id >= g.w[4]) {
        return;
    }
    device const float *row = SRC(2, 3) + ulong(id) * g.w[5];
    device float *out = DST(0, 1) + ulong(id) * g.w[5];
    float m = row[0];
    for (uint i = 1; i < g.w[5]; ++i) {
        if (row[i] > m) {
            m = row[i];
        }
    }
    float sum = 0.0f;
    for (uint i = 0; i < g.w[5]; ++i) {
        const float e = precise::exp(row[i] - m);
        out[i] = e;
        sum += e;
    }
    for (uint i = 0; i < g.w[5]; ++i) {
        out[i] = out[i] / sum;
    }
}


// Softmax over the last axis: one SIMD group (32 lanes) a row, every value the thread-a-row
// `g_softmax_serial`'s, bit for bit. The maximum: each lane takes the maximum of its strided elements
// from row[0] with the same `>` (a NaN never replaces, a NaN row[0] stays), the lanes' are combined with
// the same `>`; a maximum is exact, and a zero of either sign gives the same exp. Each e = exp(x - max)
// is stored by its lane. The sum is then added in element order, ascending, from +0.0: every lane
// receives the stored e of 32 consecutive elements by shuffle and adds them one after another, so the
// accumulator sees the serial kernel's additions in the serial order (all lanes hold the same sum).
// Last, each lane divides its elements. w: 0/1 destination, 2/3 x, 4 rows, 5 extent. 32 threads a row.
kernel void g_softmax(GRAPH_ARGS) {
    const uint row_id = id / 32;
    const uint lane = id % 32;
    if (row_id >= g.w[4]) {
        return;
    }
    const uint n = g.w[5];
    device const float *row = SRC(2, 3) + ulong(row_id) * n;
    device float *out = DST(0, 1) + ulong(row_id) * n;
    float part = row[0];
    for (uint i = lane; i < n; i += 32) {
        if (row[i] > part) {
            part = row[i];
        }
    }
    float m = simd_shuffle(part, 0);
    for (uint k = 1; k < 32; ++k) {
        const float other = simd_shuffle(part, k);
        if (other > m) {
            m = other;
        }
    }
    for (uint i = lane; i < n; i += 32) {
        out[i] = precise::exp(row[i] - m);
    }
    float sum = 0.0f;
    for (uint base = 0; base < n; base += 32) {
        const uint at = base + lane;
        const float e = at < n ? out[at] : 0.0f;
        const uint count = min(32u, n - base);
        for (uint k = 0; k < count; ++k) {
            sum += simd_shuffle(e, k);
        }
    }
    for (uint i = lane; i < n; i += 32) {
        out[i] = out[i] / sum;
    }
}

// MatMul over the last two axes, the batch axes broadcast by per-batch offsets the host built.
// w: 0/1 destination, 2/3 a, 4/5 b, 6 m, 7 n, 8 k, 9 batch offsets of a (geometry index), 10 the same
// for b, 11 total.
kernel void g_matmul(GRAPH_ARGS) {
    if (id >= g.w[11]) {
        return;
    }
    const uint m_ = g.w[6], n_ = g.w[7], k_ = g.w[8];
    const uint n = id % n_;
    const uint m = (id / n_) % m_;
    const uint batch = id / (n_ * m_);
    device const float *a = SRC(2, 3) + geometry[g.w[9] + batch];
    device const float *b = SRC(4, 5) + geometry[g.w[10] + batch];
    float acc = 0.0f;
    for (uint k = 0; k < k_; ++k) {
        acc += OPERAND(a[m * k_ + k]) * OPERAND(b[k * n_ + n]);
    }
    DST(0, 1)[id] = acc;
}

// The same MatMul with the operands staged in threadgroup memory: a tile of 32 rows by 64 columns a
// threadgroup, each of its 256 threads owning 2 by 4 outputs, k walked in steps of 16. Every output is
// still the sum over k ascending of one rounded product added to a running sum from +0.0, so the result
// is the thread-an-output kernel's, bit for bit. w as g_matmul, with 12: the tiles over n, 13: over m.
kernel void g_matmul_tile(GRAPH_ARGS) {
    threadgroup float a_tile[32][16];
    threadgroup float b_tile[16][64];
    const uint group = id / 256;
    const uint t = id % 256;
    const uint m_ = g.w[6], n_ = g.w[7], k_ = g.w[8];
    const uint tile_n = group % g.w[12];
    const uint tile_m = (group / g.w[12]) % g.w[13];
    const uint batch = group / (g.w[12] * g.w[13]);
    device const float *a = SRC(2, 3) + geometry[g.w[9] + batch];
    device const float *b = SRC(4, 5) + geometry[g.w[10] + batch];
    const uint row0 = tile_m * 32, col0 = tile_n * 64;
    const uint ty = t / 16, tx = t % 16;
    float acc[2][4];
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = 0.0f;
        }
    }
    for (uint k0 = 0; k0 < k_; k0 += 16) {
        for (uint e = t; e < 32 * 16; e += 256) {
            const uint r = e / 16, c = e % 16;
            a_tile[r][c] = (row0 + r < m_ && k0 + c < k_) ? OPERAND(a[ulong(row0 + r) * k_ + k0 + c]) : 0.0f;
        }
        for (uint e = t; e < 16 * 64; e += 256) {
            const uint r = e / 64, c = e % 64;
            b_tile[r][c] = (k0 + r < k_ && col0 + c < n_) ? OPERAND(b[ulong(k0 + r) * n_ + col0 + c]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint steps = min(16u, k_ - k0);
        for (uint kk = 0; kk < steps; ++kk) {
            for (uint i = 0; i < 2; ++i) {
                const float av = a_tile[ty * 2 + i][kk];
                for (uint j = 0; j < 4; ++j) {
                    acc[i][j] += av * b_tile[kk][tx * 4 + j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    device float *out = DST(0, 1) + ulong(batch) * m_ * n_;
    for (uint i = 0; i < 2; ++i) {
        for (uint j = 0; j < 4; ++j) {
            const uint row = row0 + ty * 2 + i, col = col0 + tx * 4 + j;
            if (row < m_ && col < n_) {
                out[ulong(row) * n_ + col] = acc[i][j];
            }
        }
    }
}

// A MatMul of one row (m = 1: a classifier's head) as the row product it is: out[c] = sum over k of a[k] * b[k][c],
// a threadgroup a block of eight columns. The threadgroup stages 256 values of the row and of the block's columns in
// threadgroup memory with all of its threads at once, then the block's eight threads add their products from it,
// eight products formed side by side and then added one at a time. Every output is still the sum over k ascending of
// one rounded product added to a running sum from +0.0 (contraction is off for the file), so the result is
// g_matmul's, bit for bit; only the loads and the multiplies leave the chain (one thread an output had waited on each
// load in turn). w as g_matmul, with 12: the column blocks. `g_matmul_row_chained` runs the chain of words 31..63
// (chain_values) on an output's value before it is stored: a Gemm's bias and the activation after it (a classifier's
// head), each the chain kernel's own expression, so the bits are the plain kernel's and then the chain's.
template <bool CHAINED>
kernel void g_matmul_row(GRAPH_ARGS) {
    threadgroup float a_chunk[256];
    threadgroup float b_chunk[256][8];
    const uint group = id / 256;
    const uint t = id % 256;
    const uint n_ = g.w[7], k_ = g.w[8];
    const uint block = group % g.w[12];
    const uint batch = group / g.w[12];
    device const float *a = SRC(2, 3) + geometry[g.w[9] + batch];
    device const float *b = SRC(4, 5) + geometry[g.w[10] + batch];
    const uint col0 = block * 8;
    float acc = 0.0f;
    for (uint k0 = 0; k0 < k_; k0 += 256) {
        const uint steps = min(256u, k_ - k0);
        a_chunk[t] = t < steps ? OPERAND(a[k0 + t]) : 0.0f;
        for (uint e = t; e < 256 * 8; e += 256) {
            const uint r = e / 8, c = e % 8;
            b_chunk[r][c] = (r < steps && col0 + c < n_) ? OPERAND(b[ulong(k0 + r) * n_ + col0 + c]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < 8) {
            uint kk = 0;
            for (; kk + 8 <= steps; kk += 8) {
                float p[8];
                for (uint i = 0; i < 8; ++i) {
                    p[i] = a_chunk[kk + i] * b_chunk[kk + i][t];
                }
                for (uint i = 0; i < 8; ++i) {
                    acc += p[i];
                }
            }
            for (; kk < steps; ++kk) {
                acc += a_chunk[kk] * b_chunk[kk][t];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t < 8 && col0 + t < n_) {
        const uint at = batch * n_ + col0 + t;
        float v = acc;
        if (CHAINED) {
            const ChainSpan span{at, 0, 0, 0, 1, 0, 0};
            chain_values<1, 1>(g, 31, &v, span, arena, outputs, weights, inputs);
        }
        DST(0, 1)[at] = v;
    }
}

template [[host_name("g_matmul_row")]] kernel void g_matmul_row<false>(GRAPH_ARGS_TYPES);
template [[host_name("g_matmul_row_chained")]] kernel void g_matmul_row<true>(GRAPH_ARGS_TYPES);

// AveragePool-11, no padding. w: 0/1 destination, 2/3 x, 4 h, 5 w, 6 ho, 7 wo, 8 kh, 9 kw, 10 sh,
// 11 sw, 12 total.
kernel void g_avgpool(GRAPH_ARGS) {
    if (id >= g.w[12]) {
        return;
    }
    const uint ow = id % g.w[7];
    const uint oh = (id / g.w[7]) % g.w[6];
    const uint plane = id / (g.w[7] * g.w[6]);
    device const float *x = SRC(2, 3) + ulong(plane) * g.w[4] * g.w[5];
    float sum = 0.0f;
    for (uint i = 0; i < g.w[8]; ++i) {
        for (uint j = 0; j < g.w[9]; ++j) {
            sum += x[(oh * g.w[10] + i) * g.w[5] + ow * g.w[11] + j];
        }
    }
    DST(0, 1)[id] = sum / float(g.w[8] * g.w[9]);
}

// Cast between f32 and the byte. w: 0/1 destination, 2/3 source, 4 count, 5 mode (0 f32 to
// bool: nonzero is 1, a NaN is 1; 1 a byte to f32, the byte's value; 2 bool to bool, a byte copy).
kernel void g_cast(GRAPH_ARGS) {
    if (id >= g.w[4]) {
        return;
    }
    if (g.w[5] == 0) {
        const float x = SRC(2, 3)[id];
        ((device uchar *)DST(0, 1))[id] = (x != 0.0f) ? 1 : 0;
    } else if (g.w[5] == 1) {
        const device uchar *bytes = (const device uchar *)SRC(2, 3);
        // the byte's value: 0.0 or 1.0 for a bool, 0.0 to 255.0 for an image's byte
        DST(0, 1)[id] = float(bytes[id]);
    } else {
        ((device uchar *)DST(0, 1))[id] = ((const device uchar *)SRC(2, 3))[id];
    }
}

// Where: cond ? x : y, the three broadcast. w: 0/1 destination, 2/3 cond (bool bytes), 4/5 x, 6/7 y,
// 8 rank, 9 total, 10..17 extents, 18..25 cond maps, 26..33 x maps, 34..41 y maps.
kernel void g_where(GRAPH_ARGS) {
    if (id >= g.w[9]) {
        return;
    }
    uint rest = id, c_at = 0, x_at = 0, y_at = 0;
    for (uint k = g.w[8]; k > 0; --k) {
        const uint axis = k - 1;
        const uint extent = g.w[10 + axis];
        const uint index = rest % extent;
        rest /= extent;
        c_at += geometry[g.w[18 + axis] + index];
        x_at += geometry[g.w[26 + axis] + index];
        y_at += geometry[g.w[34 + axis] + index];
    }
    const device uchar *cond = (const device uchar *)SRC(2, 3);
    DST(0, 1)[id] = cond[c_at] != 0 ? SRC(4, 5)[x_at] : SRC(6, 7)[y_at];
}

// The embedding lookup (Gather-11 on axis 0): one thread an element of the result. An index outside [-rows, rows) gives zeros.
// w: 0/1 destination, 2/3 table, 4/5 int64 indices, 6 rows, 7 row width, 8 total.
kernel void g_embedding(GRAPH_ARGS) {
    if (id >= g.w[8]) {
        return;
    }
    const uint k = id / g.w[7], column = id % g.w[7];
    device const uint *ids = (device const uint *)SRC(4, 5);
    long index = long(ulong(ids[2 * k]) | (ulong(ids[2 * k + 1]) << 32));
    if (index < 0) {
        index += long(g.w[6]);
    }
    DST(0, 1)[id] = (index >= 0 && index < long(g.w[6])) ? SRC(2, 3)[ulong(index) * g.w[7] + column] : 0.0f;
}

// The same normalization with a SIMD group a row (extent up to 1024): the row is staged in threadgroup
// memory by the 32 lanes together, lane 0 adds it up in the reference's order (the sum, then the sum of
// squares, each ascending, from threadgroup memory), and the lanes then normalize its elements
// side by side. Every value is the one the thread-a-row kernel computes. w as g_layernorm, with 12: the
// row count again, which sizes the dispatch (32 threads a row).
kernel void g_layernorm_row(GRAPH_ARGS) {
    threadgroup float staged[8][1024];
    const uint row_id = id / 32;
    const uint lane = id % 32;
    const uint slot = (id % 256) / 32;
    if (row_id >= g.w[10]) {
        return;
    }
    const uint n = g.w[11];
    device const float *row = SRC(2, 3) + ulong(row_id) * n;
    device const float *scale = SRC(4, 5);
    device const float *bias = SRC(6, 7);
    device float *out = DST(0, 1) + ulong(row_id) * n;
    for (uint i = lane; i < n; i += 32) {
        staged[slot][i] = row[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float mean = 0.0f, root = 0.0f;
    if (lane == 0) {
        float sum = 0.0f;
        for (uint i = 0; i < n; ++i) {
            sum += staged[slot][i];
        }
        mean = sum / float(n);
        float squares = 0.0f;
        for (uint i = 0; i < n; ++i) {
            const float d = staged[slot][i] - mean;
            squares += d * d;
        }
        root = precise::sqrt(squares / float(n) + as_type<float>(g.w[9]));
    }
    mean = simd_broadcast(mean, 0);
    root = simd_broadcast(root, 0);
    for (uint i = lane; i < n; i += 32) {
        float y = (staged[slot][i] - mean) / root * scale[i];
        if (g.w[8] != 0) {
            y += bias[i];
        }
        out[i] = y;
    }
}

// LayerNormalization over the last axis: one thread a row, every sum ascending and every operation rounded.
// w: 0/1 destination, 2/3 x, 4/5 scale, 6/7 bias, 8 has bias, 9 epsilon bits, 10 rows, 11 extent.
kernel void g_layernorm(GRAPH_ARGS) {
    if (id >= g.w[10]) {
        return;
    }
    const uint n = g.w[11];
    device const float *row = SRC(2, 3) + ulong(id) * n;
    device const float *scale = SRC(4, 5);
    device const float *bias = SRC(6, 7);
    device float *out = DST(0, 1) + ulong(id) * n;
    float sum = 0.0f;
    for (uint i = 0; i < n; ++i) {
        sum += row[i];
    }
    const float mean = sum / float(n);
    float squares = 0.0f;
    for (uint i = 0; i < n; ++i) {
        const float d = row[i] - mean;
        squares += d * d;
    }
    const float root = precise::sqrt(squares / float(n) + as_type<float>(g.w[9]));
    for (uint i = 0; i < n; ++i) {
        float y = (row[i] - mean) / root * scale[i];
        if (g.w[8] != 0) {
            y += bias[i];
        }
        out[i] = y;
    }
}
