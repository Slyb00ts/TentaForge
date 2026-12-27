// =============================================================================
// File: token_int8.metal
// Description: Int8 activations of one f16 scale a token against a Q4_K plane of one affine run a block (meta's INT8a recipe, Muse Glimmer's serving default): the quantiser, the few-row vector product and the prompt product on the matrix units, each the bits of `tenta_quant::token_int8`.
// Example: compiled after kernels_mpp.metal, whose MPP headers and `nan_max` / `nan_simd_max` it uses.
// =============================================================================

// **The definition** (`tenta_quant::token_int8`, read its module doc): a token's scale `s = f32(f16(max(amax / 127,
// 2^-24)))` (NaN for a NaN anywhere), each code `clamp(rne(x / s), -127, 127)` (0 for a NaN quotient), `A_b` the code
// sum of run `b`; an output `(row, token)` is `acc = +0`, then for every run `b` in K order `acc = fma(ws, f32(S), acc)`,
// `acc = fma(wm, f32(A_b), acc)`, `S` the run's exact integer dot; then `rn(acc * s)`. `ws = d * sc_0` and
// `wm = -(dmin * m_0)` are read off the block's first sub-block: the plane was admitted by
// `tenta_quant::q4_k_plane_runs` at the load (every sub-block the same), so the first is the run's.
//
// **Why every kernel here gives the same bits.** `S` is a sum of integers below 2^22 and every partial sum is an integer
// below 2^24, so it is exact in `f32` and in `int32` in any order: the vector product sums it in `f32` lanes, the matrix
// units in `int32`. The `fma` chain over the runs is the only rounding and every kernel runs it in K order, one
// accumulator an output. The library is compiled in safe math mode, so no `+` here becomes an `fma` or moves.

constant uint TI8_RUN = 256;
constant uint TI8_BLOCK_BYTES = 144;
// the half's least subnormal, 2^-24: the floor of a token's scale
constant float TI8_SCALE_FLOOR = 5.9604644775390625e-8f;

// **`f32(f16(value))` rounded to nearest even**, the bits of `tenta_quant::f32_to_fp16` then `fp16_to_f32` written in
// integer arithmetic, so neither the device's conversion nor its handling of half subnormals can move a scale. A NaN
// never reaches it.
static inline float ti8_round_to_half(float value) {
    const uint bits = as_type<uint>(value);
    const uint sign = bits & 0x80000000u;
    const int exponent = int((bits >> 23) & 0xffu);
    const uint mantissa = bits & 0x7fffffu;
    if (exponent == 0xff) {
        return value;
    }
    const int unbiased = exponent - 127;
    if (unbiased > 15) {
        return as_type<float>(sign | 0x7f800000u);
    }
    uint kept;
    uint dropped;
    uint halfway;
    if (unbiased >= -14) {
        kept = (uint(unbiased + 15) << 10) | (mantissa >> 13);
        dropped = mantissa & 0x1fffu;
        halfway = 0x1000u;
    } else if (unbiased >= -25) {
        const uint width = uint(-unbiased - 1);
        const uint full = mantissa | 0x800000u;
        kept = full >> width;
        dropped = full & ((1u << width) - 1u);
        halfway = 1u << (width - 1u);
    } else {
        return as_type<float>(sign);
    }
    const uint h = (dropped > halfway || (dropped == halfway && (kept & 1u) == 1u)) ? kept + 1u : kept;
    // the half's bits back to f32 (`fp16_to_f32`): a carry into 0x7c00 is the infinity
    const uint e = (h >> 10) & 0x1fu;
    const uint f = h & 0x3ffu;
    if (e == 0x1fu) {
        return as_type<float>(sign | 0x7f800000u);
    }
    if (e == 0u) {
        // a subnormal half: f * 2^-24, exact in f32
        return as_type<float>(sign | as_type<uint>(float(f) * TI8_SCALE_FLOOR));
    }
    return as_type<float>(sign | ((e + 112u) << 23) | (f << 13));
}

// **One value's code under scale `s`**: `clamp(rne(x / s), -127, 127)`, the division correctly rounded, 0 for a NaN.
static inline int ti8_code(float x, float s) {
    const float y = precise::divide(x, s);
    return isnan(y) ? 0 : int(clamp(rint(y), -127.0f, 127.0f));
}

// **A run's `(ws, wm)`** off its block's first sixteen bytes held in a register: `d * sc_0` and `-(dmin * m_0)`, each
// one `f32` rounding as `tenta_quant::q4_k_block_terms` makes it.
static inline float2 ti8_header_terms(uint4 head) {
    const float d = float(as_type<half>(ushort(head.x & 0xffffu)));
    const float dmin = float(as_type<half>(ushort(head.x >> 16)));
    return float2(d * float(head.y & 63u), -(dmin * float(head.z & 63u)));
}

// **A plane's two orders.** The file's: rows of 144-byte blocks, a run's header and then its 128 code bytes. Laid (the
// host's `lay_token_int8`, once a load): tiles of sixteen rows, each a run after a run; a run is its sixteen rows' headers,
// eight bytes each (`d` and `dmin`, then the row's one scale and one minimum), and then their code bytes, one row behind
// another: seventeen lines of 128 bytes. The bytes that repeated the scale and the minimum are left behind the tile,
// unread. A threadgroup of a tile then reads one stream, 136 bytes a row's run where the file's order reads 144.
constant uint TI8_LAID_ROWS = 16;
constant uint TI8_CODE_BYTES = 128;
constant uint TI8_LAID_RUN_BYTES = (TI8_LAID_ROWS + 1) * TI8_CODE_BYTES;

template <bool LAID>
struct Ti8Row {
    device const uchar *codes;
    device const uchar *head;

    static Ti8Row of(device const uchar *weights, uint row, uint runs) {
        if (LAID) {
            device const uchar *tile = weights + ulong(row / TI8_LAID_ROWS) * runs * (TI8_LAID_ROWS * TI8_BLOCK_BYTES);
            const uint own = row % TI8_LAID_ROWS;
            return Ti8Row{tile + (own + 1) * TI8_CODE_BYTES, tile + own * 8};
        }
        device const uchar *first = weights + ulong(row) * runs * TI8_BLOCK_BYTES;
        return Ti8Row{first + 16, first};
    }
    // the 128 code bytes of run `b`
    device const uchar *codes_of(uint b) const {
        return codes + b * (LAID ? TI8_LAID_RUN_BYTES : TI8_BLOCK_BYTES);
    }
    uint4 head_of(uint b) const {
        if (LAID) {
            const uint2 own = *(device const uint2 *)(head + b * TI8_LAID_RUN_BYTES);
            return uint4(own.x, own.y, own.y >> 8, 0u);
        }
        return uint4(*(device const packed_uint4 *)(head + b * TI8_BLOCK_BYTES));
    }
};

struct TokenInt8QuantizeParams {
    uint tokens;
    uint columns;
    // not zero: the split codes of `token_int8_q4k_native` are written behind the pass's codes
    uint split;
};

constant uint TI8_QUANTIZE_THREADS = 256;

// **A row's scale off its largest magnitude** (a NaN kept).
static inline float ti8_scale(float amax) {
    const float raw = precise::divide(amax, 127.0f);
    return isnan(raw) ? raw : ti8_round_to_half(max(raw, TI8_SCALE_FLOOR));
}

// **The largest of every thread's `peak`** (a NaN kept), told to every thread of `simd_groups` SIMD groups.
static inline float ti8_group_peak(float peak, threadgroup float *peaks, uint lane, uint simd_group, uint simd_groups) {
    peak = nan_simd_max(peak);
    if (lane == 0) {
        peaks[simd_group] = peak;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = peaks[0];
    for (uint g = 1; g < simd_groups; ++g) {
        amax = nan_max(amax, peaks[g]);
    }
    return amax;
}

static inline int4 ti8_codes(float4 v, float s) {
    return int4(ti8_code(v.x, s), ti8_code(v.y, s), ti8_code(v.z, s), ti8_code(v.w, s));
}

// **A SIMD group stores run `b` of a token's codes**, a lane its eight (`c0`, `c1`), and the run's exact sum.
//
// **The split codes** (`params.split`): two rows a token of `max(c, 0)` and `max(-c, 0)`, each chunk of 64 in the order
// of a `Q4_K` block's nibbles (byte `j` holds codes `j` and `j + 32`), so the units multiply the file's own bytes. A lane
// and the one 32 codes on hold sixteen neighbours of that order between them: one writes the first row, one the second.
static inline void ti8_store_run(int4 c0, int4 c1, uint b, uint lane, uint token, device char *codes, device int *run_sums,
                                 constant TokenInt8QuantizeParams &params) {
    const uint columns = params.columns;
    device char4 *out = (device char4 *)(codes + ulong(token) * columns + b * TI8_RUN + lane * 8);
    out[0] = char4(c0);
    out[1] = char4(c1);
    if (params.split != 0) {
        const char4 near0 = char4(simd_shuffle_xor(c0, ushort(4)));
        const char4 near1 = char4(simd_shuffle_xor(c1, ushort(4)));
        const bool second = (lane & 4u) != 0;
        const char4 low0 = second ? near0 : char4(c0), high0 = second ? char4(c0) : near0;
        const char4 low1 = second ? near1 : char4(c1), high1 = second ? char4(c1) : near1;
        char4 four[4] = {char4(low0.x, high0.x, low0.y, high0.y), char4(low0.z, high0.z, low0.w, high0.w),
                         char4(low1.x, high1.x, low1.y, high1.y), char4(low1.z, high1.z, low1.w, high1.w)};
        device uchar4 *signs = (device uchar4 *)(codes + ulong(params.tokens) * columns +
                                                 (2 * ulong(token) + (second ? 1 : 0)) * columns + b * TI8_RUN +
                                                 64 * (lane / 8) + 16 * (lane % 4));
        _Pragma("unroll") for (uint i = 0; i < 4; ++i) {
            signs[i] = uchar4(max(second ? -four[i] : four[i], char4(0)));
        }
    }
    const int total = simd_sum(c0.x + c0.y + c0.z + c0.w + c1.x + c1.y + c1.z + c1.w);
    if (lane == 0) {
        run_sums[ulong(token) * (columns / TI8_RUN) + b] = total;
    }
}

// **A token's row quantised** (`quantize_token_int8`): one threadgroup of 256 a token. The row's largest magnitude is
// taken first (a NaN kept), then each SIMD group codes whole runs (`ti8_store_run`).
kernel void token_int8_quantize(device const float *input [[buffer(0)]],
                                device char *codes [[buffer(1)]],
                                device int *run_sums [[buffer(2)]],
                                device float *scales [[buffer(3)]],
                                constant TokenInt8QuantizeParams &params [[buffer(4)]],
                                uint token [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]],
                                uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float peaks[TI8_QUANTIZE_THREADS / 32];
    if (token >= params.tokens) {
        return;
    }
    const uint columns = params.columns;
    device const float *row = input + ulong(token) * columns;
    float peak = 0.0f;
    for (uint at = thread_index * 4; at < columns; at += TI8_QUANTIZE_THREADS * 4) {
        const float4 v = *(device const float4 *)(row + at);
        peak = nan_max(nan_max(peak, abs(v.x)), nan_max(abs(v.y), nan_max(abs(v.z), abs(v.w))));
    }
    const float s = ti8_scale(ti8_group_peak(peak, peaks, lane, simd_group, TI8_QUANTIZE_THREADS / 32));
    const uint runs = columns / TI8_RUN;
    for (uint b = simd_group; b < runs; b += TI8_QUANTIZE_THREADS / 32) {
        device const float4 *at = (device const float4 *)(row + b * TI8_RUN + lane * 8);
        ti8_store_run(ti8_codes(at[0], s), ti8_codes(at[1], s), b, lane, token, codes, run_sums, params);
    }
    if (thread_index == 0) {
        scales[token] = s;
    }
}

// The threads of a sigmoid gate's threadgroup, sixteen SIMD groups of a run each: the widest row it takes is 4,096.
constant uint TI8_GATE_THREADS = 512;

// **`sigmoid_gate_f32` and the quantiser of its rows in one launch**: `values / (1 + e^(-gate))`, then
// `token_int8_quantize`, each code, sum and scale the bits those two give in turn. The gated floats have no other reader
// and are not written: a thread holds its eight between the row's largest magnitude and the codes.
kernel void token_int8_sigmoid_gate(device const float *gate [[buffer(0)]],
                                    device const float *values [[buffer(1)]],
                                    device char *codes [[buffer(2)]],
                                    device int *run_sums [[buffer(3)]],
                                    device float *scales [[buffer(4)]],
                                    constant TokenInt8QuantizeParams &params [[buffer(5)]],
                                    uint token [[threadgroup_position_in_grid]],
                                    uint thread_index [[thread_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]],
                                    uint simd_group [[simdgroup_index_in_threadgroup]]) {
    threadgroup float peaks[TI8_GATE_THREADS / 32];
    if (token >= params.tokens) {
        return;
    }
    const bool holds = simd_group < params.columns / TI8_RUN;
    float4 held[2] = {float4(0.0f), float4(0.0f)};
    float peak = 0.0f;
    if (holds) {
        const ulong at = ulong(token) * params.columns + simd_group * TI8_RUN + lane * 8;
        _Pragma("unroll") for (uint j = 0; j < 2; ++j) {
            const float4 g = *(device const float4 *)(gate + at + 4 * j);
            const float4 v = *(device const float4 *)(values + at + 4 * j) * (1.0f / (1.0f + exp(-g)));
            held[j] = v;
            peak = nan_max(nan_max(peak, abs(v.x)), nan_max(abs(v.y), nan_max(abs(v.z), abs(v.w))));
        }
    }
    const float s = ti8_scale(ti8_group_peak(peak, peaks, lane, simd_group, TI8_GATE_THREADS / 32));
    if (holds) {
        ti8_store_run(ti8_codes(held[0], s), ti8_codes(held[1], s), simd_group, lane, token, codes, run_sums, params);
    }
    if (thread_index == 0) {
        scales[token] = s;
    }
}

// The runs a threadgroup of the two launches below takes, one a SIMD group: a row spreads over many threadgroups, where
// `token_int8_quantize`'s one a token leaves most of the device idle under a pass of few rows.
constant uint TI8_SPREAD_RUNS = 8;

// **`gemma4_silu_gate_f32` with the largest magnitude of every run beside its values** (a NaN kept): `values` the gate's
// own bits, `peaks[token * runs + b]`.
kernel void token_int8_silu_peaks(device const float *gate [[buffer(0)]],
                                  device const float *other [[buffer(1)]],
                                  device float *values [[buffer(2)]],
                                  device float *peaks [[buffer(3)]],
                                  constant TokenInt8QuantizeParams &params [[buffer(4)]],
                                  uint2 group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint runs = params.columns / TI8_RUN;
    const uint b = group.x * TI8_SPREAD_RUNS + simd_group;
    if (b >= runs || group.y >= params.tokens) {
        return;
    }
    const ulong at = ulong(group.y) * params.columns + b * TI8_RUN + lane * 8;
    float peak = 0.0f;
    _Pragma("unroll") for (uint j = 0; j < 2; ++j) {
        const float4 x = *(device const float4 *)(gate + at + 4 * j);
        const float4 v = x / (1.0f + exp(-2.0f * (0.5f * x))) * *(device const float4 *)(other + at + 4 * j);
        *(device float4 *)(values + at + 4 * j) = v;
        peak = nan_max(nan_max(peak, abs(v.x)), nan_max(abs(v.y), nan_max(abs(v.z), abs(v.w))));
    }
    peak = nan_simd_max(peak);
    if (lane == 0) {
        peaks[ulong(group.y) * runs + b] = peak;
    }
}

// **`token_int8_quantize` of rows whose runs' largest magnitudes are known** (`token_int8_silu_peaks`): the same scale,
// codes and sums.
kernel void token_int8_quantize_peaked(device const float *input [[buffer(0)]],
                                       device const float *peaks [[buffer(1)]],
                                       device char *codes [[buffer(2)]],
                                       device int *run_sums [[buffer(3)]],
                                       device float *scales [[buffer(4)]],
                                       constant TokenInt8QuantizeParams &params [[buffer(5)]],
                                       uint2 group [[threadgroup_position_in_grid]],
                                       uint lane [[thread_index_in_simdgroup]],
                                       uint simd_group [[simdgroup_index_in_threadgroup]]) {
    const uint runs = params.columns / TI8_RUN;
    const uint b = group.x * TI8_SPREAD_RUNS + simd_group;
    if (b >= runs || group.y >= params.tokens) {
        return;
    }
    device const float *own = peaks + ulong(group.y) * runs;
    float peak = 0.0f;
    for (uint at = lane; at < runs; at += 32) {
        peak = nan_max(peak, own[at]);
    }
    const float s = ti8_scale(nan_simd_max(peak));
    device const float4 *at = (device const float4 *)(input + ulong(group.y) * params.columns + b * TI8_RUN + lane * 8);
    ti8_store_run(ti8_codes(at[0], s), ti8_codes(at[1], s), b, lane, group.y, codes, run_sums, params);
    if (b == 0 && lane == 0) {
        scales[group.y] = s;
    }
}

struct TokenInt8PostNormParams {
    // the quantiser's words, in its order
    TokenInt8QuantizeParams rows;
    float epsilon;
    float next_epsilon;
};

// The columns a thread of `token_int8_post_norm` holds, and the widest row it takes at 512 threads.
constant uint TI8_NORM_HELD = 16;
constant uint TI8_NORM_COLUMNS = 8192;

// **`gemma4_post_norm_next_f32` and the quantiser of its norm in one launch**: `h += rms(x) * w` into `sum_out`, the next
// norm of that sum, and that norm's codes, every value and code the bits the two give in turn (a thread takes the same
// columns in the same order, the squares are summed over the same threads). The norm's floats have no other reader and
// are not written: its codes go through the threadgroup's memory into the order of the runs.
kernel void token_int8_post_norm(device const float *x [[buffer(0)]],
                                 device const float *weight [[buffer(1)]],
                                 device const float *h [[buffer(2)]],
                                 device float *sum_out [[buffer(3)]],
                                 device const float *next_weight [[buffer(4)]],
                                 device char *codes [[buffer(5)]],
                                 device int *run_sums [[buffer(6)]],
                                 device float *scales [[buffer(7)]],
                                 constant TokenInt8PostNormParams &params [[buffer(8)]],
                                 uint token [[threadgroup_position_in_grid]],
                                 uint thread_index [[thread_index_in_threadgroup]],
                                 uint threads [[threads_per_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint simd_groups [[simdgroups_per_threadgroup]]) {
    threadgroup float partial[32];
    threadgroup char4 coded[TI8_NORM_COLUMNS / 4];
    if (token >= params.rows.tokens) {
        return;
    }
    const uint columns = params.rows.columns;
    const ulong base = ulong(token) * columns;
    float xs[TI8_NORM_HELD];
    float hs[TI8_NORM_HELD];
    float ws[TI8_NORM_HELD];
    float ns[TI8_NORM_HELD];
    float sum = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < TI8_NORM_HELD; ++i) {
        const uint column = thread_index + i * threads;
        if (column < columns) {
            xs[i] = x[base + column];
            hs[i] = h[base + column];
            ws[i] = weight[column];
            ns[i] = next_weight[column];
        }
    }
    _Pragma("unroll") for (uint i = 0; i < TI8_NORM_HELD; ++i) {
        if (thread_index + i * threads < columns) {
            sum += xs[i] * xs[i];
        }
    }
    const float inverse = gemma4_row_inverse(sum, partial, lane, simd_group, simd_groups, columns, params.epsilon);
    float next_sum = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < TI8_NORM_HELD; ++i) {
        const uint column = thread_index + i * threads;
        if (column < columns) {
            const float norm = xs[i] * inverse * ws[i];
            const float value = gemma4_added(hs[i], norm);
            sum_out[base + column] = value;
            hs[i] = value;
            next_sum += value * value;
        }
    }
    const float next_inverse =
        gemma4_row_inverse(next_sum, partial, lane, simd_group, simd_groups, columns, params.next_epsilon);
    float peak = 0.0f;
    _Pragma("unroll") for (uint i = 0; i < TI8_NORM_HELD; ++i) {
        if (thread_index + i * threads < columns) {
            hs[i] = hs[i] * next_inverse * ns[i];
            peak = nan_max(peak, abs(hs[i]));
        }
    }
    const float s = ti8_scale(ti8_group_peak(peak, partial, lane, simd_group, simd_groups));
    threadgroup char *own = (threadgroup char *)coded;
    _Pragma("unroll") for (uint i = 0; i < TI8_NORM_HELD; ++i) {
        const uint column = thread_index + i * threads;
        if (column < columns) {
            own[column] = char(ti8_code(hs[i], s));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint runs = columns / TI8_RUN;
    for (uint b = simd_group; b < runs; b += simd_groups) {
        const uint at = b * (TI8_RUN / 4) + lane * 2;
        ti8_store_run(int4(coded[at]), int4(coded[at + 1]), b, lane, token, codes, run_sums, params.rows);
    }
    if (thread_index == 0) {
        scales[token] = s;
    }
}

// **A run's codes as halves by their bits** (`0x6400 | n` is the half 1024 + n, exact; a code's byte with its sign
// flipped is 128 + c, so `0x6400` over it is 1152 + c): integer-to-float conversions are what the vector product spends
// its time on, and two masks, an `or` and a half subtraction make two values.
struct Ti8WordNibbles {
    half2 low_even;
    half2 low_odd;
    half2 high_even;
    half2 high_odd;
};

static inline Ti8WordNibbles ti8_word_nibbles(uint q) {
    return Ti8WordNibbles{as_type<half2>((q & 0x000F000Fu) | 0x64006400u) - half2(1024.0h),
                          as_type<half2>(((q >> 8) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h),
                          as_type<half2>(((q >> 4) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h),
                          as_type<half2>(((q >> 12) & 0x000F000Fu) | 0x64006400u) - half2(1024.0h)};
}

// **A word's exact dot**: its eight nibbles against their low codes (`low`, the word's four bytes in order) and high
// codes (`high`), each product exact in half (at most 15 x 127 = 1,905 < 2^11) and the eight summed in `f32`: exact
// integers, so the order is free and the sum is the integer dot's.
static inline float ti8_word_dot(Ti8WordNibbles n, uint low, uint high) {
    const uint cl = low ^ 0x80808080u;
    const uint ch = high ^ 0x80808080u;
    const half2 c0 = as_type<half2>((cl & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h);
    const half2 c1 = as_type<half2>(((cl >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h);
    const half2 c2 = as_type<half2>((ch & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h);
    const half2 c3 = as_type<half2>(((ch >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1152.0h);
    const float2 p = float2(n.low_even * c0) + float2(n.low_odd * c1) + float2(n.high_even * c2) +
                     float2(n.high_odd * c3);
    return p.x + p.y;
}

struct TokenInt8ProductParams {
    uint tokens;
    uint rows;
    uint columns;
};

// The SIMD groups of a vector product's threadgroup over the file's order; a laid plane's takes a tile of rows whole.
constant uint TI8_VEC_SIMD_GROUPS = 2;

// **The few-row vector product** (one token, two or three, or up to eight over a narrow plane): `8 G` lanes a weight row, eight lanes
// a run and `G` runs a step (1 or 4: `G` 2 is written and measured no faster; four lanes a run measured slower on every
// shape), so a SIMD group holds `4 / G` rows. A lane reads 16 code bytes of its run's block where the file lays them (32
// codes) and the block's header in one load, makes its nibbles halves once (`ti8_word_nibbles`) and each token's codes
// halves by their bits (`ti8_word_dot`: no integer-to-float conversion, the work this product was bound by; 4 to 33 %
// off every shape against `float4(uchar4)` conversions, the same bits). Each token's dot of a run is summed in `f32`
// (exact integers) over its eight lanes, and every lane of the row then runs the chain over the step's runs in K order, each run's dot and terms read
// from its eight lanes' first. `TB` tokens a threadgroup: the weights are read once for all of them. A token's output
// is the same chain whatever `TB` and `G` are.
template <uint TB, uint G, bool LAID>
kernel void token_int8_q4k_vec(device const uchar *weights [[buffer(0)]],
                               device const char *codes [[buffer(1)]],
                               device const int *run_sums [[buffer(2)]],
                               device const float *scales [[buffer(3)]],
                               device float *output [[buffer(4)]],
                               constant TokenInt8ProductParams &params [[buffer(5)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint lane [[thread_index_in_simdgroup]],
                               uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint ROW_LANES = 8 * G;
    constexpr uint SIMD_ROWS = 32 / ROW_LANES;
    const uint runs = params.columns / TI8_RUN;
    constexpr uint GROUP_ROWS = LAID ? TI8_LAID_ROWS : TI8_VEC_SIMD_GROUPS * SIMD_ROWS;
    const uint wanted = group.x * GROUP_ROWS + simd_group * SIMD_ROWS + lane / ROW_LANES;
    // a lane past the plane reads its last row and writes nothing: its row's shuffles stay whole
    const uint row = min(wanted, params.rows - 1);
    const uint part = (lane % ROW_LANES) / 8;
    const uint first_lane = lane - lane % ROW_LANES;
    const uint piece = lane % 8;
    const uint first_token = group.y * TB;
    const uint count = min(TB, params.tokens - first_token);
    const Ti8Row<LAID> own = Ti8Row<LAID>::of(weights, row, runs);
    // a lane's 16 bytes are half `piece % 2` of chunk `piece / 2`: low codes there, high ones 32 on
    const uint code_at = 64 * (piece / 2) + 16 * (piece % 2);
    float acc[TB];
    _Pragma("unroll") for (uint t = 0; t < TB; ++t) {
        acc[t] = 0.0f;
    }
    for (uint b0 = 0; b0 < runs; b0 += G) {
        // a part past the last run reads the last run and is left out of the chain
        const uint b = min(b0 + part, runs - 1);
        const float2 terms = ti8_header_terms(own.head_of(b));
        const uint4 q = uint4(*(device const packed_uint4 *)(own.codes_of(b) + 16 * piece));
        Ti8WordNibbles nibbles[4];
        _Pragma("unroll") for (uint i = 0; i < 4; ++i) {
            nibbles[i] = ti8_word_nibbles(q[i]);
        }
        _Pragma("unroll") for (uint t = 0; t < TB; ++t) {
            if (t < count) {
                const ulong token = first_token + t;
                device const char *a = codes + token * params.columns + b * TI8_RUN + code_at;
                const uint4 al = *(device const uint4 *)a;
                const uint4 ah = *(device const uint4 *)(a + 32);
                float dot_run = 0.0f;
                _Pragma("unroll") for (uint i = 0; i < 4; ++i) {
                    dot_run += ti8_word_dot(nibbles[i], al[i], ah[i]);
                }
                dot_run += simd_shuffle_xor(dot_run, ushort(4));
                dot_run += simd_shuffle_xor(dot_run, ushort(2));
                dot_run += simd_shuffle_xor(dot_run, ushort(1));
                if (G == 1) {
                    acc[t] = fma(terms.x, dot_run, acc[t]);
                    acc[t] = fma(terms.y, float(run_sums[token * runs + b]), acc[t]);
                } else {
                    _Pragma("unroll") for (uint g = 0; g < G; ++g) {
                        const ushort from = ushort(first_lane + 8 * g);
                        const float dot_g = simd_shuffle(dot_run, from);
                        const float ws = simd_shuffle(terms.x, from);
                        const float wm = simd_shuffle(terms.y, from);
                        if (b0 + g < runs) {
                            acc[t] = fma(ws, dot_g, acc[t]);
                            acc[t] = fma(wm, float(run_sums[token * runs + b0 + g]), acc[t]);
                        }
                    }
                }
            }
        }
    }
    if (lane % ROW_LANES == 0 && wanted < params.rows) {
        _Pragma("unroll") for (uint t = 0; t < TB; ++t) {
            if (t < count) {
                const ulong token = first_token + t;
                output[token * params.rows + row] = acc[t] * scales[token];
            }
        }
    }
}

#define TI8_VEC(name, tb, g, laid)                                                                          \
    template [[host_name(name)]] kernel void token_int8_q4k_vec<tb, g, laid>(                                     \
        device const uchar *weights [[buffer(0)]], device const char *codes [[buffer(1)]],                  \
        device const int *run_sums [[buffer(2)]], device const float *scales [[buffer(3)]],                 \
        device float *output [[buffer(4)]], constant TokenInt8ProductParams &params [[buffer(5)]],          \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],              \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
#define TI8_VEC_WIDTHS(tb)                                                                                  \
    TI8_VEC("token_int8_q4k_vec_t" #tb "_l8", tb, 1, false)                                                 \
    TI8_VEC("token_int8_q4k_vec_t" #tb "_l32", tb, 4, false)                                                \
    TI8_VEC("token_int8_q4k_vec_t" #tb "_l8_laid", tb, 1, true)                                             \
    TI8_VEC("token_int8_q4k_vec_t" #tb "_l32_laid", tb, 4, true)
TI8_VEC_WIDTHS(1)
TI8_VEC_WIDTHS(2)
TI8_VEC_WIDTHS(4)
TI8_VEC_WIDTHS(8)

// a staged weight row: 256 codes and 16 bytes of padding, so the rows a fragment reads fall in different banks
constant uint TI8_STAGED_STRIDE = TI8_RUN + 16;

// **The product on the matrix units**: a threadgroup `BM` tokens by `BN` weight rows, `BM / 16` SIMD groups (64 rows for a
// prompt, 16 or 32 for a few tokens, so a short pass fills the device with threadgroups). Each run's `BN` x 256 weight
// codes are staged as int8 (a nibble plane split by two masks, four codes an operation), the
// tokens' codes read as a tensor from device memory, and one `matmul2d` of K = 256 writes the run's exact `int32` dots;
// each element then takes its two `fma`s of the chain.
template <uint BM, uint BN, bool PREFETCH, bool LAID>
kernel void token_int8_q4k_gemm(device const uchar *weights [[buffer(0)]],
                                device const char *act [[buffer(1)]],
                                device const int *run_sums [[buffer(2)]],
                                device const float *scales [[buffer(3)]],
                                device float *output [[buffer(4)]],
                                constant TokenInt8ProductParams &params [[buffer(5)]],
                                uint2 tile [[threadgroup_position_in_grid]],
                                uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint GROUPS = BM / 16;
    constexpr uint THREADS = GROUPS * 32;
    constexpr uint CAP = BM * BN / THREADS;
    threadgroup char staged[BN * TI8_STAGED_STRIDE];
    threadgroup float2 run_terms[BN];
    threadgroup float token_sums[BM];

    const uint first_row = tile.x * BN;
    const uint first_token = tile.y * BM;
    const uint columns = params.columns;
    const uint runs = columns / TI8_RUN;

    constexpr auto descriptor =
        matmul2d_descriptor(BM, BN, TI8_RUN, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroups<GROUPS>> op;
    tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tokens_codes(
        (device int8_t *)act, dextents<int32_t, 2>(int32_t(columns), int32_t(params.tokens)),
        array<int32_t, 2>{1, int32_t(columns)});
    tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> weights_codes(
        (threadgroup int8_t *)staged, dextents<int32_t, 2>(int32_t(TI8_RUN), int32_t(BN)),
        array<int32_t, 2>{1, int32_t(TI8_STAGED_STRIDE)});
    auto a0 = tokens_codes.slice(0, first_token);
    auto w0 = weights_codes.slice(0, 0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(a0), decltype(w0), int32_t>();
    ushort token_of[CAP];
    ushort row_of[CAP];
    float acc[CAP];
    _Pragma("unroll") for (uint e = 0; e < CAP; ++e) {
        const auto index = sums.get_multidimensional_index(e);
        row_of[e] = ushort(index[0]);
        token_of[e] = ushort(index[1]);
        acc[e] = 0.0f;
    }
    // A thread stages `ITEMS` 16-byte pieces of the tile's rows, always the same piece of a block (`thread_index % 8`).
    // With `PREFETCH` (the few-token tiles) the next run's pieces, and for piece 0 its block's header, are read into
    // registers while this run's product runs; without it (the prompt tiles, where the registers cost more than the
    // wait) each run's are read as it is staged. A row past the plane reads the last row; its outputs are never written.
    constexpr uint ITEMS = BN * 8 / THREADS;
    const uint piece = thread_index % 8;
    Ti8Row<LAID> from[ITEMS];
    uint4 held[ITEMS];
    uint4 head[ITEMS];
    _Pragma("unroll") for (uint i = 0; i < ITEMS; ++i) {
        const uint row = min(first_row + (thread_index + i * THREADS) / 8, params.rows - 1);
        from[i] = Ti8Row<LAID>::of(weights, row, runs);
        held[i] = PREFETCH ? *(device const uint4 *)(from[i].codes_of(0) + 16 * piece) : uint4(0);
        head[i] = PREFETCH && piece == 0 ? from[i].head_of(0) : uint4(0);
    }
    for (uint b = 0; b < runs; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!PREFETCH) {
            _Pragma("unroll") for (uint i = 0; i < ITEMS; ++i) {
                held[i] = *(device const uint4 *)(from[i].codes_of(b) + 16 * piece);
                if (piece == 0) {
                    head[i] = from[i].head_of(b);
                }
            }
        }
        _Pragma("unroll") for (uint i = 0; i < ITEMS; ++i) {
            const uint r = (thread_index + i * THREADS) / 8;
            threadgroup char *destination = staged + r * TI8_STAGED_STRIDE + 64 * (piece / 2) + 16 * (piece % 2);
            *(threadgroup uint4 *)destination = held[i] & uint4(0x0f0f0f0fu);
            *(threadgroup uint4 *)(destination + 32) = (held[i] >> 4) & uint4(0x0f0f0f0fu);
            if (piece == 0) {
                run_terms[r] = ti8_header_terms(head[i]);
            }
        }
        for (uint item = thread_index; item < BM; item += THREADS) {
            const uint token = min(first_token + item, params.tokens - 1);
            token_sums[item] = float(run_sums[ulong(token) * runs + b]);
        }
        if (PREFETCH && b + 1 < runs) {
            _Pragma("unroll") for (uint i = 0; i < ITEMS; ++i) {
                held[i] = *(device const uint4 *)(from[i].codes_of(b + 1) + 16 * piece);
                if (piece == 0) {
                    head[i] = from[i].head_of(b + 1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto a = tokens_codes.slice(b * TI8_RUN, first_token);
        auto w = weights_codes.slice(0, 0);
        op.run(a, w, sums);
        _Pragma("unroll") for (uint e = 0; e < CAP; ++e) {
            const float2 terms = run_terms[row_of[e]];
            acc[e] = fma(terms.x, float(sums[e]), acc[e]);
            acc[e] = fma(terms.y, token_sums[token_of[e]], acc[e]);
        }
    }
    _Pragma("unroll") for (uint e = 0; e < CAP; ++e) {
        const uint token = first_token + token_of[e];
        const uint row = first_row + row_of[e];
        if (sums.is_valid_element(e) && token < params.tokens && row < params.rows) {
            output[ulong(token) * params.rows + row] = acc[e] * scales[token];
        }
    }
}

#define TI8_GEMM_AS(name, bm, bn, prefetch, laid)                                                              \
    template [[host_name(name)]] kernel void token_int8_q4k_gemm<bm, bn, prefetch, laid>(                                       \
        device const uchar *weights [[buffer(0)]], device const char *act [[buffer(1)]],                    \
        device const int *run_sums [[buffer(2)]], device const float *scales [[buffer(3)]],                 \
        device float *output [[buffer(4)]], constant TokenInt8ProductParams &params [[buffer(5)]],          \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]);
#define TI8_GEMM(name, bm, bn, prefetch)                                                                    \
    TI8_GEMM_AS(name, bm, bn, prefetch, false)                                                              \
    TI8_GEMM_AS(name "_laid", bm, bn, prefetch, true)
TI8_GEMM("token_int8_q4k_gemm_16_16", 16, 16, true)
TI8_GEMM("token_int8_q4k_gemm_32_16", 32, 16, true)
TI8_GEMM("token_int8_q4k_gemm_32_32", 32, 32, true)
TI8_GEMM("token_int8_q4k_gemm_64_16", 64, 16, true)
TI8_GEMM("token_int8_q4k_gemm_64_32", 64, 32, true)
TI8_GEMM("token_int8_q4k_gemm_64_64", 64, 64, false)
TI8_GEMM("token_int8_q4k_gemm_128_64", 128, 64, false)

// **The few-token product over the file's own nibbles** (two to eight tokens, sixteen weight rows a tile): the matrix
// units read a block's 128 code bytes as 256 `uint4` where they lie, so nothing is unpacked or staged, and a token is two
// rows of `uint8`, its codes above zero and those below with their sign turned (the quantiser's split codes). A run's dot
// is the difference of two exact `int32` sums, so it is the definition's in any order. `S` SIMD groups take a tile's runs
// in turn, and behind each turn every thread runs the chain of its own answers over the turn's runs in K order: no bit
// follows `S`. (The units' 4-bit operand is Apple's, `MPPTensorOpsMatMul2d.h`; it takes no `int8` by `uint4`, hence the
// two rows.)
constant uint TI8_NATIVE_TOKENS = 8;
constant uint TI8_NATIVE_ROWS = 16;

template <uint S, bool LAID>
kernel void token_int8_q4k_native(device const uchar *weights [[buffer(0)]],
                                  device const uchar *act [[buffer(1)]],
                                  device const int *run_sums [[buffer(2)]],
                                  device const float *scales [[buffer(3)]],
                                  device float *output [[buffer(4)]],
                                  constant TokenInt8ProductParams &params [[buffer(5)]],
                                  uint tile [[threadgroup_position_in_grid]],
                                  uint side [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint thread_index [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 2 * TI8_NATIVE_TOKENS;
    constexpr uint BN = TI8_NATIVE_ROWS;
    constexpr uint CAP = BM * BN / 32;
    constexpr uint THREADS = 32 * S;
    constexpr uint OWN = TI8_NATIVE_TOKENS * BN / THREADS;
    static_assert(OWN * THREADS == TI8_NATIVE_TOKENS * BN, "every thread runs as many chains");
    // two turns of each: the writers of a turn never touch what the turn before is still read from
    threadgroup int dots[2][S][BM * BN];
    threadgroup float2 run_terms[2][S][BN];

    const uint first_row = tile * BN;
    const uint runs = params.columns / TI8_RUN;
    static_assert(BN == TI8_LAID_ROWS, "a native tile is a laid plane's");
    // the plane's 4-bit rows as the units read them: the file's own, or a laid tile's, a row a run
    const uint nibbles = LAID ? TI8_RUN : runs * 2 * TI8_BLOCK_BYTES;
    const uint nibble_rows = LAID ? (BN + 1) * runs : params.rows;
    const ulong plane_at = LAID ? ulong(tile) * runs * (BN * TI8_BLOCK_BYTES) : 0;
    constexpr auto descriptor =
        matmul2d_descriptor(BM, BN, TI8_RUN, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> op;
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> split_codes(
        (device uint8_t *)act + ulong(params.tokens) * params.columns,
        dextents<int32_t, 2>(int32_t(params.columns), int32_t(2 * params.tokens)),
        array<int32_t, 2>{1, int32_t(params.columns)});
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> plane(
        (device uchar *)weights + plane_at, dextents<int32_t, 2>(int32_t(nibbles), int32_t(nibble_rows)),
        array<int32_t, 2>{1, int32_t(nibbles)});
    auto a0 = split_codes.slice(0, 0);
    auto w0 = plane.slice(0, 0);
    auto sums = op.template get_destination_cooperative_tensor<decltype(a0), decltype(w0), int32_t>();
    ushort answer_of[CAP];
    _Pragma("unroll") for (uint e = 0; e < CAP; ++e) {
        const auto index = sums.get_multidimensional_index(e);
        answer_of[e] = ushort(index[1] * BN + index[0]);
    }
    float acc[OWN];
    _Pragma("unroll") for (uint i = 0; i < OWN; ++i) {
        acc[i] = 0.0f;
    }
    for (uint turn = 0; turn < runs; turn += S) {
        const uint now = (turn / S) & 1;
        // a side past the last run reads the last one and is left out of the chain
        const uint b = min(turn + side, runs - 1);
        auto a = split_codes.slice(int32_t(b * TI8_RUN), 0);
        auto w = plane.slice(LAID ? 0 : int32_t(b * 2 * TI8_BLOCK_BYTES + 32), int32_t(LAID ? b * (BN + 1) + 1 : first_row));
        op.run(a, w, sums);
        _Pragma("unroll") for (uint e = 0; e < CAP; ++e) {
            dots[now][side][answer_of[e]] = sums[e];
        }
        if (lane < BN) {
            const uint row = min(first_row + lane, params.rows - 1);
            run_terms[now][side][lane] = ti8_header_terms(Ti8Row<LAID>::of(weights, row, runs).head_of(b));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _Pragma("unroll") for (uint i = 0; i < OWN; ++i) {
            const uint answer = thread_index + i * THREADS;
            const uint row = answer % BN;
            const uint token = answer / BN;
            const ulong sums_at = ulong(min(token, params.tokens - 1)) * runs + turn;
            _Pragma("unroll") for (uint g = 0; g < S; ++g) {
                if (turn + g < runs) {
                    const float2 terms = run_terms[now][g][row];
                    const int dot_run = dots[now][g][2 * token * BN + row] - dots[now][g][(2 * token + 1) * BN + row];
                    acc[i] = fma(terms.x, float(dot_run), acc[i]);
                    acc[i] = fma(terms.y, float(run_sums[sums_at + g]), acc[i]);
                }
            }
        }
    }
    _Pragma("unroll") for (uint i = 0; i < OWN; ++i) {
        const uint answer = thread_index + i * THREADS;
        const uint row = first_row + answer % BN;
        const uint token = answer / BN;
        if (token < params.tokens && row < params.rows) {
            output[ulong(token) * params.rows + row] = acc[i] * scales[token];
        }
    }
}

#define TI8_NATIVE(name, s, laid)                                                                           \
    template [[host_name(name)]] kernel void token_int8_q4k_native<s, laid>(                                      \
        device const uchar *weights [[buffer(0)]], device const uchar *act [[buffer(1)]],                   \
        device const int *run_sums [[buffer(2)]], device const float *scales [[buffer(3)]],                 \
        device float *output [[buffer(4)]], constant TokenInt8ProductParams &params [[buffer(5)]],          \
        uint tile [[threadgroup_position_in_grid]], uint side [[simdgroup_index_in_threadgroup]],           \
        uint lane [[thread_index_in_simdgroup]], uint thread_index [[thread_index_in_threadgroup]]);
TI8_NATIVE("token_int8_q4k_native_2", 2, false)
TI8_NATIVE("token_int8_q4k_native_4", 4, false)
TI8_NATIVE("token_int8_q4k_native_2_laid", 2, true)
TI8_NATIVE("token_int8_q4k_native_4_laid", 4, true)
