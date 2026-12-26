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

struct TokenInt8QuantizeParams {
    uint tokens;
    uint columns;
    // not zero: the split codes of `token_int8_q4k_native` are written behind the pass's codes
    uint split;
};

constant uint TI8_QUANTIZE_THREADS = 256;

// **A token's row quantised** (`quantize_token_int8`): one threadgroup of 256 a token. The row's largest magnitude is
// taken first (a NaN kept), then each SIMD group codes whole runs, a lane eight values, and sums a run's codes exactly.
//
// **The split codes** (`params.split`): two rows a token of `max(c, 0)` and `max(-c, 0)`, each chunk of 64 in the order
// of a `Q4_K` block's nibbles (byte `j` holds codes `j` and `j + 32`), so the units multiply the file's own bytes. A lane
// and the one 32 codes on hold sixteen neighbours of that order between them: one writes the first row, one the second.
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
    peak = nan_simd_max(peak);
    if (lane == 0) {
        peaks[simd_group] = peak;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float amax = peaks[0];
    for (uint g = 1; g < TI8_QUANTIZE_THREADS / 32; ++g) {
        amax = nan_max(amax, peaks[g]);
    }
    const float raw = precise::divide(amax, 127.0f);
    const float s = isnan(raw) ? raw : ti8_round_to_half(max(raw, TI8_SCALE_FLOOR));
    const uint runs = columns / TI8_RUN;
    for (uint b = simd_group; b < runs; b += TI8_QUANTIZE_THREADS / 32) {
        const uint at = b * TI8_RUN + lane * 8;
        const float4 low = *(device const float4 *)(row + at);
        const float4 high = *(device const float4 *)(row + at + 4);
        const int4 c0 = int4(ti8_code(low.x, s), ti8_code(low.y, s), ti8_code(low.z, s), ti8_code(low.w, s));
        const int4 c1 = int4(ti8_code(high.x, s), ti8_code(high.y, s), ti8_code(high.z, s), ti8_code(high.w, s));
        device char4 *out = (device char4 *)(codes + ulong(token) * columns + at);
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
            run_sums[ulong(token) * runs + b] = total;
        }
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

// The SIMD groups of a vector product's threadgroup.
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
template <uint TB, uint G>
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
    const uint wanted = (group.x * TI8_VEC_SIMD_GROUPS + simd_group) * SIMD_ROWS + lane / ROW_LANES;
    // a lane past the plane reads its last row and writes nothing: its row's shuffles stay whole
    const uint row = min(wanted, params.rows - 1);
    const uint part = (lane % ROW_LANES) / 8;
    const uint first_lane = lane - lane % ROW_LANES;
    const uint piece = lane % 8;
    const uint first_token = group.y * TB;
    const uint count = min(TB, params.tokens - first_token);
    device const uchar *plane = weights + ulong(row) * runs * TI8_BLOCK_BYTES;
    // a lane's 16 bytes are half `piece % 2` of chunk `piece / 2`: low codes there, high ones 32 on
    const uint code_at = 64 * (piece / 2) + 16 * (piece % 2);
    const uint byte_at = 16 + 16 * piece;
    float acc[TB];
    _Pragma("unroll") for (uint t = 0; t < TB; ++t) {
        acc[t] = 0.0f;
    }
    for (uint b0 = 0; b0 < runs; b0 += G) {
        // a part past the last run reads the last run and is left out of the chain
        const uint b = min(b0 + part, runs - 1);
        device const uchar *block = plane + b * TI8_BLOCK_BYTES;
        const float2 terms = ti8_header_terms(uint4(*(device const packed_uint4 *)block));
        const uint4 q = uint4(*(device const packed_uint4 *)(block + byte_at));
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

#define TI8_VEC(name, tb, g)                                                                                \
    template [[host_name(name)]] kernel void token_int8_q4k_vec<tb, g>(                                     \
        device const uchar *weights [[buffer(0)]], device const char *codes [[buffer(1)]],                  \
        device const int *run_sums [[buffer(2)]], device const float *scales [[buffer(3)]],                 \
        device float *output [[buffer(4)]], constant TokenInt8ProductParams &params [[buffer(5)]],          \
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],              \
        uint simd_group [[simdgroup_index_in_threadgroup]]);
#define TI8_VEC_WIDTHS(tb)                                                                                  \
    TI8_VEC("token_int8_q4k_vec_t" #tb "_l8", tb, 1)                                                        \
    TI8_VEC("token_int8_q4k_vec_t" #tb "_l32", tb, 4)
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
template <uint BM, uint BN, bool PREFETCH>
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
    device const uchar *from[ITEMS];
    uint4 held[ITEMS];
    uint4 head[ITEMS];
    _Pragma("unroll") for (uint i = 0; i < ITEMS; ++i) {
        const uint row = min(first_row + (thread_index + i * THREADS) / 8, params.rows - 1);
        from[i] = weights + ulong(row) * runs * TI8_BLOCK_BYTES;
        held[i] = PREFETCH ? *(device const uint4 *)(from[i] + 16 + 16 * piece) : uint4(0);
        head[i] = PREFETCH && piece == 0 ? *(device const uint4 *)from[i] : uint4(0);
    }
    for (uint b = 0; b < runs; ++b) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!PREFETCH) {
            _Pragma("unroll") for (uint i = 0; i < ITEMS; ++i) {
                device const uchar *block = from[i] + b * TI8_BLOCK_BYTES;
                held[i] = *(device const uint4 *)(block + 16 + 16 * piece);
                if (piece == 0) {
                    head[i] = *(device const uint4 *)block;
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
                device const uchar *block = from[i] + (b + 1) * TI8_BLOCK_BYTES;
                held[i] = *(device const uint4 *)(block + 16 + 16 * piece);
                if (piece == 0) {
                    head[i] = *(device const uint4 *)block;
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

#define TI8_GEMM(name, bm, bn, prefetch)                                                                    \
    template [[host_name(name)]] kernel void token_int8_q4k_gemm<bm, bn, prefetch>(                                       \
        device const uchar *weights [[buffer(0)]], device const char *act [[buffer(1)]],                    \
        device const int *run_sums [[buffer(2)]], device const float *scales [[buffer(3)]],                 \
        device float *output [[buffer(4)]], constant TokenInt8ProductParams &params [[buffer(5)]],          \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]]);
TI8_GEMM("token_int8_q4k_gemm_16_16", 16, 16, true)
TI8_GEMM("token_int8_q4k_gemm_32_16", 32, 16, true)
TI8_GEMM("token_int8_q4k_gemm_32_32", 32, 32, true)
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

template <uint S>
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
    const uint nibbles = runs * 2 * TI8_BLOCK_BYTES;
    constexpr auto descriptor =
        matmul2d_descriptor(BM, BN, TI8_RUN, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<descriptor, execution_simdgroup> op;
    tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> split_codes(
        (device uint8_t *)act + ulong(params.tokens) * params.columns,
        dextents<int32_t, 2>(int32_t(params.columns), int32_t(2 * params.tokens)),
        array<int32_t, 2>{1, int32_t(params.columns)});
    tensor<device uint4b_format, dextents<int32_t, 2>, tensor_inline> plane(
        (device uchar *)weights, dextents<int32_t, 2>(int32_t(nibbles), int32_t(params.rows)),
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
        auto w = plane.slice(int32_t(b * 2 * TI8_BLOCK_BYTES + 32), int32_t(first_row));
        op.run(a, w, sums);
        _Pragma("unroll") for (uint e = 0; e < CAP; ++e) {
            dots[now][side][answer_of[e]] = sums[e];
        }
        if (lane < BN) {
            const uint row = min(first_row + lane, params.rows - 1);
            device const uchar *block = weights + (ulong(row) * runs + b) * TI8_BLOCK_BYTES;
            run_terms[now][side][lane] = ti8_header_terms(uint4(*(device const packed_uint4 *)block));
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

#define TI8_NATIVE(name, s)                                                                                 \
    template [[host_name(name)]] kernel void token_int8_q4k_native<s>(                                      \
        device const uchar *weights [[buffer(0)]], device const uchar *act [[buffer(1)]],                   \
        device const int *run_sums [[buffer(2)]], device const float *scales [[buffer(3)]],                 \
        device float *output [[buffer(4)]], constant TokenInt8ProductParams &params [[buffer(5)]],          \
        uint tile [[threadgroup_position_in_grid]], uint side [[simdgroup_index_in_threadgroup]],           \
        uint lane [[thread_index_in_simdgroup]], uint thread_index [[thread_index_in_threadgroup]]);
TI8_NATIVE("token_int8_q4k_native_2", 2)
TI8_NATIVE("token_int8_q4k_native_4", 4)
