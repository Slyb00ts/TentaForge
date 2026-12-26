// =============================================================================
// File: nano_rows.metal
// Description: NemoChonk Nano rows between products: residual streams, recurrent rates, gates, expert sums.
// Example: compiled by NanoRows::compile in nano/rows.rs.
// =============================================================================
// tenta_schedule::nemochonk rounds every product and every sum apart, in the
// order written here, and writes every fused multiply-add as fma.

// Whether a gated row is written in FP16, for the product behind it. A value FP16
// does not hold is reported as one that is not finite.
constant uint nano_halves [[function_constant(0)]];
constant bool nano_narrows = is_function_constant_defined(nano_halves) && nano_halves != 0;
constant bool nano_plain = !nano_narrows;

// Whether rows of the seat that no history holds yet run before the pass's own: a verify's, whose kept ones it takes.
constant uint nano_waited [[function_constant(1)]];
constant bool nano_waits = is_function_constant_defined(nano_waited) && nano_waited != 0;

// x * sigmoid(x). A large negative x divides by infinity and answers -0.
inline float nano_silu(float x) {
    return x / (1.0f + precise::exp(-x));
}

// The library has no log1p. The quotient restores what 1 + e rounded away.
inline float nano_softplus(float z) {
    const float e = precise::exp(-fabs(z));
    const float u = 1.0f + e;
    const float tail = u == 1.0f ? e : precise::log(u) * (e / (u - 1.0f));
    return max(z, 0.0f) + tail;
}

// An overflowed energy would scale a row to zero and hide the failure. Answer
// NaN instead: the shared schedule refuses the step at the next residual write.
inline float nano_root(float energy) {
    return isfinite(energy) ? precise::sqrt(energy) : NAN;
}

// ---- residual streams ---------------------------------------------------------

// Field for field the words NanoRows::read and NanoRows::write lay out.
struct NanoRead {
    float mix[3];
    uint site;
};

struct NanoWrite {
    float mix[9];
    float gain[3];
    uint site;
};

// write_streams in place. A thread owns channels 4i to 4i + 3 of every plane
// and loads all three before it stores one, so each destination sees the same
// snapshot, as the shared schedule's separate result does.
inline void nano_store(device packed_float4 *streams,
                       float4 update,
                       constant NanoWrite &args,
                       device atomic_uint *status,
                       uint i) {
    const float4 a = float4(streams[i]);
    const float4 b = float4(streams[i + 768]);
    const float4 c = float4(streams[i + 1536]);
    bool finite = true;
    for (uint o = 0; o < 3; ++o) {
        float4 sum = args.mix[3 * o] * a;
        sum = sum + args.mix[3 * o + 1] * b;
        sum = sum + args.mix[3 * o + 2] * c;
        sum = sum + args.gain[o] * update;
        streams[i + 768 * o] = packed_float4(sum);
        finite = finite && all(isfinite(sum));
    }
    if (!finite) nano_report(status, args.site);
}

// read_streams for each row, operation by operation: the mix of three planes of
// 3072 behind one another, one sequential energy, one scale, the gain. One group
// of 256 threads a row. The energy stays sequential because a parallel sum is a
// different number. A thread that adds is alone, so it loads four squares at a
// time.
kernel void nano_read_rows(device const packed_float4 *streams [[buffer(0)]],
                           device const packed_float4 *gain [[buffer(1)]],
                           device packed_float4 *out [[buffer(2)]],
                           device atomic_uint *status [[buffer(3)]],
                           constant NanoRead &args [[buffer(4)]],
                           uint token [[threadgroup_position_in_grid]],
                           uint thread_id [[thread_index_in_threadgroup]]) {
    threadgroup float4 row[768];
    threadgroup float scale;
    device const packed_float4 *own = streams + 2304 * token;
    for (uint i = thread_id; i < 768; i += 256) {
        float4 sum = args.mix[0] * float4(own[i]);
        sum = sum + args.mix[1] * float4(own[i + 768]);
        sum = sum + args.mix[2] * float4(own[i + 1536]);
        row[i] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_id == 0) {
        float energy = 0.0f;
        for (uint i = 0; i < 768; ++i) {
            const float4 square = row[i] * row[i];
            energy = energy + square.x;
            energy = energy + square.y;
            energy = energy + square.z;
            energy = energy + square.w;
        }
        // An overflowed energy would scale the row to zero and hide itself.
        scale = isfinite(energy) ? 1.0f / precise::sqrt(energy / 3072.0f + 1e-5f) : NAN;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    bool finite = true;
    for (uint i = thread_id; i < 768; i += 256) {
        const float4 value = row[i] * scale * float4(gain[i]);
        out[768 * token + i] = packed_float4(value);
        finite = finite && all(isfinite(value));
    }
    if (!finite) nano_report(status, args.site);
}

// write_streams for each row, 24 groups of 32 lanes a row.
kernel void nano_write_rows(device packed_float4 *streams [[buffer(0)]],
                            device const packed_float4 *update [[buffer(1)]],
                            device atomic_uint *status [[buffer(2)]],
                            constant NanoWrite &args [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    nano_store(streams + 2304 * (i / 768), float4(update[i]), args, status, i % 768);
}

// The same for a routed block, whose update is the shared branch plus the
// expanded experts: the last sum of routed_output, rounded once on its own. A
// sum that overflows is not finite in any stream whose gain is not zero, and
// infinity times a zero gain is NaN, so the check in nano_store sees it.
kernel void nano_write_sum_rows(device packed_float4 *streams [[buffer(0)]],
                                device const packed_float4 *shared [[buffer(1)]],
                                device const packed_float4 *expanded [[buffer(2)]],
                                device atomic_uint *status [[buffer(3)]],
                                constant NanoWrite &args [[buffer(4)]],
                                uint i [[thread_position_in_grid]]) {
    const float4 update = float4(shared[i]) + float4(expanded[i]);
    nano_store(streams + 2304 * (i / 768), update, args, status, i % 768);
}

// ---- recurrent attention --------------------------------------------------------

// What a lane carries of its four channels from token to token: their weights,
// oldest first, and their last three values, newest first.
struct NanoLane {
    float4 weights[4];
    float before[3][4];
};

// One token of a lane's channels, `now`, over the last three, which move on.
// A query or key head is normalized over its 128 channels.
inline void nano_convolve(thread NanoLane &own, thread const float (&now)[4], bool normed, thread float (&z)[4]) {
    float energy = 0.0f;
    NANO_EVERY for (uint i = 0; i < 4; ++i) {
        const float4 w = own.weights[i];
        float sum = now[i] * w.w;
        sum = fma(own.before[0][i], w.z, sum);
        sum = fma(own.before[1][i], w.y, sum);
        sum = fma(own.before[2][i], w.x, sum);
        own.before[2][i] = own.before[1][i];
        own.before[1][i] = own.before[0][i];
        own.before[0][i] = now[i];
        z[i] = nano_silu(sum);
        energy = fma(z[i], z[i], energy);
    }
    energy = nano_total(energy);
    const float scale = normed ? nano_root(energy + 1e-6f) : 1.0f;
    NANO_EVERY for (uint i = 0; i < 4; ++i) z[i] = z[i] / scale;
}

// The projected channel `at` of a token.
inline float nano_projected(device const float *q, device const float *k, device const float *v, uint token, uint at) {
    return at < 3072 ? q[token * 3072 + at] : at < 12288 ? k[token * 9216 + at - 3072] : v[token * 4608 + at - 12288];
}

// Consecutive tokens of 16896 projected channels: q[3072], k[9216], v[4608] in
// order. 132 groups of 32 lanes, four channels a lane. Weights are [16896, 4].
// History is three planes of 16896, newest first, and advances here. Token t
// sees t - 1, t - 2 and t - 3 alone, and the history a pass stores is the one t
// single steps leave. The first 96 groups are the 24 query and 72 key heads.
//
// Where rows wait, `kept` holds their channels, four rows at most: they run first
// and `mixed` begins with them, the history advances by the `stored` rows alone,
// and the channels of the rows behind those take their place in `kept`.
struct NanoConvolution {
    uint tokens;
    uint waiting;
    uint stored;
};

kernel void nano_convolution_rows(device const float *q [[buffer(0)]],
                                  device const float *k [[buffer(1)]],
                                  device const float *v [[buffer(2)]],
                                  device const float *weights [[buffer(3)]],
                                  device float *history [[buffer(4)]],
                                  device float *mixed [[buffer(5)]],
                                  constant NanoConvolution &args [[buffer(6)]],
                                  device float *kept [[buffer(7), function_constant(nano_waits)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint planes = 16896;
    const uint base = group * 128 + lane;
    NanoLane own;
    NANO_EVERY for (uint i = 0; i < 4; ++i) {
        const uint at = base + i * 32;
        NANO_EVERY for (uint j = 0; j < 3; ++j) own.before[j][i] = history[at + j * planes];
        own.weights[i] = float4(*(device const packed_float4 *)(weights + at * 4));
    }
    const uint waiting = nano_waits ? args.waiting : 0;
    float held[6][4];  // the most rows that wait
    if (nano_waits) {
        for (uint t = 0; t < waiting; ++t) {
            for (uint i = 0; i < 4; ++i) held[t][i] = kept[t * planes + base + i * 32];
        }
    }
    for (uint t = 0; t < waiting + args.tokens; ++t) {
        float now[4];
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const uint at = base + i * 32;
            now[i] = nano_waits && t < waiting ? held[t][i] : nano_projected(q, k, v, t - waiting, at);
            if (nano_waits && t >= args.stored) kept[(t - args.stored) * planes + at] = now[i];
        }
        float z[4];
        nano_convolve(own, now, group < 96, z);
        NANO_EVERY for (uint i = 0; i < 4; ++i) mixed[t * planes + base + i * 32] = z[i];
        if (t + 1 != args.stored) continue;
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            NANO_EVERY for (uint j = 0; j < 3; ++j) history[base + i * 32 + j * planes] = own.before[j][i];
        }
    }
}

// The same for a pass of many tokens, none of which waits: in runs of eight
// beside one another, 512 channels a threadgroup. A run reads the three values
// before it from the tokens that hold them. The first run alone touches the
// history, and stores the last three tokens' values once it has read it.
kernel void nano_convolution_runs(device const float *q [[buffer(0)]],
                                  device const float *k [[buffer(1)]],
                                  device const float *v [[buffer(2)]],
                                  device const float *weights [[buffer(3)]],
                                  device float *history [[buffer(4)]],
                                  device float *mixed [[buffer(5)]],
                                  constant NanoConvolution &args [[buffer(6)]],
                                  uint2 where [[threadgroup_position_in_grid]],
                                  uint part [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint planes = 16896;
    const uint group = 4 * where.x + part;
    const uint base = group * 128 + lane;
    const uint first = 8 * where.y;
    NanoLane own;
    NANO_EVERY for (uint i = 0; i < 4; ++i) {
        const uint at = base + i * 32;
        NANO_EVERY for (uint j = 0; j < 3; ++j) {
            own.before[j][i] = first == 0 ? history[at + j * planes] : nano_projected(q, k, v, first - 1 - j, at);
        }
        own.weights[i] = float4(*(device const packed_float4 *)(weights + at * 4));
    }
    if (first == 0) {
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const uint at = base + i * 32;
            NANO_EVERY for (uint j = 0; j < 3; ++j) {
                history[at + j * planes] = nano_projected(q, k, v, args.tokens - 1 - j, at);
            }
        }
    }
    for (uint t = first; t < min(args.tokens, first + 8); ++t) {
        float now[4];
        NANO_EVERY for (uint i = 0; i < 4; ++i) now[i] = nano_projected(q, k, v, t, base + i * 32);
        float z[4];
        nano_convolve(own, now, group < 96, z);
        NANO_EVERY for (uint i = 0; i < 4; ++i) mixed[t * planes + base + i * 32] = z[i];
    }
}

// The logarithm of a head's decay, and how far one of its three gates is open.
inline float nano_logarithm(float alpha, float bias, float decay) {
    return decay * nano_softplus(alpha + bias);
}

inline float nano_opening(float beta) {
    return 1.0f / (1.0f + precise::exp(-beta));
}

// The 24 decays, then the 72 gates of each token, 96 lanes a token.
kernel void nano_rates_rows(device const float *alpha [[buffer(0)]],
                            device const float *beta [[buffer(1)]],
                            device const float *bias [[buffer(2)]],
                            device const float *decay [[buffer(3)]],
                            device float *rates [[buffer(4)]],
                            uint at [[thread_position_in_grid]]) {
    const uint t = at / 96;
    const uint i = at % 96;
    rates[at] = i < 24 ? nano_logarithm(alpha[24 * t + i], bias[i], decay[i]) : nano_opening(beta[72 * t + i - 24]);
}

// The gated row of each token normalized a head of 64 at a time, 24 groups a
// token. The gain has one row.
kernel void nano_gate_rows(device const float *row [[buffer(0)]],
                           device const float *gate [[buffer(1)]],
                           device const float *gain [[buffer(2)]],
                           device float *out [[buffer(3), function_constant(nano_plain)]],
                           device half *narrow [[buffer(3), function_constant(nano_narrows)]],
                           device atomic_uint *status [[buffer(4), function_constant(nano_narrows)]],
                           constant uint &site [[buffer(5), function_constant(nano_narrows)]],
                           uint group [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    const uint base = group * 64 + lane;
    const uint own = group % 24 * 64 + lane;
    float z[2];
    float energy = 0.0f;
    for (uint i = 0; i < 2; ++i) {
        z[i] = row[base + i * 32] * nano_silu(gate[base + i * 32]);
        energy = fma(z[i], z[i], energy);
    }
    energy = nano_total(energy);
    const float scale = nano_root(energy / 64.0f + 1e-5f);
    bool finite = true;
    for (uint i = 0; i < 2; ++i) {
        const float value = z[i] / scale * gain[own + i * 32];
        if (nano_narrows) {
            const half rounded = half(value);
            narrow[base + i * 32] = rounded;
            finite = finite && isfinite(rounded);
        } else {
            out[base + i * 32] = value;
        }
    }
    if (nano_narrows && !finite) nano_report(status + group / 24, site);
}

// ---- a kept state -----------------------------------------------------------------

// A seat's matrix or history into the page of a snapshot, as integers so that no value
// is read as a number.
kernel void nano_keep_state(device const uint4 *state [[buffer(0)]],
                            device uint4 *page [[buffer(1)]],
                            constant uint &quads [[buffer(2)]],
                            uint at [[thread_position_in_grid]]) {
    if (at < quads) page[at] = state[at];
}

// **The recurrence of a few tokens of a seat in one step**: nano_convolution_rows, nano_rates_rows, nano_delta_f32 and
// nano_gate_rows behind one another, bit for bit, with no barrier of the pass between them. A decode round runs 32 such
// blocks, and each of those steps keeps the device waiting for the last thread of the one before.
//
// A threadgroup is a head. Its 32 SIMD groups first lay the head's channels and rates of every token, four sets of seven
// beside one another; then each takes two rows of the state through all of them; then one a token gates the answers.
struct NanoRecurrence {
    uint tokens;
    // the rows that wait, and behind how many rows the state and the history are stored
    uint waiting;
    uint stored;
    // where the rates of the waiting rows begin in `kept`, and where those of the rows left waiting go
    uint from;
    uint to;
    // the row of the pass that `out` begins its first token at, and where the codes and their scales begin there
    uint first;
    uint codes;
    uint sizes;
};
constant uint NANO_WALKED = 10;
// Whether the gated rows are left in codes too, for the matrix units.
constant uint nano_coding [[function_constant(2)]];
constant bool nano_codings = is_function_constant_defined(nano_coding) && nano_coding != 0;

kernel void nano_recurrent_rows(device const float *q [[buffer(0)]],
                                device const float *k [[buffer(1)]],
                                device const float *v [[buffer(2)]],
                                device const float *weights [[buffer(3)]],
                                device float *history [[buffer(4)]],
                                device const float *alpha [[buffer(5)]],
                                device const float *beta [[buffer(6)]],
                                device const float *bias [[buffer(7)]],
                                device const float *decay [[buffer(8)]],
                                device float *state [[buffer(9)]],
                                device const float *gate [[buffer(10)]],
                                device const float *gain [[buffer(11)]],
                                device float *out [[buffer(12)]],
                                constant NanoRecurrence &args [[buffer(13)]],
                                device float *kept [[buffer(14), function_constant(nano_waits)]],
                                uint h [[threadgroup_position_in_grid]],
                                uint part [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint planes = 16896;
    // the head's channels of a token: the query and the keys of 128, then the values of 64
    threadgroup float mixed[NANO_WALKED][704];
    threadgroup float rates[NANO_WALKED][4];
    threadgroup float answers[NANO_WALKED][64];
    const int waiting = nano_waits ? args.waiting : 0;
    const int stored = nano_waits ? args.stored : args.tokens;
    const int walked = waiting + args.tokens;

    // ---- the channels, the history behind the stored rows, and the rates
    const uint own = part % 7;
    const uint set = part / 7;
    const uint channels = own < 4 ? 4 : 2;
    const uint place = own < 4 ? own * 128 : 512 + (own - 4) * 64;
    const uint first = own == 0 ? h * 128 : own < 4 ? 3072 + ((own - 1) * 24 + h) * 128 : 12288 + ((own - 4) * 24 + h) * 64;
    // what goes over a row that another set reads waits here until all have read
    float moved[3][4];
    const uint left = 3 + (nano_waits ? walked - stored : 0);
    if (set < 4) {
        // a token before the first is the history's, one that waits lies in `kept`
        auto projected = [&](int t, uint at) {
            if (t < 0) return history[at + uint(-t - 1) * planes];
            if (nano_waits && t < waiting) return kept[uint(t) * planes + at];
            return nano_projected(q, k, v, uint(t - waiting), at);
        };
        NanoLane lanes;
        const int run = (walked + 3) / 4;
        const int begin = run * int(set);
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const uint at = first + lane + i * 32;
            const bool has = i < channels;
            lanes.weights[i] = has ? float4(*(device const packed_float4 *)(weights + at * 4)) : float4(0.0f);
            NANO_EVERY for (int j = 0; j < 3; ++j) lanes.before[j][i] = has && begin < walked ? projected(begin - 1 - j, at) : 0.0f;
            // the history's three rows, newest first, then the rows left waiting
            NANO_EVERY for (uint j = 0; j < 3; ++j) {
                const uint item = set + 4 * j;
                if (!has || item >= left) continue;
                moved[j][i] = projected(item < 3 ? stored - 1 - int(item) : stored + int(item) - 3, at);
            }
        }
        for (int t = begin; t < min(begin + run, walked); ++t) {
            float now[4];
            float z[4];
            NANO_EVERY for (uint i = 0; i < 4; ++i) now[i] = i < channels ? projected(t, first + lane + i * 32) : 0.0f;
            nano_convolve(lanes, now, own < 4, z);
            NANO_EVERY for (uint i = 0; i < 4; ++i) {
                if (i < channels) mixed[t][place + lane + i * 32] = z[i];
            }
        }
    } else {
        for (int item = int((part - 28) * 32 + lane); item < 4 * walked; item += 128) {
            const int t = item / 4;
            const uint which = item % 4;
            const uint at = which * 24 + h;
            const uint token = uint(t - waiting);
            const float rate = nano_waits && t < waiting ? kept[args.from + uint(t) * 96 + at]
                               : which == 0              ? nano_logarithm(alpha[24 * token + h], bias[h], decay[h])
                                                         : nano_opening(beta[72 * token + at - 24]);
            rates[t][which] = rate;
            if (nano_waits && t >= stored) kept[args.to + uint(t - stored) * 96 + at] = rate;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (set < 4) {
        NANO_EVERY for (uint i = 0; i < 4; ++i) {
            const uint at = first + lane + i * 32;
            NANO_EVERY for (uint j = 0; j < 3; ++j) {
                const uint item = set + 4 * j;
                if (i >= channels || item >= left) continue;
                if (item < 3) {
                    if (stored > 0) history[at + item * planes] = moved[j][i];
                } else if (nano_waits) {
                    kept[(item - 3) * planes + at] = moved[j][i];
                }
            }
        }
    }

    // ---- the delta rule
    const uint row = 2 * part;
    device float4 *cells[2] = {(device float4 *)(state + (h * 64 + row) * 128) + lane,
                               (device float4 *)(state + (h * 64 + row + 1) * 128) + lane};
    float4 s[2] = {*cells[0], *cells[1]};
    for (int t = 0; t < walked; ++t) {
        nano_decay(s, rates[t][0]);
        NANO_EVERY for (uint i = 0; i < 3; ++i) {
            threadgroup const float *key = mixed[t] + 128 + i * 128 + 4 * lane;
            threadgroup const float *value = mixed[t] + 512 + i * 64 + row;
            nano_correct(s, float4(key[0], key[1], key[2], key[3]), float2(value[0], value[1]), rates[t][1 + i]);
        }
        if (t + 1 == stored) {
            *cells[0] = s[0];
            *cells[1] = s[1];
        }
        if (t < waiting) continue;
        threadgroup const float *query = mixed[t] + 4 * lane;
        const float2 y = nano_ask(s, float4(query[0], query[1], query[2], query[3]));
        if (lane < 2) answers[t - waiting][row + lane] = y[lane];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // ---- the gate
    if (part >= args.tokens) return;
    const uint at = part * 1536 + h * 64 + lane;
    float z[2];
    float energy = 0.0f;
    NANO_EVERY for (uint i = 0; i < 2; ++i) {
        z[i] = answers[part][lane + i * 32] * nano_silu(gate[at + i * 32]);
        energy = fma(z[i], z[i], energy);
    }
    energy = nano_total(energy);
    const float scale = nano_root(energy / 64.0f + 1e-5f);
    const uint token = args.first + part;
    NANO_EVERY for (uint i = 0; i < 2; ++i) {
        const float value = z[i] / scale * gain[h * 64 + lane + i * 32];
        out[token * 1536 + h * 64 + lane + i * 32] = value;
        if (!nano_codings) continue;
        const NanoCodedBlock coded = nano_coded_block(simd_max(as_type<uint>(value) & 0x7fffffffu));
        const uint block = 2 * h + i;
        if (lane == 0) ((device float *)((device uchar *)out + args.sizes))[token * 48 + block] = coded.scale;
        const int code = int(nano_coded_four(float4(value), coded.back).x);
        const int high = (code + 128) >> 8;
        device char *own = (device char *)out + args.codes + (nano_upper(token) * 48 + block) * 32 + lane;
        own[0] = char(high);
        own[NANO_BAND * 48 * 32] = char(code - 256 * high);
    }
}

// ---- experts ----------------------------------------------------------------------

// The latent sum of each token's experts and its norm, one group of 256 threads a
// token. A token's ten reduced rows lie in its own gate order, whatever order the
// experts ran in, and its ten weights beside them.
kernel void nano_latent_rows(device const float *reduced [[buffer(0)]],
                             device const float *weights [[buffer(1)]],
                             device const float *gain [[buffer(2)]],
                             device float *latent [[buffer(3)]],
                             uint token [[threadgroup_position_in_grid]],
                             uint thread_id [[thread_index_in_threadgroup]]) {
    threadgroup float merged[768];
    threadgroup float scale;
    device const float *rows = reduced + 7680 * token;
    device const float *own = weights + 10 * token;
    for (uint i = thread_id; i < 768; i += 256) {
        float sum = 0.0f;
        for (uint j = 0; j < 10; ++j) sum = sum + rows[768 * j + i] * own[j];
        merged[i] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (thread_id == 0) {
        float energy = 0.0f;
        for (uint i = 0; i < 768; ++i) energy = energy + merged[i] * merged[i];
        scale = 1.0f / nano_root(energy / 768.0f + 1e-5f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = thread_id; i < 768; i += 256) {
        latent[768 * token + i] = merged[i] * scale * gain[i];
    }
}
