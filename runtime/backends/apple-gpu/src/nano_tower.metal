// =============================================================================
// File: nano_tower.metal
// Description: NemoChonk Nano's vision tower between its products: the RMS norms over the residual stream, the two-axis rotary, the gated branch, the merge of two by two patches inside a channel, the image rows' lines, and the exact attention.
// Example: compiled behind whisper.metal, whisper_nax.metal and vision_nax.metal by NanoTower::compile in nano/tower.rs.
// =============================================================================

// A product answers FP32 sums. What stands here turns sums into the rows of the product behind it: FP32 for the exact
// products (nano_tiles.metal), and for the matrix units (nano_units.metal) two rows of FP16 behind one another, the
// values and 2048 times what their rounding left. The residual stream is FP32 either way.

// Whether the norm first adds an update to the stream.
constant uint nt_adding [[function_constant(0)]];
constant bool nt_adds = nt_adding != 0;
// Whether a carried value goes through the tanh GELU.
constant bool nt_gelu = nt_adding != 0;

// The rows of quads T that hold a row, and a quad of it put there, the `quad`th of `quads`.
template <typename T>
constant constexpr uint nt_parts = 1;
template <>
constant constexpr uint nt_parts<half4> = 2;

inline void nt_put(device float4 *out, ulong row, uint quads, uint quad, float4 x) { out[row * quads + quad] = x; }

inline void nt_put(device half4 *out, ulong row, uint quads, uint quad, float4 x) {
    device half4 *own = out + 2 * row * quads + quad;
    const half4 near = half4(x);
    own[0] = near;
    own[quads] = half4((x - float4(near)) * 2048.0f);
}

// A row is one SIMD group's, a thread a quad in 32. A kernel over elements gives a thread NT_TURNS of them, one in
// NT_THREADS, so that starting threads costs less than what they do.
constant constexpr uint NT_LANES = 32;
constant constexpr uint NT_THREADS = 256;
constant constexpr uint NT_TURNS = 16;

#define NT_EACH(at, count)                                                                                 \
    for (uint at = group * NT_THREADS * NT_TURNS + tid, end = min(count, (group + 1) * NT_THREADS * NT_TURNS); at < end; \
         at += NT_THREADS)

// x / sqrt(mean(x * x) + epsilon) of a row of p[0] quads, epsilon the bits in p[1].
inline float nt_inverse(float energy, constant uint *p) {
    return rsqrt(simd_sum(energy) / float(4 * p[0]) + as_type<float>(p[1]));
}

// The picture's patches as rows, zeros behind the values of each. p = {quads, quads a row, quads of values in it}.
template <typename T>
kernel void nt_lay(device const packed_float4 *values [[buffer(0)]],
                   device T *out [[buffer(1)]],
                   constant P8 &args [[buffer(2)]],
                   uint group [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    constant uint *p = args.w;
    NT_EACH(id, p[0]) {
        const uint quad = id % p[1];
        nt_put(out, id / p[1], p[1], quad, quad < p[2] ? float4(values[id / p[1] * p[2] + quad]) : float4(0.0f));
    }
}

// The patch rows normalised and gained where they lie: the residual stream begins.
kernel void nt_start(device float4 *stream [[buffer(0)]],
                     device const packed_float4 *gain [[buffer(1)]],
                     constant P8 &args [[buffer(2)]],
                     uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint quads = args.w[0];
    device float4 *own = stream + ulong(row) * quads;
    float energy = 0.0f;
    for (uint i = lane; i < quads; i += NT_LANES) energy += dot(own[i], own[i]);
    const float inverse = nt_inverse(energy, args.w);
    for (uint i = lane; i < quads; i += NT_LANES) own[i] = own[i] * inverse * float4(gain[i]);
}

// A row of the stream, with the update of the branch behind it added where there is one, normalised and gained into
// the row the next products read.
template <typename T>
kernel void nt_read(device float4 *stream [[buffer(0)]],
                    device const packed_float4 *gain [[buffer(1)]],
                    device T *out [[buffer(2)]],
                    constant P8 &args [[buffer(3)]],
                    device const float4 *update [[buffer(4), function_constant(nt_adds)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint quads = args.w[0];
    const ulong first = ulong(row) * quads;
    device float4 *own = stream + first;
    float energy = 0.0f;
    for (uint i = lane; i < quads; i += NT_LANES) {
        float4 x = own[i];
        if (nt_adds) {
            x += update[first + i];
            own[i] = x;
        }
        energy += dot(x, x);
    }
    const float inverse = nt_inverse(energy, args.w);
    for (uint i = lane; i < quads; i += NT_LANES) nt_put(out, row, quads, i, own[i] * inverse * float4(gain[i]));
}

// Q and K turned, and Q, K and V as the attention reads them. Channels 2j and 2j + 1 of a head turn together, the first
// half of a head's pairs by the patch's row and the second by its column. `turns` holds (cos, sin) of the first half's
// pairs for every row, then of the second half's for every column.
// p = {rows, quads a row, quads a head, first row, patches across, sides of the table}. The units do it in their tiles.
kernel void nt_turn(device const float4 *q [[buffer(0)]],
                    device const float4 *k [[buffer(1)]],
                    device const float4 *v [[buffer(2)]],
                    device const float4 *turns [[buffer(3)]],
                    device float4 *q_out [[buffer(4)]],
                    device float4 *k_out [[buffer(5)]],
                    device float4 *v_out [[buffer(6)]],
                    constant P8 &args [[buffer(7)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    constant uint *p = args.w;
    const uint quads = p[1], head = p[2], section = head / 2;
    NT_EACH(id, p[0] * quads) {
        const uint patch = p[3] + id / quads;
        const uint own = id % quads % head;
        // a quad is two pairs, so (cos, sin, cos, sin)
        const uint at =
            own < section ? patch / p[4] * section + own : (p[5] + patch % p[4]) * section + own - section;
        const float4 turn = turns[at];
        const float4 cosine = turn.xxzz, sine = float4(-turn.y, turn.y, -turn.w, turn.w);
        q_out[id] = q[id] * cosine + q[id].yxwz * sine;
        k_out[id] = k[id] * cosine + k[id].yxwz * sine;
        v_out[id] = v[id];
    }
}

// up * silu(gate), which the units do in their tiles too. p = {quads}.
kernel void nt_gate(device const float4 *up [[buffer(0)]],
                    device const float4 *gate [[buffer(1)]],
                    device float4 *out [[buffer(2)]],
                    constant P8 &args [[buffer(3)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]]) {
    NT_EACH(id, args.w[0]) out[id] = up[id] * gate[id] / (1.0f + exp(-gate[id]));
}

// The four patches of a merged cell read as one row, inside each channel: value 4c + l is channel c of patch l, the
// patches in reading order. p = {cells, quads of a patch's row, cells across}.
template <typename T>
kernel void nt_merge(device const T *rows [[buffer(0)]],
                     device T *cells [[buffer(1)]],
                     constant P8 &args [[buffer(2)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    constant uint *p = args.w;
    const uint quads = p[1], across = p[2];
    constexpr uint PARTS = nt_parts<T>;
    NT_EACH(id, p[0] * PARTS * quads) {
        const uint row = id / quads, quad = id % quads;
        const uint cell = row / PARTS, part = row % PARTS;
        const ulong first = (ulong(cell / across) * 2 * across + cell % across) * 2;
        T own[4];
        for (uint l = 0; l < 4; ++l) {
            const ulong patch = first + (l & 1) + ulong(l >> 1) * 2 * across;
            own[l] = rows[(patch * PARTS + part) * quads + quad];
        }
        for (uint c = 0; c < 4; ++c) cells[ulong(id) * 4 + c] = T(own[0][c], own[1][c], own[2][c], own[3][c]);
    }
}

// Sums to rows, through the tanh GELU where it is asked for. p = {quads, quads a row}.
template <typename T>
kernel void nt_carry(device const float4 *sums [[buffer(0)]],
                     device T *out [[buffer(1)]],
                     constant P8 &args [[buffer(2)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    constant uint *p = args.w;
    NT_EACH(id, p[0]) {
        float4 own = sums[id];
        if (nt_gelu) {
            for (uint c = 0; c < 4; ++c) own[c] = gelu_tanh(own[c]);
        }
        nt_put(out, id / p[1], p[1], id % p[1], own);
    }
}

// Sums to the image rows, FP16. A row is put behind as many others as lines of p[2] rows end before it, which leaves a
// break row's place between two lines. p = {quads, quads a row, rows a line}.
kernel void nt_lines(device const float4 *sums [[buffer(0)]],
                     device half4 *out [[buffer(1)]],
                     constant P8 &args [[buffer(2)]],
                     uint group [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]]) {
    constant uint *p = args.w;
    NT_EACH(id, p[0]) out[id + id / p[1] / p[2] * p[1]] = half4(sums[id]);
}

// **The exact attention**: every score, share and sum in FP32, a query of a head a group of 128 threads. A thread walks
// every 128th key and keeps its shares against the best score it has met; the threads are joined against the best of
// all. p as vt_nax_attention's, a head 128 channels.
kernel void nt_attention(device const float4 *query [[buffer(0)]],
                         device const float4 *keys [[buffer(1)]],
                         device const float4 *values [[buffer(2)]],
                         device float4 *output [[buffer(3)]],
                         constant P8 &args [[buffer(4)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint QUADS = 32, THREADS = 128;
    threadgroup float shared[THREADS / 32];
    threadgroup float4 joined[THREADS / 32][QUADS];
    constant uint *p = args.w;
    const ulong stride = p[3] / 4;
    const uint head = group.x * QUADS;
    const float scale = as_type<float>(p[4]);
    float4 own[QUADS], sums[QUADS];
    for (uint c = 0; c < QUADS; ++c) {
        own[c] = query[ulong(group.y) * stride + head + c];
        sums[c] = 0.0f;
    }
    float best = -INFINITY, total = 0.0f;
    for (uint at = tid; at < p[1]; at += THREADS) {
        const ulong row = ulong(at) * stride + head;
        float score = 0.0f;
        for (uint c = 0; c < QUADS; ++c) score += dot(own[c], keys[row + c]);
        score *= scale;
        if (score > best) {
            const float fall = exp(best - score);
            total *= fall;
            for (uint c = 0; c < QUADS; ++c) sums[c] *= fall;
            best = score;
        }
        const float share = exp(score - best);
        total += share;
        for (uint c = 0; c < QUADS; ++c) sums[c] += share * values[row + c];
    }
    const float fall = exp(best - block_max(best, shared, tid, THREADS, lane, simd_group));
    total = block_sum(total * fall, shared, tid, THREADS, lane, simd_group);
    for (uint c = 0; c < QUADS; ++c) {
        const float4 sum = simd_sum(sums[c] * fall);
        if (lane == 0) joined[simd_group][c] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < QUADS) {
        float4 sum = 0.0f;
        for (uint i = 0; i < THREADS / 32; ++i) sum += joined[i][tid];
        output[ulong(group.y) * stride + head + tid] = sum / total;
    }
}

#define NT_KERNELS(name, T)                                                                                           \
    template [[host_name("nt_lay_" name)]] kernel void nt_lay<T>(device const packed_float4 *, device T *,            \
                                                                 constant P8 &, uint, uint);                          \
    template [[host_name("nt_read_" name)]] kernel void nt_read<T>(device float4 *, device const packed_float4 *,     \
                                                                   device T *, constant P8 &, device const float4 *,  \
                                                                   uint, uint);                                       \
    template [[host_name("nt_merge_" name)]] kernel void nt_merge<T>(device const T *, device T *, constant P8 &,     \
                                                                     uint, uint);                                     \
    template [[host_name("nt_carry_" name)]] kernel void nt_carry<T>(device const float4 *, device T *,               \
                                                                     constant P8 &, uint, uint);
NT_KERNELS("half", half4)
NT_KERNELS("float", float4)
