// =============================================================================
// File: vision.metal
// Description: The Qwen3-VL vision tower's own kernels on Metal (ADR-0065, TF-P02-104): the vision rotary over a head padded from 72 to 96 channels, and the twins of its matrix-unit attention (vision_nax.metal) for a device without the hand layout: on simdgroup matrices (`vt_sg_attention`) and scalar (`vt_plain_attention`, the reference). Compiled after whisper.metal (and whisper_nax.metal where the device has the layout), whose gemm (flag 8: tanh GELU), layer norm and `P8` it shares.
// Example: compiled with the Whisper sources by `vision::VisionPipelines::compile`.
// =============================================================================

// The vision rotary on f32 Q and K rows in place. A head holds 72 real channels (pairs j and j + 36)
// in a 96-wide slot; pair j of token t turns by the table's cosine and sine at [t * 36 + j]. The
// table holds the row angle for j < 18 and the column angle for j >= 18 (the host builds it).
// p = {tokens, heads, row stride in floats, slot width (96), pairs (36)}; the Q block starts at the
// binding, the K block is bound separately; grid x pairs, y heads, z tokens.
kernel void vt_rotary(device const float *table [[buffer(0)]], device float *rows [[buffer(1)]],
                      constant P8 &args [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    constant uint *p = args.w;
    const uint tokens = p[0], heads = p[1], pairs = p[4];
    const ulong stride = ulong(p[2]);
    const uint slot = p[3];
    const uint pair = id.x, head = id.y, token = id.z;
    if (pair >= pairs || head >= heads || token >= tokens) {
        return;
    }
    const float cosine = table[ulong(token) * pairs * 2 + pair];
    const float sine = table[ulong(token) * pairs * 2 + pairs + pair];
    device float *base = rows + ulong(token) * stride + head * slot;
    const float x0 = base[pair];
    const float x1 = base[pair + pairs];
    base[pair] = x0 * cosine - x1 * sine;
    base[pair + pairs] = x0 * sine + x1 * cosine;
}

// The fused Q, K and V rows, f32 after the rotary, to half: p = {quads}.
kernel void vt_to_half(device const float4 *source [[buffer(0)]], device half4 *destination [[buffer(1)]],
                       constant P8 &args [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    if (id < args.w[0]) {
        destination[id] = half4(source[id]);
    }
}


// The scalar twin of `vt_nax_attention` (the reference `vt_sg_attention` is compared against): the same
// arguments (p = {queries, keys, heads, row stride in halves, scale bits}), head slot 96, half in and out, an online softmax in
// f32 over blocks of 128 keys. One threadgroup of 128 threads a (head, query): grid x the heads, y the queries.
kernel void vt_plain_attention(device const half *query [[buffer(0)]],
                               device const half *keys [[buffer(1)]],
                               device const half *values [[buffer(2)]],
                               device half *output [[buffer(3)]], constant P8 &args [[buffer(4)]],
                               uint2 group [[threadgroup_position_in_grid]],
                               uint t [[thread_index_in_threadgroup]]) {
    constexpr uint D = 96;
    constexpr uint BLOCK = 128;
    threadgroup float q[D];
    threadgroup float scores[BLOCK];
    constant uint *p = args.w;
    const uint positions = p[1], heads = p[2];
    const float scale = as_type<float>(p[4]);
    const ulong stride = ulong(p[3]);
    const uint head = group.x, token = group.y;
    if (t < D) {
        q[t] = float(query[ulong(token) * stride + head * D + t]);
    }
    float running_max = -INFINITY, running_sum = 0.0f, acc = 0.0f;
    for (uint first = 0; first < positions; first += BLOCK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float score = -INFINITY;
        if (first + t < positions) {
            device const half *key = keys + ulong(first + t) * stride + head * D;
            float dot = 0.0f;
            for (uint d = 0; d < D; ++d) {
                dot = fma(q[d], float(key[d]), dot);
            }
            score = dot * scale;
        }
        scores[t] = score;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint count = min(BLOCK, positions - first);
        float block_max = -INFINITY;
        for (uint j = 0; j < count; ++j) {
            block_max = max(block_max, scores[j]);
        }
        const float new_max = max(running_max, block_max);
        const float correction = running_max == -INFINITY ? 0.0f : exp(running_max - new_max);
        float block_sum = 0.0f, mix = 0.0f;
        for (uint j = 0; j < count; ++j) {
            const float weight = exp(scores[j] - new_max);
            block_sum += weight;
            if (t < D) {
                mix = fma(weight, float(values[ulong(first + j) * stride + head * D + t]), mix);
            }
        }
        running_sum = running_sum * correction + block_sum;
        acc = acc * correction + mix;
        running_max = new_max;
    }
    if (t < D) {
        output[ulong(token) * (ulong(heads) * D) + head * D + t] = half(acc / running_sum);
    }
}

// The tower's attention on simdgroup matrices (any Apple7+ device; `wsg_attention` in whisper.metal):
// `vt_nax_attention`'s arguments (half rows with the input row stride in p[3], head slot 96, half output rows of
// heads * 96) and grid (x the heads, y 64-row query tiles), 256 threads.
kernel void vt_sg_attention(device const half *query [[buffer(0)]],
                            device const half *keys [[buffer(1)]],
                            device const half *values [[buffer(2)]],
                            device half *output [[buffer(3)]], constant P8 &args [[buffer(4)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint thread_in_group [[thread_index_in_threadgroup]]) {
    constexpr uint D = 96;
    threadgroup half kv[2 * WSG_ATT_KEYS * (D + 8)];
    threadgroup float scratch[WSG_ATT_GROUPS * WSG_ATT_SCRATCH];
    wsg_attention<half, D>(query, keys, values, output, args.w, ulong(args.w[3]), group, lane,
                           simd_group, thread_in_group, kv, scratch);
}
