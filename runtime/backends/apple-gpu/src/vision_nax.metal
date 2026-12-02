// =============================================================================
// File: vision_nax.metal
// Description: The Qwen3-VL vision tower's bidirectional attention on the matrix units (ADR-0065, TF-P02-104): head slot 96 (72 real channels), hand-mapped like whisper_nax.metal, so compiled only where the device's cooperative tensors have that layout.
// Example: compiled after whisper.metal, whisper_nax.metal and vision.metal by `vision::Pipelines::compile`.
// =============================================================================

// Bidirectional attention over a window, head slot 96 (72 real channels, the rest zero), on the
// matrix units: `ws_nax_attention` with the head width 96 and an input row stride in p[3] (queries,
// keys and values are half, bound at their column blocks of one fused row). Output half rows of
// heads * 96. p = {queries, keys, heads, row stride in floats, scale bits}.
kernel void vt_nax_attention(device const half *query [[buffer(0)]],
                             device const half *keys [[buffer(1)]],
                             device const half *values [[buffer(2)]],
                             device half *output [[buffer(3)]], constant P8 &args [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]],
                             uint thread_in_group [[thread_index_in_threadgroup]]) {
    constexpr uint D = 96;
    threadgroup half tile_k[32 * 96];
    threadgroup half tile_v[32 * 96];
    constant uint *p = args.w;
    const uint queries = p[0], total_positions = p[1], heads = p[2];
    const float scale = as_type<float>(p[4]);
    const uint head = group.x;
    const uint first_token = (group.y * WSN_SIMD_GROUPS + simd_group) * 16;
    // A group whose queries are all past the end still loads tiles and meets the barriers.
    const bool idle = first_token >= queries;
    const uint last_token = idle ? 0 : min(first_token + 16, queries) - 1;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const ulong stride = ulong(p[3]);
    const ulong out_stride = ulong(heads) * D;

    constexpr auto descriptor_s = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descriptor_o = matmul2d_descriptor(
        16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor_s, execution_simdgroup> op_s;
    matmul2d<descriptor_o, execution_simdgroup> op_o;

    uint row_token[2];
    bool row_valid[2];
    for (uint ri = 0; ri < 2; ++ri) {
        row_token[ri] = first_token + fm + 8 * ri;
        row_valid[ri] = row_token[ri] <= last_token;
    }
    half q_frag[D / 16][8];
    #pragma unroll
    for (uint id = 0; id < D / 16; ++id) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            uint token = min(row_token[ri], last_token);
            half4 v = *(device const half4 *)(query + ulong(token) * stride + head * D + id * 16 + fn);
            q_frag[id][ri * 4 + 0] = v.x;
            q_frag[id][ri * 4 + 1] = v.y;
            q_frag[id][ri * 4 + 2] = v.z;
            q_frag[id][ri * 4 + 3] = v.w;
        }
    }
    float o[D / 32][16];
    #pragma unroll
    for (uint c = 0; c < D / 32; ++c) {
        #pragma unroll
        for (uint e = 0; e < 16; ++e) {
            o[c][e] = 0.0f;
        }
    }
    constexpr float NEG = -1.0e30f;
    float row_max[2] = {NEG, NEG};
    float row_sum[2] = {0.0f, 0.0f};
    const float scale2 = scale * 1.44269504089f;

    for (uint first_position = 0; first_position < total_positions; first_position += 32) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = thread_in_group; i < 32 * (D / 4); i += WSN_SIMD_GROUPS * 32) {
            const uint row = i / (D / 4), col = (i % (D / 4)) * 4;
            const ulong source = ulong(min(first_position + row, total_positions - 1)) * stride + head * D + col;
            *(threadgroup half4 *)(tile_k + row * D + col) = *(device const half4 *)(keys + source);
            *(threadgroup half4 *)(tile_v + row * D + col) = *(device const half4 *)(values + source);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint base[4];
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                uint local = min(nn * 16 + fm + 8 * ri, total_positions - 1 - first_position);
                base[nn * 2 + ri] = local * D;
            }
        }
        auto ct_a = op_s.get_left_input_cooperative_tensor<half, half, float>();
        auto ct_b = op_s.get_right_input_cooperative_tensor<half, half, float>();
        auto ct_c = op_s.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();
        #pragma unroll
        for (uint i = 0; i < 16; ++i) {
            ct_c[i] = 0.0f;
        }
        #pragma unroll
        for (uint id = 0; id < D / 16; ++id) {
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                ct_a[i] = q_frag[id][i];
            }
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    half4 k = *(threadgroup const half4 *)(tile_k + base[nn * 2 + ri] + id * 16 + fn);
                    ct_b[nn * 8 + ri * 4 + 0] = k.x;
                    ct_b[nn * 8 + ri * 4 + 1] = k.y;
                    ct_b[nn * 8 + ri * 4 + 2] = k.z;
                    ct_b[nn * 8 + ri * 4 + 3] = k.w;
                }
            }
            op_s.run(ct_a, ct_b, ct_c);
        }
        float s[16];
        float local_max[2] = {NEG, NEG};
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    uint position = first_position + nn * 16 + fn + j;
                    float value = position < total_positions ? ct_c[nn * 8 + ri * 4 + j] * scale2 : NEG;
                    s[nn * 8 + ri * 4 + j] = value;
                    local_max[ri] = max(local_max[ri], value);
                }
            }
        }
        float factor[2];
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            float m = local_max[ri];
            m = max(m, simd_shuffle_xor(m, ushort(1)));
            m = max(m, simd_shuffle_xor(m, ushort(8)));
            float next = max(row_max[ri], m);
            factor[ri] = exp2(row_max[ri] - next);
            row_max[ri] = next;
        }
        float sum_now[2] = {0.0f, 0.0f};
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                #pragma unroll
                for (uint j = 0; j < 4; ++j) {
                    float value = s[nn * 8 + ri * 4 + j];
                    float w = value <= -1.0e29f ? 0.0f : exp2(value - row_max[ri]);
                    s[nn * 8 + ri * 4 + j] = w;
                    sum_now[ri] += w;
                }
            }
        }
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            row_sum[ri] = row_sum[ri] * factor[ri] + sum_now[ri];
        }
        // A step where no row's maximum moved rescales nothing: every factor is exactly one, and a product with
        // one is the accumulator itself (a subnormal one included: what follows adds a P V of at least 2^-48 or
        // nothing, and the output's own product flushes it as a product with one would have).
        if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
            #pragma unroll
            for (uint c = 0; c < D / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        #pragma unroll
                        for (uint j = 0; j < 4; ++j) {
                            o[c][nn * 8 + ri * 4 + j] *= factor[ri];
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (uint ik = 0; ik < 2; ++ik) {
            auto va = op_o.get_left_input_cooperative_tensor<half, half, float>();
            auto vb = op_o.get_right_input_cooperative_tensor<half, half, float>();
            auto vc = op_o.get_destination_cooperative_tensor<decltype(va), decltype(vb), float>();
            #pragma unroll
            for (uint i = 0; i < 8; ++i) {
                va[i] = half(s[ik * 8 + i]);
            }
            #pragma unroll
            for (uint c = 0; c < D / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        half4 v = *(threadgroup const half4 *)(tile_v + base[ik * 2 + ri] + c * 32 + nn * 16 + fn);
                        vb[nn * 8 + ri * 4 + 0] = v.x;
                        vb[nn * 8 + ri * 4 + 1] = v.y;
                        vb[nn * 8 + ri * 4 + 2] = v.z;
                        vb[nn * 8 + ri * 4 + 3] = v.w;
                    }
                }
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    vc[i] = o[c][i];
                }
                op_o.run(va, vb, vc);
                #pragma unroll
                for (uint i = 0; i < 16; ++i) {
                    o[c][i] = vc[i];
                }
            }
        }
    }
    float inverse[2];
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        float total = row_sum[ri];
        total += simd_shuffle_xor(total, ushort(1));
        total += simd_shuffle_xor(total, ushort(8));
        inverse[ri] = total > 0.0f ? 1.0f / total : 0.0f;
    }
    #pragma unroll
    for (uint ri = 0; ri < 2; ++ri) {
        if (!idle && row_valid[ri]) {
            device half *destination = output + ulong(row_token[ri]) * out_stride + head * D;
            #pragma unroll
            for (uint c = 0; c < D / 32; ++c) {
                #pragma unroll
                for (uint nn = 0; nn < 2; ++nn) {
                    float4 v = float4(o[c][nn * 8 + ri * 4 + 0], o[c][nn * 8 + ri * 4 + 1],
                                      o[c][nn * 8 + ri * 4 + 2], o[c][nn * 8 + ri * 4 + 3]);
                    *(device half4 *)(destination + c * 32 + nn * 16 + fn) = half4(v * inverse[ri]);
                }
            }
        }
    }
}
