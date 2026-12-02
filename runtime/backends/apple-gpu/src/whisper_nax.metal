// =============================================================================
// File: whisper_nax.metal
// Description: The Whisper encoder's products on the Apple matrix units (Metal Performance Primitives `matmul2d`): f32 activations rounded to half in registers, f16 weights staged through threadgroup memory, float sums, and the bias, GELU and residual epilogue of `ws_gemm`.
// Example: compiled after whisper.metal, which supplies `P8` and `gelu_exact`.
// =============================================================================

#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// A threadgroup computes WSN_BM tokens by WSN_BN weight rows, K in chunks of WSN_BK, on a WSN_WM x
// WSN_WN grid of SIMD groups each owning a block of the output in registers (the layout of
// `nax_gemm_h` in kernels_mpp.metal). Needs depth % WSN_BK == 0 and 8-byte aligned weights.
constant uint WSN_BM = 128;
constant uint WSN_BN = 64;
constant uint WSN_BK = 128;
constant uint WSN_BKP = WSN_BK + 8;
constant uint WSN_WM = 4;
constant uint WSN_WN = 2;
constant uint WSN_THREADS = WSN_WM * WSN_WN * 32;

// C[M, N] = A[M, K] . W[N, K]^T (+ bias[N]) (gelu) (+ residual[M, N]); p = {M, N, K, flags} as ws_gemm.
// A is half, C is float or half: the activations of the encoder stay half between products.
template <typename Out>
kernel void ws_nax_gemm(device const half *a [[buffer(0)]], device const half *w [[buffer(1)]],
                        device const float *bias [[buffer(2)]],
                        device const float *residual [[buffer(3)]], device Out *c [[buffer(4)]],
                        constant P8 &args [[buffer(5)]], uint2 tile [[threadgroup_position_in_grid]],
                        uint thread_index [[thread_index_in_threadgroup]],
                        uint simd_gid [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constant uint *p = args.w;
    const uint tokens = p[0], rows = p[1], columns = p[2], flags = p[3];
    threadgroup half staged[WSN_BN * WSN_BKP];
    constexpr uint SM = WSN_BM / WSN_WM;
    constexpr uint SN = WSN_BN / WSN_WN;
    constexpr uint TM = SM / 16;
    constexpr uint TN = SN / 32;

    const uint first_row = tile.x * WSN_BN;
    const uint first_token = tile.y * WSN_BM;
    const uint tm = SM * (simd_gid / WSN_WN);
    const uint tn = SN * (simd_gid % WSN_WN);
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;

    constexpr auto descriptor = matmul2d_descriptor(
        16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descriptor, execution_simdgroup> op;
    auto ct_a = op.get_left_input_cooperative_tensor<half, half, float>();
    auto ct_b = op.get_right_input_cooperative_tensor<half, half, float>();
    auto ct_c = op.get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), float>();

    float acc[TM][TN][16];
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < TN; ++j) {
            #pragma unroll
            for (uint e = 0; e < 16; ++e) {
                acc[i][j][e] = 0.0f;
            }
        }
    }
    uint a_row[TM][2];
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint ri = 0; ri < 2; ++ri) {
            a_row[i][ri] = min(first_token + tm + i * 16 + fm + 8 * ri, tokens - 1);
        }
    }

    for (uint k0 = 0; k0 < columns; k0 += WSN_BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        // Four halves an item: WSN_BN rows of WSN_BK / 4 items.
        for (uint item = thread_index; item < WSN_BN * (WSN_BK / 4); item += WSN_THREADS) {
            const uint r = item / (WSN_BK / 4);
            const uint part = item % (WSN_BK / 4);
            half4 v = half4(0.0h);
            if (first_row + r < rows) {
                v = *(device const half4 *)(w + ulong(first_row + r) * columns + k0 + part * 4);
            }
            *(threadgroup half4 *)(staged + r * WSN_BKP + part * 4) = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < WSN_BK; kk += 32) {
            half af[TM][2][8];
            #pragma unroll
            for (uint i = 0; i < TM; ++i) {
                #pragma unroll
                for (uint tk = 0; tk < 2; ++tk) {
                    #pragma unroll
                    for (uint ri = 0; ri < 2; ++ri) {
                        half4 v = *(device const half4 *)(
                            a + ulong(a_row[i][ri]) * columns + k0 + kk + tk * 16 + fn);
                        af[i][tk][ri * 4 + 0] = v.x;
                        af[i][tk][ri * 4 + 1] = v.y;
                        af[i][tk][ri * 4 + 2] = v.z;
                        af[i][tk][ri * 4 + 3] = v.w;
                    }
                }
            }
            #pragma unroll
            for (uint j = 0; j < TN; ++j) {
                half bf[2][2][8];
                #pragma unroll
                for (uint tk = 0; tk < 2; ++tk) {
                    #pragma unroll
                    for (uint nn = 0; nn < 2; ++nn) {
                        #pragma unroll
                        for (uint ri = 0; ri < 2; ++ri) {
                            half4 v = *(threadgroup const half4 *)(
                                staged + (tn + j * 32 + nn * 16 + fm + 8 * ri) * WSN_BKP + kk
                                + tk * 16 + fn);
                            bf[tk][nn][ri * 4 + 0] = v.x;
                            bf[tk][nn][ri * 4 + 1] = v.y;
                            bf[tk][nn][ri * 4 + 2] = v.z;
                            bf[tk][nn][ri * 4 + 3] = v.w;
                        }
                    }
                }
                #pragma unroll
                for (uint i = 0; i < TM; ++i) {
                    #pragma unroll
                    for (uint e = 0; e < 16; ++e) {
                        ct_c[e] = acc[i][j][e];
                    }
                    #pragma unroll
                    for (uint tk = 0; tk < 2; ++tk) {
                        #pragma unroll
                        for (uint e = 0; e < 8; ++e) {
                            ct_a[e] = af[i][tk][e];
                            ct_b[e] = bf[tk][0][e];
                            ct_b[8 + e] = bf[tk][1][e];
                        }
                        op.run(ct_a, ct_b, ct_c);
                    }
                    #pragma unroll
                    for (uint e = 0; e < 16; ++e) {
                        acc[i][j][e] = ct_c[e];
                    }
                }
            }
        }
    }
    #pragma unroll
    for (uint i = 0; i < TM; ++i) {
        #pragma unroll
        for (uint j = 0; j < TN; ++j) {
            #pragma unroll
            for (uint nn = 0; nn < 2; ++nn) {
                #pragma unroll
                for (uint ri = 0; ri < 2; ++ri) {
                    const uint token = first_token + tm + i * 16 + fm + 8 * ri;
                    const uint column = first_row + tn + j * 32 + nn * 16 + fn;
                    if (token < tokens) {
                        #pragma unroll
                        for (uint e = 0; e < 4; ++e) {
                            if (column + e < rows) {
                                float value = acc[i][j][nn * 8 + ri * 4 + e];
                                if (flags & 1u) {
                                    value += bias[column + e];
                                }
                                if (flags & 8u) {
                                    value = gelu_tanh(value);
                                } else if (flags & 2u) {
                                    value = gelu_exact(value);
                                }
                                const ulong at = ulong(token) * rows + column + e;
                                if (flags & 4u) {
                                    value += residual[at];
                                }
                                c[at] = Out(value);
                            }
                        }
                    }
                }
            }
        }
    }
}

#define WS_NAX_GEMM(name, type)                                                                    \
    template [[host_name(name)]] kernel void ws_nax_gemm<type>(                                    \
        device const half *a [[buffer(0)]], device const half *w [[buffer(1)]],                   \
        device const float *bias [[buffer(2)]], device const float *residual [[buffer(3)]],       \
        device type *c [[buffer(4)]], constant P8 &args [[buffer(5)]],                            \
        uint2 tile [[threadgroup_position_in_grid]], uint thread_index [[thread_index_in_threadgroup]], \
        uint simd_gid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]);

WS_NAX_GEMM("ws_nax_gemm_f32", float)
WS_NAX_GEMM("ws_nax_gemm_h", half)

// Bidirectional attention of the speech encoder, one head width (64), on the matrix units: sixteen
// query rows to a SIMD group, four groups a threadgroup, the keys 32 at a time through an online
// softmax in exp2 (the structure of `encoder_attention_nax_f16` in kernels_mpp.metal, without its
// paging). Queries, keys and values are the engine's f32 rows, rounded to half in registers.
// p = {queries, keys, heads, unused, scale bits}; grid x the heads, y the 64-row query tiles.
constant uint WSN_SIMD_GROUPS = 4;

kernel void ws_nax_attention(device const float *query [[buffer(0)]],
                             device const float *keys [[buffer(1)]],
                             device const float *values [[buffer(2)]],
                             device half *output [[buffer(3)]], constant P8 &args [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint lane [[thread_index_in_simdgroup]],
                             uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint D = 64;
    constant uint *p = args.w;
    const uint queries = p[0], total_positions = p[1], heads = p[2];
    const float scale = as_type<float>(p[4]);
    const uint head = group.x;
    const uint first_token = (group.y * WSN_SIMD_GROUPS + simd_group) * 16;
    if (first_token >= queries) {
        return;
    }
    const uint last_token = min(first_token + 16, queries) - 1;
    const uint qid = lane >> 2;
    const uint fm = (qid & 4) | ((lane >> 1) & 3);
    const uint fn = ((qid & 2) | (lane & 1)) * 4;
    const ulong stride = ulong(heads) * D;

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
            float4 v = *(device const float4 *)(query + ulong(token) * stride + head * D + id * 16 + fn);
            q_frag[id][ri * 4 + 0] = half(v.x);
            q_frag[id][ri * 4 + 1] = half(v.y);
            q_frag[id][ri * 4 + 2] = half(v.z);
            q_frag[id][ri * 4 + 3] = half(v.w);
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
        ulong base[4];
        #pragma unroll
        for (uint nn = 0; nn < 2; ++nn) {
            #pragma unroll
            for (uint ri = 0; ri < 2; ++ri) {
                uint position = min(first_position + nn * 16 + fm + 8 * ri, total_positions - 1);
                base[nn * 2 + ri] = ulong(position) * stride + head * D;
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
                    float4 k = *(device const float4 *)(keys + base[nn * 2 + ri] + id * 16 + fn);
                    ct_b[nn * 8 + ri * 4 + 0] = half(k.x);
                    ct_b[nn * 8 + ri * 4 + 1] = half(k.y);
                    ct_b[nn * 8 + ri * 4 + 2] = half(k.z);
                    ct_b[nn * 8 + ri * 4 + 3] = half(k.w);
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
                        float4 v = *(device const float4 *)(values + base[ik * 2 + ri] + c * 32 + nn * 16 + fn);
                        vb[nn * 8 + ri * 4 + 0] = half(v.x);
                        vb[nn * 8 + ri * 4 + 1] = half(v.y);
                        vb[nn * 8 + ri * 4 + 2] = half(v.z);
                        vb[nn * 8 + ri * 4 + 3] = half(v.w);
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
        if (row_valid[ri]) {
            device half *destination = output + ulong(row_token[ri]) * stride + head * D;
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
