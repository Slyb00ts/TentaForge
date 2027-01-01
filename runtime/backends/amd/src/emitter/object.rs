// =============================================================================
// File: object.rs
// Description: Deterministic ELF64/HSA v6 images, descriptor relocations, and manifests.
// Example: Emitter::gfx1201().emit_f32_add()
// =============================================================================

use super::gemma4_program::Gemma4Kernel;
use super::graph_program::GraphKernel;
use super::hash::sha256;
use super::nano_tower_program::NanoTowerKernel;
use super::post_norm_program::PostNormKernel;
use super::vits_program::VitsKernel;
use super::whisper_program::WhisperKernel;
use super::{
    ArgmaxPickKernelIr, AttentionDecodeFusedFp8H4KernelIr, AttentionDecodeFusedFp8H8KernelIr,
    AttentionDecodeFusedFp8H12KernelIr, AttentionDecodeFusedFp8H16KernelIr,
    AttentionDecodeFusedFp8KernelIr, AttentionDecodeFusedH4KernelIr,
    AttentionDecodeFusedH8KernelIr, AttentionDecodeFusedH12KernelIr,
    AttentionDecodeFusedH16KernelIr, AttentionDecodeFusedKernelIr,
    AttentionDecodeInt4KeysFp8ValuesKernelIr, AttentionDecodeInt4KeysKernelIr,
    AttentionDecodeKernelIr, AttentionDecodeMha128KernelIr, AttentionDecodeRowsFp8H4KernelIr,
    AttentionDecodeRowsFp8H8KernelIr, AttentionDecodeRowsFp8H12KernelIr,
    AttentionDecodeRowsFp8H16KernelIr, AttentionDecodeRowsFp8KernelIr,
    AttentionDecodeRowsH4KernelIr, AttentionDecodeRowsH8KernelIr, AttentionDecodeRowsH12KernelIr,
    AttentionDecodeRowsH16KernelIr, AttentionDecodeRowsKernelIr, AttentionDecodeRowsMha128KernelIr,
    AttentionFlashDflashKernelIr, AttentionFlashDspineKernelIr, AttentionFlashFp8CacheH6KernelIr,
    AttentionFlashFp8CacheH12KernelIr, AttentionFlashFp8CacheKernelIr, AttentionFlashFp8H6KernelIr,
    AttentionFlashFp8H12KernelIr, AttentionFlashFp8KernelIr,
    AttentionFlashFp8KeysFp8ValuesH4KernelIr, AttentionFlashFp8KeysFp8ValuesH8KernelIr,
    AttentionFlashFp8KeysFp8ValuesH12KernelIr, AttentionFlashFp8KeysFp8ValuesH16KernelIr,
    AttentionFlashFp8KeysFp8ValuesKernelIr, AttentionFlashH4KernelIr, AttentionFlashH8KernelIr,
    AttentionFlashH12KernelIr, AttentionFlashH16KernelIr,
    AttentionFlashH64x32BidirectionalKernelIr, AttentionFlashH128KernelIr,
    AttentionFlashH128x32KernelIr, AttentionFlashInt4KeysFp8ValuesKernelIr,
    AttentionFlashInt4KeysKernelIr, AttentionFlashKernelIr, AttentionFlashMha128KernelIr,
    AttentionFlashWideGridH6KernelIr, AttentionFlashWideGridH12KernelIr,
    AttentionFlashWideGridKernelIr, AttentionFlashWideH6KernelIr, AttentionFlashWideH12KernelIr,
    AttentionFlashWideInt4KeysFp8ValuesKernelIr, AttentionFlashWideKernelIr,
    AttentionFlashWideQ8KernelIr, AttentionFlashWideQ8Kv1KernelIr, AttentionFlashWideQ16KernelIr,
    AttentionFlashWideQ16Kv2KernelIr, AttentionFp8FoldKernelIr, AttentionFp8KernelIr,
    AttentionFp8SharedKernelIr, AttentionGridMergeKernelIr, AttentionHeadRowsQ8Kv1KernelIr,
    AttentionHeadRowsQ16Kv2KernelIr, AttentionPrefillKernelIr, AttentionWideGridKernelIr,
    AttentionWideIndexedKernelIr, AttentionWideIndexedKv1KernelIr,
    AttentionWideInt4KeysFp8ValuesKernelIr, AttentionWideKernelIr, AttentionWideRowsKernelIr,
    AttentionWideTiledKernelIr, Bf16GemmF16KernelIr, Bf16GemmF16T1KernelIr, Bf16GemmF16T16KernelIr,
    Bf16GemmF16T32KernelIr, Bf16RerankKernelIr, ChainIdsKernelIr, ConvCausalKernelIr,
    CopyColumnsKernelIr, CopyFlatKernelIr, CopyListKernelIr, DeltaChunkedKernelIr,
    DeltaRuleF16KernelIr, DeltaRuleKernelIr, DeltaRuleSigmoidKernelIr, DeltaSplitKernelIr,
    DeltaWmmaKernelIr, DflashConvKernelIr, DspineBridgeKernelIr, ElementwiseKernelIr,
    EmbedGatherBf16KernelIr, EmbedGatherKernelIr, EmbedGatherQ4KernelIr, EmbedGatherQ5KernelIr,
    EmbedGatherQ6KernelIr, EmbedGatherQ8KernelIr, Emitter, EmitterError, ExchangeFlagsKernelIr,
    F16GemmF16KernelIr, F16GemmF16T16KernelIr, F16GemmF16T32KernelIr, F16GemmF16T128KernelIr,
    F32AddKernelIr, F32ArgmaxKernelIr, F32DotKernelIr, F32Top16KernelIr, Fp4ProbeKernelIr,
    Fp8ChannelActivationKernelIr, Fp8ChannelMaximumKernelIr, Fp8ChannelR32T16KernelIr,
    Fp8ChannelR64T16KernelIr, Fp8ChannelR64T64KernelIr, Fp8ChannelT256KernelIr,
    Fp8DecodeProbeKernelIr, Fp8ProbeKernelIr, Fp8QuantizeHalfKernelIr, GatedSiluKernelIr,
    HalfFlatKernelIr, HalfFlatMxKernelIr, HalfFp8KernelIr, HeadNormRotaryFp8KernelIr,
    HeadNormRotaryKernelIr, Instruction, Int4DotProbeKernelIr, KvAppendBatched128KernelIr,
    KvAppendBatched256IndexedKernelIr, KvAppendBatched256KernelIr, KvAppendBatched384KernelIr,
    KvAppendBatched512IndexedKernelIr, KvAppendBatched512KernelIr, KvAppendBatched2048KernelIr,
    KvAppendBatchedInt4KeysFp8ValuesKernelIr, KvAppendBatchedInt4KeysKernelIr,
    KvAppendBatchedKernelIr, KvAppendFp8H128KernelIr, KvAppendFp8H128Keys1KernelIr,
    KvAppendFp8H128Keys2KernelIr, KvAppendFp8H128Keys3KernelIr, KvAppendFp8H128Keys4KernelIr,
    KvAppendFp8R256KernelIr, KvAppendFp8R512KernelIr, KvAppendFp8R1024KernelIr, KvAppendKernelIr,
    KvPackInt4KernelIr, KvPackNvfp4KernelIr, L2RowKernelIr, MaskWordsKernelIr, MlxAffineKernelIr,
    MlxAffineQ4W4a8T256KernelIr, MoeCombineKernelIr, MoeGatherHalfKernelIr, MoeGroupE256KernelIr,
    MoeGroupKernelIr, MoeRouteE256SharedKernelIr, MoeRouteKernelIr, MoeRoutePartialsE256KernelIr,
    MoeRoutePartialsE256RowsKernelIr, MxActivationFp8KernelIr, MxActivationFp8MaximumKernelIr,
    MxQuantizeHalfKernelIr, Mxfp4Fp8CostProbeKernelIr, Mxfp4GemmF16KernelIr,
    Mxfp4GemmF16T1KernelIr, Mxfp4GemmF16T16GluKernelIr, Mxfp4GemmF16T16KernelIr,
    Mxfp4GemmF16T32KernelIr, Mxfp4GemmF16T48KernelIr, Mxfp4GemmF16T64GluKernelIr,
    Mxfp4GemmF16T64KernelIr, Mxfp4GemmF16T256GluKernelIr, Mxfp4GemmF16T256KernelIr,
    Mxfp4W4a8R32T16KernelIr, Mxfp4W4a8R64T16KernelIr, Mxfp4W4a8R64T64KernelIr,
    Mxfp4W4a8T256KernelIr, NucleusSamplingKernelIr, Nvfp4GemmF16KernelIr, Nvfp4GemmF16T1KernelIr,
    Nvfp4GemmF16T16KernelIr, Nvfp4GemmF16T32KernelIr, Nvfp4GemmF16T256KernelIr, PhaseKernelIr,
    PrefetchLinesKernelIr, PrefillHalfKernelIr, PrefillHalfMxKernelIr, PrefillQuantizeKernelIr,
    ProofKernelIr, Q4DecodeKernelIr, Q4GemmF16ExpertsGluKernelIr, Q4GemmF16ExpertsGluT1KernelIr,
    Q4GemmF16ExpertsKernelIr, Q4GemmF16ExpertsT1KernelIr, Q4GemmF16KernelIr, Q4GemmF16T1KernelIr,
    Q4GemmF16T1cKernelIr, Q4GemmF16T16KernelIr, Q4GemmF16T32KernelIr, Q4GemmF16T48KernelIr,
    Q4GemmWmmaKernelIr, Q4GemvC2KernelIr, Q4GemvF16C2KernelIr, Q4GemvF16KernelIr, Q4GemvKernelIr,
    Q4LoneRowKernelIr, Q5GemmF16KernelIr, Q5GemmF16T1KernelIr, Q5GemmF16T16KernelIr,
    Q5GemmF16T32KernelIr, Q5GemmF16T48KernelIr, Q6GemmF16ExpertsKernelIr, Q6GemmF16KernelIr,
    Q6GemmF16T1KernelIr, Q6GemmF16T1cKernelIr, Q6GemmF16T16KernelIr, Q6GemmF16T32KernelIr,
    Q6GemmF16T48KernelIr, Q6GemmWmmaKernelIr, Q6GemvKernelIr, Q6RerankKernelIr, Q8GemmF16KernelIr,
    Q8GemmF16T1AheadKernelIr, Q8GemmF16T1KernelIr, Q8GemmF16T16KernelIr, Q8GemmF16T32KernelIr,
    Q8GemvF16KernelIr, Q8QuantizeKernelIr, Q40GemmF16KernelIr, Q40GemmF16T1cKernelIr,
    Q40GemmF16T16KernelIr, Q40GemmF16T32KernelIr, Q40GemmF16T48KernelIr, Q40GemmF16T128KernelIr,
    Q40W4a8T256KernelIr, QsaIndexPrepKernelIr, QsaIndexScoresKernelIr, QsaIndexSelectKernelIr,
    RmsApplyKernelIr, RmsBatchedKernelIr, RmsFp8KernelIr, RmsRowKernelIr, RmsRowSigmoidKernelIr,
    RmsRowsKernelIr, RmsRowsSigmoidKernelIr, RmsSumKernelIr, RotaryBatchedHeadsKernelIr,
    RotaryBatchedKernelIr, RotaryHalfKernelIr, RotaryImropeKernelIr, RotaryInt4KernelIr,
    RotaryPairKernelIr, RotaryPairsTableKernelIr, RotaryPartialKernelIr, RowMeanKernelIr,
    SampledPickKernelIr, SigmoidGateHalfMxKernelIr, SiluHalfFlatFp8KernelIr, SiluHalfFlatKernelIr,
    SiluHalfFlatMxKernelIr, SiluHalfKernelIr, SiluHalfMxKernelIr, SpeculativePickKernelIr,
    StampKernelIr, StreamKernelIr, SyncProbeKernelIr, TrProbeKernelIr, VoxOpsKernelIr,
    W4a8KernelIr, WmmaProbeF16KernelIr, WmmaProbeFp8KernelIr, WmmaProbeIu4KernelIr,
    WmmaProbeKernelIr, argmax_pick_program, attention_decode_fused_fp8_h4_program,
    attention_decode_fused_fp8_h8_program, attention_decode_fused_fp8_h12_program,
    attention_decode_fused_fp8_h16_program, attention_decode_fused_fp8_program,
    attention_decode_fused_h4_program, attention_decode_fused_h8_program,
    attention_decode_fused_h12_program, attention_decode_fused_h16_program,
    attention_decode_fused_program, attention_decode_int4_keys_fp8_values_program,
    attention_decode_int4_keys_program, attention_decode_mha128_h4_program,
    attention_decode_mha128_h8_program, attention_decode_mha128_program, attention_decode_program,
    attention_decode_rows_fp8_h4_program, attention_decode_rows_fp8_h8_program,
    attention_decode_rows_fp8_h12_program, attention_decode_rows_fp8_h16_program,
    attention_decode_rows_fp8_program, attention_decode_rows_h4_program,
    attention_decode_rows_h8_program, attention_decode_rows_h12_program,
    attention_decode_rows_h16_program, attention_decode_rows_mha128_h4_program,
    attention_decode_rows_mha128_h8_program, attention_decode_rows_mha128_program,
    attention_decode_rows_program, attention_flash_dflash_program, attention_flash_dspine_program,
    attention_flash_dspine_seats_h8_program, attention_flash_dspine_seats_h16_program,
    attention_flash_dspine_seats_program, attention_flash_fp8_cache_h6_program,
    attention_flash_fp8_cache_h12_program, attention_flash_fp8_cache_program,
    attention_flash_fp8_h6_program, attention_flash_fp8_h12_program,
    attention_flash_fp8_keys_fp8_values_h4_program, attention_flash_fp8_keys_fp8_values_h8_program,
    attention_flash_fp8_keys_fp8_values_h12_program,
    attention_flash_fp8_keys_fp8_values_h16_program, attention_flash_fp8_keys_fp8_values_program,
    attention_flash_fp8_program, attention_flash_gemma4_dflash_full_seats_program,
    attention_flash_gemma4_dflash_rank_full_seats_program,
    attention_flash_gemma4_dflash_rank_sliding_seats_program,
    attention_flash_gemma4_dflash_sliding_seats_program,
    attention_flash_gemma4_dflash12b_full_seats_program,
    attention_flash_gemma4_dflash12b_rank_full_seats_program,
    attention_flash_gemma4_dflash12b_rank_sliding_seats_program,
    attention_flash_gemma4_dflash12b_sliding_seats_program, attention_flash_h4_program,
    attention_flash_h8_program, attention_flash_h12_program, attention_flash_h16_program,
    attention_flash_h64x32_bidirectional_program, attention_flash_h128_program,
    attention_flash_h128x32_h8_program, attention_flash_h128x32_h16_program,
    attention_flash_h128x32_program, attention_flash_int4_keys_fp8_values_program,
    attention_flash_int4_keys_program, attention_flash_mha128_h4_program,
    attention_flash_mha128_h8_program, attention_flash_mha128_program,
    attention_flash_muse_dflash_rank_seats_program, attention_flash_muse_dflash_seats_program,
    attention_flash_program, attention_flash_qwen4_dflash_rank_sliding_seats_program,
    attention_flash_qwen4_dflash_sliding_seats_program,
    attention_flash_vox_bidirectional_seats_program, attention_flash_vox_seats_program,
    attention_flash_wide_grid_h6_program, attention_flash_wide_grid_h12_program,
    attention_flash_wide_grid_program, attention_flash_wide_h6_program,
    attention_flash_wide_h12_program, attention_flash_wide_int4_keys_fp8_values_program,
    attention_flash_wide_program, attention_flash_wide_q4_program,
    attention_flash_wide_q8_kv1_program, attention_flash_wide_q8_program,
    attention_flash_wide_q16_kv2_program, attention_flash_wide_q16_program,
    attention_fp8_fold_program, attention_fp8_program, attention_fp8_shared3_program,
    attention_fp8_shared4_program, attention_fp8_shared5_program, attention_fp8_shared6_program,
    attention_grid_merge_program, attention_head_rows_q8_kv1_program,
    attention_head_rows_q16_kv2_program, attention_prefill_program, attention_wide_grid_program,
    attention_wide_indexed_kv1_program, attention_wide_indexed_program,
    attention_wide_int4_keys_fp8_values_program, attention_wide_program,
    attention_wide_rows_program, attention_wide_tiled_program, bf16_gemm_f16_program,
    bf16_gemm_f16_t1_program, bf16_gemm_f16_t16_program, bf16_gemm_f16_t32_program,
    bf16_rerank_program, chain_ids_program, conv_causal_program, copy_columns_program,
    copy_flat_program, copy_list_program, delta_chunked_program, delta_rule_f16_program,
    delta_rule_program, delta_rule_sigmoid_program, delta_split_program, delta_wmma_program,
    dflash_conv_program, dspine_finish_program, dspine_message_program, dspine_rank_sum_program,
    dspine_resolve_program, dspine_row_scale_program, elementwise_program,
    embed_gather_bf16_program, embed_gather_program, embed_gather_q4_program,
    embed_gather_q5_program, embed_gather_q6_program, embed_gather_q8_program,
    exchange_flags_program, f16_gemm_f16_program, f16_gemm_f16_t16_program,
    f16_gemm_f16_t32_program, f16_gemm_f16_t128_program, f32_add_program, f32_argmax_program,
    f32_dot_program, f32_top16_program, fp4_probe_program, fp8_channel_activation_program,
    fp8_channel_maximum_program, fp8_channel_r32_t16_program, fp8_channel_r64_t16_program,
    fp8_channel_r64_t64_program, fp8_channel_t256_program, fp8_decode_probe_program,
    fp8_probe_program, fp8_quantize_half_program, gated_silu_program, gated_silu_q8_program,
    half_flat_mx_program, half_flat_program, half_fp8_program, head_norm_rotary_fp8_program,
    head_norm_rotary_program, head_norm_rotary_rows_program, int4_dot_probe_program,
    kv_append_batched_128_program, kv_append_batched_256_indexed_program,
    kv_append_batched_256_program, kv_append_batched_384_program,
    kv_append_batched_512_indexed_program, kv_append_batched_512_program,
    kv_append_batched_2048_program, kv_append_batched_int4_keys_fp8_values_program,
    kv_append_batched_int4_keys_program, kv_append_batched_program,
    kv_append_fp8_h128_keys1_program, kv_append_fp8_h128_keys2_program,
    kv_append_fp8_h128_keys3_program, kv_append_fp8_h128_keys4_program, kv_append_fp8_h128_program,
    kv_append_fp8_r256_program, kv_append_fp8_r512_program, kv_append_fp8_r1024_program,
    kv_append_program, kv_pack_int4_program, kv_pack_nvfp4_program, l2_row_program,
    mask_words_program, mlx_affine_gather_program, mlx_affine_q2_gemm_f16_program,
    mlx_affine_q2_gemm_f16_t1_program, mlx_affine_q2_gemm_f16_t16_program,
    mlx_affine_q2_gemm_f16_t32_program, mlx_affine_q3_gemm_f16_program,
    mlx_affine_q3_gemm_f16_t1_program, mlx_affine_q3_gemm_f16_t16_program,
    mlx_affine_q3_gemm_f16_t32_program, mlx_affine_q4_gemm_f16_program,
    mlx_affine_q4_gemm_f16_t1_program, mlx_affine_q4_gemm_f16_t1c_program,
    mlx_affine_q4_gemm_f16_t16_program, mlx_affine_q4_gemm_f16_t32_program,
    mlx_affine_q4_w4a8_t256_program, mlx_affine_q5_gemm_f16_program,
    mlx_affine_q5_gemm_f16_t1_program, mlx_affine_q5_gemm_f16_t16_program,
    mlx_affine_q5_gemm_f16_t32_program, mlx_affine_q6_gemm_f16_program,
    mlx_affine_q6_gemm_f16_t1_program, mlx_affine_q6_gemm_f16_t16_program,
    mlx_affine_q6_gemm_f16_t32_program, mlx_affine_q8_gemm_f16_program,
    mlx_affine_q8_gemm_f16_t1_program, mlx_affine_q8_gemm_f16_t1c_program,
    mlx_affine_q8_gemm_f16_t16_program, mlx_affine_q8_gemm_f16_t32_program, moe_combine_program,
    moe_gather_half_program, moe_group_e256_program, moe_group_program,
    moe_route_e256_shared_program, moe_route_partials_e256_program,
    moe_route_partials_e256_rows_program, moe_route_program, mx_activation_fp8_maximum_program,
    mx_activation_fp8_program, mx_quantize_half_program, mxfp4_fp8_cost_probe_program,
    mxfp4_gemm_f16_program, mxfp4_gemm_f16_t1_program, mxfp4_gemm_f16_t16_glu_program,
    mxfp4_gemm_f16_t16_program, mxfp4_gemm_f16_t32_program, mxfp4_gemm_f16_t48_program,
    mxfp4_gemm_f16_t64_glu_program, mxfp4_gemm_f16_t64_program, mxfp4_gemm_f16_t256_glu_program,
    mxfp4_gemm_f16_t256_program, mxfp4_w4a8_r32_t16_program, mxfp4_w4a8_r64_t16_program,
    mxfp4_w4a8_r64_t64_program, mxfp4_w4a8_t256_program, nano_bf16_expert_program,
    nano_bf16_expert_up_program, nano_bf16_grouped_program, nano_bf16_grouped_up_program,
    nano_bf16_product_program, nano_book_product_program, nano_coarse_codes_program,
    nano_coarse_list_program, nano_coarse_pick_program, nano_coarse_ranks_program,
    nano_coarse_rows_program, nano_delta_program, nano_expert_tiles_program,
    nano_grid_product_program, nano_head_join_program, nano_head_kept_program,
    nano_int8_iq1s_program, nano_int8_iq2s_program, nano_int8_iq2xs_program,
    nano_int8_iq2xs_up_program, nano_int8_iq2xxs_program, nano_int8_iq2xxs_up_program,
    nano_int8_iq3s_program, nano_int8_iq3xxs_program, nano_int8_iq4xs_program,
    nano_int8_iq4xs_up_program, nano_int8_mxfp4_program, nano_int8_mxfp4_turned_program,
    nano_int8_mxfp4_up_program, nano_int8_q4k_program, nano_int8_q4k_up_program,
    nano_int8_q5k_program, nano_int8_q5k_up_program, nano_int8_q6k_program,
    nano_int8_q6k_up_program, nano_int8_q8_program, nano_int8_q8_up_program,
    nano_int8_quantize_program, nano_int16_iq1s_program, nano_int16_iq2s_program,
    nano_int16_iq2xs_program, nano_int16_iq2xs_up_program, nano_int16_iq2xxs_program,
    nano_int16_iq2xxs_up_program, nano_int16_iq3s_program, nano_int16_iq3xxs_program,
    nano_int16_iq4xs_program, nano_int16_iq4xs_up_program, nano_int16_mxfp4_live_program,
    nano_int16_mxfp4_picked_program, nano_int16_mxfp4_program, nano_int16_mxfp4_up_program,
    nano_int16_q4k_program, nano_int16_q4k_up_program, nano_int16_q5k_program,
    nano_int16_q5k_up_program, nano_int16_q6k_program, nano_int16_q6k_up_program,
    nano_int16_q8_program, nano_int16_q8_up_program, nano_int16_quantize_program,
    nano_lone_combine_program, nano_lone_visit_program, nano_pick_greedy_program,
    nano_pick_peaks_program, nano_product_program, nano_product_tiles_program,
    nano_rows_combine_program, nano_rows_fold_program, nano_rows_join_program,
    nano_rows_mix_program, nano_rows_visit_program, nano_sample_draw_program,
    nano_sample_mass_program, nano_sample_peak_program, nano_sample_send_program,
    nano_sparse_dots_program, nano_sparse_gather_program, nano_sparse_join_program,
    nano_sparse_match_program, nano_sparse_norm_program, nano_sparse_scores_program,
    nano_sparse_seek_program, nano_sparse_select_program, nano_sparse_shares_program,
    nano_sparse_sums_program, nano_sparse_turn_program, nano_sparse_weigh_program,
    nano_step_combine_program, nano_step_delta_program, nano_step_embed_bf16_program,
    nano_step_embed_q4k_program, nano_step_embed_q5k_program, nano_step_embed_q6k_program,
    nano_step_embed_q8_program, nano_step_gather_program, nano_step_mix_program,
    nano_step_norm_program, nano_step_order_program, nano_step_rates_program,
    nano_step_route_program, nano_step_store_program, nano_step_visit_program,
    nano_tower_attend_program, nano_tower_gate_program, nano_tower_gelu_program,
    nano_tower_lines_program, nano_tower_merge_program, nano_tower_norm_program,
    nano_tower_norm_rows_program, nano_tower_probe_program, nano_tower_turn_program,
    nano_unsure_delta_program, nano_unsure_mix_program, nano_wide_tiles_program,
    nucleus_sampling_program, nvfp4_gemm_f16_program, nvfp4_gemm_f16_t1_program,
    nvfp4_gemm_f16_t16_program, nvfp4_gemm_f16_t32_program, nvfp4_gemm_f16_t256_program,
    phase_bf16_gemm_f16_t1_program, phase_conv_causal_program, phase_elementwise_program,
    phase_exchange_flags_program, phase_moe_route_e256_shared_program,
    phase_moe_route_partials_e256_program, phase_prefetch_lines_program,
    phase_q4_gemm_f16_experts_glu_t1_program, phase_q4_gemm_f16_experts_t1_program,
    phase_q8_gemm_f16_t1_program, phase_stream_norm_program, phases_program,
    prefetch_lines_program, prefill_half_mx_program, prefill_half_program,
    prefill_quantize_program, proof_program, q4_0_gemm_f16_program, q4_0_gemm_f16_t1c_program,
    q4_0_gemm_f16_t16_program, q4_0_gemm_f16_t32_program, q4_0_gemm_f16_t48_program,
    q4_0_gemm_f16_t128_program, q4_0_w4a8_t256_program, q4_decode_program,
    q4_gemm_f16_experts_glu_program, q4_gemm_f16_experts_glu_t1_program,
    q4_gemm_f16_experts_program, q4_gemm_f16_experts_t1_program, q4_gemm_f16_program,
    q4_gemm_f16_t1_program, q4_gemm_f16_t1c_program, q4_gemm_f16_t16_program,
    q4_gemm_f16_t32_program, q4_gemm_f16_t48_program, q4_gemm_wmma_program, q4_gemv_c2_program,
    q4_gemv_f16_c2_program, q4_gemv_f16_program, q4_gemv_program, q4_gemv_wave32_program,
    q4_lone_row_c_program, q4_lone_row_program, q4k_int8_d16_program, q4k_int8_quantize_program,
    q4k_int8_t32_program, q4k_int8_t64_program, q4k_int8_t128_program, q4k_step_gemm_f16_program,
    q4k_step_gemm_f16_t16_program, q4k_step_gemm_f16_t32_program, q5_gemm_f16_program,
    q5_gemm_f16_t1_program, q5_gemm_f16_t16_program, q5_gemm_f16_t32_program,
    q5_gemm_f16_t48_program, q6_gemm_f16_experts_program, q6_gemm_f16_program,
    q6_gemm_f16_t1_program, q6_gemm_f16_t1c_program, q6_gemm_f16_t16_program,
    q6_gemm_f16_t32_program, q6_gemm_f16_t48_program, q6_gemm_wmma_program, q6_gemv_program,
    q6_rerank_program, q8_gemm_f16_program, q8_gemm_f16_t1_ahead_program, q8_gemm_f16_t1_program,
    q8_gemm_f16_t16_program, q8_gemm_f16_t32_program, q8_gemv_f16_program, q8_quantize_program,
    qsa_index_prep_program, qsa_index_scores_program, qsa_index_select_program, rms_apply_program,
    rms_batched_program, rms_fp8_program, rms_row_program, rms_row_sigmoid_program,
    rms_row_wide_program, rms_rows_program, rms_rows_sigmoid_program, rms_sum_program,
    rotary_batched_heads_program, rotary_batched_program, rotary_half_program,
    rotary_imrope_program, rotary_int4_program, rotary_pair_program, rotary_pairs_table_program,
    rotary_partial_program, row_mean_program, sampled_pick_program, sigmoid_gate_half_mx_program,
    silu_half_flat_fp8_program, silu_half_flat_mx_program, silu_half_flat_program,
    silu_half_mx_program, silu_half_program, speculative_pick_program, stamp_program,
    stream_attention_program, stream_norm_program, stream_ops_program, stream_ple_conv_program,
    stream_ple_gate_program, stream_product_bf16_program, sync_probe_program, tr_probe_program,
    vox_ops_program, w4a8_combine_program, w4a8_down_program, w4a8_down_wmma_program,
    w4a8_down_wmma16_program, w4a8_gate_up_program, w4a8_gate_up_wmma_program,
    w4a8_gate_up_wmma16_program, w4a8_quantize_program, w4a8_silu_program, w4a8_tile_x_program,
    wmma_probe_f16_program, wmma_probe_fp8_program, wmma_probe_iu4_program, wmma_probe_program,
    wmma_rate_f16_program, wmma_rate_fp8_program, wmma_throughput_program,
};
use super::{
    AttentionFlashGemmaFullKernelIr, AttentionFlashGemmaSlidingKernelIr, GeluTanhHalfKernelIr,
    attention_flash_gemma_full_program, attention_flash_gemma_sliding_program,
    gelu_tanh_half_program,
};
use super::{
    gemma4_attention_grid_full_program, gemma4_attention_grid_full_q16_kv1_program,
    gemma4_attention_grid_head_rows_full_deep_program,
    gemma4_attention_grid_head_rows_full_q16_kv1_deep_program,
    gemma4_attention_grid_head_rows_spread_full_deep_program,
    gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep_program,
    gemma4_attention_grid_sliding_program, gemma4_attention_grid_sliding_q16_kv8_program,
    gemma4_attention_grid_tiled_full_deep_program,
    gemma4_attention_grid_tiled_full_q16_kv1_deep_program,
    gemma4_attention_head_rows_full_deep_program, gemma4_attention_head_rows_full_kv2_deep_program,
    gemma4_attention_head_rows_full_q16_kv1_deep_program,
    gemma4_attention_head_rows_full_q16_kv2_fp8_program,
    gemma4_attention_head_rows_full_q32_kv4_fp8_program,
    gemma4_attention_head_rows_full_q32_kv4_program,
    gemma4_attention_head_rows_spread_full_deep_program,
    gemma4_attention_head_rows_spread_full_kv2_deep_program,
    gemma4_attention_head_rows_spread_full_q16_kv1_deep_program,
    gemma4_attention_head_rows_spread_full_q32_kv4_fp8_program,
    gemma4_attention_head_rows_spread_full_q32_kv4_program,
    gemma4_attention_shared_full_q16_kv2_fp8_program, gemma4_attention_shared_full_q16_kv2_program,
    gemma4_attention_shared_full_q32_kv4_fp8_products_program,
    gemma4_attention_shared_full_q32_kv4_fp8_program, gemma4_attention_shared_full_q32_kv4_program,
    gemma4_attention_tiled_full_deep_program, gemma4_attention_tiled_full_kv2_deep_program,
    gemma4_attention_tiled_full_kv2_program, gemma4_attention_tiled_full_program,
    gemma4_attention_tiled_full_q4_kv1_program, gemma4_attention_tiled_full_q8_kv1_row1024_program,
    gemma4_attention_tiled_full_q16_kv1_deep_program, gemma4_attention_tiled_full_q16_kv1_program,
    gemma4_attention_tiled_sliding_kv2_program, gemma4_attention_tiled_sliding_program,
    gemma4_attention_tiled_sliding_q4_kv1_program, gemma4_attention_tiled_sliding_q8_kv4_program,
    gemma4_attention_tiled_sliding_q16_kv8_fp8_program,
    gemma4_attention_tiled_sliding_q16_kv8_program,
    gemma4_attention_tiled_sliding_q32_kv16_fp8_program,
    gemma4_attention_tiled_sliding_q32_kv16_program, gemma4_gather_program,
    gemma4_gelu_gate_program, gemma4_head_norm_program, gemma4_interleave_program,
    gemma4_mxfp4_w4a8_rows_program, gemma4_norm_program, gemma4_norm_wide_program,
    gemma4_scale_add_program, gemma4_soft_cap_program, muse_glimmer_attention_full_program,
    muse_glimmer_attention_rank_full_program, muse_glimmer_attention_rank_sliding_program,
    muse_glimmer_attention_sliding_program, muse_glimmer_gate_program,
    muse_glimmer_head_norm_program, muse_glimmer_norm_program, q4k_int8_c32_program,
    q4k_int8_c64_program, q4k_int8_c128_program, q4k_int8_compact_program, q4k_int8_repack_program,
};
use super::{
    graph_add_program, graph_conv_depthwise3_program, graph_conv_direct_program,
    graph_conv_pointwise_narrow_program, graph_conv_pointwise_program, graph_copy_strided_program,
    graph_maxpool_program, graph_resize_linear_program, graph_resize_nearest_program,
    graph_unary_program,
};
use super::{
    graph_batchnorm_program, graph_chain_program, graph_conv_depthwise_program,
    graph_conv_direct_tile_narrow_program, graph_conv_direct_tile_program,
    graph_conv_direct_tile_strided_narrow_program, graph_conv_direct_tile_strided_program,
    graph_conv_patches_program, graph_conv_pointwise_tile_program, graph_conv_transpose_program,
    graph_embedding_program, graph_global_average_pool_program, graph_layernorm_program,
    graph_matmul_program, graph_row_pick_program, graph_softmax_program, graph_transcend_program,
    graph_transpose_tile_program, graph_where_program,
};
use super::{
    post_norm_attention_program, post_norm_layer_norm_program, post_norm_linear_narrow_program,
    post_norm_linear_scalar_program,
};
use super::{
    vits_attention_program, vits_conv_program, vits_conv_transpose_program,
    vits_layer_norm_program, vits_pointwise_program, vits_spline_program,
};
use super::{
    whisper_attention_program, whisper_embed_program, whisper_flash_d80_program,
    whisper_flash_program, whisper_gemm_w1x1s8_program, whisper_gemm_w4x1_program,
    whisper_gemm_w4x4_program, whisper_kv_store_program, whisper_layer_norm_program,
    whisper_rotary_table_program,
};
use crate::code_object::CodeObjectContract;
use crate::descriptor::KernelDescriptor;

pub(crate) const IMAGE_BYTES: usize = 36_864;
const DESCRIPTOR_OFFSET: usize = 256;
const CODE_OFFSET: usize = 512;
/// **How far a module's code lies past its descriptor**: where a body the persistent program calls begins.
pub(crate) const CODE_PAST_DESCRIPTOR: u64 = (CODE_OFFSET - DESCRIPTOR_OFFSET) as u64;
const CODE_BYTES: usize = IMAGE_BYTES - CODE_OFFSET;
const S_CODE_END: [u8; 4] = [0x00, 0x00, 0x9f, 0xbf];

struct ModuleSpec {
    instruction_set_version: &'static str,
    kernel_abi_version: u32,
    kernarg_bytes: u16,
    compute_pgm_rsrc1: u32,
    source_bytes: [u8; 24],
    program: Vec<Instruction>,
}

impl ModuleSpec {
    fn wavefront_size32(&self) -> bool {
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocationKind {
    DescriptorCodeEntryS64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RelocationRecord {
    pub kind: RelocationKind,
    pub patch_offset: u64,
    pub base_offset: u64,
    pub target_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmitterManifest {
    pub schema_version: u32,
    pub producer: &'static str,
    pub producer_version: &'static str,
    pub target: &'static str,
    pub instruction_set_version: &'static str,
    pub kernel_abi_version: u32,
    pub source_ir_sha256: [u8; 32],
    pub artifact_sha256: [u8; 32],
    pub relocations: Vec<RelocationRecord>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativeModule {
    pub image: Vec<u8>,
    pub descriptor_offset: u64,
    pub code_offset: u64,
    pub manifest: EmitterManifest,
}

impl NativeModule {
    pub fn validate(&self) -> Result<(), EmitterError> {
        let spec = spec_for_version(self.manifest.instruction_set_version)?;
        if self.manifest.artifact_sha256 != sha256(&self.image)
            || self.manifest.source_ir_sha256 != sha256(&spec.source_bytes)
        {
            return Err(EmitterError::HashMismatch);
        }
        if self.manifest.schema_version != 1
            || self.manifest.producer != "TentaForge AMD emitter"
            || self.manifest.producer_version != env!("CARGO_PKG_VERSION")
            || self.manifest.target != "gfx1201"
            || self.manifest.kernel_abi_version != spec.kernel_abi_version
            || self.manifest.relocations != [proof_relocation()]
        {
            return Err(EmitterError::ArtifactInvalid);
        }
        CodeObjectContract::GFX1201_V6
            .validate(&self.image)
            .map_err(|_| EmitterError::ArtifactInvalid)?;
        if self.image.len() != IMAGE_BYTES
            || self.descriptor_offset != DESCRIPTOR_OFFSET as u64
            || self.code_offset != CODE_OFFSET as u64
        {
            return Err(EmitterError::ArtifactInvalid);
        }
        validate_program_header(&self.image)?;
        let wavefront_size32 = spec.wavefront_size32();
        let mut expected_program = Vec::new();
        for instruction in spec.program {
            Emitter.encode(instruction, &mut expected_program)?;
        }
        let expected_descriptor = kernel_descriptor(
            spec.kernarg_bytes,
            (CODE_OFFSET - DESCRIPTOR_OFFSET) as i64,
            spec.compute_pgm_rsrc1,
            expected_program.len(),
            wavefront_size32,
        );
        if self.image[DESCRIPTOR_OFFSET..DESCRIPTOR_OFFSET + 64] != expected_descriptor.to_bytes() {
            return Err(EmitterError::DescriptorInvalid);
        }
        if wavefront_size32 {
            expected_descriptor.validate_gfx1201(DESCRIPTOR_OFFSET as u64)
        } else {
            expected_descriptor.validate_gfx1201_wave64(DESCRIPTOR_OFFSET as u64)
        }
        .map_err(|_| EmitterError::DescriptorInvalid)?;
        if self.image[CODE_OFFSET..CODE_OFFSET + expected_program.len()] != expected_program {
            return Err(EmitterError::ArtifactInvalid);
        }
        if self.image[CODE_OFFSET + expected_program.len()..CODE_OFFSET + CODE_BYTES]
            .as_chunks::<4>()
            .0
            .iter()
            .any(|word| *word != S_CODE_END)
        {
            return Err(EmitterError::ArtifactInvalid);
        }
        Ok(())
    }
}

pub(super) fn build_proof(
    emitter: Emitter,
    source: ProofKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != ProofKernelIr::STORE {
        return Err(EmitterError::UnsupportedOperands(
            "proof-kernel IR version is not 1",
        ));
    }
    build(emitter, proof_spec())
}

pub(super) fn build_f32_add(
    emitter: Emitter,
    source: F32AddKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != F32AddKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "F32 add kernel IR version is not 1",
        ));
    }
    build(emitter, f32_add_spec())
}

pub(super) fn build_rms_sum(
    emitter: Emitter,
    source: RmsSumKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != RmsSumKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "RMS sum kernel IR version is not 1",
        ));
    }
    build(emitter, rms_sum_spec())
}

pub(super) fn build_rms_apply(
    emitter: Emitter,
    source: RmsApplyKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != RmsApplyKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "RMS apply kernel IR version is not 1",
        ));
    }
    build(emitter, rms_apply_spec())
}

pub(super) fn build_rotary_pair(
    emitter: Emitter,
    source: RotaryPairKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != RotaryPairKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "rotary pair kernel IR version is not 1",
        ));
    }
    build(emitter, rotary_pair_spec())
}

pub(super) fn build_gated_silu(
    emitter: Emitter,
    source: GatedSiluKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != GatedSiluKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "gated SiLU kernel IR version is not 1",
        ));
    }
    build(emitter, gated_silu_spec())
}

pub(super) fn build_q4_decode(
    emitter: Emitter,
    source: Q4DecodeKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != Q4DecodeKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "Q4_K decode kernel IR version is not 1",
        ));
    }
    build(emitter, q4_decode_spec())
}

pub(super) fn build_f32_dot(
    emitter: Emitter,
    source: F32DotKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != F32DotKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "F32 dot kernel IR version is not 1",
        ));
    }
    build(emitter, f32_dot_spec())
}

pub(super) fn build_q4_gemv(
    emitter: Emitter,
    source: Q4GemvKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != Q4GemvKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "Q4_K GEMV kernel IR version is not 1",
        ));
    }
    build(emitter, q4_gemv_spec())
}

pub(super) fn build_rms_batched(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rms_batched_spec())
}

pub(super) fn build_wmma_probe_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, wmma_probe_f16_spec())
}

pub(super) fn build_q4_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_spec())
}

pub(super) fn build_q4_gemm_f16_t48(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_t48_spec())
}

pub(super) fn build_q4_0_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_0_gemm_f16_spec())
}

pub(super) fn build_q4_0_gemm_f16_t48(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_0_gemm_f16_t48_spec())
}

pub(super) fn build_q4_0_gemm_f16_t128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_0_gemm_f16_t128_spec())
}

pub(super) fn build_q5_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q5_gemm_f16_spec())
}

pub(super) fn build_q5_gemm_f16_t48(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q5_gemm_f16_t48_spec())
}

pub(super) fn build_q6_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_f16_spec())
}

pub(super) fn build_q6_gemm_f16_t48(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_f16_t48_spec())
}

pub(super) fn build_prefill_half(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, prefill_half_spec())
}

pub(super) fn build_rotary_batched(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rotary_batched_spec())
}

pub(super) fn build_kv_append_batched(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_spec())
}

pub(super) fn build_attention_prefill(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_prefill_spec())
}

pub(super) fn build_int4_dot_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, int4_dot_probe_spec())
}

pub(super) fn build_kv_pack_int4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_pack_int4_spec())
}

pub(super) fn build_kv_pack_nvfp4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_pack_nvfp4_spec())
}

pub(super) fn build_fp4_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp4_probe_spec())
}

pub(super) fn build_fp8_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_probe_spec())
}

pub(super) fn build_tr_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, tr_probe_spec())
}

pub(super) fn build_attention_flash(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_spec())
}

pub(super) fn build_nvfp4_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nvfp4_gemm_f16_spec())
}

pub(super) fn build_nvfp4_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nvfp4_gemm_f16_t1_spec())
}

pub(super) fn build_mxfp4_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t48(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t48_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t1_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t16_spec())
}

pub(super) fn build_bf16_rerank(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, bf16_rerank_spec())
}

pub(super) fn build_q6_rerank(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_rerank_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t16_glu(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t16_glu_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t64_glu(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t64_glu_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t32_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t256_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t64(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t64_spec())
}

pub(super) fn build_mxfp4_gemm_f16_t256_glu(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_gemm_f16_t256_glu_spec())
}

pub(super) fn build_mx_quantize_half(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mx_quantize_half_spec())
}

pub(super) fn build_fp8_quantize_half(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_quantize_half_spec())
}

pub(super) fn build_silu_half_flat_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, silu_half_flat_fp8_spec())
}

pub(super) fn build_bf16_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, bf16_gemm_f16_spec())
}

pub(super) fn build_f16_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, f16_gemm_f16_spec())
}

pub(super) fn build_bf16_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, bf16_gemm_f16_t1_spec())
}

pub(super) fn build_bf16_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, bf16_gemm_f16_t16_spec())
}

pub(super) fn build_f16_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, f16_gemm_f16_t16_spec())
}

pub(super) fn build_f16_gemm_f16_t128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, f16_gemm_f16_t128_spec())
}

pub(super) fn build_bf16_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, bf16_gemm_f16_t32_spec())
}

pub(super) fn build_f16_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, f16_gemm_f16_t32_spec())
}

pub(super) fn build_embed_gather_bf16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, embed_gather_bf16_spec())
}

pub(super) fn build_mxfp4_fp8_cost_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_fp8_cost_probe_spec())
}

pub(super) fn build_nvfp4_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nvfp4_gemm_f16_t16_spec())
}

pub(super) fn build_nvfp4_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nvfp4_gemm_f16_t32_spec())
}

pub(super) fn build_embed_gather_q4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, embed_gather_q4_spec())
}

pub(super) fn build_embed_gather_q5(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, embed_gather_q5_spec())
}

pub(super) fn build_embed_gather_q6(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, embed_gather_q6_spec())
}

pub(super) fn build_mlx_affine_q2_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q2_gemm_f16_spec())
}

pub(super) fn build_mlx_affine_q2_gemm_f16_t32(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q2_gemm_f16_t32_spec())
}

pub(super) fn build_mlx_affine_q2_gemm_f16_t16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q2_gemm_f16_t16_spec())
}

pub(super) fn build_mlx_affine_q2_gemm_f16_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q2_gemm_f16_t1_spec())
}

pub(super) fn build_mlx_affine_q3_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q3_gemm_f16_spec())
}

pub(super) fn build_mlx_affine_q3_gemm_f16_t32(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q3_gemm_f16_t32_spec())
}

pub(super) fn build_mlx_affine_q3_gemm_f16_t16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q3_gemm_f16_t16_spec())
}

pub(super) fn build_mlx_affine_q3_gemm_f16_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q3_gemm_f16_t1_spec())
}

pub(super) fn build_mlx_affine_q4_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q4_gemm_f16_spec())
}

pub(super) fn build_mlx_affine_q4_gemm_f16_t32(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q4_gemm_f16_t32_spec())
}

pub(super) fn build_mlx_affine_q4_gemm_f16_t16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q4_gemm_f16_t16_spec())
}

pub(super) fn build_q4k_step_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_step_gemm_f16_spec())
}

pub(super) fn build_q4k_step_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_step_gemm_f16_t32_spec())
}

pub(super) fn build_q4k_step_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_step_gemm_f16_t16_spec())
}

pub(super) fn build_q4k_int8_quantize(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_quantize_spec())
}

pub(super) fn build_q4k_int8_d16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_d16_spec())
}
pub(super) fn build_q4k_int8_compact(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_compact_spec())
}

pub(super) fn build_q4k_int8_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_t32_spec())
}
pub(super) fn build_q4k_int8_c32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_c32_spec())
}

pub(super) fn build_q4k_int8_t64(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_t64_spec())
}
pub(super) fn build_q4k_int8_c64(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_c64_spec())
}

pub(super) fn build_q4k_int8_t128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_t128_spec())
}
pub(super) fn build_q4k_int8_c128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4k_int8_c128_spec())
}

pub(super) fn build_mlx_affine_q4_gemm_f16_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q4_gemm_f16_t1_spec())
}
pub(super) fn build_mlx_affine_q4_gemm_f16_t1c(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q4_gemm_f16_t1c_spec())
}

pub(super) fn build_mlx_affine_q5_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q5_gemm_f16_spec())
}

pub(super) fn build_mlx_affine_q5_gemm_f16_t32(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q5_gemm_f16_t32_spec())
}

pub(super) fn build_mlx_affine_q5_gemm_f16_t16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q5_gemm_f16_t16_spec())
}

pub(super) fn build_mlx_affine_q5_gemm_f16_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q5_gemm_f16_t1_spec())
}

pub(super) fn build_mlx_affine_q6_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q6_gemm_f16_spec())
}

pub(super) fn build_mlx_affine_q6_gemm_f16_t32(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q6_gemm_f16_t32_spec())
}

pub(super) fn build_mlx_affine_q6_gemm_f16_t16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q6_gemm_f16_t16_spec())
}

pub(super) fn build_mlx_affine_q6_gemm_f16_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q6_gemm_f16_t1_spec())
}

pub(super) fn build_mlx_affine_q8_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q8_gemm_f16_spec())
}

pub(super) fn build_mlx_affine_q8_gemm_f16_t32(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q8_gemm_f16_t32_spec())
}

pub(super) fn build_mlx_affine_q8_gemm_f16_t16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q8_gemm_f16_t16_spec())
}

pub(super) fn build_mlx_affine_q8_gemm_f16_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q8_gemm_f16_t1_spec())
}
pub(super) fn build_mlx_affine_q8_gemm_f16_t1c(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q8_gemm_f16_t1c_spec())
}

pub(super) fn build_mlx_affine_gather(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_gather_spec())
}

pub(super) fn build_attention_flash_h128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h128_spec())
}

pub(super) fn build_attention_flash_h128x32(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h128x32_spec())
}

pub(super) fn build_attention_flash_mha128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_mha128_spec())
}

pub(super) fn build_kv_append_batched_2048(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_2048_spec())
}

pub(super) fn build_attention_decode_mha128(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_mha128_spec())
}

pub(super) fn build_attention_decode_rows_mha128(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_mha128_spec())
}

pub(super) fn build_attention_flash_h128x32_h16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h128x32_h16_spec())
}

pub(super) fn build_attention_flash_h128x32_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h128x32_h8_spec())
}

pub(super) fn build_attention_flash_mha128_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_mha128_h4_spec())
}

pub(super) fn build_attention_flash_mha128_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_mha128_h8_spec())
}

pub(super) fn build_attention_decode_mha128_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_mha128_h4_spec())
}

pub(super) fn build_attention_decode_mha128_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_mha128_h8_spec())
}

pub(super) fn build_attention_decode_rows_mha128_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_mha128_h4_spec())
}

pub(super) fn build_attention_decode_rows_mha128_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_mha128_h8_spec())
}

pub(super) fn build_copy_columns(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, copy_columns_spec())
}

pub(super) fn build_exchange_flags(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, exchange_flags_spec())
}

pub(super) fn build_sync_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, sync_probe_spec())
}

pub(super) fn build_vox_ops(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, vox_ops_spec())
}

pub(super) fn build_attention_flash_vox_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_vox_seats_spec())
}

pub(super) fn build_attention_flash_vox_bidirectional_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_vox_bidirectional_seats_spec())
}
pub(super) fn build_phase_exchange_flags(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_exchange_flags_spec())
}
pub(super) fn build_phases(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phases_spec())
}
pub(super) fn build_phase_q8_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_q8_gemm_f16_t1_spec())
}
pub(super) fn build_phase_stream_norm(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_stream_norm_spec())
}
pub(super) fn build_phase_bf16_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_bf16_gemm_f16_t1_spec())
}
pub(super) fn build_phase_conv_causal(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_conv_causal_spec())
}
pub(super) fn build_phase_prefetch_lines(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_prefetch_lines_spec())
}
pub(super) fn build_phase_elementwise(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_elementwise_spec())
}
pub(super) fn build_prefetch_lines(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, prefetch_lines_spec())
}
pub(super) fn build_phase_moe_route_partials_e256(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_moe_route_partials_e256_spec())
}
pub(super) fn build_phase_moe_route_e256_shared(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_moe_route_e256_shared_spec())
}
pub(super) fn build_phase_q4_gemm_f16_experts_glu_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_q4_gemm_f16_experts_glu_t1_spec())
}
pub(super) fn build_phase_q4_gemm_f16_experts_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, phase_q4_gemm_f16_experts_t1_spec())
}

pub(super) fn build_moe_route(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_route_spec())
}
pub(super) fn build_moe_route_e256_shared(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_route_e256_shared_spec())
}
pub(super) fn build_moe_route_partials_e256(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_route_partials_e256_spec())
}
pub(super) fn build_moe_route_partials_e256_rows(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_route_partials_e256_rows_spec())
}

pub(super) fn build_moe_group(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_group_spec())
}
pub(super) fn build_moe_group_e256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_group_e256_spec())
}
pub(super) fn build_qsa_index_select(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, qsa_index_select_spec())
}
pub(super) fn build_qsa_index_scores(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, qsa_index_scores_spec())
}
pub(super) fn build_qsa_index_prep(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, qsa_index_prep_spec())
}

pub(super) fn build_moe_gather_half(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_gather_half_spec())
}

pub(super) fn build_q4_gemm_f16_experts(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_experts_spec())
}
pub(super) fn build_q4_gemm_f16_experts_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_experts_t1_spec())
}
pub(super) fn build_q4_gemm_f16_experts_glu(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_experts_glu_spec())
}

pub(super) fn build_q4_gemm_f16_experts_glu_t1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_experts_glu_t1_spec())
}

pub(super) fn build_q6_gemm_f16_experts(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_f16_experts_spec())
}

pub(super) fn build_moe_combine(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, moe_combine_spec())
}

pub(super) fn build_embed_gather_q8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, embed_gather_q8_spec())
}

pub(super) fn build_embed_gather(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, embed_gather_spec())
}

pub(super) fn build_attention_decode_fused_fp8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_fp8_spec())
}
pub(super) fn build_attention_decode_fused_fp8_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_fp8_h4_spec())
}
pub(super) fn build_attention_decode_fused_fp8_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_fp8_h8_spec())
}
pub(super) fn build_attention_decode_fused_fp8_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_fp8_h12_spec())
}
pub(super) fn build_attention_decode_fused_fp8_h16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_fp8_h16_spec())
}

pub(super) fn build_attention_decode_fused(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_spec())
}

pub(super) fn build_attention_decode_rows(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_spec())
}

pub(super) fn build_attention_wide_rows(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_wide_rows_spec())
}

pub(super) fn build_attention_decode_rows_fp8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_fp8_spec())
}
pub(super) fn build_attention_decode_rows_fp8_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_fp8_h4_spec())
}
pub(super) fn build_attention_decode_rows_fp8_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_fp8_h8_spec())
}
pub(super) fn build_attention_decode_rows_fp8_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_fp8_h12_spec())
}
pub(super) fn build_attention_decode_rows_fp8_h16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_fp8_h16_spec())
}

pub(super) fn build_attention_flash_fp8_keys_fp8_values(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_keys_fp8_values_spec())
}
pub(super) fn build_attention_flash_fp8_keys_fp8_values_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_keys_fp8_values_h4_spec())
}
pub(super) fn build_attention_flash_fp8_keys_fp8_values_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_keys_fp8_values_h8_spec())
}
pub(super) fn build_attention_flash_fp8_keys_fp8_values_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_keys_fp8_values_h12_spec())
}
pub(super) fn build_attention_flash_fp8_keys_fp8_values_h16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_keys_fp8_values_h16_spec())
}

pub(super) fn build_attention_flash_int4_keys_fp8_values(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_int4_keys_fp8_values_spec())
}

pub(super) fn build_attention_flash_int4_keys(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_int4_keys_spec())
}

pub(super) fn build_attention_decode_int4_keys_fp8_values(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_int4_keys_fp8_values_spec())
}

pub(super) fn build_fp8_decode_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_decode_probe_spec())
}

pub(super) fn build_wmma_probe_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, wmma_probe_fp8_spec())
}

pub(super) fn build_wmma_probe_iu4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, wmma_probe_iu4_spec())
}

pub(super) fn build_kv_append_batched_int4_keys_fp8_values(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_int4_keys_fp8_values_spec())
}

pub(super) fn build_kv_append_batched_int4_keys(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_int4_keys_spec())
}

pub(super) fn build_attention_decode_int4_keys(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_int4_keys_spec())
}

pub(super) fn build_q4_gemv_c2(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemv_c2_spec())
}

pub(super) fn build_q4_gemv_f16_c2(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemv_f16_c2_spec())
}

pub(super) fn build_q4_gemv_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemv_f16_spec())
}

pub(super) fn build_q8_gemv_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q8_gemv_f16_spec())
}

pub(super) fn build_half_flat(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, half_flat_spec())
}

pub(super) fn build_silu_half_flat(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, silu_half_flat_spec())
}

pub(super) fn build_sigmoid_gate_half_mx(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, sigmoid_gate_half_mx_spec())
}

pub(super) fn build_head_norm_rotary_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, head_norm_rotary_fp8_spec())
}

pub(super) fn build_half_flat_mx(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, half_flat_mx_spec())
}

pub(super) fn build_silu_half_flat_mx(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, silu_half_flat_mx_spec())
}

pub(super) fn build_silu_half(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, silu_half_spec())
}

pub(super) fn build_head_norm_rotary(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, head_norm_rotary_spec())
}

pub(super) fn build_head_norm_rotary_rows(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, head_norm_rotary_rows_spec())
}
pub(super) fn build_rotary_pairs_table(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rotary_pairs_table_spec())
}

pub(super) fn build_row_mean(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, row_mean_spec())
}

pub(super) fn build_kv_append_batched_512(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_512_spec())
}
pub(super) fn build_kv_append_batched_512_indexed(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_512_indexed_spec())
}
pub(super) fn build_kv_append_batched_256_indexed(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_256_indexed_spec())
}
pub(super) fn build_kv_append_batched_256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_256_spec())
}

pub(super) fn build_attention_flash_h64x32_bidirectional(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h64x32_bidirectional_spec())
}

pub(super) fn build_attention_flash_dflash(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_dflash_spec())
}

pub(super) fn build_dflash_conv(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, dflash_conv_spec())
}

pub(super) fn build_attention_flash_dspine(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_dspine_spec())
}

pub(super) fn build_attention_flash_dspine_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_dspine_seats_spec())
}

pub(super) fn build_attention_flash_dspine_seats_h16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_dspine_seats_h16_spec())
}

pub(super) fn build_attention_flash_gemma4_dflash_sliding_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_gemma4_dflash_sliding_seats_spec())
}

pub(super) fn build_attention_flash_gemma4_dflash_full_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_gemma4_dflash_full_seats_spec())
}

pub(super) fn build_attention_flash_gemma4_dflash_rank_sliding_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(
        emitter,
        attention_flash_gemma4_dflash_rank_sliding_seats_spec(),
    )
}

pub(super) fn build_attention_flash_gemma4_dflash_rank_full_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(
        emitter,
        attention_flash_gemma4_dflash_rank_full_seats_spec(),
    )
}
pub(super) fn build_attention_flash_gemma4_dflash12b_sliding_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(
        emitter,
        attention_flash_gemma4_dflash12b_sliding_seats_spec(),
    )
}
pub(super) fn build_attention_flash_gemma4_dflash12b_full_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_gemma4_dflash12b_full_seats_spec())
}
pub(super) fn build_attention_flash_gemma4_dflash12b_rank_sliding_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(
        emitter,
        attention_flash_gemma4_dflash12b_rank_sliding_seats_spec(),
    )
}
pub(super) fn build_attention_flash_gemma4_dflash12b_rank_full_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(
        emitter,
        attention_flash_gemma4_dflash12b_rank_full_seats_spec(),
    )
}

pub(super) fn build_attention_flash_muse_dflash_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_muse_dflash_seats_spec())
}

pub(super) fn build_attention_flash_muse_dflash_rank_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_muse_dflash_rank_seats_spec())
}

pub(super) fn build_attention_flash_dspine_seats_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_dspine_seats_h8_spec())
}

pub(super) fn build_attention_flash_qwen4_dflash_sliding_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_qwen4_dflash_sliding_seats_spec())
}

pub(super) fn build_attention_flash_qwen4_dflash_rank_sliding_seats(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(
        emitter,
        attention_flash_qwen4_dflash_rank_sliding_seats_spec(),
    )
}

pub(super) fn build_dspine_row_scale(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, dspine_row_scale_spec())
}

pub(super) fn build_dspine_message(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, dspine_message_spec())
}

pub(super) fn build_dspine_finish(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, dspine_finish_spec())
}

pub(super) fn build_dspine_rank_sum(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, dspine_rank_sum_spec())
}

pub(super) fn build_dspine_resolve(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, dspine_resolve_spec())
}

pub(super) fn build_f32_top16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, f32_top16_spec())
}

pub(super) fn build_q8_gemm_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q8_gemm_f16_spec())
}

pub(super) fn build_rms_row_wide(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rms_row_wide_spec())
}

pub(super) fn build_rms_row(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rms_row_spec())
}
pub(super) fn build_rms_row_sigmoid(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rms_row_sigmoid_spec())
}

pub(super) fn build_rms_rows(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rms_rows_spec())
}
pub(super) fn build_rms_rows_sigmoid(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rms_rows_sigmoid_spec())
}

pub(super) fn build_l2_row(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, l2_row_spec())
}

pub(super) fn build_elementwise(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, elementwise_spec())
}

pub(super) fn build_copy_flat(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, copy_flat_spec())
}

pub(super) fn build_chain_ids(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, chain_ids_spec())
}

pub(super) fn build_mask_words(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mask_words_spec())
}

pub(super) fn build_copy_list(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, copy_list_spec())
}

pub(super) fn build_graph_conv_pointwise(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_pointwise_spec())
}

pub(super) fn build_graph_conv_pointwise_narrow(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_pointwise_narrow_spec())
}

pub(super) fn build_graph_conv_depthwise3(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_depthwise3_spec())
}

pub(super) fn build_graph_conv_direct(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_direct_spec())
}

pub(super) fn build_graph_maxpool(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_maxpool_spec())
}

pub(super) fn build_graph_resize_nearest(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_resize_nearest_spec())
}

pub(super) fn build_graph_resize_linear(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_resize_linear_spec())
}

pub(super) fn build_graph_add(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_add_spec())
}

pub(super) fn build_graph_unary(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_unary_spec())
}

pub(super) fn build_graph_copy_strided(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_copy_strided_spec())
}

pub(super) fn build_graph_batchnorm(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_batchnorm_spec())
}

pub(super) fn build_graph_global_average_pool(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_global_average_pool_spec())
}

pub(super) fn build_graph_conv_transpose(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_transpose_spec())
}

pub(super) fn build_graph_softmax(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_softmax_spec())
}

pub(super) fn build_graph_matmul(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_matmul_spec())
}

pub(super) fn build_graph_transcend(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_transcend_spec())
}

pub(super) fn build_graph_where(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_where_spec())
}

pub(super) fn build_graph_embedding(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_embedding_spec())
}

pub(super) fn build_graph_layernorm(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_layernorm_spec())
}

pub(super) fn build_graph_chain(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_chain_spec())
}

pub(super) fn build_graph_row_pick(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_row_pick_spec())
}

pub(super) fn build_graph_transpose_tile(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_transpose_tile_spec())
}

pub(super) fn build_graph_conv_depthwise(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_depthwise_spec())
}

pub(super) fn build_graph_conv_patches(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_patches_spec())
}

pub(super) fn build_graph_conv_direct_tile(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_direct_tile_spec())
}

pub(super) fn build_graph_conv_direct_tile_narrow(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_direct_tile_narrow_spec())
}

pub(super) fn build_graph_conv_direct_tile_strided(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_direct_tile_strided_spec())
}

pub(super) fn build_graph_conv_direct_tile_strided_narrow(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_direct_tile_strided_narrow_spec())
}

pub(super) fn build_graph_conv_pointwise_tile(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, graph_conv_pointwise_tile_spec())
}

/// One of Gemma 4's programs' code object (ADR-0016 amendment of 2026-12-02, slice 5).
pub(super) fn build_gemma4(
    emitter: Emitter,
    kernel: Gemma4Kernel,
) -> Result<NativeModule, EmitterError> {
    build(emitter, gemma4_spec(kernel))
}

/// The spec of one of Gemma 4's programs.
fn gemma4_spec(kernel: Gemma4Kernel) -> ModuleSpec {
    match kernel {
        Gemma4Kernel::Norm => gemma4_norm_spec(),
        Gemma4Kernel::NormWide => gemma4_norm_wide_spec(),
        Gemma4Kernel::HeadNorm => gemma4_head_norm_spec(),
        Gemma4Kernel::MuseNorm => muse_glimmer_norm_spec(),
        Gemma4Kernel::MuseHeadNorm => muse_glimmer_head_norm_spec(),
        Gemma4Kernel::MuseGate => muse_glimmer_gate_spec(),
        Gemma4Kernel::MuseAttentionSliding => muse_glimmer_attention_sliding_spec(),
        Gemma4Kernel::MuseAttentionFull => muse_glimmer_attention_full_spec(),
        Gemma4Kernel::MuseAttentionRankSliding => muse_glimmer_attention_rank_sliding_spec(),
        Gemma4Kernel::MuseAttentionRankFull => muse_glimmer_attention_rank_full_spec(),
        Gemma4Kernel::Mxfp4W4a8Rows => gemma4_mxfp4_w4a8_rows_spec(),
        Gemma4Kernel::GeluGate => gemma4_gelu_gate_spec(),
        Gemma4Kernel::Gather => gemma4_gather_spec(),
        Gemma4Kernel::ScaleAdd => gemma4_scale_add_spec(),
        Gemma4Kernel::SoftCap => gemma4_soft_cap_spec(),
        Gemma4Kernel::Interleave => gemma4_interleave_spec(),
        Gemma4Kernel::Q4kInt8Repack => q4k_int8_repack_spec(),
        Gemma4Kernel::AttentionTiledSliding => gemma4_attention_tiled_sliding_spec(),
        Gemma4Kernel::AttentionTiledFull => gemma4_attention_tiled_full_spec(),
        Gemma4Kernel::AttentionTiledSlidingKv2 => gemma4_attention_tiled_sliding_kv2_spec(),
        Gemma4Kernel::AttentionTiledFullKv2 => gemma4_attention_tiled_full_kv2_spec(),
        Gemma4Kernel::AttentionHeadRowsFullDeep => gemma4_attention_head_rows_full_deep_spec(),
        Gemma4Kernel::AttentionHeadRowsFullKv2Deep => {
            gemma4_attention_head_rows_full_kv2_deep_spec()
        }
        Gemma4Kernel::AttentionTiledFullDeep => gemma4_attention_tiled_full_deep_spec(),
        Gemma4Kernel::AttentionTiledFullKv2Deep => gemma4_attention_tiled_full_kv2_deep_spec(),
        Gemma4Kernel::AttentionHeadRowsSpreadFullDeep => {
            gemma4_attention_head_rows_spread_full_deep_spec()
        }
        Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep => {
            gemma4_attention_head_rows_spread_full_kv2_deep_spec()
        }
        Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep => {
            gemma4_attention_head_rows_full_q16_kv1_deep_spec()
        }
        Gemma4Kernel::AttentionTiledFullQ16Kv1Deep => {
            gemma4_attention_tiled_full_q16_kv1_deep_spec()
        }
        Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep => {
            gemma4_attention_head_rows_spread_full_q16_kv1_deep_spec()
        }
        Gemma4Kernel::AttentionTiledSlidingQ16Kv8 => gemma4_attention_tiled_sliding_q16_kv8_spec(),
        Gemma4Kernel::AttentionTiledFullQ16Kv1 => gemma4_attention_tiled_full_q16_kv1_spec(),
        Gemma4Kernel::AttentionGridSliding => gemma4_attention_grid_sliding_spec(),
        Gemma4Kernel::AttentionGridFull => gemma4_attention_grid_full_spec(),
        Gemma4Kernel::AttentionGridSlidingQ16Kv8 => gemma4_attention_grid_sliding_q16_kv8_spec(),
        Gemma4Kernel::AttentionGridFullQ16Kv1 => gemma4_attention_grid_full_q16_kv1_spec(),
        Gemma4Kernel::AttentionGridHeadRowsFullDeep => {
            gemma4_attention_grid_head_rows_full_deep_spec()
        }
        Gemma4Kernel::AttentionGridTiledFullDeep => gemma4_attention_grid_tiled_full_deep_spec(),
        Gemma4Kernel::AttentionGridHeadRowsSpreadFullDeep => {
            gemma4_attention_grid_head_rows_spread_full_deep_spec()
        }
        Gemma4Kernel::AttentionGridHeadRowsFullQ16Kv1Deep => {
            gemma4_attention_grid_head_rows_full_q16_kv1_deep_spec()
        }
        Gemma4Kernel::AttentionGridTiledFullQ16Kv1Deep => {
            gemma4_attention_grid_tiled_full_q16_kv1_deep_spec()
        }
        Gemma4Kernel::AttentionGridHeadRowsSpreadFullQ16Kv1Deep => {
            gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep_spec()
        }
        Gemma4Kernel::AttentionTiledSlidingQ32Kv16 => {
            gemma4_attention_tiled_sliding_q32_kv16_spec()
        }
        Gemma4Kernel::AttentionSharedFullQ32Kv4 => gemma4_attention_shared_full_q32_kv4_spec(),
        Gemma4Kernel::AttentionTiledSlidingQ32Kv16Fp8 => {
            gemma4_attention_tiled_sliding_q32_kv16_fp8_spec()
        }
        Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8 => {
            gemma4_attention_shared_full_q32_kv4_fp8_spec()
        }
        Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products => {
            gemma4_attention_shared_full_q32_kv4_fp8_products_spec()
        }
        Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8 => {
            gemma4_attention_head_rows_full_q32_kv4_fp8_spec()
        }
        Gemma4Kernel::AttentionTiledSlidingQ16Kv8Fp8 => {
            gemma4_attention_tiled_sliding_q16_kv8_fp8_spec()
        }
        Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8 => {
            gemma4_attention_shared_full_q16_kv2_fp8_spec()
        }
        Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8 => {
            gemma4_attention_head_rows_spread_full_q32_kv4_fp8_spec()
        }
        Gemma4Kernel::AttentionHeadRowsFullQ32Kv4 => gemma4_attention_head_rows_full_q32_kv4_spec(),
        Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4 => {
            gemma4_attention_head_rows_spread_full_q32_kv4_spec()
        }
        Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8 => {
            gemma4_attention_head_rows_full_q16_kv2_fp8_spec()
        }
        Gemma4Kernel::AttentionSharedFullQ16Kv2 => gemma4_attention_shared_full_q16_kv2_spec(),
        Gemma4Kernel::AttentionTiledSlidingQ8Kv4 => gemma4_attention_tiled_sliding_q8_kv4_spec(),
        Gemma4Kernel::AttentionTiledFullQ8Kv1Row1024 => {
            gemma4_attention_tiled_full_q8_kv1_row1024_spec()
        }
        Gemma4Kernel::AttentionTiledSlidingQ4Kv1 => gemma4_attention_tiled_sliding_q4_kv1_spec(),
        Gemma4Kernel::AttentionTiledFullQ4Kv1 => gemma4_attention_tiled_full_q4_kv1_spec(),
        _ => unreachable!("a dense program is built by its own module"),
    }
}

/// The norm: `v0` to `v81`, eleven granules.
fn gemma4_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::Norm.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_000a,
        source_bytes: Gemma4Kernel::Norm.source_ir(),
        program: gemma4_norm_program().to_vec(),
    }
}

/// The wide norm (the 31B's hidden row): `v0` to `v144`, nineteen granules.
fn gemma4_norm_wide_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-norm-wide-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::NormWide.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0012,
        source_bytes: Gemma4Kernel::NormWide.source_ir(),
        program: gemma4_norm_wide_program().to_vec(),
    }
}

/// The MXFP4 prompt product over a narrow plane: `v0` to `v202`, twenty-six granules; the 128-row product's modes.
fn gemma4_mxfp4_w4a8_rows_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-mxfp4-w4a8-rows-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::Mxfp4W4a8Rows.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: Gemma4Kernel::Mxfp4W4a8Rows.source_ir(),
        program: gemma4_mxfp4_w4a8_rows_program().to_vec(),
    }
}

/// The norm of Muse Glimmer's 6,656-wide rows, its two epsilons: `v0` to `v186`, twenty-four granules.
fn muse_glimmer_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-muse-glimmer-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::MuseNorm.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0017,
        source_bytes: Gemma4Kernel::MuseNorm.source_ir(),
        program: muse_glimmer_norm_program().to_vec(),
    }
}

/// Muse Glimmer's head norm, a wave a head of 128, its rotary over adjacent pairs: `v0` to `v33`, five granules.
fn muse_glimmer_head_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-muse-glimmer-head-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::MuseHeadNorm.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0004,
        source_bytes: Gemma4Kernel::MuseHeadNorm.source_ir(),
        program: muse_glimmer_head_norm_program().to_vec(),
    }
}

/// Muse Glimmer's gates, the attention's sigmoid and the feed-forward's SwiGLU: `v0` to `v14`, two granules.
fn muse_glimmer_gate_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-muse-glimmer-gate-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::MuseGate.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0001,
        source_bytes: Gemma4Kernel::MuseGate.source_ir(),
        program: muse_glimmer_gate_program().to_vec(),
    }
}

/// Muse Glimmer's sliding layers' attention, 32 heads of 128 over 2 key heads: `v0` to `v175`, twenty-two granules.
fn muse_glimmer_attention_sliding_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-muse-glimmer-attention-sliding-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::MuseAttentionSliding.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0015,
        source_bytes: Gemma4Kernel::MuseAttentionSliding.source_ir(),
        program: muse_glimmer_attention_sliding_program().to_vec(),
    }
}

/// Muse Glimmer's full layers' attention, 32 heads of 128 over 2 key heads, no window: `v0` to `v175`, twenty-two granules.
fn muse_glimmer_attention_full_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-muse-glimmer-attention-full-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::MuseAttentionFull.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0015,
        source_bytes: Gemma4Kernel::MuseAttentionFull.source_ir(),
        program: muse_glimmer_attention_full_program().to_vec(),
    }
}

/// A pair rank's half of Muse Glimmer's sliding layers' attention, 16 heads over 1 key head: `v0` to `v143`, eighteen granules.
fn muse_glimmer_attention_rank_sliding_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-muse-glimmer-attention-rank-sliding-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::MuseAttentionRankSliding.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0011,
        source_bytes: Gemma4Kernel::MuseAttentionRankSliding.source_ir(),
        program: muse_glimmer_attention_rank_sliding_program().to_vec(),
    }
}

/// A pair rank's half of Muse Glimmer's full layers' attention, 16 heads over 1 key head: `v0` to `v143`, eighteen granules.
fn muse_glimmer_attention_rank_full_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-muse-glimmer-attention-rank-full-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::MuseAttentionRankFull.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0011,
        source_bytes: Gemma4Kernel::MuseAttentionRankFull.source_ir(),
        program: muse_glimmer_attention_rank_full_program().to_vec(),
    }
}

/// The head norm: `v0` to `v83`, eleven granules.
fn gemma4_head_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-head-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::HeadNorm.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_000a,
        source_bytes: Gemma4Kernel::HeadNorm.source_ir(),
        program: gemma4_head_norm_program().to_vec(),
    }
}

/// The GELU gate: `v0` to `v39`, five granules.
fn gemma4_gelu_gate_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-gelu-gate-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::GeluGate.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0004,
        source_bytes: Gemma4Kernel::GeluGate.source_ir(),
        program: gemma4_gelu_gate_program().to_vec(),
    }
}

/// The sliding layers' tiled attention on matrix instructions: every register of the file, thirty-two granules,
/// denormals kept.
fn gemma4_attention_tiled_sliding_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSliding.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSliding.source_ir(),
        program: gemma4_attention_tiled_sliding_program().to_vec(),
    }
}

/// The full layers' tiled attention on matrix instructions: every register of the file, thirty-two granules,
/// denormals kept.
fn gemma4_attention_tiled_full_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFull.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFull.source_ir(),
        program: gemma4_attention_tiled_full_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_sliding_spec`] over two key heads (E4B): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_sliding_kv2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-kv2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSlidingKv2.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSlidingKv2.source_ir(),
        program: gemma4_attention_tiled_sliding_kv2_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_spec`] over two key heads (E4B): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_full_kv2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-kv2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFullKv2.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFullKv2.source_ir(),
        program: gemma4_attention_tiled_full_kv2_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_spec`]'s per-head decode program, a row past the depth walked by the deep walk
/// (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_full_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFullDeep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFullDeep.source_ir(),
        program: gemma4_attention_tiled_full_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_kv2_spec`]'s per-head decode program, a row past the depth walked by the deep walk
/// (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_full_kv2_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-kv2-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFullKv2Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFullKv2Deep.source_ir(),
        program: gemma4_attention_tiled_full_kv2_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_spec`]'s decode program, a tile's rows its key head's query heads, a row past the depth
/// walked by the deep walk (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_full_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-full-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsFullDeep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsFullDeep.source_ir(),
        program: gemma4_attention_head_rows_full_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_kv2_spec`]'s decode program, a tile's rows a key head's query heads, a row past the
/// depth walked by the deep walk (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_full_kv2_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-full-kv2-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsFullKv2Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsFullKv2Deep.source_ir(),
        program: gemma4_attention_head_rows_full_kv2_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_head_rows_full_deep_spec`]'s program, every unit of the walk a workgroup of its own (2026-12-11):
/// The 12B's full layers' decode attention on head rows and the deep walk, a tile one token of its one key head's sixteen query heads (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_full_q16_kv1_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-full-q16-kv1-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep.source_ir(),
        program: gemma4_attention_head_rows_full_q16_kv1_deep_program().to_vec(),
    }
}

/// The 12B's full layers' decode attention, the per-head form of the deep walk (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_full_q16_kv1_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-q16-kv1-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFullQ16Kv1Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFullQ16Kv1Deep.source_ir(),
        program: gemma4_attention_tiled_full_q16_kv1_deep_program().to_vec(),
    }
}

/// The 12B's full layers' decode attention on head rows and the deep walk, every unit a workgroup (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_spread_full_q16_kv1_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-spread-full-q16-kv1-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep.source_ir(),
        program: gemma4_attention_head_rows_spread_full_q16_kv1_deep_program().to_vec(),
    }
}

/// thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_spread_full_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-spread-full-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullDeep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullDeep.source_ir(),
        program: gemma4_attention_head_rows_spread_full_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_head_rows_full_kv2_deep_spec`]'s program, every unit of the walk a workgroup of its own
/// (2026-12-11): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_spread_full_kv2_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-spread-full-kv2-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep.source_ir(),
        program: gemma4_attention_head_rows_spread_full_kv2_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_sliding_spec`] at the 12B's shape (sixteen heads over eight key heads, a window of 1,024,
/// a pool row of 2,048): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_sliding_q16_kv8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-q16-kv8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSlidingQ16Kv8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSlidingQ16Kv8.source_ir(),
        program: gemma4_attention_tiled_sliding_q16_kv8_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_spec`] at the 12B's shape (sixteen heads over one key head, a pool row of 2,048):
/// thirty-two granules, denormals kept.
fn gemma4_attention_tiled_full_q16_kv1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-q16-kv1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFullQ16Kv1.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFullQ16Kv1.source_ir(),
        program: gemma4_attention_tiled_full_q16_kv1_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_sliding_spec`]'s slice program (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_sliding_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-sliding-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridSliding.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridSliding.source_ir(),
        program: gemma4_attention_grid_sliding_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_spec`]'s slice program (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_full_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-full-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridFull.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridFull.source_ir(),
        program: gemma4_attention_grid_full_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_sliding_q16_kv8_spec`]'s slice program (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_sliding_q16_kv8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-sliding-q16-kv8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridSlidingQ16Kv8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridSlidingQ16Kv8.source_ir(),
        program: gemma4_attention_grid_sliding_q16_kv8_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_q16_kv1_spec`]'s slice program (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_full_q16_kv1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-full-q16-kv1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridFullQ16Kv1.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridFullQ16Kv1.source_ir(),
        program: gemma4_attention_grid_full_q16_kv1_program().to_vec(),
    }
}

/// [`gemma4_attention_head_rows_full_deep_spec`]'s slice program, E2B's full layers' decode, head rows (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_head_rows_full_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-head-rows-full-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridHeadRowsFullDeep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridHeadRowsFullDeep.source_ir(),
        program: gemma4_attention_grid_head_rows_full_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_deep_spec`]'s slice program, E2B's full layers' decode, per head (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_tiled_full_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-tiled-full-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridTiledFullDeep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridTiledFullDeep.source_ir(),
        program: gemma4_attention_grid_tiled_full_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_head_rows_spread_full_deep_spec`]'s slice program, E2B's full layers' decode, head rows, every unit a workgroup (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_head_rows_spread_full_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-head-rows-spread-full-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridHeadRowsSpreadFullDeep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridHeadRowsSpreadFullDeep.source_ir(),
        program: gemma4_attention_grid_head_rows_spread_full_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_head_rows_full_q16_kv1_deep_spec`]'s slice program, the 12B's full layers' decode, head rows (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_head_rows_full_q16_kv1_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-head-rows-full-q16-kv1-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridHeadRowsFullQ16Kv1Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridHeadRowsFullQ16Kv1Deep.source_ir(),
        program: gemma4_attention_grid_head_rows_full_q16_kv1_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_tiled_full_q16_kv1_deep_spec`]'s slice program, the 12B's full layers' decode, per head (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_tiled_full_q16_kv1_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-tiled-full-q16-kv1-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridTiledFullQ16Kv1Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridTiledFullQ16Kv1Deep.source_ir(),
        program: gemma4_attention_grid_tiled_full_q16_kv1_deep_program().to_vec(),
    }
}

/// [`gemma4_attention_head_rows_spread_full_q16_kv1_deep_spec`]'s slice program, the 12B's full layers' decode, head rows, every unit a workgroup (ADR-0049 amendment of 2026-12-12): its registers, its records in place of its rows.
fn gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-grid-head-rows-spread-full-q16-kv1-deep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionGridHeadRowsSpreadFullQ16Kv1Deep.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionGridHeadRowsSpreadFullQ16Kv1Deep.source_ir(),
        program: gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep_program().to_vec(),
    }
}

/// The 31B's sliding layers' tiled attention on matrix instructions (thirty-two heads over sixteen key heads, a window
/// of 1,024, a pool row of 4,096): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_sliding_q32_kv16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-q32-kv16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSlidingQ32Kv16.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSlidingQ32Kv16.source_ir(),
        program: gemma4_attention_tiled_sliding_q32_kv16_program().to_vec(),
    }
}

/// The 31B's full layers' attention (thirty-two heads over four key heads, a pool row of 4,096), each key head's tiles
/// shared by its eight query heads: thirty-two granules, denormals kept.
fn gemma4_attention_shared_full_q32_kv4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-shared-full-q32-kv4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionSharedFullQ32Kv4.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionSharedFullQ32Kv4.source_ir(),
        program: gemma4_attention_shared_full_q32_kv4_program().to_vec(),
    }
}

/// The 31B's sliding layers' attention over its FP8 cache (ADR-0050 amendment of 2026-12-07): thirty-two granules,
/// denormals kept.
fn gemma4_attention_tiled_sliding_q32_kv16_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-q32-kv16-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSlidingQ32Kv16Fp8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSlidingQ32Kv16Fp8.source_ir(),
        program: gemma4_attention_tiled_sliding_q32_kv16_fp8_program().to_vec(),
    }
}

/// The 31B's full layers' shared walk over its FP8 cache (ADR-0050 amendment of 2026-12-07): thirty-two granules,
/// denormals kept.
fn gemma4_attention_shared_full_q32_kv4_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-shared-full-q32-kv4-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8.source_ir(),
        program: gemma4_attention_shared_full_q32_kv4_fp8_program().to_vec(),
    }
}

/// The 31B's full layers' shared walk on the eight-bit matrix instruction (ADR-0016 amendment of 2026-12-10): thirty-two
/// granules, denormals kept.
fn gemma4_attention_shared_full_q32_kv4_fp8_products_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-shared-full-q32-kv4-fp8-products-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products.source_ir(),
        program: gemma4_attention_shared_full_q32_kv4_fp8_products_program().to_vec(),
    }
}

/// The 31B's full layers' decode attention over its FP8 cache, a tile's rows a key head's query heads (2026-12-07):
/// thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_full_q32_kv4_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-full-q32-kv4-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8.source_ir(),
        program: gemma4_attention_head_rows_full_q32_kv4_fp8_program().to_vec(),
    }
}

/// The 31B's full layers' decode attention over its FP8 cache, every unit of the walk a workgroup of its own
/// (2026-12-08): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_spread_full_q32_kv4_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-spread-full-q32-kv4-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8.source_ir(),
        program: gemma4_attention_head_rows_spread_full_q32_kv4_fp8_program().to_vec(),
    }
}

/// The 31B's full layers' decode attention over its half-precision cache, a tile's rows a key head's query heads
/// (2026-12-10): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_full_q32_kv4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-full-q32-kv4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsFullQ32Kv4.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsFullQ32Kv4.source_ir(),
        program: gemma4_attention_head_rows_full_q32_kv4_program().to_vec(),
    }
}

/// The 31B's full layers' decode attention over its half-precision cache, a tile's rows a key head's query heads
/// (2026-12-10): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_spread_full_q32_kv4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-spread-full-q32-kv4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4.source_ir(),
        program: gemma4_attention_head_rows_spread_full_q32_kv4_program().to_vec(),
    }
}

/// The 31B's sliding layers over its FP8 cache on a rank of a pair (ADR-0049 amendment of 2026-12-07): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_sliding_q16_kv8_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-q16-kv8-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSlidingQ16Kv8Fp8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSlidingQ16Kv8Fp8.source_ir(),
        program: gemma4_attention_tiled_sliding_q16_kv8_fp8_program().to_vec(),
    }
}

/// The 31B's full layers' shared walk over its FP8 cache on a rank of a pair (2026-12-08): thirty-two granules,
/// denormals kept.
fn gemma4_attention_shared_full_q16_kv2_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-shared-full-q16-kv2-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8.source_ir(),
        program: gemma4_attention_shared_full_q16_kv2_fp8_program().to_vec(),
    }
}

/// The 31B's full layers' decode attention over its FP8 cache on a rank of a pair, a tile's rows a key head's query heads (ADR-0049 amendment of 2026-12-07): thirty-two granules, denormals kept.
fn gemma4_attention_head_rows_full_q16_kv2_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-head-rows-full-q16-kv2-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8.source_ir(),
        program: gemma4_attention_head_rows_full_q16_kv2_fp8_program().to_vec(),
    }
}

/// The 31B's full layers' attention on a rank of a pair (sixteen heads over two key heads of 512, a pool row of 2,048),
/// each key head's tiles shared by its eight query heads (2026-12-08): thirty-two granules, denormals kept.
fn gemma4_attention_shared_full_q16_kv2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-shared-full-q16-kv2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionSharedFullQ16Kv2.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionSharedFullQ16Kv2.source_ir(),
        program: gemma4_attention_shared_full_q16_kv2_program().to_vec(),
    }
}

/// The tiled attention on matrix instructions of the 12B's sliding layers on a rank of a pair (eight heads over four
/// key heads of 256, a window of 1,024, a pool row of 1,024): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_sliding_q8_kv4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-q8-kv4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSlidingQ8Kv4.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSlidingQ8Kv4.source_ir(),
        program: gemma4_attention_tiled_sliding_q8_kv4_program().to_vec(),
    }
}

/// The tiled attention on matrix instructions of the 12B's full layers on a rank of a pair (eight heads over its one
/// key head of 512, a pool row of 1,024): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_full_q8_kv1_row1024_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-q8-kv1-row1024-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFullQ8Kv1Row1024.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFullQ8Kv1Row1024.source_ir(),
        program: gemma4_attention_tiled_full_q8_kv1_row1024_program().to_vec(),
    }
}

/// The tiled attention on matrix instructions of E2B's and E4B's sliding layers on a rank of a pair (four heads over
/// one key head of 256, a window of 512, a pool row of 512): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_sliding_q4_kv1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-sliding-q4-kv1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledSlidingQ4Kv1.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledSlidingQ4Kv1.source_ir(),
        program: gemma4_attention_tiled_sliding_q4_kv1_program().to_vec(),
    }
}

/// The tiled attention on matrix instructions of E2B's and E4B's full layers on a rank of a pair (four heads over one
/// key head of 512, a pool row of 512): thirty-two granules, denormals kept.
fn gemma4_attention_tiled_full_q4_kv1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-attention-tiled-full-q4-kv1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::AttentionTiledFullQ4Kv1.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Gemma4Kernel::AttentionTiledFullQ4Kv1.source_ir(),
        program: gemma4_attention_tiled_full_q4_kv1_program().to_vec(),
    }
}

/// The the `Q6_K` table rows gathered by token, scaled: `v0` to `v19`, three granules.
fn gemma4_gather_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-gather-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::Gather.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0002,
        source_bytes: Gemma4Kernel::Gather.source_ir(),
        program: gemma4_gather_program().to_vec(),
    }
}

/// The the scaled sum `(x + y) · s` or `x · s`: `v0` to `v4`, one granule.
fn gemma4_scale_add_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-scale-add-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::ScaleAdd.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0000,
        source_bytes: Gemma4Kernel::ScaleAdd.source_ir(),
        program: gemma4_scale_add_program().to_vec(),
    }
}

/// The soft-cap of a sampled row (ABI 71, `tenta-soft-cap` v2 in binary32): VGPRs up to `v34`, five granules of eight;
/// binary32 denormals kept, so a quotient and a product near zero answer the host's IEEE bits.
fn gemma4_soft_cap_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-soft-cap-v2",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::SoftCap.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0004,
        source_bytes: Gemma4Kernel::SoftCap.source_ir(),
        program: gemma4_soft_cap_program().to_vec(),
    }
}

/// The interleave of a `Q4_0` plane, and the measure and narrowing of a `BF16` one: VGPRs up to `v137`, eighteen granules
/// of eight.
fn gemma4_interleave_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gemma4-interleave-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::Interleave.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0011,
        source_bytes: Gemma4Kernel::Interleave.source_ir(),
        program: gemma4_interleave_program().to_vec(),
    }
}
fn q4k_int8_repack_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-repack-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Gemma4Kernel::Q4kInt8Repack.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0004,
        source_bytes: Gemma4Kernel::Q4kInt8Repack.source_ir(),
        program: q4k_int8_repack_program().to_vec(),
    }
}

/// One of the post-norm encoder's own programs' code object (the AMD levers of 2026-12-02).
pub(super) fn build_post_norm(
    emitter: Emitter,
    kernel: PostNormKernel,
) -> Result<NativeModule, EmitterError> {
    build(emitter, post_norm_spec(kernel)?)
}

/// The spec of one of the post-norm encoder's own programs.
fn post_norm_spec(kernel: PostNormKernel) -> Result<ModuleSpec, EmitterError> {
    match kernel {
        PostNormKernel::LinearNarrow => Ok(post_norm_linear_narrow_spec()),
        PostNormKernel::Attention => Ok(post_norm_attention_spec()),
        PostNormKernel::LayerNorm => Ok(post_norm_layer_norm_spec()),
        PostNormKernel::LinearScalar => Ok(post_norm_linear_scalar_spec()),
        PostNormKernel::Embedding | PostNormKernel::Add => Err(EmitterError::ArtifactInvalid),
    }
}

/// The narrow product: `v0` to `v159` (32 staged values), twenty granules. Its granule is asserted
/// against the source by `kernel-forge --check`.
fn post_norm_linear_narrow_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-post-norm-linear-narrow-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PostNormKernel::LinearNarrow.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0013,
        source_bytes: PostNormKernel::LinearNarrow.source_ir(),
        program: post_norm_linear_narrow_program().to_vec(),
    }
}

/// The scalar-weight product: `v0` to `v135` (two sets of 16 tokens' values, 16 staged, 32 sums,
/// the epilogue's values, residual and GELU work), seventeen granules. Its granule is asserted
/// against the source by `kernel-forge --check`.
fn post_norm_linear_scalar_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-post-norm-linear-scalar-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PostNormKernel::LinearScalar.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0010,
        source_bytes: PostNormKernel::LinearScalar.source_ir(),
        program: post_norm_linear_scalar_program().to_vec(),
    }
}

/// The LayerNorm: `v0` to `v199` (four banks of 32 values, then eight quotients' scratch),
/// twenty-five granules. Its granule is asserted
/// against the source by `kernel-forge --check`.
fn post_norm_layer_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-post-norm-layer-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PostNormKernel::LayerNorm.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0018,
        source_bytes: PostNormKernel::LayerNorm.source_ir(),
        program: post_norm_layer_norm_program().to_vec(),
    }
}

/// The attention: `v0` to `v223` (the query, the output, the scores and the maximum's tree), 28
/// granules. Its granule is asserted against the source by `kernel-forge --check`.
fn post_norm_attention_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-post-norm-attention-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PostNormKernel::Attention.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001b,
        source_bytes: PostNormKernel::Attention.source_ir(),
        program: post_norm_attention_program().to_vec(),
    }
}

/// One Whisper program's code object (TF-P02-129).
pub(super) fn build_whisper(
    emitter: Emitter,
    kernel: WhisperKernel,
) -> Result<NativeModule, EmitterError> {
    build(emitter, whisper_kernel_spec(kernel))
}

pub(super) fn build_vits(
    emitter: Emitter,
    kernel: VitsKernel,
) -> Result<NativeModule, EmitterError> {
    build(emitter, vits_kernel_spec(kernel))
}

pub(super) fn build_rotary_int4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rotary_int4_spec())
}

pub(super) fn build_rotary_half(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rotary_half_spec())
}

pub(super) fn build_rotary_partial(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rotary_partial_spec())
}

pub(super) fn build_rotary_imrope(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rotary_imrope_spec())
}

pub(super) fn build_conv_causal(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, conv_causal_spec())
}

pub(super) fn build_delta_rule_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, delta_rule_f16_spec())
}

pub(super) fn build_nano_delta(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_delta_spec())
}
pub(super) fn build_nano_grid_product(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_grid_product_spec())
}
pub(super) fn build_nano_book_product(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_book_product_spec())
}
pub(super) fn build_nano_product(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_product_spec())
}
/// One of the own programs of NemoChonk Nano's vision tower.
pub(super) fn build_nano_tower(
    emitter: Emitter,
    kernel: NanoTowerKernel,
) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_tower_spec(kernel)?)
}
pub(super) fn build_nano_product_tiles(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_product_tiles_spec())
}
pub(super) fn build_nano_expert_tiles(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_expert_tiles_spec())
}
pub(super) fn build_nano_wide_tiles(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_wide_tiles_spec())
}
pub(super) fn build_nano_int8_quantize(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_quantize_spec())
}
pub(super) fn build_nano_int8_q8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q8_spec())
}
pub(super) fn build_nano_int8_q8_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q8_up_spec())
}
pub(super) fn build_nano_int8_mxfp4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_mxfp4_spec())
}
pub(super) fn build_nano_int8_mxfp4_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_mxfp4_up_spec())
}
pub(super) fn build_nano_int8_q6k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q6k_spec())
}
pub(super) fn build_nano_int8_q6k_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q6k_up_spec())
}
pub(super) fn build_nano_int8_iq3s(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq3s_spec())
}
pub(super) fn build_nano_int8_iq3xxs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq3xxs_spec())
}
pub(super) fn build_nano_int8_q5k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q5k_spec())
}
pub(super) fn build_nano_int8_q5k_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q5k_up_spec())
}
pub(super) fn build_nano_int8_q4k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q4k_spec())
}
pub(super) fn build_nano_int8_q4k_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_q4k_up_spec())
}
pub(super) fn build_nano_int8_iq4xs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq4xs_spec())
}
pub(super) fn build_nano_int8_iq4xs_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq4xs_up_spec())
}
pub(super) fn build_nano_int8_iq2s(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq2s_spec())
}
pub(super) fn build_nano_int8_iq2xs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq2xs_spec())
}
pub(super) fn build_nano_int8_iq2xs_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq2xs_up_spec())
}
pub(super) fn build_nano_int8_iq2xxs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq2xxs_spec())
}
pub(super) fn build_nano_int8_iq2xxs_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq2xxs_up_spec())
}
pub(super) fn build_nano_int8_iq1s(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_iq1s_spec())
}
pub(super) fn build_nano_int16_quantize(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_quantize_spec())
}
pub(super) fn build_nano_int16_q8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q8_spec())
}
pub(super) fn build_nano_int16_q8_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q8_up_spec())
}
pub(super) fn build_nano_int16_mxfp4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_mxfp4_spec())
}
pub(super) fn build_nano_int16_mxfp4_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_mxfp4_up_spec())
}
pub(super) fn build_nano_int8_mxfp4_turned(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int8_mxfp4_turned_spec())
}
pub(super) fn build_nano_int16_mxfp4_live(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_mxfp4_live_spec())
}
pub(super) fn build_nano_int16_mxfp4_picked(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_mxfp4_picked_spec())
}
pub(super) fn build_nano_int16_q6k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q6k_spec())
}
pub(super) fn build_nano_int16_q6k_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q6k_up_spec())
}
pub(super) fn build_nano_int16_iq3s(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq3s_spec())
}
pub(super) fn build_nano_int16_iq3xxs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq3xxs_spec())
}
pub(super) fn build_nano_int16_q5k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q5k_spec())
}
pub(super) fn build_nano_int16_q5k_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q5k_up_spec())
}
pub(super) fn build_nano_int16_q4k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q4k_spec())
}
pub(super) fn build_nano_int16_q4k_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_q4k_up_spec())
}
pub(super) fn build_nano_int16_iq4xs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq4xs_spec())
}
pub(super) fn build_nano_int16_iq4xs_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq4xs_up_spec())
}
pub(super) fn build_nano_int16_iq2s(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq2s_spec())
}
pub(super) fn build_nano_int16_iq2xs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq2xs_spec())
}
pub(super) fn build_nano_int16_iq2xs_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq2xs_up_spec())
}
pub(super) fn build_nano_int16_iq2xxs(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq2xxs_spec())
}
pub(super) fn build_nano_int16_iq2xxs_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq2xxs_up_spec())
}
pub(super) fn build_nano_int16_iq1s(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_int16_iq1s_spec())
}
pub(super) fn build_nano_rows_visit(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_rows_visit_spec())
}
pub(super) fn build_nano_rows_combine(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_rows_combine_spec())
}
pub(super) fn build_nano_rows_join(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_rows_join_spec())
}
pub(super) fn build_nano_rows_mix(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_rows_mix_spec())
}
pub(super) fn build_nano_rows_fold(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_rows_fold_spec())
}
pub(super) fn build_nano_pick_peaks(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_pick_peaks_spec())
}
pub(super) fn build_nano_pick_greedy(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_pick_greedy_spec())
}
pub(super) fn build_nano_sample_peak(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sample_peak_spec())
}
pub(super) fn build_nano_sample_mass(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sample_mass_spec())
}
pub(super) fn build_nano_sample_draw(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sample_draw_spec())
}
pub(super) fn build_nano_sample_send(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sample_send_spec())
}
pub(super) fn build_nano_step_route(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_route_spec())
}
pub(super) fn build_nano_step_rates(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_rates_spec())
}
pub(super) fn build_nano_step_store(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_store_spec())
}
pub(super) fn build_nano_step_visit(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_visit_spec())
}
pub(super) fn build_nano_lone_visit(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_lone_visit_spec())
}
pub(super) fn build_nano_lone_combine(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_lone_combine_spec())
}
pub(super) fn build_nano_step_combine(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_combine_spec())
}
pub(super) fn build_nano_step_mix(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_mix_spec())
}
pub(super) fn build_nano_step_delta(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_delta_spec())
}
pub(super) fn build_nano_step_norm(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_norm_spec())
}
pub(super) fn build_nano_step_order(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_order_spec())
}
pub(super) fn build_nano_step_gather(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_gather_spec())
}
pub(super) fn build_nano_step_embed_q8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_embed_q8_spec())
}
pub(super) fn build_nano_step_embed_q4k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_embed_q4k_spec())
}
pub(super) fn build_nano_step_embed_q5k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_embed_q5k_spec())
}
pub(super) fn build_nano_step_embed_q6k(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_embed_q6k_spec())
}
pub(super) fn build_nano_step_embed_bf16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_step_embed_bf16_spec())
}
pub(super) fn build_nano_sparse_norm(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_norm_spec())
}
pub(super) fn build_nano_sparse_turn(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_turn_spec())
}
pub(super) fn build_nano_sparse_scores(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_scores_spec())
}
pub(super) fn build_nano_sparse_seek(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_seek_spec())
}
pub(super) fn build_nano_bf16_grouped(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_bf16_grouped_spec())
}
pub(super) fn build_nano_bf16_grouped_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_bf16_grouped_up_spec())
}
pub(super) fn build_nano_bf16_expert(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_bf16_expert_spec())
}
pub(super) fn build_nano_bf16_expert_up(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_bf16_expert_up_spec())
}
pub(super) fn build_nano_bf16_product(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_bf16_product_spec())
}
pub(super) fn build_nano_sparse_match(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_match_spec())
}
pub(super) fn build_nano_sparse_weigh(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_weigh_spec())
}
pub(super) fn build_nano_sparse_gather(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_gather_spec())
}
pub(super) fn build_nano_sparse_select(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_select_spec())
}
pub(super) fn build_nano_sparse_dots(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_dots_spec())
}
pub(super) fn build_nano_sparse_shares(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_shares_spec())
}
pub(super) fn build_nano_sparse_join(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_join_spec())
}
pub(super) fn build_nano_head_join(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_head_join_spec())
}
pub(super) fn build_nano_head_kept(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_head_kept_spec())
}
pub(super) fn build_nano_unsure_mix(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_unsure_mix_spec())
}
pub(super) fn build_nano_unsure_delta(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_unsure_delta_spec())
}
pub(super) fn build_nano_coarse_codes(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_coarse_codes_spec())
}
pub(super) fn build_nano_coarse_ranks(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_coarse_ranks_spec())
}
pub(super) fn build_nano_coarse_list(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_coarse_list_spec())
}
pub(super) fn build_nano_coarse_rows(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_coarse_rows_spec())
}
pub(super) fn build_nano_coarse_pick(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_coarse_pick_spec())
}
pub(super) fn build_nano_sparse_sums(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nano_sparse_sums_spec())
}

pub(super) fn build_delta_rule(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, delta_rule_spec())
}
pub(super) fn build_delta_rule_sigmoid(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, delta_rule_sigmoid_spec())
}

pub(super) fn build_attention_wide_int4_keys_fp8_values(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_wide_int4_keys_fp8_values_spec())
}

pub(super) fn build_attention_wide(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_wide_spec())
}
pub(super) fn build_attention_wide_indexed(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_wide_indexed_spec())
}
pub(super) fn build_attention_wide_indexed_kv1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_wide_indexed_kv1_spec())
}

pub(super) fn build_attention_wide_tiled(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_wide_tiled_spec())
}

pub(super) fn build_attention_flash_wide_int4_keys_fp8_values(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_int4_keys_fp8_values_spec())
}

pub(super) fn build_attention_flash_wide(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_spec())
}

pub(super) fn build_kv_append_fp8_r512(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_r512_spec())
}
pub(super) fn build_kv_append_fp8_r256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_r256_spec())
}

pub(super) fn build_kv_append_fp8_h128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_h128_spec())
}
pub(super) fn build_kv_append_fp8_h128_keys1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_h128_keys1_spec())
}
pub(super) fn build_kv_append_fp8_h128_keys2(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_h128_keys2_spec())
}
pub(super) fn build_kv_append_fp8_h128_keys3(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_h128_keys3_spec())
}
pub(super) fn build_kv_append_fp8_h128_keys4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_h128_keys4_spec())
}

pub(super) fn build_kv_append_fp8_r1024(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_fp8_r1024_spec())
}

pub(super) fn build_attention_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_fp8_spec())
}

pub(super) fn build_attention_fp8_fold(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_fp8_fold_spec())
}

pub(super) fn build_attention_fp8_shared3(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_fp8_shared3_spec())
}

pub(super) fn build_attention_fp8_shared4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_fp8_shared4_spec())
}

pub(super) fn build_attention_fp8_shared5(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_fp8_shared5_spec())
}

pub(super) fn build_attention_fp8_shared6(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_fp8_shared6_spec())
}

pub(super) fn build_mxfp4_w4a8_t256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_w4a8_t256_spec())
}

pub(super) fn build_q4_0_w4a8_t256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_0_w4a8_t256_spec())
}

pub(super) fn build_mlx_affine_q4_w4a8_t256(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mlx_affine_q4_w4a8_t256_spec())
}

pub(super) fn build_mxfp4_w4a8_r32_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_w4a8_r32_t16_spec())
}

pub(super) fn build_mxfp4_w4a8_r64_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_w4a8_r64_t16_spec())
}

pub(super) fn build_mxfp4_w4a8_r64_t64(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mxfp4_w4a8_r64_t64_spec())
}

pub(super) fn build_fp8_channel_activation(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_channel_activation_spec())
}

pub(super) fn build_fp8_channel_maximum(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_channel_maximum_spec())
}

pub(super) fn build_fp8_channel_t256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_channel_t256_spec())
}

pub(super) fn build_fp8_channel_r32_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_channel_r32_t16_spec())
}

pub(super) fn build_fp8_channel_r64_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_channel_r64_t16_spec())
}

pub(super) fn build_fp8_channel_r64_t64(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, fp8_channel_r64_t64_spec())
}

pub(super) fn build_nvfp4_gemm_f16_t256(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nvfp4_gemm_f16_t256_spec())
}

pub(super) fn build_mx_activation_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, mx_activation_fp8_spec())
}

pub(super) fn build_rms_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rms_fp8_spec())
}

pub(super) fn build_half_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, half_fp8_spec())
}

pub(super) fn build_mx_activation_fp8_maximum(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, mx_activation_fp8_maximum_spec())
}

pub(super) fn build_stamp(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, stamp_spec())
}

pub(super) fn build_prefill_half_mx(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, prefill_half_mx_spec())
}

pub(super) fn build_silu_half_mx(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, silu_half_mx_spec())
}

pub(super) fn build_attention_flash_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_spec())
}

pub(super) fn build_attention_flash_fp8_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_h12_spec())
}
pub(super) fn build_attention_flash_fp8_h6(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_h6_spec())
}

pub(super) fn build_attention_flash_fp8_cache(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_cache_spec())
}

pub(super) fn build_attention_flash_fp8_cache_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_cache_h12_spec())
}
pub(super) fn build_attention_flash_fp8_cache_h6(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_fp8_cache_h6_spec())
}

pub(super) fn build_attention_flash_wide_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_h12_spec())
}
pub(super) fn build_attention_flash_wide_q8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_q8_spec())
}
pub(super) fn build_attention_flash_wide_q4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_q4_spec())
}
pub(super) fn build_attention_flash_wide_q16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_q16_spec())
}
pub(super) fn build_attention_flash_wide_q16_kv2(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_q16_kv2_spec())
}
pub(super) fn build_attention_flash_wide_q8_kv1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_q8_kv1_spec())
}
pub(super) fn build_attention_head_rows_q16_kv2(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_head_rows_q16_kv2_spec())
}
pub(super) fn build_attention_head_rows_q8_kv1(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_head_rows_q8_kv1_spec())
}
pub(super) fn build_attention_flash_h4(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h4_spec())
}
pub(super) fn build_attention_flash_h8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h8_spec())
}
pub(super) fn build_attention_flash_h12(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h12_spec())
}
pub(super) fn build_attention_flash_h16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_h16_spec())
}
pub(super) fn build_attention_decode_fused_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_h4_spec())
}
pub(super) fn build_attention_decode_fused_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_h8_spec())
}
pub(super) fn build_attention_decode_fused_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_h12_spec())
}
pub(super) fn build_attention_decode_fused_h16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_fused_h16_spec())
}
pub(super) fn build_attention_decode_rows_h4(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_h4_spec())
}
pub(super) fn build_attention_decode_rows_h8(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_h8_spec())
}
pub(super) fn build_attention_decode_rows_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_h12_spec())
}
pub(super) fn build_attention_decode_rows_h16(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_decode_rows_h16_spec())
}
pub(super) fn build_kv_append_batched_128(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_128_spec())
}
pub(super) fn build_kv_append_batched_384(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, kv_append_batched_384_spec())
}
pub(super) fn build_rotary_batched_heads(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, rotary_batched_heads_spec())
}
pub(super) fn build_attention_wide_grid(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_wide_grid_spec())
}

pub(super) fn build_attention_flash_wide_grid(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_grid_spec())
}

pub(super) fn build_attention_flash_wide_grid_h12(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_grid_h12_spec())
}

pub(super) fn build_attention_flash_wide_grid_h6(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_grid_h6_spec())
}

pub(super) fn build_attention_grid_merge(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_grid_merge_spec())
}

pub(super) fn build_attention_flash_wide_h6(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_wide_h6_spec())
}

pub(super) fn build_q4_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_t16_spec())
}

pub(super) fn build_q4_0_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_0_gemm_f16_t16_spec())
}

pub(super) fn build_q4_0_gemm_f16_t1c(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_0_gemm_f16_t1c_spec())
}

pub(super) fn build_q4_lone_row(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_lone_row_spec())
}

pub(super) fn build_q4_lone_row_c(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_lone_row_c_spec())
}

pub(super) fn build_q5_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q5_gemm_f16_t16_spec())
}

pub(super) fn build_q4_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_t32_spec())
}

pub(super) fn build_q4_0_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_0_gemm_f16_t32_spec())
}

pub(super) fn build_q5_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q5_gemm_f16_t32_spec())
}

pub(super) fn build_q6_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_f16_t16_spec())
}

pub(super) fn build_q6_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_f16_t32_spec())
}

pub(super) fn build_q4_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_t1_spec())
}
pub(super) fn build_q4_gemm_f16_t1c(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_f16_t1c_spec())
}

pub(super) fn build_q5_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q5_gemm_f16_t1_spec())
}

pub(super) fn build_q6_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_f16_t1_spec())
}
pub(super) fn build_q6_gemm_f16_t1c(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_f16_t1c_spec())
}

pub(super) fn build_q8_gemm_f16_t1(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q8_gemm_f16_t1_spec())
}

pub(super) fn build_q8_gemm_f16_t1_ahead(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q8_gemm_f16_t1_ahead_spec())
}

pub(super) fn build_q8_gemm_f16_t16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q8_gemm_f16_t16_spec())
}

pub(super) fn build_q8_gemm_f16_t32(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q8_gemm_f16_t32_spec())
}

pub(super) fn build_delta_wmma(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, delta_wmma_spec())
}
pub(super) fn build_delta_split(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, delta_split_spec())
}

pub(super) fn build_delta_chunked(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, delta_chunked_spec())
}

pub(super) fn build_prefill_quantize(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, prefill_quantize_spec())
}

pub(super) fn build_q6_gemm_wmma(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q6_gemm_wmma_spec())
}

pub(super) fn build_q4_gemm_wmma(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, q4_gemm_wmma_spec())
}

pub(super) fn build_wmma_rate_f16(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, wmma_rate_f16_spec())
}

pub(super) fn build_wmma_rate_fp8(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, wmma_rate_fp8_spec())
}

pub(super) fn build_wmma_throughput(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, wmma_throughput_spec())
}

pub(super) fn build_wmma_probe(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, wmma_probe_spec())
}

pub(super) fn build_gated_silu_q8(
    emitter: Emitter,
    source: GatedSiluKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != GatedSiluKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "gated SiLU Q8_1 kernel IR version is not 1",
        ));
    }
    build(emitter, gated_silu_q8_spec())
}

pub(super) fn build_q4_gemv_wave32(
    emitter: Emitter,
    source: Q4GemvKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != Q4GemvKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "Q4_K wave32 GEMV kernel IR version is not 1",
        ));
    }
    build(emitter, q4_gemv_wave32_spec())
}

pub(super) fn build_q6_gemv(
    emitter: Emitter,
    source: Q6GemvKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != Q6GemvKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "Q6_K GEMV kernel IR version is not 1",
        ));
    }
    build(emitter, q6_gemv_spec())
}

pub(super) fn build_q8_quantize(
    emitter: Emitter,
    source: Q8QuantizeKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != Q8QuantizeKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "Q8_1 quantize kernel IR version is not 1",
        ));
    }
    build(emitter, q8_quantize_spec())
}

pub(super) fn build_f32_argmax(
    emitter: Emitter,
    source: F32ArgmaxKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != F32ArgmaxKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "F32 argmax kernel IR version is not 1",
        ));
    }
    build(emitter, f32_argmax_spec())
}

pub(super) fn build_argmax_pick(
    emitter: Emitter,
    source: ArgmaxPickKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != ArgmaxPickKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "greedy pick kernel IR version is not 1",
        ));
    }
    build(emitter, argmax_pick_spec())
}

pub(super) fn build_sampled_pick(
    emitter: Emitter,
    source: SampledPickKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != SampledPickKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "sampled pick kernel IR version is not 1",
        ));
    }
    build(emitter, sampled_pick_spec())
}

pub(super) fn build_stream(
    emitter: Emitter,
    source: StreamKernelIr,
) -> Result<NativeModule, EmitterError> {
    let spec = match source {
        StreamKernelIr::PRODUCT_BF16 => stream_product_bf16_spec(),
        StreamKernelIr::NORM => stream_norm_spec(),
        StreamKernelIr::OPS => stream_ops_spec(),
        StreamKernelIr::PLE_GATE => stream_ple_gate_spec(),
        StreamKernelIr::PLE_CONV => stream_ple_conv_spec(),
        StreamKernelIr::ATTENTION => stream_attention_spec(),
        _ => {
            return Err(EmitterError::UnsupportedOperands(
                "stream kernel IR is none of the six programs",
            ));
        }
    };
    build(emitter, spec)
}

pub(super) fn build_w4a8(
    emitter: Emitter,
    source: W4a8KernelIr,
) -> Result<NativeModule, EmitterError> {
    let spec = match source {
        W4a8KernelIr::QUANTIZE => w4a8_quantize_spec(),
        W4a8KernelIr::GATE_UP => w4a8_gate_up_spec(),
        W4a8KernelIr::DOWN => w4a8_down_spec(),
        W4a8KernelIr::COMBINE => w4a8_combine_spec(),
        W4a8KernelIr::SILU => w4a8_silu_spec(),
        W4a8KernelIr::GATE_UP_WMMA => w4a8_gate_up_wmma_spec(),
        W4a8KernelIr::DOWN_WMMA => w4a8_down_wmma_spec(),
        W4a8KernelIr::TILE_X => w4a8_tile_x_spec(),
        W4a8KernelIr::GATE_UP_WMMA16 => w4a8_gate_up_wmma16_spec(),
        W4a8KernelIr::DOWN_WMMA16 => w4a8_down_wmma16_spec(),
        _ => {
            return Err(EmitterError::UnsupportedOperands(
                "W4A8 kernel IR is none of the five programs",
            ));
        }
    };
    build(emitter, spec)
}

pub(super) fn build_speculative_pick(
    emitter: Emitter,
    source: SpeculativePickKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != SpeculativePickKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "speculative pick kernel IR version is not 1",
        ));
    }
    build(emitter, speculative_pick_spec())
}

pub(super) fn build_nucleus_sampling(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, nucleus_sampling_spec())
}

pub(super) fn build_kv_append(
    emitter: Emitter,
    source: KvAppendKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != KvAppendKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "KV append kernel IR version is not 1",
        ));
    }
    build(emitter, kv_append_spec())
}

pub(super) fn build_attention_decode(
    emitter: Emitter,
    source: AttentionDecodeKernelIr,
) -> Result<NativeModule, EmitterError> {
    if source != AttentionDecodeKernelIr::V1 {
        return Err(EmitterError::UnsupportedOperands(
            "attention decode kernel IR version is not 1",
        ));
    }
    build(emitter, attention_decode_spec())
}

fn build(emitter: Emitter, spec: ModuleSpec) -> Result<NativeModule, EmitterError> {
    let mut image = vec![0; IMAGE_BYTES];
    write_elf_header(&mut image);
    write_program_header(&mut image);

    let mut code = Vec::with_capacity(CODE_BYTES);
    for instruction in spec.program.iter().copied() {
        emitter.encode(instruction, &mut code)?;
    }
    let descriptor = kernel_descriptor(
        spec.kernarg_bytes,
        0,
        spec.compute_pgm_rsrc1,
        code.len(),
        spec.wavefront_size32(),
    );
    image[DESCRIPTOR_OFFSET..DESCRIPTOR_OFFSET + 64].copy_from_slice(&descriptor.to_bytes());

    if code.len() > CODE_BYTES {
        return Err(EmitterError::ProgramTooLong {
            bytes: code.len(),
            most: CODE_BYTES,
        });
    }
    if code.len() % 4 != 0 {
        return Err(EmitterError::ArtifactInvalid);
    }
    while code.len() < CODE_BYTES {
        code.extend_from_slice(&S_CODE_END);
    }
    image[CODE_OFFSET..CODE_OFFSET + CODE_BYTES].copy_from_slice(&code);

    let relocation = proof_relocation();
    apply_relocation(&mut image, relocation)?;
    let manifest = EmitterManifest {
        schema_version: 1,
        producer: "TentaForge AMD emitter",
        producer_version: env!("CARGO_PKG_VERSION"),
        target: "gfx1201",
        instruction_set_version: spec.instruction_set_version,
        kernel_abi_version: spec.kernel_abi_version,
        source_ir_sha256: sha256(&spec.source_bytes),
        artifact_sha256: sha256(&image),
        relocations: vec![relocation],
    };
    let module = NativeModule {
        image,
        descriptor_offset: DESCRIPTOR_OFFSET as u64,
        code_offset: CODE_OFFSET as u64,
        manifest,
    };
    module.validate()?;
    Ok(module)
}

fn proof_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-proof-v1",
        kernel_abi_version: 1,
        kernarg_bytes: ProofKernelIr::STORE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: ProofKernelIr::STORE.canonical_bytes(),
        program: proof_program().to_vec(),
    }
}

fn f32_add_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-f32-add-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F32AddKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: F32AddKernelIr::V1.canonical_bytes(),
        program: f32_add_program().to_vec(),
    }
}

fn rms_sum_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-rms-q8-fused-resident-v7",
        kernel_abi_version: 1,
        kernarg_bytes: RmsSumKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: RmsSumKernelIr::V1.canonical_bytes(),
        program: rms_sum_program().to_vec(),
    }
}

fn rms_apply_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-rms-apply-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsApplyKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: RmsApplyKernelIr::V1.canonical_bytes(),
        program: rms_apply_program().to_vec(),
    }
}

fn rotary_pair_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-rotary-pair-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryPairKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: RotaryPairKernelIr::V1.canonical_bytes(),
        program: rotary_pair_program().to_vec(),
    }
}

fn gated_silu_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-gated-silu-v1",
        kernel_abi_version: 1,
        kernarg_bytes: GatedSiluKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: GatedSiluKernelIr::V1.canonical_bytes(),
        program: gated_silu_program().to_vec(),
    }
}

fn q4_gemm_wmma_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-k-gemm-wmma-i8-square-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmWmmaKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0017,
        source_bytes: Q4GemmWmmaKernelIr::V1.canonical_bytes(),
        program: q4_gemm_wmma_program().to_vec(),
    }
}

fn rms_batched_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rms-batched-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsBatchedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0007,
        source_bytes: RmsBatchedKernelIr::V1.canonical_bytes(),
        program: rms_batched_program().to_vec(),
    }
}

fn wmma_probe_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-wmma-f16-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: WmmaProbeF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: WmmaProbeF16KernelIr::V1.canonical_bytes(),
        program: wmma_probe_f16_program().to_vec(),
    }
}

fn q4_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-k-gemm-wmma-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: Q4GemmF16KernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_program().to_vec(),
    }
}

/// The Q4_K matrix product over 48 tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn q4_gemm_f16_t48_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-t48-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16T48KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: Q4GemmF16T48KernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_t48_program().to_vec(),
    }
}

/// The Q4_0 matrix product at the wide prompt tile (Gemma 4), with its own register granule.
fn q4_0_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-0-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q40GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001e,
        source_bytes: Q40GemmF16KernelIr::V1.canonical_bytes(),
        program: q4_0_gemm_f16_program().to_vec(),
    }
}

/// The Q4_0 matrix product over 48 tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn q4_0_gemm_f16_t48_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-0-gemm-f16-t48-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q40GemmF16T48KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: Q40GemmF16T48KernelIr::V1.canonical_bytes(),
        program: q4_0_gemm_f16_t48_program().to_vec(),
    }
}

/// The Q4_0 matrix product at its 128-token tile (Gemma 4), with its own register granule.
fn q4_0_gemm_f16_t128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-0-gemm-f16-t128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q40GemmF16T128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001c,
        source_bytes: Q40GemmF16T128KernelIr::V1.canonical_bytes(),
        program: q4_0_gemm_f16_t128_program().to_vec(),
    }
}

/// The `Q5_K` sibling, with its own register granule.
fn q5_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q5-k-gemm-wmma-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q5GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0016,
        source_bytes: Q5GemmF16KernelIr::V1.canonical_bytes(),
        program: q5_gemm_f16_program().to_vec(),
    }
}

/// The Q5_K matrix product over 48 tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn q5_gemm_f16_t48_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q5-gemm-f16-t48-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q5GemmF16T48KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: Q5GemmF16T48KernelIr::V1.canonical_bytes(),
        program: q5_gemm_f16_t48_program().to_vec(),
    }
}

fn q6_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-k-gemm-wmma-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0014,
        source_bytes: Q6GemmF16KernelIr::V1.canonical_bytes(),
        program: q6_gemm_f16_program().to_vec(),
    }
}

/// The Q6_K matrix product over 48 tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn q6_gemm_f16_t48_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-gemm-f16-t48-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmF16T48KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: Q6GemmF16T48KernelIr::V1.canonical_bytes(),
        program: q6_gemm_f16_t48_program().to_vec(),
    }
}

/// The two-column product. Its highest vector register is `v121`, and the granule field is
/// `ceil((highest + 1) / 8) - 1`, which is fifteen.
/// The two-column wave32 product. Its highest vector register is `v59`, and the granule field is
/// `ceil((highest + 1) / 8) - 1`, which is seven — one step above the one-column form's six.
fn q4_gemv_c2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-q4-k-gemv-subblock-wave32-c2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemvC2KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0007,
        source_bytes: Q4GemvC2KernelIr::V1.canonical_bytes(),
        program: q4_gemv_c2_program().to_vec(),
    }
}

fn q4_gemv_f16_c2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemv-f16-c2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemvF16C2KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000f,
        source_bytes: Q4GemvF16C2KernelIr::V1.canonical_bytes(),
        program: q4_gemv_f16_c2_program().to_vec(),
    }
}

fn q4_gemv_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemv-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemvF16KernelIr::V1.kernarg_bytes,
        // Eighty-eight registers since 2026-08-28: the third pipeline slot of `gemv.rs` reaches
        // `v87`. The field is `(count / 8) - 1`, so ten. Raising it lowers how many waves a SIMD
        // holds, which is why the change is a measurement and not a deduction.
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: Q4GemvF16KernelIr::V1.canonical_bytes(),
        program: q4_gemv_f16_program().to_vec(),
    }
}

fn q8_gemv_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q8-gemv-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q8GemvF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0007,
        source_bytes: Q8GemvF16KernelIr::V1.canonical_bytes(),
        program: q8_gemv_f16_program().to_vec(),
    }
}

fn half_flat_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-half-flat-v1",
        kernel_abi_version: 1,
        kernarg_bytes: HalfFlatKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: HalfFlatKernelIr::V1.canonical_bytes(),
        program: half_flat_program().to_vec(),
    }
}

fn silu_half_flat_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-silu-half-flat-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SiluHalfFlatKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0004,
        source_bytes: SiluHalfFlatKernelIr::V1.canonical_bytes(),
        program: silu_half_flat_program().to_vec(),
    }
}

/// One token's attention gate with its MXFP4 half form stored on both cards: `v67` is its highest
/// vector register.
fn sigmoid_gate_half_mx_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-sigmoid-gate-half-mx-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SigmoidGateHalfMxKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: SigmoidGateHalfMxKernelIr::V1.canonical_bytes(),
        program: sigmoid_gate_half_mx_program().to_vec(),
    }
}

/// A gated head's norm, partial rotary and FP8 append: `v59` is its highest vector register.
fn head_norm_rotary_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-head-norm-rotary-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: HeadNormRotaryFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0007,
        source_bytes: HeadNormRotaryFp8KernelIr::V1.canonical_bytes(),
        program: head_norm_rotary_fp8_program().to_vec(),
    }
}

/// The single-token gated activation with the quantization folded in: `v67` is its highest
/// vector register.
/// Flat rows converted with the quantization folded in: `v67` is its highest vector register.
fn half_flat_mx_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-half-flat-mx-v1",
        kernel_abi_version: 1,
        kernarg_bytes: HalfFlatMxKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: HalfFlatMxKernelIr::V1.canonical_bytes(),
        program: half_flat_mx_program().to_vec(),
    }
}

fn silu_half_flat_mx_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-silu-half-flat-mx-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SiluHalfFlatMxKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: SiluHalfFlatMxKernelIr::V1.canonical_bytes(),
        program: silu_half_flat_mx_program().to_vec(),
    }
}

fn prefill_half_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-prefill-half-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PrefillHalfKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: PrefillHalfKernelIr::V1.canonical_bytes(),
        program: prefill_half_program().to_vec(),
    }
}

fn rotary_batched_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rotary-batched-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryBatchedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: RotaryBatchedKernelIr::V1.canonical_bytes(),
        program: rotary_batched_program().to_vec(),
    }
}

fn kv_append_batched_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatchedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatchedKernelIr::V1.canonical_bytes(),
        program: kv_append_batched_program().to_vec(),
    }
}

fn attention_prefill_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-prefill-v2",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionPrefillKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000e,
        source_bytes: AttentionPrefillKernelIr::V1.canonical_bytes(),
        program: attention_prefill_program().to_vec(),
    }
}

/// The four-bit float unpack probe. Highest `v11`, so the granule is one.
fn int4_dot_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-int4-dot-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Int4DotProbeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: Int4DotProbeKernelIr::V1.canonical_bytes(),
        program: int4_dot_probe_program().to_vec(),
    }
}

fn kv_pack_int4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-pack-int4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvPackInt4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0006,
        source_bytes: KvPackInt4KernelIr::V1.canonical_bytes(),
        program: kv_pack_int4_program().to_vec(),
    }
}

fn kv_pack_nvfp4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-pack-nvfp4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvPackNvfp4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0004,
        source_bytes: KvPackNvfp4KernelIr::V1.canonical_bytes(),
        program: kv_pack_nvfp4_program().to_vec(),
    }
}

fn fp4_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp4-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp4ProbeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: Fp4ProbeKernelIr::V1.canonical_bytes(),
        program: fp4_probe_program().to_vec(),
    }
}

/// The eight-bit float convert probe. Highest `v8`, so the granule is one.
fn fp8_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8ProbeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: Fp8ProbeKernelIr::V1.canonical_bytes(),
        program: fp8_probe_program().to_vec(),
    }
}

fn tr_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-tr-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: TrProbeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: TrProbeKernelIr::V1.canonical_bytes(),
        program: tr_probe_program().to_vec(),
    }
}

fn attention_flash_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: AttentionFlashKernelIr::V1.canonical_bytes(),
        program: attention_flash_program().to_vec(),
    }
}

/// The wide NVFP4 matrix product, sixty-four tokens a tile. Its granule is asserted against the source by `kernel-forge --check`.
fn nvfp4_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nvfp4-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Nvfp4GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: Nvfp4GemmF16KernelIr::V1.canonical_bytes(),
        program: nvfp4_gemm_f16_program().to_vec(),
    }
}

/// The wide MXFP4 matrix product, sixty-four tokens a tile (TF-P02-095). Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: Mxfp4GemmF16KernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_program().to_vec(),
    }
}

/// The MXFP4 product over 48 tokens a workgroup of 128 rows: the wide product at three token tiles (TF-P02-101). Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_t48_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t48-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T48KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0016,
        source_bytes: Mxfp4GemmF16T48KernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t48_program().to_vec(),
    }
}

/// The MXFP4 product over a single token. Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: Mxfp4GemmF16T1KernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t1_program().to_vec(),
    }
}

/// The MXFP4 product over one tile of sixteen tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: Mxfp4GemmF16T16KernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t16_program().to_vec(),
    }
}

/// The verify pass's gate and up products with the gated activation as the epilogue (TF-P02-095
/// S18). Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_t16_glu_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t16-glu-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T16GluKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: Mxfp4GemmF16T16GluKernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t16_glu_program().to_vec(),
    }
}

/// The gate and up products of a pass of 33 to 64 tokens, each weight streamed once, with the gated
/// activation as the epilogue (TF-P02-131). Its granule is asserted against the source by
/// `kernel-forge --check`.
fn mxfp4_gemm_f16_t64_glu_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t64-glu-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T64GluKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: Mxfp4GemmF16T64GluKernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t64_glu_program().to_vec(),
    }
}

/// The exact BF16 rerank of an approximate head's candidates (TF-P02-095 S19, the lossy decode mode). Its granule is asserted against the source by `kernel-forge --check`.
fn bf16_rerank_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bf16-rerank-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Bf16RerankKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: Bf16RerankKernelIr::V1.canonical_bytes(),
        program: bf16_rerank_program().to_vec(),
    }
}

/// The rerank over a resident `Q6_K` head (TF-P02-104, DSpine over a quantized target head): highest
/// `v65`. Its granule is asserted against the source by `kernel-forge --check`.
fn q6_rerank_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-rerank-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6RerankKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: Q6RerankKernelIr::V1.canonical_bytes(),
        program: q6_rerank_program().to_vec(),
    }
}

/// The MXFP4 product of a pass of 17 to 32 tokens, 32 rows by 32 tokens a workgroup, each weight
/// streamed once for both token tiles (TF-P02-131). Its granule is asserted against the source by
/// `kernel-forge --check`.
fn mxfp4_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: Mxfp4GemmF16T32KernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t32_program().to_vec(),
    }
}

/// The prompt's gate and up products with the gated activation as the epilogue (TF-P02-095 S16).
/// Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_t256_glu_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t256-glu-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T256GluKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: Mxfp4GemmF16T256GluKernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t256_glu_program().to_vec(),
    }
}

/// The MXFP4 product of a prompt pass, its unpack shared through the group segment (TF-P02-095
/// S11). Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_t256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: Mxfp4GemmF16T256KernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t256_program().to_vec(),
    }
}

/// The MXFP4 product of a verify pass or decode batch of 33 to 64 tokens, 64 tokens a workgroup of
/// 32 rows, each weight streamed and unpacked once for all of them (TF-P02-131). Its granule is
/// asserted against the source by `kernel-forge --check`.
fn mxfp4_gemm_f16_t64_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-gemm-f16-t64-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4GemmF16T64KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: Mxfp4GemmF16T64KernelIr::V1.canonical_bytes(),
        program: mxfp4_gemm_f16_t64_program().to_vec(),
    }
}

/// The dynamic MXFP4 quantize-dequantize of half-precision activations in place (TF-P02-095). Its granule is asserted against the source by `kernel-forge --check`.
fn mx_quantize_half_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mx-quantize-half-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MxQuantizeHalfKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: MxQuantizeHalfKernelIr::V1.canonical_bytes(),
        program: mx_quantize_half_program().to_vec(),
    }
}

/// The single-token gated activation with the per-token E4M3 quantization folded in (TF-P02-104, S2-2). Its granule is asserted against the source by `kernel-forge --check`.
fn silu_half_flat_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-silu-half-flat-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SiluHalfFlatFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: SiluHalfFlatFp8KernelIr::V1.canonical_bytes(),
        program: silu_half_flat_fp8_program().to_vec(),
    }
}

/// The per-token E4M3 quantize-dequantize of half-precision activations in place (TF-P02-104). Its granule is asserted against the source by `kernel-forge --check`.
fn fp8_quantize_half_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-quantize-half-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8QuantizeHalfKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: Fp8QuantizeHalfKernelIr::V1.canonical_bytes(),
        program: fp8_quantize_half_program().to_vec(),
    }
}

/// The wide BF16 matrix product, sixty-four tokens a tile: the BF16 head (TF-P02-095). Its granule is asserted against the source by `kernel-forge --check`.
fn bf16_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bf16-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Bf16GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: Bf16GemmF16KernelIr::V1.canonical_bytes(),
        program: bf16_gemm_f16_program().to_vec(),
    }
}

/// The F16 matrix product at the wide prompt tile (Gemma 4), with its own register granule.
fn f16_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f16-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F16GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: F16GemmF16KernelIr::V1.canonical_bytes(),
        program: f16_gemm_f16_program().to_vec(),
    }
}

/// The BF16 product over a single token. Its granule is asserted against the source by `kernel-forge --check`.
fn bf16_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bf16-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Bf16GemmF16T1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000f,
        source_bytes: Bf16GemmF16T1KernelIr::V1.canonical_bytes(),
        program: bf16_gemm_f16_t1_program().to_vec(),
    }
}

/// The BF16 product over one tile of sixteen tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn bf16_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bf16-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Bf16GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: Bf16GemmF16T16KernelIr::V1.canonical_bytes(),
        program: bf16_gemm_f16_t16_program().to_vec(),
    }
}

/// The F16 matrix product at a sixteen-token tile (Gemma 4), with its own register granule.
fn f16_gemm_f16_t128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f16-gemm-f16-t128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F16GemmF16T128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001c,
        source_bytes: F16GemmF16T128KernelIr::V1.canonical_bytes(),
        program: f16_gemm_f16_t128_program().to_vec(),
    }
}

/// The F16 matrix product at a sixteen-token tile (Gemma 4), with its own register granule.
fn f16_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f16-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F16GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: F16GemmF16T16KernelIr::V1.canonical_bytes(),
        program: f16_gemm_f16_t16_program().to_vec(),
    }
}

/// The BF16 product over two tiles of sixteen tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn bf16_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bf16-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Bf16GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: Bf16GemmF16T32KernelIr::V1.canonical_bytes(),
        program: bf16_gemm_f16_t32_program().to_vec(),
    }
}

/// The F16 matrix product at a thirty-two-token tile (Gemma 4), with its own register granule.
fn f16_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f16-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F16GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: F16GemmF16T32KernelIr::V1.canonical_bytes(),
        program: f16_gemm_f16_t32_program().to_vec(),
    }
}

/// The embedding lookup over a resident BF16 table (TF-P02-095). Its granule is asserted against the source by `kernel-forge --check`.
fn embed_gather_bf16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-embed-gather-bf16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: EmbedGatherBf16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: EmbedGatherBf16KernelIr::V1.canonical_bytes(),
        program: embed_gather_bf16_program().to_vec(),
    }
}

/// The FP8 path cost probe of the S4 decision, not a product (TF-P02-095). Its granule is asserted against the source by `kernel-forge --check`.
fn mxfp4_fp8_cost_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-fp8-cost-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4Fp8CostProbeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001c,
        source_bytes: Mxfp4Fp8CostProbeKernelIr::V1.canonical_bytes(),
        program: mxfp4_fp8_cost_probe_program().to_vec(),
    }
}

/// The NVFP4 product over a single token. Its granule is asserted against the source by `kernel-forge --check`.
fn nvfp4_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nvfp4-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Nvfp4GemmF16T1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: Nvfp4GemmF16T1KernelIr::V1.canonical_bytes(),
        program: nvfp4_gemm_f16_t1_program().to_vec(),
    }
}

/// The NVFP4 product over one tile of sixteen tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn nvfp4_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nvfp4-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Nvfp4GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: Nvfp4GemmF16T16KernelIr::V1.canonical_bytes(),
        program: nvfp4_gemm_f16_t16_program().to_vec(),
    }
}

/// The NVFP4 product over two tiles of sixteen tokens. Its granule is asserted against the source by `kernel-forge --check`.
fn nvfp4_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nvfp4-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Nvfp4GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: Nvfp4GemmF16T32KernelIr::V1.canonical_bytes(),
        program: nvfp4_gemm_f16_t32_program().to_vec(),
    }
}

/// The embedding lookup over an interleaved resident `Q4_K` table (code 7). Highest `v27`, as the
/// `Q5_K` one; the granule is asserted against the source by `kernel-forge --check`.
fn embed_gather_q4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-embed-gather-q4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: EmbedGatherQ4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: EmbedGatherQ4KernelIr::V1.canonical_bytes(),
        program: embed_gather_q4_program().to_vec(),
    }
}

/// The embedding lookup over a resident `Q6_K` table (TF-P02-079). Highest `v20`, so the granule
/// is two; asserted against the source by `kernel-forge --check`.
fn embed_gather_q5_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-embed-gather-q5-v1",
        kernel_abi_version: 1,
        kernarg_bytes: EmbedGatherQ5KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: EmbedGatherQ5KernelIr::V1.canonical_bytes(),
        program: embed_gather_q5_program().to_vec(),
    }
}

fn embed_gather_q6_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-embed-gather-q6-v1",
        kernel_abi_version: 1,
        kernarg_bytes: EmbedGatherQ6KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: EmbedGatherQ6KernelIr::V1.canonical_bytes(),
        program: embed_gather_q6_program().to_vec(),
    }
}

/// The MLX affine 2-bit matrix product at the wide tile of 128 tokens (TF-P02-079). Highest `v219`,
/// so the granule is twenty-seven.
fn mlx_affine_q2_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q2-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q2.wide\0\0",
            256,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q2_gemm_f16_program().to_vec(),
    }
}

/// The MLX affine 2-bit matrix product at thirty-two tokens (TF-P02-079). Highest `v111`, so the
/// granule is thirteen.
fn mlx_affine_q2_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q2-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_000d,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q2.t32\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q2_gemm_f16_t32_program().to_vec(),
    }
}

/// The MLX affine 2-bit matrix product at sixteen tokens (TF-P02-079). Highest `v137`, so the
/// granule is seventeen.
fn mlx_affine_q2_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q2-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q2.t16\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q2_gemm_f16_t16_program().to_vec(),
    }
}

/// The MLX affine 2-bit matrix product at the single token (TF-P02-079). Highest `v136`, so the
/// granule is seventeen.
fn mlx_affine_q2_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q2-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q2.t1\0\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q2_gemm_f16_t1_program().to_vec(),
    }
}

/// The MLX affine 3-bit matrix product at the wide tile of 128 tokens (TF-P02-079). Highest `v221`,
/// so the granule is twenty-seven.
fn mlx_affine_q3_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q3-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q3.wide\0\0",
            256,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q3_gemm_f16_program().to_vec(),
    }
}

/// The MLX affine 3-bit matrix product at thirty-two tokens (TF-P02-079). Highest `v113`, so the
/// granule is fourteen.
fn mlx_affine_q3_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q3-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_000e,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q3.t32\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q3_gemm_f16_t32_program().to_vec(),
    }
}

/// The MLX affine 3-bit matrix product at sixteen tokens (TF-P02-079). Highest `v141`, so the
/// granule is seventeen.
fn mlx_affine_q3_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q3-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q3.t16\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q3_gemm_f16_t16_program().to_vec(),
    }
}

/// The MLX affine 3-bit matrix product at the single token (TF-P02-079). Highest `v140`, so the
/// granule is seventeen.
fn mlx_affine_q3_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q3-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q3.t1\0\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q3_gemm_f16_t1_program().to_vec(),
    }
}

/// The MLX affine 4-bit matrix product at the wide tile of 128 tokens (TF-P02-079). Highest `v223`,
/// so the granule is twenty-seven.
fn mlx_affine_q4_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q4-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q4.wide\0\0",
            256,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q4_gemm_f16_program().to_vec(),
    }
}

/// The MLX affine 4-bit matrix product at thirty-two tokens (TF-P02-079). Highest `v115`, so the
/// granule is fourteen.
fn mlx_affine_q4_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q4-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_000e,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q4.t32\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q4_gemm_f16_t32_program().to_vec(),
    }
}

/// VoxCPM2's `Q4_K` step product at sixty-four tokens (ADR-0071 amendment of 2026-12-18). Highest `v222`, so the
/// granule is twenty-seven. Its arguments reach VoxCPM2's epilogue words at 0x88 to 0xbf. Eight waves: four row
/// waves sharing the tokens' sums over each half of the steps.
fn q4k_step_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-step-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::Q4K_STEP_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.q4k.step\0\0\0\0\0",
            256,
            MlxAffineKernelIr::Q4K_STEP_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: q4k_step_gemm_f16_program().to_vec(),
    }
}

/// VoxCPM2's `Q4_K` step product at thirty-two tokens (ADR-0071 amendment of 2026-12-18). Highest `v182`, so the
/// granule is twenty-two. Its arguments reach VoxCPM2's epilogue words at 0x88 to 0xbf. Eight waves: four row
/// waves sharing the tokens' sums over each half of the steps.
fn q4k_step_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-step-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::Q4K_STEP_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0016,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.q4k.step.t32\0",
            256,
            MlxAffineKernelIr::Q4K_STEP_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: q4k_step_gemm_f16_t32_program().to_vec(),
    }
}

/// VoxCPM2's `Q4_K` step product at sixteen tokens (ADR-0071 amendment of 2026-12-18). Highest `v168`, so the
/// granule is twenty-one. Its arguments reach VoxCPM2's epilogue words at 0x88 to 0xbf. Four waves: two row
/// waves over each half of the steps.
fn q4k_step_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-step-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::Q4K_STEP_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.q4k.step.t16\0",
            128,
            MlxAffineKernelIr::Q4K_STEP_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: q4k_step_gemm_f16_t16_program().to_vec(),
    }
}

/// Muse Glimmer's per-token INT8 quantizer (ADR-0050 amendment of 2026-12-19): one workgroup a token's binary32 row,
/// its scale, its codes and its superblock sums. Highest `v103`, so the granule is 12; single-precision subnormals kept.
/// The quantizer's argument block: codes, rows, scales, sums, the width and the stride.
pub(super) const Q4K_INT8_QUANTIZE_KERNARG_BYTES: u16 = 40;
/// The eight-bit product's argument block.
pub(super) const Q4K_INT8_KERNARG_BYTES: u16 = 120;

fn q4k_int8_quantize_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-quantize-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_QUANTIZE_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_000c,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.quan", 256, 40).canonical_bytes(),
        program: q4k_int8_quantize_program().to_vec(),
    }
}

/// Muse Glimmer's per-token INT8 `Q4_K` product at 16 tokens, a wave sixteen rows loaded straight into its fragments
/// (ADR-0050 amendment of 2026-12-19). Highest `v225`, so the granule is 28; single-precision subnormals kept (the
/// fused multiply-adds are IEEE's).
fn q4k_int8_d16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-d16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_001c,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.d16\0", 64, 120).canonical_bytes(),
        program: q4k_int8_d16_program().to_vec(),
    }
}
fn q4k_int8_compact_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-compact-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_001c,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.cmp\0", 64, 120).canonical_bytes(),
        program: q4k_int8_compact_program().to_vec(),
    }
}

/// Muse Glimmer's per-token INT8 `Q4_K` product at 32 tokens (ADR-0050 amendment of 2026-12-19). Highest `v147`, so the granule is 18; single-precision subnormals kept (the fused multiply-adds are IEEE's).
fn q4k_int8_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_0012,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.t32\0", 256, 120).canonical_bytes(),
        program: q4k_int8_t32_program().to_vec(),
    }
}
fn q4k_int8_c32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-c32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_0012,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.c32\0", 256, 120).canonical_bytes(),
        program: q4k_int8_c32_program().to_vec(),
    }
}

/// Muse Glimmer's per-token INT8 `Q4_K` product at 64 tokens (ADR-0050 amendment of 2026-12-19). Highest `v199`, so the granule is 24; single-precision subnormals kept (the fused multiply-adds are IEEE's).
fn q4k_int8_t64_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-t64-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_0018,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.t64\0", 256, 120).canonical_bytes(),
        program: q4k_int8_t64_program().to_vec(),
    }
}
fn q4k_int8_c64_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-c64-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_0018,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.c64\0", 256, 120).canonical_bytes(),
        program: q4k_int8_c64_program().to_vec(),
    }
}

/// Muse Glimmer's per-token INT8 `Q4_K` product at 128 tokens (ADR-0050 amendment of 2026-12-19). Highest `v244`, so the granule is 30; single-precision subnormals kept (the fused multiply-adds are IEEE's).
fn q4k_int8_t128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-t128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_001e,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.t128", 256, 120).canonical_bytes(),
        program: q4k_int8_t128_program().to_vec(),
    }
}
fn q4k_int8_c128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4k-int8-c128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4K_INT8_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_001e,
        source_bytes: MlxAffineKernelIr::new(b"tf.q4k.int8.c128", 256, 120).canonical_bytes(),
        program: q4k_int8_c128_program().to_vec(),
    }
}

/// The MLX affine 4-bit matrix product at sixteen tokens (TF-P02-079). Highest `v145`, so the
/// granule is eighteen.
fn mlx_affine_q4_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q4-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q4.t16\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q4_gemm_f16_t16_program().to_vec(),
    }
}

/// The MLX affine 4-bit matrix product at the single token (TF-P02-079). Highest `v144`, so the
/// granule is eighteen.
fn mlx_affine_q4_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q4-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q4.t1\0\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q4_gemm_f16_t1_program().to_vec(),
    }
}
/// The MLX affine 4-bit matrix product at one token read as column zero of the sixteen-token tile (lever 2 of the MLX series). Highest `v144`, so the
/// granule is eighteen.
fn mlx_affine_q4_gemm_f16_t1c_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q4-gemm-f16-t1c-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q4.t1c\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q4_gemm_f16_t1c_program().to_vec(),
    }
}

/// The MLX affine 5-bit matrix product at the wide tile of 128 tokens (TF-P02-079). Highest `v225`,
/// so the granule is twenty-eight.
fn mlx_affine_q5_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q5-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_001c,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q5.wide\0\0",
            256,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q5_gemm_f16_program().to_vec(),
    }
}

/// The MLX affine 5-bit matrix product at thirty-two tokens (TF-P02-079). Highest `v117`, so the
/// granule is fourteen.
fn mlx_affine_q5_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q5-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_000e,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q5.t32\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q5_gemm_f16_t32_program().to_vec(),
    }
}

/// The MLX affine 5-bit matrix product at sixteen tokens (TF-P02-079). Highest `v149`, so the
/// granule is eighteen.
fn mlx_affine_q5_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q5-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q5.t16\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q5_gemm_f16_t16_program().to_vec(),
    }
}

/// The MLX affine 5-bit matrix product at the single token (TF-P02-079). Highest `v148`, so the
/// granule is eighteen.
fn mlx_affine_q5_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q5-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q5.t1\0\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q5_gemm_f16_t1_program().to_vec(),
    }
}

/// The MLX affine 6-bit matrix product at the wide tile of 128 tokens (TF-P02-079). Highest `v227`,
/// so the granule is twenty-eight.
fn mlx_affine_q6_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q6-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_001c,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q6.wide\0\0",
            256,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q6_gemm_f16_program().to_vec(),
    }
}

/// The MLX affine 6-bit matrix product at thirty-two tokens (TF-P02-079). Highest `v119`, so the
/// granule is fourteen.
fn mlx_affine_q6_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q6-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_000e,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q6.t32\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q6_gemm_f16_t32_program().to_vec(),
    }
}

/// The MLX affine 6-bit matrix product at sixteen tokens (TF-P02-079). Highest `v153`, so the
/// granule is nineteen.
fn mlx_affine_q6_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q6-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q6.t16\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q6_gemm_f16_t16_program().to_vec(),
    }
}

/// The MLX affine 6-bit matrix product at the single token (TF-P02-079). Highest `v152`, so the
/// granule is nineteen.
fn mlx_affine_q6_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q6-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q6.t1\0\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q6_gemm_f16_t1_program().to_vec(),
    }
}

/// The MLX affine 8-bit matrix product at the wide tile of 128 tokens (TF-P02-079). Highest `v231`,
/// so the granule is twenty-eight.
fn mlx_affine_q8_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q8-gemm-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_001c,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q8.wide\0\0",
            256,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q8_gemm_f16_program().to_vec(),
    }
}

/// The MLX affine 8-bit matrix product at thirty-two tokens (TF-P02-079). Highest `v123`, so the
/// granule is fifteen.
fn mlx_affine_q8_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q8-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_000f,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q8.t32\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q8_gemm_f16_t32_program().to_vec(),
    }
}

/// The MLX affine 8-bit matrix product at sixteen tokens (TF-P02-079). Highest `v161`, so the
/// granule is twenty.
fn mlx_affine_q8_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q8-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0014,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q8.t16\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q8_gemm_f16_t16_program().to_vec(),
    }
}

/// The MLX affine 8-bit matrix product at the single token (TF-P02-079). Highest `v160`, so the
/// granule is twenty.
fn mlx_affine_q8_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q8-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0014,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q8.t1\0\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q8_gemm_f16_t1_program().to_vec(),
    }
}
/// The MLX affine 8-bit matrix product at one token read as column zero of the sixteen-token tile (lever 2 of the MLX series). Highest `v160`, so the
/// granule is twenty.
fn mlx_affine_q8_gemm_f16_t1c_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q8-gemm-f16-t1c-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00c_0014,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.q8.t1c\0\0\0",
            64,
            MlxAffineKernelIr::GEMM_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_q8_gemm_f16_t1c_program().to_vec(),
    }
}

/// The embedding gather over an MLX affine resident table (TF-P02-079). Highest `v23`, so the
/// granule is two. **Single-precision
/// denormals are kept** (`FLOAT_DENORM_MODE_32 = 3`, `0x000f_0000`): its `fma(s, q, b)` is the
/// reference's value bit for bit, subnormal inputs and results included.
fn mlx_affine_gather_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-gather-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineKernelIr::GATHER_KERNARG_BYTES,
        compute_pgm_rsrc1: 0xe00f_0002,
        source_bytes: MlxAffineKernelIr::new(
            b"tf.mlx.gather\0\0\0",
            128,
            MlxAffineKernelIr::GATHER_KERNARG_BYTES,
        )
        .canonical_bytes(),
        program: mlx_affine_gather_program().to_vec(),
    }
}

/// Dense `qwen3`'s prompt attention (TF-P02-079). Highest `v143`, so the granule is seventeen.
fn attention_flash_h128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: AttentionFlashH128KernelIr::V1.canonical_bytes(),
        program: attention_flash_h128_program().to_vec(),
    }
}

/// Qwen3-Reranker 4B's prompt attention (TF-P02-079 slice 4): the sixteen-head program at
/// thirty-two heads, the same registers, so the same granule of seventeen.
fn attention_flash_h128x32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h128x32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH128x32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: AttentionFlashH128x32KernelIr::V1.canonical_bytes(),
        program: attention_flash_h128x32_program().to_vec(),
    }
}

/// One card's share of 4 key heads of [`attention_flash_h128x32_spec`]'s program (Qwen3-Reranker 4B's split cache on a
/// tensor group): the same registers, so the same granule (asserted against the source by `kernel-forge --check`).
fn attention_flash_h128x32_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h128x32-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH128x32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: super::share_identity(AttentionFlashH128x32KernelIr::V1.canonical_bytes(), 4),
        program: attention_flash_h128x32_h16_program().to_vec(),
    }
}

/// One card's share of 2 key heads of [`attention_flash_h128x32_spec`]'s program (a group of four's card).
fn attention_flash_h128x32_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h128x32-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH128x32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: super::share_identity(AttentionFlashH128x32KernelIr::V1.canonical_bytes(), 2),
        program: attention_flash_h128x32_h8_program().to_vec(),
    }
}

/// The routed engine's prompt attention (ADR-0066 amendment of 2026-11-05): the sixteen-head
/// program at one query head a key head and a cache row of 2,048, the same registers, so the same
/// granule.
fn attention_flash_mha128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-mha128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: AttentionFlashMha128KernelIr::V1.canonical_bytes(),
        program: attention_flash_mha128_program().to_vec(),
    }
}

/// The batched append over a row of 2,048 (the routed engine). Highest `v5`, so the granule is zero.
fn kv_append_batched_2048_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-2048-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatched2048KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatched2048KernelIr::V1.canonical_bytes(),
        program: kv_append_batched_2048_program().to_vec(),
    }
}

/// The routed engine's decode attention (ADR-0066 amendment of 2026-11-05): the fused share
/// program's transformation at sixteen heads over sixteen key heads with nothing folded in. Its
/// granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_mha128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-mha128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionDecodeMha128KernelIr::V1.canonical_bytes(),
        program: attention_decode_mha128_program().to_vec(),
    }
}

/// The routed engine's verify-pass attention over runs of rows, no rotary. Its granule is asserted
/// against the source by `kernel-forge --check`.
fn attention_decode_rows_mha128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-mha128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsMha128KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_mha128_program().to_vec(),
    }
}

/// One card's share of 4 key heads of [`attentionflashmha128`]'s program (OLMoE's split cache on a tensor group): the same
/// registers, so the same granule (asserted against the source by `kernel-forge --check`).
fn attention_flash_mha128_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-mha128-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: super::share_identity(AttentionFlashMha128KernelIr::V1.canonical_bytes(), 4),
        program: attention_flash_mha128_h4_program().to_vec(),
    }
}

/// One card's share of 8 key heads of [`attentionflashmha128`]'s program (OLMoE's split cache on a tensor group): the same
/// registers, so the same granule (asserted against the source by `kernel-forge --check`).
fn attention_flash_mha128_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-mha128-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: super::share_identity(AttentionFlashMha128KernelIr::V1.canonical_bytes(), 8),
        program: attention_flash_mha128_h8_program().to_vec(),
    }
}

/// One card's share of 4 key heads of [`attentiondecodemha128`]'s program (OLMoE's split cache on a tensor group): the same
/// registers, so the same granule (asserted against the source by `kernel-forge --check`).
fn attention_decode_mha128_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-mha128-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: super::share_identity(AttentionDecodeMha128KernelIr::V1.canonical_bytes(), 4),
        program: attention_decode_mha128_h4_program().to_vec(),
    }
}

/// One card's share of 8 key heads of [`attentiondecodemha128`]'s program (OLMoE's split cache on a tensor group): the same
/// registers, so the same granule (asserted against the source by `kernel-forge --check`).
fn attention_decode_mha128_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-mha128-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: super::share_identity(AttentionDecodeMha128KernelIr::V1.canonical_bytes(), 8),
        program: attention_decode_mha128_h8_program().to_vec(),
    }
}

/// One card's share of 4 key heads of [`attentiondecoderowsmha128`]'s program (OLMoE's split cache on a tensor group): the same
/// registers, so the same granule (asserted against the source by `kernel-forge --check`).
fn attention_decode_rows_mha128_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-mha128-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: super::share_identity(
            AttentionDecodeRowsMha128KernelIr::V1.canonical_bytes(),
            4,
        ),
        program: attention_decode_rows_mha128_h4_program().to_vec(),
    }
}

/// One card's share of 8 key heads of [`attentiondecoderowsmha128`]'s program (OLMoE's split cache on a tensor group): the same
/// registers, so the same granule (asserted against the source by `kernel-forge --check`).
fn attention_decode_rows_mha128_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-mha128-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsMha128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: super::share_identity(
            AttentionDecodeRowsMha128KernelIr::V1.canonical_bytes(),
            8,
        ),
        program: attention_decode_rows_mha128_h8_program().to_vec(),
    }
}

/// The column copy (OLMoE's split cache on a tensor group). Highest `v7`, so the granule is zero.
fn copy_columns_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-copy-columns-v1",
        kernel_abi_version: 1,
        kernarg_bytes: CopyColumnsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: CopyColumnsKernelIr::V1.canonical_bytes(),
        program: copy_columns_program().to_vec(),
    }
}

/// The persistent-kernel road's stage 0 probe (a diagnostic's). Highest `v7`, so the granule is zero.
/// **The persistent program** (TF-P02-140 stage 1, `kernel-forge`'s `phases`). Its granule is asserted against the source by `kernel-forge --check`.
fn phases_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phases-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASES.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0017,
        source_bytes: PhaseKernelIr::PHASES.canonical_bytes(),
        program: phases_program().to_vec(),
    }
}

/// **`Q8GemmF16T1` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_q8_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-q8-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_Q8_GEMM_F16_T1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000d,
        source_bytes: PhaseKernelIr::PHASE_Q8_GEMM_F16_T1.canonical_bytes(),
        program: phase_q8_gemm_f16_t1_program().to_vec(),
    }
}

/// **`StreamNorm` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_stream_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-stream-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_STREAM_NORM.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_000a,
        source_bytes: PhaseKernelIr::PHASE_STREAM_NORM.canonical_bytes(),
        program: phase_stream_norm_program().to_vec(),
    }
}

/// **`Bf16GemmF16T1` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_bf16_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-bf16-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_BF16_GEMM_F16_T1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000f,
        source_bytes: PhaseKernelIr::PHASE_BF16_GEMM_F16_T1.canonical_bytes(),
        program: phase_bf16_gemm_f16_t1_program().to_vec(),
    }
}

/// **`ConvCausal` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_conv_causal_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-conv-causal-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_CONV_CAUSAL.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: PhaseKernelIr::PHASE_CONV_CAUSAL.canonical_bytes(),
        program: phase_conv_causal_program().to_vec(),
    }
}

/// **`PrefetchLines` as a body** the persistent program calls beside a flag wait. Its granule is asserted against the
/// source by `kernel-forge --check`.
fn phase_prefetch_lines_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-prefetch-lines-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_PREFETCH_LINES.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: PhaseKernelIr::PHASE_PREFETCH_LINES.canonical_bytes(),
        program: phase_prefetch_lines_program().to_vec(),
    }
}

/// **`Elementwise` as a body** the persistent program calls (TF-P02-140 stage 2). Its granule is asserted against the
/// source by `kernel-forge --check`.
fn phase_elementwise_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-elementwise-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_ELEMENTWISE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: PhaseKernelIr::PHASE_ELEMENTWISE.canonical_bytes(),
        program: phase_elementwise_program().to_vec(),
    }
}

/// **The load-only prefetch** (TF-P02-140 stage 2): ten vector registers, which round to sixteen, `0xe00c_0001`.
fn prefetch_lines_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-prefetch-lines-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PrefetchLinesKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: PrefetchLinesKernelIr::V1.canonical_bytes(),
        program: prefetch_lines_program().to_vec(),
    }
}

/// **`MoeRoutePartialsE256` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_moe_route_partials_e256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-moe-route-partials-e256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_MOE_ROUTE_PARTIALS_E256.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0016,
        source_bytes: PhaseKernelIr::PHASE_MOE_ROUTE_PARTIALS_E256.canonical_bytes(),
        program: phase_moe_route_partials_e256_program().to_vec(),
    }
}

/// **`MoeRouteE256Shared` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_moe_route_e256_shared_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-moe-route-e256-shared-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_MOE_ROUTE_E256_SHARED.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0008,
        source_bytes: PhaseKernelIr::PHASE_MOE_ROUTE_E256_SHARED.canonical_bytes(),
        program: phase_moe_route_e256_shared_program().to_vec(),
    }
}

/// **`Q4GemmF16ExpertsGluT1` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_q4_gemm_f16_experts_glu_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-q4-gemm-f16-experts-glu-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_Q4_GEMM_F16_EXPERTS_GLU_T1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: PhaseKernelIr::PHASE_Q4_GEMM_F16_EXPERTS_GLU_T1.canonical_bytes(),
        program: phase_q4_gemm_f16_experts_glu_t1_program().to_vec(),
    }
}

/// **`Q4GemmF16ExpertsT1` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_q4_gemm_f16_experts_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-q4-gemm-f16-experts-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_Q4_GEMM_F16_EXPERTS_T1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: PhaseKernelIr::PHASE_Q4_GEMM_F16_EXPERTS_T1.canonical_bytes(),
        program: phase_q4_gemm_f16_experts_t1_program().to_vec(),
    }
}

/// **`ExchangeFlags` as a body [`Self. Its granule is asserted against the source by `kernel-forge --check`.
fn phase_exchange_flags_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-phase-exchange-flags-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PhaseKernelIr::PHASE_EXCHANGE_FLAGS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: PhaseKernelIr::PHASE_EXCHANGE_FLAGS.canonical_bytes(),
        program: phase_exchange_flags_program().to_vec(),
    }
}

fn sync_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-sync-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SyncProbeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: SyncProbeKernelIr::V1.canonical_bytes(),
        program: sync_probe_program().to_vec(),
    }
}

/// VoxCPM2's element operations (ADR-0071). Highest `v79`: ten granules; `f32` denormals kept, as the host's
/// reference keeps them.
fn vox_ops_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-vox-ops-v1",
        kernel_abi_version: 1,
        kernarg_bytes: VoxOpsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0009,
        source_bytes: VoxOpsKernelIr::V1.canonical_bytes(),
        program: vox_ops_program().to_vec(),
    }
}

/// VoxCPM2's causal attention over every seat's record of a round: the all-seats body at sixteen heads of 128 over
/// two key heads, one split, a tile a record; the routed engine's register file (highest `v143`).
fn attention_flash_vox_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-vox-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_vox_seats_program().to_vec(),
    }
}

/// The same with no causal mask: VoxCPM2's local encoder and DiT over a patch's segment.
fn attention_flash_vox_bidirectional_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-vox-bidirectional-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_vox_bidirectional_seats_program().to_vec(),
    }
}

/// The tensor group's in-kernel handoff (`tenta_tensor_parallel::flags`). Highest `v5`, so the granule is zero.
fn exchange_flags_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-exchange-flags-v1",
        kernel_abi_version: 1,
        kernarg_bytes: ExchangeFlagsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: ExchangeFlagsKernelIr::V1.canonical_bytes(),
        program: exchange_flags_program().to_vec(),
    }
}

/// The routed feed-forward's router, top-eight selection and weights, one workgroup a row (ADR-0066). Its granule is asserted against the source by `kernel-forge --check`.
fn moe_route_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-route-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeRouteKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0008,
        source_bytes: MoeRouteKernelIr::V1.canonical_bytes(),
        program: moe_route_program().to_vec(),
    }
}
/// The qwen4exp router (ADR-0068): 256 experts' logits, the top eight renormalised and the shared expert's gate logit beside them, one workgroup a row.
fn moe_route_e256_shared_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-route-e256-shared-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeRouteE256SharedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0008,
        source_bytes: MoeRouteE256SharedKernelIr::V1.canonical_bytes(),
        program: moe_route_e256_shared_program().to_vec(),
    }
}
/// Closed gfx1201 wave32 program of the qwen4exp router's partials (ADR-0068): one workgroup eight rows and a pass of thirty-two experts, each lane's sixteen interleaved terms of ADR-0066's product a row stored for the router to fold.
fn moe_route_partials_e256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-route-partials-e256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeRoutePartialsE256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0016,
        source_bytes: MoeRoutePartialsE256KernelIr::V1.canonical_bytes(),
        program: moe_route_partials_e256_program().to_vec(),
    }
}
/// Closed gfx1201 wave32 program of the qwen4exp router's partials for a pass of 128 rows or more (ADR-0068; a prompt's or a decode step's): one workgroup eight rows and every scored row, each lane four experts' four partials of every row, the decode program's partials bit for bit. Its granule is asserted against the source by `kernel-forge --check`.
fn moe_route_partials_e256_rows_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-route-partials-e256-rows-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeRoutePartialsE256RowsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0016,
        source_bytes: MoeRoutePartialsE256RowsKernelIr::V1.canonical_bytes(),
        program: moe_route_partials_e256_rows_program().to_vec(),
    }
}

/// The counting sort of a pass's (row, slot) pairs by expert into sixteen-row tiles (ADR-0066). Its granule is asserted against the source by `kernel-forge --check`.
fn moe_group_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-group-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeGroupKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0004,
        source_bytes: MoeGroupKernelIr::V1.canonical_bytes(),
        program: moe_group_program().to_vec(),
    }
}
/// The qwen4exp counting sort of a pass's pairs over 256 experts (ADR-0068), one lane an expert.
fn moe_group_e256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-group-e256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeGroupE256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0004,
        source_bytes: MoeGroupE256KernelIr::V1.canonical_bytes(),
        program: moe_group_e256_program().to_vec(),
    }
}
/// The qwen4exp sparse attention's block selection (ADR-0068): each row's top 512 blocks as a bit mask.
fn qsa_index_select_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-qsa-index-select-v1",
        kernel_abi_version: 1,
        kernarg_bytes: QsaIndexSelectKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: QsaIndexSelectKernelIr::V1.canonical_bytes(),
        program: qsa_index_select_program().to_vec(),
    }
}
/// The qwen4exp sparse attention's block scores (ADR-0068): a tile of a seat's rows against 256 block keys.
fn qsa_index_scores_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-qsa-index-scores-v1",
        kernel_abi_version: 1,
        kernarg_bytes: QsaIndexScoresKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0017,
        source_bytes: QsaIndexScoresKernelIr::V1.canonical_bytes(),
        program: qsa_index_scores_program().to_vec(),
    }
}
/// The qwen4exp sparse attention's indexer prep (ADR-0068): turned index queries, closing blocks' keys into the pool's index layer, the open block's ring.
fn qsa_index_prep_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-qsa-index-prep-v1",
        kernel_abi_version: 1,
        kernarg_bytes: QsaIndexPrepKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0006,
        source_bytes: QsaIndexPrepKernelIr::V1.canonical_bytes(),
        program: qsa_index_prep_program().to_vec(),
    }
}

/// `PrefillHalf` over the rows a pass's expert tiles name (ADR-0066). Its granule is asserted against the source by `kernel-forge --check`.
fn moe_gather_half_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-gather-half-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeGatherHalfKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: MoeGatherHalfKernelIr::V1.canonical_bytes(),
        program: moe_gather_half_program().to_vec(),
    }
}

/// The routed experts' `Q4_K` product: the sixteen-token tile over a pass's expert-sorted tiles (ADR-0066). Its granule is asserted against the source by `kernel-forge --check`.
fn q4_gemm_f16_experts_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-experts-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16ExpertsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: Q4GemmF16ExpertsKernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_experts_program().to_vec(),
    }
}
/// The routed experts' Q4_K down product at one row over each tile's own half row (the decode fusion series).
fn q4_gemm_f16_experts_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-experts-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16ExpertsT1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: Q4GemmF16ExpertsT1KernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_experts_t1_program().to_vec(),
    }
}
/// The routed experts' Q4_K gate and up products at the sixteen-token tile fused with their activation (a gathered
/// routed block, a prompt's or a decode step's). Its granule is asserted against the source by `kernel-forge --check`.
fn q4_gemm_f16_experts_glu_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-experts-glu-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16ExpertsGluKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: Q4GemmF16ExpertsGluKernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_experts_glu_program().to_vec(),
    }
}
/// The routed experts' Q4_K gate and up products at one row fused with their activation (the decode fusion series).
fn q4_gemm_f16_experts_glu_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-experts-glu-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16ExpertsGluT1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: Q4GemmF16ExpertsGluT1KernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_experts_glu_t1_program().to_vec(),
    }
}

/// The routed experts' `Q6_K` product: the sixteen-token tile over a pass's expert-sorted tiles (ADR-0066). Its granule is asserted against the source by `kernel-forge --check`.
fn q6_gemm_f16_experts_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-gemm-f16-experts-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmF16ExpertsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000c,
        source_bytes: Q6GemmF16ExpertsKernelIr::V1.canonical_bytes(),
        program: q6_gemm_f16_experts_program().to_vec(),
    }
}

/// The weighted combine of a row's expert outputs in ascending expert order, into its residual (ADR-0066). Its granule is asserted against the source by `kernel-forge --check`.
fn moe_combine_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-moe-combine-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MoeCombineKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0002,
        source_bytes: MoeCombineKernelIr::V1.canonical_bytes(),
        program: moe_combine_program().to_vec(),
    }
}

/// The embedding lookup over a resident Q8_0 table. Its granule is asserted against the source by `kernel-forge --check`.
fn embed_gather_q8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-embed-gather-q8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: EmbedGatherQ8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: EmbedGatherQ8KernelIr::V1.canonical_bytes(),
        program: embed_gather_q8_program().to_vec(),
    }
}

fn embed_gather_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-embed-gather-v1",
        kernel_abi_version: 1,
        kernarg_bytes: EmbedGatherKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: EmbedGatherKernelIr::V1.canonical_bytes(),
        program: embed_gather_program().to_vec(),
    }
}

/// The half-precision rows program's hundred and sixty registers: a bank of the FP8 cache is nine
/// of its sixteen, and what does not move of a scale's address sits above the rows.
fn attention_decode_rows_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsFp8KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_fp8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 4 heads of 128 over 1 key heads.
fn attention_decode_rows_fp8_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-fp8-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsFp8H4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsFp8H4KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_fp8_h4_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 8 heads of 128 over 2 key heads.
fn attention_decode_rows_fp8_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-fp8-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsFp8H8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsFp8H8KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_fp8_h8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 12 heads of 128 over 3 key heads.
fn attention_decode_rows_fp8_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-fp8-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsFp8H12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsFp8H12KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_fp8_h12_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 16 heads of 128 over 4 key heads.
fn attention_decode_rows_fp8_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-fp8-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsFp8H16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsFp8H16KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_fp8_h16_program().to_vec(),
    }
}

/// **A hundred and sixty registers**: three rows of thirty-eight — a query, an accumulator, a
/// running maximum and total and four temporaries each — above two banks of keys and values.
fn attention_decode_rows_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsKernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_program().to_vec(),
    }
}

/// **A hundred and fifty-two registers**: four rows of twenty-four — a query, an accumulator, the
/// running maximum and total and five temporaries — above six positions of keys and values.
fn attention_wide_rows_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-wide-rows-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionWideRowsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: AttentionWideRowsKernelIr::V1.canonical_bytes(),
        program: attention_wide_rows_program().to_vec(),
    }
}

/// Eighty-eight registers, eight under the half-precision program's: a turn of the FP8 cache ends
/// at its bank's twelfth register, and the append's scratch sits in the banks before the loop
/// starts.
fn attention_decode_fused_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionDecodeFusedFp8KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_fp8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 4 heads of 128 over 1 key heads.
fn attention_decode_fused_fp8_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-fp8-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedFp8H4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionDecodeFusedFp8H4KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_fp8_h4_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 8 heads of 128 over 2 key heads.
fn attention_decode_fused_fp8_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-fp8-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedFp8H8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionDecodeFusedFp8H8KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_fp8_h8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 12 heads of 128 over 3 key heads.
fn attention_decode_fused_fp8_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-fp8-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedFp8H12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionDecodeFusedFp8H12KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_fp8_h12_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 16 heads of 128 over 4 key heads.
fn attention_decode_fused_fp8_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-fp8-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedFp8H16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionDecodeFusedFp8H16KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_fp8_h16_program().to_vec(),
    }
}

fn attention_decode_fused_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedKernelIr::V1.kernarg_bytes,
        // Ninety-six registers. A lane now carries sixteen elements of the head rather than four —
        // its query, its accumulator and two turns of key and value words — which is what buys the
        // reduction and the softmax bookkeeping being paid once per four positions instead of once
        // per position. The banks still sit where the folded rotary and cache append left off, so
        // they cost nothing beyond the fold's own state.
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionDecodeFusedKernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_program().to_vec(),
    }
}

/// The four-bit key variant's twenty-six registers: the scales and the widening pair sit where that
/// variant keeps its nibble constants.
fn attention_flash_fp8_keys_fp8_values_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8k-fp8v-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8KeysFp8ValuesKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: AttentionFlashFp8KeysFp8ValuesKernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_keys_fp8_values_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 4 heads of 128 over 1 key heads.
fn attention_flash_fp8_keys_fp8_values_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8k-fp8v-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8KeysFp8ValuesH4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: AttentionFlashFp8KeysFp8ValuesH4KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_keys_fp8_values_h4_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 8 heads of 128 over 2 key heads.
fn attention_flash_fp8_keys_fp8_values_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8k-fp8v-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8KeysFp8ValuesH8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: AttentionFlashFp8KeysFp8ValuesH8KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_keys_fp8_values_h8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 12 heads of 128 over 3 key heads.
fn attention_flash_fp8_keys_fp8_values_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8k-fp8v-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8KeysFp8ValuesH12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: AttentionFlashFp8KeysFp8ValuesH12KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_keys_fp8_values_h12_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 16 heads of 128 over 4 key heads.
fn attention_flash_fp8_keys_fp8_values_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8k-fp8v-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8KeysFp8ValuesH16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: AttentionFlashFp8KeysFp8ValuesH16KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_keys_fp8_values_h16_program().to_vec(),
    }
}

/// **Eighty registers.** A turn holds two dwords of nibbles, one scale and eight dwords of values
/// where the half-precision variant held sixteen dwords, which is five registers a turn back — and
/// the query is four dwords of eight-bit codes rather than sixteen of single precision. Ninety-six
/// down to eighty, at the same wave count.
/// Twenty-four registers: the seven midpoints of the grid and the three the code is chosen with,
/// above what the half-precision append already carried.
/// Twenty-three registers: the accumulator, both operands and the two addresses.
/// Two hundred and four registers, where the half-precision variant takes two hundred: the widening
/// carries two block scales and three constants, and the eight dwords of nibbles it starts from sit
/// at the bottom of the operand bank rather than in registers of their own.
/// The same twenty-six registers the four-bit-key variant takes: the value bank holds sixteen raw
/// dwords and sixteen split ones where it held thirty-two of halves.
fn attention_flash_int4_keys_fp8_values_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-int4k-fp8v-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashInt4KeysFp8ValuesKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: AttentionFlashInt4KeysFp8ValuesKernelIr::V1.canonical_bytes(),
        program: attention_flash_int4_keys_fp8_values_program().to_vec(),
    }
}

fn attention_flash_int4_keys_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-int4-keys-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashInt4KeysKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: AttentionFlashInt4KeysKernelIr::V1.canonical_bytes(),
        program: attention_flash_int4_keys_program().to_vec(),
    }
}

/// Eleven registers, so the granule is one.
/// Seventy-six registers, where the half-precision-value variant takes eighty: a turn's value row is
/// four dwords rather than eight.
fn attention_decode_int4_keys_fp8_values_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-int4k-fp8v-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeInt4KeysFp8ValuesKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0009,
        source_bytes: AttentionDecodeInt4KeysFp8ValuesKernelIr::V1.canonical_bytes(),
        program: attention_decode_int4_keys_fp8_values_program().to_vec(),
    }
}

fn fp8_decode_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-decode-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8DecodeProbeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: Fp8DecodeProbeKernelIr::V1.canonical_bytes(),
        program: fp8_decode_probe_program().to_vec(),
    }
}

fn wmma_probe_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-wmma-probe-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: WmmaProbeFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: WmmaProbeFp8KernelIr::V1.canonical_bytes(),
        program: wmma_probe_fp8_program().to_vec(),
    }
}

fn wmma_probe_iu4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-wmma-probe-iu4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: WmmaProbeIu4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: WmmaProbeIu4KernelIr::V1.canonical_bytes(),
        program: wmma_probe_iu4_program().to_vec(),
    }
}

fn kv_append_batched_int4_keys_fp8_values_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-int4k-fp8v-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatchedInt4KeysFp8ValuesKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: KvAppendBatchedInt4KeysFp8ValuesKernelIr::V1.canonical_bytes(),
        program: kv_append_batched_int4_keys_fp8_values_program().to_vec(),
    }
}

fn kv_append_batched_int4_keys_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-int4-keys-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatchedInt4KeysKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: KvAppendBatchedInt4KeysKernelIr::V1.canonical_bytes(),
        program: kv_append_batched_int4_keys_program().to_vec(),
    }
}

fn attention_decode_int4_keys_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-int4k-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeInt4KeysKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0009,
        source_bytes: AttentionDecodeInt4KeysKernelIr::V1.canonical_bytes(),
        program: attention_decode_int4_keys_program().to_vec(),
    }
}

/// Highest `v21`, so the granule is two.
fn rotary_pairs_table_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rotary-pairs-table-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryPairsTableKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: RotaryPairsTableKernelIr::V1.canonical_bytes(),
        program: rotary_pairs_table_program().to_vec(),
    }
}

/// Highest `v4`, so the granule is zero.
fn row_mean_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-row-mean-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RowMeanKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: RowMeanKernelIr::V1.canonical_bytes(),
        program: row_mean_program().to_vec(),
    }
}

/// Highest `v5`, so the granule is zero.
fn kv_append_batched_512_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-512-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatched512KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatched512KernelIr::V1.canonical_bytes(),
        program: kv_append_batched_512_program().to_vec(),
    }
}
/// The batched cache append of a row of 512 into the qwen4exp sparse attention's cache (ADR-0068 §9): key blocks of seventeen rows.
fn kv_append_batched_512_indexed_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-512-indexed-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatched512IndexedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatched512IndexedKernelIr::V1.canonical_bytes(),
        program: kv_append_batched_512_indexed_program().to_vec(),
    }
}
/// The batched cache append of a row of 256 (one key head of a tensor group's card, ADR-0049 amendment of 2026-12-11) into the qwen4exp sparse attention's cache (ADR-0068 §9): key blocks of sixteen rows then two of block keys.
fn kv_append_batched_256_indexed_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-256-indexed-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatched256IndexedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatched256IndexedKernelIr::V1.canonical_bytes(),
        program: kv_append_batched_256_indexed_program().to_vec(),
    }
}
/// The batched append over a row of 256 (ADR-0049 S24-7). Highest `v5`, so the granule is zero.
fn kv_append_batched_256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatched256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatched256KernelIr::V1.canonical_bytes(),
        program: kv_append_batched_256_program().to_vec(),
    }
}

/// Highest `v95`, so the granule is eleven.
/// The DFlash drafter's block attention (TF-P02-021). Its granule is asserted against the source
/// by `kernel-forge --check`.
fn attention_flash_dflash_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-dflash-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDflashKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDflashKernelIr::V1.canonical_bytes(),
        program: attention_flash_dflash_program().to_vec(),
    }
}

/// The DFlash drafter's convolution (TF-P02-021).
/// The candidate selector's top sixteen (TF-P02-095): the argmax's forty-eight registers and the
/// previous round's answer in `v50`/`v51`, so fifty-six.
fn f32_top16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f32-top16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F32Top16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0006,
        source_bytes: F32Top16KernelIr::V1.canonical_bytes(),
        program: f32_top16_program().to_vec(),
    }
}

/// The DSpine drafter's block attention (TF-P02-104 S3): `AttentionFlashDflash`'s register file, the
/// same granule. Asserted against the source by `kernel-forge --check`.
fn attention_flash_dspine_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-dspine-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::V1.canonical_bytes(),
        program: attention_flash_dspine_program().to_vec(),
    }
}

/// The DSpine drafter's block attention over every seat (TF-P02-104 S4): the one-seat program's
/// register file behind its prologue.
fn attention_flash_dspine_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-dspine-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_dspine_seats_program().to_vec(),
    }
}

/// [`attention_flash_dspine_seats_spec`] at one rank's sixteen heads of a tensor pair (TF-P02-104 S4):
/// the same register file.
fn attention_flash_dspine_seats_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-dspine-seats-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_dspine_seats_h16_program().to_vec(),
    }
}

/// Gemma 4 31B's DFlash drafter's sliding block attention over every seat of a draft: the DSpine seats
/// program's body at sixty-four heads over eight key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash_sliding_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash-sliding-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash_sliding_seats_program().to_vec(),
    }
}

/// Gemma 4 31B's DFlash drafter's full block attention over every seat of a draft: the DSpine seats
/// program's body at sixty-four heads over eight key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash_full_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash-full-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash_full_seats_program().to_vec(),
    }
}

/// A pair rank's share of Gemma 4 31B's DFlash drafter's sliding block attention: the whole drafter's program at
/// thirty-two heads over four key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash_rank_sliding_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash-rank-sliding-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash_rank_sliding_seats_program().to_vec(),
    }
}

/// A pair rank's share of Gemma 4 31B's DFlash drafter's full block attention: the whole drafter's program at
/// thirty-two heads over four key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash_rank_full_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash-rank-full-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash_rank_full_seats_program().to_vec(),
    }
}
/// Gemma 4 12B's DFlash drafter: its sliding block attention, causal within 2,047 positions behind the query, the 31B drafter's program at
/// thirty-two heads of 128 over eight key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash12b_sliding_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash12b-sliding-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash12b_sliding_seats_program().to_vec(),
    }
}
/// Gemma 4 12B's DFlash drafter: its full block attention, no mask, the 31B drafter's program at
/// thirty-two heads of 128 over eight key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash12b_full_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash12b-full-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash12b_full_seats_program().to_vec(),
    }
}
/// A pair rank's share of Gemma 4 12B's DFlash drafter: its sliding block attention, causal within 2,047 positions behind the query, the 31B drafter's program at
/// sixteen heads of 128 over four key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash12b_rank_sliding_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash12b-rank-sliding-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash12b_rank_sliding_seats_program().to_vec(),
    }
}
/// A pair rank's share of Gemma 4 12B's DFlash drafter: its full block attention, no mask, the 31B drafter's program at
/// sixteen heads of 128 over four key heads, the same register file and seat records.
fn attention_flash_gemma4_dflash12b_rank_full_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma4-dflash12b-rank-full-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_gemma4_dflash12b_rank_full_seats_program().to_vec(),
    }
}

/// Muse Glimmer's DFlash 2 drafter's block attention, no causal mask within 2,047 positions of the query either way, Gemma 4
/// 12B's drafter program at thirty-two heads of 128 over eight key heads without its causal bound, the same register file
/// and seat records.
fn attention_flash_muse_dflash_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-muse-dflash-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_muse_dflash_seats_program().to_vec(),
    }
}

/// A pair rank's share of Muse Glimmer's DFlash 2 drafter's block attention: sixteen heads of 128 over four key heads, the
/// same register file and seat records.
fn attention_flash_muse_dflash_rank_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-muse-dflash-rank-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_muse_dflash_rank_seats_program().to_vec(),
    }
}

/// Qwen4-35B-A3B's DFlash 2 drafter's sliding block attention over every seat of a draft: the DSpine seats
/// program's body at sixteen heads over two key heads, the same register file and seat records.
fn attention_flash_qwen4_dflash_sliding_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-qwen4-dflash-sliding-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_qwen4_dflash_sliding_seats_program().to_vec(),
    }
}

/// One pair rank's share of the same: eight heads over one key head, the same register file and seat records.
fn attention_flash_qwen4_dflash_rank_sliding_seats_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-qwen4-dflash-rank-sliding-seats-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_qwen4_dflash_rank_sliding_seats_program().to_vec(),
    }
}

/// The same at one rank's eight heads of a group of four.
fn attention_flash_dspine_seats_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-dspine-seats-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashDspineKernelIr::SEATS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001a,
        source_bytes: AttentionFlashDspineKernelIr::SEATS.canonical_bytes(),
        program: attention_flash_dspine_seats_h8_program().to_vec(),
    }
}

/// The DSpine bridge's normalization (TF-P02-104 S3): highest `v11`, granule one.
fn dspine_row_scale_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-dspine-row-scale-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DspineBridgeKernelIr::ROW_SCALE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: DspineBridgeKernelIr::ROW_SCALE.canonical_bytes(),
        program: dspine_row_scale_program().to_vec(),
    }
}

/// The DSpine bridge's message (TF-P02-104 S3): highest `v11`, granule one.
fn dspine_message_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-dspine-message-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DspineBridgeKernelIr::MESSAGE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: DspineBridgeKernelIr::MESSAGE.canonical_bytes(),
        program: dspine_message_program().to_vec(),
    }
}

/// The DSpine bridge's write (TF-P02-104 S3): highest `v11`, granule one.
fn dspine_finish_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-dspine-finish-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DspineBridgeKernelIr::FINISH.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: DspineBridgeKernelIr::FINISH.canonical_bytes(),
        program: dspine_finish_program().to_vec(),
    }
}

/// The DSpine split drafter's exchange sum (TF-P02-104 S4): highest `v13`, granule one.
fn dspine_rank_sum_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-dspine-rank-sum-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DspineBridgeKernelIr::RANK_SUM.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: DspineBridgeKernelIr::RANK_SUM.canonical_bytes(),
        program: dspine_rank_sum_program().to_vec(),
    }
}

/// The DSpine head's candidate resolve (TF-P02-104 S4): highest `v5`, granule zero.
fn dspine_resolve_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-dspine-resolve-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DspineBridgeKernelIr::RESOLVE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: DspineBridgeKernelIr::RESOLVE.canonical_bytes(),
        program: dspine_resolve_program().to_vec(),
    }
}

fn dflash_conv_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-dflash-conv-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DflashConvKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: DflashConvKernelIr::V1.canonical_bytes(),
        program: dflash_conv_program().to_vec(),
    }
}

fn attention_flash_h64x32_bidirectional_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h64x32-bidirectional-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH64x32BidirectionalKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionFlashH64x32BidirectionalKernelIr::V1.canonical_bytes(),
        program: attention_flash_h64x32_bidirectional_program().to_vec(),
    }
}

/// Highest `v44`, so the granule is five.
fn head_norm_rotary_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-head-norm-rotary-v1",
        kernel_abi_version: 1,
        kernarg_bytes: HeadNormRotaryKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: HeadNormRotaryKernelIr::V1.canonical_bytes(),
        program: head_norm_rotary_program().to_vec(),
    }
}

/// `head_norm_rotary_spec`'s program with each row's position from a table: highest `v44`, granule
/// five.
fn head_norm_rotary_rows_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-head-norm-rotary-rows-v1",
        kernel_abi_version: 1,
        kernarg_bytes: HeadNormRotaryKernelIr::ROWS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: HeadNormRotaryKernelIr::ROWS.canonical_bytes(),
        program: head_norm_rotary_rows_program().to_vec(),
    }
}

fn silu_half_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-silu-half-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SiluHalfKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: SiluHalfKernelIr::V1.canonical_bytes(),
        program: silu_half_program().to_vec(),
    }
}

fn q8_gemm_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q8-0-gemm-wmma-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q8GemmF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0019,
        source_bytes: Q8GemmF16KernelIr::V1.canonical_bytes(),
        program: q8_gemm_f16_program().to_vec(),
    }
}

fn rms_rows_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rms-rows-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsRowsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0004,
        source_bytes: RmsRowsKernelIr::V1.canonical_bytes(),
        program: rms_rows_program().to_vec(),
    }
}
/// The rows RMS normalization whose gate is the logistic alone (Qwen4-35B-A3B's recurrence output gate).
fn rms_rows_sigmoid_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rms-rows-sigmoid-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsRowsSigmoidKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0004,
        source_bytes: RmsRowsSigmoidKernelIr::V1.canonical_bytes(),
        program: rms_rows_sigmoid_program().to_vec(),
    }
}

fn rms_row_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rms-row-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsRowKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: RmsRowKernelIr::V1.canonical_bytes(),
        program: rms_row_program().to_vec(),
    }
}
/// The one-row RMS normalization whose gate is the logistic alone (Qwen4-35B-A3B's recurrence output gate).
fn rms_row_sigmoid_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rms-row-sigmoid-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsRowSigmoidKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: RmsRowSigmoidKernelIr::V1.canonical_bytes(),
        program: rms_row_sigmoid_program().to_vec(),
    }
}

fn rms_row_wide_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rms-row-wide-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsRowKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: RmsRowKernelIr::V1.canonical_bytes(),
        program: rms_row_wide_program().to_vec(),
    }
}

fn l2_row_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-l2-row-v1",
        kernel_abi_version: 1,
        kernarg_bytes: L2RowKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0004,
        source_bytes: L2RowKernelIr::V1.canonical_bytes(),
        program: l2_row_program().to_vec(),
    }
}

/// **A chained greedy step's prologue** (ABI 44 group 41): its highest vector register is `v7`,
/// granule zero.
fn mask_words_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f32-mask-words-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MaskWordsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: MaskWordsKernelIr::V1.canonical_bytes(),
        program: mask_words_program().to_vec(),
    }
}

fn chain_ids_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-chain-ids-v1",
        kernel_abi_version: 1,
        kernarg_bytes: ChainIdsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: ChainIdsKernelIr::V1.canonical_bytes(),
        program: chain_ids_program().to_vec(),
    }
}

/// The flat copy.
///
/// `compute_pgm_rsrc1` is `0xe00c_0001`: at two slots the program's highest vector register is
/// `v13`, which rounds to sixteen, and
/// granule this field carries is `(count / 8) - 1`. Declaring fewer would let a wave read a
/// register another wave owns; declaring more costs occupancy for nothing, and occupancy is exactly
/// what a copy lives on.
fn copy_flat_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-copy-flat-v1",
        kernel_abi_version: 1,
        kernarg_bytes: CopyFlatKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: CopyFlatKernelIr::V1.canonical_bytes(),
        program: copy_flat_program().to_vec(),
    }
}

/// **The list copy** (ADR-0049 S24-9): the flat copy's body behind a scalar walk to its range, the
/// same sixteen vector registers, so the same `0xe00c_0001`.
fn copy_list_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-copy-list-v1",
        kernel_abi_version: 1,
        kernarg_bytes: CopyListKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: CopyListKernelIr::V1.canonical_bytes(),
        program: copy_list_program().to_vec(),
    }
}

/// **The tensor-graph programs** (TF-P02-080 S6). `0xe00f_00NN`: like the MLX gather, every one
/// keeps single-precision denormals (`FLOAT_DENORM_MODE_32 = 3`, bits 16–17), so the S3 `exact`
/// rows hold for subnormal operands (decision S6-8, control C34); the low six bits are each
/// program's register granule, which `kernel-forge --check` holds to its source.
fn graph_spec(program: GraphKernel, version: &'static str) -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: version,
        kernel_abi_version: 1,
        kernarg_bytes: program.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0000,
        source_bytes: program.source_ir(),
        program: Vec::new(),
    }
}

/// The pointwise Conv, a wave product (TF-P02-104): VGPRs up to `v253` (sixteen accumulators and two
/// sets of products from `v66`, four sets of input values from `v192`), thirty-two granules of eight;
/// no local memory.
fn graph_conv_pointwise_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: graph_conv_pointwise_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvPointwise,
            "gfx1201-graph-conv-pointwise-v1",
        )
    }
}

/// The narrow pointwise wave: the wide wave's register banks, so its granules.
fn graph_conv_pointwise_narrow_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: graph_conv_pointwise_narrow_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvPointwiseNarrow,
            "gfx1201-graph-conv-pointwise-narrow-v1",
        )
    }
}

fn graph_conv_depthwise3_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: graph_conv_depthwise3_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvDepthwise3,
            "gfx1201-graph-conv-depthwise3-v1",
        )
    }
}

fn graph_conv_direct_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: graph_conv_direct_program().to_vec(),
        ..graph_spec(GraphKernel::ConvDirect, "gfx1201-graph-conv-direct-v1")
    }
}

fn graph_maxpool_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: graph_maxpool_program().to_vec(),
        ..graph_spec(GraphKernel::MaxPool, "gfx1201-graph-maxpool-v1")
    }
}

fn graph_resize_nearest_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: graph_resize_nearest_program().to_vec(),
        ..graph_spec(
            GraphKernel::ResizeNearest,
            "gfx1201-graph-resize-nearest-v1",
        )
    }
}

/// The linear Resize (profile version 8): VGPRs up to `v17`, three granules of eight.
fn graph_resize_linear_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: graph_resize_linear_program().to_vec(),
        ..graph_spec(GraphKernel::ResizeLinear, "gfx1201-graph-resize-linear-v1")
    }
}

fn graph_add_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: graph_add_program().to_vec(),
        ..graph_spec(GraphKernel::Add, "gfx1201-graph-add-v1")
    }
}

fn graph_unary_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: graph_unary_program().to_vec(),
        ..graph_spec(GraphKernel::Unary, "gfx1201-graph-unary-v1")
    }
}

/// **The Whisper programs** (TF-P02-129): `0xe00f_00NN` like the graph programs, single- and
/// half-precision denormals kept; the low six bits are each program's register granule, which
/// `kernel-forge --check` holds to its source.
fn whisper_spec(kernel: WhisperKernel, version: &'static str) -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: version,
        kernel_abi_version: 1,
        kernarg_bytes: kernel.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0000,
        source_bytes: kernel.source_ir(),
        program: Vec::new(),
    }
}

fn whisper_kernel_spec(kernel: WhisperKernel) -> ModuleSpec {
    match kernel {
        WhisperKernel::Gemm4x4 => whisper_gemm_w4x4_spec(),
        WhisperKernel::Gemm4x1 => whisper_gemm_w4x1_spec(),
        WhisperKernel::LayerNorm => whisper_layer_norm_spec(),
        WhisperKernel::Attention => whisper_attention_spec(),
        WhisperKernel::Embed => whisper_embed_spec(),
        WhisperKernel::KvStore => whisper_kv_store_spec(),
        WhisperKernel::Flash => whisper_flash_spec(),
        WhisperKernel::Gemm1x1s8 => whisper_gemm_w1x1s8_spec(),
        WhisperKernel::FlashD80 => whisper_flash_d80_spec(),
        WhisperKernel::RotaryTable => whisper_rotary_table_spec(),
    }
}

fn whisper_gemm_w4x4_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001b,
        program: whisper_gemm_w4x4_program().to_vec(),
        ..whisper_spec(WhisperKernel::Gemm4x4, "gfx1201-whisper-gemm-w4x4-v1")
    }
}

fn whisper_gemm_w4x1_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000c,
        program: whisper_gemm_w4x1_program().to_vec(),
        ..whisper_spec(WhisperKernel::Gemm4x1, "gfx1201-whisper-gemm-w4x1-v1")
    }
}

fn whisper_layer_norm_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000f,
        program: whisper_layer_norm_program().to_vec(),
        ..whisper_spec(WhisperKernel::LayerNorm, "gfx1201-whisper-layer-norm-v1")
    }
}

fn whisper_attention_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000d,
        program: whisper_attention_program().to_vec(),
        ..whisper_spec(WhisperKernel::Attention, "gfx1201-whisper-attention-v1")
    }
}

fn whisper_embed_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: whisper_embed_program().to_vec(),
        ..whisper_spec(WhisperKernel::Embed, "gfx1201-whisper-embed-v1")
    }
}

fn whisper_gemm_w1x1s8_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0014,
        program: whisper_gemm_w1x1s8_program().to_vec(),
        ..whisper_spec(WhisperKernel::Gemm1x1s8, "gfx1201-whisper-gemm-w1x1s8-v1")
    }
}

fn whisper_flash_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0019,
        program: whisper_flash_program().to_vec(),
        ..whisper_spec(WhisperKernel::Flash, "gfx1201-whisper-flash-v1")
    }
}

/// The flash attention over heads padded to 80 (ADR-0065): five `k` steps and five output tiles
/// where the Whisper program has four, 247 registers.
fn whisper_flash_d80_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001e,
        program: whisper_flash_d80_program().to_vec(),
        ..whisper_spec(WhisperKernel::FlashD80, "gfx1201-whisper-flash-d80-v1")
    }
}

/// **The Piper VITS voice's programs** (TF-P02-082): `0xe00f_00NN`, single- and double-precision
/// denormals kept; the low six bits are each program's register granule, which `kernel-forge
/// --check` holds to its source.
fn vits_spec(kernel: VitsKernel, version: &'static str) -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: version,
        kernel_abi_version: 1,
        kernarg_bytes: kernel.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0000,
        source_bytes: kernel.source_ir(),
        program: Vec::new(),
    }
}

fn vits_kernel_spec(kernel: VitsKernel) -> ModuleSpec {
    match kernel {
        VitsKernel::Conv => vits_conv_spec(),
        VitsKernel::ConvTranspose => vits_conv_transpose_spec(),
        VitsKernel::LayerNorm => vits_layer_norm_spec(),
        VitsKernel::Pointwise => vits_pointwise_spec(),
        VitsKernel::Attention => vits_attention_spec(),
        VitsKernel::Spline => vits_spline_spec(),
    }
}

fn vits_conv_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0006,
        program: vits_conv_program().to_vec(),
        ..vits_spec(VitsKernel::Conv, "gfx1201-vits-conv-v1")
    }
}

fn vits_conv_transpose_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0006,
        program: vits_conv_transpose_program().to_vec(),
        ..vits_spec(VitsKernel::ConvTranspose, "gfx1201-vits-conv-transpose-v1")
    }
}

fn vits_layer_norm_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0004,
        program: vits_layer_norm_program().to_vec(),
        ..vits_spec(VitsKernel::LayerNorm, "gfx1201-vits-layer-norm-v1")
    }
}

fn vits_pointwise_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000a,
        program: vits_pointwise_program().to_vec(),
        ..vits_spec(VitsKernel::Pointwise, "gfx1201-vits-pointwise-v1")
    }
}

fn vits_attention_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0007,
        program: vits_attention_program().to_vec(),
        ..vits_spec(VitsKernel::Attention, "gfx1201-vits-attention-v1")
    }
}

fn vits_spline_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000b,
        program: vits_spline_program().to_vec(),
        ..vits_spec(VitsKernel::Spline, "gfx1201-vits-spline-v1")
    }
}

fn whisper_rotary_table_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: whisper_rotary_table_program().to_vec(),
        ..whisper_spec(
            WhisperKernel::RotaryTable,
            "gfx1201-whisper-rotary-table-v1",
        )
    }
}

fn whisper_kv_store_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: whisper_kv_store_program().to_vec(),
        ..whisper_spec(WhisperKernel::KvStore, "gfx1201-whisper-kv-store-v1")
    }
}

fn graph_copy_strided_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: graph_copy_strided_program().to_vec(),
        ..graph_spec(GraphKernel::CopyStrided, "gfx1201-graph-copy-strided-v1")
    }
}

fn graph_batchnorm_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: graph_batchnorm_program().to_vec(),
        ..graph_spec(GraphKernel::BatchNorm, "gfx1201-graph-batchnorm-v1")
    }
}

/// GlobalAveragePool-1 (profile version 3, and ReduceMean and ReduceSum): VGPRs up to `v87` (the wave
/// road's two batches of local-memory reads above `v23`), eleven granules of eight; its local memory
/// is the dispatch packet's group segment (`GraphKernel::group_segment`).
fn graph_global_average_pool_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000a,
        program: graph_global_average_pool_program().to_vec(),
        ..graph_spec(
            GraphKernel::GlobalAveragePool,
            "gfx1201-graph-global-average-pool-v1",
        )
    }
}

fn graph_conv_transpose_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: graph_conv_transpose_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvTranspose,
            "gfx1201-graph-conv-transpose-v1",
        )
    }
}

/// Softmax-11 (profile version 4): VGPRs up to `v39` (the short-row road holds a row of sixteen in
/// `v24`–`v39`), so five granules of eight; binary64
/// denormals kept as well (`FLOAT_DENORM_MODE_16_64 = 3`, bits 18–19), which the `tenta-exp`
/// scaling into the subnormals needs.
fn graph_softmax_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0004,
        program: graph_softmax_program().to_vec(),
        ..graph_spec(GraphKernel::Softmax, "gfx1201-graph-softmax-v1")
    }
}

/// MatMul-9 (profile version 4): VGPRs up to `v23`, three granules of eight.
fn graph_matmul_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: graph_matmul_program().to_vec(),
        ..graph_spec(GraphKernel::MatMul, "gfx1201-graph-matmul-v1")
    }
}

/// The transcendental program (profile version 6): VGPRs up to `v61`, eight granules of eight; binary64
/// denormals kept as well, which `tenta-exp`'s scaling into the subnormals needs.
fn graph_transcend_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0007,
        program: graph_transcend_program().to_vec(),
        ..graph_spec(GraphKernel::Transcend, "gfx1201-graph-transcend-v1")
    }
}

/// Where-16 (profile version 6): VGPRs up to `v11`, two granules of eight.
fn graph_where_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: graph_where_program().to_vec(),
        ..graph_spec(GraphKernel::Where, "gfx1201-graph-where-v1")
    }
}

/// The embedding lookup (profile version 7): VGPRs up to `v7`, one granule of eight.
fn graph_embedding_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0000,
        program: graph_embedding_program().to_vec(),
        ..graph_spec(GraphKernel::Embedding, "gfx1201-graph-embedding-v1")
    }
}

/// LayerNormalization-17 (profile version 7): VGPRs up to `v55` (a batch of eight chunks of elements, scales and biases above `v31`), seven granules of eight.
/// The elementwise chain (TF-P02-082 performance slice): VGPRs up to `v72` (the operand values sit
/// above the unary block's `v3`–`v60`), ten granules of eight.
fn graph_chain_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0009,
        program: graph_chain_program().to_vec(),
        ..graph_spec(GraphKernel::Chain, "gfx1201-graph-chain-v1")
    }
}

/// The tiled Transpose of the last two axes (TF-P02-082 performance slice): VGPRs up to `v17`, three
/// granules of eight; its local memory is the dispatch packet's group segment.
fn graph_transpose_tile_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: graph_transpose_tile_program().to_vec(),
        ..graph_spec(
            GraphKernel::TransposeTile,
            "gfx1201-graph-transpose-tile-v1",
        )
    }
}

/// ArgMax-11 and ReduceMax-11 over the last axis (TF-P02-104): VGPRs up to `v9`, two granules of
/// eight.
fn graph_row_pick_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: graph_row_pick_program().to_vec(),
        ..graph_spec(GraphKernel::RowPick, "gfx1201-graph-row-pick-v1")
    }
}

fn graph_layernorm_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0006,
        program: graph_layernorm_program().to_vec(),
        ..graph_spec(GraphKernel::LayerNorm, "gfx1201-graph-layernorm-v1")
    }
}

/// The patch matrix of a group-one Conv (the YOLOX lowering of TF-P02-080): the direct program's
/// window and tap registers.
fn graph_conv_patches_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: graph_conv_patches_program().to_vec(),
        ..graph_spec(GraphKernel::ConvPatches, "gfx1201-graph-conv-patches-v1")
    }
}

/// The tiled direct Conv (TF-P02-080): VGPRs up to `v254` (the accumulators in register bank 3 and
/// the two sets of products in bank 2), thirty-two granules of eight.
fn graph_conv_direct_tile_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: graph_conv_direct_tile_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvDirectTile,
            "gfx1201-graph-conv-direct-tile-v1",
        )
    }
}

/// The narrow tiled direct Conv: VGPRs up to `v143` (the stored quad), eighteen granules of eight.
fn graph_conv_direct_tile_narrow_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0011,
        program: graph_conv_direct_tile_narrow_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvDirectTileNarrow,
            "gfx1201-graph-conv-direct-tile-narrow-v1",
        )
    }
}

/// The tiled direct Conv of stride two: VGPRs up to `v254`, thirty-two granules of eight.
fn graph_conv_direct_tile_strided_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: graph_conv_direct_tile_strided_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvDirectTileStrided,
            "gfx1201-graph-conv-direct-tile-strided-v1",
        )
    }
}

/// The narrow tiled direct Conv of stride two: VGPRs up to `v185` (the last window value),
/// twenty-four granules of eight.
fn graph_conv_direct_tile_strided_narrow_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: graph_conv_direct_tile_strided_narrow_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvDirectTileStridedNarrow,
            "gfx1201-graph-conv-direct-tile-strided-narrow-v1",
        )
    }
}

/// The tiled pointwise Conv (profile version 6; a 32 x 32 tile of 64 lanes since the TF-P02-082
/// performance slice): VGPRs up to `v159`, twenty granules of eight; its local memory is the dispatch
/// packet's group segment (`GraphKernel::group_segment`).
fn graph_conv_pointwise_tile_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0013,
        program: graph_conv_pointwise_tile_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvPointwiseTile,
            "gfx1201-graph-conv-pointwise-tile-v1",
        )
    }
}

/// The depthwise Conv of any kernel and dilation (profile version 6): the direct program's registers.
fn graph_conv_depthwise_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: graph_conv_depthwise_program().to_vec(),
        ..graph_spec(
            GraphKernel::ConvDepthwise,
            "gfx1201-graph-conv-depthwise-v1",
        )
    }
}

/// The half-precision rotary.
///
/// `compute_pgm_rsrc1` declares the register granule for a program whose highest vector register is
/// `v13`, which rounds to sixteen — the same allocation the flat copy carries, and for the same
/// reason: declaring fewer lets a wave read a register another wave owns, and declaring more costs
/// occupancy a pass this short lives on.
/// Twenty-seven registers where the half-precision turn takes ten: the midpoints a code is chosen
/// against are seven of them, and choosing a code is what this one does and that one does not.
fn rotary_int4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rotary-int4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryInt4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: RotaryInt4KernelIr::V1.canonical_bytes(),
        program: rotary_int4_program().to_vec(),
    }
}

fn rotary_half_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rotary-half-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryHalfKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: RotaryHalfKernelIr::V1.canonical_bytes(),
        program: rotary_half_program().to_vec(),
    }
}

fn elementwise_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-elementwise-v1",
        kernel_abi_version: 1,
        kernarg_bytes: ElementwiseKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: ElementwiseKernelIr::V1.canonical_bytes(),
        program: elementwise_program().to_vec(),
    }
}

fn rotary_partial_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rotary-partial-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryPartialKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: RotaryPartialKernelIr::V1.canonical_bytes(),
        program: rotary_partial_program().to_vec(),
    }
}

/// The rotary of [`rotary_partial_spec`] with each pair's position read from a per-row table of
/// three ids by its section (IMROPE, ADR-0065 slice S4a-2): the same registers.
fn rotary_imrope_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rotary-imrope-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryImropeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: RotaryImropeKernelIr::V1.canonical_bytes(),
        program: rotary_imrope_program().to_vec(),
    }
}

fn conv_causal_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-conv-causal-v1",
        kernel_abi_version: 1,
        kernarg_bytes: ConvCausalKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: ConvCausalKernelIr::V1.canonical_bytes(),
        program: conv_causal_program().to_vec(),
    }
}

/// One wave for eight values of a head.
fn nano_delta_spec() -> ModuleSpec {
    let mut source_bytes = [0; 24];
    source_bytes[..16].copy_from_slice(b"gfx1201-nanogdp1");
    source_bytes[16..18].copy_from_slice(&32_u16.to_le_bytes());
    source_bytes[18..20].copy_from_slice(&48_u16.to_le_bytes());
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-delta-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 48,
        // Twenty-nine granules hold v0 to v231.
        compute_pgm_rsrc1: 0xe00c_001c,
        source_bytes,
        program: nano_delta_program().to_vec(),
    }
}
fn nano_product_spec() -> ModuleSpec {
    let mut source_bytes = [0; 24];
    source_bytes[..16].copy_from_slice(b"gfx1201-nanodot1");
    source_bytes[16..18].copy_from_slice(&32_u16.to_le_bytes());
    source_bytes[18..20].copy_from_slice(&48_u16.to_le_bytes());
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-product-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 48,
        // Preserve FP32 denormals on input and output for E8M0 scale byte zero.
        // Twelve granules hold v0 to v91.
        compute_pgm_rsrc1: 0xe00f_000b,
        source_bytes,
        program: nano_product_program().to_vec(),
    }
}
fn nano_grid_product_spec() -> ModuleSpec {
    let product = nano_product_spec();
    let mut source_bytes = product.source_bytes;
    source_bytes[..16].copy_from_slice(b"gfx1201-nanogrid");
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-grid-product-v1",
        // Eleven granules hold v0 to v83.
        compute_pgm_rsrc1: 0xe00f_000a,
        source_bytes,
        program: nano_grid_product_program().to_vec(),
        ..product
    }
}
fn nano_book_product_spec() -> ModuleSpec {
    let product = nano_product_spec();
    let mut source_bytes = product.source_bytes;
    source_bytes[..16].copy_from_slice(b"gfx1201-nanobook");
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-book-product-v1",
        // Sixteen granules hold v0 to v127.
        compute_pgm_rsrc1: 0xe00f_000f,
        source_bytes,
        program: nano_book_product_program().to_vec(),
        ..product
    }
}
/// The registers of each program are its highest one's granule, which `kernel-forge --check` holds to the source. The
/// denormal modes are those of `nano_product_spec`.
fn nano_tower_spec(kernel: NanoTowerKernel) -> Result<ModuleSpec, EmitterError> {
    Ok(match kernel {
        NanoTowerKernel::Norm => nano_tower_norm_spec(),
        NanoTowerKernel::NormRows => nano_tower_norm_rows_spec(),
        NanoTowerKernel::Turn => nano_tower_turn_spec(),
        NanoTowerKernel::Attend => nano_tower_attend_spec(),
        NanoTowerKernel::Gate => nano_tower_gate_spec(),
        NanoTowerKernel::Gelu => nano_tower_gelu_spec(),
        NanoTowerKernel::Merge => nano_tower_merge_spec(),
        NanoTowerKernel::Lines => nano_tower_lines_spec(),
        NanoTowerKernel::Probe => nano_tower_probe_spec(),
        NanoTowerKernel::Quantize | NanoTowerKernel::Product | NanoTowerKernel::ExactProduct => {
            return Err(EmitterError::ArtifactInvalid);
        }
    })
}
fn nano_tower_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Norm.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: NanoTowerKernel::Norm.source_ir(),
        program: nano_tower_norm_program().to_vec(),
    }
}
fn nano_tower_norm_rows_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-norm-rows-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::NormRows.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: NanoTowerKernel::NormRows.source_ir(),
        program: nano_tower_norm_rows_program().to_vec(),
    }
}
fn nano_tower_turn_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-turn-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Turn.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: NanoTowerKernel::Turn.source_ir(),
        program: nano_tower_turn_program().to_vec(),
    }
}
fn nano_tower_attend_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-attend-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Attend.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: NanoTowerKernel::Attend.source_ir(),
        program: nano_tower_attend_program().to_vec(),
    }
}
fn nano_tower_gate_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-gate-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Gate.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0017,
        source_bytes: NanoTowerKernel::Gate.source_ir(),
        program: nano_tower_gate_program().to_vec(),
    }
}
fn nano_tower_gelu_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-gelu-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Gelu.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0017,
        source_bytes: NanoTowerKernel::Gelu.source_ir(),
        program: nano_tower_gelu_program().to_vec(),
    }
}
fn nano_tower_merge_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-merge-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Merge.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0017,
        source_bytes: NanoTowerKernel::Merge.source_ir(),
        program: nano_tower_merge_program().to_vec(),
    }
}
fn nano_tower_lines_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-lines-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Lines.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0013,
        source_bytes: NanoTowerKernel::Lines.source_ir(),
        program: nano_tower_lines_program().to_vec(),
    }
}
fn nano_tower_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-tower-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NanoTowerKernel::Probe.kernarg_bytes(),
        compute_pgm_rsrc1: 0xe00f_0005,
        source_bytes: NanoTowerKernel::Probe.source_ir(),
        program: nano_tower_probe_program().to_vec(),
    }
}
/// Four matrix rows over eight token rows a wave, with v0 through v143 in eighteen granules.
fn nano_product_tiles_spec() -> ModuleSpec {
    let mut source_bytes = [0; 24];
    source_bytes[..16].copy_from_slice(b"gfx1201-nanotil1");
    source_bytes[16..18].copy_from_slice(&128_u16.to_le_bytes());
    source_bytes[18..20].copy_from_slice(&64_u16.to_le_bytes());
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-product-tiles-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 64,
        // The denormal modes of `nano_product_spec`, or the bits would differ from its rows'. 26 granules hold v0 to v207.
        compute_pgm_rsrc1: 0xe00f_0019,
        source_bytes,
        program: nano_product_tiles_program().to_vec(),
    }
}
/// Four rows of an expert's matrix over eight or sixteen token rows a wave, in the same registers.
fn nano_expert_tiles_spec() -> ModuleSpec {
    let mut source_bytes = [0; 24];
    source_bytes[..16].copy_from_slice(b"gfx1201-nanoexp1");
    source_bytes[16..18].copy_from_slice(&32_u16.to_le_bytes());
    source_bytes[18..20].copy_from_slice(&64_u16.to_le_bytes());
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-expert-tiles-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 64,
        // The denormal modes of `nano_product_spec`, or the bits would differ from its rows'.
        compute_pgm_rsrc1: 0xe00f_0011,
        source_bytes,
        program: nano_expert_tiles_program().to_vec(),
    }
}
/// Four rows of a `Q6_K` or `Q8_0` matrix over eight or sixteen token rows a wave, in the same registers.
fn nano_wide_tiles_spec() -> ModuleSpec {
    let mut source_bytes = [0; 24];
    source_bytes[..16].copy_from_slice(b"gfx1201-nanowid1");
    source_bytes[16..18].copy_from_slice(&32_u16.to_le_bytes());
    source_bytes[18..20].copy_from_slice(&64_u16.to_le_bytes());
    ModuleSpec {
        instruction_set_version: "gfx1201-nano-wide-tiles-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 64,
        // The denormal modes of `nano_product_spec`, or the bits would differ from its rows'.
        compute_pgm_rsrc1: 0xe00f_0011,
        source_bytes,
        program: nano_wide_tiles_program().to_vec(),
    }
}
/// What the programs of the Nano prompt block share: 32 lanes and 80 argument bytes. Each states its own registers.
fn nano_block_spec(instruction_set_version: &'static str, name: &[u8; 16]) -> ModuleSpec {
    let mut source_bytes = [0; 24];
    source_bytes[..16].copy_from_slice(name);
    source_bytes[16..18].copy_from_slice(&32_u16.to_le_bytes());
    source_bytes[18..20].copy_from_slice(&80_u16.to_le_bytes());
    ModuleSpec {
        instruction_set_version,
        kernel_abi_version: 1,
        kernarg_bytes: 80,
        compute_pgm_rsrc1: 0,
        source_bytes,
        program: Vec::new(),
    }
}
fn nano_int8_quantize_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: nano_int8_quantize_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-quantize-v1", b"gfx1201-nanoi8qz")
    }
}
fn nano_int8_q8_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q8_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q8-v1", b"gfx1201-nanoi8q8")
    }
}
fn nano_int8_q8_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q8_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q8-up-v1", b"gfx1201-nanoi8qu")
    }
}
fn nano_int8_mxfp4_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_mxfp4_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-mxfp4-v1", b"gfx1201-nanoi8mx")
    }
}
fn nano_int8_mxfp4_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_mxfp4_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-mxfp4-up-v1", b"gfx1201-nanoi8mu")
    }
}
fn nano_int8_q6k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q6k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q6k-v1", b"gfx1201-nanoi86k")
    }
}
fn nano_int8_q6k_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q6k_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q6k-up-v1", b"gfx1201-nanoi86u")
    }
}
fn nano_int8_iq3s_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq3s_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq3s-v1", b"gfx1201-nanoi83s")
    }
}
fn nano_int8_iq3xxs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq3xxs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq3xxs-v1", b"gfx1201-nanoi83x")
    }
}
fn nano_int8_q5k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q5k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q5k-v1", b"gfx1201-nanoi85k")
    }
}
fn nano_int8_q5k_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q5k_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q5k-up-v1", b"gfx1201-nanoi85u")
    }
}
fn nano_int8_q4k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q4k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q4k-v1", b"gfx1201-nanoi84k")
    }
}
fn nano_int8_q4k_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_q4k_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-q4k-up-v1", b"gfx1201-nanoi84u")
    }
}
fn nano_int8_iq4xs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq4xs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq4xs-v1", b"gfx1201-nanoi84x")
    }
}
fn nano_int8_iq4xs_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq4xs_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq4xs-up-v1", b"gfx1201-nanoi8xu")
    }
}
fn nano_int8_iq2s_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq2s_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq2s-v1", b"gfx1201-nanoi82s")
    }
}
fn nano_int8_iq2xs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq2xs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq2xs-v1", b"gfx1201-nanoi82x")
    }
}
fn nano_int8_iq2xs_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq2xs_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq2xs-up-v1", b"gfx1201-nanoi8zu")
    }
}
fn nano_int8_iq2xxs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq2xxs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq2xxs-v1", b"gfx1201-nanoi82y")
    }
}
fn nano_int8_iq2xxs_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq2xxs_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq2xxs-up-v1", b"gfx1201-nanoi8yu")
    }
}
fn nano_int8_iq1s_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_iq1s_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-iq1s-v1", b"gfx1201-nanoi81s")
    }
}
fn nano_int16_quantize_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: nano_int16_quantize_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-quantize-v1", b"gfx1201-nanoijqz")
    }
}
fn nano_int16_q8_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q8_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q8-v1", b"gfx1201-nanoijq8")
    }
}
fn nano_int16_q8_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q8_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q8-up-v1", b"gfx1201-nanoijqu")
    }
}
fn nano_int16_mxfp4_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_mxfp4_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-mxfp4-v1", b"gfx1201-nanoijmx")
    }
}
fn nano_int16_mxfp4_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_mxfp4_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-mxfp4-up-v1", b"gfx1201-nanoijmu")
    }
}
fn nano_int8_mxfp4_turned_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int8_mxfp4_turned_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int8-mxfp4-turned-v1", b"gfx1201-nanoi8ml")
    }
}
fn nano_int16_mxfp4_live_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0014,
        program: nano_int16_mxfp4_live_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-mxfp4-live-v1", b"gfx1201-nanoijml")
    }
}
fn nano_int16_mxfp4_picked_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001d,
        program: nano_int16_mxfp4_picked_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-mxfp4-picked-v1", b"gfx1201-nanoijmp")
    }
}
fn nano_int16_q6k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q6k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q6k-v1", b"gfx1201-nanoij6k")
    }
}
fn nano_int16_q6k_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q6k_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q6k-up-v1", b"gfx1201-nanoij6u")
    }
}
fn nano_int16_iq3s_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq3s_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq3s-v1", b"gfx1201-nanoij3s")
    }
}
fn nano_int16_iq3xxs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq3xxs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq3xxs-v1", b"gfx1201-nanoij3x")
    }
}
fn nano_int16_q5k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q5k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q5k-v1", b"gfx1201-nanoij5k")
    }
}
fn nano_int16_q5k_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q5k_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q5k-up-v1", b"gfx1201-nanoij5u")
    }
}
fn nano_int16_q4k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q4k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q4k-v1", b"gfx1201-nanoij4k")
    }
}
fn nano_int16_q4k_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_q4k_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-q4k-up-v1", b"gfx1201-nanoij4u")
    }
}
fn nano_int16_iq4xs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq4xs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq4xs-v1", b"gfx1201-nanoij4x")
    }
}
fn nano_int16_iq4xs_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq4xs_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq4xs-up-v1", b"gfx1201-nanoijxu")
    }
}
fn nano_int16_iq2s_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq2s_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq2s-v1", b"gfx1201-nanoij2s")
    }
}
fn nano_int16_iq2xs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq2xs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq2xs-v1", b"gfx1201-nanoij2x")
    }
}
fn nano_int16_iq2xs_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq2xs_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq2xs-up-v1", b"gfx1201-nanoijzu")
    }
}
fn nano_int16_iq2xxs_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq2xxs_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq2xxs-v1", b"gfx1201-nanoij2y")
    }
}
fn nano_int16_iq2xxs_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq2xxs_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq2xxs-up-v1", b"gfx1201-nanoijyu")
    }
}
fn nano_int16_iq1s_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001f,
        program: nano_int16_iq1s_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-int16-iq1s-v1", b"gfx1201-nanoij1s")
    }
}
fn nano_rows_visit_spec() -> ModuleSpec {
    ModuleSpec {
        kernarg_bytes: 96,
        compute_pgm_rsrc1: 0xe00f_001a,
        program: nano_rows_visit_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-rows-visit-v1", b"gfx1201-nanorwvi")
    }
}
fn nano_rows_combine_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001b,
        program: nano_rows_combine_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-rows-combine-v1", b"gfx1201-nanorwco")
    }
}
fn nano_rows_join_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0019,
        program: nano_rows_join_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-rows-join-v1", b"gfx1201-nanorwjo")
    }
}
fn nano_rows_mix_spec() -> ModuleSpec {
    ModuleSpec {
        // Subnormals are flushed, as every convolution of this backend does.
        compute_pgm_rsrc1: 0xe00c_0016,
        program: nano_rows_mix_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-rows-mix-v1", b"gfx1201-nanorwmi")
    }
}
fn nano_rows_fold_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0007,
        program: nano_rows_fold_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-rows-fold-v1", b"gfx1201-nanorwfo")
    }
}
fn nano_pick_peaks_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000a,
        program: nano_pick_peaks_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-pick-peaks-v1", b"gfx1201-nanopkpk")
    }
}
fn nano_pick_greedy_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: nano_pick_greedy_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-pick-greedy-v1", b"gfx1201-nanopkgr")
    }
}
fn nano_sample_peak_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: nano_sample_peak_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sample-peak-v1", b"gfx1201-nanosapk")
    }
}
fn nano_sample_mass_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0005,
        program: nano_sample_mass_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sample-mass-v1", b"gfx1201-nanosams")
    }
}
fn nano_sample_draw_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0005,
        program: nano_sample_draw_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sample-draw-v1", b"gfx1201-nanosadr")
    }
}
fn nano_sample_send_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0000,
        program: nano_sample_send_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sample-send-v1", b"gfx1201-nanosasn")
    }
}
fn nano_step_route_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0010,
        program: nano_step_route_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-route-v1", b"gfx1201-nanostro")
    }
}
fn nano_step_rates_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0010,
        program: nano_step_rates_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-rates-v1", b"gfx1201-nanostra")
    }
}
fn nano_step_store_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001a,
        program: nano_step_store_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-store-v1", b"gfx1201-nanostst")
    }
}
fn nano_step_visit_spec() -> ModuleSpec {
    ModuleSpec {
        kernarg_bytes: 112,
        compute_pgm_rsrc1: 0xe00f_0015,
        program: nano_step_visit_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-visit-v1", b"gfx1201-nanostvi")
    }
}
fn nano_lone_visit_spec() -> ModuleSpec {
    ModuleSpec {
        kernarg_bytes: 112,
        compute_pgm_rsrc1: 0xe00f_0015,
        program: nano_lone_visit_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-lone-visit-v1", b"gfx1201-nanolovi")
    }
}
fn nano_lone_combine_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0011,
        program: nano_lone_combine_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-lone-combine-v1", b"gfx1201-nanoloco")
    }
}
fn nano_step_combine_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0016,
        program: nano_step_combine_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-combine-v1", b"gfx1201-nanostco")
    }
}
fn nano_step_mix_spec() -> ModuleSpec {
    ModuleSpec {
        // Subnormals are flushed, as the prompt's program does.
        compute_pgm_rsrc1: 0xe00c_0005,
        program: nano_step_mix_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-mix-v1", b"gfx1201-nanostmi")
    }
}
fn nano_step_delta_spec() -> ModuleSpec {
    ModuleSpec {
        // Subnormals are flushed, as the prompt's program does.
        compute_pgm_rsrc1: 0xe00c_0007,
        program: nano_step_delta_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-delta-v1", b"gfx1201-nanostde")
    }
}
fn nano_step_norm_spec() -> ModuleSpec {
    ModuleSpec {
        // The gate flushes subnormals and the norm keeps them: the program sets the mode of each.
        compute_pgm_rsrc1: 0xe00f_0003,
        program: nano_step_norm_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-norm-v1", b"gfx1201-nanostno")
    }
}
fn nano_step_order_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0000,
        program: nano_step_order_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-order-v1", b"gfx1201-nanostor")
    }
}
fn nano_step_gather_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0012,
        program: nano_step_gather_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-gather-v1", b"gfx1201-nanostga")
    }
}
fn nano_step_embed_q8_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0000,
        program: nano_step_embed_q8_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-embed-q8-v1", b"gfx1201-nanoste8")
    }
}
fn nano_step_embed_q4k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: nano_step_embed_q4k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-embed-q4k-v1", b"gfx1201-nanoste4")
    }
}
fn nano_step_embed_q5k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0002,
        program: nano_step_embed_q5k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-embed-q5k-v1", b"gfx1201-nanoste5")
    }
}
fn nano_step_embed_q6k_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: nano_step_embed_q6k_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-embed-q6k-v1", b"gfx1201-nanoste6")
    }
}
fn nano_step_embed_bf16_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0000,
        program: nano_step_embed_bf16_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-step-embed-bf16-v1", b"gfx1201-nanosteb")
    }
}
fn nano_sparse_norm_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001b,
        program: nano_sparse_norm_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-norm-v1", b"gfx1201-nanospno")
    }
}
fn nano_sparse_turn_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0005,
        program: nano_sparse_turn_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-turn-v1", b"gfx1201-nanosptu")
    }
}
fn nano_sparse_scores_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: nano_sparse_scores_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-scores-v1", b"gfx1201-nanospsc")
    }
}
fn nano_sparse_seek_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: nano_sparse_seek_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-seek-v1", b"gfx1201-nanospsk")
    }
}
fn nano_bf16_grouped_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001d,
        program: nano_bf16_grouped_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-bf16-grouped-v1", b"gfx1201-nanob16g")
    }
}
fn nano_bf16_grouped_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001d,
        program: nano_bf16_grouped_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-bf16-grouped-up-v1", b"gfx1201-nanob16u")
    }
}
fn nano_bf16_expert_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001a,
        program: nano_bf16_expert_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-bf16-expert-v1", b"gfx1201-nanob16e")
    }
}
fn nano_bf16_expert_up_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001a,
        program: nano_bf16_expert_up_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-bf16-expert-up-v1", b"gfx1201-nanob16x")
    }
}
fn nano_bf16_product_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001b,
        program: nano_bf16_product_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-bf16-product-v1", b"gfx1201-nanobf16")
    }
}
fn nano_sparse_match_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001e,
        program: nano_sparse_match_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-match-v1", b"gfx1201-nanospma")
    }
}
fn nano_sparse_weigh_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: nano_sparse_weigh_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-weigh-v1", b"gfx1201-nanospwe")
    }
}
fn nano_sparse_gather_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: nano_sparse_gather_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-gather-v1", b"gfx1201-nanospga")
    }
}
fn nano_sparse_select_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000d,
        program: nano_sparse_select_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-select-v1", b"gfx1201-nanospse")
    }
}
fn nano_sparse_dots_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000b,
        program: nano_sparse_dots_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-dots-v1", b"gfx1201-nanospdo")
    }
}
fn nano_sparse_shares_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: nano_sparse_shares_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-shares-v1", b"gfx1201-nanospsh")
    }
}
fn nano_sparse_join_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0011,
        program: nano_sparse_join_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-join-v1", b"gfx1201-nanospjo")
    }
}
fn nano_head_join_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0018,
        program: nano_head_join_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-head-join-v1", b"gfx1201-nanohejo")
    }
}
fn nano_head_kept_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0001,
        program: nano_head_kept_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-head-kept-v1", b"gfx1201-nanoheke")
    }
}
fn nano_unsure_mix_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0005,
        program: nano_unsure_mix_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-unsure-mix-v1", b"gfx1201-nanounmi")
    }
}
fn nano_unsure_delta_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000d,
        program: nano_unsure_delta_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-unsure-delta-v1", b"gfx1201-nanounde")
    }
}
fn nano_coarse_codes_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_000d,
        program: nano_coarse_codes_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-coarse-codes-v1", b"gfx1201-nanococo")
    }
}
fn nano_coarse_ranks_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0019,
        program: nano_coarse_ranks_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-coarse-ranks-v1", b"gfx1201-nanocora")
    }
}
fn nano_coarse_list_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0010,
        program: nano_coarse_list_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-coarse-list-v1", b"gfx1201-nanocoli")
    }
}
fn nano_coarse_rows_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_001e,
        program: nano_coarse_rows_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-coarse-rows-v1", b"gfx1201-nanocoro")
    }
}
fn nano_coarse_pick_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0003,
        program: nano_coarse_pick_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-coarse-pick-v1", b"gfx1201-nanocopi")
    }
}
fn nano_sparse_sums_spec() -> ModuleSpec {
    ModuleSpec {
        compute_pgm_rsrc1: 0xe00f_0017,
        program: nano_sparse_sums_program().to_vec(),
        ..nano_block_spec("gfx1201-nano-sparse-sums-v1", b"gfx1201-nanospsu")
    }
}

/// The delta rule: the register-resident walk holds a state row of a hundred and twenty-eight
/// (TF-P02-021, eight clients), so the granule is thirty-one.
fn delta_rule_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-delta-rule-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DeltaRuleKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: DeltaRuleKernelIr::V1.canonical_bytes(),
        program: delta_rule_program().to_vec(),
    }
}
/// The gated delta rule whose carried output gate is the logistic alone (Qwen4-35B-A3B).
fn delta_rule_sigmoid_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-delta-rule-sigmoid-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DeltaRuleSigmoidKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: DeltaRuleSigmoidKernelIr::V1.canonical_bytes(),
        program: delta_rule_sigmoid_program().to_vec(),
    }
}

/// The delta rule over a half-precision state: the program of [`delta_rule_spec`] with the state
/// row read and written as halves.
fn delta_rule_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-delta-rule-f16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DeltaRuleF16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: DeltaRuleF16KernelIr::V1.canonical_bytes(),
        program: delta_rule_f16_program().to_vec(),
    }
}

/// Five registers fewer than the half-precision scan: a turn holds one dword of nibbles, one scale
/// and two dwords of codes where it held eight dwords of halves.
fn attention_wide_int4_keys_fp8_values_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-wide-int4k-fp8v-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionWideInt4KeysFp8ValuesKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionWideInt4KeysFp8ValuesKernelIr::V1.canonical_bytes(),
        program: attention_wide_int4_keys_fp8_values_program().to_vec(),
    }
}

fn attention_wide_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-wide-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionWideKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionWideKernelIr::V1.canonical_bytes(),
        program: attention_wide_program().to_vec(),
    }
}
/// The wide decode attention over the qwen4exp sparse attention's cache (ADR-0068 §9): key blocks of seventeen rows, a row's mask of selected blocks.
fn attention_wide_indexed_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-wide-indexed-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionWideIndexedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionWideIndexedKernelIr::V1.canonical_bytes(),
        program: attention_wide_indexed_program().to_vec(),
    }
}
/// The wide decode attention over the qwen4exp sparse attention's cache (ADR-0068 §9): a row of one key head of 256, key blocks of sixteen rows then two of block keys (ADR-0049 amendment of 2026-12-11), a row's mask of selected blocks.
fn attention_wide_indexed_kv1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-wide-indexed-kv1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionWideIndexedKv1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionWideIndexedKv1KernelIr::V1.canonical_bytes(),
        program: attention_wide_indexed_kv1_program().to_vec(),
    }
}

/// The tiled prompt attention answers four tokens at once, which is where its register count and
/// its occupancy come from: one hundred and forty-four registers, six granules of twenty-four, ten
/// waves to a simd.
fn attention_wide_tiled_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-wide-tiled-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionWideTiledKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: AttentionWideTiledKernelIr::V1.canonical_bytes(),
        program: attention_wide_tiled_program().to_vec(),
    }
}

/// The prompt attention on the matrix unit holds the whole output tile of a head of two hundred and
/// fifty-six elements in registers, which is a hundred and twenty-eight of them, so it buys matrix
/// throughput with occupancy: two hundred and fifty-six registers, six waves to a simd.
/// Eleven registers fewer than the half-precision variant, which stands two short of the file: a
/// stage is four dimension tiles rather than eight, and the sixteen registers that gives back are
/// where the widening's constants, the block scale and its address live.
fn attention_flash_wide_int4_keys_fp8_values_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-int4k-fp8v-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideInt4KeysFp8ValuesKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001e,
        source_bytes: AttentionFlashWideInt4KeysFp8ValuesKernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_int4_keys_fp8_values_program().to_vec(),
    }
}

/// One card's half of a tensor-parallel pair's prompt attention (TF-P02-095 S13): the
/// twenty-four-head program at twelve heads, the same registers, so the same granule.
fn kv_append_fp8_r512_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-r512-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8R512KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: KvAppendFp8R512KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_r512_program().to_vec(),
    }
}
/// The FP8 cache's append over a row of 256: one card's key head of a tensor-parallel group
/// (ADR-0049 S24-7).
fn kv_append_fp8_r256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-r256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8R256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: KvAppendFp8R256KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_r256_program().to_vec(),
    }
}

fn kv_append_fp8_h128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-h128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8H128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: KvAppendFp8H128KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_h128_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 4 heads of 128 over 1 key heads.
fn kv_append_fp8_h128_keys1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-h128-keys1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8H128Keys1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: KvAppendFp8H128Keys1KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_h128_keys1_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 8 heads of 128 over 2 key heads.
fn kv_append_fp8_h128_keys2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-h128-keys2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8H128Keys2KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: KvAppendFp8H128Keys2KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_h128_keys2_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 12 heads of 128 over 3 key heads.
fn kv_append_fp8_h128_keys3_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-h128-keys3-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8H128Keys3KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: KvAppendFp8H128Keys3KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_h128_keys3_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 16 heads of 128 over 4 key heads.
fn kv_append_fp8_h128_keys4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-h128-keys4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8H128Keys4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: KvAppendFp8H128Keys4KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_h128_keys4_program().to_vec(),
    }
}

fn kv_append_fp8_r1024_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-fp8-r1024-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendFp8R1024KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: KvAppendFp8R1024KernelIr::V1.canonical_bytes(),
        program: kv_append_fp8_r1024_program().to_vec(),
    }
}

fn attention_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFp8KernelIr::V1.canonical_bytes(),
        program: attention_fp8_program().to_vec(),
    }
}

/// Lever B's shared attention (TF-P02-104): `v255` is its highest vector register, as the one-wave
/// program's, and the same float mode; its workgroup memory is the dispatch packet's group segment.
fn attention_fp8_shared3_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-fp8-shared3-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFp8SharedKernelIr::THREE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFp8SharedKernelIr::THREE.canonical_bytes(),
        program: attention_fp8_shared3_program().to_vec(),
    }
}

fn attention_fp8_shared4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-fp8-shared4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFp8SharedKernelIr::FOUR.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFp8SharedKernelIr::FOUR.canonical_bytes(),
        program: attention_fp8_shared4_program().to_vec(),
    }
}

fn attention_fp8_shared5_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-fp8-shared5-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFp8SharedKernelIr::FIVE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFp8SharedKernelIr::FIVE.canonical_bytes(),
        program: attention_fp8_shared5_program().to_vec(),
    }
}

fn attention_fp8_shared6_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-fp8-shared6-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFp8SharedKernelIr::SIX.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFp8SharedKernelIr::SIX.canonical_bytes(),
        program: attention_fp8_shared6_program().to_vec(),
    }
}

fn attention_fp8_fold_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-fp8-fold-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFp8FoldKernelIr::V1.kernarg_bytes,
        // granule 6: fifty-six registers, the fold's ring of eight slices ahead (kernel-forge
        // `FOLD_PREFETCH`) reaches v53
        compute_pgm_rsrc1: 0xe00c_0006,
        source_bytes: AttentionFp8FoldKernelIr::V1.canonical_bytes(),
        program: attention_fp8_fold_program().to_vec(),
    }
}

/// A W4A8 decode and verify product prototype: `v197` is its highest vector register.
fn mxfp4_w4a8_r32_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-w4a8-r32-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4W4a8R32T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: Mxfp4W4a8R32T16KernelIr::V1.canonical_bytes(),
        program: mxfp4_w4a8_r32_t16_program().to_vec(),
    }
}

/// A W4A8 decode and verify product prototype: `v197` is its highest vector register.
fn mxfp4_w4a8_r64_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-w4a8-r64-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4W4a8R64T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: Mxfp4W4a8R64T16KernelIr::V1.canonical_bytes(),
        program: mxfp4_w4a8_r64_t16_program().to_vec(),
    }
}

/// A W4A8 decode and verify product prototype: `v197` is its highest vector register.
fn mxfp4_w4a8_r64_t64_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-w4a8-r64-t64-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4W4a8R64T64KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: Mxfp4W4a8R64T64KernelIr::V1.canonical_bytes(),
        program: mxfp4_w4a8_r64_t64_program().to_vec(),
    }
}

/// The per-token E4M3 activation quantizer of the FP8 W8A8 product (TF-P02-139). Single-precision subnormals kept (the definition is IEEE binary32).
fn fp8_channel_activation_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-channel-activation-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8ChannelActivationKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0009,
        source_bytes: Fp8ChannelActivationKernelIr::V1.canonical_bytes(),
        program: fp8_channel_activation_program().to_vec(),
    }
}

/// The first half of a tensor group's FP8 activation quantization (TF-P02-139). Single-precision
/// subnormals kept.
fn fp8_channel_maximum_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-channel-maximum-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8ChannelMaximumKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0007,
        source_bytes: Fp8ChannelMaximumKernelIr::V1.canonical_bytes(),
        program: fp8_channel_maximum_program().to_vec(),
    }
}

/// The FP8 W8A8 prompt product of a release's FP8 matrices as released (TF-P02-139, resident code 199). Single-precision subnormals kept (the definition is IEEE binary32).
fn fp8_channel_t256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-channel-t256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8ChannelT256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001c,
        source_bytes: Fp8ChannelT256KernelIr::V1.canonical_bytes(),
        program: fp8_channel_t256_program().to_vec(),
    }
}

/// An FP8 W8A8 decode and verify product (TF-P02-139): the prompt product's arithmetic at thirty-two rows by sixteen tokens. Single-precision subnormals kept (the definition is IEEE binary32).
fn fp8_channel_r32_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-channel-r32-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8ChannelR32T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Fp8ChannelR32T16KernelIr::V1.canonical_bytes(),
        program: fp8_channel_r32_t16_program().to_vec(),
    }
}

/// An FP8 W8A8 decode and verify product (TF-P02-139): the prompt product's arithmetic at sixty-four rows by sixteen tokens. Single-precision subnormals kept (the definition is IEEE binary32).
fn fp8_channel_r64_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-channel-r64-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8ChannelR64T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Fp8ChannelR64T16KernelIr::V1.canonical_bytes(),
        program: fp8_channel_r64_t16_program().to_vec(),
    }
}

/// An FP8 W8A8 verify and short-prompt product (TF-P02-139): the prompt product's arithmetic at sixty-four rows by sixty-four tokens. Single-precision subnormals kept (the definition is IEEE binary32).
fn fp8_channel_r64_t64_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-fp8-channel-r64-t64-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Fp8ChannelR64T64KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Fp8ChannelR64T64KernelIr::V1.canonical_bytes(),
        program: fp8_channel_r64_t64_program().to_vec(),
    }
}

/// The NVFP4 product of a prompt pass, its unpack shared through the group segment (TF-P02-139): the
/// MXFP4 prompt product's shape and float mode over NVFP4's step. Its granule is asserted against the
/// source by `kernel-forge --check`.
fn nvfp4_gemm_f16_t256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nvfp4-gemm-f16-t256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Nvfp4GemmF16T256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: Nvfp4GemmF16T256KernelIr::V1.canonical_bytes(),
        program: nvfp4_gemm_f16_t256_program().to_vec(),
    }
}

fn mxfp4_w4a8_t256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mxfp4-w4a8-t256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Mxfp4W4a8T256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001b,
        source_bytes: Mxfp4W4a8T256KernelIr::V1.canonical_bytes(),
        program: mxfp4_w4a8_t256_program().to_vec(),
    }
}

/// The `Q4_0` prompt product on the eight-bit matrix instruction (Gemma 4 31B's FP8 prompt mode): 251 vector
/// registers; single-precision subnormals kept (a block's sum times its scale is one IEEE fused multiply-add).
fn q4_0_w4a8_t256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-0-w4a8-t256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q40W4a8T256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: Q40W4a8T256KernelIr::V1.canonical_bytes(),
        program: q4_0_w4a8_t256_program().to_vec(),
    }
}

/// The MLX affine 4-bit prompt product on the eight-bit matrix instruction (an MLX release's FP8 prompt mode): 249
/// vector registers; single-precision subnormals kept (a group's sums times its scale and bias are IEEE fused
/// multiply-adds).
fn mlx_affine_q4_w4a8_t256_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mlx-affine-q4-w4a8-t256-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MlxAffineQ4W4a8T256KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001f,
        source_bytes: MlxAffineQ4W4a8T256KernelIr::V1.canonical_bytes(),
        program: mlx_affine_q4_w4a8_t256_program().to_vec(),
    }
}

fn half_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-half-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: HalfFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: HalfFp8KernelIr::V1.canonical_bytes(),
        program: half_fp8_program().to_vec(),
    }
}

fn rms_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rms-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RmsFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0010,
        source_bytes: RmsFp8KernelIr::V1.canonical_bytes(),
        program: rms_fp8_program().to_vec(),
    }
}

fn mx_activation_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mx-activation-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MxActivationFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: MxActivationFp8KernelIr::V1.canonical_bytes(),
        program: mx_activation_fp8_program().to_vec(),
    }
}

/// The folded conversion: `v67` is its highest vector register, as `MxQuantizeHalf`'s.
fn prefill_half_mx_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-prefill-half-mx-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PrefillHalfMxKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: PrefillHalfMxKernelIr::V1.canonical_bytes(),
        program: prefill_half_mx_program().to_vec(),
    }
}

/// The folded gated activation: `v67` is its highest vector register.
fn silu_half_mx_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-silu-half-mx-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SiluHalfMxKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: SiluHalfMxKernelIr::V1.canonical_bytes(),
        program: silu_half_mx_program().to_vec(),
    }
}

/// The diagnostic stamp: `v2` is its highest vector register, one granule.
fn stamp_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-stamp-v1",
        kernel_abi_version: 1,
        kernarg_bytes: StampKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: StampKernelIr::V1.canonical_bytes(),
        program: stamp_program().to_vec(),
    }
}

fn mx_activation_fp8_maximum_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-mx-activation-fp8-maximum-v1",
        kernel_abi_version: 1,
        kernarg_bytes: MxActivationFp8MaximumKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: MxActivationFp8MaximumKernelIr::V1.canonical_bytes(),
        program: mx_activation_fp8_maximum_program().to_vec(),
    }
}

fn attention_flash_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: AttentionFlashFp8KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_program().to_vec(),
    }
}

fn attention_flash_fp8_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8H12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: AttentionFlashFp8H12KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_h12_program().to_vec(),
    }
}
/// Six heads over one key head (ADR-0049 S24-7): the twelve-head program's body and registers.
fn attention_flash_fp8_h6_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8-h6-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8H6KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: AttentionFlashFp8H6KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_h6_program().to_vec(),
    }
}

// v0..v233: 240 registers a lane, two twelve-wave workgroups a work-group processor
fn attention_flash_fp8_cache_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8-cache-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8CacheKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: AttentionFlashFp8CacheKernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_cache_program().to_vec(),
    }
}

fn attention_flash_fp8_cache_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8-cache-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8CacheH12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: AttentionFlashFp8CacheH12KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_cache_h12_program().to_vec(),
    }
}
/// Six heads over one key head (ADR-0049 S24-7): the twelve-head program's body and registers.
fn attention_flash_fp8_cache_h6_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-fp8-cache-h6-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashFp8CacheH6KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: AttentionFlashFp8CacheH6KernelIr::V1.canonical_bytes(),
        program: attention_flash_fp8_cache_h6_program().to_vec(),
    }
}

fn attention_flash_wide_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideH12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideH12KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_h12_program().to_vec(),
    }
}
/// Qwen3.5's small hybrids' prompt attention at 8 heads over 2 key heads: the twenty-four-head
/// program's body, the same registers, so the same granule.
fn attention_flash_wide_q8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-q8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideQ8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideQ8KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_q8_program().to_vec(),
    }
}
/// One card's key head of Qwen3.5's small hybrids' prompt attention on a tensor group (4 heads over 1 key head): the
/// eight-head program's body and arguments at one key head, its identity the eight-head program's share of one.
fn attention_flash_wide_q4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-q4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideQ8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: super::share_identity(AttentionFlashWideQ8KernelIr::V1.canonical_bytes(), 1),
        program: attention_flash_wide_q4_program().to_vec(),
    }
}
/// Qwen3.5's small hybrids' prompt attention at 16 heads over 4 key heads: the twenty-four-head
/// program's body, the same registers, so the same granule.
fn attention_flash_wide_q16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-q16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideQ16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideQ16KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_q16_program().to_vec(),
    }
}
/// Qwen4-35B-A3B's prompt attention: sixteen heads of two hundred and fifty-six over two key heads, eight query heads to a key head.
fn attention_flash_wide_q16_kv2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-q16-kv2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideQ16Kv2KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideQ16Kv2KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_q16_kv2_program().to_vec(),
    }
}
/// One rank's key head of Qwen4-35B-A3B's prompt attention on a tensor group: eight heads of two hundred and fifty-six over one key head (ADR-0049 amendment of 2026-12-11).
fn attention_flash_wide_q8_kv1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-q8-kv1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideQ8Kv1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideQ8Kv1KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_q8_kv1_program().to_vec(),
    }
}
/// Qwen4-35B-A3B's sparse prompt attention, a wave's sixteen rows a key head's eight query heads over two tokens (ADR-0068 §9).
fn attention_head_rows_q16_kv2_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-head-rows-q16-kv2-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionHeadRowsQ16Kv2KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionHeadRowsQ16Kv2KernelIr::V1.canonical_bytes(),
        program: attention_head_rows_q16_kv2_program().to_vec(),
    }
}
/// One rank's key head of Qwen4-35B-A3B's sparse prompt attention on a tensor group, a wave's sixteen rows the key head's eight query heads over two tokens (ADR-0049 amendment of 2026-12-11).
fn attention_head_rows_q8_kv1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-head-rows-q8-kv1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionHeadRowsQ8Kv1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionHeadRowsQ8Kv1KernelIr::V1.canonical_bytes(),
        program: attention_head_rows_q8_kv1_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 4 heads of 128 over 1 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_flash_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: AttentionFlashH4KernelIr::V1.canonical_bytes(),
        program: attention_flash_h4_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 8 heads of 128 over 2 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_flash_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: AttentionFlashH8KernelIr::V1.canonical_bytes(),
        program: attention_flash_h8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 12 heads of 128 over 3 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_flash_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: AttentionFlashH12KernelIr::V1.canonical_bytes(),
        program: attention_flash_h12_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 16 heads of 128 over 4 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_flash_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashH16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: AttentionFlashH16KernelIr::V1.canonical_bytes(),
        program: attention_flash_h16_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 4 heads of 128 over 1 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_fused_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedH4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionDecodeFusedH4KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_h4_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 8 heads of 128 over 2 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_fused_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedH8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionDecodeFusedH8KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_h8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 12 heads of 128 over 3 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_fused_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedH12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionDecodeFusedH12KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_h12_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 16 heads of 128 over 4 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_fused_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-fused-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeFusedH16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionDecodeFusedH16KernelIr::V1.canonical_bytes(),
        program: attention_decode_fused_h16_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 4 heads of 128 over 1 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_rows_h4_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-h4-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsH4KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsH4KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_h4_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 8 heads of 128 over 2 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_rows_h8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-h8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsH8KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsH8KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_h8_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 12 heads of 128 over 3 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_rows_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsH12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsH12KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_h12_program().to_vec(),
    }
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 16 heads of 128 over 4 key heads. Its granule is asserted against the source by `kernel-forge --check`.
fn attention_decode_rows_h16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-decode-rows-h16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeRowsH16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: AttentionDecodeRowsH16KernelIr::V1.canonical_bytes(),
        program: attention_decode_rows_h16_program().to_vec(),
    }
}
/// The batched cache append over a row of 128 elements: one card's key head of a dense tensor-parallel group (ADR-0049 S24-7b). Its granule is asserted against the source by `kernel-forge --check`.
fn kv_append_batched_128_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-128-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatched128KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatched128KernelIr::V1.canonical_bytes(),
        program: kv_append_batched_128_program().to_vec(),
    }
}
/// The batched cache append over a row of 384 elements: one card's three key heads of a dense tensor-parallel group (ADR-0049 S24-7b). Its granule is asserted against the source by `kernel-forge --check`.
fn kv_append_batched_384_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-kv-append-batched-384-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendBatched384KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendBatched384KernelIr::V1.canonical_bytes(),
        program: kv_append_batched_384_program().to_vec(),
    }
}
/// The batched rotary over tokens of any number of heads of 128, the token found by a division (ADR-0049 S24-7b: three key heads of a dense tensor-parallel group's card). Its granule is asserted against the source by `kernel-forge --check`.
fn rotary_batched_heads_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-rotary-batched-heads-v1",
        kernel_abi_version: 1,
        kernarg_bytes: RotaryBatchedHeadsKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: RotaryBatchedHeadsKernelIr::V1.canonical_bytes(),
        program: rotary_batched_heads_program().to_vec(),
    }
}
/// One card's key head of a tensor-parallel group's prompt attention (ADR-0049 S24-7): six heads,
/// the twenty-four-head program's registers, so the same granule.
fn attention_wide_grid_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-wide-grid-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionWideGridKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: AttentionWideGridKernelIr::V1.canonical_bytes(),
        program: attention_wide_grid_program().to_vec(),
    }
}

fn attention_flash_wide_grid_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-grid-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideGridKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideGridKernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_grid_program().to_vec(),
    }
}

fn attention_flash_wide_grid_h12_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-grid-h12-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideGridH12KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideGridH12KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_grid_h12_program().to_vec(),
    }
}

fn attention_flash_wide_grid_h6_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-grid-h6-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideGridH6KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideGridH6KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_grid_h6_program().to_vec(),
    }
}

fn attention_grid_merge_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-grid-merge-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionGridMergeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0003,
        source_bytes: AttentionGridMergeKernelIr::V1.canonical_bytes(),
        program: attention_grid_merge_program().to_vec(),
    }
}

fn attention_flash_wide_h6_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-h6-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideH6KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideH6KernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_h6_program().to_vec(),
    }
}

fn attention_flash_wide_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-wide-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashWideKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: AttentionFlashWideKernelIr::V1.canonical_bytes(),
        program: attention_flash_wide_program().to_vec(),
    }
}

/// The one-tile `Q4_K` width: highest `v117`, so the granule is fourteen. It answers wrongly and is
/// here only for the differential that shows it — `TF-P02-052`.
fn q4_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: Q4GemmF16T16KernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_t16_program().to_vec(),
    }
}

/// The Q4_0 matrix product at a sixteen-token tile (Gemma 4), with its own register granule.
fn q4_0_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-0-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q40GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: Q40GemmF16T16KernelIr::V1.canonical_bytes(),
        program: q4_0_gemm_f16_t16_program().to_vec(),
    }
}

/// The Q4_0 product of a one-row pass (Gemma 4), a step ahead in a second register set: its highest register is
/// `v175`, so the granule is twenty-one.
fn q4_0_gemm_f16_t1c_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-0-gemm-f16-t1c-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q40GemmF16T1cKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: Q40GemmF16T1cKernelIr::V1.canonical_bytes(),
        program: q4_0_gemm_f16_t1c_program().to_vec(),
    }
}

/// The Q4_K product of a lone decode row over its flat half row (plan role 23): its highest register is `v65` (four
/// steps in flight), so the granule is eight (72 registers).
fn q4_lone_row_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-lone-row-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4LoneRowKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: Q4LoneRowKernelIr::V1.canonical_bytes(),
        program: q4_lone_row_program().to_vec(),
    }
}

/// The same over token zero of the half tile: the same registers.
fn q4_lone_row_c_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-lone-row-c-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4LoneRowKernelIr::COLUMN_V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: Q4LoneRowKernelIr::COLUMN_V1.canonical_bytes(),
        program: q4_lone_row_c_program().to_vec(),
    }
}

/// The `Q5_K` sibling, with its own register granule.
fn q5_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q5-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q5GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: Q5GemmF16T16KernelIr::V1.canonical_bytes(),
        program: q5_gemm_f16_t16_program().to_vec(),
    }
}

/// The narrow `Q4_K` tile: highest `v143`, so the granule is seventeen.
fn q4_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: Q4GemmF16T32KernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_t32_program().to_vec(),
    }
}

/// The Q4_0 matrix product at a thirty-two-token tile (Gemma 4), with its own register granule.
fn q4_0_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-0-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q40GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0013,
        source_bytes: Q40GemmF16T32KernelIr::V1.canonical_bytes(),
        program: q4_0_gemm_f16_t32_program().to_vec(),
    }
}

/// The `Q5_K` sibling, with its own register granule.
fn q5_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q5-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q5GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0014,
        source_bytes: Q5GemmF16T32KernelIr::V1.canonical_bytes(),
        program: q5_gemm_f16_t32_program().to_vec(),
    }
}

/// The micro `Q6_K` tile. Its granule is asserted against the source by `kernel-forge --check`.
fn q6_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000c,
        source_bytes: Q6GemmF16T16KernelIr::V1.canonical_bytes(),
        program: q6_gemm_f16_t16_program().to_vec(),
    }
}

/// The narrow `Q6_K` tile: highest `v92`, so the granule is eleven.
fn q6_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: Q6GemmF16T32KernelIr::V1.canonical_bytes(),
        program: q6_gemm_f16_t32_program().to_vec(),
    }
}

/// The flat single-token form walks a step ahead: its highest register is `v175`, so the granule is twenty-one.
fn q4_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16T1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: Q4GemmF16T1KernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_t1_program().to_vec(),
    }
}
/// The tile-column form walks a step ahead: its highest register is `v175`, so the granule is twenty-one.
fn q4_gemm_f16_t1c_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q4-gemm-f16-t1c-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemmF16T1cKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: Q4GemmF16T1cKernelIr::V1.canonical_bytes(),
        program: q4_gemm_f16_t1c_program().to_vec(),
    }
}

/// The `Q5_K` sibling, with its own register granule.
fn q5_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q5-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q5GemmF16T1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000a,
        source_bytes: Q5GemmF16T1KernelIr::V1.canonical_bytes(),
        program: q5_gemm_f16_t1_program().to_vec(),
    }
}

/// The flat single-token form walks a step ahead: its highest register is `v197`, so the granule is twenty-four.
fn q6_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmF16T1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: Q6GemmF16T1KernelIr::V1.canonical_bytes(),
        program: q6_gemm_f16_t1_program().to_vec(),
    }
}
/// The tile-column form walks a step ahead: its highest register is `v197`, so the granule is twenty-four.
fn q6_gemm_f16_t1c_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-gemm-f16-t1c-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmF16T1cKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0018,
        source_bytes: Q6GemmF16T1cKernelIr::V1.canonical_bytes(),
        program: q6_gemm_f16_t1c_program().to_vec(),
    }
}

fn q8_gemm_f16_t1_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q8-gemm-f16-t1-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q8GemmF16T1KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000d,
        source_bytes: Q8GemmF16T1KernelIr::V1.canonical_bytes(),
        program: q8_gemm_f16_t1_program().to_vec(),
    }
}

/// The one-token `Q8_0` product with its next stage's loads in flight: highest `v141` (the plain one-token form's
/// `v105`), so the granule is seventeen.
fn q8_gemm_f16_t1_ahead_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q8-gemm-f16-t1-ahead-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q8GemmF16T1AheadKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: Q8GemmF16T1AheadKernelIr::V1.canonical_bytes(),
        program: q8_gemm_f16_t1_ahead_program().to_vec(),
    }
}

/// The micro `Q8_0` tile: highest `v141` since its next super-block's loads go out before this one's are spent
/// (2026-12-18; `v105` when `TF-P02-062` hoisted the super-block), so the granule is seventeen.
fn q8_gemm_f16_t16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q8-gemm-f16-t16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q8GemmF16T16KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0011,
        source_bytes: Q8GemmF16T16KernelIr::V1.canonical_bytes(),
        program: q8_gemm_f16_t16_program().to_vec(),
    }
}

/// The narrow `Q8_0` tile, hoisted like the sixteen-token one (TF-P02-021, eight clients) and prefetching like it
/// (2026-12-18): the granule is eighteen.
fn q8_gemm_f16_t32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q8-gemm-f16-t32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q8GemmF16T32KernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0012,
        source_bytes: Q8GemmF16T32KernelIr::V1.canonical_bytes(),
        program: q8_gemm_f16_t32_program().to_vec(),
    }
}

fn delta_wmma_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-delta-wmma-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DeltaWmmaKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001f,
        source_bytes: DeltaWmmaKernelIr::V1.canonical_bytes(),
        program: delta_wmma_program().to_vec(),
    }
}
/// The gated delta rule of a prompt on the matrix unit near single precision (ADR-0050 amendment of 2026-12-10, plan role delta-rule-product, lossy): every product three bfloat16 products of its operands split in two halves.
fn delta_split_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-delta-split-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DeltaSplitKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: DeltaSplitKernelIr::V1.canonical_bytes(),
        program: delta_split_program().to_vec(),
    }
}

fn delta_chunked_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-delta-chunked-v1",
        kernel_abi_version: 1,
        kernarg_bytes: DeltaChunkedKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_001d,
        source_bytes: DeltaChunkedKernelIr::V1.canonical_bytes(),
        program: delta_chunked_program().to_vec(),
    }
}

fn prefill_quantize_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-prefill-quantize-v1",
        kernel_abi_version: 1,
        kernarg_bytes: PrefillQuantizeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: PrefillQuantizeKernelIr::V1.canonical_bytes(),
        program: prefill_quantize_program().to_vec(),
    }
}

fn q6_gemm_wmma_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-q6-k-gemm-wmma-i8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemmWmmaKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0015,
        source_bytes: Q6GemmWmmaKernelIr::V1.canonical_bytes(),
        program: q6_gemm_wmma_program().to_vec(),
    }
}

fn wmma_rate_f16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-wmma-f16-rate-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 32,
        compute_pgm_rsrc1: 0xe00c_0009,
        source_bytes: WmmaProbeKernelIr::V1.canonical_bytes(),
        program: wmma_rate_f16_program().to_vec(),
    }
}

fn wmma_rate_fp8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-wmma-fp8-rate-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 32,
        compute_pgm_rsrc1: 0xe00c_0009,
        source_bytes: WmmaProbeKernelIr::V1.canonical_bytes(),
        program: wmma_rate_fp8_program().to_vec(),
    }
}

fn wmma_throughput_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-wmma-i8-throughput-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 32,
        compute_pgm_rsrc1: 0xe00c_0009,
        source_bytes: WmmaProbeKernelIr::V1.canonical_bytes(),
        program: wmma_throughput_program().to_vec(),
    }
}

fn wmma_probe_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-wmma-i8-probe-v1",
        kernel_abi_version: 1,
        kernarg_bytes: 32,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: WmmaProbeKernelIr::V1.canonical_bytes(),
        program: wmma_probe_program().to_vec(),
    }
}

fn gated_silu_q8_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-gated-silu-q8-v1",
        kernel_abi_version: 1,
        kernarg_bytes: GatedSiluKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0002,
        source_bytes: GatedSiluKernelIr::V1.canonical_bytes(),
        program: gated_silu_q8_program().to_vec(),
    }
}

fn q4_decode_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-q4-k-decode-v1",
        kernel_abi_version: 1,
        kernarg_bytes: Q4DecodeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: Q4DecodeKernelIr::V1.canonical_bytes(),
        program: q4_decode_program(),
    }
}

fn f32_dot_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-f32-dot-atomic-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F32DotKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: F32DotKernelIr::V1.canonical_bytes(),
        program: f32_dot_program().to_vec(),
    }
}

fn q4_gemv_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-q4-k-gemv-subblock-residual-v12",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemvKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: Q4GemvKernelIr::V1.canonical_bytes(),
        program: q4_gemv_program().to_vec(),
    }
}

fn q4_gemv_wave32_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-q4-k-gemv-subblock-residual-wave32-v12",
        kernel_abi_version: 1,
        kernarg_bytes: Q4GemvKernelIr::V1.kernarg_bytes,
        // **Ninety-six registers where fifty-six would do, and the difference is measured.**
        //
        // The granule is not only a floor, it is the occupancy knob: it decides how many waves a
        // SIMD holds, and this program is one wave to a row of weights read once. Crowding more of
        // them onto a SIMD opens more DRAM pages at a time and the streams start costing each other.
        // `TF-P02-053` swept it on `bielik-7b-Q4_K_M` at a hundred and twenty-eight prompt tokens:
        // `6` gives `107.22 t/s`, `8` gives `107.44`, `11` gives `110.29`, **`12` gives `111.93`**,
        // `14` gives `111.57` and `20` gives `111.20`. The reference on this board is `111.19`.
        compute_pgm_rsrc1: 0xe00c_000c,
        source_bytes: Q4GemvKernelIr::V1.canonical_bytes(),
        program: q4_gemv_wave32_program().to_vec(),
    }
}

fn q6_gemv_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-q6-k-gemv-subblock-residual-v4",
        kernel_abi_version: 1,
        kernarg_bytes: Q6GemvKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0006,
        source_bytes: Q6GemvKernelIr::V1.canonical_bytes(),
        program: q6_gemv_program().to_vec(),
    }
}

fn q8_quantize_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-q8-1-vulkan-layout-experiment",
        kernel_abi_version: 1,
        kernarg_bytes: Q8QuantizeKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0001,
        source_bytes: Q8QuantizeKernelIr::V1.canonical_bytes(),
        program: q8_quantize_program().to_vec(),
    }
}

/// The nucleus sampler holds a double-precision accumulator, a division's six pairs and the
/// group's own registers at once, which is seventy-two of them; the granule above that is ninety-six.
fn nucleus_sampling_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-nucleus-sampling-v1",
        kernel_abi_version: 1,
        kernarg_bytes: NucleusSamplingKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0008,
        source_bytes: NucleusSamplingKernelIr::V1.canonical_bytes(),
        program: nucleus_sampling_program().to_vec(),
    }
}

fn f32_argmax_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-f32-argmax-wave32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: F32ArgmaxKernelIr::V1.kernarg_bytes,
        // forty-eight registers: eight passes of four elements, and the twelve the fold needs
        compute_pgm_rsrc1: 0xe00c_0005,
        source_bytes: F32ArgmaxKernelIr::V1.canonical_bytes(),
        program: f32_argmax_program().to_vec(),
    }
}

/// The greedy pick (ADR-0063): the argmax program's registers, the count and the record above them.
fn argmax_pick_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f32-argmax-pick-wave32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: ArgmaxPickKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0006,
        source_bytes: ArgmaxPickKernelIr::V1.canonical_bytes(),
        program: argmax_pick_program().to_vec(),
    }
}

/// **The W4A8 programs** (ADR-0050 amendment of 2026-11-12): single-precision denormals kept
/// (`FLOAT_DENORM_MODE_32` three), so a subnormal scale, partial or quotient is IEEE's; the granule
/// is each program's register count (`kernel-forge --check` holds it to the source).
/// **The stream engine's programs** (ADR-0068, TF-P02-138 F3b): single-precision denormals kept
/// (`FLOAT_DENORM_MODE_32` three), the granule each program's register count (`kernel-forge --check`
/// holds it to the source).
fn stream_product_bf16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-stream-product-bf16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: StreamKernelIr::PRODUCT_BF16.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_000c,
        source_bytes: StreamKernelIr::PRODUCT_BF16.canonical_bytes(),
        program: stream_product_bf16_program().to_vec(),
    }
}

fn stream_norm_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-stream-norm-v1",
        kernel_abi_version: 1,
        kernarg_bytes: StreamKernelIr::NORM.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_000a,
        source_bytes: StreamKernelIr::NORM.canonical_bytes(),
        program: stream_norm_program().to_vec(),
    }
}

fn stream_ops_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-stream-ops-v1",
        kernel_abi_version: 1,
        kernarg_bytes: StreamKernelIr::OPS.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0003,
        source_bytes: StreamKernelIr::OPS.canonical_bytes(),
        program: stream_ops_program().to_vec(),
    }
}

fn stream_ple_gate_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-stream-ple-gate-v1",
        kernel_abi_version: 1,
        kernarg_bytes: StreamKernelIr::PLE_GATE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0002,
        source_bytes: StreamKernelIr::PLE_GATE.canonical_bytes(),
        program: stream_ple_gate_program().to_vec(),
    }
}

fn stream_ple_conv_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-stream-ple-conv-v1",
        kernel_abi_version: 1,
        kernarg_bytes: StreamKernelIr::PLE_CONV.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0003,
        source_bytes: StreamKernelIr::PLE_CONV.canonical_bytes(),
        program: stream_ple_conv_program().to_vec(),
    }
}

fn stream_attention_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-stream-attention-v1",
        kernel_abi_version: 1,
        kernarg_bytes: StreamKernelIr::ATTENTION.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0018,
        source_bytes: StreamKernelIr::ATTENTION.canonical_bytes(),
        program: stream_attention_program().to_vec(),
    }
}

fn w4a8_quantize_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-q8b32-quantize-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::QUANTIZE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0007,
        source_bytes: W4a8KernelIr::QUANTIZE.canonical_bytes(),
        program: w4a8_quantize_program().to_vec(),
    }
}

fn w4a8_gate_up_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-expert-gate-up-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::GATE_UP.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_000d,
        source_bytes: W4a8KernelIr::GATE_UP.canonical_bytes(),
        program: w4a8_gate_up_program().to_vec(),
    }
}

fn w4a8_down_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-expert-down-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::DOWN.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_000b,
        source_bytes: W4a8KernelIr::DOWN.canonical_bytes(),
        program: w4a8_down_program().to_vec(),
    }
}

fn w4a8_combine_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-expert-combine-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::COMBINE.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0002,
        source_bytes: W4a8KernelIr::COMBINE.canonical_bytes(),
        program: w4a8_combine_program().to_vec(),
    }
}

fn w4a8_silu_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-silu-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::SILU.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0001,
        source_bytes: W4a8KernelIr::SILU.canonical_bytes(),
        program: w4a8_silu_program().to_vec(),
    }
}

fn w4a8_gate_up_wmma_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-expert-gate-up-wmma-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::GATE_UP_WMMA.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001b,
        source_bytes: W4a8KernelIr::GATE_UP_WMMA.canonical_bytes(),
        program: w4a8_gate_up_wmma_program().to_vec(),
    }
}

fn w4a8_gate_up_wmma16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-expert-gate-up-wmma16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::GATE_UP_WMMA16.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0016,
        source_bytes: W4a8KernelIr::GATE_UP_WMMA16.canonical_bytes(),
        program: w4a8_gate_up_wmma16_program().to_vec(),
    }
}

fn w4a8_down_wmma16_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-expert-down-wmma16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::DOWN_WMMA16.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0012,
        source_bytes: W4a8KernelIr::DOWN_WMMA16.canonical_bytes(),
        program: w4a8_down_wmma16_program().to_vec(),
    }
}

fn w4a8_tile_x_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-operand-layout-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::TILE_X.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0002,
        source_bytes: W4a8KernelIr::TILE_X.canonical_bytes(),
        program: w4a8_tile_x_program().to_vec(),
    }
}

fn w4a8_down_wmma_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-w4a8-expert-down-wmma-v1",
        kernel_abi_version: 1,
        kernarg_bytes: W4a8KernelIr::DOWN_WMMA.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_001b,
        source_bytes: W4a8KernelIr::DOWN_WMMA.canonical_bytes(),
        program: w4a8_down_wmma_program().to_vec(),
    }
}

/// The sampled pick (ABI 45 group 42): fifty-six vector registers, and single-precision
/// denormals kept (`FLOAT_DENORM_MODE_32` three), so every weight is the host definition's IEEE
/// arithmetic bit for bit.
fn sampled_pick_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f32-sampled-pick-wave32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SampledPickKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0006,
        source_bytes: SampledPickKernelIr::V1.canonical_bytes(),
        program: sampled_pick_program().to_vec(),
    }
}

/// The speculative pick (ABI 46 group 42): sixty-four vector registers, and single-precision
/// denormals kept (`FLOAT_DENORM_MODE_32` three), so every weight is the host definition's IEEE
/// arithmetic bit for bit.
fn speculative_pick_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-f32-speculative-pick-wave32-v1",
        kernel_abi_version: 1,
        kernarg_bytes: SpeculativePickKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00f_0007,
        source_bytes: SpeculativePickKernelIr::V1.canonical_bytes(),
        program: speculative_pick_program().to_vec(),
    }
}

fn kv_append_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-kv-append-fp16-v1",
        kernel_abi_version: 1,
        kernarg_bytes: KvAppendKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c_0000,
        source_bytes: KvAppendKernelIr::V1.canonical_bytes(),
        program: kv_append_program().to_vec(),
    }
}

fn attention_decode_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-bielik-gqa-decode-fp16-flash-q8-v3",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionDecodeKernelIr::V1.kernarg_bytes,
        // the same shape, at the same numbers, so one loop text serves both programs
        compute_pgm_rsrc1: 0xe00c_000b,
        source_bytes: AttentionDecodeKernelIr::V1.canonical_bytes(),
        program: attention_decode_program().to_vec(),
    }
}

fn spec_for_version(version: &str) -> Result<ModuleSpec, EmitterError> {
    match version {
        "gfx1201-proof-v1" => Ok(proof_spec()),
        "gfx1201-bielik-f32-add-v1" => Ok(f32_add_spec()),
        "gfx1201-bielik-rms-q8-fused-resident-v7" => Ok(rms_sum_spec()),
        "gfx1201-bielik-rms-apply-v1" => Ok(rms_apply_spec()),
        "gfx1201-bielik-rotary-pair-v1" => Ok(rotary_pair_spec()),
        "gfx1201-bielik-gated-silu-v1" => Ok(gated_silu_spec()),
        "gfx1201-bielik-gated-silu-q8-v1" => Ok(gated_silu_q8_spec()),
        "gfx1201-wmma-i8-probe-v1" => Ok(wmma_probe_spec()),
        "gfx1201-wmma-i8-throughput-v1" => Ok(wmma_throughput_spec()),
        "gfx1201-wmma-f16-rate-v1" => Ok(wmma_rate_f16_spec()),
        "gfx1201-wmma-fp8-rate-v1" => Ok(wmma_rate_fp8_spec()),
        "gfx1201-q4-k-gemm-wmma-i8-square-v1" => Ok(q4_gemm_wmma_spec()),
        "gfx1201-q6-k-gemm-wmma-i8-v1" => Ok(q6_gemm_wmma_spec()),
        "gfx1201-prefill-quantize-v1" => Ok(prefill_quantize_spec()),
        "gfx1201-delta-chunked-v1" => Ok(delta_chunked_spec()),
        "gfx1201-delta-wmma-v1" => Ok(delta_wmma_spec()),
        "gfx1201-delta-split-v1" => Ok(delta_split_spec()),
        "gfx1201-q8-gemm-f16-t1-v1" => Ok(q8_gemm_f16_t1_spec()),
        "gfx1201-q8-gemm-f16-t1-ahead-v1" => Ok(q8_gemm_f16_t1_ahead_spec()),
        "gfx1201-q8-gemm-f16-t16-v1" => Ok(q8_gemm_f16_t16_spec()),
        "gfx1201-q8-gemm-f16-t32-v1" => Ok(q8_gemm_f16_t32_spec()),
        "gfx1201-q6-gemm-f16-t1-v1" => Ok(q6_gemm_f16_t1_spec()),
        "gfx1201-q6-gemm-f16-t1c-v1" => Ok(q6_gemm_f16_t1c_spec()),
        "gfx1201-q4-gemm-f16-t1-v1" => Ok(q4_gemm_f16_t1_spec()),
        "gfx1201-q4-gemm-f16-t1c-v1" => Ok(q4_gemm_f16_t1c_spec()),
        "gfx1201-q5-gemm-f16-t1-v1" => Ok(q5_gemm_f16_t1_spec()),
        "gfx1201-q4-gemm-f16-t16-v1" => Ok(q4_gemm_f16_t16_spec()),
        "gfx1201-q4-0-gemm-f16-t16-v1" => Ok(q4_0_gemm_f16_t16_spec()),
        "gfx1201-q4-0-gemm-f16-t1c-v1" => Ok(q4_0_gemm_f16_t1c_spec()),
        "gfx1201-q4-lone-row-v1" => Ok(q4_lone_row_spec()),
        "gfx1201-q4-lone-row-c-v1" => Ok(q4_lone_row_c_spec()),
        "gfx1201-q5-gemm-f16-t16-v1" => Ok(q5_gemm_f16_t16_spec()),
        "gfx1201-q4-gemm-f16-t32-v1" => Ok(q4_gemm_f16_t32_spec()),
        "gfx1201-q4-0-gemm-f16-t32-v1" => Ok(q4_0_gemm_f16_t32_spec()),
        "gfx1201-q5-gemm-f16-t32-v1" => Ok(q5_gemm_f16_t32_spec()),
        "gfx1201-fp4-probe-v1" => Ok(fp4_probe_spec()),
        "gfx1201-int4-dot-probe-v1" => Ok(int4_dot_probe_spec()),
        "gfx1201-kv-pack-int4-v1" => Ok(kv_pack_int4_spec()),
        "gfx1201-kv-pack-nvfp4-v1" => Ok(kv_pack_nvfp4_spec()),
        "gfx1201-fp8-probe-v1" => Ok(fp8_probe_spec()),
        "gfx1201-q6-gemm-f16-t16-v1" => Ok(q6_gemm_f16_t16_spec()),
        "gfx1201-q6-gemm-f16-t32-v1" => Ok(q6_gemm_f16_t32_spec()),
        "gfx1201-attention-wide-v1" => Ok(attention_wide_spec()),
        "gfx1201-attention-wide-indexed-v1" => Ok(attention_wide_indexed_spec()),
        "gfx1201-attention-wide-indexed-kv1-v1" => Ok(attention_wide_indexed_kv1_spec()),
        "gfx1201-attention-wide-int4k-fp8v-v1" => Ok(attention_wide_int4_keys_fp8_values_spec()),
        "gfx1201-attention-wide-tiled-v1" => Ok(attention_wide_tiled_spec()),
        "gfx1201-attention-flash-gemma-sliding-v1" => Ok(attention_flash_gemma_sliding_spec()),
        "gfx1201-attention-flash-gemma-full-v1" => Ok(attention_flash_gemma_full_spec()),
        "gfx1201-gelu-tanh-half-v1" => Ok(gelu_tanh_half_spec()),
        "gfx1201-attention-flash-wide-v1" => Ok(attention_flash_wide_spec()),
        "gfx1201-attention-flash-wide-h12-v1" => Ok(attention_flash_wide_h12_spec()),
        "gfx1201-attention-flash-wide-q8-v1" => Ok(attention_flash_wide_q8_spec()),
        "gfx1201-attention-flash-wide-q4-v1" => Ok(attention_flash_wide_q4_spec()),
        "gfx1201-attention-flash-wide-q16-v1" => Ok(attention_flash_wide_q16_spec()),
        "gfx1201-attention-flash-wide-q16-kv2-v1" => Ok(attention_flash_wide_q16_kv2_spec()),
        "gfx1201-attention-head-rows-q16-kv2-v1" => Ok(attention_head_rows_q16_kv2_spec()),
        "gfx1201-attention-flash-wide-q8-kv1-v1" => Ok(attention_flash_wide_q8_kv1_spec()),
        "gfx1201-attention-head-rows-q8-kv1-v1" => Ok(attention_head_rows_q8_kv1_spec()),
        "gfx1201-attention-flash-wide-h6-v1" => Ok(attention_flash_wide_h6_spec()),
        "gfx1201-attention-wide-grid-v1" => Ok(attention_wide_grid_spec()),
        "gfx1201-attention-flash-wide-grid-v1" => Ok(attention_flash_wide_grid_spec()),
        "gfx1201-attention-flash-wide-grid-h12-v1" => Ok(attention_flash_wide_grid_h12_spec()),
        "gfx1201-attention-flash-wide-grid-h6-v1" => Ok(attention_flash_wide_grid_h6_spec()),
        "gfx1201-attention-grid-merge-v1" => Ok(attention_grid_merge_spec()),
        "gfx1201-attention-flash-h4-v1" => Ok(attention_flash_h4_spec()),
        "gfx1201-attention-flash-h8-v1" => Ok(attention_flash_h8_spec()),
        "gfx1201-attention-flash-h12-v1" => Ok(attention_flash_h12_spec()),
        "gfx1201-attention-flash-h16-v1" => Ok(attention_flash_h16_spec()),
        "gfx1201-attention-decode-fused-h4-v1" => Ok(attention_decode_fused_h4_spec()),
        "gfx1201-attention-decode-fused-h8-v1" => Ok(attention_decode_fused_h8_spec()),
        "gfx1201-attention-decode-fused-h12-v1" => Ok(attention_decode_fused_h12_spec()),
        "gfx1201-attention-decode-fused-h16-v1" => Ok(attention_decode_fused_h16_spec()),
        "gfx1201-attention-decode-rows-h4-v1" => Ok(attention_decode_rows_h4_spec()),
        "gfx1201-attention-decode-rows-h8-v1" => Ok(attention_decode_rows_h8_spec()),
        "gfx1201-attention-decode-rows-h12-v1" => Ok(attention_decode_rows_h12_spec()),
        "gfx1201-attention-decode-rows-h16-v1" => Ok(attention_decode_rows_h16_spec()),
        "gfx1201-kv-append-batched-128-v1" => Ok(kv_append_batched_128_spec()),
        "gfx1201-kv-append-batched-384-v1" => Ok(kv_append_batched_384_spec()),
        "gfx1201-rotary-batched-heads-v1" => Ok(rotary_batched_heads_spec()),
        "gfx1201-attention-flash-fp8-v1" => Ok(attention_flash_fp8_spec()),
        "gfx1201-attention-flash-fp8-h12-v1" => Ok(attention_flash_fp8_h12_spec()),
        "gfx1201-attention-flash-fp8-h6-v1" => Ok(attention_flash_fp8_h6_spec()),
        "gfx1201-attention-flash-fp8-cache-v1" => Ok(attention_flash_fp8_cache_spec()),
        "gfx1201-attention-flash-fp8-cache-h12-v1" => Ok(attention_flash_fp8_cache_h12_spec()),
        "gfx1201-attention-flash-fp8-cache-h6-v1" => Ok(attention_flash_fp8_cache_h6_spec()),
        "gfx1201-mx-activation-fp8-maximum-v1" => Ok(mx_activation_fp8_maximum_spec()),
        "gfx1201-stamp-v1" => Ok(stamp_spec()),
        "gfx1201-prefill-half-mx-v1" => Ok(prefill_half_mx_spec()),
        "gfx1201-silu-half-mx-v1" => Ok(silu_half_mx_spec()),
        "gfx1201-mx-activation-fp8-v1" => Ok(mx_activation_fp8_spec()),
        "gfx1201-rms-fp8-v1" => Ok(rms_fp8_spec()),
        "gfx1201-half-fp8-v1" => Ok(half_fp8_spec()),
        "gfx1201-mxfp4-w4a8-t256-v1" => Ok(mxfp4_w4a8_t256_spec()),
        "gfx1201-q4-0-w4a8-t256-v1" => Ok(q4_0_w4a8_t256_spec()),
        "gfx1201-mlx-affine-q4-w4a8-t256-v1" => Ok(mlx_affine_q4_w4a8_t256_spec()),
        "gfx1201-mxfp4-w4a8-r32-t16-v1" => Ok(mxfp4_w4a8_r32_t16_spec()),
        "gfx1201-mxfp4-w4a8-r64-t16-v1" => Ok(mxfp4_w4a8_r64_t16_spec()),
        "gfx1201-mxfp4-w4a8-r64-t64-v1" => Ok(mxfp4_w4a8_r64_t64_spec()),
        "gfx1201-fp8-channel-activation-v1" => Ok(fp8_channel_activation_spec()),
        "gfx1201-fp8-channel-maximum-v1" => Ok(fp8_channel_maximum_spec()),
        "gfx1201-fp8-channel-t256-v1" => Ok(fp8_channel_t256_spec()),
        "gfx1201-fp8-channel-r32-t16-v1" => Ok(fp8_channel_r32_t16_spec()),
        "gfx1201-fp8-channel-r64-t16-v1" => Ok(fp8_channel_r64_t16_spec()),
        "gfx1201-fp8-channel-r64-t64-v1" => Ok(fp8_channel_r64_t64_spec()),
        "gfx1201-nvfp4-gemm-f16-t256-v1" => Ok(nvfp4_gemm_f16_t256_spec()),
        "gfx1201-attention-fp8-fold-v1" => Ok(attention_fp8_fold_spec()),
        "gfx1201-attention-fp8-v1" => Ok(attention_fp8_spec()),
        "gfx1201-attention-fp8-shared3-v1" => Ok(attention_fp8_shared3_spec()),
        "gfx1201-attention-fp8-shared4-v1" => Ok(attention_fp8_shared4_spec()),
        "gfx1201-attention-fp8-shared5-v1" => Ok(attention_fp8_shared5_spec()),
        "gfx1201-attention-fp8-shared6-v1" => Ok(attention_fp8_shared6_spec()),
        "gfx1201-kv-append-fp8-h128-v1" => Ok(kv_append_fp8_h128_spec()),
        "gfx1201-kv-append-fp8-h128-keys1-v1" => Ok(kv_append_fp8_h128_keys1_spec()),
        "gfx1201-kv-append-fp8-h128-keys2-v1" => Ok(kv_append_fp8_h128_keys2_spec()),
        "gfx1201-kv-append-fp8-h128-keys3-v1" => Ok(kv_append_fp8_h128_keys3_spec()),
        "gfx1201-kv-append-fp8-h128-keys4-v1" => Ok(kv_append_fp8_h128_keys4_spec()),
        "gfx1201-kv-append-fp8-r1024-v1" => Ok(kv_append_fp8_r1024_spec()),
        "gfx1201-kv-append-fp8-r512-v1" => Ok(kv_append_fp8_r512_spec()),
        "gfx1201-kv-append-fp8-r256-v1" => Ok(kv_append_fp8_r256_spec()),
        "gfx1201-attention-flash-wide-int4k-fp8v-v1" => {
            Ok(attention_flash_wide_int4_keys_fp8_values_spec())
        }
        "gfx1201-nano-delta-v1" => Ok(nano_delta_spec()),
        "gfx1201-nano-product-v1" => Ok(nano_product_spec()),
        "gfx1201-nano-grid-product-v1" => Ok(nano_grid_product_spec()),
        "gfx1201-nano-book-product-v1" => Ok(nano_book_product_spec()),
        "gfx1201-nano-tower-norm-v1" => Ok(nano_tower_norm_spec()),
        "gfx1201-nano-tower-norm-rows-v1" => Ok(nano_tower_norm_rows_spec()),
        "gfx1201-nano-tower-turn-v1" => Ok(nano_tower_turn_spec()),
        "gfx1201-nano-tower-attend-v1" => Ok(nano_tower_attend_spec()),
        "gfx1201-nano-tower-gate-v1" => Ok(nano_tower_gate_spec()),
        "gfx1201-nano-tower-gelu-v1" => Ok(nano_tower_gelu_spec()),
        "gfx1201-nano-tower-merge-v1" => Ok(nano_tower_merge_spec()),
        "gfx1201-nano-tower-lines-v1" => Ok(nano_tower_lines_spec()),
        "gfx1201-nano-tower-probe-v1" => Ok(nano_tower_probe_spec()),
        "gfx1201-nano-product-tiles-v1" => Ok(nano_product_tiles_spec()),
        "gfx1201-nano-expert-tiles-v1" => Ok(nano_expert_tiles_spec()),
        "gfx1201-nano-wide-tiles-v1" => Ok(nano_wide_tiles_spec()),
        "gfx1201-nano-int8-quantize-v1" => Ok(nano_int8_quantize_spec()),
        "gfx1201-nano-int8-q8-v1" => Ok(nano_int8_q8_spec()),
        "gfx1201-nano-int8-q8-up-v1" => Ok(nano_int8_q8_up_spec()),
        "gfx1201-nano-int8-mxfp4-v1" => Ok(nano_int8_mxfp4_spec()),
        "gfx1201-nano-int8-mxfp4-up-v1" => Ok(nano_int8_mxfp4_up_spec()),
        "gfx1201-nano-int8-q6k-v1" => Ok(nano_int8_q6k_spec()),
        "gfx1201-nano-int8-q6k-up-v1" => Ok(nano_int8_q6k_up_spec()),
        "gfx1201-nano-int8-iq3s-v1" => Ok(nano_int8_iq3s_spec()),
        "gfx1201-nano-int8-iq3xxs-v1" => Ok(nano_int8_iq3xxs_spec()),
        "gfx1201-nano-int8-q5k-v1" => Ok(nano_int8_q5k_spec()),
        "gfx1201-nano-int8-q5k-up-v1" => Ok(nano_int8_q5k_up_spec()),
        "gfx1201-nano-int8-q4k-v1" => Ok(nano_int8_q4k_spec()),
        "gfx1201-nano-int8-q4k-up-v1" => Ok(nano_int8_q4k_up_spec()),
        "gfx1201-nano-int8-iq4xs-v1" => Ok(nano_int8_iq4xs_spec()),
        "gfx1201-nano-int8-iq4xs-up-v1" => Ok(nano_int8_iq4xs_up_spec()),
        "gfx1201-nano-int8-iq2s-v1" => Ok(nano_int8_iq2s_spec()),
        "gfx1201-nano-int8-iq2xs-v1" => Ok(nano_int8_iq2xs_spec()),
        "gfx1201-nano-int8-iq2xs-up-v1" => Ok(nano_int8_iq2xs_up_spec()),
        "gfx1201-nano-int8-iq2xxs-v1" => Ok(nano_int8_iq2xxs_spec()),
        "gfx1201-nano-int8-iq2xxs-up-v1" => Ok(nano_int8_iq2xxs_up_spec()),
        "gfx1201-nano-int8-iq1s-v1" => Ok(nano_int8_iq1s_spec()),
        "gfx1201-nano-int16-quantize-v1" => Ok(nano_int16_quantize_spec()),
        "gfx1201-nano-int16-q8-v1" => Ok(nano_int16_q8_spec()),
        "gfx1201-nano-int16-q8-up-v1" => Ok(nano_int16_q8_up_spec()),
        "gfx1201-nano-int16-mxfp4-v1" => Ok(nano_int16_mxfp4_spec()),
        "gfx1201-nano-int16-mxfp4-up-v1" => Ok(nano_int16_mxfp4_up_spec()),
        "gfx1201-nano-int8-mxfp4-turned-v1" => Ok(nano_int8_mxfp4_turned_spec()),
        "gfx1201-nano-int16-mxfp4-live-v1" => Ok(nano_int16_mxfp4_live_spec()),
        "gfx1201-nano-int16-mxfp4-picked-v1" => Ok(nano_int16_mxfp4_picked_spec()),
        "gfx1201-nano-int16-q6k-v1" => Ok(nano_int16_q6k_spec()),
        "gfx1201-nano-int16-q6k-up-v1" => Ok(nano_int16_q6k_up_spec()),
        "gfx1201-nano-int16-iq3s-v1" => Ok(nano_int16_iq3s_spec()),
        "gfx1201-nano-int16-iq3xxs-v1" => Ok(nano_int16_iq3xxs_spec()),
        "gfx1201-nano-int16-q5k-v1" => Ok(nano_int16_q5k_spec()),
        "gfx1201-nano-int16-q5k-up-v1" => Ok(nano_int16_q5k_up_spec()),
        "gfx1201-nano-int16-q4k-v1" => Ok(nano_int16_q4k_spec()),
        "gfx1201-nano-int16-q4k-up-v1" => Ok(nano_int16_q4k_up_spec()),
        "gfx1201-nano-int16-iq4xs-v1" => Ok(nano_int16_iq4xs_spec()),
        "gfx1201-nano-int16-iq4xs-up-v1" => Ok(nano_int16_iq4xs_up_spec()),
        "gfx1201-nano-int16-iq2s-v1" => Ok(nano_int16_iq2s_spec()),
        "gfx1201-nano-int16-iq2xs-v1" => Ok(nano_int16_iq2xs_spec()),
        "gfx1201-nano-int16-iq2xs-up-v1" => Ok(nano_int16_iq2xs_up_spec()),
        "gfx1201-nano-int16-iq2xxs-v1" => Ok(nano_int16_iq2xxs_spec()),
        "gfx1201-nano-int16-iq2xxs-up-v1" => Ok(nano_int16_iq2xxs_up_spec()),
        "gfx1201-nano-int16-iq1s-v1" => Ok(nano_int16_iq1s_spec()),
        "gfx1201-nano-rows-visit-v1" => Ok(nano_rows_visit_spec()),
        "gfx1201-nano-rows-combine-v1" => Ok(nano_rows_combine_spec()),
        "gfx1201-nano-rows-join-v1" => Ok(nano_rows_join_spec()),
        "gfx1201-nano-rows-mix-v1" => Ok(nano_rows_mix_spec()),
        "gfx1201-nano-rows-fold-v1" => Ok(nano_rows_fold_spec()),
        "gfx1201-nano-pick-peaks-v1" => Ok(nano_pick_peaks_spec()),
        "gfx1201-nano-pick-greedy-v1" => Ok(nano_pick_greedy_spec()),
        "gfx1201-nano-sample-peak-v1" => Ok(nano_sample_peak_spec()),
        "gfx1201-nano-sample-mass-v1" => Ok(nano_sample_mass_spec()),
        "gfx1201-nano-sample-draw-v1" => Ok(nano_sample_draw_spec()),
        "gfx1201-nano-sample-send-v1" => Ok(nano_sample_send_spec()),
        "gfx1201-nano-step-route-v1" => Ok(nano_step_route_spec()),
        "gfx1201-nano-step-rates-v1" => Ok(nano_step_rates_spec()),
        "gfx1201-nano-step-store-v1" => Ok(nano_step_store_spec()),
        "gfx1201-nano-lone-visit-v1" => Ok(nano_lone_visit_spec()),
        "gfx1201-nano-lone-combine-v1" => Ok(nano_lone_combine_spec()),
        "gfx1201-nano-step-visit-v1" => Ok(nano_step_visit_spec()),
        "gfx1201-nano-step-combine-v1" => Ok(nano_step_combine_spec()),
        "gfx1201-nano-step-mix-v1" => Ok(nano_step_mix_spec()),
        "gfx1201-nano-step-delta-v1" => Ok(nano_step_delta_spec()),
        "gfx1201-nano-step-norm-v1" => Ok(nano_step_norm_spec()),
        "gfx1201-nano-step-order-v1" => Ok(nano_step_order_spec()),
        "gfx1201-nano-step-gather-v1" => Ok(nano_step_gather_spec()),
        "gfx1201-nano-step-embed-q8-v1" => Ok(nano_step_embed_q8_spec()),
        "gfx1201-nano-step-embed-q4k-v1" => Ok(nano_step_embed_q4k_spec()),
        "gfx1201-nano-step-embed-q5k-v1" => Ok(nano_step_embed_q5k_spec()),
        "gfx1201-nano-step-embed-q6k-v1" => Ok(nano_step_embed_q6k_spec()),
        "gfx1201-nano-step-embed-bf16-v1" => Ok(nano_step_embed_bf16_spec()),
        "gfx1201-nano-sparse-norm-v1" => Ok(nano_sparse_norm_spec()),
        "gfx1201-nano-sparse-turn-v1" => Ok(nano_sparse_turn_spec()),
        "gfx1201-nano-sparse-scores-v1" => Ok(nano_sparse_scores_spec()),
        "gfx1201-nano-bf16-grouped-v1" => Ok(nano_bf16_grouped_spec()),
        "gfx1201-nano-bf16-grouped-up-v1" => Ok(nano_bf16_grouped_up_spec()),
        "gfx1201-nano-bf16-expert-v1" => Ok(nano_bf16_expert_spec()),
        "gfx1201-nano-bf16-expert-up-v1" => Ok(nano_bf16_expert_up_spec()),
        "gfx1201-nano-bf16-product-v1" => Ok(nano_bf16_product_spec()),
        "gfx1201-nano-sparse-seek-v1" => Ok(nano_sparse_seek_spec()),
        "gfx1201-nano-sparse-match-v1" => Ok(nano_sparse_match_spec()),
        "gfx1201-nano-sparse-weigh-v1" => Ok(nano_sparse_weigh_spec()),
        "gfx1201-nano-sparse-gather-v1" => Ok(nano_sparse_gather_spec()),
        "gfx1201-nano-sparse-select-v1" => Ok(nano_sparse_select_spec()),
        "gfx1201-nano-sparse-dots-v1" => Ok(nano_sparse_dots_spec()),
        "gfx1201-nano-sparse-shares-v1" => Ok(nano_sparse_shares_spec()),
        "gfx1201-nano-sparse-sums-v1" => Ok(nano_sparse_sums_spec()),
        "gfx1201-nano-sparse-join-v1" => Ok(nano_sparse_join_spec()),
        "gfx1201-nano-head-join-v1" => Ok(nano_head_join_spec()),
        "gfx1201-nano-head-kept-v1" => Ok(nano_head_kept_spec()),
        "gfx1201-nano-unsure-mix-v1" => Ok(nano_unsure_mix_spec()),
        "gfx1201-nano-unsure-delta-v1" => Ok(nano_unsure_delta_spec()),
        "gfx1201-nano-coarse-codes-v1" => Ok(nano_coarse_codes_spec()),
        "gfx1201-nano-coarse-ranks-v1" => Ok(nano_coarse_ranks_spec()),
        "gfx1201-nano-coarse-list-v1" => Ok(nano_coarse_list_spec()),
        "gfx1201-nano-coarse-rows-v1" => Ok(nano_coarse_rows_spec()),
        "gfx1201-nano-coarse-pick-v1" => Ok(nano_coarse_pick_spec()),
        "gfx1201-delta-rule-v1" => Ok(delta_rule_spec()),
        "gfx1201-delta-rule-sigmoid-v1" => Ok(delta_rule_sigmoid_spec()),
        "gfx1201-delta-rule-f16-v1" => Ok(delta_rule_f16_spec()),
        "gfx1201-conv-causal-v1" => Ok(conv_causal_spec()),
        "gfx1201-rotary-partial-v1" => Ok(rotary_partial_spec()),
        "gfx1201-rotary-imrope-v1" => Ok(rotary_imrope_spec()),
        "gfx1201-copy-flat-v1" => Ok(copy_flat_spec()),
        "gfx1201-chain-ids-v1" => Ok(chain_ids_spec()),
        "gfx1201-f32-mask-words-v1" => Ok(mask_words_spec()),
        "gfx1201-copy-list-v1" => Ok(copy_list_spec()),
        "gfx1201-graph-conv-pointwise-v1" => Ok(graph_conv_pointwise_spec()),
        "gfx1201-graph-conv-pointwise-narrow-v1" => Ok(graph_conv_pointwise_narrow_spec()),
        "gfx1201-graph-conv-depthwise3-v1" => Ok(graph_conv_depthwise3_spec()),
        "gfx1201-graph-conv-direct-v1" => Ok(graph_conv_direct_spec()),
        "gfx1201-graph-maxpool-v1" => Ok(graph_maxpool_spec()),
        "gfx1201-graph-resize-nearest-v1" => Ok(graph_resize_nearest_spec()),
        "gfx1201-graph-resize-linear-v1" => Ok(graph_resize_linear_spec()),
        "gfx1201-graph-add-v1" => Ok(graph_add_spec()),
        "gfx1201-graph-unary-v1" => Ok(graph_unary_spec()),
        "gfx1201-graph-copy-strided-v1" => Ok(graph_copy_strided_spec()),
        "gfx1201-graph-batchnorm-v1" => Ok(graph_batchnorm_spec()),
        "gfx1201-graph-global-average-pool-v1" => Ok(graph_global_average_pool_spec()),
        "gfx1201-graph-conv-transpose-v1" => Ok(graph_conv_transpose_spec()),
        "gfx1201-graph-softmax-v1" => Ok(graph_softmax_spec()),
        "gfx1201-graph-matmul-v1" => Ok(graph_matmul_spec()),
        "gfx1201-graph-transcend-v1" => Ok(graph_transcend_spec()),
        "gfx1201-graph-where-v1" => Ok(graph_where_spec()),
        "gfx1201-graph-embedding-v1" => Ok(graph_embedding_spec()),
        "gfx1201-graph-layernorm-v1" => Ok(graph_layernorm_spec()),
        "gfx1201-graph-chain-v1" => Ok(graph_chain_spec()),
        "gfx1201-graph-transpose-tile-v1" => Ok(graph_transpose_tile_spec()),
        "gfx1201-graph-row-pick-v1" => Ok(graph_row_pick_spec()),
        "gfx1201-graph-conv-depthwise-v1" => Ok(graph_conv_depthwise_spec()),
        "gfx1201-graph-conv-pointwise-tile-v1" => Ok(graph_conv_pointwise_tile_spec()),
        "gfx1201-graph-conv-patches-v1" => Ok(graph_conv_patches_spec()),
        "gfx1201-graph-conv-direct-tile-v1" => Ok(graph_conv_direct_tile_spec()),
        "gfx1201-graph-conv-direct-tile-narrow-v1" => Ok(graph_conv_direct_tile_narrow_spec()),
        "gfx1201-graph-conv-direct-tile-strided-v1" => Ok(graph_conv_direct_tile_strided_spec()),
        "gfx1201-graph-conv-direct-tile-strided-narrow-v1" => {
            Ok(graph_conv_direct_tile_strided_narrow_spec())
        }
        "gfx1201-whisper-gemm-w4x4-v1" => Ok(whisper_gemm_w4x4_spec()),
        "gfx1201-whisper-gemm-w4x1-v1" => Ok(whisper_gemm_w4x1_spec()),
        "gfx1201-whisper-layer-norm-v1" => Ok(whisper_layer_norm_spec()),
        "gfx1201-whisper-attention-v1" => Ok(whisper_attention_spec()),
        "gfx1201-whisper-embed-v1" => Ok(whisper_embed_spec()),
        "gfx1201-whisper-kv-store-v1" => Ok(whisper_kv_store_spec()),
        "gfx1201-whisper-flash-v1" => Ok(whisper_flash_spec()),
        "gfx1201-whisper-flash-d80-v1" => Ok(whisper_flash_d80_spec()),
        "gfx1201-whisper-rotary-table-v1" => Ok(whisper_rotary_table_spec()),
        "gfx1201-gemma4-norm-v1" => Ok(gemma4_norm_spec()),
        "gfx1201-gemma4-norm-wide-v1" => Ok(gemma4_norm_wide_spec()),
        "gfx1201-gemma4-head-norm-v1" => Ok(gemma4_head_norm_spec()),
        "gfx1201-muse-glimmer-norm-v1" => Ok(muse_glimmer_norm_spec()),
        "gfx1201-muse-glimmer-head-norm-v1" => Ok(muse_glimmer_head_norm_spec()),
        "gfx1201-muse-glimmer-gate-v1" => Ok(muse_glimmer_gate_spec()),
        "gfx1201-muse-glimmer-attention-sliding-v1" => Ok(muse_glimmer_attention_sliding_spec()),
        "gfx1201-muse-glimmer-attention-full-v1" => Ok(muse_glimmer_attention_full_spec()),
        "gfx1201-muse-glimmer-attention-rank-sliding-v1" => {
            Ok(muse_glimmer_attention_rank_sliding_spec())
        }
        "gfx1201-muse-glimmer-attention-rank-full-v1" => {
            Ok(muse_glimmer_attention_rank_full_spec())
        }
        "gfx1201-gemma4-mxfp4-w4a8-rows-v1" => Ok(gemma4_mxfp4_w4a8_rows_spec()),
        "gfx1201-gemma4-gelu-gate-v1" => Ok(gemma4_gelu_gate_spec()),
        "gfx1201-gemma4-attention-tiled-sliding-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSliding))
        }
        "gfx1201-gemma4-attention-tiled-full-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFull))
        }
        "gfx1201-gemma4-attention-tiled-sliding-kv2-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSlidingKv2))
        }
        "gfx1201-gemma4-attention-tiled-full-kv2-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFullKv2))
        }
        "gfx1201-gemma4-attention-tiled-full-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFullDeep))
        }
        "gfx1201-gemma4-attention-tiled-full-kv2-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFullKv2Deep))
        }
        "gfx1201-gemma4-attention-head-rows-full-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsFullDeep))
        }
        "gfx1201-gemma4-attention-head-rows-full-kv2-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsFullKv2Deep))
        }
        "gfx1201-gemma4-attention-head-rows-spread-full-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsSpreadFullDeep))
        }
        "gfx1201-gemma4-attention-head-rows-spread-full-kv2-deep-v1" => Ok(gemma4_spec(
            Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep,
        )),
        "gfx1201-gemma4-attention-head-rows-full-q16-kv1-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep))
        }
        "gfx1201-gemma4-attention-tiled-full-q16-kv1-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFullQ16Kv1Deep))
        }
        "gfx1201-gemma4-attention-head-rows-spread-full-q16-kv1-deep-v1" => Ok(gemma4_spec(
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep,
        )),
        "gfx1201-gemma4-attention-tiled-sliding-q16-kv8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSlidingQ16Kv8))
        }
        "gfx1201-gemma4-attention-tiled-full-q16-kv1-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFullQ16Kv1))
        }
        "gfx1201-gemma4-attention-grid-sliding-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionGridSliding))
        }
        "gfx1201-gemma4-attention-grid-full-v1" => Ok(gemma4_spec(Gemma4Kernel::AttentionGridFull)),
        "gfx1201-gemma4-attention-grid-sliding-q16-kv8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionGridSlidingQ16Kv8))
        }
        "gfx1201-gemma4-attention-grid-full-q16-kv1-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionGridFullQ16Kv1))
        }
        "gfx1201-gemma4-attention-grid-head-rows-full-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionGridHeadRowsFullDeep))
        }
        "gfx1201-gemma4-attention-grid-tiled-full-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionGridTiledFullDeep))
        }
        "gfx1201-gemma4-attention-grid-head-rows-spread-full-deep-v1" => Ok(gemma4_spec(
            Gemma4Kernel::AttentionGridHeadRowsSpreadFullDeep,
        )),
        "gfx1201-gemma4-attention-grid-head-rows-full-q16-kv1-deep-v1" => Ok(gemma4_spec(
            Gemma4Kernel::AttentionGridHeadRowsFullQ16Kv1Deep,
        )),
        "gfx1201-gemma4-attention-grid-tiled-full-q16-kv1-deep-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionGridTiledFullQ16Kv1Deep))
        }
        "gfx1201-gemma4-attention-grid-head-rows-spread-full-q16-kv1-deep-v1" => Ok(gemma4_spec(
            Gemma4Kernel::AttentionGridHeadRowsSpreadFullQ16Kv1Deep,
        )),
        "gfx1201-gemma4-attention-tiled-sliding-q32-kv16-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSlidingQ32Kv16))
        }
        "gfx1201-gemma4-attention-shared-full-q32-kv4-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionSharedFullQ32Kv4))
        }
        "gfx1201-gemma4-attention-tiled-sliding-q32-kv16-fp8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSlidingQ32Kv16Fp8))
        }
        "gfx1201-gemma4-attention-shared-full-q32-kv4-fp8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8))
        }
        "gfx1201-gemma4-attention-shared-full-q32-kv4-fp8-products-v1" => Ok(gemma4_spec(
            Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products,
        )),
        "gfx1201-gemma4-attention-head-rows-full-q32-kv4-fp8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8))
        }
        "gfx1201-gemma4-attention-tiled-sliding-q16-kv8-fp8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSlidingQ16Kv8Fp8))
        }
        "gfx1201-gemma4-attention-shared-full-q16-kv2-fp8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8))
        }
        "gfx1201-gemma4-attention-head-rows-spread-full-q32-kv4-fp8-v1" => Ok(gemma4_spec(
            Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8,
        )),
        "gfx1201-gemma4-attention-head-rows-full-q32-kv4-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsFullQ32Kv4))
        }
        "gfx1201-gemma4-attention-head-rows-spread-full-q32-kv4-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4))
        }
        "gfx1201-gemma4-attention-head-rows-full-q16-kv2-fp8-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8))
        }
        "gfx1201-gemma4-attention-shared-full-q16-kv2-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionSharedFullQ16Kv2))
        }
        "gfx1201-gemma4-attention-tiled-sliding-q8-kv4-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSlidingQ8Kv4))
        }
        "gfx1201-gemma4-attention-tiled-full-q8-kv1-row1024-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFullQ8Kv1Row1024))
        }
        "gfx1201-gemma4-attention-tiled-sliding-q4-kv1-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledSlidingQ4Kv1))
        }
        "gfx1201-gemma4-attention-tiled-full-q4-kv1-v1" => {
            Ok(gemma4_spec(Gemma4Kernel::AttentionTiledFullQ4Kv1))
        }
        "gfx1201-gemma4-gather-v1" => Ok(gemma4_gather_spec()),
        "gfx1201-gemma4-scale-add-v1" => Ok(gemma4_scale_add_spec()),
        "gfx1201-gemma4-soft-cap-v2" => Ok(gemma4_soft_cap_spec()),
        "gfx1201-gemma4-interleave-v1" => Ok(gemma4_interleave_spec()),
        "gfx1201-q4k-int8-repack-v1" => Ok(q4k_int8_repack_spec()),
        "gfx1201-post-norm-linear-narrow-v1" => Ok(post_norm_linear_narrow_spec()),
        "gfx1201-post-norm-attention-v1" => Ok(post_norm_attention_spec()),
        "gfx1201-post-norm-layer-norm-v1" => Ok(post_norm_layer_norm_spec()),
        "gfx1201-post-norm-linear-scalar-v1" => Ok(post_norm_linear_scalar_spec()),
        "gfx1201-vits-conv-v1" => Ok(vits_conv_spec()),
        "gfx1201-vits-conv-transpose-v1" => Ok(vits_conv_transpose_spec()),
        "gfx1201-vits-layer-norm-v1" => Ok(vits_layer_norm_spec()),
        "gfx1201-vits-pointwise-v1" => Ok(vits_pointwise_spec()),
        "gfx1201-vits-attention-v1" => Ok(vits_attention_spec()),
        "gfx1201-vits-spline-v1" => Ok(vits_spline_spec()),
        "gfx1201-whisper-gemm-w1x1s8-v1" => Ok(whisper_gemm_w1x1s8_spec()),
        "gfx1201-rotary-half-v1" => Ok(rotary_half_spec()),
        "gfx1201-rotary-int4-v1" => Ok(rotary_int4_spec()),
        "gfx1201-elementwise-v1" => Ok(elementwise_spec()),
        "gfx1201-l2-row-v1" => Ok(l2_row_spec()),
        "gfx1201-rms-row-v1" => Ok(rms_row_spec()),
        "gfx1201-rms-row-sigmoid-v1" => Ok(rms_row_sigmoid_spec()),
        "gfx1201-rms-rows-v1" => Ok(rms_rows_spec()),
        "gfx1201-rms-rows-sigmoid-v1" => Ok(rms_rows_sigmoid_spec()),
        "gfx1201-rms-row-wide-v1" => Ok(rms_row_wide_spec()),
        "gfx1201-q8-0-gemm-wmma-f16-v1" => Ok(q8_gemm_f16_spec()),
        "gfx1201-silu-half-v1" => Ok(silu_half_spec()),
        "gfx1201-head-norm-rotary-v1" => Ok(head_norm_rotary_spec()),
        "gfx1201-head-norm-rotary-rows-v1" => Ok(head_norm_rotary_rows_spec()),
        "gfx1201-rotary-pairs-table-v1" => Ok(rotary_pairs_table_spec()),
        "gfx1201-row-mean-v1" => Ok(row_mean_spec()),
        "gfx1201-kv-append-batched-512-v1" => Ok(kv_append_batched_512_spec()),
        "gfx1201-kv-append-batched-512-indexed-v1" => Ok(kv_append_batched_512_indexed_spec()),
        "gfx1201-kv-append-batched-256-indexed-v1" => Ok(kv_append_batched_256_indexed_spec()),
        "gfx1201-kv-append-batched-256-v1" => Ok(kv_append_batched_256_spec()),
        "gfx1201-attention-flash-h64x32-bidirectional-v1" => {
            Ok(attention_flash_h64x32_bidirectional_spec())
        }
        "gfx1201-attention-flash-dflash-v1" => Ok(attention_flash_dflash_spec()),
        "gfx1201-dflash-conv-v1" => Ok(dflash_conv_spec()),
        "gfx1201-attention-flash-dspine-v1" => Ok(attention_flash_dspine_spec()),
        "gfx1201-attention-flash-dspine-seats-v1" => Ok(attention_flash_dspine_seats_spec()),
        "gfx1201-attention-flash-dspine-seats-h16-v1" => {
            Ok(attention_flash_dspine_seats_h16_spec())
        }
        "gfx1201-attention-flash-dspine-seats-h8-v1" => Ok(attention_flash_dspine_seats_h8_spec()),
        "gfx1201-attention-flash-qwen4-dflash-sliding-seats-v1" => {
            Ok(attention_flash_qwen4_dflash_sliding_seats_spec())
        }
        "gfx1201-attention-flash-qwen4-dflash-rank-sliding-seats-v1" => {
            Ok(attention_flash_qwen4_dflash_rank_sliding_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash-sliding-seats-v1" => {
            Ok(attention_flash_gemma4_dflash_sliding_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash-full-seats-v1" => {
            Ok(attention_flash_gemma4_dflash_full_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash-rank-sliding-seats-v1" => {
            Ok(attention_flash_gemma4_dflash_rank_sliding_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash-rank-full-seats-v1" => {
            Ok(attention_flash_gemma4_dflash_rank_full_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash12b-sliding-seats-v1" => {
            Ok(attention_flash_gemma4_dflash12b_sliding_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash12b-full-seats-v1" => {
            Ok(attention_flash_gemma4_dflash12b_full_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash12b-rank-sliding-seats-v1" => {
            Ok(attention_flash_gemma4_dflash12b_rank_sliding_seats_spec())
        }
        "gfx1201-attention-flash-gemma4-dflash12b-rank-full-seats-v1" => {
            Ok(attention_flash_gemma4_dflash12b_rank_full_seats_spec())
        }
        "gfx1201-attention-flash-muse-dflash-seats-v1" => {
            Ok(attention_flash_muse_dflash_seats_spec())
        }
        "gfx1201-attention-flash-muse-dflash-rank-seats-v1" => {
            Ok(attention_flash_muse_dflash_rank_seats_spec())
        }
        "gfx1201-dspine-row-scale-v1" => Ok(dspine_row_scale_spec()),
        "gfx1201-dspine-message-v1" => Ok(dspine_message_spec()),
        "gfx1201-dspine-finish-v1" => Ok(dspine_finish_spec()),
        "gfx1201-dspine-rank-sum-v1" => Ok(dspine_rank_sum_spec()),
        "gfx1201-dspine-resolve-v1" => Ok(dspine_resolve_spec()),
        "gfx1201-f32-top16-v1" => Ok(f32_top16_spec()),
        "gfx1201-half-flat-v1" => Ok(half_flat_spec()),
        "gfx1201-q8-gemv-f16-v1" => Ok(q8_gemv_f16_spec()),
        "gfx1201-q4-gemv-f16-v1" => Ok(q4_gemv_f16_spec()),
        "gfx1201-q4-gemv-f16-c2-v1" => Ok(q4_gemv_f16_c2_spec()),
        "gfx1201-bielik-q4-k-gemv-subblock-wave32-c2-v1" => Ok(q4_gemv_c2_spec()),
        "gfx1201-silu-half-flat-v1" => Ok(silu_half_flat_spec()),
        "gfx1201-silu-half-flat-mx-v1" => Ok(silu_half_flat_mx_spec()),
        "gfx1201-half-flat-mx-v1" => Ok(half_flat_mx_spec()),
        "gfx1201-head-norm-rotary-fp8-v1" => Ok(head_norm_rotary_fp8_spec()),
        "gfx1201-sigmoid-gate-half-mx-v1" => Ok(sigmoid_gate_half_mx_spec()),
        "gfx1201-attention-decode-fused-fp8-v1" => Ok(attention_decode_fused_fp8_spec()),
        "gfx1201-attention-decode-fused-fp8-h4-v1" => Ok(attention_decode_fused_fp8_h4_spec()),
        "gfx1201-attention-decode-fused-fp8-h8-v1" => Ok(attention_decode_fused_fp8_h8_spec()),
        "gfx1201-attention-decode-fused-fp8-h12-v1" => Ok(attention_decode_fused_fp8_h12_spec()),
        "gfx1201-attention-decode-fused-fp8-h16-v1" => Ok(attention_decode_fused_fp8_h16_spec()),
        "gfx1201-attention-decode-fused-v1" => Ok(attention_decode_fused_spec()),
        "gfx1201-attention-decode-rows-fp8-v1" => Ok(attention_decode_rows_fp8_spec()),
        "gfx1201-attention-decode-rows-fp8-h4-v1" => Ok(attention_decode_rows_fp8_h4_spec()),
        "gfx1201-attention-decode-rows-fp8-h8-v1" => Ok(attention_decode_rows_fp8_h8_spec()),
        "gfx1201-attention-decode-rows-fp8-h12-v1" => Ok(attention_decode_rows_fp8_h12_spec()),
        "gfx1201-attention-decode-rows-fp8-h16-v1" => Ok(attention_decode_rows_fp8_h16_spec()),
        "gfx1201-attention-decode-rows-v1" => Ok(attention_decode_rows_spec()),
        "gfx1201-attention-wide-rows-v1" => Ok(attention_wide_rows_spec()),
        "gfx1201-attention-decode-int4k-v1" => Ok(attention_decode_int4_keys_spec()),
        "gfx1201-kv-append-batched-int4-keys-v1" => Ok(kv_append_batched_int4_keys_spec()),
        "gfx1201-kv-append-batched-int4k-fp8v-v1" => {
            Ok(kv_append_batched_int4_keys_fp8_values_spec())
        }
        "gfx1201-wmma-probe-iu4-v1" => Ok(wmma_probe_iu4_spec()),
        "gfx1201-wmma-probe-fp8-v1" => Ok(wmma_probe_fp8_spec()),
        "gfx1201-fp8-decode-probe-v1" => Ok(fp8_decode_probe_spec()),
        "gfx1201-attention-decode-int4k-fp8v-v1" => {
            Ok(attention_decode_int4_keys_fp8_values_spec())
        }
        "gfx1201-attention-flash-int4-keys-v1" => Ok(attention_flash_int4_keys_spec()),
        "gfx1201-attention-flash-fp8k-fp8v-v1" => Ok(attention_flash_fp8_keys_fp8_values_spec()),
        "gfx1201-attention-flash-fp8k-fp8v-h4-v1" => {
            Ok(attention_flash_fp8_keys_fp8_values_h4_spec())
        }
        "gfx1201-attention-flash-fp8k-fp8v-h8-v1" => {
            Ok(attention_flash_fp8_keys_fp8_values_h8_spec())
        }
        "gfx1201-attention-flash-fp8k-fp8v-h12-v1" => {
            Ok(attention_flash_fp8_keys_fp8_values_h12_spec())
        }
        "gfx1201-attention-flash-fp8k-fp8v-h16-v1" => {
            Ok(attention_flash_fp8_keys_fp8_values_h16_spec())
        }
        "gfx1201-attention-flash-int4k-fp8v-v1" => Ok(attention_flash_int4_keys_fp8_values_spec()),
        "gfx1201-embed-gather-v1" => Ok(embed_gather_spec()),
        "gfx1201-nvfp4-gemm-f16-v1" => Ok(nvfp4_gemm_f16_spec()),
        "gfx1201-nvfp4-gemm-f16-t1-v1" => Ok(nvfp4_gemm_f16_t1_spec()),
        "gfx1201-nvfp4-gemm-f16-t16-v1" => Ok(nvfp4_gemm_f16_t16_spec()),
        "gfx1201-mxfp4-fp8-cost-probe-v1" => Ok(mxfp4_fp8_cost_probe_spec()),
        "gfx1201-mxfp4-gemm-f16-v1" => Ok(mxfp4_gemm_f16_spec()),
        "gfx1201-mxfp4-gemm-f16-t48-v1" => Ok(mxfp4_gemm_f16_t48_spec()),
        "gfx1201-mxfp4-gemm-f16-t1-v1" => Ok(mxfp4_gemm_f16_t1_spec()),
        "gfx1201-mxfp4-gemm-f16-t16-v1" => Ok(mxfp4_gemm_f16_t16_spec()),
        "gfx1201-mxfp4-gemm-f16-t16-glu-v1" => Ok(mxfp4_gemm_f16_t16_glu_spec()),
        "gfx1201-mxfp4-gemm-f16-t64-glu-v1" => Ok(mxfp4_gemm_f16_t64_glu_spec()),
        "gfx1201-bf16-rerank-v1" => Ok(bf16_rerank_spec()),
        "gfx1201-q6-rerank-v1" => Ok(q6_rerank_spec()),
        "gfx1201-mxfp4-gemm-f16-t32-v1" => Ok(mxfp4_gemm_f16_t32_spec()),
        "gfx1201-mxfp4-gemm-f16-t256-v1" => Ok(mxfp4_gemm_f16_t256_spec()),
        "gfx1201-mxfp4-gemm-f16-t64-v1" => Ok(mxfp4_gemm_f16_t64_spec()),
        "gfx1201-mxfp4-gemm-f16-t256-glu-v1" => Ok(mxfp4_gemm_f16_t256_glu_spec()),
        "gfx1201-mx-quantize-half-v1" => Ok(mx_quantize_half_spec()),
        "gfx1201-fp8-quantize-half-v1" => Ok(fp8_quantize_half_spec()),
        "gfx1201-silu-half-flat-fp8-v1" => Ok(silu_half_flat_fp8_spec()),
        "gfx1201-bf16-gemm-f16-v1" => Ok(bf16_gemm_f16_spec()),
        "gfx1201-f16-gemm-f16-v1" => Ok(f16_gemm_f16_spec()),
        "gfx1201-bf16-gemm-f16-t1-v1" => Ok(bf16_gemm_f16_t1_spec()),
        "gfx1201-bf16-gemm-f16-t16-v1" => Ok(bf16_gemm_f16_t16_spec()),
        "gfx1201-f16-gemm-f16-t16-v1" => Ok(f16_gemm_f16_t16_spec()),
        "gfx1201-f16-gemm-f16-t128-v1" => Ok(f16_gemm_f16_t128_spec()),
        "gfx1201-bf16-gemm-f16-t32-v1" => Ok(bf16_gemm_f16_t32_spec()),
        "gfx1201-f16-gemm-f16-t32-v1" => Ok(f16_gemm_f16_t32_spec()),
        "gfx1201-embed-gather-bf16-v1" => Ok(embed_gather_bf16_spec()),
        "gfx1201-nvfp4-gemm-f16-t32-v1" => Ok(nvfp4_gemm_f16_t32_spec()),
        "gfx1201-embed-gather-q8-v1" => Ok(embed_gather_q8_spec()),
        "gfx1201-embed-gather-q4-v1" => Ok(embed_gather_q4_spec()),
        "gfx1201-embed-gather-q5-v1" => Ok(embed_gather_q5_spec()),
        "gfx1201-embed-gather-q6-v1" => Ok(embed_gather_q6_spec()),
        "gfx1201-mlx-affine-q2-gemm-f16-v1" => Ok(mlx_affine_q2_gemm_f16_spec()),
        "gfx1201-mlx-affine-q2-gemm-f16-t32-v1" => Ok(mlx_affine_q2_gemm_f16_t32_spec()),
        "gfx1201-mlx-affine-q2-gemm-f16-t16-v1" => Ok(mlx_affine_q2_gemm_f16_t16_spec()),
        "gfx1201-mlx-affine-q2-gemm-f16-t1-v1" => Ok(mlx_affine_q2_gemm_f16_t1_spec()),
        "gfx1201-mlx-affine-q3-gemm-f16-v1" => Ok(mlx_affine_q3_gemm_f16_spec()),
        "gfx1201-mlx-affine-q3-gemm-f16-t32-v1" => Ok(mlx_affine_q3_gemm_f16_t32_spec()),
        "gfx1201-mlx-affine-q3-gemm-f16-t16-v1" => Ok(mlx_affine_q3_gemm_f16_t16_spec()),
        "gfx1201-mlx-affine-q3-gemm-f16-t1-v1" => Ok(mlx_affine_q3_gemm_f16_t1_spec()),
        "gfx1201-mlx-affine-q4-gemm-f16-v1" => Ok(mlx_affine_q4_gemm_f16_spec()),
        "gfx1201-mlx-affine-q4-gemm-f16-t32-v1" => Ok(mlx_affine_q4_gemm_f16_t32_spec()),
        "gfx1201-mlx-affine-q4-gemm-f16-t16-v1" => Ok(mlx_affine_q4_gemm_f16_t16_spec()),
        "gfx1201-q4k-step-gemm-f16-v1" => Ok(q4k_step_gemm_f16_spec()),
        "gfx1201-q4k-step-gemm-f16-t32-v1" => Ok(q4k_step_gemm_f16_t32_spec()),
        "gfx1201-q4k-step-gemm-f16-t16-v1" => Ok(q4k_step_gemm_f16_t16_spec()),
        "gfx1201-q4k-int8-quantize-v1" => Ok(q4k_int8_quantize_spec()),
        "gfx1201-q4k-int8-d16-v1" => Ok(q4k_int8_d16_spec()),
        "gfx1201-q4k-int8-compact-v1" => Ok(q4k_int8_compact_spec()),
        "gfx1201-q4k-int8-t32-v1" => Ok(q4k_int8_t32_spec()),
        "gfx1201-q4k-int8-c32-v1" => Ok(q4k_int8_c32_spec()),
        "gfx1201-q4k-int8-t64-v1" => Ok(q4k_int8_t64_spec()),
        "gfx1201-q4k-int8-c64-v1" => Ok(q4k_int8_c64_spec()),
        "gfx1201-q4k-int8-t128-v1" => Ok(q4k_int8_t128_spec()),
        "gfx1201-q4k-int8-c128-v1" => Ok(q4k_int8_c128_spec()),
        "gfx1201-mlx-affine-q4-gemm-f16-t1-v1" => Ok(mlx_affine_q4_gemm_f16_t1_spec()),
        "gfx1201-mlx-affine-q4-gemm-f16-t1c-v1" => Ok(mlx_affine_q4_gemm_f16_t1c_spec()),
        "gfx1201-mlx-affine-q5-gemm-f16-v1" => Ok(mlx_affine_q5_gemm_f16_spec()),
        "gfx1201-mlx-affine-q5-gemm-f16-t32-v1" => Ok(mlx_affine_q5_gemm_f16_t32_spec()),
        "gfx1201-mlx-affine-q5-gemm-f16-t16-v1" => Ok(mlx_affine_q5_gemm_f16_t16_spec()),
        "gfx1201-mlx-affine-q5-gemm-f16-t1-v1" => Ok(mlx_affine_q5_gemm_f16_t1_spec()),
        "gfx1201-mlx-affine-q6-gemm-f16-v1" => Ok(mlx_affine_q6_gemm_f16_spec()),
        "gfx1201-mlx-affine-q6-gemm-f16-t32-v1" => Ok(mlx_affine_q6_gemm_f16_t32_spec()),
        "gfx1201-mlx-affine-q6-gemm-f16-t16-v1" => Ok(mlx_affine_q6_gemm_f16_t16_spec()),
        "gfx1201-mlx-affine-q6-gemm-f16-t1-v1" => Ok(mlx_affine_q6_gemm_f16_t1_spec()),
        "gfx1201-mlx-affine-q8-gemm-f16-v1" => Ok(mlx_affine_q8_gemm_f16_spec()),
        "gfx1201-mlx-affine-q8-gemm-f16-t32-v1" => Ok(mlx_affine_q8_gemm_f16_t32_spec()),
        "gfx1201-mlx-affine-q8-gemm-f16-t16-v1" => Ok(mlx_affine_q8_gemm_f16_t16_spec()),
        "gfx1201-mlx-affine-q8-gemm-f16-t1-v1" => Ok(mlx_affine_q8_gemm_f16_t1_spec()),
        "gfx1201-mlx-affine-q8-gemm-f16-t1c-v1" => Ok(mlx_affine_q8_gemm_f16_t1c_spec()),
        "gfx1201-mlx-affine-gather-v1" => Ok(mlx_affine_gather_spec()),
        "gfx1201-attention-flash-h128-v1" => Ok(attention_flash_h128_spec()),
        "gfx1201-attention-flash-h128x32-v1" => Ok(attention_flash_h128x32_spec()),
        "gfx1201-attention-flash-h128x32-h16-v1" => Ok(attention_flash_h128x32_h16_spec()),
        "gfx1201-attention-flash-h128x32-h8-v1" => Ok(attention_flash_h128x32_h8_spec()),
        "gfx1201-attention-flash-mha128-v1" => Ok(attention_flash_mha128_spec()),
        "gfx1201-kv-append-batched-2048-v1" => Ok(kv_append_batched_2048_spec()),
        "gfx1201-attention-decode-mha128-v1" => Ok(attention_decode_mha128_spec()),
        "gfx1201-attention-decode-rows-mha128-v1" => Ok(attention_decode_rows_mha128_spec()),
        "gfx1201-attention-flash-mha128-h4-v1" => Ok(attention_flash_mha128_h4_spec()),
        "gfx1201-attention-flash-mha128-h8-v1" => Ok(attention_flash_mha128_h8_spec()),
        "gfx1201-attention-decode-mha128-h4-v1" => Ok(attention_decode_mha128_h4_spec()),
        "gfx1201-attention-decode-mha128-h8-v1" => Ok(attention_decode_mha128_h8_spec()),
        "gfx1201-attention-decode-rows-mha128-h4-v1" => Ok(attention_decode_rows_mha128_h4_spec()),
        "gfx1201-attention-decode-rows-mha128-h8-v1" => Ok(attention_decode_rows_mha128_h8_spec()),
        "gfx1201-copy-columns-v1" => Ok(copy_columns_spec()),
        "gfx1201-exchange-flags-v1" => Ok(exchange_flags_spec()),
        "gfx1201-sync-probe-v1" => Ok(sync_probe_spec()),
        "gfx1201-vox-ops-v1" => Ok(vox_ops_spec()),
        "gfx1201-attention-flash-vox-seats-v1" => Ok(attention_flash_vox_seats_spec()),
        "gfx1201-attention-flash-vox-bidirectional-seats-v1" => {
            Ok(attention_flash_vox_bidirectional_seats_spec())
        }
        "gfx1201-phase-exchange-flags-v1" => Ok(phase_exchange_flags_spec()),
        "gfx1201-phases-v1" => Ok(phases_spec()),
        "gfx1201-phase-q8-gemm-f16-t1-v1" => Ok(phase_q8_gemm_f16_t1_spec()),
        "gfx1201-phase-stream-norm-v1" => Ok(phase_stream_norm_spec()),
        "gfx1201-phase-bf16-gemm-f16-t1-v1" => Ok(phase_bf16_gemm_f16_t1_spec()),
        "gfx1201-phase-conv-causal-v1" => Ok(phase_conv_causal_spec()),
        "gfx1201-phase-prefetch-lines-v1" => Ok(phase_prefetch_lines_spec()),
        "gfx1201-phase-elementwise-v1" => Ok(phase_elementwise_spec()),
        "gfx1201-prefetch-lines-v1" => Ok(prefetch_lines_spec()),
        "gfx1201-phase-moe-route-partials-e256-v1" => Ok(phase_moe_route_partials_e256_spec()),
        "gfx1201-phase-moe-route-e256-shared-v1" => Ok(phase_moe_route_e256_shared_spec()),
        "gfx1201-phase-q4-gemm-f16-experts-glu-t1-v1" => {
            Ok(phase_q4_gemm_f16_experts_glu_t1_spec())
        }
        "gfx1201-phase-q4-gemm-f16-experts-t1-v1" => Ok(phase_q4_gemm_f16_experts_t1_spec()),
        "gfx1201-moe-route-v1" => Ok(moe_route_spec()),
        "gfx1201-moe-route-e256-shared-v1" => Ok(moe_route_e256_shared_spec()),
        "gfx1201-moe-route-partials-e256-v1" => Ok(moe_route_partials_e256_spec()),
        "gfx1201-moe-route-partials-e256-rows-v1" => Ok(moe_route_partials_e256_rows_spec()),
        "gfx1201-moe-group-v1" => Ok(moe_group_spec()),
        "gfx1201-moe-group-e256-v1" => Ok(moe_group_e256_spec()),
        "gfx1201-qsa-index-select-v1" => Ok(qsa_index_select_spec()),
        "gfx1201-qsa-index-scores-v1" => Ok(qsa_index_scores_spec()),
        "gfx1201-qsa-index-prep-v1" => Ok(qsa_index_prep_spec()),
        "gfx1201-moe-gather-half-v1" => Ok(moe_gather_half_spec()),
        "gfx1201-q4-gemm-f16-experts-v1" => Ok(q4_gemm_f16_experts_spec()),
        "gfx1201-q4-gemm-f16-experts-t1-v1" => Ok(q4_gemm_f16_experts_t1_spec()),
        "gfx1201-q4-gemm-f16-experts-glu-v1" => Ok(q4_gemm_f16_experts_glu_spec()),
        "gfx1201-q4-gemm-f16-experts-glu-t1-v1" => Ok(q4_gemm_f16_experts_glu_t1_spec()),
        "gfx1201-q6-gemm-f16-experts-v1" => Ok(q6_gemm_f16_experts_spec()),
        "gfx1201-moe-combine-v1" => Ok(moe_combine_spec()),
        "gfx1201-attention-flash-v1" => Ok(attention_flash_spec()),
        "gfx1201-tr-probe-v1" => Ok(tr_probe_spec()),
        "gfx1201-attention-prefill-v2" => Ok(attention_prefill_spec()),
        "gfx1201-kv-append-batched-v1" => Ok(kv_append_batched_spec()),
        "gfx1201-rotary-batched-v1" => Ok(rotary_batched_spec()),
        "gfx1201-prefill-half-v1" => Ok(prefill_half_spec()),
        "gfx1201-q6-k-gemm-wmma-f16-v1" => Ok(q6_gemm_f16_spec()),
        "gfx1201-q6-gemm-f16-t48-v1" => Ok(q6_gemm_f16_t48_spec()),
        "gfx1201-q4-k-gemm-wmma-f16-v1" => Ok(q4_gemm_f16_spec()),
        "gfx1201-q4-gemm-f16-t48-v1" => Ok(q4_gemm_f16_t48_spec()),
        "gfx1201-q4-0-gemm-f16-v1" => Ok(q4_0_gemm_f16_spec()),
        "gfx1201-q4-0-gemm-f16-t48-v1" => Ok(q4_0_gemm_f16_t48_spec()),
        "gfx1201-q4-0-gemm-f16-t128-v1" => Ok(q4_0_gemm_f16_t128_spec()),
        "gfx1201-q5-k-gemm-wmma-f16-v1" => Ok(q5_gemm_f16_spec()),
        "gfx1201-q5-gemm-f16-t48-v1" => Ok(q5_gemm_f16_t48_spec()),
        "gfx1201-wmma-f16-probe-v1" => Ok(wmma_probe_f16_spec()),
        "gfx1201-rms-batched-v1" => Ok(rms_batched_spec()),
        "gfx1201-bielik-q4-k-decode-v1" => Ok(q4_decode_spec()),
        "gfx1201-bielik-f32-dot-atomic-v1" => Ok(f32_dot_spec()),
        "gfx1201-bielik-q4-k-gemv-subblock-residual-v12" => Ok(q4_gemv_spec()),
        "gfx1201-bielik-q4-k-gemv-subblock-residual-wave32-v12" => Ok(q4_gemv_wave32_spec()),
        "gfx1201-bielik-q6-k-gemv-subblock-residual-v4" => Ok(q6_gemv_spec()),
        "gfx1201-bielik-q8-1-vulkan-layout-experiment" => Ok(q8_quantize_spec()),
        "gfx1201-bielik-f32-argmax-wave32-v1" => Ok(f32_argmax_spec()),
        "gfx1201-f32-argmax-pick-wave32-v1" => Ok(argmax_pick_spec()),
        "gfx1201-f32-sampled-pick-wave32-v1" => Ok(sampled_pick_spec()),
        "gfx1201-f32-speculative-pick-wave32-v1" => Ok(speculative_pick_spec()),
        "gfx1201-stream-product-bf16-v1" => Ok(stream_product_bf16_spec()),
        "gfx1201-stream-norm-v1" => Ok(stream_norm_spec()),
        "gfx1201-stream-ops-v1" => Ok(stream_ops_spec()),
        "gfx1201-stream-ple-gate-v1" => Ok(stream_ple_gate_spec()),
        "gfx1201-stream-ple-conv-v1" => Ok(stream_ple_conv_spec()),
        "gfx1201-stream-attention-v1" => Ok(stream_attention_spec()),
        "gfx1201-w4a8-q8b32-quantize-v1" => Ok(w4a8_quantize_spec()),
        "gfx1201-w4a8-expert-gate-up-v1" => Ok(w4a8_gate_up_spec()),
        "gfx1201-w4a8-expert-down-v1" => Ok(w4a8_down_spec()),
        "gfx1201-w4a8-expert-combine-v1" => Ok(w4a8_combine_spec()),
        "gfx1201-w4a8-silu-v1" => Ok(w4a8_silu_spec()),
        "gfx1201-w4a8-expert-gate-up-wmma-v1" => Ok(w4a8_gate_up_wmma_spec()),
        "gfx1201-w4a8-expert-down-wmma-v1" => Ok(w4a8_down_wmma_spec()),
        "gfx1201-w4a8-operand-layout-v1" => Ok(w4a8_tile_x_spec()),
        "gfx1201-w4a8-expert-gate-up-wmma16-v1" => Ok(w4a8_gate_up_wmma16_spec()),
        "gfx1201-w4a8-expert-down-wmma16-v1" => Ok(w4a8_down_wmma16_spec()),
        "gfx1201-nucleus-sampling-v1" => Ok(nucleus_sampling_spec()),
        "gfx1201-bielik-kv-append-fp16-v1" => Ok(kv_append_spec()),
        "gfx1201-bielik-gqa-decode-fp16-flash-q8-v3" => Ok(attention_decode_spec()),
        _ => Err(EmitterError::ArtifactInvalid),
    }
}

/// The third resource word of a program of so many bytes: how much of its code a card has at hand before a wave starts, in
/// steps of 128 bytes. A wave that has to fetch its code line by line stands still for longer than it computes where a pass
/// has few waves. The eight bits hold nearly a whole module.
fn compute_pgm_rsrc3(code_bytes: usize) -> u32 {
    let steps = code_bytes.div_ceil(128).min(0xff);
    (steps as u32) << 4
}

fn kernel_descriptor(
    kernarg_bytes: u16,
    entry_offset: i64,
    compute_pgm_rsrc1: u32,
    code_bytes: usize,
    wavefront_size32: bool,
) -> KernelDescriptor {
    let compute_pgm_rsrc3 = compute_pgm_rsrc3(code_bytes);
    if wavefront_size32 {
        KernelDescriptor::gfx1201(
            u32::from(kernarg_bytes),
            entry_offset,
            compute_pgm_rsrc1,
            0x0000_0084,
            compute_pgm_rsrc3,
        )
    } else {
        KernelDescriptor::gfx1201_wave64(
            u32::from(kernarg_bytes),
            entry_offset,
            compute_pgm_rsrc1,
            0x0000_0084,
            compute_pgm_rsrc3,
        )
    }
}

const fn proof_relocation() -> RelocationRecord {
    RelocationRecord {
        kind: RelocationKind::DescriptorCodeEntryS64,
        patch_offset: (DESCRIPTOR_OFFSET + 16) as u64,
        base_offset: DESCRIPTOR_OFFSET as u64,
        target_offset: CODE_OFFSET as u64,
    }
}

fn apply_relocation(image: &mut [u8], relocation: RelocationRecord) -> Result<(), EmitterError> {
    let patch = usize::try_from(relocation.patch_offset)
        .map_err(|_| EmitterError::RelocationOutOfBounds)?;
    if patch.checked_add(8).is_none_or(|end| end > image.len()) {
        return Err(EmitterError::RelocationOutOfBounds);
    }
    if !relocation.target_offset.is_multiple_of(256) || !relocation.base_offset.is_multiple_of(64) {
        return Err(EmitterError::RelocationAlignment);
    }
    let relative = i64::try_from(relocation.target_offset)
        .ok()
        .and_then(|target| {
            i64::try_from(relocation.base_offset)
                .ok()
                .and_then(|base| target.checked_sub(base))
        })
        .ok_or(EmitterError::RelocationOutOfBounds)?;
    image[patch..patch + 8].copy_from_slice(&relative.to_le_bytes());
    Ok(())
}

fn write_elf_header(image: &mut [u8]) {
    image[0..4].copy_from_slice(b"\x7fELF");
    image[4] = 2;
    image[5] = 1;
    image[6] = 1;
    image[7] = 64;
    image[8] = 4;
    write_u16(image, 16, 3);
    write_u16(image, 18, 224);
    write_u32(image, 20, 1);
    write_u64(image, 32, 64);
    write_u32(image, 48, 0x4e);
    write_u16(image, 52, 64);
    write_u16(image, 54, 56);
    write_u16(image, 56, 1);
    write_u16(image, 58, 64);
}

fn write_program_header(image: &mut [u8]) {
    let offset = 64;
    write_u32(image, offset, 1);
    write_u32(image, offset + 4, 5);
    write_u64(image, offset + 32, IMAGE_BYTES as u64);
    write_u64(image, offset + 40, IMAGE_BYTES as u64);
    write_u64(image, offset + 48, 4096);
}

fn validate_program_header(image: &[u8]) -> Result<(), EmitterError> {
    if read_u32(image, 64) != 1
        || read_u32(image, 68) != 5
        || read_u64(image, 96) != IMAGE_BYTES as u64
        || read_u64(image, 104) != IMAGE_BYTES as u64
        || read_u64(image, 112) != 4096
    {
        return Err(EmitterError::ArtifactInvalid);
    }
    Ok(())
}

fn write_u16(output: &mut [u8], offset: usize, value: u16) {
    output[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

fn write_u32(output: &mut [u8], offset: usize, value: u32) {
    output[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn write_u64(output: &mut [u8], offset: usize, value: u64) {
    output[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn read_u32(input: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(input[offset..offset + 4].try_into().unwrap())
}

fn read_u64(input: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(input[offset..offset + 8].try_into().unwrap())
}

pub(super) fn build_attention_flash_gemma_sliding(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_gemma_sliding_spec())
}
fn attention_flash_gemma_sliding_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma-sliding-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashGemmaSlidingKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c001f,
        source_bytes: AttentionFlashGemmaSlidingKernelIr::V1.canonical_bytes(),
        program: attention_flash_gemma_sliding_program().to_vec(),
    }
}

pub(super) fn build_attention_flash_gemma_full(
    emitter: Emitter,
) -> Result<NativeModule, EmitterError> {
    build(emitter, attention_flash_gemma_full_spec())
}
fn attention_flash_gemma_full_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-attention-flash-gemma-full-v1",
        kernel_abi_version: 1,
        kernarg_bytes: AttentionFlashGemmaFullKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c001f,
        source_bytes: AttentionFlashGemmaFullKernelIr::V1.canonical_bytes(),
        program: attention_flash_gemma_full_program().to_vec(),
    }
}

pub(super) fn build_gelu_tanh_half(emitter: Emitter) -> Result<NativeModule, EmitterError> {
    build(emitter, gelu_tanh_half_spec())
}
fn gelu_tanh_half_spec() -> ModuleSpec {
    ModuleSpec {
        instruction_set_version: "gfx1201-gelu-tanh-half-v1",
        kernel_abi_version: 1,
        kernarg_bytes: GeluTanhHalfKernelIr::V1.kernarg_bytes,
        compute_pgm_rsrc1: 0xe00c0005,
        source_bytes: GeluTanhHalfKernelIr::V1.canonical_bytes(),
        program: gelu_tanh_half_program().to_vec(),
    }
}

#[cfg(test)]
mod tests {
    /// **The FP8-cache prompt attention declares the registers its source names** (TF-P02-095
    /// S23): granule 29 is 240 registers a lane, kernel-forge's `REGISTERS`, and no register of
    /// either emitted source reaches it.
    #[test]
    fn the_fp8_cache_prompt_attention_declares_its_registers() {
        for (spec, source) in [
            (
                attention_flash_fp8_cache_spec(),
                include_str!("../../asm/attention_flash_fp8_cache_gfx1201_v1.s"),
            ),
            (
                attention_flash_fp8_cache_h12_spec(),
                include_str!("../../asm/attention_flash_fp8_cache_h12_gfx1201_v1.s"),
            ),
            (
                attention_flash_fp8_cache_h6_spec(),
                include_str!("../../asm/attention_flash_fp8_cache_h6_gfx1201_v1.s"),
            ),
        ] {
            let declared = ((spec.compute_pgm_rsrc1 & 0x3f) as usize + 1) * 8;
            assert_eq!(declared, 240);
            let code: String = source
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            let highest = code
                .split(|c: char| !c.is_ascii_alphanumeric())
                .filter_map(|word| word.strip_prefix('v')?.parse::<usize>().ok())
                .max()
                .expect("vector registers");
            assert!(highest < declared, "v{highest} past {declared}");
        }
    }

    use super::*;

    #[test]
    fn relocation_binds_the_descriptor_to_code() {
        let module = Emitter.emit_proof().unwrap();
        assert_eq!(
            i64::from_le_bytes(
                module.image[DESCRIPTOR_OFFSET + 16..DESCRIPTOR_OFFSET + 24]
                    .try_into()
                    .unwrap()
            ),
            256
        );
        assert_eq!(module.manifest.relocations, [proof_relocation()]);
    }

    #[test]
    fn artifact_change_invalidates_the_manifest() {
        let mut module = Emitter.emit_proof().unwrap();
        module.image[CODE_OFFSET] ^= 1;
        assert_eq!(module.validate(), Err(EmitterError::HashMismatch));
        module.manifest.artifact_sha256 = sha256(&module.image);
        assert_eq!(module.validate(), Err(EmitterError::ArtifactInvalid));
    }

    #[test]
    fn manifest_identity_change_is_rejected() {
        let mut module = Emitter.emit_proof().unwrap();
        module.manifest.target = "gfx1200";
        assert_eq!(module.validate(), Err(EmitterError::ArtifactInvalid));
    }

    #[test]
    fn out_of_image_or_misaligned_relocation_is_rejected() {
        let mut image = vec![0; IMAGE_BYTES];
        assert_eq!(
            apply_relocation(
                &mut image,
                RelocationRecord {
                    patch_offset: IMAGE_BYTES as u64,
                    ..proof_relocation()
                }
            ),
            Err(EmitterError::RelocationOutOfBounds)
        );
        assert_eq!(
            apply_relocation(
                &mut image,
                RelocationRecord {
                    target_offset: 513,
                    ..proof_relocation()
                }
            ),
            Err(EmitterError::RelocationAlignment)
        );
    }
}
