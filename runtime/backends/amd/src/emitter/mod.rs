// =============================================================================
// File: mod.rs
// Description: Typed minimal gfx1201 instruction emitter for admitted P01 kernels.
// Example: Emitter::gfx1201().emit_f32_add()
// =============================================================================

mod argmax;
mod argmax_pick;
mod attention;
mod attention_decode_fused;
mod attention_decode_fused_fp8;
mod attention_decode_fused_fp8_h12;
mod attention_decode_fused_fp8_h16;
mod attention_decode_fused_fp8_h4;
mod attention_decode_fused_fp8_h8;
mod attention_decode_fused_h12;
mod attention_decode_fused_h16;
mod attention_decode_fused_h4;
mod attention_decode_fused_h8;
mod attention_decode_int4_keys;
mod attention_decode_int4_keys_fp8_values;
mod attention_decode_mha128;
mod attention_decode_mha128_h4;
mod attention_decode_mha128_h8;
mod attention_decode_rows;
mod attention_decode_rows_fp8;
mod attention_decode_rows_fp8_h12;
mod attention_decode_rows_fp8_h16;
mod attention_decode_rows_fp8_h4;
mod attention_decode_rows_fp8_h8;
mod attention_decode_rows_h12;
mod attention_decode_rows_h16;
mod attention_decode_rows_h4;
mod attention_decode_rows_h8;
mod attention_decode_rows_mha128;
mod attention_decode_rows_mha128_h4;
mod attention_decode_rows_mha128_h8;
mod attention_flash;
mod attention_flash_dflash;
mod attention_flash_dspine;
mod attention_flash_dspine_seats;
mod attention_flash_dspine_seats_h16;
mod attention_flash_dspine_seats_h8;
mod attention_flash_fp8;
mod attention_flash_fp8_cache;
mod attention_flash_fp8_cache_h12;
mod attention_flash_fp8_cache_h6;
mod attention_flash_fp8_h12;
mod attention_flash_fp8_h6;
mod attention_flash_fp8_keys_fp8_values;
mod attention_flash_fp8_keys_fp8_values_h12;
mod attention_flash_fp8_keys_fp8_values_h16;
mod attention_flash_fp8_keys_fp8_values_h4;
mod attention_flash_fp8_keys_fp8_values_h8;
mod attention_flash_gemma4_dflash12b_full_seats;
mod attention_flash_gemma4_dflash12b_rank_full_seats;
mod attention_flash_gemma4_dflash12b_rank_sliding_seats;
mod attention_flash_gemma4_dflash12b_sliding_seats;
mod attention_flash_gemma4_dflash_full_seats;
mod attention_flash_gemma4_dflash_rank_full_seats;
mod attention_flash_gemma4_dflash_rank_sliding_seats;
mod attention_flash_gemma4_dflash_sliding_seats;
mod attention_flash_gemma_full;
mod attention_flash_gemma_sliding;
mod attention_flash_h12;
mod attention_flash_h128;
mod attention_flash_h128x32;
mod attention_flash_h128x32_h16;
mod attention_flash_h128x32_h8;
mod attention_flash_h16;
mod attention_flash_h4;
mod attention_flash_h64x32_bidirectional;
mod attention_flash_h8;
mod attention_flash_int4_keys;
mod attention_flash_int4_keys_fp8_values;
mod attention_flash_mha128;
mod attention_flash_mha128_h4;
mod attention_flash_mha128_h8;
mod attention_flash_muse_dflash_rank_seats;
mod attention_flash_muse_dflash_seats;
mod attention_flash_qwen4_dflash_rank_sliding_seats;
mod attention_flash_qwen4_dflash_sliding_seats;
mod attention_flash_vox_bidirectional_seats;
mod attention_flash_vox_seats;
mod attention_flash_wide;
mod attention_flash_wide_grid;
mod attention_flash_wide_grid_h12;
mod attention_flash_wide_grid_h6;
mod attention_flash_wide_h12;
mod attention_flash_wide_h6;
mod attention_flash_wide_int4_keys_fp8_values;
mod attention_flash_wide_q16;
mod attention_flash_wide_q16_kv2;
mod attention_flash_wide_q4;
mod attention_flash_wide_q8;
mod attention_flash_wide_q8_kv1;
mod attention_fp8;
mod attention_fp8_fold;
mod attention_fp8_shared3;
mod attention_fp8_shared4;
mod attention_fp8_shared5;
mod attention_fp8_shared6;
mod attention_grid_merge;
mod attention_head_rows_q16_kv2;
mod attention_head_rows_q8_kv1;
mod attention_prefill;
mod attention_wide;
mod attention_wide_grid;
mod attention_wide_indexed;
mod attention_wide_indexed_kv1;
mod attention_wide_int4_keys_fp8_values;
mod attention_wide_rows;
mod attention_wide_tiled;
mod bf16_gemm_f16;
mod bf16_gemm_f16_t1;
mod bf16_gemm_f16_t16;
mod bf16_gemm_f16_t32;
mod bf16_rerank;
mod chain_ids;
mod conv_causal;
mod copy_columns;
mod copy_flat;
mod copy_list;
mod delta_chunked;
mod delta_rule;
mod delta_rule_f16;
mod delta_rule_sigmoid;
mod delta_split;
mod delta_wmma;
mod dflash_conv;
mod dspine_finish;
mod dspine_message;
mod dspine_rank_sum;
mod dspine_resolve;
mod dspine_row_scale;
mod elementwise;
mod embed_gather;
mod embed_gather_bf16;
mod embed_gather_q4;
mod embed_gather_q5;
mod embed_gather_q6;
mod embed_gather_q8;
mod exchange_flags;
mod f16_gemm_f16;
mod f16_gemm_f16_t128;
mod f16_gemm_f16_t16;
mod f16_gemm_f16_t32;
mod f32_top16;
mod fp4_probe;
mod fp8_channel_activation;
mod fp8_channel_maximum;
mod fp8_channel_r32_t16;
mod fp8_channel_r64_t16;
mod fp8_channel_r64_t64;
mod fp8_channel_t256;
mod fp8_decode_probe;
mod fp8_probe;
mod fp8_quantize_half;
mod gated_silu_q8;
mod gelu_tanh_half;
mod gemma4_attention_grid_full;
mod gemma4_attention_grid_full_q16_kv1;
mod gemma4_attention_grid_head_rows_full_deep;
mod gemma4_attention_grid_head_rows_full_q16_kv1_deep;
mod gemma4_attention_grid_head_rows_spread_full_deep;
mod gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep;
mod gemma4_attention_grid_sliding;
mod gemma4_attention_grid_sliding_q16_kv8;
mod gemma4_attention_grid_tiled_full_deep;
mod gemma4_attention_grid_tiled_full_q16_kv1_deep;
mod gemma4_attention_head_rows_full_deep;
mod gemma4_attention_head_rows_full_kv2_deep;
mod gemma4_attention_head_rows_full_q16_kv1_deep;
mod gemma4_attention_head_rows_full_q16_kv2_fp8;
mod gemma4_attention_head_rows_full_q32_kv4;
mod gemma4_attention_head_rows_full_q32_kv4_fp8;
mod gemma4_attention_head_rows_spread_full_deep;
mod gemma4_attention_head_rows_spread_full_kv2_deep;
mod gemma4_attention_head_rows_spread_full_q16_kv1_deep;
mod gemma4_attention_head_rows_spread_full_q32_kv4;
mod gemma4_attention_head_rows_spread_full_q32_kv4_fp8;
mod gemma4_attention_shared_full_q16_kv2;
mod gemma4_attention_shared_full_q16_kv2_fp8;
mod gemma4_attention_shared_full_q32_kv4;
mod gemma4_attention_shared_full_q32_kv4_fp8;
mod gemma4_attention_shared_full_q32_kv4_fp8_products;
mod gemma4_attention_tiled_full;
mod gemma4_attention_tiled_full_deep;
mod gemma4_attention_tiled_full_kv2;
mod gemma4_attention_tiled_full_kv2_deep;
mod gemma4_attention_tiled_full_q16_kv1;
mod gemma4_attention_tiled_full_q16_kv1_deep;
mod gemma4_attention_tiled_full_q4_kv1;
mod gemma4_attention_tiled_full_q8_kv1_row1024;
mod gemma4_attention_tiled_sliding;
mod gemma4_attention_tiled_sliding_kv2;
mod gemma4_attention_tiled_sliding_q16_kv8;
mod gemma4_attention_tiled_sliding_q16_kv8_fp8;
mod gemma4_attention_tiled_sliding_q32_kv16;
mod gemma4_attention_tiled_sliding_q32_kv16_fp8;
mod gemma4_attention_tiled_sliding_q4_kv1;
mod gemma4_attention_tiled_sliding_q8_kv4;
mod gemma4_gather;
mod gemma4_gelu_gate;
mod gemma4_head_norm;
mod gemma4_interleave;
mod gemma4_mxfp4_w4a8_rows;
mod gemma4_norm;
mod gemma4_norm_wide;
pub(crate) mod gemma4_program;
mod gemma4_scale_add;
mod gemma4_soft_cap;
mod graph_add;
mod graph_batchnorm;
mod graph_chain;
mod graph_conv_depthwise;
mod graph_conv_depthwise3;
mod graph_conv_direct;
mod graph_conv_direct_tile;
mod graph_conv_direct_tile_narrow;
mod graph_conv_direct_tile_strided;
mod graph_conv_direct_tile_strided_narrow;
mod graph_conv_patches;
mod graph_conv_pointwise;
mod graph_conv_pointwise_narrow;
mod graph_conv_pointwise_tile;
mod graph_conv_transpose;
mod graph_copy_strided;
#[cfg(test)]
mod graph_device_tests;
mod graph_embedding;
mod graph_global_average_pool;
mod graph_layernorm;
mod graph_matmul;
mod graph_maxpool;
pub(crate) mod graph_program;
mod graph_resize_linear;
mod graph_resize_nearest;
mod graph_row_pick;
mod graph_softmax;
mod graph_transcend;
mod graph_transpose_tile;
mod graph_unary;
mod graph_where;
#[cfg(test)]
mod guard_tests;
mod half_flat;
mod half_flat_mx;
mod half_fp8;
mod hash;
mod head_norm_rotary;
mod head_norm_rotary_fp8;
mod head_norm_rotary_rows;
mod int4_dot_probe;
mod kv_append_batched;
mod kv_append_batched_128;
mod kv_append_batched_2048;
mod kv_append_batched_256;
mod kv_append_batched_256_indexed;
mod kv_append_batched_384;
mod kv_append_batched_512;
mod kv_append_batched_512_indexed;
mod kv_append_batched_int4_keys;
mod kv_append_batched_int4_keys_fp8_values;
mod kv_append_fp8_h128;
mod kv_append_fp8_h128_keys1;
mod kv_append_fp8_h128_keys2;
mod kv_append_fp8_h128_keys3;
mod kv_append_fp8_h128_keys4;
mod kv_append_fp8_r1024;
mod kv_append_fp8_r256;
mod kv_append_fp8_r512;
mod kv_pack_int4;
mod kv_pack_nvfp4;
mod l2_row;
mod mask_words;
mod mlx_affine_gather;
mod mlx_affine_q2_gemm_f16;
mod mlx_affine_q2_gemm_f16_t1;
mod mlx_affine_q2_gemm_f16_t16;
mod mlx_affine_q2_gemm_f16_t32;
mod mlx_affine_q3_gemm_f16;
mod mlx_affine_q3_gemm_f16_t1;
mod mlx_affine_q3_gemm_f16_t16;
mod mlx_affine_q3_gemm_f16_t32;
mod mlx_affine_q4_gemm_f16;
mod mlx_affine_q4_gemm_f16_t1;
mod mlx_affine_q4_gemm_f16_t16;
mod mlx_affine_q4_gemm_f16_t1c;
mod mlx_affine_q4_gemm_f16_t32;
mod mlx_affine_q4_w4a8_t256;
mod mlx_affine_q5_gemm_f16;
mod mlx_affine_q5_gemm_f16_t1;
mod mlx_affine_q5_gemm_f16_t16;
mod mlx_affine_q5_gemm_f16_t32;
mod mlx_affine_q6_gemm_f16;
mod mlx_affine_q6_gemm_f16_t1;
mod mlx_affine_q6_gemm_f16_t16;
mod mlx_affine_q6_gemm_f16_t32;
mod mlx_affine_q8_gemm_f16;
mod mlx_affine_q8_gemm_f16_t1;
mod mlx_affine_q8_gemm_f16_t16;
mod mlx_affine_q8_gemm_f16_t1c;
mod mlx_affine_q8_gemm_f16_t32;
mod moe_combine;
mod moe_gather_half;
mod moe_group;
mod moe_group_e256;
mod moe_route;
mod moe_route_e256_shared;
mod moe_route_partials_e256;
mod moe_route_partials_e256_rows;
mod muse_glimmer_attention_full;
mod muse_glimmer_attention_rank_full;
mod muse_glimmer_attention_rank_sliding;
mod muse_glimmer_attention_sliding;
mod muse_glimmer_gate;
mod muse_glimmer_head_norm;
mod muse_glimmer_norm;
mod mx_activation_fp8;
mod mx_activation_fp8_maximum;
mod mx_quantize_half;
mod mxfp4_fp8_cost_probe;
mod mxfp4_gemm_f16;
mod mxfp4_gemm_f16_t1;
mod mxfp4_gemm_f16_t16;
mod mxfp4_gemm_f16_t16_glu;
mod mxfp4_gemm_f16_t256;
mod mxfp4_gemm_f16_t256_glu;
mod mxfp4_gemm_f16_t32;
mod mxfp4_gemm_f16_t48;
mod mxfp4_gemm_f16_t64;
mod mxfp4_gemm_f16_t64_glu;
mod mxfp4_w4a8_r32_t16;
mod mxfp4_w4a8_r64_t16;
mod mxfp4_w4a8_r64_t64;
mod mxfp4_w4a8_t256;
mod nano_bf16_expert;
mod nano_bf16_expert_up;
mod nano_bf16_grouped;
mod nano_bf16_grouped_up;
mod nano_bf16_product;
mod nano_book_product;
mod nano_coarse_codes;
mod nano_coarse_list;
mod nano_coarse_pick;
mod nano_coarse_ranks;
mod nano_coarse_rows;
mod nano_delta;
mod nano_expert_tiles;
mod nano_grid_product;
mod nano_head_join;
mod nano_head_kept;
mod nano_int16_iq1s;
mod nano_int16_iq2s;
mod nano_int16_iq2xs;
mod nano_int16_iq2xs_up;
mod nano_int16_iq2xxs;
mod nano_int16_iq2xxs_up;
mod nano_int16_iq3s;
mod nano_int16_iq3xxs;
mod nano_int16_iq4xs;
mod nano_int16_iq4xs_up;
mod nano_int16_mxfp4;
mod nano_int16_mxfp4_live;
mod nano_int16_mxfp4_picked;
mod nano_int16_mxfp4_up;
mod nano_int16_q4k;
mod nano_int16_q4k_up;
mod nano_int16_q5k;
mod nano_int16_q5k_up;
mod nano_int16_q6k;
mod nano_int16_q6k_up;
mod nano_int16_q8;
mod nano_int16_q8_up;
mod nano_int16_quantize;
mod nano_int8_iq1s;
mod nano_int8_iq2s;
mod nano_int8_iq2xs;
mod nano_int8_iq2xs_up;
mod nano_int8_iq2xxs;
mod nano_int8_iq2xxs_up;
mod nano_int8_iq3s;
mod nano_int8_iq3xxs;
mod nano_int8_iq4xs;
mod nano_int8_iq4xs_up;
mod nano_int8_mxfp4;
mod nano_int8_mxfp4_turned;
mod nano_int8_mxfp4_up;
mod nano_int8_q4k;
mod nano_int8_q4k_up;
mod nano_int8_q5k;
mod nano_int8_q5k_up;
mod nano_int8_q6k;
mod nano_int8_q6k_up;
mod nano_int8_q8;
mod nano_int8_q8_up;
mod nano_int8_quantize;
mod nano_lone_combine;
mod nano_lone_visit;
mod nano_pick_greedy;
mod nano_pick_peaks;
mod nano_product;
mod nano_product_tiles;
mod nano_rows_combine;
mod nano_rows_fold;
mod nano_rows_join;
mod nano_rows_mix;
mod nano_rows_visit;
mod nano_sample_draw;
mod nano_sample_mass;
mod nano_sample_peak;
mod nano_sample_send;
mod nano_sparse_dots;
mod nano_sparse_gather;
mod nano_sparse_join;
mod nano_sparse_match;
mod nano_sparse_norm;
mod nano_sparse_scores;
mod nano_sparse_seek;
mod nano_sparse_select;
mod nano_sparse_shares;
mod nano_sparse_sums;
mod nano_sparse_turn;
mod nano_sparse_weigh;
mod nano_step_combine;
mod nano_step_delta;
mod nano_step_embed_bf16;
mod nano_step_embed_q4k;
mod nano_step_embed_q5k;
mod nano_step_embed_q6k;
mod nano_step_embed_q8;
mod nano_step_gather;
mod nano_step_mix;
mod nano_step_norm;
mod nano_step_order;
mod nano_step_rates;
mod nano_step_route;
mod nano_step_store;
mod nano_step_visit;
mod nano_tower_attend;
mod nano_tower_gate;
mod nano_tower_gelu;
mod nano_tower_lines;
mod nano_tower_merge;
mod nano_tower_norm;
mod nano_tower_norm_rows;
mod nano_tower_probe;
pub(crate) mod nano_tower_program;
mod nano_tower_turn;
mod nano_unsure_delta;
mod nano_unsure_mix;
mod nano_wide_tiles;
mod nucleus_sampling;
mod nvfp4_gemm_f16;
mod nvfp4_gemm_f16_t1;
mod nvfp4_gemm_f16_t16;
mod nvfp4_gemm_f16_t256;
mod nvfp4_gemm_f16_t32;
mod object;
mod phase_bf16_gemm_f16_t1;
mod phase_conv_causal;
mod phase_elementwise;
mod phase_exchange_flags;
mod phase_moe_route_e256_shared;
mod phase_moe_route_partials_e256;
mod phase_prefetch_lines;
mod phase_q4_gemm_f16_experts_glu_t1;
mod phase_q4_gemm_f16_experts_t1;
mod phase_q8_gemm_f16_t1;
mod phase_stream_norm;
mod phases;
mod post_norm_attention;
mod post_norm_layer_norm;
mod post_norm_linear_narrow;
mod post_norm_linear_scalar;
pub(crate) mod post_norm_program;
mod prefetch_lines;
mod prefill_half;
mod prefill_half_mx;
mod prefill_quantize;
mod q4;
mod q4_0_gemm_f16;
mod q4_0_gemm_f16_t128;
mod q4_0_gemm_f16_t16;
mod q4_0_gemm_f16_t1c;
mod q4_0_gemm_f16_t32;
mod q4_0_gemm_f16_t48;
mod q4_0_w4a8_t256;
mod q4_gemm_f16;
mod q4_gemm_f16_experts;
mod q4_gemm_f16_experts_glu;
mod q4_gemm_f16_experts_glu_t1;
mod q4_gemm_f16_experts_t1;
mod q4_gemm_f16_t1;
mod q4_gemm_f16_t16;
mod q4_gemm_f16_t1c;
mod q4_gemm_f16_t32;
mod q4_gemm_f16_t48;
mod q4_gemm_wmma;
mod q4_gemv;
mod q4_gemv_c2;
mod q4_gemv_f16;
mod q4_gemv_f16_c2;
mod q4_gemv_wave32;
mod q4_lone_row;
mod q4_lone_row_c;
mod q4k_int8_c128;
mod q4k_int8_c32;
mod q4k_int8_c64;
mod q4k_int8_compact;
mod q4k_int8_d16;
mod q4k_int8_quantize;
mod q4k_int8_repack;
mod q4k_int8_t128;
mod q4k_int8_t32;
mod q4k_int8_t64;
mod q4k_step_gemm_f16;
mod q4k_step_gemm_f16_t16;
mod q4k_step_gemm_f16_t32;
mod q5_gemm_f16;
mod q5_gemm_f16_t1;
mod q5_gemm_f16_t16;
mod q5_gemm_f16_t32;
mod q5_gemm_f16_t48;
mod q6_gemm_f16;
mod q6_gemm_f16_experts;
mod q6_gemm_f16_t1;
mod q6_gemm_f16_t16;
mod q6_gemm_f16_t1c;
mod q6_gemm_f16_t32;
mod q6_gemm_f16_t48;
mod q6_gemm_wmma;
mod q6_gemv;
mod q6_rerank;
mod q8_gemm_f16;
mod q8_gemm_f16_t1;
mod q8_gemm_f16_t16;
mod q8_gemm_f16_t1_ahead;
mod q8_gemm_f16_t32;
mod q8_gemv_f16;
mod q8_quantize;
mod qsa_index_prep;
mod qsa_index_scores;
mod qsa_index_select;
mod rms_batched;
mod rms_fp8;
mod rms_row;
mod rms_row_sigmoid;
mod rms_row_wide;
mod rms_rows;
mod rms_rows_sigmoid;
mod rms_sum;
mod rotary_batched;
mod rotary_batched_heads;
mod rotary_half;
mod rotary_imrope;
mod rotary_int4;
mod rotary_pairs_table;
mod rotary_partial;
mod row_mean;
mod sampled_pick;
mod sigmoid_gate_half_mx;
mod silu_half;
mod silu_half_flat;
mod silu_half_flat_fp8;
mod silu_half_flat_mx;
mod silu_half_mx;
mod speculative_pick;
mod stamp;
mod stream_attention;
mod stream_norm;
mod stream_ops;
mod stream_ple_conv;
mod stream_ple_gate;
mod stream_product_bf16;
mod sync_probe;
mod tr_probe;
mod vits_attention;
mod vits_conv;
mod vits_conv_transpose;
mod vits_layer_norm;
mod vits_pointwise;
pub(crate) mod vits_program;
mod vits_spline;
mod vox_ops;
mod w4a8_combine;
mod w4a8_down;
mod w4a8_down_wmma;
mod w4a8_down_wmma16;
mod w4a8_gate_up;
mod w4a8_gate_up_wmma;
mod w4a8_gate_up_wmma16;
mod w4a8_quantize;
mod w4a8_silu;
mod w4a8_tile_x;
mod whisper_attention;
mod whisper_embed;
mod whisper_flash;
mod whisper_flash_d80;
mod whisper_gemm_w1x1s8;
mod whisper_gemm_w4x1;
mod whisper_gemm_w4x4;
mod whisper_kv_store;
mod whisper_layer_norm;
pub(crate) mod whisper_program;
mod whisper_rotary_table;
mod wmma_probe;
mod wmma_probe_f16;
mod wmma_probe_fp8;
mod wmma_probe_iu4;
mod wmma_rate_f16;
mod wmma_rate_fp8;
mod wmma_throughput;

pub use hash::sha256;
pub(crate) use object::{CODE_PAST_DESCRIPTOR, IMAGE_BYTES};
pub use object::{EmitterManifest, NativeModule, RelocationRecord};
pub use q4::Q4DecodeStep;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sgpr(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Vgpr(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ttmp(pub u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegisterRange<T> {
    pub base: T,
    pub count: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instruction {
    LoadKernargs {
        destination: RegisterRange<Sgpr>,
        source: RegisterRange<Sgpr>,
        byte_offset: u8,
    },
    WaitKernargs,
    GlobalIdX {
        destination: Vgpr,
        workgroup_id: Ttmp,
        workgroup_shift: u8,
        workitem_id: Vgpr,
    },
    ElementByteOffset {
        destination: Vgpr,
        element_shift: u8,
        source: Vgpr,
    },
    AddImmediateU32 {
        destination: Vgpr,
        immediate: u8,
        source: Vgpr,
    },
    MoveScalar {
        destination: Vgpr,
        source: Sgpr,
    },
    MoveImmediateZero {
        destination: Vgpr,
    },
    LoadSystemB32 {
        destination: Vgpr,
        byte_offset: Vgpr,
        base: RegisterRange<Sgpr>,
    },
    WaitLoads,
    AddF32 {
        destination: Vgpr,
        left: Vgpr,
        right: Vgpr,
    },
    SubtractF32 {
        destination: Vgpr,
        left: Vgpr,
        right: Vgpr,
    },
    MultiplyF32 {
        destination: Vgpr,
        left: Vgpr,
        right: Vgpr,
    },
    ReciprocalSqrtF32 {
        destination: Vgpr,
        source: Vgpr,
    },
    Exponential2F32 {
        destination: Vgpr,
        source: Vgpr,
    },
    ReciprocalF32 {
        destination: Vgpr,
        source: Vgpr,
    },
    AtomicAddSystemF32 {
        byte_offset: Vgpr,
        value: Vgpr,
        base: RegisterRange<Sgpr>,
    },
    StoreSystemB32 {
        byte_offset: Vgpr,
        value: Vgpr,
        base: RegisterRange<Sgpr>,
    },
    WaitStores,
    Q4Decode(Q4DecodeStep),
    GatedSiluQ8Program,
    Q4GemmWmmaProgram,
    Q6GemmWmmaProgram,
    PrefillQuantizeProgram,
    DeltaChunkedProgram,
    DeltaWmmaProgram,
    DeltaSplitProgram,
    Q8GemmF16T1Program,
    Q8GemmF16T1AheadProgram,
    Q6GemmF16T1Program,
    Q6GemmF16T1cProgram,
    Q4GemmF16T1Program,
    Q4GemmF16T1cProgram,
    Q5GemmF16T1Program,
    Q4GemmF16T16Program,
    Q40GemmF16T16Program,
    Q40GemmF16T1cProgram,
    Q4LoneRowProgram,
    Q4LoneRowCProgram,
    Q5GemmF16T16Program,
    Q4GemmF16T32Program,
    Q40GemmF16T32Program,
    Q5GemmF16T32Program,
    Q6GemmF16T16Program,
    Nvfp4GemmF16Program,
    Nvfp4GemmF16T1Program,
    Nvfp4GemmF16T16Program,
    Nvfp4GemmF16T32Program,
    Mxfp4Fp8CostProbeProgram,
    Mxfp4GemmF16Program,
    Mxfp4GemmF16T48Program,
    Mxfp4GemmF16T1Program,
    Mxfp4GemmF16T16Program,
    Mxfp4GemmF16T16GluProgram,
    Mxfp4GemmF16T64GluProgram,
    Bf16RerankProgram,
    Q6RerankProgram,
    Mxfp4GemmF16T32Program,
    Mxfp4GemmF16T256Program,
    Mxfp4GemmF16T64Program,
    Mxfp4GemmF16T256GluProgram,
    MxQuantizeHalfProgram,
    Fp8QuantizeHalfProgram,
    SiluHalfFlatFp8Program,
    Bf16GemmF16Program,
    F16GemmF16Program,
    Bf16GemmF16T1Program,
    Bf16GemmF16T16Program,
    F16GemmF16T16Program,
    F16GemmF16T128Program,
    Bf16GemmF16T32Program,
    F16GemmF16T32Program,
    EmbedGatherBf16Program,
    EmbedGatherQ8Program,
    EmbedGatherQ4Program,
    EmbedGatherQ5Program,
    EmbedGatherQ6Program,
    MlxAffineQ2GemmF16Program,
    MlxAffineQ2GemmF16T32Program,
    MlxAffineQ2GemmF16T16Program,
    MlxAffineQ2GemmF16T1Program,
    MlxAffineQ3GemmF16Program,
    MlxAffineQ3GemmF16T32Program,
    MlxAffineQ3GemmF16T16Program,
    MlxAffineQ3GemmF16T1Program,
    MlxAffineQ4GemmF16Program,
    MlxAffineQ4GemmF16T32Program,
    MlxAffineQ4GemmF16T16Program,
    Q4kStepGemmF16Program,
    Q4kStepGemmF16T32Program,
    Q4kStepGemmF16T16Program,
    Q4kInt8QuantizeProgram,
    Q4kInt8D16Program,
    Q4kInt8CompactProgram,
    Q4kInt8T32Program,
    Q4kInt8C32Program,
    Q4kInt8T64Program,
    Q4kInt8C64Program,
    Q4kInt8T128Program,
    Q4kInt8C128Program,
    MlxAffineQ4GemmF16T1Program,
    MlxAffineQ4GemmF16T1cProgram,
    MlxAffineQ5GemmF16Program,
    MlxAffineQ5GemmF16T32Program,
    MlxAffineQ5GemmF16T16Program,
    MlxAffineQ5GemmF16T1Program,
    MlxAffineQ6GemmF16Program,
    MlxAffineQ6GemmF16T32Program,
    MlxAffineQ6GemmF16T16Program,
    MlxAffineQ6GemmF16T1Program,
    MlxAffineQ8GemmF16Program,
    MlxAffineQ8GemmF16T32Program,
    MlxAffineQ8GemmF16T16Program,
    MlxAffineQ8GemmF16T1Program,
    MlxAffineQ8GemmF16T1cProgram,
    MlxAffineGatherProgram,
    Q8GemmF16T16Program,
    Q8GemmF16T32Program,
    Q6GemmF16T32Program,
    AttentionWideInt4KeysFp8ValuesProgram,
    AttentionWideProgram,
    AttentionWideIndexedProgram,
    AttentionWideIndexedKv1Program,
    AttentionWideTiledProgram,
    AttentionFlashWideInt4KeysFp8ValuesProgram,
    AttentionFlashWideProgram,
    AttentionFlashH128Program,
    AttentionFlashH128x32Program,
    AttentionFlashMha128Program,
    KvAppendBatched2048Program,
    AttentionDecodeMha128Program,
    AttentionDecodeRowsMha128Program,
    AttentionFlashMha128H4Program,
    AttentionFlashH128x32H16Program,
    AttentionFlashH128x32H8Program,
    AttentionFlashMha128H8Program,
    AttentionDecodeMha128H4Program,
    AttentionDecodeMha128H8Program,
    AttentionDecodeRowsMha128H4Program,
    AttentionDecodeRowsMha128H8Program,
    CopyColumnsProgram,
    ExchangeFlagsProgram,
    SyncProbeProgram,
    VoxOpsProgram,
    AttentionFlashVoxSeatsProgram,
    AttentionFlashVoxBidirectionalSeatsProgram,
    PhaseExchangeFlagsProgram,
    PhasesProgram,
    PhaseQ8GemmF16T1Program,
    PhaseStreamNormProgram,
    PhaseBf16GemmF16T1Program,
    PhaseConvCausalProgram,
    PhasePrefetchLinesProgram,
    PhaseElementwiseProgram,
    PrefetchLinesProgram,
    PhaseMoeRoutePartialsE256Program,
    PhaseMoeRouteE256SharedProgram,
    PhaseQ4GemmF16ExpertsGluT1Program,
    PhaseQ4GemmF16ExpertsT1Program,
    MoeRouteProgram,
    MoeRouteE256SharedProgram,
    MoeRoutePartialsE256Program,
    MoeRoutePartialsE256RowsProgram,
    MoeGroupProgram,
    MoeGroupE256Program,
    QsaIndexSelectProgram,
    QsaIndexScoresProgram,
    QsaIndexPrepProgram,
    MoeGatherHalfProgram,
    Q4GemmF16ExpertsProgram,
    Q4GemmF16ExpertsT1Program,
    Q4GemmF16ExpertsGluProgram,
    Q4GemmF16ExpertsGluT1Program,
    Q6GemmF16ExpertsProgram,
    MoeCombineProgram,
    AttentionFlashWideH12Program,
    AttentionFlashWideQ8Program,
    AttentionFlashWideQ4Program,
    AttentionFlashWideQ16Program,
    AttentionFlashWideQ16Kv2Program,
    AttentionFlashWideQ8Kv1Program,
    AttentionHeadRowsQ16Kv2Program,
    AttentionHeadRowsQ8Kv1Program,
    AttentionFlashWideH6Program,
    AttentionWideGridProgram,
    AttentionFlashWideGridProgram,
    AttentionFlashWideGridH12Program,
    AttentionFlashWideGridH6Program,
    AttentionGridMergeProgram,
    AttentionFlashH4Program,
    AttentionFlashH8Program,
    AttentionFlashH12Program,
    AttentionFlashH16Program,
    AttentionDecodeFusedH4Program,
    AttentionDecodeFusedH8Program,
    AttentionDecodeFusedH12Program,
    AttentionDecodeFusedH16Program,
    AttentionDecodeRowsH4Program,
    AttentionDecodeRowsH8Program,
    AttentionDecodeRowsH12Program,
    AttentionDecodeRowsH16Program,
    KvAppendBatched128Program,
    KvAppendBatched384Program,
    RotaryBatchedHeadsProgram,
    AttentionFlashFp8Program,
    AttentionFlashFp8H12Program,
    AttentionFlashFp8H6Program,
    AttentionFlashFp8CacheProgram,
    AttentionFlashFp8CacheH12Program,
    AttentionFlashFp8CacheH6Program,
    MxActivationFp8MaximumProgram,
    StampProgram,
    PrefillHalfMxProgram,
    SiluHalfMxProgram,
    MxActivationFp8Program,
    RmsFp8Program,
    HalfFp8Program,
    Mxfp4W4a8T256Program,
    Q40W4a8T256Program,
    MlxAffineQ4W4a8T256Program,
    Mxfp4W4a8R32T16Program,
    Mxfp4W4a8R64T16Program,
    Mxfp4W4a8R64T64Program,
    Fp8ChannelActivationProgram,
    Fp8ChannelMaximumProgram,
    Fp8ChannelT256Program,
    Fp8ChannelR32T16Program,
    Fp8ChannelR64T16Program,
    Fp8ChannelR64T64Program,
    Nvfp4GemmF16T256Program,
    AttentionFp8FoldProgram,
    AttentionFp8Program,
    AttentionFp8Shared3Program,
    AttentionFp8Shared4Program,
    AttentionFp8Shared5Program,
    AttentionFp8Shared6Program,
    KvAppendFp8H128Program,
    KvAppendFp8H128Keys1Program,
    KvAppendFp8H128Keys2Program,
    KvAppendFp8H128Keys3Program,
    KvAppendFp8H128Keys4Program,
    KvAppendFp8R1024Program,
    KvAppendFp8R512Program,
    KvAppendFp8R256Program,
    NanoDeltaProgram,
    NanoProductProgram,
    NanoGridProductProgram,
    NanoBookProductProgram,
    NanoProductTilesProgram,
    NanoTowerNormProgram,
    NanoTowerNormRowsProgram,
    NanoTowerTurnProgram,
    NanoTowerAttendProgram,
    NanoTowerGateProgram,
    NanoTowerGeluProgram,
    NanoTowerMergeProgram,
    NanoTowerLinesProgram,
    NanoTowerProbeProgram,
    NanoExpertTilesProgram,
    NanoWideTilesProgram,
    NanoInt8QuantizeProgram,
    NanoInt8Q8Program,
    NanoInt8Q8UpProgram,
    NanoInt8Mxfp4Program,
    NanoInt8Mxfp4UpProgram,
    NanoInt8Q6kProgram,
    NanoInt8Q6kUpProgram,
    NanoInt8Iq3sProgram,
    NanoInt8Iq3xxsProgram,
    NanoInt8Q5kProgram,
    NanoInt8Q5kUpProgram,
    NanoInt8Q4kProgram,
    NanoInt8Q4kUpProgram,
    NanoInt8Iq4xsProgram,
    NanoInt8Iq4xsUpProgram,
    NanoInt8Iq2sProgram,
    NanoInt8Iq2xsProgram,
    NanoInt8Iq2xsUpProgram,
    NanoInt8Iq2xxsProgram,
    NanoInt8Iq2xxsUpProgram,
    NanoInt8Iq1sProgram,
    NanoInt16QuantizeProgram,
    NanoInt16Q8Program,
    NanoInt16Q8UpProgram,
    NanoInt16Mxfp4Program,
    NanoInt16Mxfp4UpProgram,
    NanoInt8Mxfp4TurnedProgram,
    NanoInt16Mxfp4LiveProgram,
    NanoInt16Mxfp4PickedProgram,
    NanoInt16Q6kProgram,
    NanoInt16Q6kUpProgram,
    NanoInt16Iq3sProgram,
    NanoInt16Iq3xxsProgram,
    NanoInt16Q5kProgram,
    NanoInt16Q5kUpProgram,
    NanoInt16Q4kProgram,
    NanoInt16Q4kUpProgram,
    NanoInt16Iq4xsProgram,
    NanoInt16Iq4xsUpProgram,
    NanoInt16Iq2sProgram,
    NanoInt16Iq2xsProgram,
    NanoInt16Iq2xsUpProgram,
    NanoInt16Iq2xxsProgram,
    NanoInt16Iq2xxsUpProgram,
    NanoInt16Iq1sProgram,
    NanoRowsVisitProgram,
    NanoRowsCombineProgram,
    NanoRowsJoinProgram,
    NanoRowsMixProgram,
    NanoRowsFoldProgram,
    NanoPickPeaksProgram,
    NanoPickGreedyProgram,
    NanoSamplePeakProgram,
    NanoSampleMassProgram,
    NanoSampleDrawProgram,
    NanoSampleSendProgram,
    NanoStepRouteProgram,
    NanoStepRatesProgram,
    NanoStepStoreProgram,
    NanoLoneVisitProgram,
    NanoLoneCombineProgram,
    NanoStepVisitProgram,
    NanoStepCombineProgram,
    NanoStepMixProgram,
    NanoStepDeltaProgram,
    NanoStepNormProgram,
    NanoStepOrderProgram,
    NanoStepGatherProgram,
    NanoStepEmbedQ8Program,
    NanoStepEmbedQ4kProgram,
    NanoStepEmbedQ5kProgram,
    NanoStepEmbedQ6kProgram,
    NanoStepEmbedBf16Program,
    NanoSparseNormProgram,
    NanoSparseTurnProgram,
    NanoSparseScoresProgram,
    NanoBf16ProductProgram,
    NanoBf16GroupedProgram,
    NanoBf16GroupedUpProgram,
    NanoBf16ExpertProgram,
    NanoBf16ExpertUpProgram,
    NanoSparseSeekProgram,
    NanoSparseMatchProgram,
    NanoSparseWeighProgram,
    NanoSparseGatherProgram,
    NanoSparseSelectProgram,
    NanoSparseDotsProgram,
    NanoSparseSharesProgram,
    NanoSparseSumsProgram,
    /// The runs of a lone Nano row's attention, added up.
    NanoSparseJoinProgram,
    NanoHeadJoinProgram,
    NanoHeadKeptProgram,
    NanoUnsureMixProgram,
    NanoUnsureDeltaProgram,
    NanoCoarseCodesProgram,
    NanoCoarseRanksProgram,
    NanoCoarseListProgram,
    NanoCoarseRowsProgram,
    NanoCoarsePickProgram,
    DeltaRuleProgram,
    DeltaRuleSigmoidProgram,
    DeltaRuleF16Program,
    ConvCausalProgram,
    RotaryPartialProgram,
    RotaryImropeProgram,
    ElementwiseProgram,
    CopyFlatProgram,
    CopyListProgram,
    ChainIdsProgram,
    MaskWordsProgram,
    RotaryHalfProgram,
    RotaryInt4Program,
    L2RowProgram,
    RmsRowProgram,
    RmsRowSigmoidProgram,
    RmsRowsProgram,
    RmsRowsSigmoidProgram,
    RmsRowWideProgram,
    Q8GemmF16Program,
    SiluHalfProgram,
    HeadNormRotaryProgram,
    HeadNormRotaryRowsProgram,
    RotaryPairsTableProgram,
    RowMeanProgram,
    KvAppendBatched512Program,
    KvAppendBatched512IndexedProgram,
    KvAppendBatched256IndexedProgram,
    KvAppendBatched256Program,
    AttentionFlashGemmaSlidingProgram,
    AttentionFlashGemmaFullProgram,
    GeluTanhHalfProgram,
    // The tensor-graph programs (TF-P02-080 S6), which have their own list.
    GraphConvPointwiseProgram,
    GraphConvDepthwise3Program,
    GraphConvDirectProgram,
    GraphMaxPoolProgram,
    GraphResizeNearestProgram,
    GraphResizeLinearProgram,
    GraphAddProgram,
    GraphUnaryProgram,
    GraphCopyStridedProgram,
    GraphBatchNormProgram,
    GraphGlobalAveragePoolProgram,
    GraphConvTransposeProgram,
    GraphSoftmaxProgram,
    GraphMatMulProgram,
    GraphTranscendProgram,
    GraphWhereProgram,
    GraphConvDepthwiseProgram,
    GraphConvPointwiseTileProgram,
    GraphConvPatchesProgram,
    GraphConvDirectTileProgram,
    GraphConvDirectTileNarrowProgram,
    GraphConvDirectTileStridedProgram,
    GraphConvDirectTileStridedNarrowProgram,
    GraphConvPointwiseNarrowProgram,
    GraphEmbeddingProgram,
    GraphLayerNormProgram,
    GraphChainProgram,
    GraphTransposeTileProgram,
    GraphRowPickProgram,
    // The Whisper engine's programs (TF-P02-129), which have their own list.
    WhisperGemmW4x4Program,
    WhisperGemmW4x1Program,
    WhisperGemmW1x1s8Program,
    WhisperLayerNormProgram,
    WhisperAttentionProgram,
    WhisperEmbedProgram,
    WhisperKvStoreProgram,
    WhisperFlashProgram,
    WhisperFlashD80Program,
    WhisperRotaryTableProgram,
    // Gemma 4's products (ADR-0016 amendment of 2026-12-02, slice 5).
    Gemma4NormProgram,
    Gemma4NormWideProgram,
    Gemma4HeadNormProgram,
    MuseGlimmerNormProgram,
    MuseGlimmerHeadNormProgram,
    MuseGlimmerGateProgram,
    MuseGlimmerAttentionSlidingProgram,
    MuseGlimmerAttentionFullProgram,
    MuseGlimmerAttentionRankSlidingProgram,
    MuseGlimmerAttentionRankFullProgram,
    Gemma4Mxfp4W4a8RowsProgram,
    Gemma4GeluGateProgram,
    Gemma4AttentionTiledSlidingProgram,
    Gemma4AttentionTiledFullProgram,
    Gemma4AttentionTiledSlidingKv2Program,
    Gemma4AttentionTiledFullKv2Program,
    Gemma4AttentionHeadRowsFullDeepProgram,
    Gemma4AttentionHeadRowsFullKv2DeepProgram,
    Gemma4AttentionTiledFullDeepProgram,
    Gemma4AttentionTiledFullKv2DeepProgram,
    Gemma4AttentionHeadRowsSpreadFullDeepProgram,
    Gemma4AttentionHeadRowsSpreadFullKv2DeepProgram,
    Gemma4AttentionHeadRowsFullQ16Kv1DeepProgram,
    Gemma4AttentionTiledFullQ16Kv1DeepProgram,
    Gemma4AttentionHeadRowsSpreadFullQ16Kv1DeepProgram,
    Gemma4AttentionTiledSlidingQ16Kv8Program,
    Gemma4AttentionTiledFullQ16Kv1Program,
    Gemma4AttentionGridSlidingProgram,
    Gemma4AttentionGridFullProgram,
    Gemma4AttentionGridSlidingQ16Kv8Program,
    Gemma4AttentionGridFullQ16Kv1Program,
    Gemma4AttentionGridHeadRowsFullDeepProgram,
    Gemma4AttentionGridTiledFullDeepProgram,
    Gemma4AttentionGridHeadRowsSpreadFullDeepProgram,
    Gemma4AttentionGridHeadRowsFullQ16Kv1DeepProgram,
    Gemma4AttentionGridTiledFullQ16Kv1DeepProgram,
    Gemma4AttentionGridHeadRowsSpreadFullQ16Kv1DeepProgram,
    Gemma4AttentionTiledSlidingQ32Kv16Program,
    Gemma4AttentionSharedFullQ32Kv4Program,
    // Gemma 4 31B's attention over its FP8 cache (ADR-0050 amendment of 2026-12-07).
    Gemma4AttentionTiledSlidingQ32Kv16Fp8Program,
    Gemma4AttentionSharedFullQ32Kv4Fp8Program,
    Gemma4AttentionSharedFullQ32Kv4Fp8ProductsProgram,
    Gemma4AttentionHeadRowsFullQ32Kv4Fp8Program,
    Gemma4AttentionHeadRowsSpreadFullQ32Kv4Fp8Program,
    Gemma4AttentionHeadRowsFullQ32Kv4Program,
    Gemma4AttentionHeadRowsSpreadFullQ32Kv4Program,
    Gemma4AttentionTiledSlidingQ16Kv8Fp8Program,
    Gemma4AttentionSharedFullQ16Kv2Fp8Program,
    Gemma4AttentionHeadRowsFullQ16Kv2Fp8Program,
    Gemma4AttentionSharedFullQ16Kv2Program,
    Gemma4AttentionTiledSlidingQ8Kv4Program,
    Gemma4AttentionTiledFullQ8Kv1Row1024Program,
    Gemma4AttentionTiledSlidingQ4Kv1Program,
    Gemma4AttentionTiledFullQ4Kv1Program,
    Gemma4GatherProgram,
    Gemma4ScaleAddProgram,
    Gemma4SoftCapProgram,
    Gemma4InterleaveProgram,
    Q4kInt8RepackProgram,
    PostNormLinearNarrowProgram,
    PostNormAttentionProgram,
    PostNormLayerNormProgram,
    PostNormLinearScalarProgram,
    // The Piper VITS voice's programs (TF-P02-082), which have their own list.
    VitsConvProgram,
    VitsConvTransposeProgram,
    VitsLayerNormProgram,
    VitsPointwiseProgram,
    VitsAttentionProgram,
    VitsSplineProgram,
    AttentionFlashH64x32BidirectionalProgram,
    AttentionFlashDflashProgram,
    DflashConvProgram,
    AttentionFlashDspineProgram,
    AttentionFlashDspineSeatsProgram,
    AttentionFlashDspineSeatsH16Program,
    AttentionFlashGemma4DflashSlidingSeatsProgram,
    AttentionFlashGemma4DflashFullSeatsProgram,
    AttentionFlashGemma4DflashRankSlidingSeatsProgram,
    AttentionFlashGemma4DflashRankFullSeatsProgram,
    AttentionFlashGemma4Dflash12bSlidingSeatsProgram,
    AttentionFlashGemma4Dflash12bFullSeatsProgram,
    AttentionFlashGemma4Dflash12bRankSlidingSeatsProgram,
    AttentionFlashGemma4Dflash12bRankFullSeatsProgram,
    AttentionFlashMuseDflashSeatsProgram,
    AttentionFlashMuseDflashRankSeatsProgram,
    AttentionFlashDspineSeatsH8Program,
    AttentionFlashQwen4DflashSlidingSeatsProgram,
    AttentionFlashQwen4DflashRankSlidingSeatsProgram,
    DspineRowScaleProgram,
    DspineMessageProgram,
    DspineFinishProgram,
    DspineRankSumProgram,
    DspineResolveProgram,
    F32Top16Program,
    HalfFlatProgram,
    Q8GemvF16Program,
    Q4GemvF16Program,
    Q4GemvF16C2Program,
    Q4GemvC2Program,
    SiluHalfFlatProgram,
    SiluHalfFlatMxProgram,
    HalfFlatMxProgram,
    HeadNormRotaryFp8Program,
    SigmoidGateHalfMxProgram,
    AttentionDecodeFusedProgram,
    AttentionDecodeFusedFp8Program,
    AttentionDecodeFusedFp8H4Program,
    AttentionDecodeFusedFp8H8Program,
    AttentionDecodeFusedFp8H12Program,
    AttentionDecodeFusedFp8H16Program,
    AttentionDecodeRowsProgram,
    AttentionDecodeRowsFp8Program,
    AttentionDecodeRowsFp8H4Program,
    AttentionDecodeRowsFp8H8Program,
    AttentionDecodeRowsFp8H12Program,
    AttentionDecodeRowsFp8H16Program,
    AttentionWideRowsProgram,
    AttentionDecodeInt4KeysProgram,
    KvAppendBatchedInt4KeysFp8ValuesProgram,
    KvAppendBatchedInt4KeysProgram,
    WmmaProbeFp8Program,
    WmmaProbeIu4Program,
    AttentionFlashFp8KeysFp8ValuesProgram,
    AttentionFlashFp8KeysFp8ValuesH4Program,
    AttentionFlashFp8KeysFp8ValuesH8Program,
    AttentionFlashFp8KeysFp8ValuesH12Program,
    AttentionFlashFp8KeysFp8ValuesH16Program,
    AttentionFlashInt4KeysFp8ValuesProgram,
    AttentionFlashInt4KeysProgram,
    Fp8DecodeProbeProgram,
    AttentionDecodeInt4KeysFp8ValuesProgram,
    EmbedGatherProgram,
    AttentionFlashProgram,
    Fp4ProbeProgram,
    Int4DotProbeProgram,
    KvPackInt4Program,
    KvPackNvfp4Program,
    Fp8ProbeProgram,
    TrProbeProgram,
    AttentionPrefillProgram,
    KvAppendBatchedProgram,
    RotaryBatchedProgram,
    PrefillHalfProgram,
    Q6GemmF16Program,
    Q6GemmF16T48Program,
    Q4GemmF16Program,
    Q4GemmF16T48Program,
    Q40GemmF16Program,
    Q40GemmF16T48Program,
    Q40GemmF16T128Program,
    Q5GemmF16Program,
    Q5GemmF16T48Program,
    WmmaProbeF16Program,
    RmsBatchedProgram,
    WmmaProbeProgram,
    WmmaThroughputProgram,
    WmmaRateF16Program,
    WmmaRateFp8Program,
    Q4GemvProgram,
    Q4GemvWave32Program,
    Q6GemvProgram,
    Q8QuantizeProgram,
    F32ArgmaxProgram,
    ArgmaxPickProgram,
    SampledPickProgram,
    SpeculativePickProgram,
    StreamProductBf16Program,
    StreamNormProgram,
    StreamOpsProgram,
    StreamPleGateProgram,
    StreamPleConvProgram,
    StreamAttentionProgram,
    W4a8QuantizeProgram,
    W4a8GateUpProgram,
    W4a8DownProgram,
    W4a8CombineProgram,
    W4a8SiluProgram,
    W4a8GateUpWmmaProgram,
    W4a8DownWmmaProgram,
    W4a8TileXProgram,
    W4a8GateUpWmma16Program,
    W4a8DownWmma16Program,
    NucleusSamplingProgram,
    RmsSumProgram,
    KvAppendProgram,
    AttentionDecodeProgram,
    EndProgram,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EmitterError {
    UnsupportedTarget(String),
    UnsupportedOperands(&'static str),
    UnknownEncoding {
        offset: usize,
    },
    TruncatedEncoding {
        offset: usize,
    },
    RelocationOutOfBounds,
    RelocationAlignment,
    DescriptorInvalid,
    ArtifactInvalid,
    /// **A program's code is longer than a module's code holds** (`object::CODE_BYTES`), named so
    /// a program that outgrew it says so rather than an artifact being invalid.
    ProgramTooLong {
        bytes: usize,
        most: usize,
    },
    HashMismatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProofKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl ProofKernelIr {
    pub const STORE: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 16,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.proof.store.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The flat copy: what a state tier moves bytes with.
///
/// `workgroup_size * quads_per_thread * 16` bytes are moved by one workgroup, and both numbers are
/// here because both are baked into the program — a host that dispatched against a different pair
/// would leave a hole or copy a range twice, and neither is visible in the bytes that come out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyFlatKernelIr {
    pub workgroup_size: u16,
    pub quads_per_thread: u16,
    pub kernarg_bytes: u16,
}

/// **A chained greedy step's prologue** (ABI 44 group 41): one workgroup, a thread a row and a
/// stream of the pass, eight words of arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainIdsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The words a draft never proposes out of a drafter head's logits** (ADR-0016 amendment of 2026-12-16): one wave a
/// row, three words of arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskWordsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The load-only prefetch** (TF-P02-140 stage 2): a pair of waves a workgroup, a range's first byte and its sectors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PrefetchLinesKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl PrefetchLinesKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 16,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.prefetch.ln.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MaskWordsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mask.words.1_");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl ChainIdsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.chain.ids.1__");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl CopyFlatKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        quads_per_thread: 2,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.copy.flat.1__");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.quads_per_thread.to_le_bytes());
        bytes[20..22].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **Up to seven flat copies in one dispatch** (ADR-0049 S24-9): a range count and the workgroups a
/// range takes, then each range's destination, source and quads, each copied with the flat copy's
/// body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyListKernelIr {
    pub workgroup_size: u16,
    pub quads_per_thread: u16,
    pub kernarg_bytes: u16,
}

/// **The column copy** (OLMoE's split cache on a tensor group): a workgroup a row, a thread a quad.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyColumnsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The persistent-kernel road's stage 0 probe** (a diagnostic's): one wave a workgroup, one lane at work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl SyncProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.sync.probe.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **VoxCPM2's element operations** (ADR-0071, `kernel-forge`'s `vox`): one program a workgroup of 256 threads,
/// the operation named by its argument block's first word.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoxOpsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl VoxOpsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 0x90,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.vox.ops.v1\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **The persistent program road's kernels** (TF-P02-140 stage 1): the driver and the bodies it calls, each named by
/// its own tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseKernelIr {
    pub tag: [u8; 16],
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl PhaseKernelIr {
    pub const PHASE_EXCHANGE_FLAGS: Self = Self {
        tag: *b"tf.phase.xflg.v1",
        workgroup_size: 32,
        kernarg_bytes: 24,
    };
    pub const PHASES: Self = Self {
        tag: *b"tf.phases.drv.v1",
        workgroup_size: 512,
        kernarg_bytes: 192,
    };
    pub const PHASE_Q8_GEMM_F16_T1: Self = Self {
        tag: *b"tf.phase.q8t1.v1",
        workgroup_size: 64,
        kernarg_bytes: 192,
    };
    pub const PHASE_STREAM_NORM: Self = Self {
        tag: *b"tf.phase.snrm.v1",
        workgroup_size: 256,
        kernarg_bytes: 192,
    };
    pub const PHASE_BF16_GEMM_F16_T1: Self = Self {
        tag: *b"tf.phase.bft1.v1",
        workgroup_size: 64,
        kernarg_bytes: 192,
    };
    pub const PHASE_CONV_CAUSAL: Self = Self {
        tag: *b"tf.phase.conv.v1",
        workgroup_size: 128,
        kernarg_bytes: 192,
    };
    pub const PHASE_PREFETCH_LINES: Self = Self {
        tag: *b"tf.phase.pfch.v1",
        workgroup_size: 64,
        kernarg_bytes: 192,
    };
    pub const PHASE_ELEMENTWISE: Self = Self {
        tag: *b"tf.phase.elwi.v1",
        workgroup_size: 256,
        kernarg_bytes: 192,
    };
    pub const PHASE_MOE_ROUTE_PARTIALS_E256: Self = Self {
        tag: *b"tf.phase.rtpt.v1",
        workgroup_size: 64,
        kernarg_bytes: 192,
    };
    pub const PHASE_MOE_ROUTE_E256_SHARED: Self = Self {
        tag: *b"tf.phase.rt256v1",
        workgroup_size: 512,
        kernarg_bytes: 192,
    };
    pub const PHASE_Q4_GEMM_F16_EXPERTS_GLU_T1: Self = Self {
        tag: *b"tf.phase.q4gl.v1",
        workgroup_size: 64,
        kernarg_bytes: 192,
    };
    pub const PHASE_Q4_GEMM_F16_EXPERTS_T1: Self = Self {
        tag: *b"tf.phase.q4dn.v1",
        workgroup_size: 64,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(&self.tag);
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **The tensor group's in-kernel handoff** (`tenta_tensor_parallel::flags`): one wave, one lane at work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeFlagsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl ExchangeFlagsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.exchange.flag");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl CopyColumnsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.copy.columns_");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl CopyListKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        quads_per_thread: 2,
        kernarg_bytes: 176,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.copy.list.1__");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.quads_per_thread.to_le_bytes());
        bytes[20..22].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **The same turn over a four-bit key cache, which quantizes the block again.**
///
/// A four-bit code carries no exponent of its own: it stands under a scale chosen for the block,
/// and the turn changes what that block's largest magnitude is. So this reads the pair under the old
/// scale, turns it, reduces the magnitude across the block's sixteen threads, and writes the block
/// under a scale chosen from what the turn produced. That is a second lossy step and the error
/// contract in `tenta-state` carries an accumulated budget for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryInt4KernelIr {
    pub workgroup_size: u16,
    pub pairs_per_head: u16,
    pub kernarg_bytes: u16,
}

/// **The in-place rotary over a half-precision cache: what a grafted span is turned by.**
///
/// One thread owns one pair, and the coefficient index the program forms is
/// `(lane >> shift) << 6 | lane & 63` — so the head width is baked in and a host that pointed this
/// at a cache whose heads are not sixty-four pairs wide would rotate every head by the first one's
/// angles. The shift is a kernarg because it is the caller's choice of ramp or single angle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryHalfKernelIr {
    pub workgroup_size: u16,
    pub pairs_per_head: u16,
    pub kernarg_bytes: u16,
}

impl RotaryInt4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        pairs_per_head: 64,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rotary.int4.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.pairs_per_head.to_le_bytes());
        bytes[20..22].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RotaryHalfKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        pairs_per_head: 64,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rotary.half.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.pairs_per_head.to_le_bytes());
        bytes[20..22].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F32AddKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl F32AddKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..13].copy_from_slice(b"tf.f32.add.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsSumKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl RmsSumKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..13].copy_from_slice(b"tf.rms.sum.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsApplyKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl RmsApplyKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..15].copy_from_slice(b"tf.rms.apply.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryPairKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl RotaryPairKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..17].copy_from_slice(b"tf.rotary.pair.1\0");
        bytes[18..20].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[20..22].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedSiluKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl GatedSiluKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.gated.silu.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4DecodeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl Q4DecodeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 16,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..15].copy_from_slice(b"tf.q4.decode.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F32DotKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmWmmaKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsBatchedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WmmaProbeF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q4_K matrix product over 48 tokens: the 64-token tile with one token tile fewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16T48KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q4_0 matrix product at the wide prompt tile (Gemma 4): the Q4_K program body over the file's Q4_0 blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q40GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q4_0 matrix product over 48 tokens: the 64-token tile with one token tile fewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q40GemmF16T48KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The Q4_0 matrix product at a hundred-and-twenty-eight-token tile** (Gemma 4, 2026-12-16): its blocks and
/// activations staged through local memory, each column the wide tile's sums in the same order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q40GemmF16T128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// The `Q5_K` product at the shape of its `Q4_K` sibling (TF-P02-079).
pub struct Q5GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q5_K matrix product over 48 tokens: the 64-token tile with one token tile fewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q5GemmF16T48KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q6_K matrix product over 48 tokens: the 64-token tile with one token tile fewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemmF16T48KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillHalfKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryBatchedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatchedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionPrefillKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp4ProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The `INT4` key dot product, as the resident cache reader will run it.** A lane answers sixteen
/// elements: three instructions of widening a dword of nibbles into bytes, four `v_dot4_i32_iu8`, one
/// bias removal and two scales — against the sixteen `v_fma_mix_f32` the half-precision path pays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Int4DotProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The `INT4` packing of one key row, paged.** Thirty-two lanes are the thirty-two blocks a
/// position's thousand and twenty-four elements divide into, and one entry of the block table serves
/// the whole group because a position lies in exactly one page.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPackInt4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The `nvfp4` packing of one key and value row.** Sixty-four lanes are the sixty-four blocks a
/// position's thousand and twenty-four elements divide into, so a lane holds a whole block and the
/// peak that chooses its scale never leaves its registers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvPackNvfp4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **Reading an eight-bit float back, in both halves of a register.** The encode probe beside it
/// takes no `op_sel` and the reader cannot do without one, so which two bytes each position selects
/// is proved here rather than in the kernel that depends on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8DecodeProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TrProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The wide NVFP4 matrix product, sixty-four tokens a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The NVFP4 product over a single token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4GemmF16T1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The NVFP4 product over one tile of sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The NVFP4 product over two tiles of sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The wide MXFP4 matrix product, sixty-four tokens a tile (TF-P02-095).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MXFP4 product over 48 tokens a workgroup of 128 rows: the wide product at three token tiles (TF-P02-101).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T48KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MXFP4 product over a single token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MXFP4 product over one tile of sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The verify pass's MXFP4 gate and up products with the gated activation and its quantization
/// as the epilogue (TF-P02-095 S18).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T16GluKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MXFP4 gate and up products of a pass of 33 to 64 tokens, each weight streamed once, with the
/// gated activation and its quantization as the epilogue (TF-P02-131).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T64GluKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The exact BF16 rerank of an approximate head's candidates (TF-P02-095 S19, the lossy decode mode).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16RerankKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The rerank of a head's candidates over a resident `Q6_K` head (TF-P02-104, DSpine over a
/// quantized target head): the BF16 rerank's arguments and sum, each row read as `Q6_K` blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6RerankKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MXFP4 product over two tiles of sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MXFP4 product of a prompt pass, 256 tokens a workgroup with a shared unpack (TF-P02-095 S11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MXFP4 product of a decode batch, 64 tokens a workgroup of 32 rows with a shared unpack
/// (TF-P02-101).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T64KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The prompt's gate and up products with the gated activation and its MXFP4 quantization as the
/// epilogue (TF-P02-095 S16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4GemmF16T256GluKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The dynamic MXFP4 quantize-dequantize of half-precision activations in place (TF-P02-095).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MxQuantizeHalfKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The per-token E4M3 quantize-dequantize of half-precision activations in place (TF-P02-104, the
/// `decode-activation` FP8 option): `MxQuantizeHalf`'s arguments, one workgroup a token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8QuantizeHalfKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The single-token gated activation with the per-token E4M3 quantize-dequantize folded in
/// (TF-P02-104, S2-2): `SiluHalfFlat`'s arguments and grid, the row's maximum and closing counter's
/// address and the workgroups after them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiluHalfFlatFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The wide BF16 matrix product, sixty-four tokens a tile: the BF16 head (TF-P02-095).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The F16 matrix product at the wide prompt tile (Gemma 4): the BF16 program body over a row-major half-precision plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The BF16 product over a single token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16GemmF16T1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The BF16 product over one tile of sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The F16 matrix product at a sixteen-token tile (Gemma 4): the BF16 program body over a row-major half-precision plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The BF16 product over two tiles of sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The F16 matrix product at a hundred-and-twenty-eight-token tile** (Gemma 4's narrowed BF16 release, 2026-12-16):
/// the wide body at eight token tiles, each column still its own sums in the same order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16GemmF16T128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The F16 matrix product at a thirty-two-token tile (Gemma 4): the BF16 program body over a row-major half-precision plane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F16GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The embedding lookup over a resident BF16 table (TF-P02-095).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedGatherBf16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The FP8 path cost probe of the S4 decision, not a product (TF-P02-095).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4Fp8CostProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The embedding lookup over an interleaved resident `Q4_K` table (code 7): the stock Qwen 3.8
/// 27B `Q4_K_M` file's embedding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedGatherQ4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The embedding lookup over a resident `Q5_K` table (TF-P02-089).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedGatherQ5KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The embedding lookup over a resident `Q6_K` table (TF-P02-079).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedGatherQ6KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The MLX affine products and gather** (TF-P02-079, ADR-0016 amendment of 2026-10-07): one
/// source record a program, its tag naming the width and the shape. Not public: nothing outside the
/// emitter builds one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MlxAffineKernelIr {
    tag: [u8; 16],
    workgroup_size: u16,
    kernarg_bytes: u16,
}

impl MlxAffineKernelIr {
    /// The products read their arguments up to the group's shift at 124.
    const GEMM_KERNARG_BYTES: u16 = 128;
    /// The gather reads its arguments up to the group's shift at 32.
    const GATHER_KERNARG_BYTES: u16 = 64;
    /// VoxCPM2's `Q4_K` step products read up to the last epilogue word at 0xb8.
    const Q4K_STEP_KERNARG_BYTES: u16 = 192;

    const fn new(tag: &[u8; 16], workgroup_size: u16, kernarg_bytes: u16) -> Self {
        Self {
            tag: *tag,
            workgroup_size,
            kernarg_bytes,
        }
    }

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(&self.tag);
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The embedding lookup over a resident Q8_0 table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedGatherQ8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedGatherKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The hybrid engine's verify-pass attention over runs of a seat's rows** (TF-P02-021): the wide
/// attention's arithmetic for every row, each position of the seat's cache read once a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWideRowsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionWideRowsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.wide.row");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **The verify pass's attention over runs of a seat's rows** (TF-P02-021): the fused program's
/// arithmetic for every row, with each bank of the seat's cache read once for the whole run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The same decode attention over a four-bit integer key cache.** A lane reads eight bytes of
/// nibbles and one half-precision scale where the variant above reads thirty-two bytes of halves,
/// and takes the product in integers; the value cache is untouched. It quantizes its own query to
/// eight bits once a dispatch and appends the key in the format it reads, because a cache written in
/// one layout and read in another agrees only by accident.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeInt4KeysKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The prompt attention over a four-bit key cache and an eight-bit float value cache.** The value
/// tile enters the matrix unit in the format it is stored in, which takes both operands at eight
/// bits, so the softmax weights narrow with it; the dimension axis comes out interleaved and the
/// output store undoes it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashInt4KeysFp8ValuesKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The prompt attention over a four-bit key cache.** The same program as the half-precision
/// variant in everything but one place: a key tile arrives as nibbles under a block scale and is
/// widened into the operand in registers, so the matrix instruction, the query, the value and the
/// softmax are untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashInt4KeysKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The eight-bit float matrix product, run once over lane-major operands.** Two-register operands
/// and a single-precision accumulator, so neither integer probe answers for it, and a transposing
/// load feeds it in sixteen-bit units — which is why where the two halves of a unit land is the
/// whole question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WmmaProbeFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The four-bit matrix product, run once over lane-major operands.** `K` is thirty-two here rather
/// than the eight-bit instruction's sixteen, so a lane carries twice as many depth positions in the
/// same eight bytes and where the second sixteen land is what this establishes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WmmaProbeIu4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The same decode attention with the value stream in eight-bit floats too.** A value row is a
/// byte an element and is widened two at a time by `v_cvt_pk_f32_fp8`: eight instructions more a
/// position, and half of what the position loop reads of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeInt4KeysFp8ValuesKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The same append with the value narrowed too.** One `v_cvt_pk_fp8_f32` where the sibling takes
/// a `v_cvt_f16_f32`, one byte stored where it stored two, and no doubling of the address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatchedInt4KeysFp8ValuesKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The batched append with the key written in four bits.** A workgroup a position and a wave a
/// block, so the peak a scale is chosen by is a reduction inside a wave; the value is untouched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatchedInt4KeysKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiluHalfKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **A head's norm and rotary in one pass** (TF-P02-079): one wave a head row of a hundred and
/// twenty-eight elements, the answer of the shared norm and the rotary bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadNormRotaryKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The wave32 Q4_K product over two activation columns, which is the shape this backend decodes on.**
///
/// One wave answers one row, a lane holds one whole thirty-two-element sub-block, and the quantized
/// token arrives in three loads. The nibbles a lane unpacks and the scale and minimum it decodes are
/// spent on **both** columns; only the token and the accumulator are doubled. Its highest vector
/// register is `v59` against the one-column form's `v48`, which is eight more registers for twice the
/// tokens.
///
/// It exists beside `q4_gemv_wave32` and not instead of it: that program carries the whole of this
/// backend's continuation and the three frozen controls run through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemvC2KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The Q4_K matrix-vector product over two activation columns.**
///
/// One pass over the weights, two tokens answered. A decode step is bound by that pass — `4.43 GB`
/// in `9.05 ms`, `489 GB/s` against a board measured at `567–605 GB/s` — so two requests should cost
/// what one costs, and until this existed they cost twice.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemvF16C2KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemvF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8GemvF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalfFlatKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiluHalfFlatKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The attention output gate with the MXFP4 activation quantization of its half form folded in
/// (TF-P02-104, dispatch lever E): the elementwise pass's arguments for the sigmoid gate, the half
/// form stored into this card's and, at `0x50`, the other card's gather buffer — one token's flat
/// row, or, with the tile's group bytes and heads at `0x58`, a batched step's tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigmoidGateHalfMxKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// A gated attention head's norm, partial rotary and, for a key head, FP8 E4M3 append in one
/// pass a head row (TF-P02-104, dispatch lever D): every value the norm, the rotary and the append
/// write in turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadNormRotaryFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The single-token gated activation with the MXFP4 activation quantization folded in
/// (TF-P02-104): `SiluHalfFlat`'s arguments, every half `SiluHalfFlat` then `MxQuantizeHalf` leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiluHalfFlatMxKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// Flat rows converted to half precision with the MXFP4 activation quantization folded in
/// (TF-P02-104): `HalfFlat`'s arguments, every half `HalfFlat` then `MxQuantizeHalf` leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalfFlatMxKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8GemmF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// Several narrow rows a workgroup of the weighted normalization (TF-P02-095 S18): `RmsRow`'s
/// arguments and per-row arithmetic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsRowsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The rows RMS normalization whose gate is the logistic alone (Qwen4-35B-A3B's recurrence output gate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsRowsSigmoidKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsRowKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The one-row RMS normalization whose gate is the logistic alone (Qwen4-35B-A3B's recurrence output gate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsRowSigmoidKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct L2RowKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElementwiseKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryPartialKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The interleaved multi-section rotary** (IMROPE, ADR-0065 slice S4a-2): the arguments and walk
/// of [`RotaryPartialKernelIr`], each pair's position read from a per-row table of three ids.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryImropeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvCausalKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaRuleKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The gated delta rule whose carried output gate is the logistic alone (Qwen4-35B-A3B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaRuleSigmoidKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The gated delta rule over a state kept in half precision**: the same arguments and walk as
/// [`DeltaRuleKernelIr`], the state row read and written as halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaRuleF16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The same wide-head scan over a four-bit key cache and an eight-bit float value cache.** The
/// query is quantized to eight bits once for the head so the score is an integer dot product, and a
/// pair of values is widened at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWideInt4KeysFp8ValuesKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWideKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The wide decode attention over the qwen4exp sparse attention's cache (ADR-0068 §9): key blocks of seventeen rows, a row's mask of selected blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWideIndexedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The wide decode attention over the qwen4exp sparse attention's cache (ADR-0068 §9): a row of one key head of 256, key blocks of sixteen rows then two of block keys (ADR-0049 amendment of 2026-12-11), a row's mask of selected blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWideIndexedKv1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWideTiledKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The same wide-head prompt attention over a four-bit key cache and eight-bit float values.**
/// The key tile is widened into the operand in registers with the depth permuted, and the value
/// tile enters the matrix unit in the format it is stored in, which narrows the softmax weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideInt4KeysFp8ValuesKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// Dense `qwen3`'s prompt attention at a head of one hundred and twenty-eight (TF-P02-079).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashH128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// Qwen3-Reranker 4B's prompt attention: thirty-two heads of one hundred and twenty-eight over
/// eight key heads (TF-P02-079 slice 4). The sixteen-head program's arguments and workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashH128x32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The routed engine's prompt attention: sixteen heads of one hundred and twenty-eight over sixteen
/// key heads, a cache row of 2,048 (ADR-0066 amendment of 2026-11-05). The sixteen-head program's
/// arguments and workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashMha128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The batched cache append over a row of 2,048 elements (the routed engine).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatched2048KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The routed engine's decode attention: sixteen heads of 128 over sixteen key heads, a cache row
/// of 2,048, nothing folded in (ADR-0066 amendment of 2026-11-05).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeMha128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The routed engine's verify-pass attention over runs of rows, at the same geometry, no rotary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsMha128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The routed feed-forward's router, top-eight selection and weights, one workgroup a row (ADR-0066).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRouteKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The qwen4exp router (ADR-0068): 256 experts' logits, the top eight renormalised and the shared expert's gate logit beside them, one workgroup a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRouteE256SharedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// Closed gfx1201 wave32 program of the qwen4exp router's partials (ADR-0068): one workgroup eight rows and a pass of thirty-two experts, each lane's sixteen interleaved terms of ADR-0066's product a row stored for the router to fold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRoutePartialsE256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// Closed gfx1201 wave32 program of the qwen4exp router's partials for a pass of 128 rows or more (ADR-0068; a prompt's or a decode step's): one workgroup eight rows and every scored row, each lane four experts' four partials of every row, the decode program's partials bit for bit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRoutePartialsE256RowsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The counting sort of a pass's (row, slot) pairs by expert into sixteen-row tiles (ADR-0066).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeGroupKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The qwen4exp counting sort of a pass's pairs over 256 experts (ADR-0068), one lane an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeGroupE256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The qwen4exp sparse attention's block selection (ADR-0068): each row's top 512 blocks as a bit mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaIndexSelectKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The qwen4exp sparse attention's block scores (ADR-0068): a tile of a seat's rows against 256 block keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaIndexScoresKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The qwen4exp sparse attention's indexer prep (ADR-0068): turned index queries, closing blocks' keys into the pool's index layer, the open block's ring.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaIndexPrepKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// `PrefillHalf` over the rows a pass's expert tiles name (ADR-0066).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeGatherHalfKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The routed experts' `Q4_K` product: the sixteen-token tile over a pass's expert-sorted tiles (ADR-0066).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16ExpertsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The routed experts' Q4_K down product at one row over each tile's own half row (the decode fusion series).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16ExpertsT1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The routed experts' Q4_K gate and up products at the sixteen-token tile fused with their activation (a gathered
/// routed block, a prompt's or a decode step's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16ExpertsGluKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The routed experts' Q4_K gate and up products at one row fused with their activation (the decode fusion series).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16ExpertsGluT1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The routed experts' `Q6_K` product: the sixteen-token tile over a pass's expert-sorted tiles (ADR-0066).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemmF16ExpertsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The weighted combine of a row's expert outputs in ascending expert order, into its residual (ADR-0066).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeCombineKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy W4A8 mode's E4M3 prompt attention over twenty-four heads (TF-P02-095 S18, default off): the
/// half-precision program's arguments and workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy W4A8 mode's E4M3 prompt attention over one card's twelve heads of a tensor-parallel pair (TF-P02-095 S18, default off): the
/// half-precision program's arguments and workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8H12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The lossy W4A8 mode's E4M3 prompt attention over one card's six heads of a tensor-parallel
/// group (ADR-0049 S24-7): the twelve-head program's arguments and workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8H6KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The default FP8 mode's prompt attention over the FP8 E4M3 cache, twenty-four heads (TF-P02-095
/// S23): `AttentionFlashFp8`'s arguments and workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8CacheKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The same over one card's twelve heads of a tensor-parallel pair (TF-P02-095 S23).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8CacheH12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The same over one card's six heads of a tensor-parallel group (ADR-0049 S24-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8CacheH6KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// One card's half of a tensor-parallel pair's prompt attention: twelve heads of two hundred and
/// fifty-six over two key heads (TF-P02-095 S13). The twenty-four-head program's arguments and
/// workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideH12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// Qwen3.5's small hybrids' prompt attention: 8 heads of two hundred and fifty-six over 2 key
/// heads, four query heads to a key head. The twenty-four-head program's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideQ8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// Qwen3.5's small hybrids' prompt attention: 16 heads of two hundred and fifty-six over 4 key
/// heads, four query heads to a key head. The twenty-four-head program's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideQ16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// Qwen4-35B-A3B's prompt attention: sixteen heads of two hundred and fifty-six over two key heads, eight query heads to a key head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideQ16Kv2KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// Qwen4-35B-A3B's sparse prompt attention, a wave's sixteen rows a key head's eight query heads over two tokens
/// (ADR-0068 §9): `AttentionFlashWideQ16Kv2`'s arguments, one wave a workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionHeadRowsQ16Kv2KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One rank's key head of Qwen4-35B-A3B's prompt attention on a tensor group (ADR-0049 amendment of 2026-12-11):
/// `AttentionFlashWideQ16Kv2`'s body and arguments at eight heads over one key head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideQ8Kv1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// `AttentionHeadRowsQ16Kv2` over one rank's key head (ADR-0049 amendment of 2026-12-11): eight heads over one key
/// head, one wave a workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionHeadRowsQ8Kv1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's key head of a tensor-parallel group's prompt attention: six heads of two hundred and
/// fifty-six over one key head (ADR-0049 S24-7). The twenty-four-head program's arguments and
/// workgroup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideH6KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// One sequence slice of a tensor-parallel grid's decode and verify attention (ADR-0049 S24-8): `AttentionWide`'s scan and fold over a slice's compacted cache, each row and head's partial softmax record (head-major, the head stride at 0x78) in place of the attended row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWideGridKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// One sequence slice of a tensor-parallel grid's prompt attention over every key head (ADR-0049 S24-8): `AttentionFlashWide`'s tiles over the slice's compacted cache, the slice and its group's slices at 0x40, partial softmax records in place of the attended rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideGridKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// One sequence slice of a tensor-parallel grid's prompt attention over a key-head group of two key heads (ADR-0049 S24-8): twelve heads of 256, partial softmax records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideGridH12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// One sequence slice of a tensor-parallel grid's prompt attention over a key-head group of one key head (ADR-0049 S24-8): six heads of 256, partial softmax records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideGridH6KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The merge of a tensor-parallel grid's sequence slices (ADR-0049 S24-8): a head's partial softmax records of up to eight slices folded in slice order into the attended row, one wave a row and head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionGridMergeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 4 heads of 128 over 1 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashH4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 8 heads of 128 over 2 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashH8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 12 heads of 128 over 3 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashH12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 16 heads of 128 over 4 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashH16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 4 heads of 128 over 1 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedH4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 8 heads of 128 over 2 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedH8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 12 heads of 128 over 3 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedH12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 16 heads of 128 over 4 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedH16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 4 heads of 128 over 1 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsH4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 8 heads of 128 over 2 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsH8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 12 heads of 128 over 3 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsH12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 16 heads of 128 over 4 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsH16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The batched cache append over a row of 128 elements: one card's key head of a dense tensor-parallel group (ADR-0049 S24-7b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatched128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The batched cache append over a row of 384 elements: one card's three key heads of a dense tensor-parallel group (ADR-0049 S24-7b).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatched384KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The batched rotary over tokens of any number of heads of 128, the token found by a division (ADR-0049 S24-7b: three key heads of a dense tensor-parallel group's card).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryBatchedHeadsKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy FP8 cache prototype's append over a cache row of 512 (TF-P02-095 S14, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8R512KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The FP8 cache's append over a cache row of 256: one card's key head of a tensor-parallel group
/// (ADR-0049 S24-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8R256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The batched append of the dense engine's FP8 cache over heads of 128 (ADR-0050 amendment of 2026-11-27, lossy, the operator's word only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8H128KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 4 heads of 128 over 1 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8H128Keys1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 8 heads of 128 over 2 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8H128Keys2KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 12 heads of 128 over 3 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8H128Keys3KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 16 heads of 128 over 4 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8H128Keys4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy FP8 cache prototype's append over a cache row of 1024 (TF-P02-095 S14, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendFp8R1024KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy FP8 cache prototype's attention for prompts, verify runs and steps (TF-P02-095 S14, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The fold of the FP8 cache prototype's attention slices (TF-P02-095 S14, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFp8FoldKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The FP8 cache prototype's attention of a verify run's query tiles over one shared copy of each
/// key tile, three or four waves a workgroup (TF-P02-104, lever B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFp8SharedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy W4A8 prompt product prototype: MXFP4 weights by E4M3 activations on the eight-bit matrix instruction (TF-P02-095 S14, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4W4a8T256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The `Q4_0` prompt product on the eight-bit matrix instruction: its workgroup and argument block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q40W4a8T256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The MLX affine 4-bit prompt product on the eight-bit matrix instruction: its workgroup and argument block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlxAffineQ4W4a8T256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// A lossy W4A8 decode and verify product prototype (TF-P02-104 S2-3, default off): the prompt W4A8
/// product's arithmetic at a narrow shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4W4a8R32T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// A lossy W4A8 decode and verify product prototype (TF-P02-104 S2-3, default off): the prompt W4A8
/// product's arithmetic at a narrow shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4W4a8R64T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// A lossy W4A8 decode and verify product prototype (TF-P02-104 S2-3, default off): the prompt W4A8
/// product's arithmetic at a narrow shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mxfp4W4a8R64T64KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The per-token E4M3 activation quantizer of the FP8 W8A8 product (TF-P02-139).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ChannelActivationKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The first half of a tensor group's FP8 activation quantization (TF-P02-139).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ChannelMaximumKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The FP8 W8A8 prompt product of a release's FP8 matrices as released (TF-P02-139, resident code 199).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ChannelT256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// An FP8 W8A8 decode and verify product (TF-P02-139): the prompt product's arithmetic at thirty-two rows by sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ChannelR32T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// An FP8 W8A8 decode and verify product (TF-P02-139): the prompt product's arithmetic at sixty-four rows by sixteen tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ChannelR64T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// An FP8 W8A8 verify and short-prompt product (TF-P02-139): the prompt product's arithmetic at sixty-four rows by sixty-four tokens.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8ChannelR64T64KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The NVFP4 product of a prompt pass, 256 tokens a workgroup with a shared unpack (TF-P02-139): the MXFP4 prompt product's shape over NVFP4's step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4GemmF16T256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy W4A8 prototype's activation quantization to E4M3 under a token's scale (TF-P02-095 S14, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MxActivationFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy W4A8 prototype's hidden-state normalization straight into the product's E4M3 operand
/// (TF-P02-095 S17, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RmsFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy W4A8 prototype's E4M3 quantization of the gated activation (TF-P02-095 S17, default
/// off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HalfFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The prompt tile's half-precision conversion with the MXFP4 activation quantization folded in
/// (TF-P02-095 S16): `PrefillHalf`'s arguments, every half `PrefillHalf` then `MxQuantizeHalf` leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillHalfMxKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl PrefillHalfMxKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.pf.half.mx.1_");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The gated activation into the tile with the MXFP4 activation quantization folded in
/// (TF-P02-095 S16): `SiluHalf`'s arguments, every half `SiluHalf` then `MxQuantizeHalf` leave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SiluHalfMxKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl SiluHalfMxKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.silu.half.mx1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The diagnostic real-time stamp (TF-P02-095 S16): one wave stores the device clock into a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StampKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The first half of the lossy W4A8 prototype's activation quantization: each token's largest magnitude over a part of its tiles (TF-P02-095 S14, default off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MxActivationFp8MaximumKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashWideKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The two matrix products over a thirty-two-token tile, which is what a small batch wants.**
///
/// The wide tile is sixty-four tokens and costs what sixty-four cost whatever it holds. This is the
/// same generated program at half that width — `TOKEN_TILES = 2`, which is a shape the generator is
/// valid at, unlike the one-tile form whose flat specialisation exists precisely because the tiled
/// shape is not.
/// **The same product at one token tile, which is the width that does not work.** Kept only so the
/// differential that shows it can be run: see `TF-P02-052`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q4_0 matrix product at a sixteen-token tile (Gemma 4): the Q4_K program body over the file's Q4_0 blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q40GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q4_0 product of a one-row pass (Gemma 4's decode of one seat): the sixteen-token tile's program over token
/// zero of its tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q40GemmF16T1cKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// The `Q5_K` product at the shape of its `Q4_K` sibling (TF-P02-079).
pub struct Q5GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The Q4_0 matrix product at a thirty-two-token tile (Gemma 4): the Q4_K program body over the file's Q4_0 blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q40GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// The `Q5_K` product at the shape of its `Q4_K` sibling (TF-P02-079).
pub struct Q5GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The `Q6_K` half of the micro pair. A layer's projections are a mix of the two quantisations, so a
/// batch that could narrow only one would still pay the wider tile for the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The `Q6_K` half of the same pair: a layer's projections are a mix of the two quantisations, and a
/// batch that could narrow only one would still pay the wide tile for the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemmF16T1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
pub struct Q4GemmF16T1cKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
/// The `Q5_K` product at the shape of its `Q4_K` sibling (TF-P02-079).
pub struct Q5GemmF16T1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemmF16T1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
pub struct Q6GemmF16T1cKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8GemmF16T1KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The one-token `Q8_0` product with its next stage's loads in flight** (2026-12-18): `Q8GemmF16T1`'s arguments and
/// bits, launched for the planes `kernels::product::Q8_T1_AHEAD` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8GemmF16T1AheadKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The `Q8_0` narrow pair.** `Q4_K` and `Q6_K` had a sixteen- and a thirty-two-token tile from
/// `TF-P02-052`; `Q8_0` had a hundred and twenty-eight and a single token and nothing between them,
/// which made it the encoding that set the floor for every batched pass that carries it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8GemmF16T16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8GemmF16T32KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaChunkedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The lossy W4A8 mode's gated delta rule of a prompt on the matrix unit (TF-P02-095 S17, default
/// off).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaWmmaKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The gated delta rule of a prompt on the matrix unit near single precision (ADR-0050 amendment of 2026-12-10, plan role delta-rule-product, lossy): every product three bfloat16 products of its operands split in two halves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaSplitKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrefillQuantizeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemmWmmaKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WmmaProbeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4GemvKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q6GemvKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q8QuantizeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// The nucleus sampler's shape: the workgroup it is dispatched with and the argument block it
/// reads. **The argument block is eighty bytes and the highest offset a caller writes is
/// seventy-two**, so a caller that adds a word without moving this number would hand the card an
/// argument it never fetched.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NucleusSamplingKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl NucleusSamplingKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.nucleus.smp.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F32ArgmaxKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl F32ArgmaxKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.f32.argmax.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **The greedy pick's shape** (ADR-0063): the argmax program's workgroup and its three arguments,
/// then the record's address at byte twenty-four, the share buffer at thirty-two and the workgroups and
/// a share's length at forty (zero: one workgroup alone).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArgmaxPickKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The sampled pick's shape** (ABI 45 group 42): one workgroup of 256 threads a row, and a
/// sixty-four byte argument block: the row, its length, top-k, the scale, the mass, the seed, the
/// position, the selection word and the record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SampledPickKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The speculative pick's shape** (ABI 46 group 42): one workgroup of 256 threads a row, and a
/// 192-byte argument block: the sampled pick's, the draft token's lane, then the sixteen candidate
/// ids and their sixteen drafter weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpeculativePickKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl SpeculativePickKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.f32.specpick1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **The W4A8 int8 expert product's programs** (ADR-0050 amendment of 2026-11-12, definition
/// version 1, TF-P02-138 F3a): each one's tag, workgroup and 64-byte argument block. Not yet in
/// [`crate::kernels::program::Program`]: the engine slice that serves Flash-Next adds them there;
/// until then `kernels::w4a8::W4a8Runner` loads them on their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W4a8KernelIr {
    pub tag: [u8; 16],
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

/// **The Flash-Next stream engine's programs** (ADR-0068, TF-P02-138 F3b): each one's tag,
/// workgroup and argument block, loaded by `kernels::stream::StreamRunner` beside the W4A8
/// programs and the recurrence's two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamKernelIr {
    pub tag: [u8; 16],
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl StreamKernelIr {
    pub const PRODUCT_BF16: Self = Self::new(*b"tf.stream.prod.1", 64);
    pub const NORM: Self = Self::new(*b"tf.stream.norm.1", 160);
    pub const OPS: Self = Self::new(*b"tf.stream.ops.v1", 112);
    pub const PLE_GATE: Self = Self::new(*b"tf.stream.pleg.1", 48);
    pub const PLE_CONV: Self = Self::new(*b"tf.stream.plec.1", 64);
    pub const ATTENTION: Self = Self::new(*b"tf.stream.attn.1", 64);

    const fn new(tag: [u8; 16], kernarg_bytes: u16) -> Self {
        Self {
            tag,
            workgroup_size: 256,
            kernarg_bytes,
        }
    }

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(&self.tag);
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl W4a8KernelIr {
    pub const QUANTIZE: Self = Self::new(*b"tf.w4a8.q8b32.v1");
    pub const GATE_UP: Self = Self::new(*b"tf.w4a8.gateup.1");
    pub const DOWN: Self = Self::new(*b"tf.w4a8.down.v1 ");
    pub const COMBINE: Self = Self::new(*b"tf.w4a8.combine1");
    pub const SILU: Self = Self::new(*b"tf.w4a8.silu.v1 ");
    pub const TILE_X: Self = Self::new(*b"tf.w4a8.tilex.v1");
    pub const GATE_UP_WMMA16: Self = Self {
        tag: *b"tf.w4a8.gumm16.1",
        workgroup_size: 128,
        kernarg_bytes: 80,
    };
    pub const DOWN_WMMA16: Self = Self {
        tag: *b"tf.w4a8.dnmm16.1",
        workgroup_size: 256,
        kernarg_bytes: 80,
    };
    pub const GATE_UP_WMMA: Self = Self {
        tag: *b"tf.w4a8.guwmma.1",
        workgroup_size: 128,
        kernarg_bytes: 80,
    };
    pub const DOWN_WMMA: Self = Self {
        tag: *b"tf.w4a8.dnwmma.1",
        workgroup_size: 256,
        kernarg_bytes: 80,
    };

    const fn new(tag: [u8; 16]) -> Self {
        Self {
            tag,
            workgroup_size: 256,
            kernarg_bytes: 64,
        }
    }

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(&self.tag);
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl SampledPickKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.f32.sampled.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl ArgmaxPickKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.f32.pick.1\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q8QuantizeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q8.quantize.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl KvAppendKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..15].copy_from_slice(b"tf.kv.append.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionDecodeKernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..17].copy_from_slice(b"tf.attn.decode.1\0");
        bytes[18..20].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[20..22].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemvKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..13].copy_from_slice(b"tf.q6.gemv.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemmWmmaKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemm.wmma\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RmsBatchedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        // Fifty-six: the residual add folded into this program on 2026-08-29 took the addend pointer
        // at `0x18`, which was already inside the block, and the scalar that turns it off at `0x28`,
        // which was not; the half-precision tiling folded in beside it took a second output at
        // `0x30`.
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rms.batched\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl WmmaProbeF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.wmma.f16.prb\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemm.f16\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemmF16T48KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.t48.v1\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q40GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemm.f16\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q40GemmF16T48KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q40.t48.v1\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q40GemmF16T128KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q40.t128.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q5GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q5.gemm.f16\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q5GemmF16T48KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q5.t48.v1\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.gemm.f16.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemmF16T48KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.t48.v1\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl PrefillHalfKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // Thirty-six: the contraction slice added on 2026-08-29 takes a shift at `0x1c`.
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.prefill.half\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RotaryBatchedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rotary.batchd");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvAppendBatchedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // forty bytes of arguments, then the row fold of `TF-P02-066` at forty-eight: a table, a shift
        // and a row count
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.append.bat");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionPrefillKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.prefill\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Int4DotProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.int4.dot.prob");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvPackInt4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..15].copy_from_slice(b"tf.kv.pack.int4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvPackNvfp4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.pack.nvfp4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp4ProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp4.probe.e2m");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8DecodeProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8.decode.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8ProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8.probe.cvt");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl TrProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.tr.probe.b128");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flash.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Nvfp4GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.nvfp4.gemm.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Nvfp4GemmF16T1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.nvfp4.t1.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Nvfp4GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.nvfp4.t16.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Nvfp4GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.nvfp4.t32.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the two levels of a cut sum end the block (ADR-0049 slice S24-3)
        kernarg_bytes: 152,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.gemm.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T48KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        // the two levels of a cut sum end the block (ADR-0049 slice S24-3)
        kernarg_bytes: 152,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t48.v1.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t1.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t16.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T16GluKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t16glu.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T64GluKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t64glu.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6RerankKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.rerank.v1.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Bf16RerankKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.rerank.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T32KernelIr {
    pub const V1: Self = Self {
        // two waves of sixteen rows (TF-P02-131)
        workgroup_size: 64,
        // the two levels of a cut sum end the block (ADR-0049 slice S24-3)
        kernarg_bytes: 152,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t32.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T256GluKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.glu.v1.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        // the two levels of a cut sum end the block (ADR-0049 slice S24-3)
        kernarg_bytes: 152,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t256.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4GemmF16T64KernelIr {
    pub const V1: Self = Self {
        // two waves of sixteen rows (TF-P02-131)
        workgroup_size: 64,
        // the 256-token product's block: the two levels of a cut sum end it
        kernarg_bytes: 152,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.t64.v1.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl SiluHalfFlatFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the codes form's E4M3 tile and scale at `0x38` and `0x40` (TF-P02-104 S2-2b)
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.silu.flatfp8\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8QuantizeHalfKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the E4M3 tile and the token scales of the codes form (TF-P02-104 S2-2b) after the five words
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8.qdq.half1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MxQuantizeHalfKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mx.qdq.half.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Bf16GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.gemm.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl F16GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.gemm.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Bf16GemmF16T1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.t1.v1\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Bf16GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.t16.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl F16GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.t16.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Bf16GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.t32.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl F16GemmF16T128KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.f16.t128.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl F16GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.bf16.t32.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl EmbedGatherBf16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.embed.bf16.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4Fp8CostProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.fp8cost");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl EmbedGatherQ4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.embed.q4.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl EmbedGatherQ5KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.embed.q5.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl EmbedGatherQ6KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.embed.q6.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl EmbedGatherQ8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.embed.q8.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl EmbedGatherKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.embed.gather\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The dense engine's verify-pass attention over runs of a seat's rows, over its FP8 cache (ADR-0050
/// amendment of 2026-11-27): `AttentionDecodeRows`'s workgroup and arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 4 heads of 128 over 1 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsFp8H4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 8 heads of 128 over 2 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsFp8H8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 12 heads of 128 over 3 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsFp8H12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 16 heads of 128 over 4 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeRowsFp8H16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionDecodeRowsFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dec.f8rw");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsFp8H4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8row.h4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsFp8H8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8row.h8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsFp8H12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8ro.h12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsFp8H16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8ro.h16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionDecodeRowsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dec.rows");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The dense engine's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): the
/// half-precision program's arguments, the step's key appended as E4M3 codes under the head's
/// power-of-two scale and its value as plain E4M3 codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedFp8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 4 heads of 128 over 1 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedFp8H4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 8 heads of 128 over 2 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedFp8H8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 12 heads of 128 over 3 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedFp8H12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 16 heads of 128 over 4 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionDecodeFusedFp8H16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionDecodeFusedFp8KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dec.f8fu");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedFp8H4KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fus.h4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedFp8H8KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fus.h8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedFp8H12KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fu.h12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedFp8H16KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fu.h16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionDecodeFusedKernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dec.fuse");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The dense engine's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): E4M3 keys
/// under a power-of-two scale a position and key head, widened exactly into the half-precision operand, and
/// plain E4M3 values in the eight-bit matrix product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8KeysFp8ValuesKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 4 heads of 128 over 1 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8KeysFp8ValuesH4KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 8 heads of 128 over 2 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8KeysFp8ValuesH8KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 12 heads of 128 over 3 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8KeysFp8ValuesH12KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 16 heads of 128 over 4 key heads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashFp8KeysFp8ValuesH16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionFlashFp8KeysFp8ValuesKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flsh.f8f");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashFp8KeysFp8ValuesH4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fla.h4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashFp8KeysFp8ValuesH8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fla.h8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashFp8KeysFp8ValuesH12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fl.h12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashFp8KeysFp8ValuesH16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f8fl.h16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashInt4KeysFp8ValuesKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flsh.i4f");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashInt4KeysKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flsh.i4\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl WmmaProbeFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.wmma.probe.f8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl WmmaProbeIu4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.wmma.probe.i4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvAppendBatchedInt4KeysFp8ValuesKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app.b.i4f8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvAppendBatchedInt4KeysKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app.b.int4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionDecodeInt4KeysFp8ValuesKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dec.i4f8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionDecodeInt4KeysKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dec.int4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The rotary over adjacent pairs at per-pair frequencies from a table (TF-P02-079, Nemotron).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotaryPairsTableKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl RotaryPairsTableKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        // the table at forty, then the row fold of `TF-P02-066` at forty-eight, as the rotary's
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rot.pairs.tbl");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The column-wise mean of a run of rows (TF-P02-079, ABI 19's mean pooling).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowMeanKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl RowMeanKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.row.mean.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The batched cache append over a row of 512 elements (TF-P02-079, Nemotron).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatched512KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The batched cache append of a row of 512 into the qwen4exp sparse attention's cache (ADR-0068 §9): key blocks of seventeen rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatched512IndexedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The batched cache append of a row of 256 (one key head of a tensor group's card, ADR-0049 amendment of 2026-12-11) into the qwen4exp sparse attention's cache (ADR-0068 §9): key blocks of sixteen rows then two of block keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatched256IndexedKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
/// The batched cache append over a row of 256 elements: one card's key head of a tensor-parallel
/// group (ADR-0049 S24-7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvAppendBatched256KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl KvAppendBatched512KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.append.512");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendBatched512IndexedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app512idx\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendBatched256IndexedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app256idx\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendBatched256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.append.256");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The DFlash drafter's block attention: 32 heads of 128 over 8, no causal mask, radius 2047
/// (TF-P02-021).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashDflashKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionFlashDflashKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dflash.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The DFlash drafter's two-tap convolution with per-token deltas (TF-P02-021).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct F32Top16KernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl F32Top16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.f32.top16.1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The DSpine drafter's block attention: `AttentionFlashDflash`'s geometry, causal, radius 8191,
/// sixteen splits (TF-P02-104 S3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashDspineKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionFlashDspineKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };
    /// `AttentionFlashDspineSeats`: the table of every seat's records at `0x0`.
    pub const SEATS: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 16,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dspine.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// One program of the DSpine code bridge (TF-P02-104 S3): a workgroup of 256 threads a row, its
/// canonical name and its arguments' bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DspineBridgeKernelIr {
    pub name: [u8; 16],
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl DspineBridgeKernelIr {
    /// `DspineRowScale`: out, in, norms, width, inverse divisor, epsilon, scale.
    pub const ROW_SCALE: Self = Self {
        name: *b"tf.dspine.scale1",
        workgroup_size: 256,
        kernarg_bytes: 48,
    };
    /// `DspineMessage`: out, packed, bias, rank, block mask.
    pub const MESSAGE: Self = Self {
        name: *b"tf.dspine.msg.1_",
        workgroup_size: 256,
        kernarg_bytes: 32,
    };
    /// `DspineRankSum`: out, slots, count, stride, ranks, BF16.
    pub const RANK_SUM: Self = Self {
        name: *b"tf.dspine.sum.1_",
        workgroup_size: 256,
        kernarg_bytes: 32,
    };
    /// `DspineFinish`: residual, delta, norms, width, block mask.
    pub const FINISH: Self = Self {
        name: *b"tf.dspine.fin.1_",
        workgroup_size: 256,
        kernarg_bytes: 32,
    };
    /// `DspineResolve`: rows out, positions, slice-local rows, per row, slice length.
    pub const RESOLVE: Self = Self {
        name: *b"tf.dspine.res.1_",
        workgroup_size: 32,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(&self.name);
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DflashConvKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl DflashConvKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.dflash.conv.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// Bidirectional prompt attention at 32 heads of 64 over 8 (TF-P02-079, Nemotron).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashH64x32BidirectionalKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}

impl AttentionFlashH64x32BidirectionalKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f64x32bi");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl HeadNormRotaryKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        // the output, source and weights, the heads and first position, and four scalars
        kernarg_bytes: 48,
    };
    /// `HeadNormRotaryRows`: `V1`'s arguments and each row's position table at `0x30`.
    pub const ROWS: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.head.norm.rot");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl SiluHalfKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // Fifty-six: the slice of the width added on 2026-08-29 takes a shift at `0x30`.
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.silu.half.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemvC2KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemv.w32c2");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemvF16C2KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemv.c2.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemvF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemv.f16\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q8GemvF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q8.gemv.f16\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl HalfFlatKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.half.flat.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl SiluHalfFlatKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.silu.flat.v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl SigmoidGateHalfMxKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 104,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.gate.sigmx1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl HeadNormRotaryFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 112,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.head.nrfp8v1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl HalfFlatMxKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.half.flatmx1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl SiluHalfFlatMxKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.silu.flatmx1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q8GemmF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-q8gemmf1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RmsRowsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-rmsrows1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl RmsRowsSigmoidKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rmsrows.sigmo");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RmsRowKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the two words at `0x48` name the tile the half form goes to, since `TF-P02-063`; the two
        // addresses at `0x50` and the row count at `0x60` name the partials of an exchange the
        // normalization adds to the row first, when it is handed them (ADR-0048); the word at
        // `0x68` folds the MXFP4 activation quantization into the half form (TF-P02-095 S17), or
        // the E4M3 one, whose codes form names its tile and scales at `0x70` and `0x78` (TF-P02-104
        // S2-2b)
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-rmsrow16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl RmsRowSigmoidKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the two words at `0x48` name the tile the half form goes to, since `TF-P02-063`; the two
        // addresses at `0x50` and the row count at `0x60` name the partials of an exchange the
        // normalization adds to the row first, when it is handed them (ADR-0048); the word at
        // `0x68` folds the MXFP4 activation quantization into the half form (TF-P02-095 S17), or
        // the E4M3 one, whose codes form names its tile and scales at `0x70` and `0x78` (TF-P02-104
        // S2-2b)
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rmsrow.sigmoi");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl L2RowKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the same body as the root-mean-square row, and the same block
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-l2row-v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl ElementwiseKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 88,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-elemwis1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RotaryImropeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the rotary's block and its fold, then the position table and the three sections, which
        // end at eighty-four
        kernarg_bytes: 96,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-rotimro1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RotaryPartialKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the fold of `TF-P02-066` fits inside the block the rotary always declared: its arguments end
        // at forty-eight and the table, the shift and the row count take the sixteen above
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-rotpart1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl ConvCausalKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // sixty bytes of arguments, then the row fold of `TF-P02-066` at sixty-four: a table, a shift
        // and a row count
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-convcau1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl DeltaRuleKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        // a hundred and thirty-six bytes of arguments, then the row fold of `TF-P02-066` at a hundred
        // and forty-four: a table, a shift and a row count; then the convolution and tile words of
        // TF-P02-095 S22 at a hundred and sixty
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-deltarul");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl DeltaRuleSigmoidKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        // a hundred and thirty-six bytes of arguments, then the row fold of `TF-P02-066` at a hundred
        // and forty-four: a table, a shift and a row count; then the convolution and tile words of
        // TF-P02-095 S22 at a hundred and sixty
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.deltarul.sigm");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl DeltaRuleF16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-deltar16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionWideInt4KeysFp8ValuesKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the seat's row of the block table stands above the fold at a hundred and twelve
        kernarg_bytes: 120,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-attnwi4f");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionWideKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the three pointers and the two counts a sliced head needs stand above the sixty-four the
        // whole-head form uses, and are zero when a head is not cut; the row fold of `TF-P02-066`
        // stands above them at ninety-six, and the seat's row of the block table above that
        kernarg_bytes: 120,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-attnwide");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionWideIndexedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the wide attention's hundred and twenty, then the mask at 0x80 and a row's words at 0x88
        kernarg_bytes: 144,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.wideidx\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionWideIndexedKv1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // the wide attention's hundred and twenty, then the mask at 0x80 and a row's words at 0x88
        kernarg_bytes: 144,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.wideidx1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionWideTiledKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        // sixty-four is every argument this program had; the seat's row of the block table stands
        // above them at that offset, and this kernel carries no fold to stand above it
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-attntile");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashWideInt4KeysFp8ValuesKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flshw.i4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashH128KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flash128");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashH128x32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.f128x32\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashMha128KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.mha128\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvAppendBatched2048KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.append2048");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// **A share program's source identity** (OLMoE's split cache on a tensor group): the whole program's, its key heads
/// in the last byte, so a share and the whole are never one module.
const fn share_identity(mut bytes: [u8; 24], key_heads: u8) -> [u8; 24] {
    bytes[23] = key_heads;
    bytes
}

impl AttentionDecodeMha128KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dec.mha\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionDecodeRowsMha128KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.drow.mha");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MoeRouteKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.moe.route\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl MoeRouteE256SharedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 104,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.moe.route256\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl MoeRoutePartialsE256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"moe-rt-parts-256");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl MoeRoutePartialsE256RowsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"moe-rt-rows-e256");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MoeGroupKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.moe.group\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl MoeGroupE256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.moe.group256\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl QsaIndexSelectKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 1024,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.qsa.select\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl QsaIndexScoresKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.qsa.scores\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl QsaIndexPrepKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 112,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.qsa.prep\0\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MoeGatherHalfKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.moe.gather.hf");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemmF16ExpertsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 144,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemm.exprt");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl Q4GemmF16ExpertsT1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.exprt.dn.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl Q4GemmF16ExpertsGluKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.exprt.gluT");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl Q4GemmF16ExpertsGluT1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.exprt.glu1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemmF16ExpertsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 144,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.gemm.exprt");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MoeCombineKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.moe.combine\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flfp8.24");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashFp8H12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flfp8.12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashFp8H6KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flfp8.06");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashFp8CacheKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flfp8c24");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashFp8CacheH12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flfp8c12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashFp8CacheH6KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flfp8c06");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashWideH12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fw256h12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashWideQ8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fw256q8\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashWideQ16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fw256q16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashWideQ16Kv2KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fw256q2\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashWideQ8Kv1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fw256k1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionHeadRowsQ16Kv2KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.hr256q2\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionHeadRowsQ8Kv1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 80,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.hr256k1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashWideH6KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fw256h06");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionWideGridKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.widegrid");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashWideGridKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 192,
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fwgrid24");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashWideGridH12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 192,
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fwgrid12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashWideGridH6KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 192,
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fwgrid06");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionGridMergeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 88,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.gridmrge");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashH4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flash.h4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashH8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flash.h8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashH12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flsh.h12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionFlashH16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 56,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flsh.h16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedH4KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dfuse.h4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedH8KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dfuse.h8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedH12KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dfus.h12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeFusedH16KernelIr {
    /// The kernarg holds the walk word past the first 128 bytes
    /// (`kernels::chunk::ATTENTION_DECODE_WALK_WORD`).
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 136,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.dfus.h16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsH4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.drows.h4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsH8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.drows.h8");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsH12KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.drow.h12");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl AttentionDecodeRowsH16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 512,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.drow.h16");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendBatched128KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.append.128");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendBatched384KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.append.384");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl RotaryBatchedHeadsKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rotary.heads\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvAppendFp8R512KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.fp8.r512\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendFp8R256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.fp8.r256\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvAppendFp8H128KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.fp8.h128\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendFp8H128Keys1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app.f8.ks1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendFp8H128Keys2KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app.f8.ks2");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendFp8H128Keys3KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app.f8.ks3");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl KvAppendFp8H128Keys4KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.app.f8.ks4");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl KvAppendFp8R1024KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.kv.fp8.r1024\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 96,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fp8.v1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFp8SharedKernelIr {
    pub const THREE: Self = Self {
        workgroup_size: 96,
        kernarg_bytes: 96,
    };
    pub const FOUR: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 96,
    };
    pub const FIVE: Self = Self {
        workgroup_size: 160,
        kernarg_bytes: 96,
    };
    pub const SIX: Self = Self {
        workgroup_size: 192,
        kernarg_bytes: 96,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fp8.shrd");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFp8FoldKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.fp8.fold");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4W4a8R32T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.w4a8.r32t16\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4W4a8R64T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.w4a8.r64t16\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4W4a8R64T64KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.w4a8.r64t64\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8ChannelMaximumKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8ch.max\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8ChannelActivationKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8ch.act\0\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8ChannelT256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8ch.t256\0\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8ChannelR32T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8ch.r32t16\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8ChannelR64T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8ch.r64t16\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Fp8ChannelR64T64KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.fp8ch.r64t64\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Nvfp4GemmF16T256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        // the MXFP4 prompt product's block, the two levels of a cut sum at its end
        kernarg_bytes: 152,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.nvfp4.t256.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MlxAffineQ4W4a8T256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 72,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mlxq4.w4a8.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q40W4a8T256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 120,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4_0.w4a8.v1.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Mxfp4W4a8T256KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 160,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mxfp4.w4a8.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl HalfFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.half.fp8.v1..");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl RmsFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 120,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.rms.fp8.v1...");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MxActivationFp8KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 48,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mx.act.fp8.v1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl StampKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 16,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.stamp.clock.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl MxActivationFp8MaximumKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.mx.act.fp8.mx");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl AttentionFlashWideKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.attn.flashw.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemm.t16.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q40GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q40.gemm.t16.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

/// The Q4_K product of a lone decode row (plan role 23, ADR-0050 amendment of 2026-12-07): a row's steps split over
/// `kernels::qwen::LONE_ROW_WAVES_PER_ROW` wave32s, `LONE_ROW_ROWS_PER_GROUP` rows a workgroup, over the flat half row
/// (`tile_column` false) or token zero of the sixteen-token half tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Q4LoneRowKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
    pub tile_column: bool,
}

impl Q4LoneRowKernelIr {
    pub const V1: Self = Self {
        workgroup_size: crate::kernels::qwen::LONE_ROW_WORKGROUP_THREADS,
        kernarg_bytes: 128,
        tile_column: false,
    };

    pub const COLUMN_V1: Self = Self {
        tile_column: true,
        ..Self::V1
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(if self.tile_column {
            b"tf.q4k.lone.col."
        } else {
            b"tf.q4k.lone.row."
        });
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q40GemmF16T1cKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q40.gemm.t1c.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q5GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q5.gemm.t16.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemm.t32.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q40GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q40.gemm.t32.");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q5GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q5.gemm.t32.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.gemm.t16.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.gemm.t32.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemmF16T1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-q4gemmf1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl Q4GemmF16T1cKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q4.gemm.t1c.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q5GemmF16T1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-q5gemmf1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemmF16T1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-q6gemmf1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl Q6GemmF16T1cKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 128,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.gemm.t1c.1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q8GemmF16T1KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 184,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-q8gemmf1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q8GemmF16T1AheadKernelIr {
    pub const V1: Self = Self {
        workgroup_size: Q8GemmF16T1KernelIr::V1.workgroup_size,
        kernarg_bytes: Q8GemmF16T1KernelIr::V1.kernarg_bytes,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q8.gemm.t1a.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q8GemmF16T16KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q8.gemm.t16.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q8GemmF16T32KernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 192,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q8.gemm.t32.v");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl DeltaWmmaKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 88,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-deltawmm");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
impl DeltaSplitKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 88,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-deltaspl");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl DeltaChunkedKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 128,
        kernarg_bytes: 88,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"gfx1201-deltachk");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl PrefillQuantizeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 16,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.prefill.quant");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q6GemmWmmaKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.q6.gemm.wmma\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl WmmaProbeKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 32,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..14].copy_from_slice(b"tf.wmma.i8.1\0\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl Q4GemvKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 40,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..13].copy_from_slice(b"tf.q4.gemv.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

impl F32DotKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 24,
    };

    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..13].copy_from_slice(b"tf.f32.dot.1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Emitter;

impl Emitter {
    pub fn for_target(target: &str) -> Result<Self, EmitterError> {
        if target == "gfx1201" {
            Ok(Self)
        } else {
            Err(EmitterError::UnsupportedTarget(target.to_owned()))
        }
    }

    #[must_use]
    pub const fn gfx1201() -> Self {
        Self
    }

    pub fn encode(
        self,
        instruction: Instruction,
        output: &mut Vec<u8>,
    ) -> Result<(), EmitterError> {
        let bytes: &[u8] = match instruction {
            Instruction::LoadKernargs {
                destination:
                    RegisterRange {
                        base: Sgpr(4),
                        count: 4,
                    },
                source:
                    RegisterRange {
                        base: Sgpr(0),
                        count: 2,
                    },
                byte_offset: 0,
            } => &[0x00, 0x41, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8],
            Instruction::LoadKernargs {
                destination:
                    RegisterRange {
                        base: Sgpr(8),
                        count: 2,
                    },
                source:
                    RegisterRange {
                        base: Sgpr(0),
                        count: 2,
                    },
                byte_offset: 16,
            } => &[0x00, 0x22, 0x00, 0xf4, 0x10, 0x00, 0x00, 0xf8],
            Instruction::LoadKernargs {
                destination:
                    RegisterRange {
                        base: Sgpr(8),
                        count: 4,
                    },
                source:
                    RegisterRange {
                        base: Sgpr(0),
                        count: 2,
                    },
                byte_offset: 16,
            } => &[0x00, 0x42, 0x00, 0xf4, 0x10, 0x00, 0x00, 0xf8],
            Instruction::LoadKernargs {
                destination:
                    RegisterRange {
                        base: Sgpr(4),
                        count: 8,
                    },
                source:
                    RegisterRange {
                        base: Sgpr(0),
                        count: 2,
                    },
                byte_offset: 0,
            } => &[0x00, 0x61, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8],
            Instruction::LoadKernargs {
                destination:
                    RegisterRange {
                        base: Sgpr(12),
                        count: 2,
                    },
                source:
                    RegisterRange {
                        base: Sgpr(0),
                        count: 2,
                    },
                byte_offset: 32,
            } => &[0x00, 0x23, 0x00, 0xf4, 0x20, 0x00, 0x00, 0xf8],
            Instruction::WaitKernargs => &[0x00, 0x00, 0xc7, 0xbf],
            Instruction::GlobalIdX {
                destination: Vgpr(1),
                workgroup_id: Ttmp(9),
                workgroup_shift: 8,
                workitem_id: Vgpr(0),
            } => &[0x01, 0x00, 0x46, 0xd6, 0x75, 0x10, 0x01, 0x04],
            Instruction::GlobalIdX {
                destination: Vgpr(2),
                workgroup_id: Ttmp(9),
                workgroup_shift: 8,
                workitem_id: Vgpr(0),
            } => &[0x02, 0x00, 0x46, 0xd6, 0x75, 0x10, 0x01, 0x04],
            Instruction::GlobalIdX {
                destination: Vgpr(1),
                workgroup_id: Ttmp(9),
                workgroup_shift: 6,
                workitem_id: Vgpr(0),
            } => &[0x01, 0x00, 0x46, 0xd6, 0x75, 0x0c, 0x01, 0x04],
            Instruction::GlobalIdX {
                destination: Vgpr(2),
                workgroup_id: Ttmp(9),
                workgroup_shift: 6,
                workitem_id: Vgpr(0),
            } => &[0x02, 0x00, 0x46, 0xd6, 0x75, 0x0c, 0x01, 0x04],
            Instruction::ElementByteOffset {
                destination: Vgpr(1),
                element_shift: 2,
                source: Vgpr(1),
            } => &[0x82, 0x02, 0x02, 0x30],
            Instruction::ElementByteOffset {
                destination: Vgpr(1),
                element_shift: 3,
                source: Vgpr(1),
            } => &[0x83, 0x02, 0x02, 0x30],
            Instruction::ElementByteOffset {
                destination: Vgpr(2),
                element_shift: 2,
                source: Vgpr(2),
            } => &[0x82, 0x04, 0x04, 0x30],
            Instruction::AddImmediateU32 {
                destination: Vgpr(3),
                immediate: 4,
                source: Vgpr(1),
            } => &[0x84, 0x02, 0x06, 0x4a],
            Instruction::MoveScalar {
                destination: Vgpr(2),
                source: Sgpr(6),
            } => &[0x06, 0x02, 0x04, 0x7e],
            Instruction::MoveScalar {
                destination: Vgpr(5),
                source: Sgpr(12),
            } => &[0x0c, 0x02, 0x0a, 0x7e],
            Instruction::MoveScalar {
                destination: Vgpr(5),
                source: Sgpr(13),
            } => &[0x0d, 0x02, 0x0a, 0x7e],
            Instruction::MoveScalar {
                destination: Vgpr(4),
                source: Sgpr(10),
            } => &[0x0a, 0x02, 0x08, 0x7e],
            Instruction::MoveScalar {
                destination: Vgpr(5),
                source: Sgpr(11),
            } => &[0x0b, 0x02, 0x0a, 0x7e],
            Instruction::MoveImmediateZero {
                destination: Vgpr(3),
            } => &[0x80, 0x02, 0x06, 0x7e],
            Instruction::MoveImmediateZero {
                destination: Vgpr(4),
            } => &[0x80, 0x02, 0x08, 0x7e],
            Instruction::LoadSystemB32 {
                destination: Vgpr(2),
                byte_offset: Vgpr(1),
                base:
                    RegisterRange {
                        base: Sgpr(6),
                        count: 2,
                    },
            } => &[
                0x06, 0x00, 0x05, 0xee, 0x02, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00,
            ],
            Instruction::LoadSystemB32 {
                destination: Vgpr(3),
                byte_offset: Vgpr(1),
                base:
                    RegisterRange {
                        base: Sgpr(8),
                        count: 2,
                    },
            } => &[
                0x08, 0x00, 0x05, 0xee, 0x03, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00,
            ],
            Instruction::LoadSystemB32 {
                destination: Vgpr(4),
                byte_offset: Vgpr(4),
                base:
                    RegisterRange {
                        base: Sgpr(10),
                        count: 2,
                    },
            } => &[
                0x0a, 0x00, 0x05, 0xee, 0x04, 0x00, 0x0c, 0x00, 0x04, 0x00, 0x00, 0x00,
            ],
            Instruction::LoadSystemB32 {
                destination: Vgpr(4),
                byte_offset: Vgpr(1),
                base:
                    RegisterRange {
                        base: Sgpr(6),
                        count: 2,
                    },
            } => &[
                0x06, 0x00, 0x05, 0xee, 0x04, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00,
            ],
            Instruction::LoadSystemB32 {
                destination: Vgpr(5),
                byte_offset: Vgpr(3),
                base:
                    RegisterRange {
                        base: Sgpr(6),
                        count: 2,
                    },
            } => &[
                0x06, 0x00, 0x05, 0xee, 0x05, 0x00, 0x0c, 0x00, 0x03, 0x00, 0x00, 0x00,
            ],
            Instruction::LoadSystemB32 {
                destination: Vgpr(6),
                byte_offset: Vgpr(2),
                base:
                    RegisterRange {
                        base: Sgpr(8),
                        count: 2,
                    },
            } => &[
                0x08, 0x00, 0x05, 0xee, 0x06, 0x00, 0x0c, 0x00, 0x02, 0x00, 0x00, 0x00,
            ],
            Instruction::LoadSystemB32 {
                destination: Vgpr(7),
                byte_offset: Vgpr(2),
                base:
                    RegisterRange {
                        base: Sgpr(10),
                        count: 2,
                    },
            } => &[
                0x0a, 0x00, 0x05, 0xee, 0x07, 0x00, 0x0c, 0x00, 0x02, 0x00, 0x00, 0x00,
            ],
            Instruction::WaitLoads => &[0x00, 0x00, 0xc0, 0xbf],
            Instruction::AddF32 {
                destination: Vgpr(2),
                left: Vgpr(2),
                right: Vgpr(3),
            } => &[0x02, 0x07, 0x04, 0x06],
            Instruction::AddF32 {
                destination: Vgpr(4),
                left: Vgpr(4),
                right: Vgpr(5),
            } => &[0x04, 0x0b, 0x08, 0x06],
            Instruction::AddF32 {
                destination: Vgpr(8),
                left: Vgpr(8),
                right: Vgpr(9),
            } => &[0x08, 0x13, 0x10, 0x06],
            Instruction::SubtractF32 {
                destination: Vgpr(4),
                left: Vgpr(4),
                right: Vgpr(5),
            } => &[0x04, 0x0b, 0x08, 0x08],
            Instruction::MultiplyF32 {
                destination: Vgpr(2),
                left: Vgpr(2),
                right: Vgpr(2),
            } => &[0x02, 0x05, 0x04, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(4),
                left: Vgpr(4),
                right: Vgpr(5),
            } => &[0x04, 0x0b, 0x08, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(2),
                left: Vgpr(2),
                right: Vgpr(3),
            } => &[0x02, 0x07, 0x04, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(2),
                left: Vgpr(2),
                right: Vgpr(4),
            } => &[0x02, 0x09, 0x04, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(8),
                left: Vgpr(4),
                right: Vgpr(7),
            } => &[0x04, 0x0f, 0x10, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(9),
                left: Vgpr(5),
                right: Vgpr(6),
            } => &[0x05, 0x0d, 0x12, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(4),
                left: Vgpr(4),
                right: Vgpr(6),
            } => &[0x04, 0x0d, 0x08, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(5),
                left: Vgpr(5),
                right: Vgpr(7),
            } => &[0x05, 0x0f, 0x0a, 0x10],
            Instruction::MultiplyF32 {
                destination: Vgpr(4),
                left: Vgpr(2),
                right: Vgpr(4),
            } => &[0x02, 0x09, 0x08, 0x10],
            Instruction::ReciprocalSqrtF32 {
                destination: Vgpr(4),
                source: Vgpr(4),
            } => &[0x04, 0x5d, 0x08, 0x7e],
            Instruction::Exponential2F32 {
                destination: Vgpr(4),
                source: Vgpr(4),
            } => &[0x04, 0x4b, 0x08, 0x7e],
            Instruction::ReciprocalF32 {
                destination: Vgpr(4),
                source: Vgpr(4),
            } => &[0x04, 0x55, 0x08, 0x7e],
            Instruction::AtomicAddSystemF32 {
                byte_offset: Vgpr(3),
                value: Vgpr(2),
                base:
                    RegisterRange {
                        base: Sgpr(4),
                        count: 2,
                    },
            } => &[
                0x04, 0x80, 0x15, 0xee, 0x00, 0x00, 0x0c, 0x01, 0x03, 0x00, 0x00, 0x00,
            ],
            Instruction::StoreSystemB32 {
                byte_offset: Vgpr(1),
                value: Vgpr(2),
                base:
                    RegisterRange {
                        base: Sgpr(4),
                        count: 2,
                    },
            } => &[
                0x04, 0x80, 0x06, 0xee, 0x00, 0x00, 0x0c, 0x01, 0x01, 0x00, 0x00, 0x00,
            ],
            Instruction::StoreSystemB32 {
                byte_offset: Vgpr(3),
                value: Vgpr(8),
                base:
                    RegisterRange {
                        base: Sgpr(4),
                        count: 2,
                    },
            } => &[
                0x04, 0x80, 0x06, 0xee, 0x00, 0x00, 0x0c, 0x04, 0x03, 0x00, 0x00, 0x00,
            ],
            Instruction::StoreSystemB32 {
                byte_offset: Vgpr(1),
                value: Vgpr(4),
                base:
                    RegisterRange {
                        base: Sgpr(4),
                        count: 2,
                    },
            } => &[
                0x04, 0x80, 0x06, 0xee, 0x00, 0x00, 0x0c, 0x02, 0x01, 0x00, 0x00, 0x00,
            ],
            Instruction::WaitStores => &[0x00, 0x00, 0xc1, 0xbf],
            Instruction::Q4Decode(step) => q4::encode(step),
            Instruction::RmsBatchedProgram => {
                output.extend_from_slice(&rms_batched::program());
                return Ok(());
            }
            Instruction::WmmaProbeF16Program => {
                output.extend_from_slice(&wmma_probe_f16::program());
                return Ok(());
            }
            Instruction::Q4GemmF16Program => {
                output.extend_from_slice(&q4_gemm_f16::program());
                return Ok(());
            }
            Instruction::Q4GemmF16T48Program => {
                output.extend_from_slice(&q4_gemm_f16_t48::program());
                return Ok(());
            }
            Instruction::Q40GemmF16Program => {
                output.extend_from_slice(&q4_0_gemm_f16::program());
                return Ok(());
            }
            Instruction::Q40GemmF16T48Program => {
                output.extend_from_slice(&q4_0_gemm_f16_t48::program());
                return Ok(());
            }
            Instruction::Q40GemmF16T128Program => {
                output.extend_from_slice(&q4_0_gemm_f16_t128::program());
                return Ok(());
            }
            Instruction::Q5GemmF16Program => {
                output.extend_from_slice(&q5_gemm_f16::program());
                return Ok(());
            }
            Instruction::Q5GemmF16T48Program => {
                output.extend_from_slice(&q5_gemm_f16_t48::program());
                return Ok(());
            }
            Instruction::Q6GemmF16Program => {
                output.extend_from_slice(&q6_gemm_f16::program());
                return Ok(());
            }
            Instruction::Q6GemmF16T48Program => {
                output.extend_from_slice(&q6_gemm_f16_t48::program());
                return Ok(());
            }
            Instruction::PrefillHalfProgram => {
                output.extend_from_slice(&prefill_half::program());
                return Ok(());
            }
            Instruction::RotaryBatchedProgram => {
                output.extend_from_slice(&rotary_batched::program());
                return Ok(());
            }
            Instruction::KvAppendBatchedProgram => {
                output.extend_from_slice(&kv_append_batched::program());
                return Ok(());
            }
            Instruction::AttentionPrefillProgram => {
                output.extend_from_slice(&attention_prefill::program());
                return Ok(());
            }
            Instruction::Int4DotProbeProgram => {
                output.extend_from_slice(&int4_dot_probe::program());
                return Ok(());
            }
            Instruction::KvPackInt4Program => {
                output.extend_from_slice(&kv_pack_int4::program());
                return Ok(());
            }
            Instruction::KvPackNvfp4Program => {
                output.extend_from_slice(&kv_pack_nvfp4::program());
                return Ok(());
            }
            Instruction::Fp4ProbeProgram => {
                output.extend_from_slice(&fp4_probe::program());
                return Ok(());
            }
            Instruction::Fp8ProbeProgram => {
                output.extend_from_slice(&fp8_probe::program());
                return Ok(());
            }
            Instruction::TrProbeProgram => {
                output.extend_from_slice(&tr_probe::program());
                return Ok(());
            }
            Instruction::AttentionFlashProgram => {
                output.extend_from_slice(&attention_flash::program());
                return Ok(());
            }
            Instruction::Nvfp4GemmF16Program => {
                output.extend_from_slice(&nvfp4_gemm_f16::program());
                return Ok(());
            }
            Instruction::Nvfp4GemmF16T1Program => {
                output.extend_from_slice(&nvfp4_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::Nvfp4GemmF16T16Program => {
                output.extend_from_slice(&nvfp4_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Nvfp4GemmF16T32Program => {
                output.extend_from_slice(&nvfp4_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16Program => {
                output.extend_from_slice(&mxfp4_gemm_f16::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T48Program => {
                output.extend_from_slice(&mxfp4_gemm_f16_t48::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T1Program => {
                output.extend_from_slice(&mxfp4_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::Bf16RerankProgram => {
                output.extend_from_slice(&bf16_rerank::program());
                return Ok(());
            }
            Instruction::Q6RerankProgram => {
                output.extend_from_slice(&q6_rerank::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T16GluProgram => {
                output.extend_from_slice(&mxfp4_gemm_f16_t16_glu::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T64GluProgram => {
                output.extend_from_slice(&mxfp4_gemm_f16_t64_glu::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T16Program => {
                output.extend_from_slice(&mxfp4_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T32Program => {
                output.extend_from_slice(&mxfp4_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T256Program => {
                output.extend_from_slice(&mxfp4_gemm_f16_t256::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T64Program => {
                output.extend_from_slice(&mxfp4_gemm_f16_t64::program());
                return Ok(());
            }
            Instruction::Mxfp4GemmF16T256GluProgram => {
                output.extend_from_slice(&mxfp4_gemm_f16_t256_glu::program());
                return Ok(());
            }
            Instruction::MxQuantizeHalfProgram => {
                output.extend_from_slice(&mx_quantize_half::program());
                return Ok(());
            }
            Instruction::Fp8QuantizeHalfProgram => {
                output.extend_from_slice(&fp8_quantize_half::program());
                return Ok(());
            }
            Instruction::SiluHalfFlatFp8Program => {
                output.extend_from_slice(&silu_half_flat_fp8::program());
                return Ok(());
            }
            Instruction::Bf16GemmF16Program => {
                output.extend_from_slice(&bf16_gemm_f16::program());
                return Ok(());
            }
            Instruction::F16GemmF16Program => {
                output.extend_from_slice(&f16_gemm_f16::program());
                return Ok(());
            }
            Instruction::Bf16GemmF16T1Program => {
                output.extend_from_slice(&bf16_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::Bf16GemmF16T16Program => {
                output.extend_from_slice(&bf16_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::F16GemmF16T16Program => {
                output.extend_from_slice(&f16_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::F16GemmF16T128Program => {
                output.extend_from_slice(&f16_gemm_f16_t128::program());
                return Ok(());
            }
            Instruction::Bf16GemmF16T32Program => {
                output.extend_from_slice(&bf16_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::F16GemmF16T32Program => {
                output.extend_from_slice(&f16_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::EmbedGatherBf16Program => {
                output.extend_from_slice(&embed_gather_bf16::program());
                return Ok(());
            }
            Instruction::Mxfp4Fp8CostProbeProgram => {
                output.extend_from_slice(&mxfp4_fp8_cost_probe::program());
                return Ok(());
            }
            Instruction::EmbedGatherQ4Program => {
                output.extend_from_slice(&embed_gather_q4::program());
                return Ok(());
            }
            Instruction::EmbedGatherQ5Program => {
                output.extend_from_slice(&embed_gather_q5::program());
                return Ok(());
            }
            Instruction::EmbedGatherQ6Program => {
                output.extend_from_slice(&embed_gather_q6::program());
                return Ok(());
            }
            Instruction::MlxAffineQ2GemmF16Program => {
                output.extend_from_slice(&mlx_affine_q2_gemm_f16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ2GemmF16T32Program => {
                output.extend_from_slice(&mlx_affine_q2_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::MlxAffineQ2GemmF16T16Program => {
                output.extend_from_slice(&mlx_affine_q2_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ2GemmF16T1Program => {
                output.extend_from_slice(&mlx_affine_q2_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::MlxAffineQ3GemmF16Program => {
                output.extend_from_slice(&mlx_affine_q3_gemm_f16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ3GemmF16T32Program => {
                output.extend_from_slice(&mlx_affine_q3_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::MlxAffineQ3GemmF16T16Program => {
                output.extend_from_slice(&mlx_affine_q3_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ3GemmF16T1Program => {
                output.extend_from_slice(&mlx_affine_q3_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::MlxAffineQ4GemmF16Program => {
                output.extend_from_slice(&mlx_affine_q4_gemm_f16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ4GemmF16T32Program => {
                output.extend_from_slice(&mlx_affine_q4_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::MlxAffineQ4GemmF16T16Program => {
                output.extend_from_slice(&mlx_affine_q4_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Q4kStepGemmF16Program => {
                output.extend_from_slice(&q4k_step_gemm_f16::program());
                return Ok(());
            }
            Instruction::Q4kStepGemmF16T32Program => {
                output.extend_from_slice(&q4k_step_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Q4kStepGemmF16T16Program => {
                output.extend_from_slice(&q4k_step_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Q4kInt8QuantizeProgram => {
                output.extend_from_slice(&q4k_int8_quantize::program());
                return Ok(());
            }
            Instruction::Q4kInt8D16Program => {
                output.extend_from_slice(&q4k_int8_d16::program());
                return Ok(());
            }
            Instruction::Q4kInt8CompactProgram => {
                output.extend_from_slice(&q4k_int8_compact::program());
                return Ok(());
            }
            Instruction::Q4kInt8T32Program => {
                output.extend_from_slice(&q4k_int8_t32::program());
                return Ok(());
            }
            Instruction::Q4kInt8C32Program => {
                output.extend_from_slice(&q4k_int8_c32::program());
                return Ok(());
            }
            Instruction::Q4kInt8T64Program => {
                output.extend_from_slice(&q4k_int8_t64::program());
                return Ok(());
            }
            Instruction::Q4kInt8C64Program => {
                output.extend_from_slice(&q4k_int8_c64::program());
                return Ok(());
            }
            Instruction::Q4kInt8T128Program => {
                output.extend_from_slice(&q4k_int8_t128::program());
                return Ok(());
            }
            Instruction::Q4kInt8C128Program => {
                output.extend_from_slice(&q4k_int8_c128::program());
                return Ok(());
            }
            Instruction::MlxAffineQ4GemmF16T1Program => {
                output.extend_from_slice(&mlx_affine_q4_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::MlxAffineQ4GemmF16T1cProgram => {
                output.extend_from_slice(&mlx_affine_q4_gemm_f16_t1c::program());
                return Ok(());
            }
            Instruction::MlxAffineQ5GemmF16Program => {
                output.extend_from_slice(&mlx_affine_q5_gemm_f16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ5GemmF16T32Program => {
                output.extend_from_slice(&mlx_affine_q5_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::MlxAffineQ5GemmF16T16Program => {
                output.extend_from_slice(&mlx_affine_q5_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ5GemmF16T1Program => {
                output.extend_from_slice(&mlx_affine_q5_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::MlxAffineQ6GemmF16Program => {
                output.extend_from_slice(&mlx_affine_q6_gemm_f16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ6GemmF16T32Program => {
                output.extend_from_slice(&mlx_affine_q6_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::MlxAffineQ6GemmF16T16Program => {
                output.extend_from_slice(&mlx_affine_q6_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ6GemmF16T1Program => {
                output.extend_from_slice(&mlx_affine_q6_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::MlxAffineQ8GemmF16Program => {
                output.extend_from_slice(&mlx_affine_q8_gemm_f16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ8GemmF16T32Program => {
                output.extend_from_slice(&mlx_affine_q8_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::MlxAffineQ8GemmF16T16Program => {
                output.extend_from_slice(&mlx_affine_q8_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::MlxAffineQ8GemmF16T1Program => {
                output.extend_from_slice(&mlx_affine_q8_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::MlxAffineQ8GemmF16T1cProgram => {
                output.extend_from_slice(&mlx_affine_q8_gemm_f16_t1c::program());
                return Ok(());
            }
            Instruction::MlxAffineGatherProgram => {
                output.extend_from_slice(&mlx_affine_gather::program());
                return Ok(());
            }
            Instruction::AttentionFlashH128Program => {
                output.extend_from_slice(&attention_flash_h128::program());
                return Ok(());
            }
            Instruction::AttentionFlashH128x32Program => {
                output.extend_from_slice(&attention_flash_h128x32::program());
                return Ok(());
            }
            Instruction::AttentionFlashMha128Program => {
                output.extend_from_slice(&attention_flash_mha128::program());
                return Ok(());
            }
            Instruction::KvAppendBatched2048Program => {
                output.extend_from_slice(&kv_append_batched_2048::program());
                return Ok(());
            }
            Instruction::AttentionDecodeMha128Program => {
                output.extend_from_slice(&attention_decode_mha128::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsMha128Program => {
                output.extend_from_slice(&attention_decode_rows_mha128::program());
                return Ok(());
            }
            Instruction::AttentionFlashH128x32H16Program => {
                output.extend_from_slice(&attention_flash_h128x32_h16::program());
                return Ok(());
            }
            Instruction::AttentionFlashH128x32H8Program => {
                output.extend_from_slice(&attention_flash_h128x32_h8::program());
                return Ok(());
            }
            Instruction::AttentionFlashMha128H4Program => {
                output.extend_from_slice(&attention_flash_mha128_h4::program());
                return Ok(());
            }
            Instruction::AttentionFlashMha128H8Program => {
                output.extend_from_slice(&attention_flash_mha128_h8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeMha128H4Program => {
                output.extend_from_slice(&attention_decode_mha128_h4::program());
                return Ok(());
            }
            Instruction::AttentionDecodeMha128H8Program => {
                output.extend_from_slice(&attention_decode_mha128_h8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsMha128H4Program => {
                output.extend_from_slice(&attention_decode_rows_mha128_h4::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsMha128H8Program => {
                output.extend_from_slice(&attention_decode_rows_mha128_h8::program());
                return Ok(());
            }
            Instruction::CopyColumnsProgram => {
                output.extend_from_slice(&copy_columns::program());
                return Ok(());
            }
            Instruction::ExchangeFlagsProgram => {
                output.extend_from_slice(&exchange_flags::program());
                return Ok(());
            }
            Instruction::SyncProbeProgram => {
                output.extend_from_slice(&sync_probe::program());
                return Ok(());
            }
            Instruction::VoxOpsProgram => {
                output.extend_from_slice(&vox_ops::program());
                return Ok(());
            }
            Instruction::AttentionFlashVoxSeatsProgram => {
                output.extend_from_slice(&attention_flash_vox_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashVoxBidirectionalSeatsProgram => {
                output.extend_from_slice(&attention_flash_vox_bidirectional_seats::program());
                return Ok(());
            }
            Instruction::PhaseExchangeFlagsProgram => {
                output.extend_from_slice(&phase_exchange_flags::program());
                return Ok(());
            }
            Instruction::PhasesProgram => {
                output.extend_from_slice(&phases::program());
                return Ok(());
            }
            Instruction::PhaseQ8GemmF16T1Program => {
                output.extend_from_slice(&phase_q8_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::PhaseStreamNormProgram => {
                output.extend_from_slice(&phase_stream_norm::program());
                return Ok(());
            }
            Instruction::PhaseBf16GemmF16T1Program => {
                output.extend_from_slice(&phase_bf16_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::PhaseConvCausalProgram => {
                output.extend_from_slice(&phase_conv_causal::program());
                return Ok(());
            }
            Instruction::PhasePrefetchLinesProgram => {
                output.extend_from_slice(&phase_prefetch_lines::program());
                return Ok(());
            }
            Instruction::PhaseElementwiseProgram => {
                output.extend_from_slice(&phase_elementwise::program());
                return Ok(());
            }
            Instruction::PrefetchLinesProgram => {
                output.extend_from_slice(&prefetch_lines::program());
                return Ok(());
            }
            Instruction::PhaseMoeRoutePartialsE256Program => {
                output.extend_from_slice(&phase_moe_route_partials_e256::program());
                return Ok(());
            }
            Instruction::PhaseMoeRouteE256SharedProgram => {
                output.extend_from_slice(&phase_moe_route_e256_shared::program());
                return Ok(());
            }
            Instruction::PhaseQ4GemmF16ExpertsGluT1Program => {
                output.extend_from_slice(&phase_q4_gemm_f16_experts_glu_t1::program());
                return Ok(());
            }
            Instruction::PhaseQ4GemmF16ExpertsT1Program => {
                output.extend_from_slice(&phase_q4_gemm_f16_experts_t1::program());
                return Ok(());
            }
            Instruction::MoeRouteProgram => {
                output.extend_from_slice(&moe_route::program());
                return Ok(());
            }
            Instruction::MoeRouteE256SharedProgram => {
                output.extend_from_slice(&moe_route_e256_shared::program());
                return Ok(());
            }
            Instruction::MoeRoutePartialsE256Program => {
                output.extend_from_slice(&moe_route_partials_e256::program());
                return Ok(());
            }
            Instruction::MoeRoutePartialsE256RowsProgram => {
                output.extend_from_slice(&moe_route_partials_e256_rows::program());
                return Ok(());
            }
            Instruction::MoeGroupProgram => {
                output.extend_from_slice(&moe_group::program());
                return Ok(());
            }
            Instruction::MoeGroupE256Program => {
                output.extend_from_slice(&moe_group_e256::program());
                return Ok(());
            }
            Instruction::QsaIndexSelectProgram => {
                output.extend_from_slice(&qsa_index_select::program());
                return Ok(());
            }
            Instruction::QsaIndexScoresProgram => {
                output.extend_from_slice(&qsa_index_scores::program());
                return Ok(());
            }
            Instruction::QsaIndexPrepProgram => {
                output.extend_from_slice(&qsa_index_prep::program());
                return Ok(());
            }
            Instruction::MoeGatherHalfProgram => {
                output.extend_from_slice(&moe_gather_half::program());
                return Ok(());
            }
            Instruction::Q4GemmF16ExpertsProgram => {
                output.extend_from_slice(&q4_gemm_f16_experts::program());
                return Ok(());
            }
            Instruction::Q4GemmF16ExpertsT1Program => {
                output.extend_from_slice(&q4_gemm_f16_experts_t1::program());
                return Ok(());
            }
            Instruction::Q4GemmF16ExpertsGluProgram => {
                output.extend_from_slice(&q4_gemm_f16_experts_glu::program());
                return Ok(());
            }
            Instruction::Q4GemmF16ExpertsGluT1Program => {
                output.extend_from_slice(&q4_gemm_f16_experts_glu_t1::program());
                return Ok(());
            }
            Instruction::Q6GemmF16ExpertsProgram => {
                output.extend_from_slice(&q6_gemm_f16_experts::program());
                return Ok(());
            }
            Instruction::MoeCombineProgram => {
                output.extend_from_slice(&moe_combine::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8Program => {
                output.extend_from_slice(&attention_flash_fp8::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8H12Program => {
                output.extend_from_slice(&attention_flash_fp8_h12::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8H6Program => {
                output.extend_from_slice(&attention_flash_fp8_h6::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8CacheProgram => {
                output.extend_from_slice(&attention_flash_fp8_cache::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8CacheH12Program => {
                output.extend_from_slice(&attention_flash_fp8_cache_h12::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8CacheH6Program => {
                output.extend_from_slice(&attention_flash_fp8_cache_h6::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideH12Program => {
                output.extend_from_slice(&attention_flash_wide_h12::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideQ8Program => {
                output.extend_from_slice(&attention_flash_wide_q8::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideQ4Program => {
                output.extend_from_slice(&attention_flash_wide_q4::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideQ16Program => {
                output.extend_from_slice(&attention_flash_wide_q16::program());
                return Ok(());
            }
            Instruction::AttentionHeadRowsQ16Kv2Program => {
                output.extend_from_slice(&attention_head_rows_q16_kv2::program());
                return Ok(());
            }
            Instruction::AttentionHeadRowsQ8Kv1Program => {
                output.extend_from_slice(&attention_head_rows_q8_kv1::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideQ16Kv2Program => {
                output.extend_from_slice(&attention_flash_wide_q16_kv2::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideQ8Kv1Program => {
                output.extend_from_slice(&attention_flash_wide_q8_kv1::program());
                return Ok(());
            }
            Instruction::AttentionFlashH4Program => {
                output.extend_from_slice(&attention_flash_h4::program());
                return Ok(());
            }
            Instruction::AttentionFlashH8Program => {
                output.extend_from_slice(&attention_flash_h8::program());
                return Ok(());
            }
            Instruction::AttentionFlashH12Program => {
                output.extend_from_slice(&attention_flash_h12::program());
                return Ok(());
            }
            Instruction::AttentionFlashH16Program => {
                output.extend_from_slice(&attention_flash_h16::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedH4Program => {
                output.extend_from_slice(&attention_decode_fused_h4::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedH8Program => {
                output.extend_from_slice(&attention_decode_fused_h8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedH12Program => {
                output.extend_from_slice(&attention_decode_fused_h12::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedH16Program => {
                output.extend_from_slice(&attention_decode_fused_h16::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsH4Program => {
                output.extend_from_slice(&attention_decode_rows_h4::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsH8Program => {
                output.extend_from_slice(&attention_decode_rows_h8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsH12Program => {
                output.extend_from_slice(&attention_decode_rows_h12::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsH16Program => {
                output.extend_from_slice(&attention_decode_rows_h16::program());
                return Ok(());
            }
            Instruction::KvAppendBatched128Program => {
                output.extend_from_slice(&kv_append_batched_128::program());
                return Ok(());
            }
            Instruction::KvAppendBatched384Program => {
                output.extend_from_slice(&kv_append_batched_384::program());
                return Ok(());
            }
            Instruction::RotaryBatchedHeadsProgram => {
                output.extend_from_slice(&rotary_batched_heads::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideH6Program => {
                output.extend_from_slice(&attention_flash_wide_h6::program());
                return Ok(());
            }
            Instruction::AttentionWideGridProgram => {
                output.extend_from_slice(&attention_wide_grid::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideGridProgram => {
                output.extend_from_slice(&attention_flash_wide_grid::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideGridH12Program => {
                output.extend_from_slice(&attention_flash_wide_grid_h12::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideGridH6Program => {
                output.extend_from_slice(&attention_flash_wide_grid_h6::program());
                return Ok(());
            }
            Instruction::AttentionGridMergeProgram => {
                output.extend_from_slice(&attention_grid_merge::program());
                return Ok(());
            }
            Instruction::MxActivationFp8MaximumProgram => {
                output.extend_from_slice(&mx_activation_fp8_maximum::program());
                return Ok(());
            }
            Instruction::StampProgram => {
                output.extend_from_slice(&stamp::program());
                return Ok(());
            }
            Instruction::PrefillHalfMxProgram => {
                output.extend_from_slice(&prefill_half_mx::program());
                return Ok(());
            }
            Instruction::SiluHalfMxProgram => {
                output.extend_from_slice(&silu_half_mx::program());
                return Ok(());
            }
            Instruction::MxActivationFp8Program => {
                output.extend_from_slice(&mx_activation_fp8::program());
                return Ok(());
            }
            Instruction::RmsFp8Program => {
                output.extend_from_slice(&rms_fp8::program());
                return Ok(());
            }
            Instruction::HalfFp8Program => {
                output.extend_from_slice(&half_fp8::program());
                return Ok(());
            }
            Instruction::Mxfp4W4a8T256Program => {
                output.extend_from_slice(&mxfp4_w4a8_t256::program());
                return Ok(());
            }
            Instruction::Q40W4a8T256Program => {
                output.extend_from_slice(&q4_0_w4a8_t256::program());
                return Ok(());
            }
            Instruction::MlxAffineQ4W4a8T256Program => {
                output.extend_from_slice(&mlx_affine_q4_w4a8_t256::program());
                return Ok(());
            }
            Instruction::Mxfp4W4a8R32T16Program => {
                output.extend_from_slice(&mxfp4_w4a8_r32_t16::program());
                return Ok(());
            }
            Instruction::Mxfp4W4a8R64T16Program => {
                output.extend_from_slice(&mxfp4_w4a8_r64_t16::program());
                return Ok(());
            }
            Instruction::Mxfp4W4a8R64T64Program => {
                output.extend_from_slice(&mxfp4_w4a8_r64_t64::program());
                return Ok(());
            }
            Instruction::Fp8ChannelActivationProgram => {
                output.extend_from_slice(&fp8_channel_activation::program());
                return Ok(());
            }
            Instruction::Fp8ChannelMaximumProgram => {
                output.extend_from_slice(&fp8_channel_maximum::program());
                return Ok(());
            }
            Instruction::Fp8ChannelT256Program => {
                output.extend_from_slice(&fp8_channel_t256::program());
                return Ok(());
            }
            Instruction::Fp8ChannelR32T16Program => {
                output.extend_from_slice(&fp8_channel_r32_t16::program());
                return Ok(());
            }
            Instruction::Fp8ChannelR64T16Program => {
                output.extend_from_slice(&fp8_channel_r64_t16::program());
                return Ok(());
            }
            Instruction::Nvfp4GemmF16T256Program => {
                output.extend_from_slice(&nvfp4_gemm_f16_t256::program());
                return Ok(());
            }
            Instruction::Fp8ChannelR64T64Program => {
                output.extend_from_slice(&fp8_channel_r64_t64::program());
                return Ok(());
            }
            Instruction::AttentionFp8FoldProgram => {
                output.extend_from_slice(&attention_fp8_fold::program());
                return Ok(());
            }
            Instruction::AttentionFp8Program => {
                output.extend_from_slice(&attention_fp8::program());
                return Ok(());
            }
            Instruction::AttentionFp8Shared3Program => {
                output.extend_from_slice(&attention_fp8_shared3::program());
                return Ok(());
            }
            Instruction::AttentionFp8Shared4Program => {
                output.extend_from_slice(&attention_fp8_shared4::program());
                return Ok(());
            }
            Instruction::AttentionFp8Shared5Program => {
                output.extend_from_slice(&attention_fp8_shared5::program());
                return Ok(());
            }
            Instruction::AttentionFp8Shared6Program => {
                output.extend_from_slice(&attention_fp8_shared6::program());
                return Ok(());
            }
            Instruction::KvAppendFp8H128Program => {
                output.extend_from_slice(&kv_append_fp8_h128::program());
                return Ok(());
            }
            Instruction::KvAppendFp8H128Keys1Program => {
                output.extend_from_slice(&kv_append_fp8_h128_keys1::program());
                return Ok(());
            }
            Instruction::KvAppendFp8H128Keys2Program => {
                output.extend_from_slice(&kv_append_fp8_h128_keys2::program());
                return Ok(());
            }
            Instruction::KvAppendFp8H128Keys3Program => {
                output.extend_from_slice(&kv_append_fp8_h128_keys3::program());
                return Ok(());
            }
            Instruction::KvAppendFp8H128Keys4Program => {
                output.extend_from_slice(&kv_append_fp8_h128_keys4::program());
                return Ok(());
            }
            Instruction::KvAppendFp8R1024Program => {
                output.extend_from_slice(&kv_append_fp8_r1024::program());
                return Ok(());
            }
            Instruction::KvAppendFp8R512Program => {
                output.extend_from_slice(&kv_append_fp8_r512::program());
                return Ok(());
            }
            Instruction::KvAppendFp8R256Program => {
                output.extend_from_slice(&kv_append_fp8_r256::program());
                return Ok(());
            }
            Instruction::EmbedGatherQ8Program => {
                output.extend_from_slice(&embed_gather_q8::program());
                return Ok(());
            }
            Instruction::EmbedGatherProgram => {
                output.extend_from_slice(&embed_gather::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedFp8Program => {
                output.extend_from_slice(&attention_decode_fused_fp8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedFp8H4Program => {
                output.extend_from_slice(&attention_decode_fused_fp8_h4::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedFp8H8Program => {
                output.extend_from_slice(&attention_decode_fused_fp8_h8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedFp8H12Program => {
                output.extend_from_slice(&attention_decode_fused_fp8_h12::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedFp8H16Program => {
                output.extend_from_slice(&attention_decode_fused_fp8_h16::program());
                return Ok(());
            }
            Instruction::AttentionDecodeFusedProgram => {
                output.extend_from_slice(&attention_decode_fused::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsFp8Program => {
                output.extend_from_slice(&attention_decode_rows_fp8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsFp8H4Program => {
                output.extend_from_slice(&attention_decode_rows_fp8_h4::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsFp8H8Program => {
                output.extend_from_slice(&attention_decode_rows_fp8_h8::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsFp8H12Program => {
                output.extend_from_slice(&attention_decode_rows_fp8_h12::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsFp8H16Program => {
                output.extend_from_slice(&attention_decode_rows_fp8_h16::program());
                return Ok(());
            }
            Instruction::AttentionDecodeRowsProgram => {
                output.extend_from_slice(&attention_decode_rows::program());
                return Ok(());
            }
            Instruction::AttentionWideRowsProgram => {
                output.extend_from_slice(&attention_wide_rows::program());
                return Ok(());
            }
            Instruction::AttentionDecodeInt4KeysProgram => {
                output.extend_from_slice(&attention_decode_int4_keys::program());
                return Ok(());
            }
            Instruction::KvAppendBatchedInt4KeysFp8ValuesProgram => {
                output.extend_from_slice(&kv_append_batched_int4_keys_fp8_values::program());
                return Ok(());
            }
            Instruction::KvAppendBatchedInt4KeysProgram => {
                output.extend_from_slice(&kv_append_batched_int4_keys::program());
                return Ok(());
            }
            Instruction::WmmaProbeFp8Program => {
                output.extend_from_slice(&wmma_probe_fp8::program());
                return Ok(());
            }
            Instruction::WmmaProbeIu4Program => {
                output.extend_from_slice(&wmma_probe_iu4::program());
                return Ok(());
            }
            Instruction::AttentionFlashInt4KeysProgram => {
                output.extend_from_slice(&attention_flash_int4_keys::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8KeysFp8ValuesProgram => {
                output.extend_from_slice(&attention_flash_fp8_keys_fp8_values::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8KeysFp8ValuesH4Program => {
                output.extend_from_slice(&attention_flash_fp8_keys_fp8_values_h4::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8KeysFp8ValuesH8Program => {
                output.extend_from_slice(&attention_flash_fp8_keys_fp8_values_h8::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8KeysFp8ValuesH12Program => {
                output.extend_from_slice(&attention_flash_fp8_keys_fp8_values_h12::program());
                return Ok(());
            }
            Instruction::AttentionFlashFp8KeysFp8ValuesH16Program => {
                output.extend_from_slice(&attention_flash_fp8_keys_fp8_values_h16::program());
                return Ok(());
            }
            Instruction::AttentionFlashInt4KeysFp8ValuesProgram => {
                output.extend_from_slice(&attention_flash_int4_keys_fp8_values::program());
                return Ok(());
            }
            Instruction::Fp8DecodeProbeProgram => {
                output.extend_from_slice(&fp8_decode_probe::program());
                return Ok(());
            }
            Instruction::AttentionDecodeInt4KeysFp8ValuesProgram => {
                output.extend_from_slice(&attention_decode_int4_keys_fp8_values::program());
                return Ok(());
            }
            Instruction::SiluHalfProgram => {
                output.extend_from_slice(&silu_half::program());
                return Ok(());
            }
            Instruction::HeadNormRotaryProgram => {
                output.extend_from_slice(&head_norm_rotary::program());
                return Ok(());
            }
            Instruction::HeadNormRotaryRowsProgram => {
                output.extend_from_slice(&head_norm_rotary_rows::program());
                return Ok(());
            }
            Instruction::RotaryPairsTableProgram => {
                output.extend_from_slice(&rotary_pairs_table::program());
                return Ok(());
            }
            Instruction::RowMeanProgram => {
                output.extend_from_slice(&row_mean::program());
                return Ok(());
            }
            Instruction::KvAppendBatched512Program => {
                output.extend_from_slice(&kv_append_batched_512::program());
                return Ok(());
            }
            Instruction::KvAppendBatched512IndexedProgram => {
                output.extend_from_slice(&kv_append_batched_512_indexed::program());
                return Ok(());
            }
            Instruction::KvAppendBatched256IndexedProgram => {
                output.extend_from_slice(&kv_append_batched_256_indexed::program());
                return Ok(());
            }
            Instruction::KvAppendBatched256Program => {
                output.extend_from_slice(&kv_append_batched_256::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemmaSlidingProgram => {
                output.extend_from_slice(&attention_flash_gemma_sliding::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemmaFullProgram => {
                output.extend_from_slice(&attention_flash_gemma_full::program());
                return Ok(());
            }
            Instruction::GeluTanhHalfProgram => {
                output.extend_from_slice(&gelu_tanh_half::program());
                return Ok(());
            }
            Instruction::AttentionFlashH64x32BidirectionalProgram => {
                output.extend_from_slice(&attention_flash_h64x32_bidirectional::program());
                return Ok(());
            }
            Instruction::AttentionFlashDflashProgram => {
                output.extend_from_slice(&attention_flash_dflash::program());
                return Ok(());
            }
            Instruction::DflashConvProgram => {
                output.extend_from_slice(&dflash_conv::program());
                return Ok(());
            }
            Instruction::AttentionFlashDspineSeatsProgram => {
                output.extend_from_slice(&attention_flash_dspine_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashDspineSeatsH16Program => {
                output.extend_from_slice(&attention_flash_dspine_seats_h16::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemma4DflashSlidingSeatsProgram => {
                output.extend_from_slice(&attention_flash_gemma4_dflash_sliding_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemma4DflashFullSeatsProgram => {
                output.extend_from_slice(&attention_flash_gemma4_dflash_full_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemma4DflashRankSlidingSeatsProgram => {
                output.extend_from_slice(&attention_flash_gemma4_dflash_rank_sliding_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemma4DflashRankFullSeatsProgram => {
                output.extend_from_slice(&attention_flash_gemma4_dflash_rank_full_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemma4Dflash12bSlidingSeatsProgram => {
                output
                    .extend_from_slice(&attention_flash_gemma4_dflash12b_sliding_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemma4Dflash12bFullSeatsProgram => {
                output.extend_from_slice(&attention_flash_gemma4_dflash12b_full_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashGemma4Dflash12bRankSlidingSeatsProgram => {
                output.extend_from_slice(
                    &attention_flash_gemma4_dflash12b_rank_sliding_seats::program(),
                );
                return Ok(());
            }
            Instruction::AttentionFlashGemma4Dflash12bRankFullSeatsProgram => {
                output.extend_from_slice(
                    &attention_flash_gemma4_dflash12b_rank_full_seats::program(),
                );
                return Ok(());
            }
            Instruction::AttentionFlashMuseDflashSeatsProgram => {
                output.extend_from_slice(&attention_flash_muse_dflash_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashMuseDflashRankSeatsProgram => {
                output.extend_from_slice(&attention_flash_muse_dflash_rank_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashDspineSeatsH8Program => {
                output.extend_from_slice(&attention_flash_dspine_seats_h8::program());
                return Ok(());
            }
            Instruction::AttentionFlashQwen4DflashSlidingSeatsProgram => {
                output.extend_from_slice(&attention_flash_qwen4_dflash_sliding_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashQwen4DflashRankSlidingSeatsProgram => {
                output
                    .extend_from_slice(&attention_flash_qwen4_dflash_rank_sliding_seats::program());
                return Ok(());
            }
            Instruction::AttentionFlashDspineProgram => {
                output.extend_from_slice(&attention_flash_dspine::program());
                return Ok(());
            }
            Instruction::DspineRowScaleProgram => {
                output.extend_from_slice(&dspine_row_scale::program());
                return Ok(());
            }
            Instruction::DspineMessageProgram => {
                output.extend_from_slice(&dspine_message::program());
                return Ok(());
            }
            Instruction::DspineResolveProgram => {
                output.extend_from_slice(&dspine_resolve::program());
                return Ok(());
            }
            Instruction::DspineFinishProgram => {
                output.extend_from_slice(&dspine_finish::program());
                return Ok(());
            }
            Instruction::DspineRankSumProgram => {
                output.extend_from_slice(&dspine_rank_sum::program());
                return Ok(());
            }
            Instruction::F32Top16Program => {
                output.extend_from_slice(&f32_top16::program());
                return Ok(());
            }
            Instruction::Q4GemvF16Program => {
                output.extend_from_slice(&q4_gemv_f16::program());
                return Ok(());
            }
            Instruction::Q4GemvF16C2Program => {
                output.extend_from_slice(&q4_gemv_f16_c2::program());
                return Ok(());
            }
            Instruction::Q4GemvC2Program => {
                output.extend_from_slice(&q4_gemv_c2::program());
                return Ok(());
            }
            Instruction::Q8GemvF16Program => {
                output.extend_from_slice(&q8_gemv_f16::program());
                return Ok(());
            }
            Instruction::HalfFlatProgram => {
                output.extend_from_slice(&half_flat::program());
                return Ok(());
            }
            Instruction::SigmoidGateHalfMxProgram => {
                output.extend_from_slice(&sigmoid_gate_half_mx::program());
                return Ok(());
            }
            Instruction::HeadNormRotaryFp8Program => {
                output.extend_from_slice(&head_norm_rotary_fp8::program());
                return Ok(());
            }
            Instruction::HalfFlatMxProgram => {
                output.extend_from_slice(&half_flat_mx::program());
                return Ok(());
            }
            Instruction::SiluHalfFlatMxProgram => {
                output.extend_from_slice(&silu_half_flat_mx::program());
                return Ok(());
            }
            Instruction::SiluHalfFlatProgram => {
                output.extend_from_slice(&silu_half_flat::program());
                return Ok(());
            }
            Instruction::Q8GemmF16Program => {
                output.extend_from_slice(&q8_gemm_f16::program());
                return Ok(());
            }
            Instruction::RmsRowProgram => {
                output.extend_from_slice(&rms_row::program());
                return Ok(());
            }
            Instruction::RmsRowSigmoidProgram => {
                output.extend_from_slice(&rms_row_sigmoid::program());
                return Ok(());
            }
            Instruction::RmsRowsProgram => {
                output.extend_from_slice(&rms_rows::program());
                return Ok(());
            }
            Instruction::RmsRowsSigmoidProgram => {
                output.extend_from_slice(&rms_rows_sigmoid::program());
                return Ok(());
            }
            Instruction::RmsRowWideProgram => {
                output.extend_from_slice(&rms_row_wide::program());
                return Ok(());
            }
            Instruction::L2RowProgram => {
                output.extend_from_slice(&l2_row::program());
                return Ok(());
            }
            Instruction::ElementwiseProgram => {
                output.extend_from_slice(&elementwise::program());
                return Ok(());
            }
            Instruction::CopyListProgram => {
                output.extend_from_slice(&copy_list::program());
                return Ok(());
            }
            Instruction::CopyFlatProgram => {
                output.extend_from_slice(&copy_flat::program());
                return Ok(());
            }
            Instruction::ChainIdsProgram => {
                output.extend_from_slice(&chain_ids::program());
                return Ok(());
            }
            Instruction::MaskWordsProgram => {
                output.extend_from_slice(&mask_words::program());
                return Ok(());
            }
            Instruction::GraphConvPointwiseProgram => {
                output.extend_from_slice(&graph_conv_pointwise::program());
                return Ok(());
            }
            Instruction::GraphConvDepthwise3Program => {
                output.extend_from_slice(&graph_conv_depthwise3::program());
                return Ok(());
            }
            Instruction::GraphConvDirectProgram => {
                output.extend_from_slice(&graph_conv_direct::program());
                return Ok(());
            }
            Instruction::GraphMaxPoolProgram => {
                output.extend_from_slice(&graph_maxpool::program());
                return Ok(());
            }
            Instruction::GraphResizeNearestProgram => {
                output.extend_from_slice(&graph_resize_nearest::program());
                return Ok(());
            }
            Instruction::GraphResizeLinearProgram => {
                output.extend_from_slice(&graph_resize_linear::program());
                return Ok(());
            }
            Instruction::GraphAddProgram => {
                output.extend_from_slice(&graph_add::program());
                return Ok(());
            }
            Instruction::GraphUnaryProgram => {
                output.extend_from_slice(&graph_unary::program());
                return Ok(());
            }
            Instruction::GraphCopyStridedProgram => {
                output.extend_from_slice(&graph_copy_strided::program());
                return Ok(());
            }
            Instruction::GraphBatchNormProgram => {
                output.extend_from_slice(&graph_batchnorm::program());
                return Ok(());
            }
            Instruction::GraphGlobalAveragePoolProgram => {
                output.extend_from_slice(&graph_global_average_pool::program());
                return Ok(());
            }
            Instruction::GraphConvTransposeProgram => {
                output.extend_from_slice(&graph_conv_transpose::program());
                return Ok(());
            }
            Instruction::GraphSoftmaxProgram => {
                output.extend_from_slice(&graph_softmax::program());
                return Ok(());
            }
            Instruction::GraphMatMulProgram => {
                output.extend_from_slice(&graph_matmul::program());
                return Ok(());
            }
            Instruction::GraphTranscendProgram => {
                output.extend_from_slice(&graph_transcend::program());
                return Ok(());
            }
            Instruction::GraphWhereProgram => {
                output.extend_from_slice(&graph_where::program());
                return Ok(());
            }
            Instruction::GraphConvDepthwiseProgram => {
                output.extend_from_slice(&graph_conv_depthwise::program());
                return Ok(());
            }
            Instruction::GraphConvPatchesProgram => {
                output.extend_from_slice(&graph_conv_patches::program());
                return Ok(());
            }
            Instruction::GraphConvDirectTileProgram => {
                output.extend_from_slice(&graph_conv_direct_tile::program());
                return Ok(());
            }
            Instruction::GraphConvDirectTileNarrowProgram => {
                output.extend_from_slice(&graph_conv_direct_tile_narrow::program());
                return Ok(());
            }
            Instruction::GraphConvPointwiseNarrowProgram => {
                output.extend_from_slice(&graph_conv_pointwise_narrow::program());
                return Ok(());
            }
            Instruction::GraphConvDirectTileStridedProgram => {
                output.extend_from_slice(&graph_conv_direct_tile_strided::program());
                return Ok(());
            }
            Instruction::GraphConvDirectTileStridedNarrowProgram => {
                output.extend_from_slice(&graph_conv_direct_tile_strided_narrow::program());
                return Ok(());
            }
            Instruction::GraphConvPointwiseTileProgram => {
                output.extend_from_slice(&graph_conv_pointwise_tile::program());
                return Ok(());
            }
            Instruction::GraphEmbeddingProgram => {
                output.extend_from_slice(&graph_embedding::program());
                return Ok(());
            }
            Instruction::GraphChainProgram => {
                output.extend_from_slice(&graph_chain::program());
                return Ok(());
            }
            Instruction::GraphRowPickProgram => {
                output.extend_from_slice(&graph_row_pick::program());
                return Ok(());
            }
            Instruction::GraphTransposeTileProgram => {
                output.extend_from_slice(&graph_transpose_tile::program());
                return Ok(());
            }
            Instruction::GraphLayerNormProgram => {
                output.extend_from_slice(&graph_layernorm::program());
                return Ok(());
            }
            Instruction::WhisperGemmW4x4Program => {
                output.extend_from_slice(&whisper_gemm_w4x4::program());
                return Ok(());
            }
            Instruction::WhisperGemmW4x1Program => {
                output.extend_from_slice(&whisper_gemm_w4x1::program());
                return Ok(());
            }
            Instruction::WhisperGemmW1x1s8Program => {
                output.extend_from_slice(&whisper_gemm_w1x1s8::program());
                return Ok(());
            }
            Instruction::WhisperLayerNormProgram => {
                output.extend_from_slice(&whisper_layer_norm::program());
                return Ok(());
            }
            Instruction::WhisperAttentionProgram => {
                output.extend_from_slice(&whisper_attention::program());
                return Ok(());
            }
            Instruction::WhisperEmbedProgram => {
                output.extend_from_slice(&whisper_embed::program());
                return Ok(());
            }
            Instruction::WhisperKvStoreProgram => {
                output.extend_from_slice(&whisper_kv_store::program());
                return Ok(());
            }
            Instruction::WhisperFlashProgram => {
                output.extend_from_slice(&whisper_flash::program());
                return Ok(());
            }
            Instruction::WhisperFlashD80Program => {
                output.extend_from_slice(&whisper_flash_d80::program());
                return Ok(());
            }
            Instruction::WhisperRotaryTableProgram => {
                output.extend_from_slice(&whisper_rotary_table::program());
                return Ok(());
            }
            Instruction::Gemma4NormProgram => {
                output.extend_from_slice(&gemma4_norm::program());
                return Ok(());
            }
            Instruction::Gemma4NormWideProgram => {
                output.extend_from_slice(&gemma4_norm_wide::program());
                return Ok(());
            }
            Instruction::MuseGlimmerNormProgram => {
                output.extend_from_slice(&muse_glimmer_norm::program());
                return Ok(());
            }
            Instruction::MuseGlimmerHeadNormProgram => {
                output.extend_from_slice(&muse_glimmer_head_norm::program());
                return Ok(());
            }
            Instruction::MuseGlimmerGateProgram => {
                output.extend_from_slice(&muse_glimmer_gate::program());
                return Ok(());
            }
            Instruction::MuseGlimmerAttentionSlidingProgram => {
                output.extend_from_slice(&muse_glimmer_attention_sliding::program());
                return Ok(());
            }
            Instruction::MuseGlimmerAttentionFullProgram => {
                output.extend_from_slice(&muse_glimmer_attention_full::program());
                return Ok(());
            }
            Instruction::MuseGlimmerAttentionRankSlidingProgram => {
                output.extend_from_slice(&muse_glimmer_attention_rank_sliding::program());
                return Ok(());
            }
            Instruction::MuseGlimmerAttentionRankFullProgram => {
                output.extend_from_slice(&muse_glimmer_attention_rank_full::program());
                return Ok(());
            }
            Instruction::Gemma4HeadNormProgram => {
                output.extend_from_slice(&gemma4_head_norm::program());
                return Ok(());
            }
            Instruction::Gemma4Mxfp4W4a8RowsProgram => {
                output.extend_from_slice(&gemma4_mxfp4_w4a8_rows::program());
                return Ok(());
            }
            Instruction::Gemma4GeluGateProgram => {
                output.extend_from_slice(&gemma4_gelu_gate::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingProgram => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullProgram => {
                output.extend_from_slice(&gemma4_attention_tiled_full::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingKv2Program => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding_kv2::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullDeepProgram => {
                output.extend_from_slice(&gemma4_attention_tiled_full_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullKv2DeepProgram => {
                output.extend_from_slice(&gemma4_attention_tiled_full_kv2_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsFullDeepProgram => {
                output.extend_from_slice(&gemma4_attention_head_rows_full_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsFullKv2DeepProgram => {
                output.extend_from_slice(&gemma4_attention_head_rows_full_kv2_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsSpreadFullDeepProgram => {
                output.extend_from_slice(&gemma4_attention_head_rows_spread_full_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsSpreadFullKv2DeepProgram => {
                output
                    .extend_from_slice(&gemma4_attention_head_rows_spread_full_kv2_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsFullQ16Kv1DeepProgram => {
                output.extend_from_slice(&gemma4_attention_head_rows_full_q16_kv1_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullQ16Kv1DeepProgram => {
                output.extend_from_slice(&gemma4_attention_tiled_full_q16_kv1_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsSpreadFullQ16Kv1DeepProgram => {
                output.extend_from_slice(
                    &gemma4_attention_head_rows_spread_full_q16_kv1_deep::program(),
                );
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullKv2Program => {
                output.extend_from_slice(&gemma4_attention_tiled_full_kv2::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingQ16Kv8Program => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding_q16_kv8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullQ16Kv1Program => {
                output.extend_from_slice(&gemma4_attention_tiled_full_q16_kv1::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridSlidingProgram => {
                output.extend_from_slice(&gemma4_attention_grid_sliding::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridFullProgram => {
                output.extend_from_slice(&gemma4_attention_grid_full::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridSlidingQ16Kv8Program => {
                output.extend_from_slice(&gemma4_attention_grid_sliding_q16_kv8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridFullQ16Kv1Program => {
                output.extend_from_slice(&gemma4_attention_grid_full_q16_kv1::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridHeadRowsFullDeepProgram => {
                output.extend_from_slice(&gemma4_attention_grid_head_rows_full_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridTiledFullDeepProgram => {
                output.extend_from_slice(&gemma4_attention_grid_tiled_full_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridHeadRowsSpreadFullDeepProgram => {
                output.extend_from_slice(&gemma4_attention_grid_head_rows_spread_full_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridHeadRowsFullQ16Kv1DeepProgram => {
                output.extend_from_slice(
                    &gemma4_attention_grid_head_rows_full_q16_kv1_deep::program(),
                );
                return Ok(());
            }
            Instruction::Gemma4AttentionGridTiledFullQ16Kv1DeepProgram => {
                output.extend_from_slice(&gemma4_attention_grid_tiled_full_q16_kv1_deep::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionGridHeadRowsSpreadFullQ16Kv1DeepProgram => {
                output.extend_from_slice(
                    &gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep::program(),
                );
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingQ32Kv16Program => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding_q32_kv16::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionSharedFullQ32Kv4Program => {
                output.extend_from_slice(&gemma4_attention_shared_full_q32_kv4::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingQ32Kv16Fp8Program => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding_q32_kv16_fp8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionSharedFullQ32Kv4Fp8Program => {
                output.extend_from_slice(&gemma4_attention_shared_full_q32_kv4_fp8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionSharedFullQ32Kv4Fp8ProductsProgram => {
                output.extend_from_slice(
                    &gemma4_attention_shared_full_q32_kv4_fp8_products::program(),
                );
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsFullQ32Kv4Fp8Program => {
                output.extend_from_slice(&gemma4_attention_head_rows_full_q32_kv4_fp8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsFullQ32Kv4Program => {
                output.extend_from_slice(&gemma4_attention_head_rows_full_q32_kv4::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsSpreadFullQ32Kv4Program => {
                output
                    .extend_from_slice(&gemma4_attention_head_rows_spread_full_q32_kv4::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsSpreadFullQ32Kv4Fp8Program => {
                output.extend_from_slice(
                    &gemma4_attention_head_rows_spread_full_q32_kv4_fp8::program(),
                );
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingQ16Kv8Fp8Program => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding_q16_kv8_fp8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionSharedFullQ16Kv2Fp8Program => {
                output.extend_from_slice(&gemma4_attention_shared_full_q16_kv2_fp8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionHeadRowsFullQ16Kv2Fp8Program => {
                output.extend_from_slice(&gemma4_attention_head_rows_full_q16_kv2_fp8::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionSharedFullQ16Kv2Program => {
                output.extend_from_slice(&gemma4_attention_shared_full_q16_kv2::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingQ8Kv4Program => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding_q8_kv4::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullQ8Kv1Row1024Program => {
                output.extend_from_slice(&gemma4_attention_tiled_full_q8_kv1_row1024::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledSlidingQ4Kv1Program => {
                output.extend_from_slice(&gemma4_attention_tiled_sliding_q4_kv1::program());
                return Ok(());
            }
            Instruction::Gemma4AttentionTiledFullQ4Kv1Program => {
                output.extend_from_slice(&gemma4_attention_tiled_full_q4_kv1::program());
                return Ok(());
            }
            Instruction::Gemma4GatherProgram => {
                output.extend_from_slice(&gemma4_gather::program());
                return Ok(());
            }
            Instruction::Gemma4ScaleAddProgram => {
                output.extend_from_slice(&gemma4_scale_add::program());
                return Ok(());
            }
            Instruction::Gemma4SoftCapProgram => {
                output.extend_from_slice(&gemma4_soft_cap::program());
                return Ok(());
            }
            Instruction::Gemma4InterleaveProgram => {
                output.extend_from_slice(&gemma4_interleave::program());
                return Ok(());
            }
            Instruction::Q4kInt8RepackProgram => {
                output.extend_from_slice(&q4k_int8_repack::program());
                return Ok(());
            }
            Instruction::PostNormLinearNarrowProgram => {
                output.extend_from_slice(&post_norm_linear_narrow::program());
                return Ok(());
            }
            Instruction::PostNormAttentionProgram => {
                output.extend_from_slice(&post_norm_attention::program());
                return Ok(());
            }
            Instruction::PostNormLayerNormProgram => {
                output.extend_from_slice(&post_norm_layer_norm::program());
                return Ok(());
            }
            Instruction::PostNormLinearScalarProgram => {
                output.extend_from_slice(&post_norm_linear_scalar::program());
                return Ok(());
            }
            Instruction::VitsConvProgram => {
                output.extend_from_slice(&vits_conv::program());
                return Ok(());
            }
            Instruction::VitsConvTransposeProgram => {
                output.extend_from_slice(&vits_conv_transpose::program());
                return Ok(());
            }
            Instruction::VitsLayerNormProgram => {
                output.extend_from_slice(&vits_layer_norm::program());
                return Ok(());
            }
            Instruction::VitsPointwiseProgram => {
                output.extend_from_slice(&vits_pointwise::program());
                return Ok(());
            }
            Instruction::VitsAttentionProgram => {
                output.extend_from_slice(&vits_attention::program());
                return Ok(());
            }
            Instruction::VitsSplineProgram => {
                output.extend_from_slice(&vits_spline::program());
                return Ok(());
            }
            Instruction::RotaryHalfProgram => {
                output.extend_from_slice(&rotary_half::program());
                return Ok(());
            }
            Instruction::RotaryInt4Program => {
                output.extend_from_slice(&rotary_int4::program());
                return Ok(());
            }
            Instruction::RotaryImropeProgram => {
                output.extend_from_slice(&rotary_imrope::program());
                return Ok(());
            }
            Instruction::RotaryPartialProgram => {
                output.extend_from_slice(&rotary_partial::program());
                return Ok(());
            }
            Instruction::ConvCausalProgram => {
                output.extend_from_slice(&conv_causal::program());
                return Ok(());
            }
            Instruction::NanoDeltaProgram => {
                output.extend_from_slice(&nano_delta::program());
                return Ok(());
            }
            Instruction::NanoGridProductProgram => {
                output.extend_from_slice(&nano_grid_product::program());
                return Ok(());
            }
            Instruction::NanoBookProductProgram => {
                output.extend_from_slice(&nano_book_product::program());
                return Ok(());
            }
            Instruction::NanoProductProgram => {
                output.extend_from_slice(&nano_product::program());
                return Ok(());
            }
            Instruction::NanoTowerNormProgram => {
                output.extend_from_slice(&nano_tower_norm::program());
                return Ok(());
            }
            Instruction::NanoTowerNormRowsProgram => {
                output.extend_from_slice(&nano_tower_norm_rows::program());
                return Ok(());
            }
            Instruction::NanoTowerTurnProgram => {
                output.extend_from_slice(&nano_tower_turn::program());
                return Ok(());
            }
            Instruction::NanoTowerAttendProgram => {
                output.extend_from_slice(&nano_tower_attend::program());
                return Ok(());
            }
            Instruction::NanoTowerGateProgram => {
                output.extend_from_slice(&nano_tower_gate::program());
                return Ok(());
            }
            Instruction::NanoTowerGeluProgram => {
                output.extend_from_slice(&nano_tower_gelu::program());
                return Ok(());
            }
            Instruction::NanoTowerMergeProgram => {
                output.extend_from_slice(&nano_tower_merge::program());
                return Ok(());
            }
            Instruction::NanoTowerLinesProgram => {
                output.extend_from_slice(&nano_tower_lines::program());
                return Ok(());
            }
            Instruction::NanoTowerProbeProgram => {
                output.extend_from_slice(&nano_tower_probe::program());
                return Ok(());
            }
            Instruction::NanoProductTilesProgram => {
                output.extend_from_slice(&nano_product_tiles::program());
                return Ok(());
            }
            Instruction::NanoExpertTilesProgram => {
                output.extend_from_slice(&nano_expert_tiles::program());
                return Ok(());
            }
            Instruction::NanoWideTilesProgram => {
                output.extend_from_slice(&nano_wide_tiles::program());
                return Ok(());
            }
            Instruction::NanoInt8QuantizeProgram => {
                output.extend_from_slice(&nano_int8_quantize::program());
                return Ok(());
            }
            Instruction::NanoInt8Q8Program => {
                output.extend_from_slice(&nano_int8_q8::program());
                return Ok(());
            }
            Instruction::NanoInt8Q8UpProgram => {
                output.extend_from_slice(&nano_int8_q8_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Mxfp4Program => {
                output.extend_from_slice(&nano_int8_mxfp4::program());
                return Ok(());
            }
            Instruction::NanoInt8Mxfp4UpProgram => {
                output.extend_from_slice(&nano_int8_mxfp4_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Q6kProgram => {
                output.extend_from_slice(&nano_int8_q6k::program());
                return Ok(());
            }
            Instruction::NanoInt8Q6kUpProgram => {
                output.extend_from_slice(&nano_int8_q6k_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq3sProgram => {
                output.extend_from_slice(&nano_int8_iq3s::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq3xxsProgram => {
                output.extend_from_slice(&nano_int8_iq3xxs::program());
                return Ok(());
            }
            Instruction::NanoInt8Q5kProgram => {
                output.extend_from_slice(&nano_int8_q5k::program());
                return Ok(());
            }
            Instruction::NanoInt8Q5kUpProgram => {
                output.extend_from_slice(&nano_int8_q5k_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Q4kProgram => {
                output.extend_from_slice(&nano_int8_q4k::program());
                return Ok(());
            }
            Instruction::NanoInt8Q4kUpProgram => {
                output.extend_from_slice(&nano_int8_q4k_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq4xsProgram => {
                output.extend_from_slice(&nano_int8_iq4xs::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq4xsUpProgram => {
                output.extend_from_slice(&nano_int8_iq4xs_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq2sProgram => {
                output.extend_from_slice(&nano_int8_iq2s::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq2xsProgram => {
                output.extend_from_slice(&nano_int8_iq2xs::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq2xsUpProgram => {
                output.extend_from_slice(&nano_int8_iq2xs_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq2xxsProgram => {
                output.extend_from_slice(&nano_int8_iq2xxs::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq2xxsUpProgram => {
                output.extend_from_slice(&nano_int8_iq2xxs_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Iq1sProgram => {
                output.extend_from_slice(&nano_int8_iq1s::program());
                return Ok(());
            }
            Instruction::NanoInt16QuantizeProgram => {
                output.extend_from_slice(&nano_int16_quantize::program());
                return Ok(());
            }
            Instruction::NanoInt16Q8Program => {
                output.extend_from_slice(&nano_int16_q8::program());
                return Ok(());
            }
            Instruction::NanoInt16Q8UpProgram => {
                output.extend_from_slice(&nano_int16_q8_up::program());
                return Ok(());
            }
            Instruction::NanoInt16Mxfp4Program => {
                output.extend_from_slice(&nano_int16_mxfp4::program());
                return Ok(());
            }
            Instruction::NanoInt16Mxfp4UpProgram => {
                output.extend_from_slice(&nano_int16_mxfp4_up::program());
                return Ok(());
            }
            Instruction::NanoInt8Mxfp4TurnedProgram => {
                output.extend_from_slice(&nano_int8_mxfp4_turned::program());
                return Ok(());
            }
            Instruction::NanoInt16Mxfp4LiveProgram => {
                output.extend_from_slice(&nano_int16_mxfp4_live::program());
                return Ok(());
            }
            Instruction::NanoInt16Mxfp4PickedProgram => {
                output.extend_from_slice(&nano_int16_mxfp4_picked::program());
                return Ok(());
            }
            Instruction::NanoInt16Q6kProgram => {
                output.extend_from_slice(&nano_int16_q6k::program());
                return Ok(());
            }
            Instruction::NanoInt16Q6kUpProgram => {
                output.extend_from_slice(&nano_int16_q6k_up::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq3sProgram => {
                output.extend_from_slice(&nano_int16_iq3s::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq3xxsProgram => {
                output.extend_from_slice(&nano_int16_iq3xxs::program());
                return Ok(());
            }
            Instruction::NanoInt16Q5kProgram => {
                output.extend_from_slice(&nano_int16_q5k::program());
                return Ok(());
            }
            Instruction::NanoInt16Q5kUpProgram => {
                output.extend_from_slice(&nano_int16_q5k_up::program());
                return Ok(());
            }
            Instruction::NanoInt16Q4kProgram => {
                output.extend_from_slice(&nano_int16_q4k::program());
                return Ok(());
            }
            Instruction::NanoInt16Q4kUpProgram => {
                output.extend_from_slice(&nano_int16_q4k_up::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq4xsProgram => {
                output.extend_from_slice(&nano_int16_iq4xs::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq4xsUpProgram => {
                output.extend_from_slice(&nano_int16_iq4xs_up::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq2sProgram => {
                output.extend_from_slice(&nano_int16_iq2s::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq2xsProgram => {
                output.extend_from_slice(&nano_int16_iq2xs::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq2xsUpProgram => {
                output.extend_from_slice(&nano_int16_iq2xs_up::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq2xxsProgram => {
                output.extend_from_slice(&nano_int16_iq2xxs::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq2xxsUpProgram => {
                output.extend_from_slice(&nano_int16_iq2xxs_up::program());
                return Ok(());
            }
            Instruction::NanoInt16Iq1sProgram => {
                output.extend_from_slice(&nano_int16_iq1s::program());
                return Ok(());
            }
            Instruction::NanoRowsVisitProgram => {
                output.extend_from_slice(&nano_rows_visit::program());
                return Ok(());
            }
            Instruction::NanoRowsCombineProgram => {
                output.extend_from_slice(&nano_rows_combine::program());
                return Ok(());
            }
            Instruction::NanoRowsJoinProgram => {
                output.extend_from_slice(&nano_rows_join::program());
                return Ok(());
            }
            Instruction::NanoRowsMixProgram => {
                output.extend_from_slice(&nano_rows_mix::program());
                return Ok(());
            }
            Instruction::NanoRowsFoldProgram => {
                output.extend_from_slice(&nano_rows_fold::program());
                return Ok(());
            }
            Instruction::NanoPickPeaksProgram => {
                output.extend_from_slice(&nano_pick_peaks::program());
                return Ok(());
            }
            Instruction::NanoPickGreedyProgram => {
                output.extend_from_slice(&nano_pick_greedy::program());
                return Ok(());
            }
            Instruction::NanoSamplePeakProgram => {
                output.extend_from_slice(&nano_sample_peak::program());
                return Ok(());
            }
            Instruction::NanoSampleMassProgram => {
                output.extend_from_slice(&nano_sample_mass::program());
                return Ok(());
            }
            Instruction::NanoSampleDrawProgram => {
                output.extend_from_slice(&nano_sample_draw::program());
                return Ok(());
            }
            Instruction::NanoSampleSendProgram => {
                output.extend_from_slice(&nano_sample_send::program());
                return Ok(());
            }
            Instruction::NanoStepRouteProgram => {
                output.extend_from_slice(&nano_step_route::program());
                return Ok(());
            }
            Instruction::NanoStepRatesProgram => {
                output.extend_from_slice(&nano_step_rates::program());
                return Ok(());
            }
            Instruction::NanoStepStoreProgram => {
                output.extend_from_slice(&nano_step_store::program());
                return Ok(());
            }
            Instruction::NanoLoneVisitProgram => {
                output.extend_from_slice(&nano_lone_visit::program());
                return Ok(());
            }
            Instruction::NanoLoneCombineProgram => {
                output.extend_from_slice(&nano_lone_combine::program());
                return Ok(());
            }
            Instruction::NanoStepVisitProgram => {
                output.extend_from_slice(&nano_step_visit::program());
                return Ok(());
            }
            Instruction::NanoStepCombineProgram => {
                output.extend_from_slice(&nano_step_combine::program());
                return Ok(());
            }
            Instruction::NanoStepMixProgram => {
                output.extend_from_slice(&nano_step_mix::program());
                return Ok(());
            }
            Instruction::NanoStepDeltaProgram => {
                output.extend_from_slice(&nano_step_delta::program());
                return Ok(());
            }
            Instruction::NanoStepNormProgram => {
                output.extend_from_slice(&nano_step_norm::program());
                return Ok(());
            }
            Instruction::NanoStepOrderProgram => {
                output.extend_from_slice(&nano_step_order::program());
                return Ok(());
            }
            Instruction::NanoStepGatherProgram => {
                output.extend_from_slice(&nano_step_gather::program());
                return Ok(());
            }
            Instruction::NanoStepEmbedQ8Program => {
                output.extend_from_slice(&nano_step_embed_q8::program());
                return Ok(());
            }
            Instruction::NanoStepEmbedQ4kProgram => {
                output.extend_from_slice(&nano_step_embed_q4k::program());
                return Ok(());
            }
            Instruction::NanoStepEmbedQ5kProgram => {
                output.extend_from_slice(&nano_step_embed_q5k::program());
                return Ok(());
            }
            Instruction::NanoStepEmbedQ6kProgram => {
                output.extend_from_slice(&nano_step_embed_q6k::program());
                return Ok(());
            }
            Instruction::NanoStepEmbedBf16Program => {
                output.extend_from_slice(&nano_step_embed_bf16::program());
                return Ok(());
            }
            Instruction::NanoSparseNormProgram => {
                output.extend_from_slice(&nano_sparse_norm::program());
                return Ok(());
            }
            Instruction::NanoSparseTurnProgram => {
                output.extend_from_slice(&nano_sparse_turn::program());
                return Ok(());
            }
            Instruction::NanoSparseScoresProgram => {
                output.extend_from_slice(&nano_sparse_scores::program());
                return Ok(());
            }
            Instruction::NanoBf16GroupedProgram => {
                output.extend_from_slice(&nano_bf16_grouped::program());
                return Ok(());
            }
            Instruction::NanoBf16GroupedUpProgram => {
                output.extend_from_slice(&nano_bf16_grouped_up::program());
                return Ok(());
            }
            Instruction::NanoBf16ExpertProgram => {
                output.extend_from_slice(&nano_bf16_expert::program());
                return Ok(());
            }
            Instruction::NanoBf16ExpertUpProgram => {
                output.extend_from_slice(&nano_bf16_expert_up::program());
                return Ok(());
            }
            Instruction::NanoBf16ProductProgram => {
                output.extend_from_slice(&nano_bf16_product::program());
                return Ok(());
            }
            Instruction::NanoSparseSeekProgram => {
                output.extend_from_slice(&nano_sparse_seek::program());
                return Ok(());
            }
            Instruction::NanoSparseMatchProgram => {
                output.extend_from_slice(&nano_sparse_match::program());
                return Ok(());
            }
            Instruction::NanoSparseWeighProgram => {
                output.extend_from_slice(&nano_sparse_weigh::program());
                return Ok(());
            }
            Instruction::NanoSparseGatherProgram => {
                output.extend_from_slice(&nano_sparse_gather::program());
                return Ok(());
            }
            Instruction::NanoSparseSelectProgram => {
                output.extend_from_slice(&nano_sparse_select::program());
                return Ok(());
            }
            Instruction::NanoSparseDotsProgram => {
                output.extend_from_slice(&nano_sparse_dots::program());
                return Ok(());
            }
            Instruction::NanoSparseSharesProgram => {
                output.extend_from_slice(&nano_sparse_shares::program());
                return Ok(());
            }
            Instruction::NanoSparseJoinProgram => {
                output.extend_from_slice(&nano_sparse_join::program());
                return Ok(());
            }
            Instruction::NanoHeadJoinProgram => {
                output.extend_from_slice(&nano_head_join::program());
                return Ok(());
            }
            Instruction::NanoHeadKeptProgram => {
                output.extend_from_slice(&nano_head_kept::program());
                return Ok(());
            }
            Instruction::NanoUnsureMixProgram => {
                output.extend_from_slice(&nano_unsure_mix::program());
                return Ok(());
            }
            Instruction::NanoUnsureDeltaProgram => {
                output.extend_from_slice(&nano_unsure_delta::program());
                return Ok(());
            }
            Instruction::NanoCoarseCodesProgram => {
                output.extend_from_slice(&nano_coarse_codes::program());
                return Ok(());
            }
            Instruction::NanoCoarseRanksProgram => {
                output.extend_from_slice(&nano_coarse_ranks::program());
                return Ok(());
            }
            Instruction::NanoCoarseListProgram => {
                output.extend_from_slice(&nano_coarse_list::program());
                return Ok(());
            }
            Instruction::NanoCoarseRowsProgram => {
                output.extend_from_slice(&nano_coarse_rows::program());
                return Ok(());
            }
            Instruction::NanoCoarsePickProgram => {
                output.extend_from_slice(&nano_coarse_pick::program());
                return Ok(());
            }
            Instruction::NanoSparseSumsProgram => {
                output.extend_from_slice(&nano_sparse_sums::program());
                return Ok(());
            }
            Instruction::DeltaRuleProgram => {
                output.extend_from_slice(&delta_rule::program());
                return Ok(());
            }
            Instruction::DeltaRuleSigmoidProgram => {
                output.extend_from_slice(&delta_rule_sigmoid::program());
                return Ok(());
            }
            Instruction::DeltaRuleF16Program => {
                output.extend_from_slice(&delta_rule_f16::program());
                return Ok(());
            }
            Instruction::AttentionWideProgram => {
                output.extend_from_slice(&attention_wide::program());
                return Ok(());
            }
            Instruction::AttentionWideIndexedProgram => {
                output.extend_from_slice(&attention_wide_indexed::program());
                return Ok(());
            }
            Instruction::AttentionWideIndexedKv1Program => {
                output.extend_from_slice(&attention_wide_indexed_kv1::program());
                return Ok(());
            }
            Instruction::AttentionWideInt4KeysFp8ValuesProgram => {
                output.extend_from_slice(&attention_wide_int4_keys_fp8_values::program());
                return Ok(());
            }
            Instruction::AttentionWideTiledProgram => {
                output.extend_from_slice(&attention_wide_tiled::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideProgram => {
                output.extend_from_slice(&attention_flash_wide::program());
                return Ok(());
            }
            Instruction::AttentionFlashWideInt4KeysFp8ValuesProgram => {
                output.extend_from_slice(&attention_flash_wide_int4_keys_fp8_values::program());
                return Ok(());
            }
            Instruction::Q4GemmF16T1Program => {
                output.extend_from_slice(&q4_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::Q4GemmF16T1cProgram => {
                output.extend_from_slice(&q4_gemm_f16_t1c::program());
                return Ok(());
            }
            Instruction::Q5GemmF16T1Program => {
                output.extend_from_slice(&q5_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::Q4GemmF16T16Program => {
                output.extend_from_slice(&q4_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Q40GemmF16T16Program => {
                output.extend_from_slice(&q4_0_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Q40GemmF16T1cProgram => {
                output.extend_from_slice(&q4_0_gemm_f16_t1c::program());
                return Ok(());
            }
            Instruction::Q4LoneRowProgram => {
                output.extend_from_slice(&q4_lone_row::program());
                return Ok(());
            }
            Instruction::Q4LoneRowCProgram => {
                output.extend_from_slice(&q4_lone_row_c::program());
                return Ok(());
            }
            Instruction::Q5GemmF16T16Program => {
                output.extend_from_slice(&q5_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Q4GemmF16T32Program => {
                output.extend_from_slice(&q4_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Q40GemmF16T32Program => {
                output.extend_from_slice(&q4_0_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Q5GemmF16T32Program => {
                output.extend_from_slice(&q5_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Q8GemmF16T16Program => {
                output.extend_from_slice(&q8_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Q8GemmF16T32Program => {
                output.extend_from_slice(&q8_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Q6GemmF16T16Program => {
                output.extend_from_slice(&q6_gemm_f16_t16::program());
                return Ok(());
            }
            Instruction::Q6GemmF16T32Program => {
                output.extend_from_slice(&q6_gemm_f16_t32::program());
                return Ok(());
            }
            Instruction::Q6GemmF16T1Program => {
                output.extend_from_slice(&q6_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::Q6GemmF16T1cProgram => {
                output.extend_from_slice(&q6_gemm_f16_t1c::program());
                return Ok(());
            }
            Instruction::Q8GemmF16T1AheadProgram => {
                output.extend_from_slice(&q8_gemm_f16_t1_ahead::program());
                return Ok(());
            }
            Instruction::Q8GemmF16T1Program => {
                output.extend_from_slice(&q8_gemm_f16_t1::program());
                return Ok(());
            }
            Instruction::DeltaWmmaProgram => {
                output.extend_from_slice(&delta_wmma::program());
                return Ok(());
            }
            Instruction::DeltaSplitProgram => {
                output.extend_from_slice(&delta_split::program());
                return Ok(());
            }
            Instruction::DeltaChunkedProgram => {
                output.extend_from_slice(&delta_chunked::program());
                return Ok(());
            }
            Instruction::PrefillQuantizeProgram => {
                output.extend_from_slice(&prefill_quantize::program());
                return Ok(());
            }
            Instruction::Q6GemmWmmaProgram => {
                output.extend_from_slice(&q6_gemm_wmma::program());
                return Ok(());
            }
            Instruction::Q4GemmWmmaProgram => {
                output.extend_from_slice(&q4_gemm_wmma::program());
                return Ok(());
            }
            Instruction::WmmaRateF16Program => {
                output.extend_from_slice(&wmma_rate_f16::program());
                return Ok(());
            }
            Instruction::WmmaRateFp8Program => {
                output.extend_from_slice(&wmma_rate_fp8::program());
                return Ok(());
            }
            Instruction::WmmaThroughputProgram => {
                output.extend_from_slice(&wmma_throughput::program());
                return Ok(());
            }
            Instruction::WmmaProbeProgram => {
                output.extend_from_slice(&wmma_probe::program());
                return Ok(());
            }
            Instruction::GatedSiluQ8Program => {
                output.extend_from_slice(&gated_silu_q8::program());
                return Ok(());
            }
            Instruction::Q4GemvProgram => {
                output.extend_from_slice(&q4_gemv::program());
                return Ok(());
            }
            Instruction::Q4GemvWave32Program => {
                output.extend_from_slice(&q4_gemv_wave32::program());
                return Ok(());
            }
            Instruction::Q6GemvProgram => {
                output.extend_from_slice(&q6_gemv::program());
                return Ok(());
            }
            Instruction::Q8QuantizeProgram => {
                output.extend_from_slice(&q8_quantize::program());
                return Ok(());
            }
            Instruction::F32ArgmaxProgram => {
                output.extend_from_slice(&argmax::program());
                return Ok(());
            }
            Instruction::ArgmaxPickProgram => {
                output.extend_from_slice(&argmax_pick::program());
                return Ok(());
            }
            Instruction::SampledPickProgram => {
                output.extend_from_slice(&sampled_pick::program());
                return Ok(());
            }
            Instruction::SpeculativePickProgram => {
                output.extend_from_slice(&speculative_pick::program());
                return Ok(());
            }
            Instruction::StreamProductBf16Program => {
                output.extend_from_slice(&stream_product_bf16::program());
                return Ok(());
            }
            Instruction::StreamNormProgram => {
                output.extend_from_slice(&stream_norm::program());
                return Ok(());
            }
            Instruction::StreamOpsProgram => {
                output.extend_from_slice(&stream_ops::program());
                return Ok(());
            }
            Instruction::StreamPleGateProgram => {
                output.extend_from_slice(&stream_ple_gate::program());
                return Ok(());
            }
            Instruction::StreamPleConvProgram => {
                output.extend_from_slice(&stream_ple_conv::program());
                return Ok(());
            }
            Instruction::StreamAttentionProgram => {
                output.extend_from_slice(&stream_attention::program());
                return Ok(());
            }
            Instruction::W4a8QuantizeProgram => {
                output.extend_from_slice(&w4a8_quantize::program());
                return Ok(());
            }
            Instruction::W4a8GateUpProgram => {
                output.extend_from_slice(&w4a8_gate_up::program());
                return Ok(());
            }
            Instruction::W4a8DownProgram => {
                output.extend_from_slice(&w4a8_down::program());
                return Ok(());
            }
            Instruction::W4a8CombineProgram => {
                output.extend_from_slice(&w4a8_combine::program());
                return Ok(());
            }
            Instruction::W4a8SiluProgram => {
                output.extend_from_slice(&w4a8_silu::program());
                return Ok(());
            }
            Instruction::W4a8GateUpWmmaProgram => {
                output.extend_from_slice(&w4a8_gate_up_wmma::program());
                return Ok(());
            }
            Instruction::W4a8DownWmmaProgram => {
                output.extend_from_slice(&w4a8_down_wmma::program());
                return Ok(());
            }
            Instruction::W4a8TileXProgram => {
                output.extend_from_slice(&w4a8_tile_x::program());
                return Ok(());
            }
            Instruction::W4a8GateUpWmma16Program => {
                output.extend_from_slice(&w4a8_gate_up_wmma16::program());
                return Ok(());
            }
            Instruction::W4a8DownWmma16Program => {
                output.extend_from_slice(&w4a8_down_wmma16::program());
                return Ok(());
            }
            Instruction::NucleusSamplingProgram => {
                output.extend_from_slice(&nucleus_sampling::program());
                return Ok(());
            }
            Instruction::RmsSumProgram => {
                output.extend_from_slice(&rms_sum::program());
                return Ok(());
            }
            Instruction::KvAppendProgram => attention::KV_APPEND,
            Instruction::AttentionDecodeProgram => {
                output.extend_from_slice(&attention::program());
                return Ok(());
            }
            Instruction::EndProgram => &[0x00, 0x00, 0xb0, 0xbf],
            _ => {
                return Err(EmitterError::UnsupportedOperands(
                    "operands are outside the closed gfx1201 kernel set",
                ));
            }
        };
        output.extend_from_slice(bytes);
        Ok(())
    }

    pub fn decode(self, bytes: &[u8]) -> Result<Vec<Instruction>, EmitterError> {
        let mut instructions = Vec::new();
        let mut offset = 0;
        while offset < bytes.len() {
            let remaining = &bytes[offset..];
            let (instruction, length) = decode_one(remaining, offset)?;
            instructions.push(instruction);
            offset += length;
        }
        Ok(instructions)
    }

    pub fn emit_proof(self) -> Result<NativeModule, EmitterError> {
        object::build_proof(self, ProofKernelIr::STORE)
    }

    pub fn emit_f32_add(self) -> Result<NativeModule, EmitterError> {
        object::build_f32_add(self, F32AddKernelIr::V1)
    }

    pub fn emit_rms_sum(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_sum(self, RmsSumKernelIr::V1)
    }

    pub fn emit_rms_apply(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_apply(self, RmsApplyKernelIr::V1)
    }

    pub fn emit_rotary_pair(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_pair(self, RotaryPairKernelIr::V1)
    }

    pub fn emit_gated_silu(self) -> Result<NativeModule, EmitterError> {
        object::build_gated_silu(self, GatedSiluKernelIr::V1)
    }

    pub fn emit_q4_decode(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_decode(self, Q4DecodeKernelIr::V1)
    }

    pub fn emit_f32_dot(self) -> Result<NativeModule, EmitterError> {
        object::build_f32_dot(self, F32DotKernelIr::V1)
    }

    pub fn emit_rms_batched(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_batched(self)
    }

    pub fn emit_wmma_probe_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_wmma_probe_f16(self)
    }

    pub fn emit_q4_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16(self)
    }

    /// The Q4_K matrix product over 48 tokens.
    pub fn emit_q4_gemm_f16_t48(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_t48(self)
    }

    /// The Q4_0 matrix product at the wide prompt tile (Gemma 4).
    pub fn emit_q40_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_0_gemm_f16(self)
    }

    /// The Q4_0 matrix product over 48 tokens.
    pub fn emit_q40_gemm_f16_t48(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_0_gemm_f16_t48(self)
    }

    /// The Q4_0 matrix product at its 128-token tile (Gemma 4).
    pub fn emit_q40_gemm_f16_t128(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_0_gemm_f16_t128(self)
    }

    pub fn emit_q5_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q5_gemm_f16(self)
    }

    /// The Q5_K matrix product over 48 tokens.
    pub fn emit_q5_gemm_f16_t48(self) -> Result<NativeModule, EmitterError> {
        object::build_q5_gemm_f16_t48(self)
    }

    pub fn emit_q6_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_f16(self)
    }

    /// The Q6_K matrix product over 48 tokens.
    pub fn emit_q6_gemm_f16_t48(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_f16_t48(self)
    }

    pub fn emit_prefill_half(self) -> Result<NativeModule, EmitterError> {
        object::build_prefill_half(self)
    }

    pub fn emit_rotary_batched(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_batched(self)
    }

    pub fn emit_kv_append_batched(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched(self)
    }

    pub fn emit_attention_prefill(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_prefill(self)
    }

    /// **The four-bit float unpack, read off the hardware.** There is no convert for it on this
    /// board, so the sequence that builds a half out of an `e2m1` code is arithmetic, and arithmetic
    /// is what a probe is for.
    pub fn emit_fp4_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_fp4_probe(self)
    }

    /// **The `nvfp4` packing of a key and value row.** A cache holding four and a half bits an
    /// element instead of sixteen is what puts a hundred-thousand-position context on one card, and
    /// this is the write side of it, held to `tenta-state`'s reference block for block.
    pub fn emit_kv_pack_nvfp4(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_pack_nvfp4(self)
    }

    /// **The `INT4` packing of a key row, paged.** This is the format the resident cache holds: a key
    /// dot product over four-bit integers costs fewer instructions than the half-precision one it
    /// replaces, where a four-bit float would cost thirteen an element to unpack on a board with no
    /// `e2m1` convert.
    pub fn emit_kv_pack_int4(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_pack_int4(self)
    }

    /// **The `INT4` key dot product, read off the hardware before it enters an eight-hundred-line
    /// kernel that the frozen tokens guard.** What is new here is the widening, the signedness of
    /// `v_dot4_i32_iu8`'s two operands, the bias an unsigned widening leaves and the order the
    /// nibbles come out in; a probe answers all four in twelve lines.
    pub fn emit_int4_dot_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_int4_dot_probe(self)
    }

    /// **The eight-bit float converts, read off the hardware.** `TF-P02-067`'s reference rounds by
    /// exhaustive search of each format's own table; this says what the one instruction does, and
    /// where they disagree it is the reference that is wrong.
    pub fn emit_fp8_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_probe(self)
    }

    pub fn emit_tr_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_tr_probe(self)
    }

    pub fn emit_attention_flash(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash(self)
    }

    pub fn emit_nvfp4_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_nvfp4_gemm_f16(self)
    }

    pub fn emit_nvfp4_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_nvfp4_gemm_f16_t1(self)
    }

    pub fn emit_nvfp4_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_nvfp4_gemm_f16_t16(self)
    }

    pub fn emit_nvfp4_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_nvfp4_gemm_f16_t32(self)
    }

    pub fn emit_mxfp4_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16(self)
    }

    /// The MXFP4 product over 48 tokens a workgroup of 128 rows: the wide product at three token tiles (TF-P02-101).
    pub fn emit_mxfp4_gemm_f16_t48(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t48(self)
    }

    pub fn emit_mxfp4_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t1(self)
    }

    pub fn emit_mxfp4_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t16(self)
    }

    pub fn emit_bf16_rerank(self) -> Result<NativeModule, EmitterError> {
        object::build_bf16_rerank(self)
    }

    pub fn emit_q6_rerank(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_rerank(self)
    }

    pub fn emit_mxfp4_gemm_f16_t16_glu(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t16_glu(self)
    }

    pub fn emit_mxfp4_gemm_f16_t64_glu(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t64_glu(self)
    }

    pub fn emit_mxfp4_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t32(self)
    }

    pub fn emit_mxfp4_gemm_f16_t256(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t256(self)
    }

    pub fn emit_mxfp4_gemm_f16_t64(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t64(self)
    }

    /// The prompt's gate and up products with the gated activation as the epilogue (TF-P02-095
    /// S16).
    pub fn emit_mxfp4_gemm_f16_t256_glu(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_gemm_f16_t256_glu(self)
    }

    pub fn emit_mx_quantize_half(self) -> Result<NativeModule, EmitterError> {
        object::build_mx_quantize_half(self)
    }

    pub fn emit_fp8_quantize_half(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_quantize_half(self)
    }

    pub fn emit_silu_half_flat_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_silu_half_flat_fp8(self)
    }

    pub fn emit_bf16_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_bf16_gemm_f16(self)
    }

    /// The F16 matrix product at the wide prompt tile (Gemma 4).
    pub fn emit_f16_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_f16_gemm_f16(self)
    }

    pub fn emit_bf16_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_bf16_gemm_f16_t1(self)
    }

    pub fn emit_bf16_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_bf16_gemm_f16_t16(self)
    }

    /// The F16 matrix product at a sixteen-token tile (Gemma 4).
    pub fn emit_f16_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_f16_gemm_f16_t16(self)
    }

    pub fn emit_f16_gemm_f16_t128(self) -> Result<NativeModule, EmitterError> {
        object::build_f16_gemm_f16_t128(self)
    }

    pub fn emit_bf16_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_bf16_gemm_f16_t32(self)
    }

    /// The F16 matrix product at a thirty-two-token tile (Gemma 4).
    pub fn emit_f16_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_f16_gemm_f16_t32(self)
    }

    pub fn emit_embed_gather_bf16(self) -> Result<NativeModule, EmitterError> {
        object::build_embed_gather_bf16(self)
    }

    pub fn emit_mxfp4_fp8_cost_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_fp8_cost_probe(self)
    }

    pub fn emit_embed_gather_q4(self) -> Result<NativeModule, EmitterError> {
        object::build_embed_gather_q4(self)
    }

    pub fn emit_embed_gather_q5(self) -> Result<NativeModule, EmitterError> {
        object::build_embed_gather_q5(self)
    }

    pub fn emit_embed_gather_q6(self) -> Result<NativeModule, EmitterError> {
        object::build_embed_gather_q6(self)
    }

    pub fn emit_mlx_affine_q2_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q2_gemm_f16(self)
    }

    pub fn emit_mlx_affine_q2_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q2_gemm_f16_t32(self)
    }

    pub fn emit_mlx_affine_q2_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q2_gemm_f16_t16(self)
    }

    pub fn emit_mlx_affine_q2_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q2_gemm_f16_t1(self)
    }

    pub fn emit_mlx_affine_q3_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q3_gemm_f16(self)
    }

    pub fn emit_mlx_affine_q3_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q3_gemm_f16_t32(self)
    }

    pub fn emit_mlx_affine_q3_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q3_gemm_f16_t16(self)
    }

    pub fn emit_mlx_affine_q3_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q3_gemm_f16_t1(self)
    }

    pub fn emit_mlx_affine_q4_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q4_gemm_f16(self)
    }

    pub fn emit_mlx_affine_q4_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q4_gemm_f16_t32(self)
    }

    pub fn emit_mlx_affine_q4_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q4_gemm_f16_t16(self)
    }

    pub fn emit_q4k_step_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_step_gemm_f16(self)
    }

    pub fn emit_q4k_step_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_step_gemm_f16_t32(self)
    }

    pub fn emit_q4k_step_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_step_gemm_f16_t16(self)
    }

    pub fn emit_q4k_int8_quantize(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_quantize(self)
    }

    pub fn emit_q4k_int8_d16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_d16(self)
    }
    pub fn emit_q4k_int8_compact(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_compact(self)
    }

    pub fn emit_q4k_int8_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_t32(self)
    }
    pub fn emit_q4k_int8_c32(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_c32(self)
    }

    pub fn emit_q4k_int8_t64(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_t64(self)
    }
    pub fn emit_q4k_int8_c64(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_c64(self)
    }

    pub fn emit_q4k_int8_t128(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_t128(self)
    }
    pub fn emit_q4k_int8_c128(self) -> Result<NativeModule, EmitterError> {
        object::build_q4k_int8_c128(self)
    }

    pub fn emit_mlx_affine_q4_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q4_gemm_f16_t1(self)
    }

    pub fn emit_mlx_affine_q4_gemm_f16_t1c(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q4_gemm_f16_t1c(self)
    }

    pub fn emit_mlx_affine_q5_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q5_gemm_f16(self)
    }

    pub fn emit_mlx_affine_q5_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q5_gemm_f16_t32(self)
    }

    pub fn emit_mlx_affine_q5_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q5_gemm_f16_t16(self)
    }

    pub fn emit_mlx_affine_q5_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q5_gemm_f16_t1(self)
    }

    pub fn emit_mlx_affine_q6_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q6_gemm_f16(self)
    }

    pub fn emit_mlx_affine_q6_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q6_gemm_f16_t32(self)
    }

    pub fn emit_mlx_affine_q6_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q6_gemm_f16_t16(self)
    }

    pub fn emit_mlx_affine_q6_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q6_gemm_f16_t1(self)
    }

    pub fn emit_mlx_affine_q8_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q8_gemm_f16(self)
    }

    pub fn emit_mlx_affine_q8_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q8_gemm_f16_t32(self)
    }

    pub fn emit_mlx_affine_q8_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q8_gemm_f16_t16(self)
    }

    pub fn emit_mlx_affine_q8_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q8_gemm_f16_t1(self)
    }

    pub fn emit_mlx_affine_q8_gemm_f16_t1c(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q8_gemm_f16_t1c(self)
    }

    pub fn emit_mlx_affine_gather(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_gather(self)
    }

    pub fn emit_attention_flash_h128(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h128(self)
    }

    pub fn emit_attention_flash_h128x32(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h128x32(self)
    }

    pub fn emit_attention_flash_mha128(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_mha128(self)
    }

    pub fn emit_kv_append_batched2048(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_2048(self)
    }

    pub fn emit_attention_decode_mha128(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_mha128(self)
    }

    pub fn emit_attention_decode_rows_mha128(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_mha128(self)
    }

    pub fn emit_attention_flash_h128x32_h16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h128x32_h16(self)
    }

    pub fn emit_attention_flash_h128x32_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h128x32_h8(self)
    }

    pub fn emit_attention_flash_mha128_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_mha128_h4(self)
    }

    pub fn emit_attention_flash_mha128_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_mha128_h8(self)
    }

    pub fn emit_attention_decode_mha128_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_mha128_h4(self)
    }

    pub fn emit_attention_decode_mha128_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_mha128_h8(self)
    }

    pub fn emit_attention_decode_rows_mha128_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_mha128_h4(self)
    }

    pub fn emit_attention_decode_rows_mha128_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_mha128_h8(self)
    }

    pub fn emit_copy_columns(self) -> Result<NativeModule, EmitterError> {
        object::build_copy_columns(self)
    }

    pub fn emit_exchange_flags(self) -> Result<NativeModule, EmitterError> {
        object::build_exchange_flags(self)
    }

    pub fn emit_sync_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_sync_probe(self)
    }

    pub fn emit_vox_ops(self) -> Result<NativeModule, EmitterError> {
        object::build_vox_ops(self)
    }

    pub fn emit_attention_flash_vox_seats(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_vox_seats(self)
    }

    pub fn emit_attention_flash_vox_bidirectional_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_vox_bidirectional_seats(self)
    }

    pub fn emit_phase_exchange_flags(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_exchange_flags(self)
    }

    pub fn emit_phases(self) -> Result<NativeModule, EmitterError> {
        object::build_phases(self)
    }

    pub fn emit_phase_q8_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_q8_gemm_f16_t1(self)
    }

    pub fn emit_phase_stream_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_stream_norm(self)
    }

    pub fn emit_phase_bf16_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_bf16_gemm_f16_t1(self)
    }

    pub fn emit_phase_conv_causal(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_conv_causal(self)
    }

    pub fn emit_phase_prefetch_lines(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_prefetch_lines(self)
    }

    pub fn emit_phase_elementwise(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_elementwise(self)
    }

    pub fn emit_prefetch_lines(self) -> Result<NativeModule, EmitterError> {
        object::build_prefetch_lines(self)
    }

    pub fn emit_phase_moe_route_partials_e256(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_moe_route_partials_e256(self)
    }

    pub fn emit_phase_moe_route_e256_shared(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_moe_route_e256_shared(self)
    }

    pub fn emit_phase_q4_gemm_f16_experts_glu_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_q4_gemm_f16_experts_glu_t1(self)
    }

    pub fn emit_phase_q4_gemm_f16_experts_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_phase_q4_gemm_f16_experts_t1(self)
    }

    pub fn emit_moe_route(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_route(self)
    }
    pub fn emit_moe_route_e256_shared(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_route_e256_shared(self)
    }
    pub fn emit_moe_route_partials_e256(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_route_partials_e256(self)
    }
    pub fn emit_moe_route_partials_e256_rows(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_route_partials_e256_rows(self)
    }

    pub fn emit_moe_group(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_group(self)
    }
    pub fn emit_moe_group_e256(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_group_e256(self)
    }
    pub fn emit_qsa_index_select(self) -> Result<NativeModule, EmitterError> {
        object::build_qsa_index_select(self)
    }
    pub fn emit_qsa_index_scores(self) -> Result<NativeModule, EmitterError> {
        object::build_qsa_index_scores(self)
    }
    pub fn emit_qsa_index_prep(self) -> Result<NativeModule, EmitterError> {
        object::build_qsa_index_prep(self)
    }

    pub fn emit_moe_gather_half(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_gather_half(self)
    }

    pub fn emit_q4_gemm_f16_experts(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_experts(self)
    }
    pub fn emit_q4_gemm_f16_experts_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_experts_t1(self)
    }
    pub fn emit_q4_gemm_f16_experts_glu(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_experts_glu(self)
    }

    pub fn emit_q4_gemm_f16_experts_glu_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_experts_glu_t1(self)
    }

    pub fn emit_q6_gemm_f16_experts(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_f16_experts(self)
    }

    pub fn emit_moe_combine(self) -> Result<NativeModule, EmitterError> {
        object::build_moe_combine(self)
    }

    /// The lossy W4A8 mode's E4M3 prompt attention (TF-P02-095 S18).
    pub fn emit_attention_flash_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8(self)
    }

    /// The lossy W4A8 mode's E4M3 prompt attention (TF-P02-095 S18).
    pub fn emit_attention_flash_fp8_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_h12(self)
    }
    /// The lossy W4A8 mode's E4M3 prompt attention over one card's six heads of a tensor-parallel
    /// group (ADR-0049 S24-7).
    pub fn emit_attention_flash_fp8_h6(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_h6(self)
    }

    /// The default FP8 mode's prompt attention over the FP8 cache (TF-P02-095 S23).
    pub fn emit_attention_flash_fp8_cache(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_cache(self)
    }

    /// The same on one card of a tensor-parallel pair (TF-P02-095 S23).
    pub fn emit_attention_flash_fp8_cache_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_cache_h12(self)
    }
    /// The default FP8 mode's prompt attention over the FP8 cache on one card's six heads of a
    /// tensor-parallel group (ADR-0049 S24-7).
    pub fn emit_attention_flash_fp8_cache_h6(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_cache_h6(self)
    }

    pub fn emit_attention_flash_wide_q8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_q8(self)
    }
    /// One card's key head of Qwen3.5's small hybrids' prompt attention on a tensor group: four heads over one key head.
    pub fn emit_attention_flash_wide_q4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_q4(self)
    }
    pub fn emit_attention_flash_wide_q16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_q16(self)
    }
    pub fn emit_attention_flash_wide_q16_kv2(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_q16_kv2(self)
    }
    pub fn emit_attention_flash_wide_q8_kv1(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_q8_kv1(self)
    }
    pub fn emit_attention_head_rows_q16_kv2(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_head_rows_q16_kv2(self)
    }
    pub fn emit_attention_head_rows_q8_kv1(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_head_rows_q8_kv1(self)
    }
    pub fn emit_attention_flash_wide_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_h12(self)
    }
    /// One card's key head of a tensor-parallel group's prompt attention (ADR-0049 S24-7).
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 4 heads of 128 over 1 key heads.
    pub fn emit_attention_flash_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h4(self)
    }
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 8 heads of 128 over 2 key heads.
    pub fn emit_attention_flash_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h8(self)
    }
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 12 heads of 128 over 3 key heads.
    pub fn emit_attention_flash_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h12(self)
    }
    /// One card's share of a dense tensor-parallel group's prompt attention (ADR-0049 S24-7b): `AttentionFlash`'s body at 16 heads of 128 over 4 key heads.
    pub fn emit_attention_flash_h16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h16(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 4 heads of 128 over 1 key heads.
    pub fn emit_attention_decode_fused_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_h4(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 8 heads of 128 over 2 key heads.
    pub fn emit_attention_decode_fused_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_h8(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 12 heads of 128 over 3 key heads.
    pub fn emit_attention_decode_fused_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_h12(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention (ADR-0049 S24-7b): `AttentionDecodeFused` at 16 heads of 128 over 4 key heads.
    pub fn emit_attention_decode_fused_h16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_h16(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 4 heads of 128 over 1 key heads.
    pub fn emit_attention_decode_rows_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_h4(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 8 heads of 128 over 2 key heads.
    pub fn emit_attention_decode_rows_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_h8(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 12 heads of 128 over 3 key heads.
    pub fn emit_attention_decode_rows_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_h12(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows (ADR-0049 S24-7b): `AttentionDecodeRows` at 16 heads of 128 over 4 key heads.
    pub fn emit_attention_decode_rows_h16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_h16(self)
    }
    /// The batched cache append over a row of 128 elements: one card's key head of a dense tensor-parallel group (ADR-0049 S24-7b).
    pub fn emit_kv_append_batched128(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_128(self)
    }
    /// The batched cache append over a row of 384 elements: one card's three key heads of a dense tensor-parallel group (ADR-0049 S24-7b).
    pub fn emit_kv_append_batched384(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_384(self)
    }
    /// The batched rotary over tokens of any number of heads of 128, the token found by a division (ADR-0049 S24-7b: three key heads of a dense tensor-parallel group's card).
    pub fn emit_rotary_batched_heads(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_batched_heads(self)
    }
    pub fn emit_attention_flash_wide_h6(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_h6(self)
    }

    pub fn emit_attention_wide_grid(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_wide_grid(self)
    }

    pub fn emit_attention_flash_wide_grid(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_grid(self)
    }

    pub fn emit_attention_flash_wide_grid_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_grid_h12(self)
    }

    pub fn emit_attention_flash_wide_grid_h6(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_grid_h6(self)
    }

    pub fn emit_attention_grid_merge(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_grid_merge(self)
    }

    pub fn emit_mx_activation_fp8_maximum(self) -> Result<NativeModule, EmitterError> {
        object::build_mx_activation_fp8_maximum(self)
    }

    pub fn emit_stamp(self) -> Result<NativeModule, EmitterError> {
        object::build_stamp(self)
    }

    pub fn emit_prefill_half_mx(self) -> Result<NativeModule, EmitterError> {
        object::build_prefill_half_mx(self)
    }

    pub fn emit_silu_half_mx(self) -> Result<NativeModule, EmitterError> {
        object::build_silu_half_mx(self)
    }

    pub fn emit_mx_activation_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_mx_activation_fp8(self)
    }

    /// The W4A8 prototype's normalization into the product's E4M3 operand (TF-P02-095 S17).
    pub fn emit_rms_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_fp8(self)
    }

    /// The W4A8 prototype's E4M3 quantization of the gated activation (TF-P02-095 S17).
    pub fn emit_half_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_half_fp8(self)
    }

    pub fn emit_mxfp4_w4a8_t256(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_w4a8_t256(self)
    }

    /// The `Q4_0` prompt product on the eight-bit matrix instruction (Gemma 4 31B's FP8 prompt mode).
    pub fn emit_q40_w4a8_t256(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_0_w4a8_t256(self)
    }

    /// The MLX affine 4-bit prompt product on the eight-bit matrix instruction (an MLX release's FP8 prompt mode).
    pub fn emit_mlx_affine_q4_w4a8_t256(self) -> Result<NativeModule, EmitterError> {
        object::build_mlx_affine_q4_w4a8_t256(self)
    }

    pub fn emit_mxfp4_w4a8_r32_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_w4a8_r32_t16(self)
    }

    pub fn emit_mxfp4_w4a8_r64_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_w4a8_r64_t16(self)
    }

    pub fn emit_mxfp4_w4a8_r64_t64(self) -> Result<NativeModule, EmitterError> {
        object::build_mxfp4_w4a8_r64_t64(self)
    }

    pub fn emit_fp8_channel_activation(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_channel_activation(self)
    }

    pub fn emit_fp8_channel_maximum(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_channel_maximum(self)
    }

    pub fn emit_fp8_channel_t256(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_channel_t256(self)
    }

    pub fn emit_fp8_channel_r32_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_channel_r32_t16(self)
    }

    pub fn emit_fp8_channel_r64_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_channel_r64_t16(self)
    }

    pub fn emit_fp8_channel_r64_t64(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_channel_r64_t64(self)
    }

    pub fn emit_nvfp4_gemm_f16_t256(self) -> Result<NativeModule, EmitterError> {
        object::build_nvfp4_gemm_f16_t256(self)
    }

    pub fn emit_attention_fp8_fold(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_fp8_fold(self)
    }

    pub fn emit_attention_fp8_shared3(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_fp8_shared3(self)
    }

    pub fn emit_attention_fp8_shared4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_fp8_shared4(self)
    }

    pub fn emit_attention_fp8_shared5(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_fp8_shared5(self)
    }

    pub fn emit_attention_fp8_shared6(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_fp8_shared6(self)
    }

    pub fn emit_attention_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_fp8(self)
    }

    pub fn emit_kv_append_fp8_h128(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_h128(self)
    }
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 4 heads of 128 over 1 key heads.
    pub fn emit_kv_append_fp8_h128_keys1(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_h128_keys1(self)
    }
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 8 heads of 128 over 2 key heads.
    pub fn emit_kv_append_fp8_h128_keys2(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_h128_keys2(self)
    }
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 12 heads of 128 over 3 key heads.
    pub fn emit_kv_append_fp8_h128_keys3(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_h128_keys3(self)
    }
    /// One card's share of a dense tensor-parallel group's batched append of its FP8 cache (ADR-0050 amendment of 2026-11-27): `KvAppendFp8H128` at 16 heads of 128 over 4 key heads.
    pub fn emit_kv_append_fp8_h128_keys4(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_h128_keys4(self)
    }

    pub fn emit_kv_append_fp8_r1024(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_r1024(self)
    }

    pub fn emit_kv_append_fp8_r512(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_r512(self)
    }
    /// The FP8 cache's append over a row of 256 (ADR-0049 S24-7).
    pub fn emit_kv_append_fp8_r256(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_fp8_r256(self)
    }

    pub fn emit_embed_gather_q8(self) -> Result<NativeModule, EmitterError> {
        object::build_embed_gather_q8(self)
    }

    pub fn emit_embed_gather(self) -> Result<NativeModule, EmitterError> {
        object::build_embed_gather(self)
    }

    pub fn emit_attention_decode_fused_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_fp8(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 4 heads of 128 over 1 key heads.
    pub fn emit_attention_decode_fused_fp8_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_fp8_h4(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 8 heads of 128 over 2 key heads.
    pub fn emit_attention_decode_fused_fp8_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_fp8_h8(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 12 heads of 128 over 3 key heads.
    pub fn emit_attention_decode_fused_fp8_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_fp8_h12(self)
    }
    /// One card's share of a dense tensor-parallel group's fused decode attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeFusedFp8` at 16 heads of 128 over 4 key heads.
    pub fn emit_attention_decode_fused_fp8_h16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused_fp8_h16(self)
    }

    pub fn emit_attention_decode_fused(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_fused(self)
    }

    pub fn emit_attention_decode_rows_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_fp8(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 4 heads of 128 over 1 key heads.
    pub fn emit_attention_decode_rows_fp8_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_fp8_h4(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 8 heads of 128 over 2 key heads.
    pub fn emit_attention_decode_rows_fp8_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_fp8_h8(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 12 heads of 128 over 3 key heads.
    pub fn emit_attention_decode_rows_fp8_h12(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_fp8_h12(self)
    }
    /// One card's share of a dense tensor-parallel group's verify-pass attention over runs of rows over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionDecodeRowsFp8` at 16 heads of 128 over 4 key heads.
    pub fn emit_attention_decode_rows_fp8_h16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows_fp8_h16(self)
    }

    pub fn emit_attention_decode_rows(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_rows(self)
    }

    pub fn emit_attention_wide_rows(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_wide_rows(self)
    }

    pub fn emit_attention_decode_int4_keys(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_int4_keys(self)
    }

    pub fn emit_kv_append_batched_int4_keys(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_int4_keys(self)
    }

    pub fn emit_kv_append_batched_int4_keys_fp8_values(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_int4_keys_fp8_values(self)
    }

    pub fn emit_wmma_probe_iu4(self) -> Result<NativeModule, EmitterError> {
        object::build_wmma_probe_iu4(self)
    }

    pub fn emit_wmma_probe_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_wmma_probe_fp8(self)
    }

    pub fn emit_attention_flash_int4_keys(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_int4_keys(self)
    }

    pub fn emit_attention_flash_fp8_keys_fp8_values(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_keys_fp8_values(self)
    }
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 4 heads of 128 over 1 key heads.
    pub fn emit_attention_flash_fp8_keys_fp8_values_h4(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_keys_fp8_values_h4(self)
    }
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 8 heads of 128 over 2 key heads.
    pub fn emit_attention_flash_fp8_keys_fp8_values_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_keys_fp8_values_h8(self)
    }
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 12 heads of 128 over 3 key heads.
    pub fn emit_attention_flash_fp8_keys_fp8_values_h12(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_keys_fp8_values_h12(self)
    }
    /// One card's share of a dense tensor-parallel group's prompt attention over its FP8 cache (ADR-0050 amendment of 2026-11-27): `AttentionFlashFp8KeysFp8Values` at 16 heads of 128 over 4 key heads.
    pub fn emit_attention_flash_fp8_keys_fp8_values_h16(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_fp8_keys_fp8_values_h16(self)
    }

    pub fn emit_attention_flash_int4_keys_fp8_values(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_int4_keys_fp8_values(self)
    }

    pub fn emit_fp8_decode_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_fp8_decode_probe(self)
    }

    pub fn emit_attention_decode_int4_keys_fp8_values(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode_int4_keys_fp8_values(self)
    }

    pub fn emit_silu_half(self) -> Result<NativeModule, EmitterError> {
        object::build_silu_half(self)
    }

    pub fn emit_head_norm_rotary_rows(self) -> Result<NativeModule, EmitterError> {
        object::build_head_norm_rotary_rows(self)
    }

    pub fn emit_head_norm_rotary(self) -> Result<NativeModule, EmitterError> {
        object::build_head_norm_rotary(self)
    }
    pub fn emit_rotary_pairs_table(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_pairs_table(self)
    }

    pub fn emit_row_mean(self) -> Result<NativeModule, EmitterError> {
        object::build_row_mean(self)
    }

    pub fn emit_kv_append_batched512(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_512(self)
    }
    pub fn emit_kv_append_batched512_indexed(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_512_indexed(self)
    }
    pub fn emit_kv_append_batched256_indexed(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_256_indexed(self)
    }
    /// The batched cache append over a row of 256 (ADR-0049 S24-7).
    pub fn emit_kv_append_batched256(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append_batched_256(self)
    }

    pub fn emit_attention_flash_gemma_sliding(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma_sliding(self)
    }

    pub fn emit_attention_flash_gemma_full(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma_full(self)
    }

    pub fn emit_gelu_tanh_half(self) -> Result<NativeModule, EmitterError> {
        object::build_gelu_tanh_half(self)
    }

    pub fn emit_attention_flash_h64x32_bidirectional(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_h64x32_bidirectional(self)
    }

    pub fn emit_attention_flash_dflash(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_dflash(self)
    }

    pub fn emit_dflash_conv(self) -> Result<NativeModule, EmitterError> {
        object::build_dflash_conv(self)
    }

    pub fn emit_attention_flash_dspine_seats(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_dspine_seats(self)
    }

    pub fn emit_attention_flash_dspine_seats_h16(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_dspine_seats_h16(self)
    }

    /// Gemma 4 31B's DFlash drafter's sliding block attention over every seat of a draft.
    pub fn emit_attention_flash_gemma4_dflash_sliding_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash_sliding_seats(self)
    }

    /// Gemma 4 31B's DFlash drafter's full block attention over every seat of a draft.
    pub fn emit_attention_flash_gemma4_dflash_full_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash_full_seats(self)
    }

    /// A pair rank's share of Gemma 4 31B's DFlash drafter's sliding block attention over every seat of a draft.
    pub fn emit_attention_flash_gemma4_dflash_rank_sliding_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash_rank_sliding_seats(self)
    }

    /// A pair rank's share of Gemma 4 31B's DFlash drafter's full block attention over every seat of a draft.
    pub fn emit_attention_flash_gemma4_dflash_rank_full_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash_rank_full_seats(self)
    }
    /// Gemma 4 12B's DFlash drafter: its sliding block attention, causal within 2,047 positions behind the query over every seat of a draft (thirty-two heads of 128 over eight key heads).
    pub fn emit_attention_flash_gemma4_dflash12b_sliding_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash12b_sliding_seats(self)
    }
    /// Gemma 4 12B's DFlash drafter: its full block attention, no mask over every seat of a draft (thirty-two heads of 128 over eight key heads).
    pub fn emit_attention_flash_gemma4_dflash12b_full_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash12b_full_seats(self)
    }
    /// A pair rank's share of Gemma 4 12B's DFlash drafter: its sliding block attention, causal within 2,047 positions behind the query over every seat of a draft (sixteen heads of 128 over four key heads).
    pub fn emit_attention_flash_gemma4_dflash12b_rank_sliding_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash12b_rank_sliding_seats(self)
    }
    /// A pair rank's share of Gemma 4 12B's DFlash drafter: its full block attention, no mask over every seat of a draft (sixteen heads of 128 over four key heads).
    pub fn emit_attention_flash_gemma4_dflash12b_rank_full_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_gemma4_dflash12b_rank_full_seats(self)
    }
    /// Muse Glimmer's DFlash 2 drafter: its block attention, no causal mask within its window of 2,047 either way, over
    /// every seat of a draft (thirty-two heads of 128 over eight key heads).
    pub fn emit_attention_flash_muse_dflash_seats(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_muse_dflash_seats(self)
    }
    /// A pair rank's share of Muse Glimmer's DFlash 2 drafter's block attention (sixteen heads of 128 over four key heads).
    pub fn emit_attention_flash_muse_dflash_rank_seats(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_muse_dflash_rank_seats(self)
    }

    pub fn emit_attention_flash_dspine_seats_h8(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_dspine_seats_h8(self)
    }

    /// Qwen4-35B-A3B's DFlash 2 drafter's sliding block attention over every seat of a draft.
    pub fn emit_attention_flash_qwen4_dflash_sliding_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_qwen4_dflash_sliding_seats(self)
    }

    /// One pair rank's share of Qwen4-35B-A3B's DFlash 2 drafter's sliding block attention over every seat of a draft.
    pub fn emit_attention_flash_qwen4_dflash_rank_sliding_seats(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_qwen4_dflash_rank_sliding_seats(self)
    }

    pub fn emit_attention_flash_dspine(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_dspine(self)
    }

    pub fn emit_dspine_row_scale(self) -> Result<NativeModule, EmitterError> {
        object::build_dspine_row_scale(self)
    }

    pub fn emit_dspine_message(self) -> Result<NativeModule, EmitterError> {
        object::build_dspine_message(self)
    }

    pub fn emit_dspine_resolve(self) -> Result<NativeModule, EmitterError> {
        object::build_dspine_resolve(self)
    }

    pub fn emit_dspine_finish(self) -> Result<NativeModule, EmitterError> {
        object::build_dspine_finish(self)
    }

    pub fn emit_dspine_rank_sum(self) -> Result<NativeModule, EmitterError> {
        object::build_dspine_rank_sum(self)
    }

    pub fn emit_f32_top16(self) -> Result<NativeModule, EmitterError> {
        object::build_f32_top16(self)
    }

    pub fn emit_q4_gemv_c2(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemv_c2(self)
    }

    pub fn emit_q4_gemv_f16_c2(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemv_f16_c2(self)
    }

    pub fn emit_q4_gemv_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemv_f16(self)
    }

    pub fn emit_q8_gemv_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q8_gemv_f16(self)
    }

    pub fn emit_half_flat(self) -> Result<NativeModule, EmitterError> {
        object::build_half_flat(self)
    }

    pub fn emit_silu_half_flat(self) -> Result<NativeModule, EmitterError> {
        object::build_silu_half_flat(self)
    }

    pub fn emit_sigmoid_gate_half_mx(self) -> Result<NativeModule, EmitterError> {
        object::build_sigmoid_gate_half_mx(self)
    }

    pub fn emit_head_norm_rotary_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_head_norm_rotary_fp8(self)
    }

    pub fn emit_half_flat_mx(self) -> Result<NativeModule, EmitterError> {
        object::build_half_flat_mx(self)
    }

    pub fn emit_silu_half_flat_mx(self) -> Result<NativeModule, EmitterError> {
        object::build_silu_half_flat_mx(self)
    }

    pub fn emit_q8_gemm_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_q8_gemm_f16(self)
    }

    pub fn emit_rms_row(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_row(self)
    }
    pub fn emit_rms_row_sigmoid(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_row_sigmoid(self)
    }

    /// Several narrow rows a workgroup of the weighted normalization (TF-P02-095 S18).
    pub fn emit_rms_rows(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_rows(self)
    }
    pub fn emit_rms_rows_sigmoid(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_rows_sigmoid(self)
    }

    pub fn emit_rms_row_wide(self) -> Result<NativeModule, EmitterError> {
        object::build_rms_row_wide(self)
    }

    pub fn emit_l2_row(self) -> Result<NativeModule, EmitterError> {
        object::build_l2_row(self)
    }

    pub fn emit_elementwise(self) -> Result<NativeModule, EmitterError> {
        object::build_elementwise(self)
    }

    pub fn emit_copy_flat(self) -> Result<NativeModule, EmitterError> {
        object::build_copy_flat(self)
    }

    /// A chained greedy step's prologue (ABI 44 group 41).
    pub fn emit_chain_ids(self) -> Result<NativeModule, EmitterError> {
        object::build_chain_ids(self)
    }

    pub fn emit_f32_mask_words(self) -> Result<NativeModule, EmitterError> {
        object::build_mask_words(self)
    }

    pub fn emit_copy_list(self) -> Result<NativeModule, EmitterError> {
        object::build_copy_list(self)
    }

    pub fn emit_graph_conv_pointwise(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_pointwise(self)
    }

    pub fn emit_graph_conv_depthwise3(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_depthwise3(self)
    }

    pub fn emit_graph_conv_direct(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_direct(self)
    }

    pub fn emit_graph_maxpool(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_maxpool(self)
    }

    pub fn emit_graph_resize_nearest(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_resize_nearest(self)
    }

    pub fn emit_graph_resize_linear(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_resize_linear(self)
    }

    pub fn emit_graph_add(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_add(self)
    }

    pub fn emit_graph_unary(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_unary(self)
    }

    pub fn emit_graph_copy_strided(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_copy_strided(self)
    }

    pub fn emit_graph_batchnorm(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_batchnorm(self)
    }

    pub fn emit_graph_global_average_pool(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_global_average_pool(self)
    }

    pub fn emit_graph_conv_transpose(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_transpose(self)
    }

    pub fn emit_graph_softmax(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_softmax(self)
    }

    pub fn emit_graph_matmul(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_matmul(self)
    }

    pub fn emit_graph_transcend(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_transcend(self)
    }

    pub fn emit_graph_where(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_where(self)
    }

    pub fn emit_graph_conv_depthwise(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_depthwise(self)
    }

    pub fn emit_graph_conv_patches(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_patches(self)
    }

    pub fn emit_graph_conv_direct_tile(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_direct_tile(self)
    }

    pub fn emit_graph_conv_direct_tile_narrow(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_direct_tile_narrow(self)
    }

    pub fn emit_graph_conv_pointwise_narrow(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_pointwise_narrow(self)
    }

    pub fn emit_graph_conv_direct_tile_strided(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_direct_tile_strided(self)
    }

    pub fn emit_graph_conv_direct_tile_strided_narrow(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_direct_tile_strided_narrow(self)
    }

    pub fn emit_graph_conv_pointwise_tile(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_conv_pointwise_tile(self)
    }

    pub fn emit_graph_embedding(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_embedding(self)
    }

    pub fn emit_graph_layernorm(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_layernorm(self)
    }

    pub fn emit_graph_chain(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_chain(self)
    }

    pub fn emit_graph_row_pick(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_row_pick(self)
    }

    pub fn emit_graph_transpose_tile(self) -> Result<NativeModule, EmitterError> {
        object::build_graph_transpose_tile(self)
    }

    pub fn emit_whisper_gemm_w4x4(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::Gemm4x4)
    }

    pub fn emit_whisper_gemm_w4x1(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::Gemm4x1)
    }

    pub fn emit_whisper_gemm_w1x1s8(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::Gemm1x1s8)
    }

    pub fn emit_whisper_layer_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::LayerNorm)
    }

    pub fn emit_whisper_attention(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::Attention)
    }

    pub fn emit_whisper_embed(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::Embed)
    }

    pub fn emit_whisper_kv_store(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::KvStore)
    }

    pub fn emit_whisper_flash(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::Flash)
    }

    pub fn emit_whisper_flash_d80(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::FlashD80)
    }

    pub fn emit_whisper_rotary_table(self) -> Result<NativeModule, EmitterError> {
        object::build_whisper(self, whisper_program::WhisperKernel::RotaryTable)
    }

    /// **Gemma 4: the root-mean-square norm of segments, in the card's own reduction order.**
    pub fn emit_gemma4_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::Norm)
    }

    /// **Gemma 4: the wide norm**, segments up to 5,376 (the 31B's hidden row).
    pub fn emit_gemma4_norm_wide(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::NormWide)
    }

    /// **The norm of Muse Glimmer's 6,656-wide rows, its two epsilons** (ADR-0016 amendment of 2026-12-19, kind 18).
    pub fn emit_muse_glimmer_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::MuseNorm)
    }

    /// **Muse Glimmer's head norm, a wave a head of 128, its rotary over adjacent pairs** (ADR-0016 amendment of 2026-12-19, kind 18).
    pub fn emit_muse_glimmer_head_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::MuseHeadNorm)
    }

    /// **Muse Glimmer's gates, the attention's sigmoid and the feed-forward's SwiGLU** (ADR-0016 amendment of 2026-12-19, kind 18).
    pub fn emit_muse_glimmer_gate(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::MuseGate)
    }

    /// **Muse Glimmer's sliding layers' attention, 32 heads of 128 over 2 key heads** (ADR-0016 amendment of 2026-12-19, kind 18).
    pub fn emit_muse_glimmer_attention_sliding(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::MuseAttentionSliding)
    }

    /// **Muse Glimmer's full layers' attention, 32 heads of 128 over 2 key heads, no window** (ADR-0016 amendment of 2026-12-19, kind 18).
    pub fn emit_muse_glimmer_attention_full(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::MuseAttentionFull)
    }

    /// **A pair rank's half of Muse Glimmer's sliding layers' attention, 16 heads over 1 key head** (ADR-0016 amendment of 2026-12-19, kind 18).
    pub fn emit_muse_glimmer_attention_rank_sliding(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::MuseAttentionRankSliding)
    }

    /// **A pair rank's half of Muse Glimmer's full layers' attention, 16 heads over 1 key head** (ADR-0016 amendment of 2026-12-19, kind 18).
    pub fn emit_muse_glimmer_attention_rank_full(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::MuseAttentionRankFull)
    }

    /// **Gemma 4: the head norm**, a layer's query, key and value heads, one wave a head.
    pub fn emit_gemma4_head_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::HeadNorm)
    }

    /// **Gemma 4: the MXFP4 prompt product over a narrow plane**, 112 rows by 256 tokens a workgroup.
    pub fn emit_gemma4_mxfp4_w4a8_rows(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::Mxfp4W4a8Rows)
    }

    /// **Gemma 4: the GELU-tanh gate in binary32.**
    pub fn emit_gemma4_gelu_gate(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::GeluGate)
    }

    /// **Gemma 4: the sliding layers' attention on matrix instructions over every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_sliding(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionTiledSliding)
    }

    /// **Gemma 4: the full layers' attention on matrix instructions over every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_full(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionTiledFull)
    }

    /// **Gemma 4: the sliding layers' attention over two key heads (E4B), every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_sliding_kv2(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionTiledSlidingKv2)
    }

    /// **Gemma 4: the full layers' attention over two key heads (E4B), every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_full_kv2(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionTiledFullKv2)
    }

    /// **Gemma 4: E2B's full layers' decode attention, per head, a row past the depth walked by the deep walk**
    /// (2026-12-11).
    pub fn emit_gemma4_attention_tiled_full_deep(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionTiledFullDeep)
    }

    /// **Gemma 4: E4B's full layers' decode attention, per head, a row past the depth walked by the deep walk**
    /// (2026-12-11).
    pub fn emit_gemma4_attention_tiled_full_kv2_deep(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledFullKv2Deep,
        )
    }

    /// **Gemma 4: E2B's full layers' decode attention, a tile's rows its key head's query heads, a row past the depth
    /// walked by the deep walk** (2026-12-11).
    pub fn emit_gemma4_attention_head_rows_full_deep(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsFullDeep,
        )
    }

    /// **Gemma 4: E4B's full layers' decode attention, a tile's rows a key head's query heads, a row past the depth
    /// walked by the deep walk** (2026-12-11).
    pub fn emit_gemma4_attention_head_rows_full_kv2_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsFullKv2Deep,
        )
    }

    /// **Gemma 4: E2B's full layers' decode attention on head rows and the deep walk, every unit a workgroup**
    /// (2026-12-11).
    pub fn emit_gemma4_attention_head_rows_spread_full_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsSpreadFullDeep,
        )
    }

    /// **Gemma 4: E4B's full layers' decode attention on head rows and the deep walk, every unit a workgroup**
    /// (2026-12-11).
    pub fn emit_gemma4_attention_head_rows_spread_full_kv2_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsSpreadFullKv2Deep,
        )
    }

    /// **Gemma 4: the 12B's full layers' decode attention on head rows and the deep walk, a tile one token of its one key head's sixteen query heads** (2026-12-11).
    pub fn emit_gemma4_attention_head_rows_full_q16_kv1_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsFullQ16Kv1Deep,
        )
    }

    /// **Gemma 4: the 12B's full layers' decode attention, the per-head form of the deep walk** (2026-12-11).
    pub fn emit_gemma4_attention_tiled_full_q16_kv1_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledFullQ16Kv1Deep,
        )
    }

    /// **Gemma 4: the 12B's full layers' decode attention on head rows and the deep walk, every unit a workgroup** (2026-12-11).
    pub fn emit_gemma4_attention_head_rows_spread_full_q16_kv1_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsSpreadFullQ16Kv1Deep,
        )
    }

    /// **Gemma 4: the 12B's sliding layers' attention, sixteen heads over eight key heads, every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_sliding_q16_kv8(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledSlidingQ16Kv8,
        )
    }

    /// **Gemma 4: the 12B's full layers' attention, sixteen heads over one key head, every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_full_q16_kv1(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionTiledFullQ16Kv1)
    }

    /// **Gemma 4: a sequence slice of E2B's sliding layers on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_sliding(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionGridSliding)
    }

    /// **Gemma 4: a sequence slice of E2B's full layers on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_full(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionGridFull)
    }

    /// **Gemma 4: a sequence slice of the 12B's sliding layers on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_sliding_q16_kv8(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionGridSlidingQ16Kv8,
        )
    }

    /// **Gemma 4: a sequence slice of the 12B's full layers on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_full_q16_kv1(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionGridFullQ16Kv1)
    }

    /// **Gemma 4: a sequence slice of E2B's full layers' decode, head rows on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_head_rows_full_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionGridHeadRowsFullDeep,
        )
    }

    /// **Gemma 4: a sequence slice of E2B's full layers' decode, per head on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_tiled_full_deep(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionGridTiledFullDeep,
        )
    }

    /// **Gemma 4: a sequence slice of E2B's full layers' decode, head rows, every unit a workgroup on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_head_rows_spread_full_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionGridHeadRowsSpreadFullDeep,
        )
    }

    /// **Gemma 4: a sequence slice of the 12B's full layers' decode, head rows on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_head_rows_full_q16_kv1_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionGridHeadRowsFullQ16Kv1Deep,
        )
    }

    /// **Gemma 4: a sequence slice of the 12B's full layers' decode, per head on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_tiled_full_q16_kv1_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionGridTiledFullQ16Kv1Deep,
        )
    }

    /// **Gemma 4: a sequence slice of the 12B's full layers' decode, head rows, every unit a workgroup on a tensor group** (ADR-0049 amendment of 2026-12-12).
    pub fn emit_gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionGridHeadRowsSpreadFullQ16Kv1Deep,
        )
    }

    /// **Gemma 4: the 31B's sliding layers' attention, thirty-two heads over sixteen key heads, every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_sliding_q32_kv16(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledSlidingQ32Kv16,
        )
    }

    /// **Gemma 4: the 31B's full layers' attention, thirty-two heads over four key heads, every seat of a wave**, each
    /// key head's tiles shared by its eight query heads.
    pub fn emit_gemma4_attention_shared_full_q32_kv4(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionSharedFullQ32Kv4,
        )
    }

    /// **Gemma 4: the 31B's sliding layers' attention over its FP8 cache** (ADR-0050 amendment of 2026-12-07).
    pub fn emit_gemma4_attention_tiled_sliding_q32_kv16_fp8(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledSlidingQ32Kv16Fp8,
        )
    }

    /// **Gemma 4: the 31B's full layers' shared walk over its FP8 cache** (ADR-0050 amendment of 2026-12-07).
    pub fn emit_gemma4_attention_shared_full_q32_kv4_fp8(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8,
        )
    }

    /// **Gemma 4: the 31B's full layers' shared walk on the eight-bit matrix instruction** (ADR-0016 amendment of
    /// 2026-12-10): a prompt wave of the FP8 prompt mode.
    pub fn emit_gemma4_attention_shared_full_q32_kv4_fp8_products(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionSharedFullQ32Kv4Fp8Products,
        )
    }

    /// **Gemma 4: the 31B's full layers' decode attention over its FP8 cache, a tile's rows a key head's query heads**
    /// (2026-12-07): every row the shared walk's bits.
    pub fn emit_gemma4_attention_head_rows_full_q32_kv4_fp8(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsFullQ32Kv4Fp8,
        )
    }

    /// **Gemma 4: the 31B's full layers' decode attention over its FP8 cache, every unit of the walk a workgroup of its
    /// own** (2026-12-08): every row the shared walk's bits.
    pub fn emit_gemma4_attention_head_rows_spread_full_q32_kv4_fp8(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4Fp8,
        )
    }

    /// **Gemma 4: the 31B's full layers' decode attention over its half-precision cache, a tile's rows a key head's
    /// query heads** (2026-12-10): every row the shared walk's bits.
    pub fn emit_gemma4_attention_head_rows_full_q32_kv4(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsFullQ32Kv4,
        )
    }

    /// **Gemma 4: [`Self::emit_gemma4_attention_head_rows_full_q32_kv4`] with every unit of the walk a workgroup of its own** (2026-12-10).
    pub fn emit_gemma4_attention_head_rows_spread_full_q32_kv4(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsSpreadFullQ32Kv4,
        )
    }

    /// **Gemma 4: the 31B's sliding layers over its FP8 cache on a rank of a pair** (ADR-0049 amendment of 2026-12-07).
    pub fn emit_gemma4_attention_tiled_sliding_q16_kv8_fp8(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledSlidingQ16Kv8Fp8,
        )
    }

    /// **Gemma 4: the 31B's full layers' per-head walk over its FP8 cache on a rank of a pair** (ADR-0049 amendment of 2026-12-07).
    pub fn emit_gemma4_attention_shared_full_q16_kv2_fp8(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionSharedFullQ16Kv2Fp8,
        )
    }

    /// **Gemma 4: the 31B's full layers' decode attention over its FP8 cache on a rank of a pair, a tile's rows a key head's query heads** (ADR-0049 amendment of 2026-12-07).
    pub fn emit_gemma4_attention_head_rows_full_q16_kv2_fp8(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionHeadRowsFullQ16Kv2Fp8,
        )
    }

    /// **Gemma 4: the 31B's full layers on a rank of a pair (sixteen heads over two key heads of 512, a pool row of
    /// 2,048), every seat of a wave.**
    pub fn emit_gemma4_attention_shared_full_q16_kv2(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionSharedFullQ16Kv2,
        )
    }

    /// **Gemma 4: the 12B's sliding layers on a rank of a pair (eight heads over four key heads of 256, a window of
    /// 1,024, a pool row of 1,024), every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_sliding_q8_kv4(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledSlidingQ8Kv4,
        )
    }

    /// **Gemma 4: the 12B's full layers on a rank of a pair (eight heads over its one key head of 512, a pool row of
    /// 1,024), every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_full_q8_kv1_row1024(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledFullQ8Kv1Row1024,
        )
    }

    /// **Gemma 4: E2B's and E4B's sliding layers on a rank of a pair (four heads over one key head of 256, a window of
    /// 512, a pool row of 512), every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_sliding_q4_kv1(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(
            self,
            gemma4_program::Gemma4Kernel::AttentionTiledSlidingQ4Kv1,
        )
    }

    /// **Gemma 4: E2B's and E4B's full layers on a rank of a pair (four heads over one key head of 512, a pool row of
    /// 512), every seat of a wave.**
    pub fn emit_gemma4_attention_tiled_full_q4_kv1(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::AttentionTiledFullQ4Kv1)
    }

    /// **Gemma 4: the `Q6_K` table rows gathered by token, scaled.**
    pub fn emit_gemma4_gather(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::Gather)
    }

    /// **Gemma 4: the scaled sum `(x + y) · s` or `x · s`.**
    pub fn emit_gemma4_scale_add(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::ScaleAdd)
    }

    /// **Gemma 4: the final logit soft-cap of a sampled row** (ABI 71), `tenta_numerics::tenta_soft_cap` in place.
    pub fn emit_gemma4_soft_cap(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::SoftCap)
    }

    /// **Gemma 4: a `Q4_0` plane's rows copied into the interleaved layout, or as they lie**, every bit kept.
    pub fn emit_gemma4_interleave(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::Interleave)
    }
    pub fn emit_q4k_int8_repack(self) -> Result<NativeModule, EmitterError> {
        object::build_gemma4(self, gemma4_program::Gemma4Kernel::Q4kInt8Repack)
    }

    pub fn emit_post_norm_linear_narrow(self) -> Result<NativeModule, EmitterError> {
        object::build_post_norm(self, post_norm_program::PostNormKernel::LinearNarrow)
    }

    pub fn emit_post_norm_attention(self) -> Result<NativeModule, EmitterError> {
        object::build_post_norm(self, post_norm_program::PostNormKernel::Attention)
    }

    pub fn emit_post_norm_layer_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_post_norm(self, post_norm_program::PostNormKernel::LayerNorm)
    }

    pub fn emit_post_norm_linear_scalar(self) -> Result<NativeModule, EmitterError> {
        object::build_post_norm(self, post_norm_program::PostNormKernel::LinearScalar)
    }

    pub fn emit_vits_conv(self) -> Result<NativeModule, EmitterError> {
        object::build_vits(self, vits_program::VitsKernel::Conv)
    }

    pub fn emit_vits_conv_transpose(self) -> Result<NativeModule, EmitterError> {
        object::build_vits(self, vits_program::VitsKernel::ConvTranspose)
    }

    pub fn emit_vits_layer_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_vits(self, vits_program::VitsKernel::LayerNorm)
    }

    pub fn emit_vits_pointwise(self) -> Result<NativeModule, EmitterError> {
        object::build_vits(self, vits_program::VitsKernel::Pointwise)
    }

    pub fn emit_vits_attention(self) -> Result<NativeModule, EmitterError> {
        object::build_vits(self, vits_program::VitsKernel::Attention)
    }

    pub fn emit_vits_spline(self) -> Result<NativeModule, EmitterError> {
        object::build_vits(self, vits_program::VitsKernel::Spline)
    }

    pub fn emit_rotary_half(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_half(self)
    }

    pub fn emit_rotary_int4(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_int4(self)
    }

    pub fn emit_rotary_partial(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_partial(self)
    }

    pub fn emit_rotary_imrope(self) -> Result<NativeModule, EmitterError> {
        object::build_rotary_imrope(self)
    }

    pub fn emit_conv_causal(self) -> Result<NativeModule, EmitterError> {
        object::build_conv_causal(self)
    }

    pub fn emit_delta_rule_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_delta_rule_f16(self)
    }

    pub fn emit_nano_delta(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_delta(self)
    }
    pub fn emit_nano_grid_product(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_grid_product(self)
    }
    pub fn emit_nano_book_product(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_book_product(self)
    }
    pub fn emit_nano_product(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_product(self)
    }
    /// One of the own programs of NemoChonk Nano's vision tower.
    ///
    /// # Errors
    /// A program that is another list's.
    pub(crate) fn emit_nano_tower(
        self,
        kernel: nano_tower_program::NanoTowerKernel,
    ) -> Result<NativeModule, EmitterError> {
        object::build_nano_tower(self, kernel)
    }
    pub fn emit_nano_product_tiles(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_product_tiles(self)
    }
    pub fn emit_nano_expert_tiles(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_expert_tiles(self)
    }
    pub fn emit_nano_wide_tiles(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_wide_tiles(self)
    }
    pub fn emit_nano_int8_quantize(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_quantize(self)
    }
    pub fn emit_nano_int8_q8(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q8(self)
    }
    pub fn emit_nano_int8_q8_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q8_up(self)
    }
    pub fn emit_nano_int8_mxfp4(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_mxfp4(self)
    }
    pub fn emit_nano_int8_mxfp4_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_mxfp4_up(self)
    }
    pub fn emit_nano_int8_q6k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q6k(self)
    }
    pub fn emit_nano_int8_q6k_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q6k_up(self)
    }
    pub fn emit_nano_int8_iq3s(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq3s(self)
    }
    pub fn emit_nano_int8_iq3xxs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq3xxs(self)
    }
    pub fn emit_nano_int8_q5k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q5k(self)
    }
    pub fn emit_nano_int8_q5k_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q5k_up(self)
    }
    pub fn emit_nano_int8_q4k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q4k(self)
    }
    pub fn emit_nano_int8_q4k_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_q4k_up(self)
    }
    pub fn emit_nano_int8_iq4xs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq4xs(self)
    }
    pub fn emit_nano_int8_iq4xs_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq4xs_up(self)
    }
    pub fn emit_nano_int8_iq2s(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq2s(self)
    }
    pub fn emit_nano_int8_iq2xs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq2xs(self)
    }
    pub fn emit_nano_int8_iq2xs_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq2xs_up(self)
    }
    pub fn emit_nano_int8_iq2xxs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq2xxs(self)
    }
    pub fn emit_nano_int8_iq2xxs_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq2xxs_up(self)
    }
    pub fn emit_nano_int8_iq1s(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_iq1s(self)
    }
    pub fn emit_nano_int16_quantize(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_quantize(self)
    }
    pub fn emit_nano_int16_q8(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q8(self)
    }
    pub fn emit_nano_int16_q8_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q8_up(self)
    }
    pub fn emit_nano_int16_mxfp4(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_mxfp4(self)
    }
    pub fn emit_nano_int16_mxfp4_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_mxfp4_up(self)
    }
    pub fn emit_nano_int8_mxfp4_turned(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int8_mxfp4_turned(self)
    }
    pub fn emit_nano_int16_mxfp4_live(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_mxfp4_live(self)
    }
    pub fn emit_nano_int16_mxfp4_picked(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_mxfp4_picked(self)
    }
    pub fn emit_nano_int16_q6k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q6k(self)
    }
    pub fn emit_nano_int16_q6k_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q6k_up(self)
    }
    pub fn emit_nano_int16_iq3s(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq3s(self)
    }
    pub fn emit_nano_int16_iq3xxs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq3xxs(self)
    }
    pub fn emit_nano_int16_q5k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q5k(self)
    }
    pub fn emit_nano_int16_q5k_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q5k_up(self)
    }
    pub fn emit_nano_int16_q4k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q4k(self)
    }
    pub fn emit_nano_int16_q4k_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_q4k_up(self)
    }
    pub fn emit_nano_int16_iq4xs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq4xs(self)
    }
    pub fn emit_nano_int16_iq4xs_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq4xs_up(self)
    }
    pub fn emit_nano_int16_iq2s(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq2s(self)
    }
    pub fn emit_nano_int16_iq2xs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq2xs(self)
    }
    pub fn emit_nano_int16_iq2xs_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq2xs_up(self)
    }
    pub fn emit_nano_int16_iq2xxs(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq2xxs(self)
    }
    pub fn emit_nano_int16_iq2xxs_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq2xxs_up(self)
    }
    pub fn emit_nano_int16_iq1s(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_int16_iq1s(self)
    }
    pub fn emit_nano_rows_visit(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_rows_visit(self)
    }
    pub fn emit_nano_rows_combine(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_rows_combine(self)
    }
    pub fn emit_nano_rows_join(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_rows_join(self)
    }
    pub fn emit_nano_rows_mix(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_rows_mix(self)
    }
    pub fn emit_nano_rows_fold(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_rows_fold(self)
    }
    pub fn emit_nano_pick_peaks(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_pick_peaks(self)
    }
    pub fn emit_nano_pick_greedy(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_pick_greedy(self)
    }
    pub fn emit_nano_sample_peak(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sample_peak(self)
    }
    pub fn emit_nano_sample_mass(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sample_mass(self)
    }
    pub fn emit_nano_sample_draw(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sample_draw(self)
    }
    pub fn emit_nano_sample_send(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sample_send(self)
    }
    pub fn emit_nano_step_route(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_route(self)
    }
    pub fn emit_nano_step_rates(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_rates(self)
    }
    pub fn emit_nano_step_store(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_store(self)
    }
    pub fn emit_nano_lone_visit(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_lone_visit(self)
    }
    pub fn emit_nano_lone_combine(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_lone_combine(self)
    }
    pub fn emit_nano_step_visit(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_visit(self)
    }
    pub fn emit_nano_step_combine(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_combine(self)
    }
    pub fn emit_nano_step_mix(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_mix(self)
    }
    pub fn emit_nano_step_delta(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_delta(self)
    }
    pub fn emit_nano_step_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_norm(self)
    }
    pub fn emit_nano_step_order(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_order(self)
    }
    pub fn emit_nano_step_gather(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_gather(self)
    }
    pub fn emit_nano_step_embed_q8(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_embed_q8(self)
    }
    pub fn emit_nano_step_embed_q4k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_embed_q4k(self)
    }
    pub fn emit_nano_step_embed_q5k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_embed_q5k(self)
    }
    pub fn emit_nano_step_embed_q6k(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_embed_q6k(self)
    }
    pub fn emit_nano_step_embed_bf16(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_step_embed_bf16(self)
    }
    pub fn emit_nano_sparse_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_norm(self)
    }
    pub fn emit_nano_sparse_turn(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_turn(self)
    }
    pub fn emit_nano_sparse_scores(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_scores(self)
    }
    pub fn emit_nano_bf16_grouped(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_bf16_grouped(self)
    }
    pub fn emit_nano_bf16_grouped_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_bf16_grouped_up(self)
    }
    pub fn emit_nano_bf16_expert(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_bf16_expert(self)
    }
    pub fn emit_nano_bf16_expert_up(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_bf16_expert_up(self)
    }
    pub fn emit_nano_bf16_product(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_bf16_product(self)
    }
    pub fn emit_nano_sparse_seek(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_seek(self)
    }
    pub fn emit_nano_sparse_match(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_match(self)
    }
    pub fn emit_nano_sparse_weigh(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_weigh(self)
    }
    pub fn emit_nano_sparse_gather(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_gather(self)
    }
    pub fn emit_nano_sparse_select(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_select(self)
    }
    pub fn emit_nano_sparse_dots(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_dots(self)
    }
    pub fn emit_nano_sparse_shares(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_shares(self)
    }
    pub fn emit_nano_sparse_join(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_join(self)
    }
    pub fn emit_nano_head_join(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_head_join(self)
    }
    pub fn emit_nano_head_kept(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_head_kept(self)
    }
    pub fn emit_nano_unsure_mix(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_unsure_mix(self)
    }
    pub fn emit_nano_unsure_delta(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_unsure_delta(self)
    }
    pub fn emit_nano_coarse_codes(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_coarse_codes(self)
    }
    pub fn emit_nano_coarse_ranks(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_coarse_ranks(self)
    }
    pub fn emit_nano_coarse_list(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_coarse_list(self)
    }
    pub fn emit_nano_coarse_rows(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_coarse_rows(self)
    }
    pub fn emit_nano_coarse_pick(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_coarse_pick(self)
    }
    pub fn emit_nano_sparse_sums(self) -> Result<NativeModule, EmitterError> {
        object::build_nano_sparse_sums(self)
    }

    pub fn emit_delta_rule(self) -> Result<NativeModule, EmitterError> {
        object::build_delta_rule(self)
    }
    pub fn emit_delta_rule_sigmoid(self) -> Result<NativeModule, EmitterError> {
        object::build_delta_rule_sigmoid(self)
    }

    pub fn emit_attention_wide(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_wide(self)
    }
    pub fn emit_attention_wide_indexed(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_wide_indexed(self)
    }
    pub fn emit_attention_wide_indexed_kv1(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_wide_indexed_kv1(self)
    }

    pub fn emit_attention_wide_int4_keys_fp8_values(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_wide_int4_keys_fp8_values(self)
    }

    pub fn emit_attention_wide_tiled(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_wide_tiled(self)
    }

    pub fn emit_attention_flash_wide(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide(self)
    }

    pub fn emit_attention_flash_wide_int4_keys_fp8_values(
        self,
    ) -> Result<NativeModule, EmitterError> {
        object::build_attention_flash_wide_int4_keys_fp8_values(self)
    }

    pub fn emit_q4_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_t16(self)
    }

    /// The Q4_0 matrix product at a sixteen-token tile (Gemma 4).
    pub fn emit_q40_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_0_gemm_f16_t16(self)
    }

    /// The Q4_0 matrix product of a one-row pass, over token zero of the sixteen-token tile (Gemma 4).
    pub fn emit_q40_gemm_f16_t1c(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_0_gemm_f16_t1c(self)
    }

    /// The Q4_K product of a lone decode row over its flat half row (plan role 23).
    pub fn emit_q4_lone_row(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_lone_row(self)
    }

    /// The Q4_K product of a lone decode row over token zero of the half tile (plan role 23).
    pub fn emit_q4_lone_row_c(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_lone_row_c(self)
    }

    pub fn emit_q5_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_q5_gemm_f16_t16(self)
    }

    pub fn emit_q4_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_t32(self)
    }

    /// The Q4_0 matrix product at a thirty-two-token tile (Gemma 4).
    pub fn emit_q40_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_0_gemm_f16_t32(self)
    }

    pub fn emit_q5_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_q5_gemm_f16_t32(self)
    }

    pub fn emit_q8_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_q8_gemm_f16_t16(self)
    }

    pub fn emit_q8_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_q8_gemm_f16_t32(self)
    }

    pub fn emit_q6_gemm_f16_t16(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_f16_t16(self)
    }

    pub fn emit_q6_gemm_f16_t32(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_f16_t32(self)
    }

    pub fn emit_q4_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_t1(self)
    }
    pub fn emit_q4_gemm_f16_t1c(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_f16_t1c(self)
    }

    pub fn emit_q5_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_q5_gemm_f16_t1(self)
    }

    pub fn emit_q6_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_f16_t1(self)
    }
    pub fn emit_q6_gemm_f16_t1c(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_f16_t1c(self)
    }

    pub fn emit_q8_gemm_f16_t1(self) -> Result<NativeModule, EmitterError> {
        object::build_q8_gemm_f16_t1(self)
    }

    pub fn emit_q8_gemm_f16_t1_ahead(self) -> Result<NativeModule, EmitterError> {
        object::build_q8_gemm_f16_t1_ahead(self)
    }

    /// The lossy W4A8 mode's delta rule on the matrix unit (TF-P02-095 S17).
    pub fn emit_delta_wmma(self) -> Result<NativeModule, EmitterError> {
        object::build_delta_wmma(self)
    }
    pub fn emit_delta_split(self) -> Result<NativeModule, EmitterError> {
        object::build_delta_split(self)
    }

    pub fn emit_delta_chunked(self) -> Result<NativeModule, EmitterError> {
        object::build_delta_chunked(self)
    }

    pub fn emit_prefill_quantize(self) -> Result<NativeModule, EmitterError> {
        object::build_prefill_quantize(self)
    }

    pub fn emit_q6_gemm_wmma(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemm_wmma(self)
    }

    pub fn emit_q4_gemm_wmma(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemm_wmma(self)
    }

    /// The FP16 WMMA issue-rate probe (TF-P02-095 S4).
    pub fn emit_wmma_rate_f16(self) -> Result<NativeModule, EmitterError> {
        object::build_wmma_rate_f16(self)
    }

    /// The FP8 e4m3 WMMA issue-rate probe (TF-P02-095 S4).
    pub fn emit_wmma_rate_fp8(self) -> Result<NativeModule, EmitterError> {
        object::build_wmma_rate_fp8(self)
    }

    pub fn emit_wmma_throughput(self) -> Result<NativeModule, EmitterError> {
        object::build_wmma_throughput(self)
    }

    pub fn emit_wmma_probe(self) -> Result<NativeModule, EmitterError> {
        object::build_wmma_probe(self)
    }

    pub fn emit_gated_silu_q8(self) -> Result<NativeModule, EmitterError> {
        object::build_gated_silu_q8(self, GatedSiluKernelIr::V1)
    }

    pub fn emit_q4_gemv(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemv(self, Q4GemvKernelIr::V1)
    }

    pub fn emit_q4_gemv_wave32(self) -> Result<NativeModule, EmitterError> {
        object::build_q4_gemv_wave32(self, Q4GemvKernelIr::V1)
    }

    pub fn emit_q6_gemv(self) -> Result<NativeModule, EmitterError> {
        object::build_q6_gemv(self, Q6GemvKernelIr::V1)
    }

    pub fn emit_q8_quantize(self) -> Result<NativeModule, EmitterError> {
        object::build_q8_quantize(self, Q8QuantizeKernelIr::V1)
    }

    pub fn emit_f32_argmax(self) -> Result<NativeModule, EmitterError> {
        object::build_f32_argmax(self, F32ArgmaxKernelIr::V1)
    }

    /// **The greedy pick** (ADR-0063): [`Self::emit_f32_argmax`]'s selection word, and beside it a
    /// sixteen-byte `GreedyPickRepr` record of the row at the fourth argument.
    pub fn emit_f32_argmax_pick(self) -> Result<NativeModule, EmitterError> {
        object::build_argmax_pick(self, ArgmaxPickKernelIr::V1)
    }

    /// **The sampled pick** (ABI 45 group 42): `SampledPickRepr::of_row` of a row on the card, its
    /// token into the selection word and a sixteen-byte `SampledPickRepr` record.
    pub fn emit_f32_sampled_pick(self) -> Result<NativeModule, EmitterError> {
        object::build_sampled_pick(self, SampledPickKernelIr::V1)
    }

    /// **The speculative pick** (ABI 46 group 42): `SpeculativePickRepr::of_row` of a row judging
    /// one drafted token on the card, its token into the selection word and a sixteen-byte
    /// `SpeculativePickRepr` record.
    pub fn emit_f32_speculative_pick(self) -> Result<NativeModule, EmitterError> {
        object::build_speculative_pick(self, SpeculativePickKernelIr::V1)
    }

    /// **The stream engine: the BF16 matrix product over f32 rows, one wave an output row over tiles of four tokens** (ADR-0068, TF-P02-138 F3b).
    pub fn emit_stream_product_bf16(self) -> Result<NativeModule, EmitterError> {
        object::build_stream(self, StreamKernelIr::PRODUCT_BF16)
    }

    /// **The stream engine: the grouped root-mean-square norm, one workgroup a row and group** (ADR-0068, TF-P02-138 F3b).
    pub fn emit_stream_norm(self) -> Result<NativeModule, EmitterError> {
        object::build_stream(self, StreamKernelIr::NORM)
    }

    /// **The stream engine: the elementwise family (SiLU, the gated-residual read's mean and write, the exchange's write, the sigmoid gate, the broadcast, the rotary, the cache append, the addition)** (ADR-0068, TF-P02-138 F3b).
    pub fn emit_stream_ops(self) -> Result<NativeModule, EmitterError> {
        object::build_stream(self, StreamKernelIr::OPS)
    }

    /// **The stream engine: the n-gram layer's gate, one workgroup a row** (ADR-0068, TF-P02-138 F3b).
    pub fn emit_stream_ple_gate(self) -> Result<NativeModule, EmitterError> {
        object::build_stream(self, StreamKernelIr::PLE_GATE)
    }

    /// **The stream engine: the n-gram layer's dilated convolution and its addition into the stream, a thread a channel** (ADR-0068, TF-P02-138 F3b).
    pub fn emit_stream_ple_conv(self) -> Result<NativeModule, EmitterError> {
        object::build_stream(self, StreamKernelIr::PLE_CONV)
    }

    /// **The stream engine: the dense causal attention over a seat's half-precision cache, one workgroup a row and query head** (ADR-0068, TF-P02-138 F3b).
    pub fn emit_stream_attention(self) -> Result<NativeModule, EmitterError> {
        object::build_stream(self, StreamKernelIr::ATTENTION)
    }

    /// **W4A8: `Q8B32` of rows** (ADR-0050 amendment of 2026-11-12 §4), one lane a block.
    pub fn emit_w4a8_quantize(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::QUANTIZE)
    }

    /// **W4A8: an expert's gate-and-up product, the gated SiLU and `Q8B32(a)`** (§7.1-§7.3) over
    /// an expert table.
    pub fn emit_w4a8_gate_up(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::GATE_UP)
    }

    /// **W4A8: an expert's down product** (§7.4), and the plain product of any plane.
    pub fn emit_w4a8_down(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::DOWN)
    }

    /// **W4A8: the combine of a row's experts and its shared expert** (§8.1-§8.2).
    pub fn emit_w4a8_combine(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::COMBINE)
    }

    /// **W4A8: the SiLU of an array** (§6), the gate-and-up program's SiLU text for its census.
    pub fn emit_w4a8_silu(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::SILU)
    }

    /// **W4A8: the gate-and-up product on the matrix unit** (prefill shapes; the vector program's
    /// bits).
    pub fn emit_w4a8_gate_up_wmma(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::GATE_UP_WMMA)
    }

    /// **W4A8: the down product on the matrix unit** (prefill shapes; the vector program's bits).
    pub fn emit_w4a8_down_wmma(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::DOWN_WMMA)
    }

    /// **W4A8: the matrix-unit products' operand layout**: each pair's `Q8B32(x)` gathered into
    /// tiles of 64 pairs.
    pub fn emit_w4a8_tile_x(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::TILE_X)
    }

    /// **W4A8: the gate-and-up product on the matrix unit, one token tile a pass** (decode shapes;
    /// the vector program's bits).
    pub fn emit_w4a8_gate_up_wmma16(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::GATE_UP_WMMA16)
    }

    /// **W4A8: the down product on the matrix unit, one token tile a pass** (decode shapes).
    pub fn emit_w4a8_down_wmma16(self) -> Result<NativeModule, EmitterError> {
        object::build_w4a8(self, W4a8KernelIr::DOWN_WMMA16)
    }

    /// The nucleus sampler a decode step ends with, as one program the caller dispatches once per
    /// pass. See `backends/amd/src/kernels/sampling.rs` for the reference it answers.
    pub fn emit_nucleus_sampling(self) -> Result<NativeModule, EmitterError> {
        object::build_nucleus_sampling(self)
    }

    pub fn emit_kv_append(self) -> Result<NativeModule, EmitterError> {
        object::build_kv_append(self, KvAppendKernelIr::V1)
    }

    pub fn emit_attention_decode(self) -> Result<NativeModule, EmitterError> {
        object::build_attention_decode(self, AttentionDecodeKernelIr::V1)
    }
}

fn q4_gemm_wmma_program() -> [Instruction; 1] {
    [Instruction::Q4GemmWmmaProgram]
}

fn q6_gemm_wmma_program() -> [Instruction; 1] {
    [Instruction::Q6GemmWmmaProgram]
}

fn rms_batched_program() -> [Instruction; 1] {
    [Instruction::RmsBatchedProgram]
}

fn wmma_probe_f16_program() -> [Instruction; 1] {
    [Instruction::WmmaProbeF16Program]
}

fn q4_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16Program]
}

fn q4_gemm_f16_t48_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16T48Program]
}

fn q4_0_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Q40GemmF16Program]
}

fn q4_0_gemm_f16_t48_program() -> [Instruction; 1] {
    [Instruction::Q40GemmF16T48Program]
}

fn q4_0_gemm_f16_t128_program() -> [Instruction; 1] {
    [Instruction::Q40GemmF16T128Program]
}

fn q5_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Q5GemmF16Program]
}

fn q5_gemm_f16_t48_program() -> [Instruction; 1] {
    [Instruction::Q5GemmF16T48Program]
}

fn q6_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Q6GemmF16Program]
}

fn q6_gemm_f16_t48_program() -> [Instruction; 1] {
    [Instruction::Q6GemmF16T48Program]
}

fn prefill_half_program() -> [Instruction; 1] {
    [Instruction::PrefillHalfProgram]
}

fn rotary_batched_program() -> [Instruction; 1] {
    [Instruction::RotaryBatchedProgram]
}

fn kv_append_batched_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatchedProgram]
}

fn attention_prefill_program() -> [Instruction; 1] {
    [Instruction::AttentionPrefillProgram]
}

fn fp4_probe_program() -> [Instruction; 1] {
    [Instruction::Fp4ProbeProgram]
}

fn int4_dot_probe_program() -> [Instruction; 1] {
    [Instruction::Int4DotProbeProgram]
}

fn kv_pack_int4_program() -> [Instruction; 1] {
    [Instruction::KvPackInt4Program]
}

fn kv_pack_nvfp4_program() -> [Instruction; 1] {
    [Instruction::KvPackNvfp4Program]
}

fn fp8_probe_program() -> [Instruction; 1] {
    [Instruction::Fp8ProbeProgram]
}

fn tr_probe_program() -> [Instruction; 1] {
    [Instruction::TrProbeProgram]
}

fn attention_flash_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashProgram]
}

fn nvfp4_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Nvfp4GemmF16Program]
}

fn nvfp4_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::Nvfp4GemmF16T1Program]
}

fn nvfp4_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Nvfp4GemmF16T16Program]
}

fn nvfp4_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Nvfp4GemmF16T32Program]
}

fn mxfp4_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16Program]
}

fn mxfp4_gemm_f16_t48_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T48Program]
}

fn mxfp4_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T1Program]
}

fn mxfp4_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T16Program]
}

fn bf16_rerank_program() -> [Instruction; 1] {
    [Instruction::Bf16RerankProgram]
}

fn q6_rerank_program() -> [Instruction; 1] {
    [Instruction::Q6RerankProgram]
}

fn mxfp4_gemm_f16_t16_glu_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T16GluProgram]
}

fn mxfp4_gemm_f16_t64_glu_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T64GluProgram]
}

fn mxfp4_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T32Program]
}

fn mxfp4_gemm_f16_t256_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T256Program]
}

fn mxfp4_gemm_f16_t64_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T64Program]
}

fn mxfp4_gemm_f16_t256_glu_program() -> [Instruction; 1] {
    [Instruction::Mxfp4GemmF16T256GluProgram]
}

fn mx_quantize_half_program() -> [Instruction; 1] {
    [Instruction::MxQuantizeHalfProgram]
}

fn fp8_quantize_half_program() -> [Instruction; 1] {
    [Instruction::Fp8QuantizeHalfProgram]
}

fn silu_half_flat_fp8_program() -> [Instruction; 1] {
    [Instruction::SiluHalfFlatFp8Program]
}

fn bf16_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Bf16GemmF16Program]
}

fn f16_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::F16GemmF16Program]
}

fn bf16_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::Bf16GemmF16T1Program]
}

fn bf16_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Bf16GemmF16T16Program]
}

fn f16_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::F16GemmF16T16Program]
}

fn f16_gemm_f16_t128_program() -> [Instruction; 1] {
    [Instruction::F16GemmF16T128Program]
}

fn bf16_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Bf16GemmF16T32Program]
}

fn f16_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::F16GemmF16T32Program]
}

fn embed_gather_bf16_program() -> [Instruction; 1] {
    [Instruction::EmbedGatherBf16Program]
}

fn mxfp4_fp8_cost_probe_program() -> [Instruction; 1] {
    [Instruction::Mxfp4Fp8CostProbeProgram]
}

fn embed_gather_q4_program() -> [Instruction; 1] {
    [Instruction::EmbedGatherQ4Program]
}

fn embed_gather_q5_program() -> [Instruction; 1] {
    [Instruction::EmbedGatherQ5Program]
}

fn embed_gather_q6_program() -> [Instruction; 1] {
    [Instruction::EmbedGatherQ6Program]
}

fn mlx_affine_q2_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ2GemmF16Program]
}

fn mlx_affine_q2_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ2GemmF16T32Program]
}

fn mlx_affine_q2_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ2GemmF16T16Program]
}

fn mlx_affine_q2_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ2GemmF16T1Program]
}

fn mlx_affine_q3_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ3GemmF16Program]
}

fn mlx_affine_q3_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ3GemmF16T32Program]
}

fn mlx_affine_q3_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ3GemmF16T16Program]
}

fn mlx_affine_q3_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ3GemmF16T1Program]
}

fn mlx_affine_q4_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ4GemmF16Program]
}

fn mlx_affine_q4_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ4GemmF16T32Program]
}

fn mlx_affine_q4_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ4GemmF16T16Program]
}

fn q4k_step_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Q4kStepGemmF16Program]
}

fn q4k_step_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Q4kStepGemmF16T32Program]
}

fn q4k_step_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Q4kStepGemmF16T16Program]
}

fn q4k_int8_quantize_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8QuantizeProgram]
}

fn q4k_int8_d16_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8D16Program]
}
fn q4k_int8_compact_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8CompactProgram]
}

fn q4k_int8_t32_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8T32Program]
}
fn q4k_int8_c32_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8C32Program]
}

fn q4k_int8_t64_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8T64Program]
}
fn q4k_int8_c64_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8C64Program]
}

fn q4k_int8_t128_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8T128Program]
}
fn q4k_int8_c128_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8C128Program]
}

fn mlx_affine_q4_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ4GemmF16T1Program]
}

fn mlx_affine_q4_gemm_f16_t1c_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ4GemmF16T1cProgram]
}

fn mlx_affine_q5_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ5GemmF16Program]
}

fn mlx_affine_q5_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ5GemmF16T32Program]
}

fn mlx_affine_q5_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ5GemmF16T16Program]
}

fn mlx_affine_q5_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ5GemmF16T1Program]
}

fn mlx_affine_q6_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ6GemmF16Program]
}

fn mlx_affine_q6_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ6GemmF16T32Program]
}

fn mlx_affine_q6_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ6GemmF16T16Program]
}

fn mlx_affine_q6_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ6GemmF16T1Program]
}

fn mlx_affine_q8_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ8GemmF16Program]
}

fn mlx_affine_q8_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ8GemmF16T32Program]
}

fn mlx_affine_q8_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ8GemmF16T16Program]
}

fn mlx_affine_q8_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ8GemmF16T1Program]
}

fn mlx_affine_q8_gemm_f16_t1c_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ8GemmF16T1cProgram]
}

fn mlx_affine_gather_program() -> [Instruction; 1] {
    [Instruction::MlxAffineGatherProgram]
}

fn attention_flash_h128_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH128Program]
}

fn attention_flash_h128x32_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH128x32Program]
}

fn attention_flash_mha128_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashMha128Program]
}

fn kv_append_batched_2048_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatched2048Program]
}

fn attention_decode_mha128_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeMha128Program]
}

fn attention_decode_rows_mha128_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsMha128Program]
}

fn attention_flash_h128x32_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH128x32H16Program]
}

fn attention_flash_h128x32_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH128x32H8Program]
}

fn attention_flash_mha128_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashMha128H4Program]
}

fn attention_flash_mha128_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashMha128H8Program]
}

fn attention_decode_mha128_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeMha128H4Program]
}

fn attention_decode_mha128_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeMha128H8Program]
}

fn attention_decode_rows_mha128_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsMha128H4Program]
}

fn attention_decode_rows_mha128_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsMha128H8Program]
}

fn copy_columns_program() -> [Instruction; 1] {
    [Instruction::CopyColumnsProgram]
}

fn exchange_flags_program() -> [Instruction; 1] {
    [Instruction::ExchangeFlagsProgram]
}

fn sync_probe_program() -> [Instruction; 1] {
    [Instruction::SyncProbeProgram]
}

fn vox_ops_program() -> [Instruction; 1] {
    [Instruction::VoxOpsProgram]
}

fn attention_flash_vox_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashVoxSeatsProgram]
}

fn attention_flash_vox_bidirectional_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashVoxBidirectionalSeatsProgram]
}

fn phase_exchange_flags_program() -> [Instruction; 1] {
    [Instruction::PhaseExchangeFlagsProgram]
}

fn phases_program() -> [Instruction; 1] {
    [Instruction::PhasesProgram]
}

fn phase_q8_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::PhaseQ8GemmF16T1Program]
}

fn phase_stream_norm_program() -> [Instruction; 1] {
    [Instruction::PhaseStreamNormProgram]
}

fn phase_bf16_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::PhaseBf16GemmF16T1Program]
}

fn phase_conv_causal_program() -> [Instruction; 1] {
    [Instruction::PhaseConvCausalProgram]
}

fn phase_prefetch_lines_program() -> [Instruction; 1] {
    [Instruction::PhasePrefetchLinesProgram]
}

fn phase_elementwise_program() -> [Instruction; 1] {
    [Instruction::PhaseElementwiseProgram]
}

fn prefetch_lines_program() -> [Instruction; 1] {
    [Instruction::PrefetchLinesProgram]
}

fn phase_moe_route_partials_e256_program() -> [Instruction; 1] {
    [Instruction::PhaseMoeRoutePartialsE256Program]
}

fn phase_moe_route_e256_shared_program() -> [Instruction; 1] {
    [Instruction::PhaseMoeRouteE256SharedProgram]
}

fn phase_q4_gemm_f16_experts_glu_t1_program() -> [Instruction; 1] {
    [Instruction::PhaseQ4GemmF16ExpertsGluT1Program]
}

fn phase_q4_gemm_f16_experts_t1_program() -> [Instruction; 1] {
    [Instruction::PhaseQ4GemmF16ExpertsT1Program]
}

fn moe_route_program() -> [Instruction; 1] {
    [Instruction::MoeRouteProgram]
}
fn moe_route_e256_shared_program() -> [Instruction; 1] {
    [Instruction::MoeRouteE256SharedProgram]
}
fn moe_route_partials_e256_program() -> [Instruction; 1] {
    [Instruction::MoeRoutePartialsE256Program]
}
fn moe_route_partials_e256_rows_program() -> [Instruction; 1] {
    [Instruction::MoeRoutePartialsE256RowsProgram]
}

fn moe_group_program() -> [Instruction; 1] {
    [Instruction::MoeGroupProgram]
}
fn moe_group_e256_program() -> [Instruction; 1] {
    [Instruction::MoeGroupE256Program]
}
fn qsa_index_select_program() -> [Instruction; 1] {
    [Instruction::QsaIndexSelectProgram]
}
fn qsa_index_scores_program() -> [Instruction; 1] {
    [Instruction::QsaIndexScoresProgram]
}
fn qsa_index_prep_program() -> [Instruction; 1] {
    [Instruction::QsaIndexPrepProgram]
}

fn moe_gather_half_program() -> [Instruction; 1] {
    [Instruction::MoeGatherHalfProgram]
}

fn q4_gemm_f16_experts_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16ExpertsProgram]
}
fn q4_gemm_f16_experts_t1_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16ExpertsT1Program]
}
fn q4_gemm_f16_experts_glu_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16ExpertsGluProgram]
}

fn q4_gemm_f16_experts_glu_t1_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16ExpertsGluT1Program]
}

fn q6_gemm_f16_experts_program() -> [Instruction; 1] {
    [Instruction::Q6GemmF16ExpertsProgram]
}

fn moe_combine_program() -> [Instruction; 1] {
    [Instruction::MoeCombineProgram]
}

fn attention_flash_fp8_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8Program]
}

fn attention_flash_fp8_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8H12Program]
}
fn attention_flash_fp8_h6_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8H6Program]
}

fn attention_flash_fp8_cache_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8CacheProgram]
}

fn attention_flash_fp8_cache_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8CacheH12Program]
}
fn attention_flash_fp8_cache_h6_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8CacheH6Program]
}

fn attention_flash_wide_q8_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideQ8Program]
}
fn attention_flash_wide_q4_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideQ4Program]
}
fn attention_flash_wide_q16_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideQ16Program]
}
fn attention_flash_wide_q16_kv2_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideQ16Kv2Program]
}
fn attention_flash_wide_q8_kv1_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideQ8Kv1Program]
}
fn attention_head_rows_q16_kv2_program() -> [Instruction; 1] {
    [Instruction::AttentionHeadRowsQ16Kv2Program]
}
fn attention_head_rows_q8_kv1_program() -> [Instruction; 1] {
    [Instruction::AttentionHeadRowsQ8Kv1Program]
}
fn attention_flash_wide_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideH12Program]
}
fn attention_flash_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH4Program]
}
fn attention_flash_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH8Program]
}
fn attention_flash_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH12Program]
}
fn attention_flash_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH16Program]
}
fn attention_decode_fused_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedH4Program]
}
fn attention_decode_fused_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedH8Program]
}
fn attention_decode_fused_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedH12Program]
}
fn attention_decode_fused_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedH16Program]
}
fn attention_decode_rows_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsH4Program]
}
fn attention_decode_rows_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsH8Program]
}
fn attention_decode_rows_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsH12Program]
}
fn attention_decode_rows_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsH16Program]
}
fn kv_append_batched_128_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatched128Program]
}
fn kv_append_batched_384_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatched384Program]
}
fn rotary_batched_heads_program() -> [Instruction; 1] {
    [Instruction::RotaryBatchedHeadsProgram]
}
fn attention_flash_wide_h6_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideH6Program]
}

fn attention_wide_grid_program() -> [Instruction; 1] {
    [Instruction::AttentionWideGridProgram]
}

fn attention_flash_wide_grid_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideGridProgram]
}

fn attention_flash_wide_grid_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideGridH12Program]
}

fn attention_flash_wide_grid_h6_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideGridH6Program]
}

fn attention_grid_merge_program() -> [Instruction; 1] {
    [Instruction::AttentionGridMergeProgram]
}

fn mx_activation_fp8_maximum_program() -> [Instruction; 1] {
    [Instruction::MxActivationFp8MaximumProgram]
}

fn stamp_program() -> [Instruction; 1] {
    [Instruction::StampProgram]
}

fn prefill_half_mx_program() -> [Instruction; 1] {
    [Instruction::PrefillHalfMxProgram]
}

fn silu_half_mx_program() -> [Instruction; 1] {
    [Instruction::SiluHalfMxProgram]
}

fn mx_activation_fp8_program() -> [Instruction; 1] {
    [Instruction::MxActivationFp8Program]
}

fn rms_fp8_program() -> [Instruction; 1] {
    [Instruction::RmsFp8Program]
}

fn half_fp8_program() -> [Instruction; 1] {
    [Instruction::HalfFp8Program]
}

fn mxfp4_w4a8_t256_program() -> [Instruction; 1] {
    [Instruction::Mxfp4W4a8T256Program]
}

fn q4_0_w4a8_t256_program() -> [Instruction; 1] {
    [Instruction::Q40W4a8T256Program]
}

fn mlx_affine_q4_w4a8_t256_program() -> [Instruction; 1] {
    [Instruction::MlxAffineQ4W4a8T256Program]
}

fn mxfp4_w4a8_r32_t16_program() -> [Instruction; 1] {
    [Instruction::Mxfp4W4a8R32T16Program]
}

fn mxfp4_w4a8_r64_t16_program() -> [Instruction; 1] {
    [Instruction::Mxfp4W4a8R64T16Program]
}

fn mxfp4_w4a8_r64_t64_program() -> [Instruction; 1] {
    [Instruction::Mxfp4W4a8R64T64Program]
}

fn fp8_channel_activation_program() -> [Instruction; 1] {
    [Instruction::Fp8ChannelActivationProgram]
}

fn fp8_channel_maximum_program() -> [Instruction; 1] {
    [Instruction::Fp8ChannelMaximumProgram]
}

fn fp8_channel_t256_program() -> [Instruction; 1] {
    [Instruction::Fp8ChannelT256Program]
}

fn fp8_channel_r32_t16_program() -> [Instruction; 1] {
    [Instruction::Fp8ChannelR32T16Program]
}

fn fp8_channel_r64_t16_program() -> [Instruction; 1] {
    [Instruction::Fp8ChannelR64T16Program]
}

fn fp8_channel_r64_t64_program() -> [Instruction; 1] {
    [Instruction::Fp8ChannelR64T64Program]
}

fn nvfp4_gemm_f16_t256_program() -> [Instruction; 1] {
    [Instruction::Nvfp4GemmF16T256Program]
}

fn attention_fp8_fold_program() -> [Instruction; 1] {
    [Instruction::AttentionFp8FoldProgram]
}

fn attention_fp8_program() -> [Instruction; 1] {
    [Instruction::AttentionFp8Program]
}

fn attention_fp8_shared3_program() -> [Instruction; 1] {
    [Instruction::AttentionFp8Shared3Program]
}

fn attention_fp8_shared4_program() -> [Instruction; 1] {
    [Instruction::AttentionFp8Shared4Program]
}

fn attention_fp8_shared5_program() -> [Instruction; 1] {
    [Instruction::AttentionFp8Shared5Program]
}

fn attention_fp8_shared6_program() -> [Instruction; 1] {
    [Instruction::AttentionFp8Shared6Program]
}

fn kv_append_fp8_h128_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8H128Program]
}
fn kv_append_fp8_h128_keys1_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8H128Keys1Program]
}
fn kv_append_fp8_h128_keys2_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8H128Keys2Program]
}
fn kv_append_fp8_h128_keys3_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8H128Keys3Program]
}
fn kv_append_fp8_h128_keys4_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8H128Keys4Program]
}

fn kv_append_fp8_r1024_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8R1024Program]
}

fn kv_append_fp8_r512_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8R512Program]
}
fn kv_append_fp8_r256_program() -> [Instruction; 1] {
    [Instruction::KvAppendFp8R256Program]
}

fn embed_gather_q8_program() -> [Instruction; 1] {
    [Instruction::EmbedGatherQ8Program]
}

fn embed_gather_program() -> [Instruction; 1] {
    [Instruction::EmbedGatherProgram]
}

fn attention_decode_fused_fp8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedFp8Program]
}
fn attention_decode_fused_fp8_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedFp8H4Program]
}
fn attention_decode_fused_fp8_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedFp8H8Program]
}
fn attention_decode_fused_fp8_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedFp8H12Program]
}
fn attention_decode_fused_fp8_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedFp8H16Program]
}

fn attention_decode_fused_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeFusedProgram]
}

fn attention_decode_rows_fp8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsFp8Program]
}
fn attention_decode_rows_fp8_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsFp8H4Program]
}
fn attention_decode_rows_fp8_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsFp8H8Program]
}
fn attention_decode_rows_fp8_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsFp8H12Program]
}
fn attention_decode_rows_fp8_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsFp8H16Program]
}

fn attention_decode_rows_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeRowsProgram]
}

fn attention_wide_rows_program() -> [Instruction; 1] {
    [Instruction::AttentionWideRowsProgram]
}

fn attention_decode_int4_keys_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeInt4KeysProgram]
}

fn kv_append_batched_int4_keys_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatchedInt4KeysProgram]
}

fn kv_append_batched_int4_keys_fp8_values_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatchedInt4KeysFp8ValuesProgram]
}

fn wmma_probe_iu4_program() -> [Instruction; 1] {
    [Instruction::WmmaProbeIu4Program]
}

fn wmma_probe_fp8_program() -> [Instruction; 1] {
    [Instruction::WmmaProbeFp8Program]
}

fn attention_flash_int4_keys_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashInt4KeysProgram]
}

fn attention_flash_fp8_keys_fp8_values_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8KeysFp8ValuesProgram]
}
fn attention_flash_fp8_keys_fp8_values_h4_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8KeysFp8ValuesH4Program]
}
fn attention_flash_fp8_keys_fp8_values_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8KeysFp8ValuesH8Program]
}
fn attention_flash_fp8_keys_fp8_values_h12_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8KeysFp8ValuesH12Program]
}
fn attention_flash_fp8_keys_fp8_values_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashFp8KeysFp8ValuesH16Program]
}

fn attention_flash_int4_keys_fp8_values_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashInt4KeysFp8ValuesProgram]
}

fn fp8_decode_probe_program() -> [Instruction; 1] {
    [Instruction::Fp8DecodeProbeProgram]
}

fn attention_decode_int4_keys_fp8_values_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeInt4KeysFp8ValuesProgram]
}

fn silu_half_program() -> [Instruction; 1] {
    [Instruction::SiluHalfProgram]
}

fn head_norm_rotary_rows_program() -> [Instruction; 1] {
    [Instruction::HeadNormRotaryRowsProgram]
}

fn head_norm_rotary_program() -> [Instruction; 1] {
    [Instruction::HeadNormRotaryProgram]
}
fn rotary_pairs_table_program() -> [Instruction; 1] {
    [Instruction::RotaryPairsTableProgram]
}

fn row_mean_program() -> [Instruction; 1] {
    [Instruction::RowMeanProgram]
}

fn kv_append_batched_512_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatched512Program]
}
fn kv_append_batched_512_indexed_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatched512IndexedProgram]
}
fn kv_append_batched_256_indexed_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatched256IndexedProgram]
}
fn kv_append_batched_256_program() -> [Instruction; 1] {
    [Instruction::KvAppendBatched256Program]
}

fn attention_flash_h64x32_bidirectional_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashH64x32BidirectionalProgram]
}

fn attention_flash_dflash_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashDflashProgram]
}

fn dflash_conv_program() -> [Instruction; 1] {
    [Instruction::DflashConvProgram]
}

fn attention_flash_dspine_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashDspineSeatsProgram]
}

fn attention_flash_dspine_seats_h16_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashDspineSeatsH16Program]
}

fn attention_flash_gemma4_dflash_sliding_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4DflashSlidingSeatsProgram]
}

fn attention_flash_gemma4_dflash_full_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4DflashFullSeatsProgram]
}

fn attention_flash_gemma4_dflash_rank_sliding_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4DflashRankSlidingSeatsProgram]
}

fn attention_flash_gemma4_dflash_rank_full_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4DflashRankFullSeatsProgram]
}
fn attention_flash_gemma4_dflash12b_sliding_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4Dflash12bSlidingSeatsProgram]
}
fn attention_flash_gemma4_dflash12b_full_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4Dflash12bFullSeatsProgram]
}
fn attention_flash_gemma4_dflash12b_rank_sliding_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4Dflash12bRankSlidingSeatsProgram]
}
fn attention_flash_gemma4_dflash12b_rank_full_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemma4Dflash12bRankFullSeatsProgram]
}
fn attention_flash_muse_dflash_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashMuseDflashSeatsProgram]
}
fn attention_flash_muse_dflash_rank_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashMuseDflashRankSeatsProgram]
}

fn attention_flash_dspine_seats_h8_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashDspineSeatsH8Program]
}

fn attention_flash_qwen4_dflash_sliding_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashQwen4DflashSlidingSeatsProgram]
}

fn attention_flash_qwen4_dflash_rank_sliding_seats_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashQwen4DflashRankSlidingSeatsProgram]
}

fn attention_flash_dspine_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashDspineProgram]
}

fn dspine_row_scale_program() -> [Instruction; 1] {
    [Instruction::DspineRowScaleProgram]
}

fn dspine_message_program() -> [Instruction; 1] {
    [Instruction::DspineMessageProgram]
}

fn dspine_resolve_program() -> [Instruction; 1] {
    [Instruction::DspineResolveProgram]
}

fn dspine_finish_program() -> [Instruction; 1] {
    [Instruction::DspineFinishProgram]
}

fn dspine_rank_sum_program() -> [Instruction; 1] {
    [Instruction::DspineRankSumProgram]
}

fn f32_top16_program() -> [Instruction; 1] {
    [Instruction::F32Top16Program]
}

fn q4_gemv_c2_program() -> [Instruction; 1] {
    [Instruction::Q4GemvC2Program]
}

fn q4_gemv_f16_c2_program() -> [Instruction; 1] {
    [Instruction::Q4GemvF16C2Program]
}

fn q4_gemv_f16_program() -> [Instruction; 1] {
    [Instruction::Q4GemvF16Program]
}

fn q8_gemv_f16_program() -> [Instruction; 1] {
    [Instruction::Q8GemvF16Program]
}

fn half_flat_program() -> [Instruction; 1] {
    [Instruction::HalfFlatProgram]
}

fn silu_half_flat_program() -> [Instruction; 1] {
    [Instruction::SiluHalfFlatProgram]
}

fn sigmoid_gate_half_mx_program() -> [Instruction; 1] {
    [Instruction::SigmoidGateHalfMxProgram]
}

fn head_norm_rotary_fp8_program() -> [Instruction; 1] {
    [Instruction::HeadNormRotaryFp8Program]
}

fn half_flat_mx_program() -> [Instruction; 1] {
    [Instruction::HalfFlatMxProgram]
}

fn silu_half_flat_mx_program() -> [Instruction; 1] {
    [Instruction::SiluHalfFlatMxProgram]
}

fn q8_gemm_f16_program() -> [Instruction; 1] {
    [Instruction::Q8GemmF16Program]
}

fn rms_row_program() -> [Instruction; 1] {
    [Instruction::RmsRowProgram]
}
fn rms_row_sigmoid_program() -> [Instruction; 1] {
    [Instruction::RmsRowSigmoidProgram]
}

fn rms_rows_program() -> [Instruction; 1] {
    [Instruction::RmsRowsProgram]
}
fn rms_rows_sigmoid_program() -> [Instruction; 1] {
    [Instruction::RmsRowsSigmoidProgram]
}

fn rms_row_wide_program() -> [Instruction; 1] {
    [Instruction::RmsRowWideProgram]
}

fn l2_row_program() -> [Instruction; 1] {
    [Instruction::L2RowProgram]
}

fn elementwise_program() -> [Instruction; 1] {
    [Instruction::ElementwiseProgram]
}

fn copy_flat_program() -> [Instruction; 1] {
    [Instruction::CopyFlatProgram]
}

fn chain_ids_program() -> [Instruction; 1] {
    [Instruction::ChainIdsProgram]
}

fn mask_words_program() -> [Instruction; 1] {
    [Instruction::MaskWordsProgram]
}

fn copy_list_program() -> [Instruction; 1] {
    [Instruction::CopyListProgram]
}

fn graph_conv_pointwise_program() -> [Instruction; 1] {
    [Instruction::GraphConvPointwiseProgram]
}

fn graph_conv_depthwise3_program() -> [Instruction; 1] {
    [Instruction::GraphConvDepthwise3Program]
}

fn graph_conv_direct_program() -> [Instruction; 1] {
    [Instruction::GraphConvDirectProgram]
}

fn graph_maxpool_program() -> [Instruction; 1] {
    [Instruction::GraphMaxPoolProgram]
}

fn graph_resize_nearest_program() -> [Instruction; 1] {
    [Instruction::GraphResizeNearestProgram]
}

fn graph_resize_linear_program() -> [Instruction; 1] {
    [Instruction::GraphResizeLinearProgram]
}

fn graph_add_program() -> [Instruction; 1] {
    [Instruction::GraphAddProgram]
}

fn graph_unary_program() -> [Instruction; 1] {
    [Instruction::GraphUnaryProgram]
}

fn graph_copy_strided_program() -> [Instruction; 1] {
    [Instruction::GraphCopyStridedProgram]
}

fn graph_batchnorm_program() -> [Instruction; 1] {
    [Instruction::GraphBatchNormProgram]
}

fn graph_global_average_pool_program() -> [Instruction; 1] {
    [Instruction::GraphGlobalAveragePoolProgram]
}

fn graph_conv_transpose_program() -> [Instruction; 1] {
    [Instruction::GraphConvTransposeProgram]
}

fn graph_softmax_program() -> [Instruction; 1] {
    [Instruction::GraphSoftmaxProgram]
}

fn graph_matmul_program() -> [Instruction; 1] {
    [Instruction::GraphMatMulProgram]
}

fn graph_transcend_program() -> [Instruction; 1] {
    [Instruction::GraphTranscendProgram]
}

fn graph_where_program() -> [Instruction; 1] {
    [Instruction::GraphWhereProgram]
}

fn graph_conv_depthwise_program() -> [Instruction; 1] {
    [Instruction::GraphConvDepthwiseProgram]
}

fn graph_conv_patches_program() -> [Instruction; 1] {
    [Instruction::GraphConvPatchesProgram]
}

fn graph_conv_direct_tile_program() -> [Instruction; 1] {
    [Instruction::GraphConvDirectTileProgram]
}

fn graph_conv_direct_tile_narrow_program() -> [Instruction; 1] {
    [Instruction::GraphConvDirectTileNarrowProgram]
}

fn graph_conv_pointwise_narrow_program() -> [Instruction; 1] {
    [Instruction::GraphConvPointwiseNarrowProgram]
}

fn graph_conv_direct_tile_strided_program() -> [Instruction; 1] {
    [Instruction::GraphConvDirectTileStridedProgram]
}

fn graph_conv_direct_tile_strided_narrow_program() -> [Instruction; 1] {
    [Instruction::GraphConvDirectTileStridedNarrowProgram]
}

fn graph_conv_pointwise_tile_program() -> [Instruction; 1] {
    [Instruction::GraphConvPointwiseTileProgram]
}

fn graph_embedding_program() -> [Instruction; 1] {
    [Instruction::GraphEmbeddingProgram]
}

fn graph_layernorm_program() -> [Instruction; 1] {
    [Instruction::GraphLayerNormProgram]
}

fn graph_chain_program() -> [Instruction; 1] {
    [Instruction::GraphChainProgram]
}

fn graph_row_pick_program() -> [Instruction; 1] {
    [Instruction::GraphRowPickProgram]
}

fn graph_transpose_tile_program() -> [Instruction; 1] {
    [Instruction::GraphTransposeTileProgram]
}

fn whisper_gemm_w4x4_program() -> [Instruction; 1] {
    [Instruction::WhisperGemmW4x4Program]
}

fn whisper_gemm_w4x1_program() -> [Instruction; 1] {
    [Instruction::WhisperGemmW4x1Program]
}

fn whisper_gemm_w1x1s8_program() -> [Instruction; 1] {
    [Instruction::WhisperGemmW1x1s8Program]
}

fn whisper_layer_norm_program() -> [Instruction; 1] {
    [Instruction::WhisperLayerNormProgram]
}

fn whisper_attention_program() -> [Instruction; 1] {
    [Instruction::WhisperAttentionProgram]
}

fn whisper_embed_program() -> [Instruction; 1] {
    [Instruction::WhisperEmbedProgram]
}

fn whisper_kv_store_program() -> [Instruction; 1] {
    [Instruction::WhisperKvStoreProgram]
}

fn whisper_flash_program() -> [Instruction; 1] {
    [Instruction::WhisperFlashProgram]
}

fn whisper_flash_d80_program() -> [Instruction; 1] {
    [Instruction::WhisperFlashD80Program]
}

fn whisper_rotary_table_program() -> [Instruction; 1] {
    [Instruction::WhisperRotaryTableProgram]
}

fn gemma4_norm_program() -> [Instruction; 1] {
    [Instruction::Gemma4NormProgram]
}

fn gemma4_norm_wide_program() -> [Instruction; 1] {
    [Instruction::Gemma4NormWideProgram]
}

fn muse_glimmer_norm_program() -> [Instruction; 1] {
    [Instruction::MuseGlimmerNormProgram]
}

fn muse_glimmer_head_norm_program() -> [Instruction; 1] {
    [Instruction::MuseGlimmerHeadNormProgram]
}

fn muse_glimmer_gate_program() -> [Instruction; 1] {
    [Instruction::MuseGlimmerGateProgram]
}

fn muse_glimmer_attention_sliding_program() -> [Instruction; 1] {
    [Instruction::MuseGlimmerAttentionSlidingProgram]
}

fn muse_glimmer_attention_full_program() -> [Instruction; 1] {
    [Instruction::MuseGlimmerAttentionFullProgram]
}

fn muse_glimmer_attention_rank_sliding_program() -> [Instruction; 1] {
    [Instruction::MuseGlimmerAttentionRankSlidingProgram]
}

fn muse_glimmer_attention_rank_full_program() -> [Instruction; 1] {
    [Instruction::MuseGlimmerAttentionRankFullProgram]
}

fn gemma4_head_norm_program() -> [Instruction; 1] {
    [Instruction::Gemma4HeadNormProgram]
}

fn gemma4_mxfp4_w4a8_rows_program() -> [Instruction; 1] {
    [Instruction::Gemma4Mxfp4W4a8RowsProgram]
}

fn gemma4_gelu_gate_program() -> [Instruction; 1] {
    [Instruction::Gemma4GeluGateProgram]
}

fn gemma4_attention_tiled_sliding_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingProgram]
}

fn gemma4_attention_tiled_full_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullProgram]
}

fn gemma4_attention_tiled_sliding_kv2_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingKv2Program]
}

fn gemma4_attention_tiled_full_kv2_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullKv2Program]
}

fn gemma4_attention_tiled_full_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullDeepProgram]
}

fn gemma4_attention_tiled_full_kv2_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullKv2DeepProgram]
}

fn gemma4_attention_head_rows_full_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsFullDeepProgram]
}

fn gemma4_attention_head_rows_full_kv2_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsFullKv2DeepProgram]
}

fn gemma4_attention_head_rows_spread_full_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsSpreadFullDeepProgram]
}

fn gemma4_attention_head_rows_spread_full_kv2_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsSpreadFullKv2DeepProgram]
}

fn gemma4_attention_head_rows_full_q16_kv1_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsFullQ16Kv1DeepProgram]
}

fn gemma4_attention_tiled_full_q16_kv1_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullQ16Kv1DeepProgram]
}

fn gemma4_attention_head_rows_spread_full_q16_kv1_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsSpreadFullQ16Kv1DeepProgram]
}

fn gemma4_attention_tiled_sliding_q16_kv8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingQ16Kv8Program]
}

fn gemma4_attention_tiled_full_q16_kv1_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullQ16Kv1Program]
}

fn gemma4_attention_grid_sliding_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridSlidingProgram]
}

fn gemma4_attention_grid_full_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridFullProgram]
}

fn gemma4_attention_grid_sliding_q16_kv8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridSlidingQ16Kv8Program]
}

fn gemma4_attention_grid_full_q16_kv1_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridFullQ16Kv1Program]
}

fn gemma4_attention_grid_head_rows_full_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridHeadRowsFullDeepProgram]
}

fn gemma4_attention_grid_tiled_full_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridTiledFullDeepProgram]
}

fn gemma4_attention_grid_head_rows_spread_full_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridHeadRowsSpreadFullDeepProgram]
}

fn gemma4_attention_grid_head_rows_full_q16_kv1_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridHeadRowsFullQ16Kv1DeepProgram]
}

fn gemma4_attention_grid_tiled_full_q16_kv1_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridTiledFullQ16Kv1DeepProgram]
}

fn gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionGridHeadRowsSpreadFullQ16Kv1DeepProgram]
}

fn gemma4_attention_tiled_sliding_q32_kv16_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingQ32Kv16Program]
}

fn gemma4_attention_shared_full_q32_kv4_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionSharedFullQ32Kv4Program]
}

fn gemma4_attention_tiled_sliding_q32_kv16_fp8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingQ32Kv16Fp8Program]
}

fn gemma4_attention_shared_full_q32_kv4_fp8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionSharedFullQ32Kv4Fp8Program]
}

fn gemma4_attention_shared_full_q32_kv4_fp8_products_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionSharedFullQ32Kv4Fp8ProductsProgram]
}

fn gemma4_attention_head_rows_full_q32_kv4_fp8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsFullQ32Kv4Fp8Program]
}

fn gemma4_attention_head_rows_spread_full_q32_kv4_fp8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsSpreadFullQ32Kv4Fp8Program]
}

fn gemma4_attention_head_rows_full_q32_kv4_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsFullQ32Kv4Program]
}

fn gemma4_attention_head_rows_spread_full_q32_kv4_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsSpreadFullQ32Kv4Program]
}

fn gemma4_attention_tiled_sliding_q16_kv8_fp8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingQ16Kv8Fp8Program]
}

fn gemma4_attention_shared_full_q16_kv2_fp8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionSharedFullQ16Kv2Fp8Program]
}

fn gemma4_attention_head_rows_full_q16_kv2_fp8_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionHeadRowsFullQ16Kv2Fp8Program]
}

fn gemma4_attention_shared_full_q16_kv2_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionSharedFullQ16Kv2Program]
}

fn gemma4_attention_tiled_sliding_q8_kv4_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingQ8Kv4Program]
}

fn gemma4_attention_tiled_full_q8_kv1_row1024_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullQ8Kv1Row1024Program]
}

fn gemma4_attention_tiled_sliding_q4_kv1_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledSlidingQ4Kv1Program]
}

fn gemma4_attention_tiled_full_q4_kv1_program() -> [Instruction; 1] {
    [Instruction::Gemma4AttentionTiledFullQ4Kv1Program]
}

fn gemma4_gather_program() -> [Instruction; 1] {
    [Instruction::Gemma4GatherProgram]
}

fn gemma4_scale_add_program() -> [Instruction; 1] {
    [Instruction::Gemma4ScaleAddProgram]
}

fn gemma4_soft_cap_program() -> [Instruction; 1] {
    [Instruction::Gemma4SoftCapProgram]
}

fn gemma4_interleave_program() -> [Instruction; 1] {
    [Instruction::Gemma4InterleaveProgram]
}
fn q4k_int8_repack_program() -> [Instruction; 1] {
    [Instruction::Q4kInt8RepackProgram]
}

fn post_norm_linear_narrow_program() -> [Instruction; 1] {
    [Instruction::PostNormLinearNarrowProgram]
}

fn post_norm_attention_program() -> [Instruction; 1] {
    [Instruction::PostNormAttentionProgram]
}

fn post_norm_layer_norm_program() -> [Instruction; 1] {
    [Instruction::PostNormLayerNormProgram]
}

fn post_norm_linear_scalar_program() -> [Instruction; 1] {
    [Instruction::PostNormLinearScalarProgram]
}

fn vits_conv_program() -> [Instruction; 1] {
    [Instruction::VitsConvProgram]
}

fn vits_conv_transpose_program() -> [Instruction; 1] {
    [Instruction::VitsConvTransposeProgram]
}

fn vits_layer_norm_program() -> [Instruction; 1] {
    [Instruction::VitsLayerNormProgram]
}

fn vits_pointwise_program() -> [Instruction; 1] {
    [Instruction::VitsPointwiseProgram]
}

fn vits_attention_program() -> [Instruction; 1] {
    [Instruction::VitsAttentionProgram]
}

fn vits_spline_program() -> [Instruction; 1] {
    [Instruction::VitsSplineProgram]
}

fn rotary_half_program() -> [Instruction; 1] {
    [Instruction::RotaryHalfProgram]
}

fn rotary_int4_program() -> [Instruction; 1] {
    [Instruction::RotaryInt4Program]
}

fn rotary_partial_program() -> [Instruction; 1] {
    [Instruction::RotaryPartialProgram]
}

fn rotary_imrope_program() -> [Instruction; 1] {
    [Instruction::RotaryImropeProgram]
}

fn conv_causal_program() -> [Instruction; 1] {
    [Instruction::ConvCausalProgram]
}

fn nano_delta_program() -> [Instruction; 1] {
    [Instruction::NanoDeltaProgram]
}
fn nano_grid_product_program() -> [Instruction; 1] {
    [Instruction::NanoGridProductProgram]
}
fn nano_book_product_program() -> [Instruction; 1] {
    [Instruction::NanoBookProductProgram]
}
fn nano_product_program() -> [Instruction; 1] {
    [Instruction::NanoProductProgram]
}
fn nano_tower_norm_program() -> [Instruction; 1] {
    [Instruction::NanoTowerNormProgram]
}
fn nano_tower_norm_rows_program() -> [Instruction; 1] {
    [Instruction::NanoTowerNormRowsProgram]
}
fn nano_tower_turn_program() -> [Instruction; 1] {
    [Instruction::NanoTowerTurnProgram]
}
fn nano_tower_attend_program() -> [Instruction; 1] {
    [Instruction::NanoTowerAttendProgram]
}
fn nano_tower_gate_program() -> [Instruction; 1] {
    [Instruction::NanoTowerGateProgram]
}
fn nano_tower_gelu_program() -> [Instruction; 1] {
    [Instruction::NanoTowerGeluProgram]
}
fn nano_tower_merge_program() -> [Instruction; 1] {
    [Instruction::NanoTowerMergeProgram]
}
fn nano_tower_lines_program() -> [Instruction; 1] {
    [Instruction::NanoTowerLinesProgram]
}
fn nano_tower_probe_program() -> [Instruction; 1] {
    [Instruction::NanoTowerProbeProgram]
}
fn nano_product_tiles_program() -> [Instruction; 1] {
    [Instruction::NanoProductTilesProgram]
}
fn nano_expert_tiles_program() -> [Instruction; 1] {
    [Instruction::NanoExpertTilesProgram]
}
fn nano_wide_tiles_program() -> [Instruction; 1] {
    [Instruction::NanoWideTilesProgram]
}
fn nano_int8_quantize_program() -> [Instruction; 1] {
    [Instruction::NanoInt8QuantizeProgram]
}
fn nano_int8_q8_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q8Program]
}
fn nano_int8_q8_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q8UpProgram]
}
fn nano_int8_mxfp4_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Mxfp4Program]
}
fn nano_int8_mxfp4_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Mxfp4UpProgram]
}
fn nano_int8_q6k_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q6kProgram]
}
fn nano_int8_q6k_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q6kUpProgram]
}
fn nano_int8_iq3s_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq3sProgram]
}
fn nano_int8_iq3xxs_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq3xxsProgram]
}
fn nano_int8_q5k_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q5kProgram]
}
fn nano_int8_q5k_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q5kUpProgram]
}
fn nano_int8_q4k_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q4kProgram]
}
fn nano_int8_q4k_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Q4kUpProgram]
}
fn nano_int8_iq4xs_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq4xsProgram]
}
fn nano_int8_iq4xs_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq4xsUpProgram]
}
fn nano_int8_iq2s_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq2sProgram]
}
fn nano_int8_iq2xs_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq2xsProgram]
}
fn nano_int8_iq2xs_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq2xsUpProgram]
}
fn nano_int8_iq2xxs_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq2xxsProgram]
}
fn nano_int8_iq2xxs_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq2xxsUpProgram]
}
fn nano_int8_iq1s_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Iq1sProgram]
}
fn nano_int16_quantize_program() -> [Instruction; 1] {
    [Instruction::NanoInt16QuantizeProgram]
}
fn nano_int16_q8_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q8Program]
}
fn nano_int16_q8_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q8UpProgram]
}
fn nano_int16_mxfp4_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Mxfp4Program]
}
fn nano_int16_mxfp4_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Mxfp4UpProgram]
}
fn nano_int8_mxfp4_turned_program() -> [Instruction; 1] {
    [Instruction::NanoInt8Mxfp4TurnedProgram]
}
fn nano_int16_mxfp4_live_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Mxfp4LiveProgram]
}
fn nano_int16_mxfp4_picked_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Mxfp4PickedProgram]
}
fn nano_int16_q6k_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q6kProgram]
}
fn nano_int16_q6k_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q6kUpProgram]
}
fn nano_int16_iq3s_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq3sProgram]
}
fn nano_int16_iq3xxs_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq3xxsProgram]
}
fn nano_int16_q5k_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q5kProgram]
}
fn nano_int16_q5k_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q5kUpProgram]
}
fn nano_int16_q4k_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q4kProgram]
}
fn nano_int16_q4k_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Q4kUpProgram]
}
fn nano_int16_iq4xs_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq4xsProgram]
}
fn nano_int16_iq4xs_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq4xsUpProgram]
}
fn nano_int16_iq2s_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq2sProgram]
}
fn nano_int16_iq2xs_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq2xsProgram]
}
fn nano_int16_iq2xs_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq2xsUpProgram]
}
fn nano_int16_iq2xxs_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq2xxsProgram]
}
fn nano_int16_iq2xxs_up_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq2xxsUpProgram]
}
fn nano_int16_iq1s_program() -> [Instruction; 1] {
    [Instruction::NanoInt16Iq1sProgram]
}
fn nano_rows_visit_program() -> [Instruction; 1] {
    [Instruction::NanoRowsVisitProgram]
}
fn nano_rows_combine_program() -> [Instruction; 1] {
    [Instruction::NanoRowsCombineProgram]
}
fn nano_rows_join_program() -> [Instruction; 1] {
    [Instruction::NanoRowsJoinProgram]
}
fn nano_rows_mix_program() -> [Instruction; 1] {
    [Instruction::NanoRowsMixProgram]
}
fn nano_rows_fold_program() -> [Instruction; 1] {
    [Instruction::NanoRowsFoldProgram]
}
fn nano_pick_peaks_program() -> [Instruction; 1] {
    [Instruction::NanoPickPeaksProgram]
}
fn nano_pick_greedy_program() -> [Instruction; 1] {
    [Instruction::NanoPickGreedyProgram]
}
fn nano_sample_peak_program() -> [Instruction; 1] {
    [Instruction::NanoSamplePeakProgram]
}
fn nano_sample_mass_program() -> [Instruction; 1] {
    [Instruction::NanoSampleMassProgram]
}
fn nano_sample_draw_program() -> [Instruction; 1] {
    [Instruction::NanoSampleDrawProgram]
}
fn nano_sample_send_program() -> [Instruction; 1] {
    [Instruction::NanoSampleSendProgram]
}
fn nano_step_route_program() -> [Instruction; 1] {
    [Instruction::NanoStepRouteProgram]
}
fn nano_step_rates_program() -> [Instruction; 1] {
    [Instruction::NanoStepRatesProgram]
}
fn nano_step_store_program() -> [Instruction; 1] {
    [Instruction::NanoStepStoreProgram]
}
fn nano_lone_visit_program() -> [Instruction; 1] {
    [Instruction::NanoLoneVisitProgram]
}
fn nano_lone_combine_program() -> [Instruction; 1] {
    [Instruction::NanoLoneCombineProgram]
}
fn nano_step_visit_program() -> [Instruction; 1] {
    [Instruction::NanoStepVisitProgram]
}
fn nano_step_combine_program() -> [Instruction; 1] {
    [Instruction::NanoStepCombineProgram]
}
fn nano_step_mix_program() -> [Instruction; 1] {
    [Instruction::NanoStepMixProgram]
}
fn nano_step_delta_program() -> [Instruction; 1] {
    [Instruction::NanoStepDeltaProgram]
}
fn nano_step_norm_program() -> [Instruction; 1] {
    [Instruction::NanoStepNormProgram]
}
fn nano_step_order_program() -> [Instruction; 1] {
    [Instruction::NanoStepOrderProgram]
}
fn nano_step_gather_program() -> [Instruction; 1] {
    [Instruction::NanoStepGatherProgram]
}
fn nano_step_embed_q8_program() -> [Instruction; 1] {
    [Instruction::NanoStepEmbedQ8Program]
}
fn nano_step_embed_q4k_program() -> [Instruction; 1] {
    [Instruction::NanoStepEmbedQ4kProgram]
}
fn nano_step_embed_q5k_program() -> [Instruction; 1] {
    [Instruction::NanoStepEmbedQ5kProgram]
}
fn nano_step_embed_q6k_program() -> [Instruction; 1] {
    [Instruction::NanoStepEmbedQ6kProgram]
}
fn nano_step_embed_bf16_program() -> [Instruction; 1] {
    [Instruction::NanoStepEmbedBf16Program]
}
fn nano_sparse_norm_program() -> [Instruction; 1] {
    [Instruction::NanoSparseNormProgram]
}
fn nano_sparse_turn_program() -> [Instruction; 1] {
    [Instruction::NanoSparseTurnProgram]
}
fn nano_sparse_scores_program() -> [Instruction; 1] {
    [Instruction::NanoSparseScoresProgram]
}
fn nano_bf16_grouped_program() -> [Instruction; 1] {
    [Instruction::NanoBf16GroupedProgram]
}
fn nano_bf16_grouped_up_program() -> [Instruction; 1] {
    [Instruction::NanoBf16GroupedUpProgram]
}
fn nano_bf16_expert_program() -> [Instruction; 1] {
    [Instruction::NanoBf16ExpertProgram]
}
fn nano_bf16_expert_up_program() -> [Instruction; 1] {
    [Instruction::NanoBf16ExpertUpProgram]
}
fn nano_bf16_product_program() -> [Instruction; 1] {
    [Instruction::NanoBf16ProductProgram]
}
fn nano_sparse_seek_program() -> [Instruction; 1] {
    [Instruction::NanoSparseSeekProgram]
}
fn nano_sparse_match_program() -> [Instruction; 1] {
    [Instruction::NanoSparseMatchProgram]
}
fn nano_sparse_weigh_program() -> [Instruction; 1] {
    [Instruction::NanoSparseWeighProgram]
}
fn nano_sparse_gather_program() -> [Instruction; 1] {
    [Instruction::NanoSparseGatherProgram]
}
fn nano_sparse_select_program() -> [Instruction; 1] {
    [Instruction::NanoSparseSelectProgram]
}
fn nano_sparse_dots_program() -> [Instruction; 1] {
    [Instruction::NanoSparseDotsProgram]
}
fn nano_sparse_shares_program() -> [Instruction; 1] {
    [Instruction::NanoSparseSharesProgram]
}
fn nano_sparse_join_program() -> [Instruction; 1] {
    [Instruction::NanoSparseJoinProgram]
}
fn nano_head_join_program() -> [Instruction; 1] {
    [Instruction::NanoHeadJoinProgram]
}
fn nano_head_kept_program() -> [Instruction; 1] {
    [Instruction::NanoHeadKeptProgram]
}
fn nano_unsure_mix_program() -> [Instruction; 1] {
    [Instruction::NanoUnsureMixProgram]
}
fn nano_unsure_delta_program() -> [Instruction; 1] {
    [Instruction::NanoUnsureDeltaProgram]
}
fn nano_coarse_codes_program() -> [Instruction; 1] {
    [Instruction::NanoCoarseCodesProgram]
}
fn nano_coarse_ranks_program() -> [Instruction; 1] {
    [Instruction::NanoCoarseRanksProgram]
}
fn nano_coarse_list_program() -> [Instruction; 1] {
    [Instruction::NanoCoarseListProgram]
}
fn nano_coarse_rows_program() -> [Instruction; 1] {
    [Instruction::NanoCoarseRowsProgram]
}
fn nano_coarse_pick_program() -> [Instruction; 1] {
    [Instruction::NanoCoarsePickProgram]
}
fn nano_sparse_sums_program() -> [Instruction; 1] {
    [Instruction::NanoSparseSumsProgram]
}

fn delta_rule_program() -> [Instruction; 1] {
    [Instruction::DeltaRuleProgram]
}
fn delta_rule_sigmoid_program() -> [Instruction; 1] {
    [Instruction::DeltaRuleSigmoidProgram]
}

fn delta_rule_f16_program() -> [Instruction; 1] {
    [Instruction::DeltaRuleF16Program]
}

fn attention_wide_program() -> [Instruction; 1] {
    [Instruction::AttentionWideProgram]
}
fn attention_wide_indexed_program() -> [Instruction; 1] {
    [Instruction::AttentionWideIndexedProgram]
}
fn attention_wide_indexed_kv1_program() -> [Instruction; 1] {
    [Instruction::AttentionWideIndexedKv1Program]
}

fn attention_wide_int4_keys_fp8_values_program() -> [Instruction; 1] {
    [Instruction::AttentionWideInt4KeysFp8ValuesProgram]
}

fn attention_wide_tiled_program() -> [Instruction; 1] {
    [Instruction::AttentionWideTiledProgram]
}

fn attention_flash_wide_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideProgram]
}

fn attention_flash_wide_int4_keys_fp8_values_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashWideInt4KeysFp8ValuesProgram]
}

fn q4_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16T16Program]
}

fn q4_0_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Q40GemmF16T16Program]
}

fn q4_0_gemm_f16_t1c_program() -> [Instruction; 1] {
    [Instruction::Q40GemmF16T1cProgram]
}

fn q4_lone_row_program() -> [Instruction; 1] {
    [Instruction::Q4LoneRowProgram]
}

fn q4_lone_row_c_program() -> [Instruction; 1] {
    [Instruction::Q4LoneRowCProgram]
}

fn q5_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Q5GemmF16T16Program]
}

fn q4_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16T32Program]
}

fn q4_0_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Q40GemmF16T32Program]
}

fn q5_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Q5GemmF16T32Program]
}

fn q8_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Q8GemmF16T16Program]
}

fn q8_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Q8GemmF16T32Program]
}

fn q6_gemm_f16_t16_program() -> [Instruction; 1] {
    [Instruction::Q6GemmF16T16Program]
}

fn q6_gemm_f16_t32_program() -> [Instruction; 1] {
    [Instruction::Q6GemmF16T32Program]
}

fn q4_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16T1Program]
}
fn q4_gemm_f16_t1c_program() -> [Instruction; 1] {
    [Instruction::Q4GemmF16T1cProgram]
}

fn q5_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::Q5GemmF16T1Program]
}

fn q6_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::Q6GemmF16T1Program]
}
fn q6_gemm_f16_t1c_program() -> [Instruction; 1] {
    [Instruction::Q6GemmF16T1cProgram]
}

fn q8_gemm_f16_t1_program() -> [Instruction; 1] {
    [Instruction::Q8GemmF16T1Program]
}

fn q8_gemm_f16_t1_ahead_program() -> [Instruction; 1] {
    [Instruction::Q8GemmF16T1AheadProgram]
}

fn delta_wmma_program() -> [Instruction; 1] {
    [Instruction::DeltaWmmaProgram]
}
fn delta_split_program() -> [Instruction; 1] {
    [Instruction::DeltaSplitProgram]
}

fn delta_chunked_program() -> [Instruction; 1] {
    [Instruction::DeltaChunkedProgram]
}

fn prefill_quantize_program() -> [Instruction; 1] {
    [Instruction::PrefillQuantizeProgram]
}

fn wmma_rate_f16_program() -> [Instruction; 1] {
    [Instruction::WmmaRateF16Program]
}

fn wmma_rate_fp8_program() -> [Instruction; 1] {
    [Instruction::WmmaRateFp8Program]
}

fn wmma_throughput_program() -> [Instruction; 1] {
    [Instruction::WmmaThroughputProgram]
}

fn wmma_probe_program() -> [Instruction; 1] {
    [Instruction::WmmaProbeProgram]
}

fn gated_silu_q8_program() -> [Instruction; 1] {
    [Instruction::GatedSiluQ8Program]
}

fn q4_gemv_program() -> [Instruction; 1] {
    [Instruction::Q4GemvProgram]
}

fn q4_gemv_wave32_program() -> [Instruction; 1] {
    [Instruction::Q4GemvWave32Program]
}

fn q6_gemv_program() -> [Instruction; 1] {
    [Instruction::Q6GemvProgram]
}

fn q8_quantize_program() -> [Instruction; 1] {
    [Instruction::Q8QuantizeProgram]
}

fn f32_argmax_program() -> [Instruction; 1] {
    [Instruction::F32ArgmaxProgram]
}

fn argmax_pick_program() -> [Instruction; 1] {
    [Instruction::ArgmaxPickProgram]
}

fn sampled_pick_program() -> [Instruction; 1] {
    [Instruction::SampledPickProgram]
}

fn speculative_pick_program() -> [Instruction; 1] {
    [Instruction::SpeculativePickProgram]
}

fn stream_product_bf16_program() -> [Instruction; 1] {
    [Instruction::StreamProductBf16Program]
}

fn stream_norm_program() -> [Instruction; 1] {
    [Instruction::StreamNormProgram]
}

fn stream_ops_program() -> [Instruction; 1] {
    [Instruction::StreamOpsProgram]
}

fn stream_ple_gate_program() -> [Instruction; 1] {
    [Instruction::StreamPleGateProgram]
}

fn stream_ple_conv_program() -> [Instruction; 1] {
    [Instruction::StreamPleConvProgram]
}

fn stream_attention_program() -> [Instruction; 1] {
    [Instruction::StreamAttentionProgram]
}

fn w4a8_quantize_program() -> [Instruction; 1] {
    [Instruction::W4a8QuantizeProgram]
}

fn w4a8_gate_up_program() -> [Instruction; 1] {
    [Instruction::W4a8GateUpProgram]
}

fn w4a8_down_program() -> [Instruction; 1] {
    [Instruction::W4a8DownProgram]
}

fn w4a8_combine_program() -> [Instruction; 1] {
    [Instruction::W4a8CombineProgram]
}

fn w4a8_silu_program() -> [Instruction; 1] {
    [Instruction::W4a8SiluProgram]
}

fn w4a8_gate_up_wmma_program() -> [Instruction; 1] {
    [Instruction::W4a8GateUpWmmaProgram]
}

fn w4a8_down_wmma_program() -> [Instruction; 1] {
    [Instruction::W4a8DownWmmaProgram]
}

fn w4a8_tile_x_program() -> [Instruction; 1] {
    [Instruction::W4a8TileXProgram]
}

fn w4a8_gate_up_wmma16_program() -> [Instruction; 1] {
    [Instruction::W4a8GateUpWmma16Program]
}

fn w4a8_down_wmma16_program() -> [Instruction; 1] {
    [Instruction::W4a8DownWmma16Program]
}

fn nucleus_sampling_program() -> [Instruction; 1] {
    [Instruction::NucleusSamplingProgram]
}

fn kv_append_program() -> [Instruction; 1] {
    [Instruction::KvAppendProgram]
}

fn attention_decode_program() -> [Instruction; 1] {
    [Instruction::AttentionDecodeProgram]
}

fn f32_dot_program() -> [Instruction; 13] {
    [
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(4),
                count: 4,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 0,
        },
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(8),
                count: 2,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 16,
        },
        Instruction::GlobalIdX {
            destination: Vgpr(1),
            workgroup_id: Ttmp(9),
            workgroup_shift: 8,
            workitem_id: Vgpr(0),
        },
        Instruction::ElementByteOffset {
            destination: Vgpr(1),
            element_shift: 2,
            source: Vgpr(1),
        },
        Instruction::WaitKernargs,
        Instruction::LoadSystemB32 {
            destination: Vgpr(2),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(6),
                count: 2,
            },
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(3),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(8),
                count: 2,
            },
        },
        Instruction::WaitLoads,
        Instruction::MultiplyF32 {
            destination: Vgpr(2),
            left: Vgpr(2),
            right: Vgpr(3),
        },
        Instruction::MoveImmediateZero {
            destination: Vgpr(3),
        },
        Instruction::AtomicAddSystemF32 {
            byte_offset: Vgpr(3),
            value: Vgpr(2),
            base: RegisterRange {
                base: Sgpr(4),
                count: 2,
            },
        },
        Instruction::WaitStores,
        Instruction::EndProgram,
    ]
}

fn q4_decode_program() -> Vec<Instruction> {
    let mut program = Vec::with_capacity(49);
    program.push(Instruction::LoadKernargs {
        destination: RegisterRange {
            base: Sgpr(4),
            count: 4,
        },
        source: RegisterRange {
            base: Sgpr(0),
            count: 2,
        },
        byte_offset: 0,
    });
    program.push(Instruction::WaitKernargs);
    program.extend(q4::program().into_iter().map(Instruction::Q4Decode));
    program.push(Instruction::EndProgram);
    program
}

fn gated_silu_program() -> [Instruction; 19] {
    [
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(4),
                count: 4,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 0,
        },
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(8),
                count: 4,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 16,
        },
        Instruction::GlobalIdX {
            destination: Vgpr(1),
            workgroup_id: Ttmp(9),
            workgroup_shift: 8,
            workitem_id: Vgpr(0),
        },
        Instruction::ElementByteOffset {
            destination: Vgpr(1),
            element_shift: 2,
            source: Vgpr(1),
        },
        Instruction::WaitKernargs,
        Instruction::LoadSystemB32 {
            destination: Vgpr(2),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(6),
                count: 2,
            },
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(3),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(8),
                count: 2,
            },
        },
        Instruction::WaitLoads,
        Instruction::MoveScalar {
            destination: Vgpr(4),
            source: Sgpr(10),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(4),
            left: Vgpr(2),
            right: Vgpr(4),
        },
        Instruction::Exponential2F32 {
            destination: Vgpr(4),
            source: Vgpr(4),
        },
        Instruction::MoveScalar {
            destination: Vgpr(5),
            source: Sgpr(11),
        },
        Instruction::AddF32 {
            destination: Vgpr(4),
            left: Vgpr(4),
            right: Vgpr(5),
        },
        Instruction::ReciprocalF32 {
            destination: Vgpr(4),
            source: Vgpr(4),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(2),
            left: Vgpr(2),
            right: Vgpr(3),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(2),
            left: Vgpr(2),
            right: Vgpr(4),
        },
        Instruction::StoreSystemB32 {
            byte_offset: Vgpr(1),
            value: Vgpr(2),
            base: RegisterRange {
                base: Sgpr(4),
                count: 2,
            },
        },
        Instruction::WaitStores,
        Instruction::EndProgram,
    ]
}

fn rotary_pair_program() -> [Instruction; 22] {
    [
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(4),
                count: 8,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 0,
        },
        Instruction::GlobalIdX {
            destination: Vgpr(1),
            workgroup_id: Ttmp(9),
            workgroup_shift: 6,
            workitem_id: Vgpr(0),
        },
        Instruction::GlobalIdX {
            destination: Vgpr(2),
            workgroup_id: Ttmp(9),
            workgroup_shift: 6,
            workitem_id: Vgpr(0),
        },
        Instruction::ElementByteOffset {
            destination: Vgpr(1),
            element_shift: 3,
            source: Vgpr(1),
        },
        Instruction::ElementByteOffset {
            destination: Vgpr(2),
            element_shift: 2,
            source: Vgpr(2),
        },
        Instruction::AddImmediateU32 {
            destination: Vgpr(3),
            immediate: 4,
            source: Vgpr(1),
        },
        Instruction::WaitKernargs,
        Instruction::LoadSystemB32 {
            destination: Vgpr(4),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(6),
                count: 2,
            },
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(5),
            byte_offset: Vgpr(3),
            base: RegisterRange {
                base: Sgpr(6),
                count: 2,
            },
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(6),
            byte_offset: Vgpr(2),
            base: RegisterRange {
                base: Sgpr(8),
                count: 2,
            },
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(7),
            byte_offset: Vgpr(2),
            base: RegisterRange {
                base: Sgpr(10),
                count: 2,
            },
        },
        Instruction::WaitLoads,
        Instruction::MultiplyF32 {
            destination: Vgpr(8),
            left: Vgpr(4),
            right: Vgpr(7),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(9),
            left: Vgpr(5),
            right: Vgpr(6),
        },
        Instruction::AddF32 {
            destination: Vgpr(8),
            left: Vgpr(8),
            right: Vgpr(9),
        },
        Instruction::StoreSystemB32 {
            byte_offset: Vgpr(3),
            value: Vgpr(8),
            base: RegisterRange {
                base: Sgpr(4),
                count: 2,
            },
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(4),
            left: Vgpr(4),
            right: Vgpr(6),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(5),
            left: Vgpr(5),
            right: Vgpr(7),
        },
        Instruction::SubtractF32 {
            destination: Vgpr(4),
            left: Vgpr(4),
            right: Vgpr(5),
        },
        Instruction::StoreSystemB32 {
            byte_offset: Vgpr(1),
            value: Vgpr(4),
            base: RegisterRange {
                base: Sgpr(4),
                count: 2,
            },
        },
        Instruction::WaitStores,
        Instruction::EndProgram,
    ]
}

fn rms_sum_program() -> [Instruction; 1] {
    [Instruction::RmsSumProgram]
}

fn rms_apply_program() -> [Instruction; 20] {
    [
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(4),
                count: 8,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 0,
        },
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(12),
                count: 2,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 32,
        },
        Instruction::GlobalIdX {
            destination: Vgpr(1),
            workgroup_id: Ttmp(9),
            workgroup_shift: 8,
            workitem_id: Vgpr(0),
        },
        Instruction::ElementByteOffset {
            destination: Vgpr(1),
            element_shift: 2,
            source: Vgpr(1),
        },
        Instruction::WaitKernargs,
        Instruction::LoadSystemB32 {
            destination: Vgpr(2),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(6),
                count: 2,
            },
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(3),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(8),
                count: 2,
            },
        },
        Instruction::MoveImmediateZero {
            destination: Vgpr(4),
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(4),
            byte_offset: Vgpr(4),
            base: RegisterRange {
                base: Sgpr(10),
                count: 2,
            },
        },
        Instruction::WaitLoads,
        Instruction::MoveScalar {
            destination: Vgpr(5),
            source: Sgpr(12),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(4),
            left: Vgpr(4),
            right: Vgpr(5),
        },
        Instruction::MoveScalar {
            destination: Vgpr(5),
            source: Sgpr(13),
        },
        Instruction::AddF32 {
            destination: Vgpr(4),
            left: Vgpr(4),
            right: Vgpr(5),
        },
        Instruction::ReciprocalSqrtF32 {
            destination: Vgpr(4),
            source: Vgpr(4),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(2),
            left: Vgpr(2),
            right: Vgpr(3),
        },
        Instruction::MultiplyF32 {
            destination: Vgpr(2),
            left: Vgpr(2),
            right: Vgpr(4),
        },
        Instruction::StoreSystemB32 {
            byte_offset: Vgpr(1),
            value: Vgpr(2),
            base: RegisterRange {
                base: Sgpr(4),
                count: 2,
            },
        },
        Instruction::WaitStores,
        Instruction::EndProgram,
    ]
}

fn f32_add_program() -> [Instruction; 12] {
    [
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(4),
                count: 4,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 0,
        },
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(8),
                count: 2,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 16,
        },
        Instruction::GlobalIdX {
            destination: Vgpr(1),
            workgroup_id: Ttmp(9),
            workgroup_shift: 8,
            workitem_id: Vgpr(0),
        },
        Instruction::ElementByteOffset {
            destination: Vgpr(1),
            element_shift: 2,
            source: Vgpr(1),
        },
        Instruction::WaitKernargs,
        Instruction::LoadSystemB32 {
            destination: Vgpr(2),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(6),
                count: 2,
            },
        },
        Instruction::LoadSystemB32 {
            destination: Vgpr(3),
            byte_offset: Vgpr(1),
            base: RegisterRange {
                base: Sgpr(8),
                count: 2,
            },
        },
        Instruction::WaitLoads,
        Instruction::AddF32 {
            destination: Vgpr(2),
            left: Vgpr(2),
            right: Vgpr(3),
        },
        Instruction::StoreSystemB32 {
            byte_offset: Vgpr(1),
            value: Vgpr(2),
            base: RegisterRange {
                base: Sgpr(4),
                count: 2,
            },
        },
        Instruction::WaitStores,
        Instruction::EndProgram,
    ]
}

fn proof_program() -> [Instruction; 8] {
    [
        Instruction::LoadKernargs {
            destination: RegisterRange {
                base: Sgpr(4),
                count: 4,
            },
            source: RegisterRange {
                base: Sgpr(0),
                count: 2,
            },
            byte_offset: 0,
        },
        Instruction::GlobalIdX {
            destination: Vgpr(1),
            workgroup_id: Ttmp(9),
            workgroup_shift: 8,
            workitem_id: Vgpr(0),
        },
        Instruction::ElementByteOffset {
            destination: Vgpr(1),
            element_shift: 2,
            source: Vgpr(1),
        },
        Instruction::WaitKernargs,
        Instruction::MoveScalar {
            destination: Vgpr(2),
            source: Sgpr(6),
        },
        Instruction::StoreSystemB32 {
            byte_offset: Vgpr(1),
            value: Vgpr(2),
            base: RegisterRange {
                base: Sgpr(4),
                count: 2,
            },
        },
        Instruction::WaitStores,
        Instruction::EndProgram,
    ]
}

fn decode_one(bytes: &[u8], offset: usize) -> Result<(Instruction, usize), EmitterError> {
    let rms_sum_bytes = rms_sum::program();
    if bytes.starts_with(&rms_sum_bytes) {
        return Ok((Instruction::RmsSumProgram, rms_sum_bytes.len()));
    }
    for instruction in proof_program()
        .into_iter()
        .chain(f32_add_program())
        .chain(rms_sum_program())
        .chain(rms_apply_program())
        .chain(rotary_pair_program())
        .chain(gated_silu_program())
        .chain(q4_decode_program())
        .chain(f32_dot_program())
        .chain(q4_gemv_program())
        .chain(q4_gemv_wave32_program())
        .chain(q6_gemv_program())
        .chain(q8_quantize_program())
        .chain(f32_argmax_program())
        .chain(kv_append_program())
        .chain(attention_decode_program())
    {
        let mut encoded = Vec::new();
        Emitter.encode(instruction, &mut encoded)?;
        if bytes.starts_with(&encoded) {
            return Ok((instruction, encoded.len()));
        }
    }
    if bytes.len() < 4 {
        Err(EmitterError::TruncatedEncoding { offset })
    } else {
        Err(EmitterError::UnknownEncoding { offset })
    }
}

/// The fixed shape of the attention_flash_gemma_sliding program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashGemmaSlidingKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
impl AttentionFlashGemmaSlidingKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 32,
        kernarg_bytes: 64,
    };
    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.gemma.att.sl1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
fn attention_flash_gemma_sliding_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemmaSlidingProgram]
}

/// The fixed shape of the attention_flash_gemma_full program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFlashGemmaFullKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
impl AttentionFlashGemmaFullKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 64,
        kernarg_bytes: 64,
    };
    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.gemma.att.fl1");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
fn attention_flash_gemma_full_program() -> [Instruction; 1] {
    [Instruction::AttentionFlashGemmaFullProgram]
}

/// The fixed shape of the gelu_tanh_half program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeluTanhHalfKernelIr {
    pub workgroup_size: u16,
    pub kernarg_bytes: u16,
}
impl GeluTanhHalfKernelIr {
    pub const V1: Self = Self {
        workgroup_size: 256,
        kernarg_bytes: 64,
    };
    fn canonical_bytes(self) -> [u8; 24] {
        let mut bytes = [0; 24];
        bytes[0..16].copy_from_slice(b"tf.gelu.tanh.h1\0");
        bytes[16..18].copy_from_slice(&self.workgroup_size.to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes.to_le_bytes());
        bytes
    }
}
fn gelu_tanh_half_program() -> [Instruction; 1] {
    [Instruction::GeluTanhHalfProgram]
}

#[cfg(test)]
mod tests {
    use super::*;

    const LLVM_MC_GOLDEN: [u8; 48] = [
        0x00, 0x41, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x01, 0x00, 0x46, 0xd6, 0x75, 0x10, 0x01,
        0x04, 0x82, 0x02, 0x02, 0x30, 0x00, 0x00, 0xc7, 0xbf, 0x06, 0x02, 0x04, 0x7e, 0x04, 0x80,
        0x06, 0xee, 0x00, 0x00, 0x0c, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc1, 0xbf, 0x00,
        0x00, 0xb0, 0xbf,
    ];

    const LLVM_MC_F32_ADD_GOLDEN: [u8; 84] = [
        0x00, 0x41, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x22, 0x00, 0xf4, 0x10, 0x00, 0x00,
        0xf8, 0x01, 0x00, 0x46, 0xd6, 0x75, 0x10, 0x01, 0x04, 0x82, 0x02, 0x02, 0x30, 0x00, 0x00,
        0xc7, 0xbf, 0x06, 0x00, 0x05, 0xee, 0x02, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08,
        0x00, 0x05, 0xee, 0x03, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xbf,
        0x02, 0x07, 0x04, 0x06, 0x04, 0x80, 0x06, 0xee, 0x00, 0x00, 0x0c, 0x01, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0xc1, 0xbf, 0x00, 0x00, 0xb0, 0xbf,
    ];

    const LLVM_MC_RMS_SUM_GOLDEN: [u8; 336] = [
        0x00, 0x61, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x23, 0x00, 0xf4, 0x20, 0x00, 0x00,
        0xf8, 0x07, 0xfc, 0x89, 0xbf, 0x82, 0x00, 0x02, 0x30, 0x01, 0x03, 0x04, 0x7e, 0x80, 0x02,
        0x06, 0x7e, 0x88, 0x00, 0x90, 0xbe, 0x06, 0x00, 0x05, 0xee, 0x04, 0x00, 0x00, 0x00, 0x02,
        0x00, 0x00, 0x00, 0xf7, 0x03, 0x89, 0xbf, 0x03, 0x00, 0x13, 0xd6, 0x04, 0x09, 0x0e, 0x04,
        0xff, 0x04, 0x04, 0x4a, 0x00, 0x08, 0x00, 0x00, 0x10, 0x81, 0x90, 0x80, 0x10, 0x80, 0x07,
        0xbf, 0xf5, 0xff, 0xa2, 0xbf, 0x00, 0x00, 0x34, 0xd8, 0x01, 0x03, 0x00, 0x00, 0x07, 0xfc,
        0x89, 0xbf, 0xc1, 0x4e, 0x80, 0xbe, 0xff, 0xff, 0x94, 0xbf, 0xff, 0x00, 0x91, 0xbe, 0x00,
        0x01, 0x00, 0x00, 0x11, 0x00, 0x98, 0x7c, 0x6a, 0x20, 0x92, 0xbe, 0x00, 0x00, 0xd8, 0xd8,
        0x01, 0x00, 0x00, 0x03, 0x02, 0x00, 0x18, 0xd5, 0x82, 0x22, 0x00, 0x00, 0x01, 0x05, 0x04,
        0x4a, 0x00, 0x00, 0xd8, 0xd8, 0x02, 0x00, 0x00, 0x04, 0x07, 0xfc, 0x89, 0xbf, 0x03, 0x09,
        0x06, 0x06, 0x00, 0x00, 0x34, 0xd8, 0x01, 0x03, 0x00, 0x00, 0x07, 0xfc, 0x89, 0xbf, 0x12,
        0x00, 0xfe, 0xbe, 0xc1, 0x4e, 0x80, 0xbe, 0xff, 0xff, 0x94, 0xbf, 0x11, 0x81, 0x11, 0x85,
        0x11, 0x80, 0x07, 0xbf, 0xec, 0xff, 0xa2, 0xbf, 0x80, 0x02, 0x04, 0x7e, 0x00, 0x00, 0xd8,
        0xd8, 0x02, 0x00, 0x00, 0x05, 0x07, 0xfc, 0x89, 0xbf, 0x0c, 0x02, 0x0c, 0x7e, 0x05, 0x0d,
        0x0a, 0x10, 0x0d, 0x02, 0x0c, 0x7e, 0x05, 0x0d, 0x0a, 0x06, 0x05, 0x5d, 0x0a, 0x7e, 0x80,
        0x00, 0x94, 0x7c, 0x6a, 0x20, 0x92, 0xbe, 0x0a, 0x80, 0x06, 0xee, 0x00, 0x00, 0x80, 0x01,
        0x02, 0x00, 0x00, 0x00, 0xf7, 0x03, 0x89, 0xbf, 0x12, 0x00, 0xfe, 0xbe, 0x01, 0x03, 0x04,
        0x7e, 0x88, 0x00, 0x90, 0xbe, 0x06, 0x00, 0x05, 0xee, 0x03, 0x00, 0x00, 0x00, 0x02, 0x00,
        0x00, 0x00, 0x08, 0x00, 0x05, 0xee, 0x04, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0xf7,
        0x03, 0x89, 0xbf, 0x03, 0x0b, 0x06, 0x10, 0x03, 0x09, 0x06, 0x10, 0x04, 0x80, 0x06, 0xee,
        0x00, 0x00, 0x80, 0x01, 0x02, 0x00, 0x00, 0x00, 0xff, 0x04, 0x04, 0x4a, 0x00, 0x08, 0x00,
        0x00, 0x10, 0x81, 0x90, 0x80, 0x10, 0x80, 0x07, 0xbf, 0xef, 0xff, 0xa2, 0xbf, 0xf7, 0x03,
        0x89, 0xbf, 0x00, 0x00, 0xb0, 0xbf,
    ];

    const LLVM_MC_RMS_APPLY_GOLDEN: [u8; 124] = [
        0x00, 0x61, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x23, 0x00, 0xf4, 0x20, 0x00, 0x00,
        0xf8, 0x01, 0x00, 0x46, 0xd6, 0x75, 0x10, 0x01, 0x04, 0x82, 0x02, 0x02, 0x30, 0x00, 0x00,
        0xc7, 0xbf, 0x06, 0x00, 0x05, 0xee, 0x02, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08,
        0x00, 0x05, 0xee, 0x03, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x80, 0x02, 0x08, 0x7e,
        0x0a, 0x00, 0x05, 0xee, 0x04, 0x00, 0x0c, 0x00, 0x04, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0,
        0xbf, 0x0c, 0x02, 0x0a, 0x7e, 0x04, 0x0b, 0x08, 0x10, 0x0d, 0x02, 0x0a, 0x7e, 0x04, 0x0b,
        0x08, 0x06, 0x04, 0x5d, 0x08, 0x7e, 0x02, 0x07, 0x04, 0x10, 0x02, 0x09, 0x04, 0x10, 0x04,
        0x80, 0x06, 0xee, 0x00, 0x00, 0x0c, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc1, 0xbf,
        0x00, 0x00, 0xb0, 0xbf,
    ];

    const LLVM_MC_ROTARY_PAIR_GOLDEN: [u8; 148] = [
        0x00, 0x61, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x01, 0x00, 0x46, 0xd6, 0x75, 0x0c, 0x01,
        0x04, 0x02, 0x00, 0x46, 0xd6, 0x75, 0x0c, 0x01, 0x04, 0x83, 0x02, 0x02, 0x30, 0x82, 0x04,
        0x04, 0x30, 0x84, 0x02, 0x06, 0x4a, 0x00, 0x00, 0xc7, 0xbf, 0x06, 0x00, 0x05, 0xee, 0x04,
        0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x06, 0x00, 0x05, 0xee, 0x05, 0x00, 0x0c, 0x00,
        0x03, 0x00, 0x00, 0x00, 0x08, 0x00, 0x05, 0xee, 0x06, 0x00, 0x0c, 0x00, 0x02, 0x00, 0x00,
        0x00, 0x0a, 0x00, 0x05, 0xee, 0x07, 0x00, 0x0c, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
        0xc0, 0xbf, 0x04, 0x0f, 0x10, 0x10, 0x05, 0x0d, 0x12, 0x10, 0x08, 0x13, 0x10, 0x06, 0x04,
        0x80, 0x06, 0xee, 0x00, 0x00, 0x0c, 0x04, 0x03, 0x00, 0x00, 0x00, 0x04, 0x0d, 0x08, 0x10,
        0x05, 0x0f, 0x0a, 0x10, 0x04, 0x0b, 0x08, 0x08, 0x04, 0x80, 0x06, 0xee, 0x00, 0x00, 0x0c,
        0x02, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc1, 0xbf, 0x00, 0x00, 0xb0, 0xbf,
    ];

    const LLVM_MC_GATED_SILU_GOLDEN: [u8; 112] = [
        0x00, 0x41, 0x00, 0xf4, 0x00, 0x00, 0x00, 0xf8, 0x00, 0x42, 0x00, 0xf4, 0x10, 0x00, 0x00,
        0xf8, 0x01, 0x00, 0x46, 0xd6, 0x75, 0x10, 0x01, 0x04, 0x82, 0x02, 0x02, 0x30, 0x00, 0x00,
        0xc7, 0xbf, 0x06, 0x00, 0x05, 0xee, 0x02, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x08,
        0x00, 0x05, 0xee, 0x03, 0x00, 0x0c, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0xc0, 0xbf,
        0x0a, 0x02, 0x08, 0x7e, 0x02, 0x09, 0x08, 0x10, 0x04, 0x4b, 0x08, 0x7e, 0x0b, 0x02, 0x0a,
        0x7e, 0x04, 0x0b, 0x08, 0x06, 0x04, 0x55, 0x08, 0x7e, 0x02, 0x07, 0x04, 0x10, 0x02, 0x09,
        0x04, 0x10, 0x04, 0x80, 0x06, 0xee, 0x00, 0x00, 0x0c, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00,
        0x00, 0xc1, 0xbf, 0x00, 0x00, 0xb0, 0xbf,
    ];

    #[test]
    fn proof_program_matches_the_llvm_mc_fixture() {
        let mut bytes = Vec::new();
        for instruction in proof_program() {
            Emitter.encode(instruction, &mut bytes).unwrap();
        }
        assert_eq!(bytes, LLVM_MC_GOLDEN);
    }

    #[test]
    fn encode_decode_is_a_deterministic_round_trip() {
        let first = Emitter.emit_proof().unwrap();
        let second = Emitter.emit_proof().unwrap();
        assert_eq!(first, second);
        let code = &first.image[first.code_offset as usize..first.code_offset as usize + 48];
        assert_eq!(Emitter.decode(code).unwrap(), proof_program());
    }

    #[test]
    fn f32_add_program_matches_llvm_mc_and_round_trips() {
        let module = Emitter.emit_f32_add().expect("valid F32 add module");
        let code = &module.image[module.code_offset as usize
            ..module.code_offset as usize + LLVM_MC_F32_ADD_GOLDEN.len()];
        assert_eq!(code, LLVM_MC_F32_ADD_GOLDEN);
        assert_eq!(
            Emitter.decode(code).expect("decodable F32 add"),
            f32_add_program()
        );
        assert_eq!(
            module.manifest.instruction_set_version,
            "gfx1201-bielik-f32-add-v1"
        );
    }

    #[test]
    fn rms_programs_match_llvm_mc_and_round_trip() {
        let sum = Emitter.emit_rms_sum().expect("valid RMS sum module");
        let expected_sum = rms_sum::program();
        let sum_code =
            &sum.image[sum.code_offset as usize..sum.code_offset as usize + expected_sum.len()];
        assert_eq!(sum_code, expected_sum);
        assert_ne!(
            &sum_code[..LLVM_MC_RMS_SUM_GOLDEN.len()],
            LLVM_MC_RMS_SUM_GOLDEN
        );
        assert_eq!(
            Emitter.decode(sum_code).expect("decodable RMS sum"),
            rms_sum_program()
        );

        let apply = Emitter.emit_rms_apply().expect("valid RMS apply module");
        let apply_code = &apply.image[apply.code_offset as usize
            ..apply.code_offset as usize + LLVM_MC_RMS_APPLY_GOLDEN.len()];
        assert_eq!(apply_code, LLVM_MC_RMS_APPLY_GOLDEN);
        assert_eq!(
            Emitter.decode(apply_code).expect("decodable RMS apply"),
            rms_apply_program()
        );
    }

    #[test]
    fn rotary_program_matches_llvm_mc_and_round_trips() {
        let module = Emitter
            .emit_rotary_pair()
            .expect("valid rotary pair module");
        let code = &module.image[module.code_offset as usize
            ..module.code_offset as usize + LLVM_MC_ROTARY_PAIR_GOLDEN.len()];
        assert_eq!(code, LLVM_MC_ROTARY_PAIR_GOLDEN);
        assert_eq!(
            Emitter.decode(code).expect("decodable rotary pair"),
            rotary_pair_program()
        );
    }

    #[test]
    fn gated_silu_program_matches_llvm_mc_and_round_trips() {
        let module = Emitter.emit_gated_silu().expect("valid gated SiLU module");
        let code = &module.image[module.code_offset as usize
            ..module.code_offset as usize + LLVM_MC_GATED_SILU_GOLDEN.len()];
        assert_eq!(code, LLVM_MC_GATED_SILU_GOLDEN);
        assert_eq!(
            Emitter.decode(code).expect("decodable gated SiLU"),
            gated_silu_program()
        );
    }

    #[test]
    fn target_and_operands_outside_the_closed_set_are_rejected() {
        assert!(matches!(
            Emitter::for_target("gfx1200"),
            Err(EmitterError::UnsupportedTarget(_))
        ));
        let mut bytes = Vec::new();
        assert_eq!(
            Emitter.encode(
                Instruction::MoveScalar {
                    destination: Vgpr(3),
                    source: Sgpr(6),
                },
                &mut bytes,
            ),
            Err(EmitterError::UnsupportedOperands(
                "operands are outside the closed gfx1201 kernel set"
            ))
        );
        assert!(matches!(
            Emitter.decode(&[0xff, 0xff, 0xff, 0xff]),
            Err(EmitterError::UnknownEncoding { offset: 0 })
        ));
    }
}
