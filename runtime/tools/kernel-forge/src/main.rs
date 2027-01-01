// =============================================================================
// File: main.rs
// Description: Writes the gfx1201 assembly sources this backend's emitter carries. Nothing here runs at inference time: the emitter holds the assembled bytes as a constant, and this tool is what those bytes are reproduced from.
// Example: cargo run -p tenta-kernel-forge -- rms-row backends/amd/asm/rms_row_gfx1201_v1.s
// =============================================================================

mod access;
mod asm;
mod guard;
mod kernels;
mod weave;

use std::io;
use std::path::Path;
use std::process::ExitCode;

const USAGE: &str = "\
kernel-forge <kernel> <output.s>
kernel-forge --check <asm-directory> <emitter-directory>
kernel-forge --emit <kernel> <asm-directory> <emitter-directory> <module>\nkernel-forge --adopt <hand-written.s> <emitter-directory> <module>

Kernels: rms-row, l2-row, elementwise, copy-flat, rotary-half, rotary-partial, rotary-imrope,
         head-norm-rotary, conv-causal, nano-delta, nano-product, nano-grid-product, nano-book-product, nano-product-tiles,
         nano-expert-tiles, nano-wide-tiles,
         nano-int8-{quantize,q8,mxfp4,q6k,q5k,q4k,iq4xs,iq3s,iq3xxs,iq2s,iq2xs,iq2xxs,iq1s},
         nano-int8-{q8,mxfp4,q6k,q5k,q4k,iq4xs,iq2xs,iq2xxs}-up, nano-int16-{the same twenty-one},
         nano-rows-{visit,combine,mix,fold}, nano-step-{route,rates,store,visit,combine,mix,delta,norm,order,gather,
         embed-q8,embed-q4k,embed-q5k,embed-q6k,embed-bf16}, delta-rule,
         nano-sparse-{norm,turn,scores,select,dots,shares,sums,join},
         attention-wide, attention-wide-tiled, attention-wide-rows, attention-flash,
         attention-decode-fused, attention-decode-rows, gemm-q4, gemm-q6,
         gemm-q8, gemm-nvfp4, a -t1 variant of each matrix product for a single-token step,
         embed-gather-q8, and
         half-flat / half-flat-mx / silu-half-flat / silu-half-flat-mx, the activations that step reads;
         mlx-affine-q{2,3,4,5,6,8} with -t32, -t16 and -t1, mlx-affine-q{4,8}-t1c, and mlx-affine-gather

--check rewrites every source in the directory and reports which ones changed, which is how the
claim that a source reproduces from this tool is kept true. It then assembles each one and compares
it with the program the emitter module carries, because a reproducing source and a stale emitter
look exactly alike from the source side, and the backend runs the emitter.
";

/// **A listed kernel's text as it is committed, and its file**: what its generator writes, with a guard in front of every
/// scalar read that needs one ([`guard::guarded`]).
fn written(kernel: &str) -> Option<io::Result<(String, &'static str)>> {
    derived(kernel)
        .or_else(|| source(kernel).map(Ok))
        .map(|own| own.map(|(text, file)| (guard::guarded(&text), file)))
}

/// The kernels written as a transformation of another.
fn derived(kernel: &str) -> Option<io::Result<(String, &'static str)>> {
    match kernel {
        "attention-decode-fused" => Some(
            kernels::attention_decode_fused::write()
                .map(|text| (text, "attention_decode_fused_gfx1201_v1.s")),
        ),
        // The same transformation over the dense engine's FP8 cache (ADR-0050 amendment of
        // 2026-11-27), of a source emitted in memory.
        "attention-decode-fused-fp8" => Some(
            kernels::attention_decode_fused::write_fp8()
                .map(|text| (text, kernels::attention_decode_fused::FP8_FILE)),
        ),
        // The share programs over the FP8 cache (the group's slice of that amendment).
        "attention-decode-fused-fp8-h4" => Some(dense_fused_fp8_share(1)),
        "attention-decode-fused-fp8-h8" => Some(dense_fused_fp8_share(2)),
        "attention-decode-fused-fp8-h12" => Some(dense_fused_fp8_share(3)),
        "attention-decode-fused-fp8-h16" => Some(dense_fused_fp8_share(4)),
        // **One card's share of the dense engine's heads** (ADR-0049 S24-7b): the same
        // transformation of the decode attention emitted at the share's geometry, which needs no
        // file because the source it derives from is emitted in memory.
        "attention-decode-fused-h4" => Some(dense_fused_share(1)),
        "attention-decode-fused-h8" => Some(dense_fused_share(2)),
        "attention-decode-fused-h12" => Some(dense_fused_share(3)),
        "attention-decode-fused-h16" => Some(dense_fused_share(4)),
        // **The routed engine's decode reader** (ADR-0066 amendment of 2026-11-05): the same
        // transformation at sixteen heads over sixteen key heads, nothing folded in.
        "attention-decode-mha128" => Some(
            kernels::attention_decode_fused::write_mha128()
                .map(|text| (text, kernels::attention_decode_fused::MHA128_FILE)),
        ),
        // **One card's share of the routed engine's heads** (OLMoE's split cache on a tensor group): four or eight
        // key heads, one query head each.
        "attention-decode-mha128-h4" => Some(routed_fused_share(4)),
        "attention-decode-mha128-h8" => Some(routed_fused_share(8)),
        _ => None,
    }
}

/// The routed engine's decode reader over a share of `key_heads` of its key heads.
fn routed_fused_share(key_heads: u32) -> io::Result<(String, &'static str)> {
    kernels::attention_decode_fused::write_mha128_share(key_heads).map(|text| {
        (
            text,
            kernels::attention_decode_fused::mha128_share_file(key_heads),
        )
    })
}

/// The fused decode attention of a share of `key_heads` of the dense engine's key heads.
fn dense_fused_share(key_heads: u32) -> io::Result<(String, &'static str)> {
    kernels::attention_decode_fused::write_share(key_heads)
        .map(|text| (text, kernels::attention_decode_fused::share_file(key_heads)))
}

/// The fused decode attention of a share of `key_heads` key heads over the FP8 cache.
fn dense_fused_fp8_share(key_heads: u32) -> io::Result<(String, &'static str)> {
    kernels::attention_decode_fused::write_fp8_share(key_heads).map(|text| {
        (
            text,
            kernels::attention_decode_fused::fp8_share_file(key_heads),
        )
    })
}

/// The dense engine's FP8 share programs with no source to derive from: the prompt attention, the
/// verify rows and the batched append of a share of `key_heads` key heads.
fn dense_fp8_share(kernel: &str) -> Option<(String, &'static str)> {
    let (family, heads) = kernel.rsplit_once('-')?;
    let key_heads: u32 = match heads {
        "h4" | "keys1" => 1,
        "h8" | "keys2" => 2,
        "h12" | "keys3" => 3,
        "h16" | "keys4" => 4,
        _ => return None,
    };
    Some(match (family, heads.starts_with('h')) {
        ("attention-flash-fp8k-fp8v", true) => (
            kernels::attention_flash::write_fp8_share(key_heads as usize),
            kernels::attention_flash::fp8_share_file(key_heads as usize),
        ),
        ("attention-decode-rows-fp8", true) => (
            kernels::attention_decode_rows::write_fp8_share(key_heads),
            kernels::attention_decode_rows::fp8_share_file(key_heads),
        ),
        ("kv-append-fp8-h128", false) => (
            kernels::dense_fp8::write_append_share(key_heads),
            kernels::dense_fp8::append_share_file(key_heads),
        ),
        _ => return None,
    })
}

fn source(kernel: &str) -> Option<(String, &'static str)> {
    if let Some(share) = dense_fp8_share(kernel) {
        return Some(share);
    }
    // **NemoChonk Nano's vision tower**, the programs between its products.
    if let Some(program) = kernels::nano_tower::source(kernel) {
        return Some(program);
    }
    // **Gemma 4's attention programs**: one emitter, a row of its table a shape.
    if let Some(program) = kernels::attention_flash_wide::gemma4_attention_program(kernel) {
        return Some((
            kernels::attention_flash_wide::write_gemma4_attention(program.shape),
            program.file,
        ));
    }
    // **Muse Glimmer's attention programs** (ADR-0016 amendment of 2026-12-19): Gemma 4's emitter at heads of 128.
    if let Some(program) = kernels::attention_flash_wide::muse_attention_program(kernel) {
        return Some((
            kernels::attention_flash_wide::write_muse_attention(program.shape),
            program.file,
        ));
    }
    if let Some(program) = kernels::attention_flash_wide::gemma4_grid_attention_program(kernel) {
        return Some((
            kernels::attention_flash_wide::write_gemma4_grid_attention(program.shape),
            program.file,
        ));
    }
    if let Some((program, form)) = kernels::attention_flash_wide::gemma4_grid_decode_program(kernel)
    {
        return Some((
            kernels::attention_flash_wide::write_gemma4_grid_decode_attention(program.shape, form),
            program.file,
        ));
    }
    if let Some((program, form)) = kernels::attention_flash_wide::gemma4_decode_deep_program(kernel)
    {
        return Some((
            match form {
                kernels::attention_flash_wide::Gemma4DecodeForm::HeadRows => {
                    kernels::attention_flash_wide::write_gemma4_decode_deep_attention(program.shape)
                }
                kernels::attention_flash_wide::Gemma4DecodeForm::PerHead => {
                    kernels::attention_flash_wide::write_gemma4_decode_deep_per_head_attention(
                        program.shape,
                    )
                }
                kernels::attention_flash_wide::Gemma4DecodeForm::Spread => {
                    kernels::attention_flash_wide::write_gemma4_decode_deep_spread_attention(
                        program.shape,
                    )
                }
            },
            program.file,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_SHARED_ATTENTION.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_shared_attention(
                kernels::attention_flash_wide::GEMMA4_SHARED_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_SHARED_ATTENTION.1,
        ));
    }
    // **Gemma 4 31B's attention over its FP8 cache** (ADR-0050 amendment of 2026-12-07)
    if kernel == kernels::attention_flash_wide::GEMMA4_SLIDING_ATTENTION_FP8.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_attention_fp8(
                kernels::attention_flash_wide::GEMMA4_SLIDING_FP8_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_SLIDING_ATTENTION_FP8.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_SPREAD_ATTENTION_FP8.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_head_rows_spread_attention_fp8(
                kernels::attention_flash_wide::GEMMA4_SHARED_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_SPREAD_ATTENTION_FP8.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_ATTENTION.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_head_rows_attention(
                kernels::attention_flash_wide::GEMMA4_SHARED_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_ATTENTION.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_SPREAD_ATTENTION.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_head_rows_spread_attention(
                kernels::attention_flash_wide::GEMMA4_SHARED_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_SPREAD_ATTENTION.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_ATTENTION_FP8.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_head_rows_attention_fp8(
                kernels::attention_flash_wide::GEMMA4_SHARED_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_HEAD_ROWS_ATTENTION_FP8.1,
        ));
    }
    // **a pair's rank of the 31B over the FP8 cache** (ADR-0049 amendment of 2026-12-07, the group's FP8 cache)
    let (name, shape) = (
        kernels::attention_flash_wide::GEMMA4_RANK_SLIDING_ATTENTION_FP8,
        kernels::attention_flash_wide::GEMMA4_RANK_SLIDING_FP8_SHAPE,
    );
    if kernel == name.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_attention_fp8(shape),
            name.1,
        ));
    }
    // (the rank's full layers' shared walk, over half precision and the FP8 cache)
    if kernel == kernels::attention_flash_wide::GEMMA4_RANK_SHARED_ATTENTION.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_shared_attention(
                kernels::attention_flash_wide::GEMMA4_RANK_FULL_FP8_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_RANK_SHARED_ATTENTION.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_RANK_SHARED_ATTENTION_FP8.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_shared_attention_fp8(
                kernels::attention_flash_wide::GEMMA4_RANK_FULL_FP8_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_RANK_SHARED_ATTENTION_FP8.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_RANK_HEAD_ROWS_ATTENTION_FP8.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_head_rows_attention_fp8(
                kernels::attention_flash_wide::GEMMA4_RANK_FULL_FP8_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_RANK_HEAD_ROWS_ATTENTION_FP8.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_SHARED_ATTENTION_FP8.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_shared_attention_fp8(
                kernels::attention_flash_wide::GEMMA4_SHARED_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_SHARED_ATTENTION_FP8.1,
        ));
    }
    if kernel == kernels::attention_flash_wide::GEMMA4_SHARED_ATTENTION_FP8_PRODUCTS.0 {
        return Some((
            kernels::attention_flash_wide::write_gemma4_shared_attention_fp8_products(
                kernels::attention_flash_wide::GEMMA4_SHARED_SHAPE,
            ),
            kernels::attention_flash_wide::GEMMA4_SHARED_ATTENTION_FP8_PRODUCTS.1,
        ));
    }
    Some(match kernel {
        // **The dense engine's share programs** (ADR-0049 S24-7b): one card of a tensor-parallel
        // group holding one to four of its eight key heads and the four query heads each.
        "attention-flash-h4" => dense_flash_share(1),
        "attention-flash-h8" => dense_flash_share(2),
        "attention-flash-h12" => dense_flash_share(3),
        "attention-flash-h16" => dense_flash_share(4),
        "attention-decode-rows-h4" => dense_rows_share(1),
        "attention-decode-rows-h8" => dense_rows_share(2),
        "attention-decode-rows-h12" => dense_rows_share(3),
        "attention-decode-rows-h16" => dense_rows_share(4),
        // **The routed engine's verify reader**: the multi-row program at sixteen heads over sixteen
        // key heads, its queries arriving rotated.
        "attention-decode-rows-mha128" => (
            kernels::attention_decode_rows::write_mha128(),
            kernels::attention_decode_rows::MHA128_FILE,
        ),
        "attention-decode-rows-mha128-h4" => (
            kernels::attention_decode_rows::write_mha128_share(4),
            kernels::attention_decode_rows::mha128_share_file(4),
        ),
        "attention-decode-rows-mha128-h8" => (
            kernels::attention_decode_rows::write_mha128_share(8),
            kernels::attention_decode_rows::mha128_share_file(8),
        ),
        "kv-append-batched-128" => (
            kernels::small::kv_append_batched_128(),
            "kv_append_batched_128_gfx1201_v1.s",
        ),
        "kv-append-batched-384" => (
            kernels::small::kv_append_batched_384(),
            "kv_append_batched_384_gfx1201_v1.s",
        ),
        "rotary-batched-heads" => (
            kernels::small::rotary_batched_heads(),
            "rotary_batched_heads_gfx1201_v1.s",
        ),
        "rms-row" => (
            kernels::norm_row::write(kernels::norm_row::Shape::RootMeanSquare),
            "rms_row_gfx1201_v1.s",
        ),
        "rms-rows" => (kernels::norm_row::write_rows(), "rms_rows_gfx1201_v1.s"),
        // **Qwen4-35B-A3B's recurrence output gate**: the logistic alone, not SiLU.
        "rms-row-sigmoid" => (
            kernels::norm_row::write_sigmoid(),
            "rms_row_sigmoid_gfx1201_v1.s",
        ),
        "rms-rows-sigmoid" => (
            kernels::norm_row::write_rows_sigmoid(),
            "rms_rows_sigmoid_gfx1201_v1.s",
        ),
        "rms-row-wide" => (
            kernels::norm_row::write_wide(kernels::norm_row::Shape::RootMeanSquare),
            "rms_row_wide_gfx1201_v1.s",
        ),
        "l2-row" => (
            kernels::norm_row::write(kernels::norm_row::Shape::Length),
            "l2_row_gfx1201_v1.s",
        ),
        "elementwise" => (kernels::small::elementwise(), "elementwise_gfx1201_v1.s"),
        "sigmoid-gate-half-mx" => (
            kernels::small::sigmoid_gate_half_mx(),
            "sigmoid_gate_half_mx_gfx1201_v1.s",
        ),
        "head-norm-rotary-fp8" => (
            kernels::small::head_norm_rotary_fp8(),
            "head_norm_rotary_fp8_gfx1201_v1.s",
        ),
        "rotary-partial" => (
            kernels::small::rotary_partial(),
            "rotary_partial_gfx1201_v1.s",
        ),
        "rotary-imrope" => (
            kernels::small::rotary_imrope(),
            "rotary_imrope_gfx1201_v1.s",
        ),
        "rotary-pairs-table" => (
            kernels::small::rotary_pairs_table(),
            "rotary_pairs_table_gfx1201_v1.s",
        ),
        "row-mean" => (kernels::small::row_mean(), "row_mean_gfx1201_v1.s"),
        "stamp" => (kernels::small::stamp(), "stamp_gfx1201_v1.s"),
        "kv-append-batched-2048" => (
            kernels::small::kv_append_batched_2048(),
            "kv_append_batched_2048_gfx1201_v1.s",
        ),
        "kv-append-batched-512" => (
            kernels::small::kv_append_batched_512(),
            "kv_append_batched_512_gfx1201_v1.s",
        ),
        "kv-append-batched-512-indexed" => (
            kernels::small::kv_append_batched_512_indexed(),
            "kv_append_batched_512_indexed_gfx1201_v1.s",
        ),
        "kv-append-batched-256-indexed" => (
            kernels::small::kv_append_batched_256_indexed(),
            "kv_append_batched_256_indexed_gfx1201_v1.s",
        ),
        // **A card of a tensor-parallel group that caches one key head of 256** (ADR-0049 S24-7).
        "kv-append-batched-256" => (
            kernels::small::kv_append_batched_256(),
            "kv_append_batched_256_gfx1201_v1.s",
        ),
        "attention-flash-h64x32-bidirectional" => (
            kernels::attention_flash_wide::write_llama_bidirectional(),
            "attention_flash_h64x32_bidirectional_gfx1201_v1.s",
        ),
        "attention-flash-dflash" => (
            kernels::attention_flash_wide::write_dflash(),
            "attention_flash_dflash_gfx1201_v1.s",
        ),
        "dflash-conv" => (kernels::dflash_conv::write(), "dflash_conv_gfx1201_v1.s"),
        // **The DSpine drafter** (TF-P02-104 S3): its causal windowed block attention and the code
        // bridge's three row programs.
        "attention-flash-dspine" => (
            kernels::attention_flash_wide::write_dspine(),
            "attention_flash_dspine_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash-sliding-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash_sliding_seats(),
            "attention_flash_gemma4_dflash_sliding_seats_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash-full-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash_full_seats(),
            "attention_flash_gemma4_dflash_full_seats_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash-rank-sliding-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash_rank_sliding_seats(),
            "attention_flash_gemma4_dflash_rank_sliding_seats_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash-rank-full-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash_rank_full_seats(),
            "attention_flash_gemma4_dflash_rank_full_seats_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash12b-sliding-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash12b_sliding_seats(),
            "attention_flash_gemma4_dflash12b_sliding_seats_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash12b-full-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash12b_full_seats(),
            "attention_flash_gemma4_dflash12b_full_seats_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash12b-rank-sliding-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash12b_rank_sliding_seats(),
            "attention_flash_gemma4_dflash12b_rank_sliding_seats_gfx1201_v1.s",
        ),
        "attention-flash-gemma4-dflash12b-rank-full-seats" => (
            kernels::attention_flash_wide::write_gemma4_dflash12b_rank_full_seats(),
            "attention_flash_gemma4_dflash12b_rank_full_seats_gfx1201_v1.s",
        ),
        "attention-flash-muse-dflash-seats" => (
            kernels::attention_flash_wide::write_muse_dflash_seats(),
            "attention_flash_muse_dflash_seats_gfx1201_v1.s",
        ),
        "attention-flash-muse-dflash-rank-seats" => (
            kernels::attention_flash_wide::write_muse_dflash_rank_seats(),
            "attention_flash_muse_dflash_rank_seats_gfx1201_v1.s",
        ),
        "attention-flash-dspine-seats" => (
            kernels::attention_flash_wide::write_dspine_seats(),
            "attention_flash_dspine_seats_gfx1201_v1.s",
        ),
        "attention-flash-dspine-seats-h16" => (
            kernels::attention_flash_wide::write_dspine_seats_h16(),
            "attention_flash_dspine_seats_h16_gfx1201_v1.s",
        ),
        "attention-flash-dspine-seats-h8" => (
            kernels::attention_flash_wide::write_dspine_seats_h8(),
            "attention_flash_dspine_seats_h8_gfx1201_v1.s",
        ),
        "attention-flash-qwen4-dflash-sliding-seats" => (
            kernels::attention_flash_wide::write_qwen4_dflash_sliding_seats(),
            "attention_flash_qwen4_dflash_sliding_seats_gfx1201_v1.s",
        ),
        "attention-flash-qwen4-dflash-rank-sliding-seats" => (
            kernels::attention_flash_wide::write_qwen4_dflash_rank_sliding_seats(),
            "attention_flash_qwen4_dflash_rank_sliding_seats_gfx1201_v1.s",
        ),
        "dspine-rank-sum" => (
            kernels::dspine::write_rank_sum(),
            "dspine_rank_sum_gfx1201_v1.s",
        ),
        "dspine-row-scale" => (
            kernels::dspine::write_row_scale(),
            "dspine_row_scale_gfx1201_v1.s",
        ),
        "dspine-message" => (
            kernels::dspine::write_message(),
            "dspine_message_gfx1201_v1.s",
        ),
        "dspine-finish" => (
            kernels::dspine::write_finish(),
            "dspine_finish_gfx1201_v1.s",
        ),
        "dspine-resolve" => (
            kernels::dspine::write_resolve(),
            "dspine_resolve_gfx1201_v1.s",
        ),
        "top16" => (kernels::top_k::write(), "f32_top16_gfx1201_v1.s"),
        "attention-flash-gemma-sliding" => (
            kernels::attention_flash_wide::write_gemma_sliding(),
            "attention_flash_gemma_sliding_gfx1201_v1.s",
        ),
        "attention-flash-gemma-full" => (
            kernels::attention_flash_wide::write_gemma_full(),
            "attention_flash_gemma_full_gfx1201_v1.s",
        ),
        "head-norm-rotary" => (
            kernels::small::head_norm_rotary(),
            "head_norm_rotary_gfx1201_v1.s",
        ),
        "head-norm-rotary-rows" => (
            kernels::small::head_norm_rotary_rows(),
            "head_norm_rotary_rows_gfx1201_v1.s",
        ),
        "conv-causal" => (kernels::small::conv_causal(), "conv_causal_gfx1201_v1.s"),
        "kv-append-batched" => (
            kernels::small::kv_append_batched(),
            "kv_append_batched_gfx1201_v1.s",
        ),
        "kv-append-batched-int4" => (
            kernels::small::kv_append_batched_int4(),
            "kv_append_batched_int4_gfx1201_v1.s",
        ),
        "kv-append-batched-int4-fp8v" => (
            kernels::small::kv_append_batched_int4_fp8_values(),
            "kv_append_batched_int4k_fp8v_gfx1201_v1.s",
        ),
        "nano-delta" => (kernels::nano_recurrent::delta(), "nano_delta_gfx1201_v1.s"),
        "nano-int16-quantize" => (
            kernels::nano_int8::quantize(true),
            "nano_int16_quantize_gfx1201_v1.s",
        ),
        "nano-int8-quantize" => (
            kernels::nano_int8::quantize(false),
            "nano_int8_quantize_gfx1201_v1.s",
        ),
        "nano-rows-visit" => (kernels::nano_rows::visit(), "nano_rows_visit_gfx1201_v1.s"),
        "nano-rows-combine" => (
            kernels::nano_rows::combine(),
            "nano_rows_combine_gfx1201_v1.s",
        ),
        "nano-rows-join" => (kernels::nano_rows::join(), "nano_rows_join_gfx1201_v1.s"),
        "nano-rows-mix" => (kernels::nano_recurrent::mix(), "nano_rows_mix_gfx1201_v1.s"),
        "nano-rows-fold" => (kernels::nano_rows::fold(), "nano_rows_fold_gfx1201_v1.s"),
        "nano-sample-peak" => (
            kernels::nano_sample::peak(),
            "nano_sample_peak_gfx1201_v1.s",
        ),
        "nano-sample-mass" => (
            kernels::nano_sample::mass(),
            "nano_sample_mass_gfx1201_v1.s",
        ),
        "nano-sample-draw" => (
            kernels::nano_sample::draw(),
            "nano_sample_draw_gfx1201_v1.s",
        ),
        "nano-sample-send" => (
            kernels::nano_sample::send(),
            "nano_sample_send_gfx1201_v1.s",
        ),
        "nano-pick-peaks" => (kernels::nano_pick::peaks(), "nano_pick_peaks_gfx1201_v1.s"),
        "nano-pick-greedy" => (
            kernels::nano_pick::greedy(),
            "nano_pick_greedy_gfx1201_v1.s",
        ),
        "nano-step-route" => (kernels::nano_step::route(), "nano_step_route_gfx1201_v1.s"),
        "nano-step-rates" => (kernels::nano_step::rates(), "nano_step_rates_gfx1201_v1.s"),
        "nano-step-store" => (kernels::nano_step::store(), "nano_step_store_gfx1201_v1.s"),
        "nano-lone-visit" => (
            kernels::nano_step::lone_visit(),
            "nano_lone_visit_gfx1201_v1.s",
        ),
        "nano-lone-combine" => (
            kernels::nano_step::lone_combine(),
            "nano_lone_combine_gfx1201_v1.s",
        ),
        "nano-step-visit" => (kernels::nano_step::visit(), "nano_step_visit_gfx1201_v1.s"),
        "nano-step-combine" => (
            kernels::nano_step::combine(),
            "nano_step_combine_gfx1201_v1.s",
        ),
        "nano-step-mix" => (kernels::nano_step::mix(), "nano_step_mix_gfx1201_v1.s"),
        "nano-step-delta" => (kernels::nano_step::delta(), "nano_step_delta_gfx1201_v1.s"),
        "nano-step-norm" => (kernels::nano_step::norm(), "nano_step_norm_gfx1201_v1.s"),
        "nano-step-order" => (kernels::nano_step::order(), "nano_step_order_gfx1201_v1.s"),
        "nano-step-gather" => (
            kernels::nano_step::gather(),
            "nano_step_gather_gfx1201_v1.s",
        ),
        "nano-step-embed-q8" => (
            kernels::nano_step::embed(kernels::nano_step::NanoEmbedded::Q8),
            "nano_step_embed_q8_gfx1201_v1.s",
        ),
        "nano-step-embed-q4k" => (
            kernels::nano_step::embed(kernels::nano_step::NanoEmbedded::Q4K),
            "nano_step_embed_q4k_gfx1201_v1.s",
        ),
        "nano-step-embed-q5k" => (
            kernels::nano_step::embed(kernels::nano_step::NanoEmbedded::Q5K),
            "nano_step_embed_q5k_gfx1201_v1.s",
        ),
        "nano-step-embed-q6k" => (
            kernels::nano_step::embed(kernels::nano_step::NanoEmbedded::Q6K),
            "nano_step_embed_q6k_gfx1201_v1.s",
        ),
        "nano-step-embed-bf16" => (
            kernels::nano_step::embed(kernels::nano_step::NanoEmbedded::Bf16),
            "nano_step_embed_bf16_gfx1201_v1.s",
        ),
        "nano-sparse-norm" => (
            kernels::nano_sparse::norm(),
            "nano_sparse_norm_gfx1201_v1.s",
        ),
        "nano-sparse-turn" => (
            kernels::nano_sparse::turn(),
            "nano_sparse_turn_gfx1201_v1.s",
        ),
        "nano-sparse-scores" => (
            kernels::nano_sparse::scores(),
            "nano_sparse_scores_gfx1201_v1.s",
        ),
        "nano-bf16-product" => (
            kernels::nano_bf16_product::write(),
            "nano_bf16_product_gfx1201_v1.s",
        ),
        "nano-bf16-grouped" => (
            kernels::nano_bf16_product::grouped(false),
            "nano_bf16_grouped_gfx1201_v1.s",
        ),
        "nano-bf16-grouped-up" => (
            kernels::nano_bf16_product::grouped(true),
            "nano_bf16_grouped_up_gfx1201_v1.s",
        ),
        "nano-bf16-expert" => (
            kernels::nano_bf16_experts::write(false),
            "nano_bf16_expert_gfx1201_v1.s",
        ),
        "nano-bf16-expert-up" => (
            kernels::nano_bf16_experts::write(true),
            "nano_bf16_expert_up_gfx1201_v1.s",
        ),
        "nano-sparse-seek" => (
            kernels::nano_sparse::seek(),
            "nano_sparse_seek_gfx1201_v1.s",
        ),
        "nano-sparse-match" => (
            kernels::nano_sparse::matched(),
            "nano_sparse_match_gfx1201_v1.s",
        ),
        "nano-sparse-weigh" => (
            kernels::nano_sparse::weighed(),
            "nano_sparse_weigh_gfx1201_v1.s",
        ),
        "nano-sparse-gather" => (
            kernels::nano_sparse::gathered(),
            "nano_sparse_gather_gfx1201_v1.s",
        ),
        "nano-sparse-select" => (
            kernels::nano_sparse::select(),
            "nano_sparse_select_gfx1201_v1.s",
        ),
        "nano-sparse-dots" => (
            kernels::nano_sparse::dots(),
            "nano_sparse_dots_gfx1201_v1.s",
        ),
        "nano-sparse-shares" => (
            kernels::nano_sparse::shares(),
            "nano_sparse_shares_gfx1201_v1.s",
        ),
        "nano-sparse-sums" => (
            kernels::nano_sparse::sums(),
            "nano_sparse_sums_gfx1201_v1.s",
        ),
        "nano-sparse-join" => (
            kernels::nano_sparse::join(),
            "nano_sparse_join_gfx1201_v1.s",
        ),
        "nano-head-join" => (kernels::nano_head::join(), "nano_head_join_gfx1201_v1.s"),
        "nano-head-kept" => (kernels::nano_head::kept(), "nano_head_kept_gfx1201_v1.s"),
        "nano-unsure-mix" => (kernels::nano_unsure::mix(), "nano_unsure_mix_gfx1201_v1.s"),
        "nano-unsure-delta" => (
            kernels::nano_unsure::delta(),
            "nano_unsure_delta_gfx1201_v1.s",
        ),
        "nano-coarse-codes" => (
            kernels::nano_coarse::codes(),
            "nano_coarse_codes_gfx1201_v1.s",
        ),
        "nano-coarse-ranks" => (
            kernels::nano_coarse::ranks(),
            "nano_coarse_ranks_gfx1201_v1.s",
        ),
        "nano-coarse-list" => (
            kernels::nano_coarse::list(),
            "nano_coarse_list_gfx1201_v1.s",
        ),
        "nano-coarse-rows" => (
            kernels::nano_coarse::rows(),
            "nano_coarse_rows_gfx1201_v1.s",
        ),
        "nano-coarse-pick" => (
            kernels::nano_coarse::pick(),
            "nano_coarse_pick_gfx1201_v1.s",
        ),
        "nano-product" => (kernels::nano_product::write(), "nano_product_gfx1201_v1.s"),
        "nano-grid-product" => (
            kernels::nano_grid_product::write(),
            "nano_grid_product_gfx1201_v1.s",
        ),
        "nano-book-product" => (
            kernels::nano_book_product::write(),
            "nano_book_product_gfx1201_v1.s",
        ),
        "nano-product-tiles" => (
            kernels::nano_product_tiles::write(),
            "nano_product_tiles_gfx1201_v1.s",
        ),
        "nano-expert-tiles" => (
            kernels::nano_expert_tiles::write(),
            "nano_expert_tiles_gfx1201_v1.s",
        ),
        "nano-wide-tiles" => (
            kernels::nano_expert_tiles::write_wide(),
            "nano_wide_tiles_gfx1201_v1.s",
        ),
        "delta-rule" => (kernels::recurrence::delta_rule(), "delta_rule_gfx1201_v1.s"),
        "delta-rule-sigmoid" => (
            kernels::recurrence::delta_rule_sigmoid(),
            "delta_rule_sigmoid_gfx1201_v1.s",
        ),
        "delta-rule-f16" => (
            kernels::recurrence::delta_rule_f16(),
            "delta_rule_f16_gfx1201_v1.s",
        ),
        "attention-decode" => (
            kernels::attention_decode::write(),
            "attention_decode_gfx1201_v3.s",
        ),
        // The speculative verify pass's attention: a seat's run of rows over its cache once.
        "attention-decode-rows" => (
            kernels::attention_decode_rows::write(),
            "attention_decode_rows_gfx1201_v1.s",
        ),
        // The same over the dense engine's FP8 cache (ADR-0050 amendment of 2026-11-27).
        "attention-decode-rows-fp8" => (
            kernels::attention_decode_rows::write_fp8(),
            kernels::attention_decode_rows::FP8_FILE,
        ),
        "attention-decode-int4" => (
            kernels::attention_decode_int4::write(),
            "attention_decode_int4k_gfx1201_v1.s",
        ),
        "attention-decode-int4-fp8v" => (
            kernels::attention_decode_int4::write_fp8_values(),
            "attention_decode_int4k_fp8v_gfx1201_v1.s",
        ),
        "attention-flash" => (
            kernels::attention_flash::write(),
            "attention_flash_gfx1201_v1.s",
        ),
        "attention-flash-int4" => (
            kernels::attention_flash::write_int4(),
            "attention_flash_int4k_gfx1201_v1.s",
        ),
        "attention-flash-fp8k-fp8v" => (
            kernels::attention_flash::write_fp8(),
            kernels::attention_flash::FP8_FILE,
        ),
        "attention-flash-int4-fp8v" => (
            kernels::attention_flash::write_int4_fp8_values(),
            "attention_flash_int4k_fp8v_gfx1201_v1.s",
        ),
        "attention-flash-wide" => (
            kernels::attention_flash_wide::write(),
            "attention_flash_wide_gfx1201_v1.s",
        ),
        "attention-flash-wide-narrow" => (
            kernels::attention_flash_wide::write_narrow(),
            "attention_flash_wide_int4k_fp8v_gfx1201_v1.s",
        ),
        // **One card's half of a tensor-parallel pair's heads** (TF-P02-095 S13): the same program
        // at twelve heads of two hundred and fifty-six over two key heads.
        // **The lossy FP8 cache prototype** (TF-P02-095 S14, default off): its two appends, its
        // attention and the fold of its slices.
        // **The dense engine's FP8 cache** (ADR-0050 amendment of 2026-11-27): S14's scheme at
        // heads of 128.
        "kv-append-fp8-h128" => (
            kernels::dense_fp8::write_append(),
            kernels::dense_fp8::APPEND_FILE,
        ),
        "kv-append-fp8-r256" => (
            kernels::attention_fp8::write_append(256),
            "kv_append_fp8_r256_gfx1201_v1.s",
        ),
        "kv-append-fp8-r512" => (
            kernels::attention_fp8::write_append(512),
            "kv_append_fp8_r512_gfx1201_v1.s",
        ),
        "kv-append-fp8-r1024" => (
            kernels::attention_fp8::write_append(1024),
            "kv_append_fp8_r1024_gfx1201_v1.s",
        ),
        "attention-fp8" => (
            kernels::attention_fp8::write(),
            "attention_fp8_gfx1201_v1.s",
        ),
        "attention-fp8-fold" => (
            kernels::attention_fp8::write_fold(),
            "attention_fp8_fold_gfx1201_v1.s",
        ),
        // **Lever B** (TF-P02-104): a verify run's query tiles over one shared copy of each key tile.
        "attention-fp8-shared3" => (
            kernels::attention_fp8::write_shared(3),
            "attention_fp8_shared3_gfx1201_v1.s",
        ),
        "attention-fp8-shared4" => (
            kernels::attention_fp8::write_shared(4),
            "attention_fp8_shared4_gfx1201_v1.s",
        ),
        "attention-fp8-shared5" => (
            kernels::attention_fp8::write_shared(5),
            "attention_fp8_shared5_gfx1201_v1.s",
        ),
        "attention-fp8-shared6" => (
            kernels::attention_fp8::write_shared(6),
            "attention_fp8_shared6_gfx1201_v1.s",
        ),
        // **The lossy W4A8 prompt product prototype** (TF-P02-095 S14, default off).
        "mxfp4-w4a8-t256" => (kernels::mxfp4_w4a8::write(), "mxfp4_w4a8_t256_gfx1201_v1.s"),
        // **The Q4_0 prompt product on the eight-bit matrix instruction** (Gemma 4 31B's FP8 prompt mode).
        "q4-0-w4a8-t256" => (kernels::q4_0_w4a8::write(), "q4_0_w4a8_t256_gfx1201_v1.s"),
        "mlx-affine-q4-w4a8-t256" => (
            kernels::affine_w4a8::write(),
            "mlx_affine_q4_w4a8_t256_gfx1201_v1.s",
        ),
        // **The MXFP4 prompt product over a plane too narrow for 128-row workgroups** (Gemma 4 31B's 5,376 rows).
        "mxfp4-w4a8-r112-t256" => (
            kernels::mxfp4_w4a8::write_rows(),
            "mxfp4_w4a8_r112_t256_gfx1201_v1.s",
        ),
        // **The W4A8 decode and verify products** (TF-P02-104 S2-3, default off): the prompt
        // product's arithmetic at the narrow shapes.
        "mxfp4-w4a8-r32-t16" => (
            kernels::mxfp4_w4a8::write_narrow(kernels::mxfp4_w4a8::R32_T16),
            "mxfp4_w4a8_r32_t16_gfx1201_v1.s",
        ),
        "mxfp4-w4a8-r64-t16" => (
            kernels::mxfp4_w4a8::write_narrow(kernels::mxfp4_w4a8::R64_T16),
            "mxfp4_w4a8_r64_t16_gfx1201_v1.s",
        ),
        "mxfp4-w4a8-r64-t64" => (
            kernels::mxfp4_w4a8::write_narrow(kernels::mxfp4_w4a8::R64_T64),
            "mxfp4_w4a8_r64_t64_gfx1201_v1.s",
        ),
        // **The FP8 W8A8 product of a release's FP8 matrices as released** (TF-P02-139, resident code
        // 199): the per-token activation quantizer, the prompt product and the narrow shapes.
        "fp8-channel-activation" => (
            kernels::fp8_channel::write_activation(),
            "fp8_channel_activation_gfx1201_v1.s",
        ),
        "fp8-channel-maximum" => (
            kernels::fp8_channel::write_maximum(),
            "fp8_channel_maximum_gfx1201_v1.s",
        ),
        "fp8-channel-t256" => (
            kernels::fp8_channel::write(),
            "fp8_channel_t256_gfx1201_v1.s",
        ),
        "fp8-channel-r32-t16" => (
            kernels::fp8_channel::write_narrow(kernels::fp8_channel::R32_T16),
            "fp8_channel_r32_t16_gfx1201_v1.s",
        ),
        "fp8-channel-r64-t16" => (
            kernels::fp8_channel::write_narrow(kernels::fp8_channel::R64_T16),
            "fp8_channel_r64_t16_gfx1201_v1.s",
        ),
        "fp8-channel-r64-t64" => (
            kernels::fp8_channel::write_narrow(kernels::fp8_channel::R64_T64),
            "fp8_channel_r64_t64_gfx1201_v1.s",
        ),
        "half-fp8" => (
            kernels::mxfp4_w4a8::write_half_fp8(),
            "half_fp8_gfx1201_v1.s",
        ),
        "rms-fp8" => (kernels::mxfp4_w4a8::write_rms(), "rms_fp8_gfx1201_v1.s"),
        "mx-activation-fp8" => (
            kernels::mxfp4_w4a8::write_quantize(),
            "mx_activation_fp8_gfx1201_v1.s",
        ),
        "mx-activation-fp8-maximum" => (
            kernels::mxfp4_w4a8::write_quantize_maximum(),
            "mx_activation_fp8_maximum_gfx1201_v1.s",
        ),
        "attention-flash-fp8" => (
            kernels::attention_flash_fp8::write(),
            "attention_flash_fp8_gfx1201_v1.s",
        ),
        "attention-flash-fp8-h12" => (
            kernels::attention_flash_fp8::write_pair(),
            "attention_flash_fp8_h12_gfx1201_v1.s",
        ),
        // **One card's key head of a tensor-parallel group's heads** (ADR-0049 S24-7): the same
        // programs at six heads of two hundred and fifty-six over one key head.
        "attention-flash-fp8-h6" => (
            kernels::attention_flash_fp8::write_share_h6(),
            "attention_flash_fp8_h6_gfx1201_v1.s",
        ),
        "attention-flash-fp8-cache" => (
            kernels::attention_flash_fp8_cache::write(),
            "attention_flash_fp8_cache_gfx1201_v1.s",
        ),
        "attention-flash-fp8-cache-h12" => (
            kernels::attention_flash_fp8_cache::write_pair(),
            "attention_flash_fp8_cache_h12_gfx1201_v1.s",
        ),
        "attention-flash-fp8-cache-h6" => (
            kernels::attention_flash_fp8_cache::write_share_h6(),
            "attention_flash_fp8_cache_h6_gfx1201_v1.s",
        ),
        "attention-flash-wide-h12" => (
            kernels::attention_flash_wide::write_qwen35_pair(),
            "attention_flash_wide_h12_gfx1201_v1.s",
        ),
        "attention-flash-wide-q8" => (
            kernels::attention_flash_wide::write_qwen35_small_q8(),
            "attention_flash_wide_q8_gfx1201_v1.s",
        ),
        // **One card's key head of Qwen3.5's small hybrids on a tensor group**: four heads of 256 over one key head.
        "attention-flash-wide-q4" => (
            kernels::attention_flash_wide::write_qwen35_small_q4(),
            "attention_flash_wide_q4_gfx1201_v1.s",
        ),
        "attention-flash-wide-q16" => (
            kernels::attention_flash_wide::write_qwen35_small_q16(),
            "attention_flash_wide_q16_gfx1201_v1.s",
        ),
        // **Qwen4-35B-A3B's prompt attention**: 16 heads of 256 over 2 key heads.
        "attention-flash-wide-q16-kv2" => (
            kernels::attention_flash_wide::write_qwen4_q16_kv2(),
            "attention_flash_wide_q16_kv2_gfx1201_v1.s",
        ),
        // **Qwen4-35B-A3B's sparse prompt attention, a wave a key head's query heads over two tokens** (ADR-0068 §9).
        "attention-head-rows-q16-kv2" => (
            kernels::attention_flash_wide::write_qwen4_head_rows_q16_kv2(),
            kernels::attention_flash_wide::QWEN4_HEAD_ROWS_ATTENTION.1,
        ),
        // **One rank's key head of Qwen4-35B-A3B's prompt attention on a tensor group** (ADR-0049 amendment of
        // 2026-12-11): the two programs above at eight heads over one key head.
        "attention-flash-wide-q8-kv1" => (
            kernels::attention_flash_wide::write_qwen4_q8_kv1(),
            "attention_flash_wide_q8_kv1_gfx1201_v1.s",
        ),
        "attention-head-rows-q8-kv1" => (
            kernels::attention_flash_wide::write_qwen4_head_rows_q8_kv1(),
            kernels::attention_flash_wide::QWEN4_SHARE_HEAD_ROWS_ATTENTION.1,
        ),
        "attention-flash-wide-h6" => (
            kernels::attention_flash_wide::write_qwen35_share_h6(),
            "attention_flash_wide_h6_gfx1201_v1.s",
        ),
        // **Dense `qwen3`'s prompt attention** (TF-P02-079): the same program at sixteen heads of
        // one hundred and twenty-eight over eight key heads.
        "attention-flash-h128" => (
            kernels::attention_flash_wide::write_qwen3(),
            "attention_flash_h128_gfx1201_v1.s",
        ),
        // **Qwen3-Reranker 4B's prompt attention** (TF-P02-079 slice 4): thirty-two heads of one
        // hundred and twenty-eight over eight key heads.
        // **The routed engine's prompt attention** (ADR-0066 amendment of 2026-11-05): the same
        // program at sixteen heads of one hundred and twenty-eight over sixteen key heads.
        "attention-flash-mha128" => (
            kernels::attention_flash_wide::write_mha128(),
            "attention_flash_mha128_gfx1201_v1.s",
        ),
        "attention-flash-mha128-h4" => (
            kernels::attention_flash_wide::write_mha128_share(4),
            kernels::attention_flash_wide::mha128_share_file(4),
        ),
        "attention-flash-mha128-h8" => (
            kernels::attention_flash_wide::write_mha128_share(8),
            kernels::attention_flash_wide::mha128_share_file(8),
        ),
        "attention-flash-h128x32" => (
            kernels::attention_flash_wide::write_qwen3_32(),
            "attention_flash_h128x32_gfx1201_v1.s",
        ),
        // **One card's share of the reranker's heads** (its group's split cache): sixteen heads over four key heads
        // on a pair's card, eight over two on a group of four's.
        "attention-flash-h128x32-h16" => (
            kernels::attention_flash_wide::write_qwen3_32_share(4),
            kernels::attention_flash_wide::qwen3_32_share_file(4),
        ),
        "attention-flash-h128x32-h8" => (
            kernels::attention_flash_wide::write_qwen3_32_share(2),
            kernels::attention_flash_wide::qwen3_32_share_file(2),
        ),
        "delta-chunked" => (
            kernels::delta_chunked::write(),
            "delta_chunked_gfx1201_v1.s",
        ),
        "delta-wmma" => (kernels::delta_wmma::write(), "delta_wmma_gfx1201_v1.s"),
        "delta-split" => (kernels::delta_split::write(), "delta_split_gfx1201_v1.s"),
        "argmax" => (kernels::argmax::write(), "f32_argmax_gfx1201_v1.s"),
        "argmax-pick" => (
            kernels::argmax::write_pick(),
            "f32_argmax_pick_gfx1201_v1.s",
        ),
        // **A chained greedy step's prologue** (ABI 44 group 41): each row's id from the previous
        // pass's pick word of its seat, and the pass's own selection page armed on the card.
        "chain-ids" => (kernels::chain_ids::write(), "chain_ids_gfx1201_v1.s"),
        // **The words a draft never proposes** (ADR-0016 amendment of 2026-12-16): out of a drafter head's logits.
        "mask-words" => (kernels::mask_words::write(), "f32_mask_words_gfx1201_v1.s"),
        "copy-flat" => (kernels::copy_flat::write(), "copy_flat_gfx1201_v1.s"),
        "prefetch-lines" => (
            kernels::copy_flat::write_prefetch(),
            "prefetch_lines_gfx1201_v1.s",
        ),
        "copy-list" => (kernels::copy_flat::write_list(), "copy_list_gfx1201_v1.s"),
        "exchange-flags" => (
            kernels::exchange_flags::write(),
            "exchange_flags_gfx1201_v1.s",
        ),
        "sync-probe" => (kernels::sync_probe::write(), "sync_probe_gfx1201_v1.s"),
        "vox-ops" => (kernels::vox::write(), "vox_ops_gfx1201_v1.s"),
        "attention-flash-vox-seats" => (
            kernels::attention_flash_wide::write_vox_seats(),
            "attention_flash_vox_seats_gfx1201_v1.s",
        ),
        "attention-flash-vox-bidirectional-seats" => (
            kernels::attention_flash_wide::write_vox_bidirectional_seats(),
            "attention_flash_vox_bidirectional_seats_gfx1201_v1.s",
        ),
        "phases" => (kernels::phases::driver(), "phases_gfx1201_v1.s"),
        "phase-q8-gemm-f16-t1" => (
            kernels::phases::called(kernels::phases::Body::Q8T1),
            kernels::phases::Body::Q8T1.file(),
        ),
        "phase-moe-route-partials-e256" => (
            kernels::phases::called(kernels::phases::Body::RoutePartials),
            kernels::phases::Body::RoutePartials.file(),
        ),
        "phase-moe-route-e256-shared" => (
            kernels::phases::called(kernels::phases::Body::Route),
            kernels::phases::Body::Route.file(),
        ),
        "phase-q4-gemm-f16-experts-glu-t1" => (
            kernels::phases::called(kernels::phases::Body::ExpertsGlu),
            kernels::phases::Body::ExpertsGlu.file(),
        ),
        "phase-q4-gemm-f16-experts-t1" => (
            kernels::phases::called(kernels::phases::Body::ExpertsDown),
            kernels::phases::Body::ExpertsDown.file(),
        ),
        "phase-exchange-flags" => (
            kernels::phases::called(kernels::phases::Body::ExchangeFlags),
            kernels::phases::Body::ExchangeFlags.file(),
        ),
        "phase-stream-norm" => (
            kernels::phases::called(kernels::phases::Body::StreamNorm),
            kernels::phases::Body::StreamNorm.file(),
        ),
        "phase-bf16-gemm-f16-t1" => (
            kernels::phases::called(kernels::phases::Body::Bf16T1),
            kernels::phases::Body::Bf16T1.file(),
        ),
        "phase-conv-causal" => (
            kernels::phases::called(kernels::phases::Body::ConvCausal),
            kernels::phases::Body::ConvCausal.file(),
        ),
        "phase-prefetch-lines" => (
            kernels::phases::called(kernels::phases::Body::Prefetch),
            kernels::phases::Body::Prefetch.file(),
        ),
        "phase-elementwise" => (
            kernels::phases::called(kernels::phases::Body::Elementwise),
            kernels::phases::Body::Elementwise.file(),
        ),
        "copy-columns" => (
            kernels::copy_flat::write_columns(),
            "copy_columns_gfx1201_v1.s",
        ),
        "rotary-half" => (kernels::rotary_half::write(), "rotary_half_gfx1201_v1.s"),
        "rotary-int4" => (kernels::rotary_int4::write(), "rotary_int4_gfx1201_v1.s"),
        "nucleus-sampling" => (kernels::sampling::write(), "nucleus_sampling_gfx1201_v1.s"),
        // **The sampled pick** (ABI 45 group 42): `SampledPickRepr::of_row` on the card.
        "sampled-pick" => (
            kernels::sampled_pick::write(),
            "f32_sampled_pick_gfx1201_v1.s",
        ),
        // **The speculative pick** (ABI 46 group 42): `SpeculativePickRepr::of_row` on the card.
        "speculative-pick" => (
            kernels::speculative_pick::write(),
            "f32_speculative_pick_gfx1201_v1.s",
        ),
        // **The W4A8 int8 expert product** (TF-P02-138 F3a, ADR-0050 amendment of 2026-11-12): the
        // quantizer, the gate-and-up and down products, the combine, and the SiLU the census reads.
        // **The Flash-Next stream engine's own programs** (TF-P02-138 F3b, ADR-0068): the BF16
        // product over f32 rows, the grouped norm, the elementwise family, the n-gram gate and
        // convolution, and the dense attention over a half-precision cache.
        "stream-product-bf16" => (
            kernels::stream::product(),
            "stream_product_bf16_gfx1201_v1.s",
        ),
        "stream-norm" => (kernels::stream::norm(), "stream_norm_gfx1201_v1.s"),
        "stream-ops" => (kernels::stream::ops(), "stream_ops_gfx1201_v1.s"),
        "stream-ple-gate" => (kernels::stream::ple_gate(), "stream_ple_gate_gfx1201_v1.s"),
        "stream-ple-conv" => (kernels::stream::ple_conv(), "stream_ple_conv_gfx1201_v1.s"),
        "stream-attention" => (
            kernels::stream::attention(),
            "stream_attention_gfx1201_v1.s",
        ),
        // **Gemma 4's own programs** (ADR-0016 amendment of 2026-12-02, slice 5); its products are
        // the dense engine's.
        "gemma4-norm" => (kernels::gemma4::norm(), "gemma4_norm_gfx1201_v1.s"),
        "gemma4-norm-wide" => (
            kernels::gemma4::norm_wide(),
            "gemma4_norm_wide_gfx1201_v1.s",
        ),
        "gemma4-head-norm" => (
            kernels::gemma4::head_norm(),
            "gemma4_head_norm_gfx1201_v1.s",
        ),
        // **Muse Glimmer's own block programs** (ADR-0016 amendment of 2026-12-19, kind 18): its norm is Gemma 4's
        // program at its own layout.
        "muse-glimmer-norm" => (
            kernels::gemma4::norm_muse(),
            "muse_glimmer_norm_gfx1201_v1.s",
        ),
        "muse-glimmer-head-norm" => (
            kernels::muse_glimmer::head_norm(),
            "muse_glimmer_head_norm_gfx1201_v1.s",
        ),
        "muse-glimmer-gate" => (
            kernels::muse_glimmer::gate(),
            "muse_glimmer_gate_gfx1201_v1.s",
        ),
        "gemma4-gelu-gate" => (
            kernels::gemma4::gelu_gate(),
            "gemma4_gelu_gate_gfx1201_v1.s",
        ),
        // **Gemma 4's attention on matrix instructions** over every seat of a wave: the sliding and
        // the full layers' programs.
        "gemma4-gather" => (kernels::gemma4::gather(), "gemma4_gather_gfx1201_v1.s"),
        "gemma4-scale-add" => (
            kernels::gemma4::scale_add(),
            "gemma4_scale_add_gfx1201_v1.s",
        ),
        "gemma4-soft-cap" => (
            kernels::graph_transcend::soft_cap(),
            "gemma4_soft_cap_gfx1201_v2.s",
        ),
        "gemma4-interleave" => (
            kernels::gemma4::interleave(),
            "gemma4_interleave_gfx1201_v1.s",
        ),
        "w4a8-quantize" => (kernels::w4a8::quantize(), "w4a8_quantize_gfx1201_v1.s"),
        "w4a8-gate-up" => (kernels::w4a8::gate_up(), "w4a8_gate_up_gfx1201_v1.s"),
        "w4a8-down" => (kernels::w4a8::down(), "w4a8_down_gfx1201_v1.s"),
        "w4a8-combine" => (kernels::w4a8::combine(), "w4a8_combine_gfx1201_v1.s"),
        "w4a8-silu" => (kernels::w4a8::silu_values(), "w4a8_silu_gfx1201_v1.s"),
        "w4a8-gate-up-wmma" => (
            kernels::w4a8::gate_up_wmma(),
            "w4a8_gate_up_wmma_gfx1201_v1.s",
        ),
        "w4a8-down-wmma" => (kernels::w4a8::down_wmma(), "w4a8_down_wmma_gfx1201_v1.s"),
        "w4a8-tile-x" => (kernels::w4a8::tile_x(), "w4a8_tile_x_gfx1201_v1.s"),
        "w4a8-gate-up-wmma16" => (
            kernels::w4a8::gate_up_wmma16(),
            "w4a8_gate_up_wmma16_gfx1201_v1.s",
        ),
        "w4a8-down-wmma16" => (
            kernels::w4a8::down_wmma16(),
            "w4a8_down_wmma16_gfx1201_v1.s",
        ),
        "gemv-q8" => (kernels::gemv::q8(), "q8_gemv_f16_gfx1201_v1.s"),
        "gemv-q4" => (kernels::gemv::q4(), "q4_gemv_f16_gfx1201_v1.s"),
        "gemv-q4-c2" => (kernels::gemv::q4_columns(2), "q4_gemv_f16_c2_gfx1201_v1.s"),
        "gelu-tanh-half" => (
            kernels::activation::gelu_tanh_half(),
            "gelu_tanh_half_gfx1201_v1.s",
        ),
        "half-flat" => (kernels::activation::half_flat(), "half_flat_gfx1201_v1.s"),
        "silu-half-flat-fp8" => (
            kernels::activation::silu_half_flat_fp8(),
            "silu_half_flat_fp8_gfx1201_v1.s",
        ),
        "silu-half-flat" => (
            kernels::activation::silu_half_flat(),
            "silu_half_flat_gfx1201_v1.s",
        ),
        "silu-half-flat-mx" => (
            kernels::activation::silu_half_flat_mx(),
            "silu_half_flat_mx_gfx1201_v1.s",
        ),
        "half-flat-mx" => (
            kernels::activation::half_flat_mx(),
            "half_flat_mx_gfx1201_v1.s",
        ),
        // the gemm-q4 tile over 48 of its 64 tokens, for a decode step of 33 to 48 rows
        "gemm-q4-t48" => (
            kernels::gemm_q4::write_pipelined(3, 2, false, kernels::gemm_q4::WIDE_WAVES, true),
            "q4_gemm_f16_t48_gfx1201_v1.s",
        ),
        "gemm-q4" => (
            kernels::gemm_q4::write_pipelined(4, 2, false, kernels::gemm_q4::WIDE_WAVES, true),
            "q4_gemm_f16_gfx1201_v1.s",
        ),
        // **Hoisted** (`write_pipelined`'s last argument): the single-token form used to wait on each
        // sub-block pair's weights in turn. Issuing the super-block's weights together reads
        // `46.7 us` on the 5120 x 8704 down projection of a two-card Qwen feed-forward where the
        // unhoisted form read `67.9`, and `47.7` against `56.5` on the 8704 x 5120 gate: 526 and
        // 537 GB/s against 443 and 369, every answer bit for bit the same.
        "gemm-q4-t1" => (
            kernels::gemm_q4::write_pipelined(1, 1, true, kernels::gemm_q4::FLAT_WAVES, true),
            "q4_gemm_f16_t1_gfx1201_v1.s",
        ),
        // **A lone decode row's `Q4_K` product** (plan role 23, ADR-0050 amendment of 2026-12-07): one wave a row in
        // a fixed `f32` order, over the flat half row and over token zero of the tile.
        "gemm-q4-lone" => (
            kernels::lone_row_q4k::write(false),
            "q4_lone_row_gfx1201_v1.s",
        ),
        "gemm-q4-lone-c" => (
            kernels::lone_row_q4k::write(true),
            "q4_lone_row_c_gfx1201_v1.s",
        ),
        // The single-token form over token zero of a batched step's tile (speculation phase 2).
        "gemm-q4-t1c" => (
            kernels::gemm_q4::write_tile_column(kernels::gemm_q4::Format::Q4K),
            "q4_gemm_f16_t1c_gfx1201_v1.s",
        ),
        "gemm-q4-t16" => (
            kernels::gemm_q4::write_pipelined(1, 1, false, kernels::gemm_q4::NARROW_WAVES, true),
            "q4_gemm_f16_t16_gfx1201_v1.s",
        ),
        // **The routed experts' products and programs** (ADR-0066, the AMD design note's slice
        // S6): the sixteen-token products over a pass's expert-sorted tiles, each tile reading its
        // own expert's plane, and the router, the sort, the gather and the combine around them.
        "gemm-q4-experts" => (
            kernels::gemm_q4::write_experts(kernels::gemm_q4::Format::Q4K),
            "q4_gemm_f16_experts_gfx1201_v1.s",
        ),
        // **The routed experts' one-row forms** (the decode fusion series): the gate and up fused with their
        // activation, and the down product over each tile's own half row.
        "gemm-q4-experts-glu-t1" => (
            kernels::gemm_q4::write_experts_flat(kernels::gemm_q4::FlatExperts::Glu),
            "q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
        ),
        // **The routed experts' gate and up at the sixteen-token tile, fused with their activation** (a gathered block)
        "gemm-q4-experts-glu" => (
            kernels::gemm_q4::write_experts_glu(),
            "q4_gemm_f16_experts_glu_gfx1201_v1.s",
        ),
        "gemm-q4-experts-t1" => (
            kernels::gemm_q4::write_experts_flat(kernels::gemm_q4::FlatExperts::Down),
            "q4_gemm_f16_experts_t1_gfx1201_v1.s",
        ),
        "gemm-q6-experts" => (
            kernels::gemm_q6::write_experts(),
            "q6_gemm_f16_experts_gfx1201_v1.s",
        ),
        "moe-route" => (kernels::moe::route(), "moe_route_gfx1201_v1.s"),
        "moe-group" => (kernels::moe::group(), "moe_group_gfx1201_v1.s"),
        // **The qwen4exp router and sort** (ADR-0068): 256 experts, the shared expert's gate logit beside them.
        "moe-route-e256-shared" => (
            kernels::moe::route_for(kernels::moe::QWEN4_ROUTE_EXPERTS, true),
            "moe_route_e256_shared_gfx1201_v1.s",
        ),
        "moe-group-e256" => (kernels::moe::group_e256(), "moe_group_e256_gfx1201_v1.s"),
        "moe-route-partials-e256" => (
            kernels::moe::route_partials(),
            "moe_route_partials_e256_gfx1201_v1.s",
        ),
        "moe-route-partials-e256-rows" => (
            kernels::moe::route_partials_rows(),
            "moe_route_partials_e256_rows_gfx1201_v1.s",
        ),
        "moe-gather-half" => (kernels::moe::gather_half(), "moe_gather_half_gfx1201_v1.s"),
        // **The qwen4exp sparse attention's indexer** (ADR-0068 §9): prep, scores and selection.
        "qsa-index-prep" => (kernels::qsa::index_prep(), "qsa_index_prep_gfx1201_v1.s"),
        "qsa-index-scores" => (
            kernels::qsa::index_scores(),
            "qsa_index_scores_gfx1201_v1.s",
        ),
        "qsa-index-select" => (
            kernels::qsa::index_select(),
            "qsa_index_select_gfx1201_v1.s",
        ),
        "moe-combine" => (kernels::moe::combine(), "moe_combine_gfx1201_v1.s"),
        "gemm-q4-t32" => (
            kernels::gemm_q4::write_pipelined(2, 1, false, kernels::gemm_q4::NARROW_WAVES, true),
            "q4_gemm_f16_t32_gfx1201_v1.s",
        ),
        // **The `Q5_K` products, cut at the `Q4_K` shapes** (TF-P02-079): the same program body
        // with the fifth bit placed beside each nibble. See `kernels::gemm_q4::Format`.
        // **The `Q4_0` products** (Gemma 4, ADR-0016 amendment of 2026-12-02, slice 5): the `Q4_K`
        // program body over the file's 18-byte blocks, at the `Q4_K` prompt shapes; a single token
        // is a sixteen-token tile's column. See `kernels::gemm_q4::Format`.
        // the gemm-q4-0 tile over 48 of its 64 tokens, for a decode step of 33 to 48 rows
        "gemm-q4-0-t48" => (
            kernels::gemm_q4::write_q4_0(3, 2, kernels::gemm_q4::WIDE_WAVES),
            "q4_0_gemm_f16_t48_gfx1201_v1.s",
        ),
        "gemm-q4-0" => (
            kernels::gemm_q4::write_q4_0(4, 2, kernels::gemm_q4::WIDE_WAVES),
            "q4_0_gemm_f16_gfx1201_v1.s",
        ),
        // **The `Q4_0` product's 128-token tile** (2026-12-16): its operands staged through local memory, each
        // column the 64-token tile's sums in the same order. See `kernels::gemm_q4_0_blocked`.
        "gemm-q4-0-t128" => (
            kernels::gemm_q4_0_blocked::write(),
            "q4_0_gemm_f16_t128_gfx1201_v1.s",
        ),
        "gemm-q4-0-t32" => (
            kernels::gemm_q4::write_q4_0(2, 1, kernels::gemm_q4::NARROW_WAVES),
            "q4_0_gemm_f16_t32_gfx1201_v1.s",
        ),
        "gemm-q4-0-t16" => (
            kernels::gemm_q4::write_q4_0(1, 1, kernels::gemm_q4::NARROW_WAVES),
            "q4_0_gemm_f16_t16_gfx1201_v1.s",
        ),
        // **A one-row pass's `Q4_0` product** (Gemma 4's decode of one seat): the sixteen-token tile's
        // program whose lanes all read token zero of the lane-major tile, so a row answers the bits the
        // tile answers for its column, without fifteen columns of activation loads.
        "gemm-q4-0-t1c" => (
            kernels::gemm_q4::write_tile_column(kernels::gemm_q4::Format::Q40),
            "q4_0_gemm_f16_t1c_gfx1201_v1.s",
        ),
        // the gemm-q5 tile over 48 of its 64 tokens, for a decode step of 33 to 48 rows
        "gemm-q5-t48" => (
            kernels::gemm_q4::write_q5(3, 1, false, true),
            "q5_gemm_f16_t48_gfx1201_v1.s",
        ),
        "gemm-q5" => (
            kernels::gemm_q4::write_q5(4, 1, false, true),
            "q5_gemm_f16_gfx1201_v1.s",
        ),
        "gemm-q5-t1" => (
            kernels::gemm_q4::write_q5(1, 1, true, false),
            "q5_gemm_f16_t1_gfx1201_v1.s",
        ),
        "gemm-q5-t16" => (
            kernels::gemm_q4::write_q5(1, 1, false, true),
            "q5_gemm_f16_t16_gfx1201_v1.s",
        ),
        "gemm-q5-t32" => (
            kernels::gemm_q4::write_q5(2, 1, false, true),
            "q5_gemm_f16_t32_gfx1201_v1.s",
        ),
        // the gemm-q6 tile over 48 of its 64 tokens, for a decode step of 33 to 48 rows
        "gemm-q6-t48" => (
            kernels::gemm_q6::write(3, 1),
            "q6_gemm_f16_t48_gfx1201_v1.s",
        ),
        "gemm-q6" => (kernels::gemm_q6::write(4, 1), "q6_gemm_f16_gfx1201_v1.s"),
        "gemm-q6-t1" => (kernels::gemm_q6::write(1, 1), "q6_gemm_f16_t1_gfx1201_v1.s"),
        "gemm-q6-t1c" => (
            kernels::gemm_q6::write_tile_column(),
            "q6_gemm_f16_t1c_gfx1201_v1.s",
        ),
        "gemm-q6-t32" => (
            kernels::gemm_q6::write_grouped(2, 1, false, kernels::gemm_q6::NARROW_WAVES),
            "q6_gemm_f16_t32_gfx1201_v1.s",
        ),
        "gemm-q6-t16" => (
            kernels::gemm_q6::write_grouped(1, 1, false, kernels::gemm_q6::NARROW_WAVES),
            "q6_gemm_f16_t16_gfx1201_v1.s",
        ),
        "gemm-nvfp4" => (kernels::gemm_nvfp4::write(4), "nvfp4_gemm_f16_gfx1201_v1.s"),
        "gemm-nvfp4-t1" => (
            kernels::gemm_nvfp4::write(1),
            "nvfp4_gemm_f16_t1_gfx1201_v1.s",
        ),
        "gemm-nvfp4-t32" => (
            kernels::gemm_nvfp4::write(2),
            "nvfp4_gemm_f16_t32_gfx1201_v1.s",
        ),
        "gemm-nvfp4-t16" => (
            kernels::gemm_nvfp4::write_shaped(1, false),
            "nvfp4_gemm_f16_t16_gfx1201_v1.s",
        ),
        // **The MXFP4 products and their activation quantization** (TF-P02-095, ADR-0016
        // amendment of 2026-10-16): the NVFP4 product's four shapes over the 136-byte step.
        "gemm-mxfp4" => (kernels::gemm_mxfp4::write(4), "mxfp4_gemm_f16_gfx1201_v1.s"),
        "gemm-mxfp4-t1" => (
            kernels::gemm_mxfp4::write(1),
            "mxfp4_gemm_f16_t1_gfx1201_v1.s",
        ),
        "gemm-mxfp4-t32" => (
            kernels::gemm_mxfp4_streamed::write_t32(),
            "mxfp4_gemm_f16_t32_gfx1201_v1.s",
        ),
        "gemm-mxfp4-t64-glu" => (
            kernels::gemm_mxfp4_streamed::write_t64_glu(),
            "mxfp4_gemm_f16_t64_glu_gfx1201_v1.s",
        ),
        "gemm-mxfp4-t16" => (
            kernels::gemm_mxfp4::write_t16(),
            "mxfp4_gemm_f16_t16_gfx1201_v1.s",
        ),
        "bf16-rerank" => (kernels::rerank::write(), "bf16_rerank_gfx1201_v1.s"),
        // **The rerank over a resident `Q6_K` head** (TF-P02-104): DSpine's base logits over a
        // quantized target head.
        "q6-rerank" => (kernels::rerank::write_q6(), "q6_rerank_gfx1201_v1.s"),
        "gemm-mxfp4-t16-glu" => (
            kernels::gemm_mxfp4::write_tile_pipelined_glu(),
            "mxfp4_gemm_f16_t16_glu_gfx1201_v1.s",
        ),
        "gemm-mxfp4-t256" => (
            kernels::gemm_mxfp4::write_shared(),
            "mxfp4_gemm_f16_t256_gfx1201_v1.s",
        ),
        // **The NVFP4 prompt product with the weights unpacked once for 256 tokens** (TF-P02-139):
        // the MXFP4 shared-unpack product over NVFP4's step, the wide product's bits.
        "gemm-nvfp4-t256" => (
            kernels::gemm_nvfp4::write_shared(),
            "nvfp4_gemm_f16_t256_gfx1201_v1.s",
        ),
        "gemm-mxfp4-t48" => (
            kernels::gemm_mxfp4::write_t48(),
            "mxfp4_gemm_f16_t48_gfx1201_v1.s",
        ),
        "gemm-mxfp4-t64" => (
            kernels::gemm_mxfp4_streamed::write_t64(),
            "mxfp4_gemm_f16_t64_gfx1201_v1.s",
        ),
        "gemm-mxfp4-t256-glu" => (
            kernels::gemm_mxfp4::write_glu(),
            "mxfp4_gemm_f16_t256_glu_gfx1201_v1.s",
        ),
        "mx-quantize-half" => (
            kernels::mx_quantize::write(),
            "mx_quantize_half_gfx1201_v1.s",
        ),
        "fp8-quantize-half" => (
            kernels::mx_quantize::write_fp8(),
            "fp8_quantize_half_gfx1201_v1.s",
        ),
        "prefill-half-mx" => (
            kernels::mx_quantize::write_prefill_half_mx(),
            "prefill_half_mx_gfx1201_v1.s",
        ),
        "silu-half-mx" => (
            kernels::mx_quantize::write_silu_half_mx(),
            "silu_half_mx_gfx1201_v1.s",
        ),
        // The FP8 path's cost probe for the S4 decision; its answers are not a product's.
        "gemm-mxfp4-fp8-probe" => (
            kernels::gemm_mxfp4::write_fp8_cost_probe(4),
            "mxfp4_fp8_cost_probe_gfx1201_v1.s",
        ),
        // The BF16 head of the same profile, and its BF16 embedding.
        "gemm-bf16" => (kernels::gemm_bf16::write(4), "bf16_gemm_f16_gfx1201_v1.s"),
        "gemm-bf16-t1" => (
            kernels::gemm_bf16::write(1),
            "bf16_gemm_f16_t1_gfx1201_v1.s",
        ),
        "gemm-bf16-t32" => (
            kernels::gemm_bf16::write(2),
            "bf16_gemm_f16_t32_gfx1201_v1.s",
        ),
        "gemm-bf16-t16" => (
            kernels::gemm_bf16::write_shaped(1, false),
            "bf16_gemm_f16_t16_gfx1201_v1.s",
        ),
        // **The `F16` products** (Gemma 4's per-layer projection, ADR-0016 amendment of
        // 2026-12-02, slice 5): the BF16 program body over a row-major half-precision plane.
        "gemm-f16" => (
            kernels::gemm_bf16::write_f16(4),
            "f16_gemm_f16_gfx1201_v1.s",
        ),
        "gemm-f16-t32" => (
            kernels::gemm_bf16::write_f16(2),
            "f16_gemm_f16_t32_gfx1201_v1.s",
        ),
        // (its operands staged through local memory, each column the unblocked tile's: the second series of 2026-12-16)
        "gemm-f16-t128" => (
            kernels::gemm_f16_blocked::write(),
            "f16_gemm_f16_t128_gfx1201_v1.s",
        ),
        "gemm-f16-t16" => (
            kernels::gemm_bf16::write_f16(1),
            "f16_gemm_f16_t16_gfx1201_v1.s",
        ),
        "embed-gather-bf16" => (
            kernels::embed_bf16::write(),
            "embed_gather_bf16_gfx1201_v1.s",
        ),
        "embed-gather-q8" => (kernels::embed_q8::write(), "embed_gather_q8_gfx1201_v1.s"),
        // **The `Q6_K` gather** (TF-P02-079): dense `qwen3`'s tied embedding, interleaved.
        // **The interleaved `Q4_K` gather**: the stock Qwen 3.8 27B `Q4_K_M` embedding (code 7).
        "embed-gather-q4" => (kernels::embed_q4::write(), "embed_gather_q4_gfx1201_v1.s"),
        "embed-gather-q5" => (kernels::embed_q5::write(), "embed_gather_q5_gfx1201_v1.s"),
        "embed-gather-q6" => (kernels::embed_q6::write(), "embed_gather_q6_gfx1201_v1.s"),
        "gemm-q8" => (
            kernels::gemm_q8::write_hoisted_grouped(
                8,
                1,
                false,
                true,
                kernels::gemm_q8::WIDE_WAVES,
            ),
            "q8_gemm_f16_gfx1201_v1.s",
        ),
        "gemm-q8-t1" => (
            kernels::gemm_q8::write_hoisted(1, 1, true, true),
            "q8_gemm_f16_t1_gfx1201_v1.s",
        ),
        // **The one-token form with its next stage's loads in flight** (2026-12-18): a second program the backend launches
        // for the planes its table names (`kernels::product::Q8_T1_AHEAD`), the same bits.
        "gemm-q8-t1-ahead" => (
            kernels::gemm_q8::write_flat_ahead(),
            "q8_gemm_f16_t1_ahead_gfx1201_v1.s",
        ),
        "gemm-q8-t16" => (
            kernels::gemm_q8::write_hoisted(1, 1, false, true),
            "q8_gemm_f16_t16_gfx1201_v1.s",
        ),
        // **Hoisted too** (TF-P02-021, eight clients): a speculative verify pass of eight seats is
        // thirty-two rows, and the unhoisted tile read `187 GB/s` there against the hoisted
        // sixteen-token tile's `305` (per-dispatch timing). Two token tiles hold two banks.
        "gemm-q8-t32" => (
            kernels::gemm_q8::write_hoisted(2, 1, false, true),
            "q8_gemm_f16_t32_gfx1201_v1.s",
        ),
        // **The tensor-graph programs** (TF-P02-080 S6): eight, a separate list in the backend
        // (`emitter::graph_program::GraphKernel`), loaded into each graph load's own code buffer.
        "graph-conv-pointwise" => (
            kernels::graph_conv::pointwise(),
            "graph_conv_pointwise_gfx1201_v1.s",
        ),
        "graph-conv-pointwise-narrow" => (
            kernels::graph_conv::pointwise_narrow(),
            "graph_conv_pointwise_narrow_gfx1201_v1.s",
        ),
        "graph-conv-depthwise3" => (
            kernels::graph_conv::depthwise3(),
            "graph_conv_depthwise3_gfx1201_v1.s",
        ),
        "graph-conv-direct" => (
            kernels::graph_conv::direct(),
            "graph_conv_direct_gfx1201_v1.s",
        ),
        "graph-maxpool" => (kernels::graph_pool::maxpool(), "graph_maxpool_gfx1201_v1.s"),
        "graph-resize-nearest" => (
            kernels::graph_gather::resize_nearest(),
            "graph_resize_nearest_gfx1201_v1.s",
        ),
        // The linear Resize (ADR-0045 amendment of 2026-12-01, profile version 8).
        "graph-resize-linear" => (
            kernels::graph_resize_linear::write(),
            "graph_resize_linear_gfx1201_v1.s",
        ),
        "graph-add" => (kernels::graph_gather::add(), "graph_add_gfx1201_v1.s"),
        "graph-unary" => (kernels::graph_unary::write(), "graph_unary_gfx1201_v1.s"),
        // Profile version 3 (BatchNormalization, GlobalAveragePool, ConvTranspose).
        "graph-batchnorm" => (
            kernels::graph_unary::batchnorm(),
            "graph_batchnorm_gfx1201_v1.s",
        ),
        "graph-global-average-pool" => (
            kernels::graph_pool::global_average_pool(),
            "graph_global_average_pool_gfx1201_v1.s",
        ),
        "graph-conv-transpose" => (
            kernels::graph_conv::transpose(),
            "graph_conv_transpose_gfx1201_v1.s",
        ),
        // Profile version 4 (Softmax-11 and MatMul-9; the other entries ride on existing programs).
        "graph-softmax" => (kernels::graph_math::softmax(), "graph_softmax_gfx1201_v1.s"),
        // **The Piper VITS voice's programs** (TF-P02-082, ABI 35 group 34): six, a separate list in
        // the backend (`emitter::vits_program::VitsKernel`), loaded into each voice's own code buffer.
        "vits-conv" => (kernels::vits::conv(), "vits_conv_gfx1201_v1.s"),
        "vits-conv-transpose" => (
            kernels::vits::conv_transpose(),
            "vits_conv_transpose_gfx1201_v1.s",
        ),
        "vits-layer-norm" => (kernels::vits::layer_norm(), "vits_layer_norm_gfx1201_v1.s"),
        "vits-pointwise" => (kernels::vits::pointwise(), "vits_pointwise_gfx1201_v1.s"),
        "vits-attention" => (kernels::vits::attention(), "vits_attention_gfx1201_v1.s"),
        "vits-spline" => (kernels::vits::spline(), "vits_spline_gfx1201_v1.s"),
        "graph-matmul" => (kernels::graph_math::matmul(), "graph_matmul_gfx1201_v1.s"),
        // Profile version 6 (Supertonic-3): the transcendental operators, Where and the depthwise Conv of
        // any kernel and dilation (the other entries ride on existing programs).
        "graph-transcend" => (
            kernels::graph_transcend::write(),
            "graph_transcend_gfx1201_v1.s",
        ),
        "graph-where" => (
            kernels::graph_gather::where_select(),
            "graph_where_gfx1201_v1.s",
        ),
        "graph-conv-depthwise" => (
            kernels::graph_conv::depthwise(),
            "graph_conv_depthwise_gfx1201_v1.s",
        ),
        "graph-conv-pointwise-tile" => (
            kernels::graph_conv::pointwise_tiled(),
            "graph_conv_pointwise_tile_gfx1201_v1.s",
        ),
        // **The post-norm cross-encoder's own programs** (ADR-0043 amendment of 2026-12-01, the AMD
        // levers of 2026-12-02): its product in two tiles of the same sums, its attention and its
        // LayerNorm.
        "post-norm-linear-narrow" => (
            kernels::post_norm::write_linear(kernels::post_norm::LINEAR_NARROW),
            "post_norm_linear_narrow_gfx1201_v1.s",
        ),
        "post-norm-attention" => (
            kernels::post_norm::write_attention(),
            "post_norm_attention_gfx1201_v1.s",
        ),
        "post-norm-linear-scalar" => (
            kernels::post_norm::write_linear_scalar(),
            "post_norm_linear_scalar_gfx1201_v1.s",
        ),
        "post-norm-layer-norm" => (
            kernels::post_norm::write_layer_norm(),
            "post_norm_layer_norm_gfx1201_v1.s",
        ),
        // The patch matrix of a group-one Conv, read by the tiled product (the YOLOX lowering of TF-P02-080).
        "graph-conv-direct-tile" => (
            kernels::graph_conv::direct_tile(),
            "graph_conv_direct_tile_gfx1201_v1.s",
        ),
        "graph-conv-direct-tile-narrow" => (
            kernels::graph_conv::direct_tile_narrow(),
            "graph_conv_direct_tile_narrow_gfx1201_v1.s",
        ),
        "graph-conv-direct-tile-strided" => (
            kernels::graph_conv::direct_tile_strided(),
            "graph_conv_direct_tile_strided_gfx1201_v1.s",
        ),
        "graph-conv-direct-tile-strided-narrow" => (
            kernels::graph_conv::direct_tile_strided_narrow(),
            "graph_conv_direct_tile_strided_narrow_gfx1201_v1.s",
        ),
        "graph-conv-patches" => (
            kernels::graph_conv::patches(),
            "graph_conv_patches_gfx1201_v1.s",
        ),
        // Profile version 7 (Supertonic-3's structural operators): the embedding lookup and LayerNormalization (Expand,
        // Tile, Pad and the constant list ride on the strided copy, the float fill on the unary program, ReduceSum on the
        // row sum of the average pool).
        "graph-embedding" => (
            kernels::graph_gather::embedding(),
            "graph_embedding_gfx1201_v1.s",
        ),
        // The elementwise chain (TF-P02-082 performance slice): consecutive Add/Mul/Sub/Div nodes in one dispatch.
        "graph-chain" => (kernels::graph_gather::chain(), "graph_chain_gfx1201_v1.s"),
        // The tiled Transpose of the last two axes (TF-P02-082 performance slice).
        "graph-transpose-tile" => (
            kernels::graph_gather::transpose_tile(),
            "graph_transpose_tile_gfx1201_v1.s",
        ),
        // ArgMax-11 and ReduceMax-11 over the last axis (TF-P02-104, ADR-0045 amendment of 2026-11-04).
        "graph-row-pick" => (
            kernels::graph_math::row_pick(),
            "graph_row_pick_gfx1201_v1.s",
        ),
        "graph-layernorm" => (
            kernels::graph_math::layernorm(),
            "graph_layernorm_gfx1201_v1.s",
        ),
        // **The Whisper engine's programs** (TF-P02-129, ADR-0060).
        "whisper-gemm-w4x4" => (
            kernels::whisper::write_gemm(4, 4),
            "whisper_gemm_w4x4_gfx1201_v1.s",
        ),
        "whisper-gemm-w4x1" => (
            kernels::whisper::write_gemm(4, 1),
            "whisper_gemm_w4x1_gfx1201_v1.s",
        ),
        "whisper-gemm-w1x1s8" => (
            kernels::whisper::write_gemm_staged(1, 1, kernels::whisper::GEMM_DECODE_STEPS),
            "whisper_gemm_w1x1s8_gfx1201_v1.s",
        ),
        "whisper-layer-norm" => (
            kernels::whisper::write_layer_norm(),
            "whisper_layer_norm_gfx1201_v1.s",
        ),
        "whisper-attention" => (
            kernels::whisper::write_attention(),
            "whisper_attention_gfx1201_v1.s",
        ),
        "whisper-embed" => (
            kernels::whisper::write_embed(),
            "whisper_embed_gfx1201_v1.s",
        ),
        "whisper-kv-store" => (
            kernels::whisper::write_kv_store(),
            "whisper_kv_store_gfx1201_v1.s",
        ),
        "whisper-flash" => (
            kernels::whisper::write_flash(),
            "whisper_flash_gfx1201_v1.s",
        ),
        // **The vision tower's programs** (ADR-0065), in the same list: the flash attention over
        // heads padded to 80 and the rotary by a host table.
        "whisper-flash-d80" => (
            kernels::whisper::write_flash_d80(),
            "whisper_flash_d80_gfx1201_v1.s",
        ),
        "whisper-rotary-table" => (
            kernels::whisper::write_rotary_table(),
            "whisper_rotary_table_gfx1201_v1.s",
        ),
        "graph-copy-strided" => (
            kernels::graph_gather::copy_strided(),
            "graph_copy_strided_gfx1201_v1.s",
        ),
        "attention-wide" => (
            kernels::recurrence::attention_wide(),
            "attention_wide_gfx1201_v1.s",
        ),
        "attention-wide-indexed" => (
            kernels::recurrence::attention_wide_indexed(),
            "attention_wide_indexed_gfx1201_v1.s",
        ),
        "attention-wide-indexed-kv1" => (
            kernels::recurrence::attention_wide_indexed_kv1(),
            "attention_wide_indexed_kv1_gfx1201_v1.s",
        ),
        // **One sequence slice of a tensor-parallel grid** (ADR-0049 slice S24-8): the decode and
        // verify scan, the prompt attention at a key-head group of four, two or one key heads, and
        // the merge of the slices' records.
        "attention-wide-grid" => (
            kernels::recurrence::attention_wide_grid(),
            "attention_wide_grid_gfx1201_v1.s",
        ),
        "attention-flash-wide-grid" => (
            kernels::attention_flash_wide::write_qwen35_grid(4),
            kernels::attention_flash_wide::qwen35_grid_file(4),
        ),
        "attention-flash-wide-grid-h12" => (
            kernels::attention_flash_wide::write_qwen35_grid(2),
            kernels::attention_flash_wide::qwen35_grid_file(2),
        ),
        "attention-flash-wide-grid-h6" => (
            kernels::attention_flash_wide::write_qwen35_grid(1),
            kernels::attention_flash_wide::qwen35_grid_file(1),
        ),
        "attention-grid-merge" => (
            kernels::attention_grid_merge::write(),
            "attention_grid_merge_gfx1201_v1.s",
        ),
        "attention-wide-narrow" => (
            kernels::recurrence::attention_wide_narrow(),
            "attention_wide_int4k_fp8v_gfx1201_v1.s",
        ),
        // The hybrid engine's verify pass: a seat's run of rows over its cache once (TF-P02-021).
        "attention-wide-rows" => (
            kernels::attention_wide_rows::write(),
            "attention_wide_rows_gfx1201_v1.s",
        ),
        "attention-wide-tiled" => (
            kernels::recurrence::attention_wide_tiled(),
            "attention_wide_tiled_gfx1201_v1.s",
        ),
        // **The MLX affine family** (TF-P02-079, ADR-0016 amendment of 2026-10-07): a product per
        // width and shape and one gather, named in `kernels::mlx_affine::PRODUCTS`.
        // **VoxCPM2's `Q4_K` step products** (ADR-0071 amendment of 2026-12-18): one a shape, named in
        // `kernels::q4k_step::PRODUCTS`. Muse Glimmer's per-token INT8 products (ADR-0050 amendment of 2026-12-19),
        // named in `kernels::q4k_int8::PRODUCTS`, and NemoChonk Nano's prompt products (ADR-0050 amendment of 2026-12-23),
        // named in `kernels::nano_int8::PRODUCTS`.
        other => {
            return kernels::q4k_step::source(other)
                .or_else(|| kernels::q4k_int8::source(other))
                .or_else(|| kernels::nano_int8::source(other))
                .or_else(|| kernels::nano_live::source(other))
                .or_else(|| kernels::nano_picked::source(other))
                .or_else(|| kernels::mlx_affine::source(other));
        }
    })
}

/// Every kernel this tool writes, paired with the emitter module that carries its assembled bytes.
///
/// **The pairing is the point.** A source that reproduces from this tool proves only that the text
/// is what the tool would write; it says nothing about the program the backend actually dispatches,
/// which is the constant in the emitter. Those two drifted apart once: the decode attention gained a
/// slice-aware prologue, the source reproduced, and the emitter kept an assembly whose batching
/// shift ran *before* the slice bits were removed from the workgroup identifier. Every head above
/// the thirty-second then addressed another sequence's cache and stored its answer past the end of
/// the attention buffer. It measured within a percent of the correct kernel and answered wrongly at
/// every depth that cuts a head into more than one slice, so a whole round of long-context numbers
/// had to be thrown away. `--check` proves both halves now.
const EVERY: &[(&str, &str)] = &[
    ("rms-row", "rms_row"),
    ("rms-rows", "rms_rows"),
    ("rms-row-sigmoid", "rms_row_sigmoid"),
    ("rms-rows-sigmoid", "rms_rows_sigmoid"),
    ("rms-row-wide", "rms_row_wide"),
    ("l2-row", "l2_row"),
    ("elementwise", "elementwise"),
    ("sigmoid-gate-half-mx", "sigmoid_gate_half_mx"),
    ("head-norm-rotary-fp8", "head_norm_rotary_fp8"),
    ("copy-flat", "copy_flat"),
    ("prefetch-lines", "prefetch_lines"),
    ("copy-list", "copy_list"),
    ("copy-columns", "copy_columns"),
    ("exchange-flags", "exchange_flags"),
    ("sync-probe", "sync_probe"),
    ("vox-ops", "vox_ops"),
    ("attention-flash-vox-seats", "attention_flash_vox_seats"),
    (
        "attention-flash-vox-bidirectional-seats",
        "attention_flash_vox_bidirectional_seats",
    ),
    ("phases", "phases"),
    ("phase-q8-gemm-f16-t1", "phase_q8_gemm_f16_t1"),
    (
        "phase-moe-route-partials-e256",
        "phase_moe_route_partials_e256",
    ),
    ("phase-moe-route-e256-shared", "phase_moe_route_e256_shared"),
    (
        "phase-q4-gemm-f16-experts-glu-t1",
        "phase_q4_gemm_f16_experts_glu_t1",
    ),
    (
        "phase-q4-gemm-f16-experts-t1",
        "phase_q4_gemm_f16_experts_t1",
    ),
    ("phase-exchange-flags", "phase_exchange_flags"),
    ("phase-stream-norm", "phase_stream_norm"),
    ("phase-bf16-gemm-f16-t1", "phase_bf16_gemm_f16_t1"),
    ("phase-conv-causal", "phase_conv_causal"),
    ("phase-prefetch-lines", "phase_prefetch_lines"),
    ("phase-elementwise", "phase_elementwise"),
    ("rotary-half", "rotary_half"),
    ("rotary-int4", "rotary_int4"),
    ("rotary-partial", "rotary_partial"),
    ("rotary-imrope", "rotary_imrope"),
    ("head-norm-rotary", "head_norm_rotary"),
    ("head-norm-rotary-rows", "head_norm_rotary_rows"),
    ("rotary-pairs-table", "rotary_pairs_table"),
    ("row-mean", "row_mean"),
    ("kv-append-batched-512", "kv_append_batched_512"),
    (
        "kv-append-batched-512-indexed",
        "kv_append_batched_512_indexed",
    ),
    (
        "kv-append-batched-256-indexed",
        "kv_append_batched_256_indexed",
    ),
    ("kv-append-batched-2048", "kv_append_batched_2048"),
    ("kv-append-batched-256", "kv_append_batched_256"),
    (
        "attention-flash-h64x32-bidirectional",
        "attention_flash_h64x32_bidirectional",
    ),
    ("attention-flash-dflash", "attention_flash_dflash"),
    ("dflash-conv", "dflash_conv"),
    ("attention-flash-dspine", "attention_flash_dspine"),
    (
        "attention-flash-dspine-seats",
        "attention_flash_dspine_seats",
    ),
    (
        "attention-flash-gemma4-dflash-sliding-seats",
        "attention_flash_gemma4_dflash_sliding_seats",
    ),
    (
        "attention-flash-gemma4-dflash-full-seats",
        "attention_flash_gemma4_dflash_full_seats",
    ),
    (
        "attention-flash-gemma4-dflash-rank-sliding-seats",
        "attention_flash_gemma4_dflash_rank_sliding_seats",
    ),
    (
        "attention-flash-gemma4-dflash-rank-full-seats",
        "attention_flash_gemma4_dflash_rank_full_seats",
    ),
    (
        "attention-flash-gemma4-dflash12b-sliding-seats",
        "attention_flash_gemma4_dflash12b_sliding_seats",
    ),
    (
        "attention-flash-gemma4-dflash12b-full-seats",
        "attention_flash_gemma4_dflash12b_full_seats",
    ),
    (
        "attention-flash-gemma4-dflash12b-rank-sliding-seats",
        "attention_flash_gemma4_dflash12b_rank_sliding_seats",
    ),
    (
        "attention-flash-gemma4-dflash12b-rank-full-seats",
        "attention_flash_gemma4_dflash12b_rank_full_seats",
    ),
    (
        "attention-flash-muse-dflash-seats",
        "attention_flash_muse_dflash_seats",
    ),
    (
        "attention-flash-muse-dflash-rank-seats",
        "attention_flash_muse_dflash_rank_seats",
    ),
    (
        "attention-flash-dspine-seats-h16",
        "attention_flash_dspine_seats_h16",
    ),
    (
        "attention-flash-dspine-seats-h8",
        "attention_flash_dspine_seats_h8",
    ),
    (
        "attention-flash-qwen4-dflash-sliding-seats",
        "attention_flash_qwen4_dflash_sliding_seats",
    ),
    (
        "attention-flash-qwen4-dflash-rank-sliding-seats",
        "attention_flash_qwen4_dflash_rank_sliding_seats",
    ),
    ("dspine-rank-sum", "dspine_rank_sum"),
    ("dspine-row-scale", "dspine_row_scale"),
    ("dspine-message", "dspine_message"),
    ("dspine-finish", "dspine_finish"),
    ("dspine-resolve", "dspine_resolve"),
    ("top16", "f32_top16"),
    ("conv-causal", "conv_causal"),
    ("kv-append-batched", "kv_append_batched"),
    ("kv-append-batched-int4", "kv_append_batched_int4_keys"),
    (
        "kv-append-batched-int4-fp8v",
        "kv_append_batched_int4_keys_fp8_values",
    ),
    ("nano-delta", "nano_delta"),
    ("nano-int8-quantize", "nano_int8_quantize"),
    ("nano-int8-q8", "nano_int8_q8"),
    ("nano-int8-q8-up", "nano_int8_q8_up"),
    ("nano-int8-mxfp4", "nano_int8_mxfp4"),
    ("nano-int8-mxfp4-up", "nano_int8_mxfp4_up"),
    ("nano-int8-q6k", "nano_int8_q6k"),
    ("nano-int8-q6k-up", "nano_int8_q6k_up"),
    ("nano-int8-q5k", "nano_int8_q5k"),
    ("nano-int8-q5k-up", "nano_int8_q5k_up"),
    ("nano-int8-q4k", "nano_int8_q4k"),
    ("nano-int8-q4k-up", "nano_int8_q4k_up"),
    ("nano-int8-iq4xs", "nano_int8_iq4xs"),
    ("nano-int8-iq4xs-up", "nano_int8_iq4xs_up"),
    ("nano-int8-iq3s", "nano_int8_iq3s"),
    ("nano-int8-iq3xxs", "nano_int8_iq3xxs"),
    ("nano-int8-iq2s", "nano_int8_iq2s"),
    ("nano-int8-iq2xs", "nano_int8_iq2xs"),
    ("nano-int8-iq2xs-up", "nano_int8_iq2xs_up"),
    ("nano-int8-iq2xxs", "nano_int8_iq2xxs"),
    ("nano-int8-iq2xxs-up", "nano_int8_iq2xxs_up"),
    ("nano-int8-iq1s", "nano_int8_iq1s"),
    ("nano-int16-quantize", "nano_int16_quantize"),
    ("nano-int16-q8", "nano_int16_q8"),
    ("nano-int16-q8-up", "nano_int16_q8_up"),
    ("nano-int16-mxfp4", "nano_int16_mxfp4"),
    ("nano-int16-mxfp4-up", "nano_int16_mxfp4_up"),
    ("nano-int8-mxfp4-turned", "nano_int8_mxfp4_turned"),
    ("nano-int16-mxfp4-live", "nano_int16_mxfp4_live"),
    ("nano-int16-mxfp4-picked", "nano_int16_mxfp4_picked"),
    ("nano-int16-q6k", "nano_int16_q6k"),
    ("nano-int16-q6k-up", "nano_int16_q6k_up"),
    ("nano-int16-q5k", "nano_int16_q5k"),
    ("nano-int16-q5k-up", "nano_int16_q5k_up"),
    ("nano-int16-q4k", "nano_int16_q4k"),
    ("nano-int16-q4k-up", "nano_int16_q4k_up"),
    ("nano-int16-iq4xs", "nano_int16_iq4xs"),
    ("nano-int16-iq4xs-up", "nano_int16_iq4xs_up"),
    ("nano-int16-iq3s", "nano_int16_iq3s"),
    ("nano-int16-iq3xxs", "nano_int16_iq3xxs"),
    ("nano-int16-iq2s", "nano_int16_iq2s"),
    ("nano-int16-iq2xs", "nano_int16_iq2xs"),
    ("nano-int16-iq2xs-up", "nano_int16_iq2xs_up"),
    ("nano-int16-iq2xxs", "nano_int16_iq2xxs"),
    ("nano-int16-iq2xxs-up", "nano_int16_iq2xxs_up"),
    ("nano-int16-iq1s", "nano_int16_iq1s"),
    ("nano-rows-visit", "nano_rows_visit"),
    ("nano-rows-combine", "nano_rows_combine"),
    ("nano-rows-join", "nano_rows_join"),
    ("nano-rows-mix", "nano_rows_mix"),
    ("nano-rows-fold", "nano_rows_fold"),
    ("nano-tower-norm", "nano_tower_norm"),
    ("nano-tower-norm-rows", "nano_tower_norm_rows"),
    ("nano-tower-turn", "nano_tower_turn"),
    ("nano-tower-attend", "nano_tower_attend"),
    ("nano-tower-gate", "nano_tower_gate"),
    ("nano-tower-gelu", "nano_tower_gelu"),
    ("nano-tower-merge", "nano_tower_merge"),
    ("nano-tower-lines", "nano_tower_lines"),
    ("nano-tower-probe", "nano_tower_probe"),
    ("nano-sample-peak", "nano_sample_peak"),
    ("nano-sample-mass", "nano_sample_mass"),
    ("nano-sample-draw", "nano_sample_draw"),
    ("nano-sample-send", "nano_sample_send"),
    ("nano-pick-peaks", "nano_pick_peaks"),
    ("nano-pick-greedy", "nano_pick_greedy"),
    ("nano-step-route", "nano_step_route"),
    ("nano-step-rates", "nano_step_rates"),
    ("nano-step-store", "nano_step_store"),
    ("nano-lone-visit", "nano_lone_visit"),
    ("nano-lone-combine", "nano_lone_combine"),
    ("nano-step-visit", "nano_step_visit"),
    ("nano-step-combine", "nano_step_combine"),
    ("nano-step-mix", "nano_step_mix"),
    ("nano-step-delta", "nano_step_delta"),
    ("nano-step-norm", "nano_step_norm"),
    ("nano-step-order", "nano_step_order"),
    ("nano-step-gather", "nano_step_gather"),
    ("nano-step-embed-q8", "nano_step_embed_q8"),
    ("nano-step-embed-q4k", "nano_step_embed_q4k"),
    ("nano-step-embed-q5k", "nano_step_embed_q5k"),
    ("nano-step-embed-q6k", "nano_step_embed_q6k"),
    ("nano-step-embed-bf16", "nano_step_embed_bf16"),
    ("nano-sparse-norm", "nano_sparse_norm"),
    ("nano-sparse-turn", "nano_sparse_turn"),
    ("nano-sparse-scores", "nano_sparse_scores"),
    ("nano-bf16-product", "nano_bf16_product"),
    ("nano-bf16-grouped", "nano_bf16_grouped"),
    ("nano-bf16-grouped-up", "nano_bf16_grouped_up"),
    ("nano-bf16-expert", "nano_bf16_expert"),
    ("nano-bf16-expert-up", "nano_bf16_expert_up"),
    ("nano-sparse-seek", "nano_sparse_seek"),
    ("nano-sparse-match", "nano_sparse_match"),
    ("nano-sparse-weigh", "nano_sparse_weigh"),
    ("nano-sparse-gather", "nano_sparse_gather"),
    ("nano-sparse-select", "nano_sparse_select"),
    ("nano-sparse-dots", "nano_sparse_dots"),
    ("nano-sparse-shares", "nano_sparse_shares"),
    ("nano-sparse-sums", "nano_sparse_sums"),
    ("nano-sparse-join", "nano_sparse_join"),
    ("nano-head-join", "nano_head_join"),
    ("nano-head-kept", "nano_head_kept"),
    ("nano-unsure-mix", "nano_unsure_mix"),
    ("nano-unsure-delta", "nano_unsure_delta"),
    ("nano-coarse-codes", "nano_coarse_codes"),
    ("nano-coarse-ranks", "nano_coarse_ranks"),
    ("nano-coarse-list", "nano_coarse_list"),
    ("nano-coarse-rows", "nano_coarse_rows"),
    ("nano-coarse-pick", "nano_coarse_pick"),
    ("nano-product", "nano_product"),
    ("nano-grid-product", "nano_grid_product"),
    ("nano-book-product", "nano_book_product"),
    ("nano-product-tiles", "nano_product_tiles"),
    ("nano-expert-tiles", "nano_expert_tiles"),
    ("nano-wide-tiles", "nano_wide_tiles"),
    ("delta-rule", "delta_rule"),
    ("delta-rule-sigmoid", "delta_rule_sigmoid"),
    ("delta-rule-f16", "delta_rule_f16"),
    ("attention-wide", "attention_wide"),
    ("attention-wide-indexed", "attention_wide_indexed"),
    ("attention-wide-indexed-kv1", "attention_wide_indexed_kv1"),
    ("attention-wide-grid", "attention_wide_grid"),
    ("attention-flash-wide-grid", "attention_flash_wide_grid"),
    (
        "attention-flash-wide-grid-h12",
        "attention_flash_wide_grid_h12",
    ),
    (
        "attention-flash-wide-grid-h6",
        "attention_flash_wide_grid_h6",
    ),
    ("attention-grid-merge", "attention_grid_merge"),
    (
        "attention-wide-narrow",
        "attention_wide_int4_keys_fp8_values",
    ),
    ("attention-wide-tiled", "attention_wide_tiled"),
    ("attention-wide-rows", "attention_wide_rows"),
    ("gemm-q8", "q8_gemm_f16"),
    ("gemm-q4", "q4_gemm_f16"),
    ("gemm-q4-t48", "q4_gemm_f16_t48"),
    ("gemm-q6", "q6_gemm_f16"),
    ("gemm-q6-t48", "q6_gemm_f16_t48"),
    ("gemm-q5", "q5_gemm_f16"),
    ("gemm-q5-t48", "q5_gemm_f16_t48"),
    ("gemm-q4-0", "q4_0_gemm_f16"),
    ("gemm-q4-0-t48", "q4_0_gemm_f16_t48"),
    ("gemm-q4-0-t128", "q4_0_gemm_f16_t128"),
    ("gemm-q4-0-t32", "q4_0_gemm_f16_t32"),
    ("gemm-q4-0-t16", "q4_0_gemm_f16_t16"),
    ("gemm-q4-0-t1c", "q4_0_gemm_f16_t1c"),
    ("gemm-q5-t1", "q5_gemm_f16_t1"),
    ("gemm-q5-t16", "q5_gemm_f16_t16"),
    ("gemm-q5-t32", "q5_gemm_f16_t32"),
    ("attention-flash", "attention_flash"),
    ("attention-flash-int4", "attention_flash_int4_keys"),
    (
        "attention-flash-fp8k-fp8v",
        "attention_flash_fp8_keys_fp8_values",
    ),
    (
        "attention-flash-int4-fp8v",
        "attention_flash_int4_keys_fp8_values",
    ),
    (
        "attention-flash-gemma-sliding",
        "attention_flash_gemma_sliding",
    ),
    ("attention-flash-gemma-full", "attention_flash_gemma_full"),
    ("attention-flash-wide", "attention_flash_wide"),
    ("attention-flash-h128", "attention_flash_h128"),
    ("attention-flash-h128x32", "attention_flash_h128x32"),
    ("attention-flash-h128x32-h16", "attention_flash_h128x32_h16"),
    ("attention-flash-h128x32-h8", "attention_flash_h128x32_h8"),
    ("attention-flash-mha128", "attention_flash_mha128"),
    ("attention-flash-mha128-h4", "attention_flash_mha128_h4"),
    ("attention-flash-mha128-h8", "attention_flash_mha128_h8"),
    ("attention-flash-wide-h12", "attention_flash_wide_h12"),
    ("attention-flash-wide-h6", "attention_flash_wide_h6"),
    ("attention-flash-wide-q8", "attention_flash_wide_q8"),
    ("attention-flash-wide-q4", "attention_flash_wide_q4"),
    ("attention-flash-wide-q16", "attention_flash_wide_q16"),
    (
        "attention-flash-wide-q16-kv2",
        "attention_flash_wide_q16_kv2",
    ),
    ("attention-head-rows-q16-kv2", "attention_head_rows_q16_kv2"),
    ("attention-flash-wide-q8-kv1", "attention_flash_wide_q8_kv1"),
    ("attention-head-rows-q8-kv1", "attention_head_rows_q8_kv1"),
    ("attention-flash-fp8", "attention_flash_fp8"),
    ("attention-flash-fp8-h12", "attention_flash_fp8_h12"),
    ("attention-flash-fp8-h6", "attention_flash_fp8_h6"),
    ("attention-flash-fp8-cache", "attention_flash_fp8_cache"),
    (
        "attention-flash-fp8-cache-h12",
        "attention_flash_fp8_cache_h12",
    ),
    (
        "attention-flash-fp8-cache-h6",
        "attention_flash_fp8_cache_h6",
    ),
    ("mxfp4-w4a8-t256", "mxfp4_w4a8_t256"),
    ("q4-0-w4a8-t256", "q4_0_w4a8_t256"),
    ("mlx-affine-q4-w4a8-t256", "mlx_affine_q4_w4a8_t256"),
    ("mxfp4-w4a8-r112-t256", "gemma4_mxfp4_w4a8_rows"),
    ("mxfp4-w4a8-r32-t16", "mxfp4_w4a8_r32_t16"),
    ("mxfp4-w4a8-r64-t16", "mxfp4_w4a8_r64_t16"),
    ("mxfp4-w4a8-r64-t64", "mxfp4_w4a8_r64_t64"),
    ("fp8-channel-activation", "fp8_channel_activation"),
    ("fp8-channel-maximum", "fp8_channel_maximum"),
    ("fp8-channel-t256", "fp8_channel_t256"),
    ("fp8-channel-r32-t16", "fp8_channel_r32_t16"),
    ("fp8-channel-r64-t16", "fp8_channel_r64_t16"),
    ("fp8-channel-r64-t64", "fp8_channel_r64_t64"),
    ("mx-activation-fp8", "mx_activation_fp8"),
    ("rms-fp8", "rms_fp8"),
    ("half-fp8", "half_fp8"),
    ("mx-activation-fp8-maximum", "mx_activation_fp8_maximum"),
    ("kv-append-fp8-h128", "kv_append_fp8_h128"),
    ("kv-append-fp8-r256", "kv_append_fp8_r256"),
    ("kv-append-fp8-r512", "kv_append_fp8_r512"),
    ("kv-append-fp8-r1024", "kv_append_fp8_r1024"),
    ("attention-fp8", "attention_fp8"),
    ("attention-fp8-fold", "attention_fp8_fold"),
    ("attention-fp8-shared3", "attention_fp8_shared3"),
    ("attention-fp8-shared4", "attention_fp8_shared4"),
    ("attention-fp8-shared5", "attention_fp8_shared5"),
    ("attention-fp8-shared6", "attention_fp8_shared6"),
    (
        "attention-flash-wide-narrow",
        "attention_flash_wide_int4_keys_fp8_values",
    ),
    ("attention-decode", "attention"),
    ("attention-decode-fused", "attention_decode_fused"),
    ("attention-decode-fused-fp8", "attention_decode_fused_fp8"),
    ("attention-decode-rows", "attention_decode_rows"),
    ("attention-decode-rows-fp8", "attention_decode_rows_fp8"),
    // **The dense engine's share programs** (ADR-0049 S24-7b).
    ("attention-flash-h4", "attention_flash_h4"),
    ("attention-flash-h8", "attention_flash_h8"),
    ("attention-flash-h12", "attention_flash_h12"),
    ("attention-flash-h16", "attention_flash_h16"),
    ("attention-decode-fused-h4", "attention_decode_fused_h4"),
    ("attention-decode-fused-h8", "attention_decode_fused_h8"),
    ("attention-decode-fused-h12", "attention_decode_fused_h12"),
    ("attention-decode-fused-h16", "attention_decode_fused_h16"),
    ("attention-decode-rows-h4", "attention_decode_rows_h4"),
    ("attention-decode-rows-h8", "attention_decode_rows_h8"),
    ("attention-decode-rows-h12", "attention_decode_rows_h12"),
    ("attention-decode-rows-h16", "attention_decode_rows_h16"),
    // **The dense engine's share programs over the FP8 cache** (ADR-0050 amendment of 2026-11-27).
    (
        "attention-flash-fp8k-fp8v-h4",
        "attention_flash_fp8_keys_fp8_values_h4",
    ),
    (
        "attention-flash-fp8k-fp8v-h8",
        "attention_flash_fp8_keys_fp8_values_h8",
    ),
    (
        "attention-flash-fp8k-fp8v-h12",
        "attention_flash_fp8_keys_fp8_values_h12",
    ),
    (
        "attention-flash-fp8k-fp8v-h16",
        "attention_flash_fp8_keys_fp8_values_h16",
    ),
    (
        "attention-decode-fused-fp8-h4",
        "attention_decode_fused_fp8_h4",
    ),
    (
        "attention-decode-fused-fp8-h8",
        "attention_decode_fused_fp8_h8",
    ),
    (
        "attention-decode-fused-fp8-h12",
        "attention_decode_fused_fp8_h12",
    ),
    (
        "attention-decode-fused-fp8-h16",
        "attention_decode_fused_fp8_h16",
    ),
    (
        "attention-decode-rows-fp8-h4",
        "attention_decode_rows_fp8_h4",
    ),
    (
        "attention-decode-rows-fp8-h8",
        "attention_decode_rows_fp8_h8",
    ),
    (
        "attention-decode-rows-fp8-h12",
        "attention_decode_rows_fp8_h12",
    ),
    (
        "attention-decode-rows-fp8-h16",
        "attention_decode_rows_fp8_h16",
    ),
    ("kv-append-fp8-h128-keys1", "kv_append_fp8_h128_keys1"),
    ("kv-append-fp8-h128-keys2", "kv_append_fp8_h128_keys2"),
    ("kv-append-fp8-h128-keys3", "kv_append_fp8_h128_keys3"),
    ("kv-append-fp8-h128-keys4", "kv_append_fp8_h128_keys4"),
    ("attention-decode-mha128", "attention_decode_mha128"),
    (
        "attention-decode-rows-mha128",
        "attention_decode_rows_mha128",
    ),
    ("attention-decode-mha128-h4", "attention_decode_mha128_h4"),
    ("attention-decode-mha128-h8", "attention_decode_mha128_h8"),
    (
        "attention-decode-rows-mha128-h4",
        "attention_decode_rows_mha128_h4",
    ),
    (
        "attention-decode-rows-mha128-h8",
        "attention_decode_rows_mha128_h8",
    ),
    ("kv-append-batched-128", "kv_append_batched_128"),
    ("kv-append-batched-384", "kv_append_batched_384"),
    ("rotary-batched-heads", "rotary_batched_heads"),
    ("attention-decode-int4", "attention_decode_int4_keys"),
    (
        "attention-decode-int4-fp8v",
        "attention_decode_int4_keys_fp8_values",
    ),
    ("gemm-q4-t1", "q4_gemm_f16_t1"),
    ("gemm-q4-t32", "q4_gemm_f16_t32"),
    ("gemm-q4-t16", "q4_gemm_f16_t16"),
    ("gemm-q6-t16", "q6_gemm_f16_t16"),
    ("gemm-q4-experts", "q4_gemm_f16_experts"),
    ("gemm-q4-experts-glu-t1", "q4_gemm_f16_experts_glu_t1"),
    ("gemm-q4-experts-glu", "q4_gemm_f16_experts_glu"),
    ("gemm-q4-experts-t1", "q4_gemm_f16_experts_t1"),
    ("gemm-q6-experts", "q6_gemm_f16_experts"),
    ("moe-route", "moe_route"),
    ("moe-group", "moe_group"),
    ("moe-route-e256-shared", "moe_route_e256_shared"),
    ("moe-group-e256", "moe_group_e256"),
    ("moe-route-partials-e256", "moe_route_partials_e256"),
    (
        "moe-route-partials-e256-rows",
        "moe_route_partials_e256_rows",
    ),
    ("moe-gather-half", "moe_gather_half"),
    ("qsa-index-prep", "qsa_index_prep"),
    ("qsa-index-scores", "qsa_index_scores"),
    ("qsa-index-select", "qsa_index_select"),
    ("moe-combine", "moe_combine"),
    ("gemm-q6-t32", "q6_gemm_f16_t32"),
    ("gemm-q6-t1", "q6_gemm_f16_t1"),
    ("gemm-q4-t1c", "q4_gemm_f16_t1c"),
    ("gemm-q4-lone", "q4_lone_row"),
    ("gemm-q4-lone-c", "q4_lone_row_c"),
    ("gemm-q6-t1c", "q6_gemm_f16_t1c"),
    ("gemm-q8-t1", "q8_gemm_f16_t1"),
    ("gemm-q8-t1-ahead", "q8_gemm_f16_t1_ahead"),
    ("gemm-q8-t16", "q8_gemm_f16_t16"),
    ("gemm-q8-t32", "q8_gemm_f16_t32"),
    ("gemm-mxfp4", "mxfp4_gemm_f16"),
    ("gemm-mxfp4-t1", "mxfp4_gemm_f16_t1"),
    ("gemm-mxfp4-t16", "mxfp4_gemm_f16_t16"),
    ("gemm-mxfp4-t16-glu", "mxfp4_gemm_f16_t16_glu"),
    ("bf16-rerank", "bf16_rerank"),
    ("q6-rerank", "q6_rerank"),
    ("gemm-mxfp4-t32", "mxfp4_gemm_f16_t32"),
    ("gemm-mxfp4-t256", "mxfp4_gemm_f16_t256"),
    ("gemm-mxfp4-t64", "mxfp4_gemm_f16_t64"),
    ("gemm-mxfp4-t64-glu", "mxfp4_gemm_f16_t64_glu"),
    ("gemm-mxfp4-t48", "mxfp4_gemm_f16_t48"),
    ("gemm-mxfp4-t256-glu", "mxfp4_gemm_f16_t256_glu"),
    ("mx-quantize-half", "mx_quantize_half"),
    ("fp8-quantize-half", "fp8_quantize_half"),
    ("prefill-half-mx", "prefill_half_mx"),
    ("silu-half-mx", "silu_half_mx"),
    ("stamp", "stamp"),
    ("gemm-mxfp4-fp8-probe", "mxfp4_fp8_cost_probe"),
    ("gemm-mxfp4-fp8-probe", "mxfp4_fp8_cost_probe"),
    ("gemm-bf16", "bf16_gemm_f16"),
    ("gemm-bf16-t1", "bf16_gemm_f16_t1"),
    ("gemm-bf16-t16", "bf16_gemm_f16_t16"),
    ("gemm-bf16-t32", "bf16_gemm_f16_t32"),
    ("gemm-f16", "f16_gemm_f16"),
    ("gemm-f16-t32", "f16_gemm_f16_t32"),
    ("gemm-f16-t16", "f16_gemm_f16_t16"),
    ("gemm-f16-t128", "f16_gemm_f16_t128"),
    ("embed-gather-bf16", "embed_gather_bf16"),
    ("gemm-nvfp4", "nvfp4_gemm_f16"),
    ("gemm-nvfp4-t1", "nvfp4_gemm_f16_t1"),
    ("gemm-nvfp4-t16", "nvfp4_gemm_f16_t16"),
    ("gemm-nvfp4-t32", "nvfp4_gemm_f16_t32"),
    ("gemm-nvfp4-t256", "nvfp4_gemm_f16_t256"),
    ("embed-gather-q8", "embed_gather_q8"),
    ("embed-gather-q4", "embed_gather_q4"),
    ("embed-gather-q5", "embed_gather_q5"),
    ("embed-gather-q6", "embed_gather_q6"),
    ("delta-chunked", "delta_chunked"),
    ("delta-wmma", "delta_wmma"),
    ("delta-split", "delta_split"),
    ("argmax", "argmax"),
    ("argmax-pick", "argmax_pick"),
    ("chain-ids", "chain_ids"),
    ("mask-words", "mask_words"),
    ("nucleus-sampling", "nucleus_sampling"),
    ("sampled-pick", "sampled_pick"),
    ("speculative-pick", "speculative_pick"),
    ("stream-product-bf16", "stream_product_bf16"),
    ("stream-norm", "stream_norm"),
    ("stream-ops", "stream_ops"),
    ("stream-ple-gate", "stream_ple_gate"),
    ("stream-ple-conv", "stream_ple_conv"),
    ("stream-attention", "stream_attention"),
    ("gemma4-norm", "gemma4_norm"),
    ("gemma4-norm-wide", "gemma4_norm_wide"),
    ("gemma4-head-norm", "gemma4_head_norm"),
    ("muse-glimmer-norm", "muse_glimmer_norm"),
    ("muse-glimmer-head-norm", "muse_glimmer_head_norm"),
    ("muse-glimmer-gate", "muse_glimmer_gate"),
    (
        "muse-glimmer-attention-sliding",
        "muse_glimmer_attention_sliding",
    ),
    ("muse-glimmer-attention-full", "muse_glimmer_attention_full"),
    (
        "muse-glimmer-attention-rank-sliding",
        "muse_glimmer_attention_rank_sliding",
    ),
    (
        "muse-glimmer-attention-rank-full",
        "muse_glimmer_attention_rank_full",
    ),
    ("gemma4-gelu-gate", "gemma4_gelu_gate"),
    (
        "gemma4-attention-tiled-sliding",
        "gemma4_attention_tiled_sliding",
    ),
    ("gemma4-attention-tiled-full", "gemma4_attention_tiled_full"),
    (
        "gemma4-attention-tiled-sliding-kv2",
        "gemma4_attention_tiled_sliding_kv2",
    ),
    (
        "gemma4-attention-tiled-full-kv2",
        "gemma4_attention_tiled_full_kv2",
    ),
    (
        "gemma4-attention-head-rows-full-deep",
        "gemma4_attention_head_rows_full_deep",
    ),
    (
        "gemma4-attention-head-rows-full-kv2-deep",
        "gemma4_attention_head_rows_full_kv2_deep",
    ),
    (
        "gemma4-attention-tiled-full-deep",
        "gemma4_attention_tiled_full_deep",
    ),
    (
        "gemma4-attention-tiled-full-kv2-deep",
        "gemma4_attention_tiled_full_kv2_deep",
    ),
    (
        "gemma4-attention-head-rows-spread-full-deep",
        "gemma4_attention_head_rows_spread_full_deep",
    ),
    (
        "gemma4-attention-head-rows-spread-full-kv2-deep",
        "gemma4_attention_head_rows_spread_full_kv2_deep",
    ),
    (
        "gemma4-attention-head-rows-full-q16-kv1-deep",
        "gemma4_attention_head_rows_full_q16_kv1_deep",
    ),
    (
        "gemma4-attention-tiled-full-q16-kv1-deep",
        "gemma4_attention_tiled_full_q16_kv1_deep",
    ),
    (
        "gemma4-attention-head-rows-spread-full-q16-kv1-deep",
        "gemma4_attention_head_rows_spread_full_q16_kv1_deep",
    ),
    (
        "gemma4-attention-tiled-sliding-q16-kv8",
        "gemma4_attention_tiled_sliding_q16_kv8",
    ),
    (
        "gemma4-attention-tiled-full-q16-kv1",
        "gemma4_attention_tiled_full_q16_kv1",
    ),
    (
        "gemma4-attention-grid-sliding",
        "gemma4_attention_grid_sliding",
    ),
    ("gemma4-attention-grid-full", "gemma4_attention_grid_full"),
    (
        "gemma4-attention-grid-sliding-q16-kv8",
        "gemma4_attention_grid_sliding_q16_kv8",
    ),
    (
        "gemma4-attention-grid-head-rows-full-deep",
        "gemma4_attention_grid_head_rows_full_deep",
    ),
    (
        "gemma4-attention-grid-tiled-full-deep",
        "gemma4_attention_grid_tiled_full_deep",
    ),
    (
        "gemma4-attention-grid-head-rows-spread-full-deep",
        "gemma4_attention_grid_head_rows_spread_full_deep",
    ),
    (
        "gemma4-attention-grid-head-rows-full-q16-kv1-deep",
        "gemma4_attention_grid_head_rows_full_q16_kv1_deep",
    ),
    (
        "gemma4-attention-grid-tiled-full-q16-kv1-deep",
        "gemma4_attention_grid_tiled_full_q16_kv1_deep",
    ),
    (
        "gemma4-attention-grid-head-rows-spread-full-q16-kv1-deep",
        "gemma4_attention_grid_head_rows_spread_full_q16_kv1_deep",
    ),
    (
        "gemma4-attention-grid-full-q16-kv1",
        "gemma4_attention_grid_full_q16_kv1",
    ),
    (
        "gemma4-attention-tiled-sliding-q32-kv16",
        "gemma4_attention_tiled_sliding_q32_kv16",
    ),
    (
        "gemma4-attention-shared-full-q16-kv2",
        "gemma4_attention_shared_full_q16_kv2",
    ),
    (
        "gemma4-attention-shared-full-q32-kv4",
        "gemma4_attention_shared_full_q32_kv4",
    ),
    (
        "gemma4-attention-tiled-sliding-q32-kv16-fp8",
        "gemma4_attention_tiled_sliding_q32_kv16_fp8",
    ),
    (
        "gemma4-attention-shared-full-q32-kv4-fp8",
        "gemma4_attention_shared_full_q32_kv4_fp8",
    ),
    (
        "gemma4-attention-shared-full-q32-kv4-fp8-products",
        "gemma4_attention_shared_full_q32_kv4_fp8_products",
    ),
    (
        "gemma4-attention-head-rows-full-q32-kv4-fp8",
        "gemma4_attention_head_rows_full_q32_kv4_fp8",
    ),
    (
        "gemma4-attention-head-rows-spread-full-q32-kv4-fp8",
        "gemma4_attention_head_rows_spread_full_q32_kv4_fp8",
    ),
    (
        "gemma4-attention-head-rows-full-q32-kv4",
        "gemma4_attention_head_rows_full_q32_kv4",
    ),
    (
        "gemma4-attention-head-rows-spread-full-q32-kv4",
        "gemma4_attention_head_rows_spread_full_q32_kv4",
    ),
    (
        "gemma4-attention-tiled-sliding-q16-kv8-fp8",
        "gemma4_attention_tiled_sliding_q16_kv8_fp8",
    ),
    (
        "gemma4-attention-shared-full-q16-kv2-fp8",
        "gemma4_attention_shared_full_q16_kv2_fp8",
    ),
    (
        "gemma4-attention-head-rows-full-q16-kv2-fp8",
        "gemma4_attention_head_rows_full_q16_kv2_fp8",
    ),
    (
        "gemma4-attention-tiled-sliding-q8-kv4",
        "gemma4_attention_tiled_sliding_q8_kv4",
    ),
    (
        "gemma4-attention-tiled-full-q8-kv1-row1024",
        "gemma4_attention_tiled_full_q8_kv1_row1024",
    ),
    (
        "gemma4-attention-tiled-sliding-q4-kv1",
        "gemma4_attention_tiled_sliding_q4_kv1",
    ),
    (
        "gemma4-attention-tiled-full-q4-kv1",
        "gemma4_attention_tiled_full_q4_kv1",
    ),
    ("gemma4-gather", "gemma4_gather"),
    ("gemma4-scale-add", "gemma4_scale_add"),
    ("gemma4-soft-cap", "gemma4_soft_cap"),
    ("gemma4-interleave", "gemma4_interleave"),
    ("w4a8-quantize", "w4a8_quantize"),
    ("w4a8-gate-up", "w4a8_gate_up"),
    ("w4a8-down", "w4a8_down"),
    ("w4a8-combine", "w4a8_combine"),
    ("w4a8-silu", "w4a8_silu"),
    ("w4a8-gate-up-wmma", "w4a8_gate_up_wmma"),
    ("w4a8-down-wmma", "w4a8_down_wmma"),
    ("w4a8-tile-x", "w4a8_tile_x"),
    ("w4a8-gate-up-wmma16", "w4a8_gate_up_wmma16"),
    ("w4a8-down-wmma16", "w4a8_down_wmma16"),
    ("gemv-q8", "q8_gemv_f16"),
    ("gemv-q4", "q4_gemv_f16"),
    ("gemv-q4-c2", "q4_gemv_f16_c2"),
    ("gelu-tanh-half", "gelu_tanh_half"),
    ("half-flat", "half_flat"),
    ("silu-half-flat", "silu_half_flat"),
    ("silu-half-flat-fp8", "silu_half_flat_fp8"),
    ("silu-half-flat-mx", "silu_half_flat_mx"),
    ("half-flat-mx", "half_flat_mx"),
    // **The MLX affine family** (TF-P02-079): `kernels::mlx_affine::PRODUCTS` and its gather, each
    // listed here as every other program is; `the_mlx_affine_family_is_listed_whole` keeps the two
    // lists the same.
    // **VoxCPM2's `Q4_K` step products** (`kernels::q4k_step::PRODUCTS`).
    ("q4k-step", "q4k_step_gemm_f16"),
    ("q4k-step-t32", "q4k_step_gemm_f16_t32"),
    ("q4k-step-t16", "q4k_step_gemm_f16_t16"),
    // **Muse Glimmer's per-token INT8 products** (`kernels::q4k_int8::PRODUCTS`, ADR-0050 amendment of 2026-12-19).
    ("q4k-int8-quantize", "q4k_int8_quantize"),
    ("q4k-int8-t32", "q4k_int8_t32"),
    ("q4k-int8-t64", "q4k_int8_t64"),
    ("q4k-int8-t128", "q4k_int8_t128"),
    ("q4k-int8-compact", "q4k_int8_compact"),
    ("q4k-int8-c32", "q4k_int8_c32"),
    ("q4k-int8-c64", "q4k_int8_c64"),
    ("q4k-int8-c128", "q4k_int8_c128"),
    ("q4k-int8-repack", "q4k_int8_repack"),
    ("q4k-int8-d16", "q4k_int8_d16"),
    ("mlx-affine-q2", "mlx_affine_q2_gemm_f16"),
    ("mlx-affine-q2-t32", "mlx_affine_q2_gemm_f16_t32"),
    ("mlx-affine-q2-t16", "mlx_affine_q2_gemm_f16_t16"),
    ("mlx-affine-q2-t1", "mlx_affine_q2_gemm_f16_t1"),
    ("mlx-affine-q3", "mlx_affine_q3_gemm_f16"),
    ("mlx-affine-q3-t32", "mlx_affine_q3_gemm_f16_t32"),
    ("mlx-affine-q3-t16", "mlx_affine_q3_gemm_f16_t16"),
    ("mlx-affine-q3-t1", "mlx_affine_q3_gemm_f16_t1"),
    ("mlx-affine-q4", "mlx_affine_q4_gemm_f16"),
    ("mlx-affine-q4-t32", "mlx_affine_q4_gemm_f16_t32"),
    ("mlx-affine-q4-t16", "mlx_affine_q4_gemm_f16_t16"),
    ("mlx-affine-q4-t1", "mlx_affine_q4_gemm_f16_t1"),
    ("mlx-affine-q5", "mlx_affine_q5_gemm_f16"),
    ("mlx-affine-q5-t32", "mlx_affine_q5_gemm_f16_t32"),
    ("mlx-affine-q5-t16", "mlx_affine_q5_gemm_f16_t16"),
    ("mlx-affine-q5-t1", "mlx_affine_q5_gemm_f16_t1"),
    ("mlx-affine-q6", "mlx_affine_q6_gemm_f16"),
    ("mlx-affine-q6-t32", "mlx_affine_q6_gemm_f16_t32"),
    ("mlx-affine-q6-t16", "mlx_affine_q6_gemm_f16_t16"),
    ("mlx-affine-q6-t1", "mlx_affine_q6_gemm_f16_t1"),
    ("mlx-affine-q8", "mlx_affine_q8_gemm_f16"),
    ("mlx-affine-q8-t32", "mlx_affine_q8_gemm_f16_t32"),
    ("mlx-affine-q8-t16", "mlx_affine_q8_gemm_f16_t16"),
    ("mlx-affine-q8-t1", "mlx_affine_q8_gemm_f16_t1"),
    ("mlx-affine-q4-t1c", "mlx_affine_q4_gemm_f16_t1c"),
    ("mlx-affine-q8-t1c", "mlx_affine_q8_gemm_f16_t1c"),
    ("mlx-affine-gather", "mlx_affine_gather"),
    // **The tensor-graph programs** (TF-P02-080 S6), bound here like every other program; the
    // backend lists them apart from `Program`, in `emitter::graph_program::GraphKernel`.
    ("graph-conv-pointwise", "graph_conv_pointwise"),
    ("graph-conv-pointwise-narrow", "graph_conv_pointwise_narrow"),
    ("graph-conv-depthwise3", "graph_conv_depthwise3"),
    ("graph-conv-direct", "graph_conv_direct"),
    ("graph-maxpool", "graph_maxpool"),
    ("graph-resize-nearest", "graph_resize_nearest"),
    ("graph-resize-linear", "graph_resize_linear"),
    ("graph-add", "graph_add"),
    ("graph-unary", "graph_unary"),
    ("graph-copy-strided", "graph_copy_strided"),
    ("graph-batchnorm", "graph_batchnorm"),
    ("graph-global-average-pool", "graph_global_average_pool"),
    ("graph-conv-transpose", "graph_conv_transpose"),
    ("graph-softmax", "graph_softmax"),
    ("graph-matmul", "graph_matmul"),
    ("graph-transcend", "graph_transcend"),
    ("graph-where", "graph_where"),
    ("graph-conv-depthwise", "graph_conv_depthwise"),
    ("graph-conv-pointwise-tile", "graph_conv_pointwise_tile"),
    ("post-norm-linear-narrow", "post_norm_linear_narrow"),
    ("post-norm-attention", "post_norm_attention"),
    ("post-norm-linear-scalar", "post_norm_linear_scalar"),
    ("post-norm-layer-norm", "post_norm_layer_norm"),
    ("graph-embedding", "graph_embedding"),
    ("graph-layernorm", "graph_layernorm"),
    ("graph-chain", "graph_chain"),
    ("graph-transpose-tile", "graph_transpose_tile"),
    ("graph-row-pick", "graph_row_pick"),
    ("graph-conv-patches", "graph_conv_patches"),
    ("graph-conv-direct-tile", "graph_conv_direct_tile"),
    (
        "graph-conv-direct-tile-narrow",
        "graph_conv_direct_tile_narrow",
    ),
    (
        "graph-conv-direct-tile-strided",
        "graph_conv_direct_tile_strided",
    ),
    (
        "graph-conv-direct-tile-strided-narrow",
        "graph_conv_direct_tile_strided_narrow",
    ),
    // **The Whisper engine's programs** (TF-P02-129); the backend lists them apart from `Program`,
    // in `emitter::whisper_program::WhisperKernel`.
    ("whisper-gemm-w4x4", "whisper_gemm_w4x4"),
    ("whisper-gemm-w4x1", "whisper_gemm_w4x1"),
    ("whisper-gemm-w1x1s8", "whisper_gemm_w1x1s8"),
    ("whisper-layer-norm", "whisper_layer_norm"),
    ("whisper-attention", "whisper_attention"),
    ("whisper-embed", "whisper_embed"),
    ("whisper-kv-store", "whisper_kv_store"),
    ("whisper-flash", "whisper_flash"),
    ("whisper-flash-d80", "whisper_flash_d80"),
    ("whisper-rotary-table", "whisper_rotary_table"),
    // **The Piper VITS voice's programs** (TF-P02-082), listed apart in the backend's
    // `emitter::vits_program::VitsKernel`.
    ("vits-conv", "vits_conv"),
    ("vits-conv-transpose", "vits_conv_transpose"),
    ("vits-layer-norm", "vits_layer_norm"),
    ("vits-pointwise", "vits_pointwise"),
    ("vits-attention", "vits_attention"),
    ("vits-spline", "vits_spline"),
];

/// The prompt attention of a share of `key_heads` of the dense engine's key heads.
fn dense_flash_share(key_heads: usize) -> (String, &'static str) {
    (
        kernels::attention_flash::write_share(key_heads),
        kernels::attention_flash::share_file(key_heads),
    )
}

/// The verify pass's multi-row attention of a share of `key_heads` of the dense engine's key heads.
fn dense_rows_share(key_heads: u32) -> (String, &'static str) {
    (
        kernels::attention_decode_rows::write_share(key_heads),
        kernels::attention_decode_rows::share_file(key_heads),
    )
}

/// Sources kept by hand rather than written by this tool, as the assembly file, the emitter module
/// and the constant in it. Nothing regenerates these, but the bytes the backend executes are still
/// proven to be what the file assembles to — which is the half that was missing.
const VERBATIM: &[(&str, &str, &str)] = &[
    // Its module said `v1` while carrying `v2`, which is the same mislabelling as the stale emitter
    // in a quieter form: the file named as the source assembles to `1288` bytes and the program is
    // `8152`. Nothing dispatches this one today, and it is proven anyway.
    (
        "attention_prefill_gfx1201_v2.s",
        "attention_prefill",
        "PROGRAM_HEX",
    ),
    // The wave32 `Q4_K` matrix-vector product, which is the whole of Bielik's continuation. It is
    // written by hand rather than by this tool and was the one dispatched program with nothing
    // binding its source to the bytes the backend runs — the exact gap that let an emitter carry an
    // assembly its source no longer produced.
    ("q4_gemv_gfx1201_v13.s", "q4_gemv_wave32", "PROGRAM_HEX"),
    // Its two-column variant, written beside it by hand for the same reason and bound the same way.
    ("q4_gemv_c2_gfx1201_v1.s", "q4_gemv_c2", "PROGRAM_HEX"),
    // **Twenty emitter modules had no binding at all**, found on 2026-08-19 while giving the cache
    // writer its first conformance check. `--check` proved the two halves only for the programs it
    // knew about, and the ones below — including the only program that writes the key and value
    // cache, and the matrix-vector products a continuation is made of — were not among them. A
    // source that reproduces proves nothing about bytes nobody compares.
    ("embed_gather_gfx1201_v1.s", "embed_gather", "PROGRAM_HEX"),
    ("gated_silu_q8_gfx1201_v1.s", "gated_silu_q8", "PROGRAM_HEX"),
    ("prefill_half_gfx1201_v1.s", "prefill_half", "PROGRAM_HEX"),
    (
        "prefill_quantize_gfx1201_v1.s",
        "prefill_quantize",
        "PROGRAM_HEX",
    ),
    (
        "q4_gemm_wmma_sq_gfx1201_v1.s",
        "q4_gemm_wmma",
        "PROGRAM_HEX",
    ),
    ("q6_gemm_wmma_gfx1201_v1.s", "q6_gemm_wmma", "PROGRAM_HEX"),
    ("q6_gemv_gfx1201_v4.s", "q6_gemv", "PROGRAM_HEX"),
    (
        "q8_quantize_gfx1201_v1.s",
        "q8_quantize",
        "ACCEPTED_PROGRAM_HEX",
    ),
    ("rms_batched_gfx1201_v1.s", "rms_batched", "PROGRAM_HEX"),
    (
        "rms_q8_fused_gfx1201_v7.s",
        "rms_sum",
        "ACCEPTED_PROGRAM_HEX",
    ),
    // The fused RMS and `Q8_1` quantization, which every Bielik continuation dispatches as
    // `Stage::DecodeRms`. The sweep on 2026-08-19 walked the modules whose constant is called
    // `PROGRAM_HEX` and this one calls its `ACCEPTED_PROGRAM_HEX`, so it was the one dispatched
    // program left with a header naming a source of record and nothing comparing the two.
    // `every_emitter_program_is_bound` below is what stops the next one hiding behind a name.
    (
        "rotary_batched_gfx1201_v1.s",
        "rotary_batched",
        "PROGRAM_HEX",
    ),
    ("silu_half_gfx1201_v1.s", "silu_half", "PROGRAM_HEX"),
    ("tr_probe_gfx1201_v1.s", "tr_probe", "PROGRAM_HEX"),
    ("fp4_probe_gfx1201_v1.s", "fp4_probe", "PROGRAM_HEX"),
    (
        "int4_dot_probe_gfx1201_v1.s",
        "int4_dot_probe",
        "PROGRAM_HEX",
    ),
    ("kv_pack_int4_gfx1201_v1.s", "kv_pack_int4", "PROGRAM_HEX"),
    ("kv_pack_nvfp4_gfx1201_v1.s", "kv_pack_nvfp4", "PROGRAM_HEX"),
    ("fp8_probe_gfx1201_v1.s", "fp8_probe", "PROGRAM_HEX"),
    (
        "fp8_decode_probe_gfx1201_v1.s",
        "fp8_decode_probe",
        "PROGRAM_HEX",
    ),
    ("wmma_probe_gfx1201_v1.s", "wmma_probe", "PROGRAM_HEX"),
    // The four-bit matrix layout, which is not the eight-bit one with narrower elements: its `K` is
    // thirty-two, so a lane carries twice the depth in the same eight bytes.
    (
        "wmma_probe_iu4_gfx1201_v1.s",
        "wmma_probe_iu4",
        "PROGRAM_HEX",
    ),
    (
        "wmma_probe_fp8_gfx1201_v1.s",
        "wmma_probe_fp8",
        "PROGRAM_HEX",
    ),
    (
        "wmma_probe_f16_gfx1201_v1.s",
        "wmma_probe_f16",
        "PROGRAM_HEX",
    ),
    ("wmma_rate_f16_gfx1201_v1.s", "wmma_rate_f16", "PROGRAM_HEX"),
    ("wmma_rate_fp8_gfx1201_v1.s", "wmma_rate_fp8", "PROGRAM_HEX"),
    (
        "wmma_throughput_gfx1201_v1.s",
        "wmma_throughput",
        "PROGRAM_HEX",
    ),
    // The unbatched cache append. It sat inside a module that *was* listed — `attention` carries
    // `PROGRAM_HEX` for the decode attention — so the walk that looks for an unbound *module* could
    // never see it: a second program in an already-bound file. Its source of record was on disk the
    // whole time and nothing compared it with the bytes `Emitter::emit_kv_append` dispatches. The
    // walk below now keys on the program constant rather than the file that holds it.
    ("kv_append_gfx1201_v1.s", "attention", "KV_APPEND"),
];

/// A number the host must dispatch with, and the instruction in the generated program that carries
/// the same number.
///
/// **This is the third half of the pairing.** `--check` proved that a source reproduces and that the
/// emitter carries what the source assembles to; it said nothing about the constants the *caller*
/// dispatches with, and those are the other end of the same pair. Three of them are the row group a
/// matrix product covers, which the program multiplies its workgroup identifier by, and one is the
/// cache row the batched append derives by a shift. Each has lived in two places — once in the
/// generator that wrote the program and once in a `pub const` beside the dispatch — with nothing
/// comparing them. Dispatching a product on a wider row group than its program covers answers a
/// subset of the rows in silence; that has already happened here once and was found only because a
/// frozen token moved.
#[derive(Clone, Copy)]
struct HostGeometry {
    /// The generated assembly the number is emitted into.
    source: &'static str,
    /// The instruction that carries it, up to and including the comma before the number.
    instruction: &'static str,
    /// Whether the number is the value itself or a shift of one.
    shift: bool,
    /// The Rust file holding the caller's constant, relative to the workspace root.
    host: &'static str,
    /// The constant's name.
    constant: &'static str,
}

const HOST_GEOMETRY: &[HostGeometry] = &[
    // **VoxCPM2's `Q4_K` step products**: the rows a workgroup answers at each tile.
    HostGeometry {
        source: "q4k_step_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/product.rs",
        constant: "Q4K_STEP_SHARED_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4k_step_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/product.rs",
        constant: "Q4K_STEP_SHARED_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4k_step_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/product.rs",
        constant: "Q4K_STEP_ROWS_PER_GROUP",
    },
    // **A lone decode row's `Q4_K` products** (plan role 23): the rows a workgroup answers, and the waves a row's steps
    // are split over.
    HostGeometry {
        source: "q4_lone_row_gfx1201_v1.s",
        instruction: "s_lshr_b32 s17, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "LONE_ROW_WAVES_PER_ROW",
    },
    HostGeometry {
        source: "q4_lone_row_c_gfx1201_v1.s",
        instruction: "s_lshr_b32 s17, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "LONE_ROW_WAVES_PER_ROW",
    },
    HostGeometry {
        source: "q4_lone_row_gfx1201_v1.s",
        instruction: "s_mul_i32 s14, ttmp9,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "LONE_ROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_lone_row_c_gfx1201_v1.s",
        instruction: "s_mul_i32 s14, ttmp9,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "LONE_ROW_ROWS_PER_GROUP",
    },
    // **The W4A8 decode and verify products** (TF-P02-104 S2-3): each one's row group, block
    // stride and token tile.
    HostGeometry {
        source: "mxfp4_w4a8_r32_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_W4A8_R32_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r32_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r32_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_W4A8_T16_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r64_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_W4A8_R64_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r64_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r64_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_W4A8_T16_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r64_t64_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_W4A8_R64_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r64_t64_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r64_t64_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_W4A8_T64_TOKENS_PER_TILE",
    },
    // **The FP8 W8A8 products** (TF-P02-139): the row group, the step's bytes and the token tile.
    HostGeometry {
        source: "fp8_channel_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "PROMPT_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "fp8_channel_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "RECORD_STEP_BYTES",
    },
    HostGeometry {
        source: "fp8_channel_t256_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "PROMPT_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "fp8_channel_r32_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "R32_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "fp8_channel_r32_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "RECORD_STEP_BYTES",
    },
    HostGeometry {
        source: "fp8_channel_r32_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "T16_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "fp8_channel_r64_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "R64_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "fp8_channel_r64_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "RECORD_STEP_BYTES",
    },
    HostGeometry {
        source: "fp8_channel_r64_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "T16_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "fp8_channel_r64_t64_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "R64_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "fp8_channel_r64_t64_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "RECORD_STEP_BYTES",
    },
    HostGeometry {
        source: "fp8_channel_r64_t64_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/fp8_channel.rs",
        constant: "T64_TOKENS_PER_TILE",
    },
    // **Gemma 4's `Q4_0` and `F16` products** (ADR-0016 amendment of 2026-12-02, slice 5): the
    // `Q4_K` and BF16 products' geometry, bound like theirs.
    HostGeometry {
        source: "q4_0_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t128_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t128_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q40_WIDE_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t128_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t1c_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t1c_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q4_0_gemm_f16_t1c_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "f16_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "f16_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "f16_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    HostGeometry {
        source: "f16_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "f16_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "f16_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    HostGeometry {
        source: "f16_gemm_f16_t128_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "f16_gemm_f16_t128_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_F16_WIDE_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "f16_gemm_f16_t128_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    HostGeometry {
        source: "f16_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "f16_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "f16_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    // **The `Q5_K` products** (TF-P02-079): the row group, the token tile and the block stride
    // of each of the four, bound like every other product's.
    HostGeometry {
        source: "q5_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q5_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q5_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q5_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q5_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q5_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q5_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q5_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q5_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q5_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q5_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q5_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "q5_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q5_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q6_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q6_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_ROWS_PER_GROUP",
    },
    // **The narrow-tile pair.** They answer the same rows a workgroup at a time as the wide pair and
    // read the same stored blocks; only the token tile differs, so two of the three geometries are
    // bound to the same constants and the third has its own.
    HostGeometry {
        source: "q4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q6_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q6_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    // **The micro tile.** Same rows a workgroup at a time and the same stored blocks as the pair
    // above; only the token tile is halved again, so two of its three geometries repeat and the
    // third names its own constant.
    HostGeometry {
        source: "q4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q6_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q6_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q6_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    // **The routed experts' products** (ADR-0066): the micro tile's three geometries, each
    // tile one of a pass's expert-sorted tiles.
    HostGeometry {
        source: "q4_gemm_f16_experts_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/routed.rs",
        constant: "Q4_PRODUCT_ROWS",
    },
    HostGeometry {
        source: "q4_gemm_f16_experts_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/routed.rs",
        constant: "Q4_PRODUCT_ROWS",
    },
    HostGeometry {
        source: "q4_gemm_f16_experts_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_gemm_f16_experts_glu_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q4_gemm_f16_experts_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    // **The one-row products the stream read folds into** (the decode fusion series): a fold key's columns are a
    // workgroup's rows.
    HostGeometry {
        source: "q8_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/stream_layer.rs",
        constant: "FOLD_GROUP_ROWS",
    },
    HostGeometry {
        source: "phase_q8_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s21, s20,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/stream_layer.rs",
        constant: "FOLD_GROUP_ROWS",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/stream_layer.rs",
        constant: "FOLD_GROUP_ROWS",
    },
    HostGeometry {
        source: "phase_bf16_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s21, s20,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/stream_layer.rs",
        constant: "FOLD_GROUP_ROWS",
    },
    // **The routed experts' one-row forms** (the decode fusion series): a workgroup's rows and a super-block's bytes.
    HostGeometry {
        source: "q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/routed.rs",
        constant: "Q4_ONE_ROW_PRODUCT_ROWS",
    },
    HostGeometry {
        source: "phase_q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s6, s5,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/routed.rs",
        constant: "Q4_ONE_ROW_PRODUCT_ROWS",
    },
    HostGeometry {
        source: "q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "phase_q4_gemm_f16_experts_glu_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s7, s82,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    // **The routed experts' one-row forms** (the decode fusion series): a workgroup's rows and a super-block's bytes.
    HostGeometry {
        source: "q4_gemm_f16_experts_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/routed.rs",
        constant: "Q4_ONE_ROW_PRODUCT_ROWS",
    },
    HostGeometry {
        source: "phase_q4_gemm_f16_experts_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s37, s36,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/routed.rs",
        constant: "Q4_ONE_ROW_PRODUCT_ROWS",
    },
    HostGeometry {
        source: "q4_gemm_f16_experts_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "phase_q4_gemm_f16_experts_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s38, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_gemm_f16_experts_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q6_gemm_f16_experts_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_NARROW_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q6_gemm_f16_experts_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q6_gemm_f16_experts_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q6_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    // The `Q8_0` narrow pair of `TF-P02-059`. Same rows a group answers, same block bytes; what
    // differs is the token tile, which is why each shape is bound to its own token constant.
    HostGeometry {
        source: "q8_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q8_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q8_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q8_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q8_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "q8_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q8_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q8_WIDE_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "kv_append_batched_gfx1201_v1.s",
        // The row was `s12 << 10` while the position was a linear offset. Since `TF-P02-054` the
        // position is a place inside a block and the row is the shift that scales it, so the
        // instruction moved and the number it carries did not.
        instruction: "s_lshl_b32 s19, s19,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "KV_APPEND_CACHE_ROW",
    },
    // The token tile of each matrix product: the caller divides its token count by this to reach a
    // workgroup count, and the program derives the same width from its workgroup identifier by a
    // shift. They were three pairs of independent literals — the sibling of the row group that
    // already moved a frozen token from `29` to `317` — with nothing failing on a divergence.
    HostGeometry {
        source: "q4_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q6_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "q8_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q8_TOKENS_PER_TILE",
    },
    // The rows one matrix-vector workgroup answers. The caller turns this into the workgroup count
    // it dispatches with and the program multiplies its workgroup identifier by the same number;
    // closing the row-group pair by writing a second literal in a second crate would have been the
    // defect again, so it is bound here instead.
    HostGeometry {
        source: "q4_gemv_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s14, ttmp9,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "q8_gemv_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s14, ttmp9,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    // The several-column form answers the same rows a workgroup at a time as the one-column form —
    // columns are a second dimension and not a different cut of the plane — so it is bound to the
    // same constant, and a change to one that left the other behind is what this row stops.
    HostGeometry {
        source: "q4_gemv_f16_c2_gfx1201_v1.s",
        instruction: "s_mul_i32 s14, ttmp9,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    // **The single-token form of each matrix product, which this table did not know existed.** The
    // three `_t1` sources are different files from the tiled three and the table is joined by file
    // name, so their row group — `16 * ROW_TILES * FLAT_WAVES` out of each generator — was bound to
    // nothing. Doubling `FLAT_WAVES` in one generator moved the emitted operand from `32` to `64`
    // and `--check` reported thirteen pairs in agreement and exited zero; the decode dispatch of
    // `GemmQ6Single`, which is live on every `Q6_K` continuation step, then wrote twice its output
    // allocation. `unbound_geometry` below is what stops the fourteenth pair hiding the same way.
    HostGeometry {
        source: "q4_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "q6_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    // The tile-column forms (speculation phase 2), whose grid `chunk::row_stage` cuts from the
    // same constant.
    HostGeometry {
        source: "q4_gemm_f16_t1c_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "q4_gemm_f16_t1c_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    // The tile-column forms (speculation phase 2), whose grid `chunk::row_stage` cuts from the
    // same constant.
    HostGeometry {
        source: "q6_gemm_f16_t1c_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "q6_gemm_f16_t1c_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q8_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "q8_gemm_f16_t1_ahead_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "phase_q8_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s21, s20,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    // The super-block stride each product walks its weight plane by. It is a generator constant on
    // one side and was three bare literals on the host — the resident packer, the weight-byte
    // accounting and the prefill runner — so a plane packed at one stride and strided at another
    // read every super-block further out than the last, and nothing in the tree said a word.
    HostGeometry {
        source: "q4_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q4_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q6_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q6_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_BLOCK_BYTES",
    },
    HostGeometry {
        source: "q6_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_Q6_BLOCK_BYTES",
    },
    // **The NVFP4 products** (TF-P02-068 phase C item 3): the `Q6_K` product's geometry at the
    // NVFP4 step, so each shape is bound to the same row and token constants as its `Q6_K` sibling
    // and to its own block width.
    HostGeometry {
        source: "nvfp4_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_BLOCK_BYTES",
    },
    // **The Quark MXFP4 profile's products** (TF-P02-095): the NVFP4 product's geometry at the
    // MXFP4 and BF16 steps, each shape bound to the same row and token constants as its NVFP4
    // sibling and to its own block width.
    HostGeometry {
        source: "mxfp4_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_SHARED_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t256_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_SHARED_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_SHARED_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "nvfp4_gemm_f16_t256_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NVFP4_SHARED_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t48_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t64_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_STREAMED_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t64_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t64_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t256_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_GLU_FEATURES_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t256_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t256_glu_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_SHARED_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_w4a8_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_W4A8_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r112_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/emitter/gemma4_program.rs",
        constant: "GEMMA4_W4A8_ROWS",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r112_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_w4a8_r112_t256_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_SHARED_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_w4a8_t256_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_w4a8_t256_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_SHARED_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_STREAMED_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t64_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_STREAMED_GLU_FEATURES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t64_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t64_glu_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_MICRO_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t16_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_MICRO_GLU_FEATURES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t16_glu_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t16_glu_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "mxfp4_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "bf16_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "bf16_gemm_f16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    HostGeometry {
        source: "bf16_gemm_f16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t32_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_NARROW_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t16_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MICRO_TOKENS_PER_TILE",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "phase_bf16_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s21, s20,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "RESIDENT_ROW_GROUP",
    },
    HostGeometry {
        source: "bf16_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    HostGeometry {
        source: "phase_bf16_gemm_f16_t1_gfx1201_v1.s",
        instruction: "s_mul_i32 s22, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_BF16_BLOCK_BYTES",
    },
    // The FP8 path's cost probe (TF-P02-095 S4) runs the wide MXFP4 product's grid and stride.
    HostGeometry {
        source: "mxfp4_fp8_cost_probe_gfx1201_v1.s",
        instruction: "s_mul_i32 s17, s16,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_ROWS_PER_GROUP",
    },
    HostGeometry {
        source: "mxfp4_fp8_cost_probe_gfx1201_v1.s",
        instruction: "s_mul_i32 s18, s10,",
        shift: false,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_BLOCK_BYTES",
    },
    HostGeometry {
        source: "mxfp4_fp8_cost_probe_gfx1201_v1.s",
        instruction: "s_lshl_b32 s19, s15,",
        shift: true,
        host: "backends/amd/src/kernels/qwen.rs",
        constant: "GEMM_MXFP4_TOKENS_PER_TILE",
    },
    // The flat copy's workgroup reach. A host that dispatched a different number of workgroups for
    // the same range would leave a hole in the middle of a prefix or write part of it twice, and
    // neither is visible in the bytes that come out — the copy would still be fast and the
    // continuation it fed would still look like a continuation.
    HostGeometry {
        source: "copy_flat_gfx1201_v1.s",
        instruction: "s_mul_i32 s10, s9,",
        shift: false,
        host: "backends/amd/src/kernels/chunk.rs",
        constant: "COPY_QUADS_PER_WORKGROUP",
    },
    // the load-only prefetch's reach a workgroup, launched and as the persistent program's body (TF-P02-140 stage 2)
    HostGeometry {
        source: "prefetch_lines_gfx1201_v1.s",
        instruction: "s_mul_i32 s10, s9,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/tensor.rs",
        constant: "PREFETCHED_SECTORS_A_WORKGROUP",
    },
    HostGeometry {
        source: "phase_prefetch_lines_gfx1201_v1.s",
        instruction: "s_mul_i32 s3, s77,",
        shift: false,
        host: "backends/amd/src/kernels/schedule/tensor.rs",
        constant: "PREFETCHED_SECTORS_A_WORKGROUP",
    },
    // the list copy's ranges share the flat copy's reach (ADR-0049 S24-9)
    HostGeometry {
        source: "copy_list_gfx1201_v1.s",
        instruction: "s_mul_i32 s10, s9,",
        shift: false,
        host: "backends/amd/src/kernels/chunk.rs",
        constant: "COPY_QUADS_PER_WORKGROUP",
    },
];

/// **The MLX affine products' geometry** (TF-P02-079), derived from the family's own list rather
/// than written out twenty-six times: each product's row group, and the token tile of each tiled
/// one. The row groups of the tiled products are `GEMM_AFFINE_ROWS_PER_GROUP` and the single
/// token's `RESIDENT_ROW_GROUP`, as every other single-token product's; the token tiles are the
/// wide tile's own constant and the narrow and micro constants every product shares. No product of
/// the family has a constant block stride (`s_mul_i32 s18, s10,`): its step is the group's, read
/// from the arguments.
fn affine_geometry() -> Vec<HostGeometry> {
    use kernels::mlx_affine::{PRODUCTS, Shape};
    let mut entries = Vec::new();
    for (_, _, shape, source, _) in PRODUCTS {
        let (rows_host, rows) = match shape {
            Shape::Flat | Shape::Column => {
                ("backends/amd/src/kernels/qwen.rs", "RESIDENT_ROW_GROUP")
            }
            Shape::Narrow | Shape::Micro => (
                "backends/amd/src/kernels/affine.rs",
                "GEMM_AFFINE_NARROW_ROWS_PER_GROUP",
            ),
            Shape::Wide => (
                "backends/amd/src/kernels/affine.rs",
                "GEMM_AFFINE_ROWS_PER_GROUP",
            ),
        };
        entries.push(HostGeometry {
            source,
            instruction: "s_mul_i32 s17, s16,",
            shift: false,
            host: rows_host,
            constant: rows,
        });
        let tokens = match shape {
            Shape::Wide => Some((
                "backends/amd/src/kernels/affine.rs",
                "GEMM_AFFINE_TOKENS_PER_TILE",
            )),
            Shape::Narrow => Some((
                "backends/amd/src/kernels/qwen.rs",
                "GEMM_NARROW_TOKENS_PER_TILE",
            )),
            Shape::Micro => Some((
                "backends/amd/src/kernels/qwen.rs",
                "GEMM_MICRO_TOKENS_PER_TILE",
            )),
            Shape::Flat | Shape::Column => None,
        };
        if let Some((host, constant)) = tokens {
            entries.push(HostGeometry {
                source,
                instruction: "s_lshl_b32 s19, s15,",
                shift: true,
                host,
                constant,
            });
        }
    }
    entries
}

/// Every geometry pair: the hand-kept table, then the families that derive theirs.
fn every_geometry() -> Vec<HostGeometry> {
    HOST_GEOMETRY
        .iter()
        .copied()
        .chain(affine_geometry())
        .collect()
}

/// The instruction shapes whose operand is a number the caller must dispatch with.
///
/// **This is the list `unbound_geometry` sweeps the generated sources for.** It is a closed set of
/// shapes rather than a set of files: a new generated program carrying one of them has to be bound
/// to a host constant before `--check` will pass, the way a new emitter carrying a program has to
/// be bound to a source. A geometry operand in a shape not listed here is still invisible, and that
/// limit is recorded in `TF-P01-022` rather than implied away.
const GEOMETRY_INSTRUCTIONS: &[(&str, &str)] = &[
    (
        "s_mul_i32 s17, s16,",
        "the rows one workgroup of a matrix product answers",
    ),
    (
        "s_mul_i32 s14, ttmp9,",
        "the rows one workgroup of a matrix-vector product answers",
    ),
    (
        "s_mul_i32 s18, s10,",
        "the bytes one super-block of the weight plane occupies",
    ),
    (
        "s_mul_i32 s10, s9,",
        "the quads one workgroup of the flat copy moves",
    ),
];

/// The `(source, instruction)` geometry operands in the generated sources that `HOST_GEOMETRY` does
/// not bind to a host constant.
///
/// The card that built `HOST_GEOMETRY` had already found, for programs, that "a list kept by hand
/// is a list somebody eventually forgets to add to" and made `--check` walk the emitter directory
/// instead. It then left the geometry table hand-kept, and four live operands of its own declared
/// class sat outside it. This walks what the tool generates rather than what someone remembered.
fn unbound_geometry(directory: &Path, generated: &[&str]) -> io::Result<Vec<String>> {
    let mut unbound = Vec::new();
    for source in generated {
        let text = std::fs::read_to_string(directory.join(source))?;
        for (instruction, carries) in GEOMETRY_INSTRUCTIONS {
            // an operand that is a register is an argument of the launch, not a number of the program
            let present = text
                .lines()
                .filter_map(|line| line.trim_start().strip_prefix(instruction))
                .any(|operand| {
                    operand
                        .trim_start()
                        .starts_with(|c: char| c.is_ascii_digit())
                });
            if !present {
                continue;
            }
            let bound = every_geometry()
                .iter()
                .any(|entry| entry.source == *source && entry.instruction == *instruction);
            if !bound {
                unbound.push(format!("{source} emits {carries} and nothing declares it"));
            }
        }
    }
    Ok(unbound)
}

/// A caller's constant and the value the generator built the program with, where the number is not
/// visible as an operand in the emitted text and has to be compared against the generator directly.
struct HostConstant {
    generated: u64,
    host: &'static str,
    constant: &'static str,
}

fn host_constants() -> Vec<HostConstant> {
    vec![
        // **NemoChonk Nano's sparse attention**: the positions a row chooses, a head's columns of the index and the listed
        // positions of one chain of a sum, which the backend sizes its planes and grids by.
        HostConstant {
            generated: kernels::nano_sparse::NANO_CHOSEN_POSITIONS as u64,
            host: "backends/amd/src/kernels/nemochonk/sparse.rs",
            constant: "NANO_CHOSEN_POSITIONS",
        },
        HostConstant {
            generated: kernels::nano_sparse::NANO_INDEX_COLUMNS as u64,
            host: "backends/amd/src/kernels/nemochonk/sparse.rs",
            constant: "NANO_INDEX_COLUMNS",
        },
        HostConstant {
            generated: kernels::nano_sparse::NANO_SUM_RUN as u64,
            host: "backends/amd/src/kernels/nemochonk/sparse.rs",
            constant: "NANO_SUM_RUN",
        },
        HostConstant {
            generated: kernels::nano_sparse::SCORE_TILE as u64,
            host: "backends/amd/src/kernels/nemochonk/sparse.rs",
            constant: "SCORE_TILE",
        },
        HostConstant {
            generated: kernels::nano_sparse::NANO_MATCHED_ROWS as u64,
            host: "backends/amd/src/kernels/nemochonk/sparse.rs",
            constant: "NANO_MATCHED_ROWS",
        },
        HostConstant {
            generated: kernels::nano_sparse::NANO_MATCHED_POSITIONS as u64,
            host: "backends/amd/src/kernels/nemochonk/sparse.rs",
            constant: "SCORED_POSITIONS",
        },
        HostConstant {
            generated: kernels::nano_sparse::NANO_SPARSE_SELECT_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_SPARSE_SELECT_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_sparse::NANO_SPARSE_WEIGH_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_SPARSE_WEIGH_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_LONE_VISIT_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LONE_VISIT_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_LONE_COMBINE_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LONE_COMBINE_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_LONE_VISIT_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LONE_VISIT_THREADS",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_LONE_COMBINE_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LONE_COMBINE_THREADS",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_STEP_VISIT_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_STEP_VISIT_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_STEP_COMBINE_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_STEP_COMBINE_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_STEP_ORDER_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_STEP_ORDER_THREADS",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_STEP_GATHER_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_STEP_GATHER_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_staged::NANO_STAGED_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_STAGED_THREADS",
        },
        HostConstant {
            generated: kernels::nano_staged::NANO_STAGED_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_STAGED_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_staged::NANO_LARGEST_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LARGEST_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_rows::NANO_ROWS_VISIT_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_ROWS_VISIT_THREADS",
        },
        HostConstant {
            generated: kernels::nano_rows::NANO_ROWS_VISIT_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_ROWS_VISIT_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_bf16_product::NANO_BF16_ROWS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_BF16_ROWS",
        },
        HostConstant {
            generated: kernels::nano_bf16_product::NANO_BF16_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_BF16_THREADS",
        },
        HostConstant {
            generated: kernels::nano_bf16_product::NANO_BF16_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_BF16_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_bf16_experts::NANO_BF16_EXPERT_ROWS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_BF16_EXPERT_ROWS",
        },
        HostConstant {
            generated: kernels::nano_bf16_experts::NANO_BF16_EXPERT_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_BF16_EXPERT_THREADS",
        },
        HostConstant {
            generated: kernels::nano_bf16_experts::NANO_BF16_EXPERT_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_BF16_EXPERT_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_live::NANO_LIVE_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LIVE_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_picked::NANO_PICKED_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_PICKED_SEGMENT",
        },
        HostConstant {
            generated: kernels::nano_live::NANO_LIVE_LIST as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LIVE_LIST",
        },
        HostConstant {
            generated: kernels::nano_live::NANO_LIVE_SCALES as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_LIVE_SCALES",
        },
        HostConstant {
            generated: kernels::nano_coarse::NANO_COARSE_TILE as u64,
            host: "backends/amd/src/kernels/nemochonk/coarse.rs",
            constant: "CODE_TILE_BYTES",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_STEP_EMBED_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_STEP_EMBED_THREADS",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_STEP_ROWS as u64,
            host: "backends/amd/src/kernels/nemochonk/step.rs",
            constant: "MOST_STEP_ROWS",
        },
        HostConstant {
            generated: kernels::nano_step::NANO_STEP_HEAD_WAVES as u64,
            host: "backends/amd/src/kernels/nemochonk/step.rs",
            constant: "HEAD_WAVES",
        },
        HostConstant {
            generated: kernels::nano_sparse::NANO_BLOCK_POSITIONS as u64,
            host: "backends/amd/src/kernels/nemochonk/seats.rs",
            constant: "BLOCK_POSITIONS",
        },
        HostConstant {
            generated: kernels::nano_int8_codes::NANO_INT8_TABLE_BYTES as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_INT8_TABLE_BYTES",
        },
        HostConstant {
            generated: kernels::nano_grid_product::NANO_GRID_TABLE_BYTES as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "NANO_GRID_TABLE_BYTES",
        },
        // **The routed experts' one-row forms** (the decode fusion series): the rows a workgroup answers, which the
        // host divides a plane by for the grid.
        HostConstant {
            generated: kernels::gemm_q4::EXPERT_FLAT_GROUP_ROWS as u64,
            host: "backends/amd/src/kernels/schedule/routed.rs",
            constant: "Q4_ONE_ROW_PRODUCT_ROWS",
        },
        // **Gemma 4 31B's FP8 cache** (ADR-0050 amendment of 2026-12-07): the norm's fixed key scale and its values'
        // byte run, which the backend checks a model's key norms against and encodes its test pools by.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        HostConstant {
            generated: kernels::gemma4::GEMMA4_FP8_KEY_SCALE as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_FP8_KEY_SCALE",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::GEMMA4_FP8_VALUE_RUN),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_FP8_VALUE_RUN",
        },
        // **Gemma 4's programs' geometry** (ADR-0016 amendment of 2026-12-02, slice 5): what the backend's
        // `emitter::gemma4_program` dispatches and cuts its grids by.
        HostConstant {
            generated: u64::from(kernels::gemma4::NORM_THREADS),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_NORM_THREADS",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::NORM_WIDEST),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_NORM_WIDEST",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::NORM_WIDE_WIDEST),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_NORM_WIDE_WIDEST",
        },
        HostConstant {
            generated: kernels::mxfp4_w4a8::ROWS_SEGMENT_BYTES as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_W4A8_ROWS_SEGMENT",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::HEAD_NORM_SEGMENTS),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_HEAD_NORM_SEGMENTS",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::HEAD_NORM_WIDEST),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_HEAD_NORM_WIDEST",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::GELU_THREADS),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_GELU_THREADS",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::ELEMENT_THREADS),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_ELEMENT_THREADS",
        },
        // **Gemma 4's load-time interleave of a `Q4_0` plane**: its workgroup, its group of rows and its step's bytes.
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_THREADS),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_INTERLEAVE_THREADS",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_GROUP_ROWS),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_INTERLEAVE_GROUP_ROWS",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_STEP_BYTES),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_INTERLEAVE_STEP_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_HALFWORD_RUN),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_INTERLEAVE_HALFWORD_RUN",
        },
        // **Gemma 4's tiled attention** (lever 1 of the 2026-12-03 profile): a seat's slot of tiles and its record.
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_SEAT_TILES as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_TILED_SLOT_TILES",
        },
        // **Gemma 4's full layers' shared walk**: gfx1201's row of the backend's `gemma4_walk_rule`.
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_FULL_WALK_PAIRS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_FULL_WALK_PAIRS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_FULL_RANGE_POSITIONS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_FULL_RANGE_POSITIONS",
        },
        // **The 31B's deep walk** (2026-12-08): gfx1201's row of the same rule.
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_DEEP_FROM_POSITIONS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_DEEP_FROM_POSITIONS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_DEEP_UNITS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_DEEP_UNITS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_PRODUCTS_DEEP_UNITS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_PRODUCTS_DEEP_UNITS",
        },
        // **The `F16` product's 128-token tile's local memory**: its staged weights and activations.
        HostConstant {
            generated: kernels::gemm_f16_blocked::GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_F16_WIDE_GROUP_SEGMENT",
        },
        // **The `Q4_0` product's 128-token tile's local memory**: its staged blocks and activations.
        HostConstant {
            generated: kernels::gemm_q4_0_blocked::GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_Q40_WIDE_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_FULL_GROUP_SEGMENT as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_FULL_GROUP_SEGMENT",
        },
        // **Gemma 4's sliding layers' shared walk**: gfx1201's row of the same rule.
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_SLIDING_WALK_WAVES as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SLIDING_WALK_WAVES",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_SLIDING_RANGE_POSITIONS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SLIDING_RANGE_POSITIONS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_SLIDING_GROUP_SEGMENT as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SLIDING_GROUP_SEGMENT",
        },
        // **Gemma 4's norm chain** (2026-12-05): the distance from one block of the norm's arguments to the next, which
        // the program steps by and the backend writes the chain's blocks at.
        HostConstant {
            generated: u64::from(kernels::gemma4::NORM_BLOCK_BYTES),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "NORM_BLOCK_BYTES",
        },
        // **Gemma 4's walks spread over workgroups** (2026-12-04): gfx1201's row of the same rule, and the region.
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_FULL_WALK_GROUPS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_FULL_WALK_GROUPS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_SLIDING_WALK_GROUPS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SLIDING_WALK_GROUPS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::gemma4_spread_region_bytes(1) as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SPREAD_REGION_BYTES_A_HEAD",
        },
        // **E2B's and E4B's decode programs**: their regions at their eight heads, and E2B's walk
        HostConstant {
            generated: kernels::attention_flash_wide::gemma4_decode_deep_region_bytes(
                8,
                kernels::attention_flash_wide::GEMMA4_E2B_DEEP_UNITS,
            ) as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_E2B_REGION_BYTES",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::gemma4_decode_deep_region_bytes(
                8,
                kernels::attention_flash_wide::GEMMA4_DEEP_UNITS,
            ) as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_E4B_REGION_BYTES",
        },
        // **The 12B's decode programs**: their region at its sixteen heads, under E2B's walk
        HostConstant {
            generated: kernels::attention_flash_wide::gemma4_decode_deep_region_bytes(
                16,
                kernels::attention_flash_wide::GEMMA4_E2B_DEEP_UNITS,
            ) as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_12B_REGION_BYTES",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_E2B_DEEP_FROM_POSITIONS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_E2B_DEEP_FROM_POSITIONS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_E2B_DEEP_UNITS as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_E2B_DEEP_UNITS",
        },
        // **Gemma 4 31B's shared full walk**: its local memory and its region
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_SHARED_GROUP_SEGMENT as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SHARED_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::GEMMA4_PRODUCTS_GROUP_SEGMENT as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_PRODUCTS_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::gemma4_shared_layout(
                32,
                512,
                kernels::attention_flash_wide::GEMMA4_DEEP_UNITS,
            )[2] as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SHARED_REGION_BYTES",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::SEAT_RECORD_BYTES as u64,
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_SEAT_RECORD_BYTES",
        },
        // **The FP8 W8A8 programs' geometry** (TF-P02-139): what the backend's `kernels::fp8_channel`
        // declares its dispatches and group segments by.
        HostConstant {
            generated: kernels::fp8_channel::SEGMENT_BYTES as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "PROMPT_SEGMENT_BYTES",
        },
        HostConstant {
            generated: kernels::fp8_channel::ACTIVATION_SEGMENT_BYTES as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "ACTIVATION_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::fp8_channel::R32_T16.segment_bytes() as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "R32_T16_SEGMENT_BYTES",
        },
        HostConstant {
            generated: kernels::fp8_channel::R64_T16.segment_bytes() as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "R64_T16_SEGMENT_BYTES",
        },
        HostConstant {
            generated: kernels::fp8_channel::R64_T64.segment_bytes() as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "R64_T64_SEGMENT_BYTES",
        },
        HostConstant {
            generated: kernels::fp8_channel::GROUP_ROWS as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "PROMPT_ROWS_PER_GROUP",
        },
        HostConstant {
            generated: kernels::fp8_channel::GROUP_TOKENS as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "PROMPT_TOKENS_PER_TILE",
        },
        HostConstant {
            generated: kernels::fp8_channel::STEP_BYTES as u64,
            host: "backends/amd/src/kernels/fp8_channel.rs",
            constant: "RECORD_STEP_BYTES",
        },
        // **The Flash-Next stream engine's geometry** (TF-P02-138 F3b): what `kernels::stream`'s
        // runner hands the dispatch packets and lays the cache and the history out by.
        HostConstant {
            generated: kernels::stream::THREADS as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_THREADS",
        },
        HostConstant {
            generated: kernels::stream::PRODUCT_ROWS as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_PRODUCT_ROWS",
        },
        HostConstant {
            generated: kernels::stream::PRODUCT_TOKENS as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_PRODUCT_TOKENS",
        },
        HostConstant {
            generated: kernels::stream::PRODUCT_STEP as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_PRODUCT_STEP",
        },
        HostConstant {
            generated: kernels::stream::PRODUCT_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_PRODUCT_SEGMENT",
        },
        HostConstant {
            generated: kernels::stream::GATE_MOST_SLICES as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_GATE_MOST_SLICES",
        },
        HostConstant {
            generated: kernels::stream::NORM_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_NORM_SEGMENT",
        },
        HostConstant {
            generated: kernels::stream::NORM_MOST_GROUP as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_NORM_MOST_GROUP",
        },
        HostConstant {
            generated: kernels::stream::ATTENTION_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_ATTENTION_SEGMENT",
        },
        HostConstant {
            generated: kernels::stream::ATTENTION_GROUP_MOST as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_ATTENTION_GROUP_MOST",
        },
        HostConstant {
            generated: kernels::stream::ATTENTION_HEAD as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_ATTENTION_HEAD",
        },
        HostConstant {
            generated: kernels::stream::CACHE_POSITION as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_CACHE_POSITION",
        },
        HostConstant {
            generated: kernels::stream::PLE_HISTORY as u64,
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_PLE_HISTORY",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_SILU),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_SILU",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_MIX),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_MIX",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_MIX_STREAM),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_MIX_STREAM",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_WRITE),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_WRITE",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_WRITE_EXCHANGE),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_WRITE_EXCHANGE",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_SIGMOID_GATE),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_SIGMOID_GATE",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_BROADCAST),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_BROADCAST",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_ROTARY),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_ROTARY",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_KV_APPEND),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_KV_APPEND",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_WRITE_EXCHANGE_F32),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_WRITE_EXCHANGE_F32",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_ADD),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_ADD",
        },
        HostConstant {
            generated: u64::from(kernels::stream::OP_COPY),
            host: "backends/amd/src/kernels/stream.rs",
            constant: "STREAM_OP_COPY",
        },
        // **The W4A8 expert products' local memory** (TF-P02-138 F3a): every piece sum of a pass, as
        // `kernels::w4a8`'s runner hands the dispatch packet.
        HostConstant {
            generated: kernels::w4a8::GATE_UP_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "W4A8_GATE_UP_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::w4a8::DOWN_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "W4A8_DOWN_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::w4a8::COMBINE_SLOTS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "COMBINE_SLOTS",
        },
        HostConstant {
            generated: kernels::w4a8::PRODUCT_THREADS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "PRODUCT_THREADS",
        },
        HostConstant {
            generated: kernels::w4a8::ELEMENT_THREADS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "ELEMENT_THREADS",
        },
        HostConstant {
            generated: kernels::w4a8::GATE_UP_WMMA_THREADS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "GATE_UP_WMMA_THREADS",
        },
        HostConstant {
            generated: kernels::w4a8::DOWN_WMMA_THREADS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "DOWN_WMMA_THREADS",
        },
        HostConstant {
            generated: kernels::w4a8::WMMA_KERNARG_BYTES as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "ARGUMENT_BYTES",
        },
        HostConstant {
            generated: kernels::w4a8::DOWN_WMMA_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "W4A8_DOWN_WMMA_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::w4a8::WMMA16_TOKENS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "WMMA16_TOKENS",
        },
        HostConstant {
            generated: kernels::w4a8::TILE_PAIRS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "TILE_PAIRS",
        },
        HostConstant {
            generated: kernels::w4a8::GATE_UP_WMMA_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "W4A8_GATE_UP_WMMA_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::w4a8::WMMA_TOKENS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "WMMA_TOKENS",
        },
        HostConstant {
            generated: kernels::w4a8::ROWS_PER_PASS as u64,
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "ROWS_PER_PASS",
        },
        HostConstant {
            generated: u64::from(kernels::w4a8::SLOT_BYTES),
            host: "backends/amd/src/kernels/w4a8.rs",
            constant: "SLOT_BYTES",
        },
        // **A chained greedy step's prologue** (ABI 44 group 41): its one workgroup is a thread a row
        // of the widest chained pass, and the records it arms start where the selection page's do.
        HostConstant {
            generated: kernels::chain_ids::THREADS as u64,
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "CHAIN_ROWS",
        },
        HostConstant {
            generated: u64::from(kernels::chain_ids::PICK_RECORDS_OFFSET),
            host: "backends/amd/src/kernels/selection.rs",
            constant: "PICK_RECORDS_OFFSET",
        },
        // **Lever B's shared attention** (TF-P02-104): its image, its widest workgroup and the word
        // its group count rides in, as `fp8_dispatches` and the dispatch packet read them.
        HostConstant {
            generated: u64::from(kernels::attention_fp8::SHARED_IMAGE_BYTES),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "FP8_SHARED_IMAGE_BYTES",
        },
        HostConstant {
            generated: u64::from(
                kernels::attention_fp8::SHARED_WAVES
                    [kernels::attention_fp8::SHARED_WAVES.len() - 1],
            ),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "FP8_SHARED_WAVES_MOST",
        },
        HostConstant {
            generated: u64::from(kernels::attention_fp8::SHARED_GROUPS_ARGUMENT),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "FP8_SHARED_GROUPS_ARGUMENT",
        },
        // **The FP8 attention's record** (TF-P02-104 lever H): the bytes a query and slice's
        // half-precision record takes, as the partials are cut and laid out by.
        HostConstant {
            generated: u64::from(kernels::attention_fp8::RECORD_BYTES),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "FP8_ACCUMULATOR_BYTES",
        },
        // **The Piper VITS programs** (TF-P02-082): the convolutions' tile, steps and flags, the
        // pointwise operations and the attention's bounds and local memory, as `vits_program.rs`
        // reads them.
        HostConstant {
            generated: u64::from(kernels::vits::CONV_TILE),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_CONV_TILE",
        },
        HostConstant {
            generated: u64::from(kernels::vits::CONV_STEPS),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_CONV_STEPS",
        },
        HostConstant {
            generated: u64::from(kernels::vits::CONV_BIAS),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_CONV_BIAS",
        },
        HostConstant {
            generated: u64::from(kernels::vits::CONV_RESIDUAL),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_CONV_RESIDUAL",
        },
        HostConstant {
            generated: u64::from(kernels::vits::CONV_SLOPE),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_CONV_SLOPE",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_ADD),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_ADD",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_SUB),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_SUB",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_RELU),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_RELU",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_LEAKY),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_LEAKY",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_DIVIDE),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_DIVIDE",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_AFFINE),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_AFFINE",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_COPY),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_COPY",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_FLIP),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_FLIP",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_EMBED),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_EMBED",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_TANH),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_TANH",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_GELU),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_GELU",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_GATE),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_GATE",
        },
        HostConstant {
            generated: u64::from(kernels::vits::OP_EXPAND),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_OP_EXPAND",
        },
        HostConstant {
            generated: u64::from(kernels::vits::ATTENTION_MAX_TOKENS),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_ATTENTION_MAX_TOKENS",
        },
        HostConstant {
            generated: u64::from(kernels::vits::ATTENTION_MAX_KEY_CHANNELS),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_ATTENTION_MAX_KEY_CHANNELS",
        },
        HostConstant {
            generated: u64::from(kernels::vits::ATTENTION_LDS_BYTES),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_ATTENTION_LDS_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::vits::FLAT_THREADS),
            host: "backends/amd/src/emitter/vits_program.rs",
            constant: "VITS_FLAT_THREADS",
        },
        // **The post-norm cross-encoder's programs** (the AMD levers of 2026-12-02): the argument
        // blocks, the product's chunk, the attention's tile, head width and block entry, the
        // LayerNorm's rows a workgroup and values a step, as `post_norm_program.rs` reads them.
        HostConstant {
            generated: u64::from(kernels::post_norm::LINEAR_KERNARG_BYTES),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_LINEAR_KERNARG_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::LINEAR_CHUNK),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_LINEAR_CHUNK",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::ATTENTION_KERNARG_BYTES),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_ATTENTION_KERNARG_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::ATTENTION_TILE),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_ATTENTION_TILE",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::ATTENTION_HEAD_WIDTH),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_ATTENTION_HEAD_WIDTH",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::ATTENTION_BLOCK_BYTES),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_ATTENTION_BLOCK_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::LAYER_NORM_KERNARG_BYTES),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_LAYER_NORM_KERNARG_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::LAYER_NORM_ROWS),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_LAYER_NORM_ROWS",
        },
        HostConstant {
            generated: u64::from(kernels::post_norm::LAYER_NORM_STEP),
            host: "backends/amd/src/emitter/post_norm_program.rs",
            constant: "POST_NORM_LAYER_NORM_STEP",
        },
        // **The Whisper programs** (TF-P02-129): the product's argument block and flags, the
        // widest row, the keys held and the attention's local memory, as `whisper_program.rs` reads them.
        HostConstant {
            generated: u64::from(kernels::whisper::GEMM_KERNARG_BYTES),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_GEMM_KERNARG_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::GEMM_GELU),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_GEMM_GELU",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::GEMM_HALF),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_GEMM_HALF",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::GEMM_HALF_TRANSPOSED),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_GEMM_HALF_TRANSPOSED",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::ROW_CHUNKS),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_ROW_CHUNKS",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::KEYS_HELD),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_KEYS_HELD",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::ATTENTION_WAVES),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_ATTENTION_WAVES",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::ATTENTION_LDS_BYTES),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_ATTENTION_LDS_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::GEMM_DECODE_STEPS),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_GEMM_DECODE_STEPS",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::FLASH_QUERY_TILES),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_FLASH_QUERY_TILES",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::FLASH_KERNARG_BYTES),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_FLASH_KERNARG_BYTES",
        },
        // **The vision tower's three** (ADR-0065): the tanh GELU's flag, the flash attention's
        // padded head and the rotary's head, pairs and argument block.
        HostConstant {
            generated: u64::from(kernels::whisper::GEMM_GELU_TANH),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_GEMM_GELU_TANH",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::FLASH_D80_HEAD_WIDTH),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_FLASH_D80_HEAD_WIDTH",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::ROTARY_HEAD_WIDTH),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_ROTARY_HEAD_WIDTH",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::ROTARY_PAIRS),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_ROTARY_PAIRS",
        },
        HostConstant {
            generated: u64::from(kernels::whisper::ROTARY_KERNARG_BYTES),
            host: "backends/amd/src/emitter/whisper_program.rs",
            constant: "WHISPER_ROTARY_KERNARG_BYTES",
        },
        // **The recurrence's gated norm in `RmsFp8`** (TF-P02-095 S22): where the gate is read,
        // and the head width its sixteen threads a head cover, as the fold in `schedule.rs` uses.
        HostConstant {
            generated: kernels::mxfp4_w4a8::GATED_ARGUMENT as u64,
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "RMS_FP8_GATED_ARGUMENT",
        },
        HostConstant {
            generated: kernels::mxfp4_w4a8::GATED_HEAD as u64,
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "RMS_FP8_GATED_HEAD",
        },
        // **The verify pass's multi-row attention** (TF-P02-021): the rows a workgroup holds and
        // where the run table starts, each written in the generator and in `chunk.rs`, which cuts
        // the runs and sizes the segment.
        HostConstant {
            generated: u64::from(kernels::attention_decode_rows::ROWS),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "ATTENTION_DECODE_ROWS",
        },
        HostConstant {
            generated: u64::from(kernels::attention_wide_rows::ROWS),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "ATTENTION_WIDE_ROWS",
        },
        HostConstant {
            generated: u64::from(kernels::attention_wide_rows::SEGMENT),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "ATTENTION_WIDE_ROWS_SEGMENT",
        },
        HostConstant {
            generated: u64::from(kernels::attention_wide_rows::RUN_TABLE_OFFSET),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "ATTENTION_WIDE_ROWS_TABLE",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::MIRROR_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_MIRROR_ARGUMENT",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::DFLASH_KEY_SPLITS as u64,
            host: "backends/amd/src/kernels/dflash.rs",
            constant: "DFLASH_KEY_SPLITS",
        },
        // **Dispatch lever D's head preparation** (TF-P02-104): the head, the rotated width and the
        // cache row it is generated for, which `prepares_heads_fp8` admits.
        HostConstant {
            generated: u64::from(kernels::small::HEAD_PREPARATION_WIDTH),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "HEAD_PREPARATION_WIDTH",
        },
        HostConstant {
            generated: u64::from(kernels::small::HEAD_PREPARATION_ROTATED),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "HEAD_PREPARATION_ROTATED",
        },
        HostConstant {
            generated: u64::from(kernels::small::HEAD_PREPARATION_CACHE_ROW),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "HEAD_PREPARATION_CACHE_ROW",
        },
        // and where it reads its row fold on a batched step
        HostConstant {
            generated: u64::from(kernels::small::HEAD_PREPARATION_FOLD_ARGUMENT),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "HEAD_PREPARATION_FOLD_ARGUMENT",
        },
        // **Dispatch lever E's gate** (TF-P02-104): where it reads the other card's gather.
        HostConstant {
            generated: kernels::small::SIGMOID_GATE_PEER_ARGUMENT as u64,
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "SIGMOID_GATE_PEER_ARGUMENT",
        },
        // and where it reads the tile it stores a batched step's rows into
        HostConstant {
            generated: kernels::small::SIGMOID_GATE_TILE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "SIGMOID_GATE_TILE_ARGUMENT",
        },
        // and how far a flat row of the gather reaches past this card's heads (the flat rows)
        HostConstant {
            generated: kernels::small::SIGMOID_GATE_ROW_ARGUMENT as u64,
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "SIGMOID_GATE_ROW_ARGUMENT",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::DFLASH_SPLIT_ARGUMENT as u64,
            host: "backends/amd/src/kernels/dflash.rs",
            constant: "DFLASH_SPLIT_ARGUMENT",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::DFLASH_SPLIT_REGION as u64,
            host: "backends/amd/src/kernels/dflash.rs",
            constant: "DFLASH_SPLIT_REGION",
        },
        // **The DSpine drafter's attention over every seat** (TF-P02-104 S4): a seat's record and its
        // workgroups, as a shift.
        HostConstant {
            generated: kernels::attention_flash_wide::SEAT_RECORD_BYTES as u64,
            host: "backends/amd/src/kernels/dspine.rs",
            constant: "SEAT_RECORD_BYTES",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::DSPINE_SEAT_SHIFT as u64,
            host: "backends/amd/src/kernels/dspine.rs",
            constant: "DSPINE_SEAT_SHIFT",
        },
        // **The DSpine drafter's attention** (TF-P02-104 S3): its splits and their scratch region.
        HostConstant {
            generated: kernels::attention_flash_wide::DSPINE_KEY_SPLITS as u64,
            host: "backends/amd/src/kernels/dflash.rs",
            constant: "DSPINE_KEY_SPLITS",
        },
        HostConstant {
            generated: kernels::attention_flash_wide::DSPINE_SPLIT_REGION as u64,
            host: "backends/amd/src/kernels/dflash.rs",
            constant: "DSPINE_SPLIT_REGION",
        },
        HostConstant {
            generated: kernels::recurrence::CONV_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "DELTA_CONV_ARGUMENT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::GLU_T16_UP_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_T16_GLU_UP_ARGUMENT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::MIRROR_ROWS_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_MIRROR_ROWS_ARGUMENT",
        },
        // the bit of the mirror's tokens word that sends it as BF16 (TF-P02-104)
        HostConstant {
            generated: u64::from(kernels::gemm_mxfp4::MIRROR_BF16),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_MIRROR_BF16",
        },
        // **The routed feed-forward's programs** (ADR-0066): their workgroups and the router's
        // and the sort's local memory, as `program.rs` dispatches them.
        HostConstant {
            generated: kernels::moe::ROUTE_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_ROUTE_THREADS",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_ROUTE_PARTIAL_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_ROUTE_PARTIALS_THREADS",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_ROUTE_PASSES as u64,
            host: "backends/amd/src/kernels/schedule/routed.rs",
            constant: "ROUTE_E256_PASSES",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_ROUTE_ROWS_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_ROUTE_PARTIALS_ROWS_THREADS",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_ROUTE_ROWS_ROWS as u64,
            host: "backends/amd/src/kernels/schedule/routed.rs",
            constant: "ROUTE_E256_ROWS_ROWS",
        },
        HostConstant {
            generated: kernels::moe::ROUTE_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_ROUTE_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::moe::GROUP_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_GROUP_THREADS",
        },
        HostConstant {
            generated: kernels::moe::GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_GROUP_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::moe::SORT_ROWS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_GROUP_E256_ROWS",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_GROUP_E256_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_ROUTE_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_ROUTE_E256_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::gemm_q4::EXPERTS_GLU_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "Q4_EXPERTS_GLU_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::gemm_q4::EXPERTS_GLU_TILE_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "Q4_EXPERTS_GLU_TILE_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_GROUP_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_GROUP_E256_THREADS",
        },
        HostConstant {
            generated: kernels::qsa::SELECT_MOST_BLOCKS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "QSA_SELECT_MOST_BLOCKS",
        },
        HostConstant {
            generated: kernels::qsa::PREP_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "QSA_INDEX_PREP_THREADS",
        },
        HostConstant {
            generated: kernels::qsa::PREP_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "QSA_INDEX_PREP_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::qsa::SCORE_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "QSA_INDEX_SCORES_THREADS",
        },
        HostConstant {
            generated: kernels::qsa::SCORE_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "QSA_INDEX_SCORES_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::qsa::SELECT_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "QSA_INDEX_SELECT_THREADS",
        },
        HostConstant {
            generated: kernels::qsa::SELECT_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "QSA_INDEX_SELECT_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::moe::QWEN4_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_GROUP_E256_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::moe::GATHER_HALF_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_GATHER_THREADS",
        },
        HostConstant {
            generated: kernels::moe::COMBINE_THREADS as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "MOE_COMBINE_THREADS",
        },
        HostConstant {
            generated: kernels::recurrence::DELTA_RULE_SEGMENT as u64,
            host: "backends/amd/src/kernels/program.rs",
            constant: "DELTA_RULE_SEGMENT",
        },
        HostConstant {
            generated: u64::from(kernels::attention_wide_rows::GRID_SLICES_OFFSET),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "ATTENTION_WIDE_ROWS_SLICES",
        },
        HostConstant {
            generated: u64::from(kernels::attention_decode_rows::RUN_TABLE_OFFSET),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "ATTENTION_DECODE_ROWS_TABLE",
        },
        // **The decode attention's walk and its widest cut**: where a dispatch says how many of a
        // head's slices one workgroup walks, and the most slices the multi-row program folds.
        HostConstant {
            generated: u64::from(kernels::attention_decode::WALK_WORD),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "ATTENTION_DECODE_WALK_WORD",
        },
        HostConstant {
            generated: u64::from(kernels::attention_decode_rows::SLICES_MOST),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "ATTENTION_DECODE_SPLIT_MOST",
        },
        // **The tensor-graph programs' words** (TF-P02-080 S6): the workgroup width the host
        // divides a count by, the Conv tile, the selector and flag words, and the geometry
        // block's record size — each written once in the generator and once beside the builders
        // in `emitter/graph_program.rs`, and compared here.
        HostConstant {
            generated: u64::from(kernels::graph_common::THREADS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_THREADS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TILE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TILE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::RELU),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_RELU",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::BIAS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_BIAS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::RELU),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_RELU",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::SIGMOID),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_SIGMOID",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::HARDSIGMOID),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_HARDSIGMOID",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TRANSPOSE_BIAS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TRANSPOSE_BIAS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::COPY_SIGMOID),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_COPY_SIGMOID",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::COPY_SCATTER),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_COPY_SCATTER",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::ADD_MUL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_ADD_MUL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::ADD_SUB),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_ADD_SUB",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::ADD_DIV),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_ADD_DIV",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::SQRT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_SQRT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::SQUARE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_SQUARE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::RECIPROCAL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_RECIPROCAL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::CLIP),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_CLIP",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::CAST_COPY),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_CAST_COPY",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::CAST_TO_BOOL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_CAST_TO_BOOL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::CAST_FROM_BOOL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_CAST_FROM_BOOL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::CAST_BOOL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_CAST_BOOL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::BYTE_TABLE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_BYTE_TABLE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::ADD_PRELU),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_ADD_PRELU",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::ADD_EQUAL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_ADD_EQUAL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::COPY_PAD),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_COPY_PAD",
        },
        HostConstant {
            generated: u64::from(kernels::graph_unary::FILL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_UNARY_FILL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_math::LAYERNORM_ROWS_PER_GROUP),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_LAYERNORM_ROWS_PER_GROUP",
        },
        HostConstant {
            generated: u64::from(kernels::graph_transcend::ERF),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSCEND_ERF",
        },
        HostConstant {
            generated: u64::from(kernels::graph_transcend::TANH),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSCEND_TANH",
        },
        HostConstant {
            generated: u64::from(kernels::graph_transcend::SIN),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSCEND_SIN",
        },
        HostConstant {
            generated: u64::from(kernels::graph_transcend::COS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSCEND_COS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_transcend::EXP),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSCEND_EXP",
        },
        HostConstant {
            generated: u64::from(kernels::graph_transcend::SOFTPLUS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSCEND_SOFTPLUS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::POINTWISE_TILE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POINTWISE_TILE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::POINTWISE_GROUP_SEGMENT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POINTWISE_GROUP_SEGMENT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_OPERANDS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_OPERANDS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_RANK),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_RANK",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_RECORD_BYTES),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_RECORD_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_STREAM_RIGHT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_STREAM_RIGHT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::EDGE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_EDGE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::BATCHED_WEIGHTS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_BATCHED_WEIGHTS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::SILU),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_SILU",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::SILU_SIGMOID_FIRST),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_SILU_SIGMOID_FIRST",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_OPERATIONS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_OPERATIONS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_FIELD_BITS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_FIELD_BITS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_A_CHANNEL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_A_CHANNEL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_ADD),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_ADD",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_MUL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_MUL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_ADD_RIGHT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_ADD_RIGHT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_MUL_RIGHT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_MUL_RIGHT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_RELU),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_RELU",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_HARDSIGMOID),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_HARDSIGMOID",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_HARDSWISH),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_HARDSWISH",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_HARDSWISH_SWAPPED),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_HARDSWISH_SWAPPED",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_SIGMOID),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_SIGMOID",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_SUM),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_SUM",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_SUM_RIGHT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_SUM_RIGHT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_TENSOR_AT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_TENSOR_AT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_AT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_AT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::TAIL_OPERANDS_AT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CONV_TAIL_OPERANDS_AT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::DIRECT_TILE_CHANNELS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_DIRECT_TILE_CHANNELS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::DIRECT_TILE_NARROW_CHANNELS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_DIRECT_TILE_NARROW_CHANNELS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::DIRECT_TILE_PIXELS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_DIRECT_TILE_PIXELS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::DIRECT_TILE_THREADS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_DIRECT_TILE_THREADS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::POINTWISE_WAVE_CHANNELS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POINTWISE_WAVE_CHANNELS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::POINTWISE_WAVE_NARROW_CHANNELS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POINTWISE_WAVE_NARROW_CHANNELS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::POINTWISE_WAVE_PIXELS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POINTWISE_WAVE_PIXELS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::POINTWISE_WAVE_THREADS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POINTWISE_WAVE_THREADS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_pool::POOL_PLANES_PER_GROUP),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POOL_PLANES_PER_GROUP",
        },
        HostConstant {
            generated: u64::from(kernels::graph_pool::POOL_WAVE_CHUNK),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POOL_WAVE_CHUNK",
        },
        HostConstant {
            generated: u64::from(kernels::graph_pool::POOL_GROUP_SEGMENT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POOL_GROUP_SEGMENT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_pool::POOL_TREE_PARTIALS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POOL_TREE_PARTIALS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_pool::POOL_TREE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POOL_TREE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::TRANSPOSE_TILE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSPOSE_TILE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::TRANSPOSE_GROUP_SEGMENT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_TRANSPOSE_GROUP_SEGMENT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_SHIFT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_SHIFT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_RELU),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_RELU",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_SIGMOID),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_SIGMOID",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_SQRT),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_SQRT",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_SQUARE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_SQUARE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_RECIPROCAL),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_RECIPROCAL",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_HARDSWISH),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_HARDSWISH",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_HARDSWISH_SWAPPED),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_HARDSWISH_SWAPPED",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::CHAIN_UNARY_HARDSIGMOID),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_CHAIN_UNARY_HARDSIGMOID",
        },
        HostConstant {
            generated: u64::from(kernels::graph_conv::POINTWISE_THREADS),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_POINTWISE_THREADS",
        },
        HostConstant {
            generated: u64::from(kernels::graph_math::SOFTMAX_ROWS_PER_GROUP),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_SOFTMAX_ROWS_PER_GROUP",
        },
        HostConstant {
            generated: u64::from(kernels::graph_math::SOFTMAX_ROW_A_LANE),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_SOFTMAX_ROW_A_LANE",
        },
        HostConstant {
            generated: u64::from(kernels::graph_math::SOFTMAX_LANE_ROW),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_SOFTMAX_LANE_ROW",
        },
        HostConstant {
            generated: u64::from(kernels::graph_gather::AXIS_RECORD_BYTES),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_AXIS_RECORD_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::graph_resize_linear::TAP_ENTRY_BYTES),
            host: "backends/amd/src/emitter/graph_program.rs",
            constant: "GRAPH_RESIZE_TAP_BYTES",
        },
        // **The two the geometry table did not carry until `TF-P02-047` stage five.** Both are
        // multiplied into the prefill attention's address arithmetic as immediates, and the prefill
        // attention is `Stage::Attention` of the serving engine — so a model width that drifted from
        // the emitted one would have addressed the wrong row of the query and folded the result into
        // an answer nobody compares. The head count was paired and the pairing caught exactly that
        // mistake the same day; these two were not.
        HostConstant {
            generated: kernels::attention_flash::QUERY_STRIDE as u64,
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "HIDDEN",
        },
        HostConstant {
            generated: kernels::attention_flash::KV_STRIDE as u64,
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "KV_ELEMENTS",
        },
        // The block the cache is cut into. Every kernel that reads it derives an address from this
        // and the host's pool and block table are cut by it, so the two drifting would put a
        // position where nobody looks for it.
        HostConstant {
            generated: u64::from(kernels::BLOCK_POSITIONS),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "KV_BLOCK_POSITIONS",
        },
        HostConstant {
            generated: u64::from(kernels::attention_decode::HEADS_PER_WAVE),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "ATTENTION_DECODE_HEADS_PER_GROUP",
        },
        HostConstant {
            generated: u64::from(kernels::attention_decode::HEADS),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "ATTENTION_DECODE_PROGRAM_HEADS",
        },
        HostConstant {
            generated: u64::from(kernels::attention_decode::WAVES),
            host: "backends/amd/src/kernels/chunk.rs",
            constant: "ATTENTION_DECODE_WAVES",
        },
        HostConstant {
            generated: kernels::delta_chunked::SPLIT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "DELTA_CHUNKED_SPLIT",
        },
        HostConstant {
            generated: kernels::delta_wmma::SLICES as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "DELTA_WMMA_SLICES",
        },
        HostConstant {
            generated: kernels::delta_split::SLICES as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "DELTA_SPLIT_SLICES",
        },
        HostConstant {
            generated: kernels::recurrence::TILE as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "ATTENTION_TILE_TOKENS",
        },
        // The workgroup size of the matrix products, which is the wave count each generator built
        // its program for times a wave. The caller declares it a second time, in a second crate,
        // as `QwenOp::threads()` — three independent `FLAT_WAVES` and three independent
        // `TILED_WAVES` against one number each, with nothing comparing them until now. One entry
        // per generator, because the three constants can move apart.
        HostConstant {
            generated: (WAVE * kernels::gemm_q4::FLAT_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_SINGLE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_q6::FLAT_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_SINGLE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_q8::FLAT_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_SINGLE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_nvfp4::FLAT_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_SINGLE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_nvfp4::TILED_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_TILED_WORKGROUP_THREADS",
        },
        // The MXFP4 and BF16 products' workgroups and the slot the MXFP4 ones read `2^14` from
        // (TF-P02-095).
        HostConstant {
            generated: (WAVE * kernels::gemm_mxfp4::FLAT_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_SINGLE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_mxfp4::TILED_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_TILED_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_bf16::FLAT_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_SINGLE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_bf16::TILED_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_TILED_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::TENSOR_SCALE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_TENSOR_SCALE_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::VALUES_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_VALUES_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::INDICES_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_INDICES_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::ACTIVATION_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_ACTIVATION_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::WEIGHTS_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_WEIGHTS_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::STEPS_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_STEPS_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::CANDIDATE_SHIFT_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_CANDIDATE_SHIFT_ARGUMENT",
        },
        // The BF16 products' widening word (2026-12-15): where the host writes `2^k`'s bits.
        HostConstant {
            generated: kernels::gemm_bf16::SCALE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/product.rs",
            constant: "BF16_SCALE_ARGUMENT",
        },
        // Gemma 4's interleave program's measuring mode (2026-12-16): its mode word and the BF16 step it reads.
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_MEASURE),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_INTERLEAVE_MEASURE",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_MEASURE_STEP_BYTES),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_MEASURE_STEP_BYTES",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_NARROW),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_INTERLEAVE_NARROW",
        },
        HostConstant {
            generated: u64::from(kernels::gemma4::INTERLEAVE_SCALE_ARGUMENT),
            host: "backends/amd/src/emitter/gemma4_program.rs",
            constant: "GEMMA4_INTERLEAVE_SCALE_ARGUMENT",
        },
        // VoxCPM2's epilogue of the tiled `Q8_0` products (`vox::product_epilogue`): where it reads its words and which
        // operation each mode names.
        HostConstant {
            generated: kernels::vox::PRODUCT_EPILOGUE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "PRODUCT_EPILOGUE_ARGUMENT",
        },
        HostConstant {
            generated: u64::from(kernels::vox::EPILOGUE_SILU_MUL),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "EPILOGUE_SILU_MUL",
        },
        HostConstant {
            generated: u64::from(kernels::vox::EPILOGUE_ROPE_KV),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "EPILOGUE_ROPE_KV",
        },
        HostConstant {
            generated: u64::from(kernels::vox::EPILOGUE_ROTATE),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "EPILOGUE_ROTATE",
        },
        // The stream read's fold in the one-row `Q8_0` and BF16 products (`gemm_q8::stream_fold`): where it reads its
        // word and which operation each code names.
        HostConstant {
            generated: kernels::gemm_q8::STREAM_FOLD_ARGUMENT as u64,
            host: "backends/amd/src/kernels/product.rs",
            constant: "STREAM_FOLD_ARGUMENT",
        },
        HostConstant {
            generated: u64::from(kernels::gemm_q8::STREAM_FOLD_SILU),
            host: "backends/amd/src/kernels/product.rs",
            constant: "STREAM_FOLD_SILU",
        },
        HostConstant {
            generated: u64::from(kernels::gemm_q8::STREAM_FOLD_MIX),
            host: "backends/amd/src/kernels/product.rs",
            constant: "STREAM_FOLD_MIX",
        },
        HostConstant {
            generated: u64::from(kernels::gemm_q8::STREAM_FOLD_SILU_MUL),
            host: "backends/amd/src/kernels/product.rs",
            constant: "STREAM_FOLD_SILU_MUL",
        },
        HostConstant {
            generated: u64::from(kernels::gemm_q8::STREAM_FOLD_GATE),
            host: "backends/amd/src/kernels/product.rs",
            constant: "STREAM_FOLD_GATE",
        },
        HostConstant {
            generated: kernels::rerank::SLICE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_SLICE_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::SCATTER_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_SCATTER_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::SCATTER_STRIDE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_SCATTER_STRIDE_ARGUMENT",
        },
        HostConstant {
            generated: kernels::rerank::THREADS as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_THREADS",
        },
        HostConstant {
            generated: kernels::rerank::BATCH_STEPS as u64,
            host: "backends/amd/src/kernels/rerank.rs",
            constant: "RERANK_BATCH_STEPS",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::EXCHANGE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_EXCHANGE_ARGUMENT",
        },
        HostConstant {
            generated: kernels::small::ELEMENTWISE_EXCHANGE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "ELEMENTWISE_EXCHANGE_ARGUMENT",
        },
        HostConstant {
            generated: kernels::norm_row::EXCHANGE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "RMS_EXCHANGE_ARGUMENT",
        },
        HostConstant {
            generated: u64::from(kernels::dspine::RANK_SUM_MAX_RANKS),
            host: "backends/amd/src/kernels/dspine.rs",
            constant: "RANK_SUM_MAX_RANKS",
        },
        HostConstant {
            generated: u64::from(kernels::norm_row::EXCHANGE_FORMS),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "RMS_EXCHANGE_FORMS",
        },
        HostConstant {
            generated: u64::from(kernels::small::OPERAND_ROUNDED),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "OPERAND_ROUNDED",
        },
        HostConstant {
            generated: u64::from(kernels::small::OPERAND_STORED),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "OPERAND_STORED",
        },
        HostConstant {
            generated: u64::from(kernels::small::OPERAND_B_SHIFT),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "OPERAND_B_SHIFT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::SPLIT_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_SPLIT_ARGUMENT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::ACCUMULATE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_ACCUMULATE_ARGUMENT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::CUT_ROWS_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_CUT_ROWS_ARGUMENT",
        },
        // The canonical depth's cut (ADR-0049 slice S24-3): the levels a cut sum keeps, where the
        // tiled products keep levels one and two, and the group segment the pipelined ones keep
        // them in.
        HostConstant {
            generated: u64::from(kernels::gemm_mxfp4::CUT_LEVELS),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_CUT_LEVELS",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::CUT_LEVEL_ONE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_CUT_LEVEL_ONE_ARGUMENT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::CUT_LEVEL_TWO_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_CUT_LEVEL_TWO_ARGUMENT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::pipelined_cut_segment(kernels::gemm_mxfp4::FLAT_WAVES)
                as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_T1_CUT_SEGMENT",
        },
        HostConstant {
            generated: kernels::gemm_mxfp4::pipelined_cut_segment(kernels::gemm_mxfp4::MICRO_WAVES)
                as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MXFP4_T16_CUT_SEGMENT",
        },
        HostConstant {
            generated: kernels::mx_quantize::THREADS as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "MX_QUANTIZE_THREADS",
        },
        HostConstant {
            generated: kernels::activation::FP8_TAIL_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SILU_FP8_TAIL_ARGUMENT",
        },
        HostConstant {
            generated: kernels::activation::FP8_GROUPS_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SILU_FP8_GROUPS_ARGUMENT",
        },
        HostConstant {
            generated: kernels::activation::FP8_GROUP_SEGMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SILU_FP8_GROUP_SEGMENT",
        },
        HostConstant {
            generated: u64::from(kernels::norm_row::FP8_MODE),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "NORM_FP8_MODE",
        },
        HostConstant {
            generated: kernels::mx_quantize::FP8_GROUP_SEGMENT_BYTES as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "FP8_QUANTIZE_GROUP_SEGMENT",
        },
        // The interleave group the `Q8_0` gather walks a table by, and the group the resident
        // address formula and every interleaved product cut the same table into.
        HostConstant {
            generated: kernels::embed_q8::INTERLEAVE as u64,
            host: "backends/amd/src/kernels/resident.rs",
            constant: "INTERLEAVE",
        },
        // **The MLX affine family** (TF-P02-079): its workgroups, the slot its group's shift is read
        // from, its gather's threads, and the step the transcoder writes.
        HostConstant {
            generated: (WAVE * kernels::mlx_affine::TILED_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_TILED_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::mlx_affine::FLAT_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_SINGLE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: kernels::mlx_affine::GROUP_SHIFT_ARGUMENT as u64,
            host: "backends/amd/src/kernels/affine.rs",
            constant: "AFFINE_GROUP_SHIFT_ARGUMENT",
        },
        HostConstant {
            generated: kernels::mlx_affine::GATHER_THREADS as u64,
            host: "backends/amd/src/kernels/affine.rs",
            constant: "AFFINE_GATHER_THREADS",
        },
        HostConstant {
            generated: kernels::mlx_affine::STEP_COLUMNS as u64,
            host: "crates/execution-artifact/src/affine.rs",
            constant: "AFFINE_STEP_COLUMNS",
        },
        // The step the `Q8_0` gather walks a row by, held to the resident layout's in the backend.
        HostConstant {
            generated: kernels::embed_q8::STEP_BYTES as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "EMBED_Q8_STEP_BYTES",
        },
        // Where the NVFP4 products read the tensor's scale among their arguments: the host writes it
        // there and nothing else in the argument block names that slot.
        HostConstant {
            generated: kernels::gemm_nvfp4::TENSOR_SCALE_ARGUMENT as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_TENSOR_SCALE_ARGUMENT",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_q4::WIDE_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_Q4_WIDE_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_q4::NARROW_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_Q4_NARROW_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_q6::NARROW_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_Q6_NARROW_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_q6::TILED_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_TILED_WORKGROUP_THREADS",
        },
        HostConstant {
            generated: (WAVE * kernels::gemm_q8::WIDE_WAVES) as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_Q8_WIDE_WORKGROUP_THREADS",
        },
        // The nucleus sampler's geometry. Every one of these is a number the *caller* has to get
        // right for a program generated with it: the workgroup count decides how the row is cut,
        // the slot count decides how large the scratch tables are and in what order the draw walks
        // them, and the granule decides where the padding starts. A caller that dispatched a
        // different number would read another workgroup's partials and answer a token from them.
        HostConstant {
            generated: kernels::gemm_q4::split_group_segment(1, 1, kernels::gemm_q4::TILED_WAVES)
                as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "GEMM_MICRO_GROUP_SEGMENT",
        },
        HostConstant {
            generated: kernels::sampling::THREADS as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_THREADS",
        },
        HostConstant {
            generated: kernels::sampling::WORKGROUPS as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_WORKGROUPS",
        },
        HostConstant {
            generated: kernels::sampling::SLOTS as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_SLOTS",
        },
        HostConstant {
            generated: kernels::sampling::MAX_WALK as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_MAX_WALK",
        },
        HostConstant {
            generated: kernels::sampling::STATE_BYTES as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_STATE_BYTES",
        },
        // The row-table entry of the folded kernels (`TF-P02-066`). The prologue shifts the row
        // index by the entry's width and the host writes one entry per row at the same stride; a
        // host that wrote a wider entry would have every row past the first read another row's
        // deltas.
        HostConstant {
            generated: u64::from(asm::ROW_ENTRY_BYTES),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "ROW_ENTRY_BYTES",
        },
        HostConstant {
            generated: kernels::sampling::GRANULE as u64,
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_GRANULE",
        },
        // **The IMROPE position table's row** (ADR-0065 slice S4a-2): the program shifts a row by
        // its width and the engine writes three ids and a pad a row at the same stride; a host
        // that wrote another width would turn every row past the first at another row's ids.
        HostConstant {
            generated: u64::from(kernels::small::IMROPE_POSITION_ROW_BYTES),
            host: "backends/amd/src/kernels/schedule.rs",
            constant: "IMROPE_POSITION_ROW_BYTES",
        },
        // And the words the two sides read each other by: which pass a dispatch is, and what the
        // status the host reads back means. These are an ABI between a generated program and a
        // caller in another crate, which is exactly the pair this table exists for.
        HostConstant {
            generated: u64::from(kernels::sampling::PHASE_SCALE),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_PASS_SCALE",
        },
        HostConstant {
            generated: u64::from(kernels::sampling::PHASE_TOTAL),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_PASS_TOTAL",
        },
        HostConstant {
            generated: u64::from(kernels::sampling::PHASE_WALK),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_PASS_WALK",
        },
        HostConstant {
            generated: u64::from(kernels::sampling::PHASE_RESOLVE),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_PASS_RESOLVE",
        },
        HostConstant {
            generated: u64::from(kernels::sampling::STATUS_DRAWN),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_STATUS_DRAWN",
        },
        HostConstant {
            generated: u64::from(kernels::sampling::STATUS_TOO_WIDE),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_STATUS_TOO_WIDE",
        },
        HostConstant {
            generated: u64::from(kernels::sampling::STATUS_NO_CANDIDATE),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_STATUS_NO_CANDIDATE",
        },
        HostConstant {
            generated: u64::from(kernels::sampling::STATUS_NOT_A_NUMBER),
            host: "backends/amd/src/kernels/qwen.rs",
            constant: "SAMPLING_STATUS_NOT_A_NUMBER",
        },
        // **VoxCPM2's operations program** (ADR-0071): each operation's number, the widths its column-cut operations
        // take, the cache block, the widest norm and the attention's heads, which the backend's plans name.
        HostConstant {
            generated: u64::from(kernels::vox::OP_ADD_NORM),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_ADD_NORM",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_ROPE_KV),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_ROPE_KV",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_TOKENS),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_TOKENS",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_SCATTER),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_SCATTER",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_BIAS_ACT),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_BIAS_ACT",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_SILU_MUL),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_SILU_MUL",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_CFG_EULER),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_CFG_EULER",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_SMALL),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_SMALL",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_DEPTHWISE),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_DEPTHWISE",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_KEEP),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_KEEP",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_UP_GATHER),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_UP_GATHER",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_LAST),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_LAST",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_IM2COL),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_IM2COL",
        },
        HostConstant {
            generated: u64::from(kernels::vox::OP_DENSE),
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "OP_DENSE",
        },
        HostConstant {
            generated: kernels::vox::BLOCK_POSITIONS as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "BLOCK_POSITIONS",
        },
        HostConstant {
            generated: kernels::vox::SMALL_COLUMNS as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "SMALL_COLUMNS",
        },
        HostConstant {
            generated: kernels::vox::DENSE_COLUMNS as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "DENSE_COLUMNS",
        },
        HostConstant {
            generated: kernels::vox::NORM_MOST_WIDTH as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "NORM_MOST_WIDTH",
        },
        HostConstant {
            generated: kernels::vox::ROPE_HEADS as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "HEADS",
        },
        HostConstant {
            generated: kernels::vox::ROPE_KV_HEADS as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "KV_HEADS",
        },
        HostConstant {
            generated: kernels::vox::ROPE_HEAD_DIM as u64,
            host: "backends/amd/src/kernels/voxcpm2.rs",
            constant: "ATTENTION_HEAD_WIDTH",
        },
    ]
}

/// Lanes in one wave of this target, which is what turns a wave count into a workgroup size.
const WAVE: usize = 32;

/// The number an instruction carries in a generated program.
fn emitted_number(source: &Path, instruction: &str, shift: bool) -> io::Result<u64> {
    let text = std::fs::read_to_string(source)?;
    let line = text
        .lines()
        .find(|line| line.trim_start().starts_with(instruction))
        .ok_or_else(|| io::Error::other(format!("{source:?} has no `{instruction}`")))?;
    let digits = line
        .rsplit(',')
        .next()
        .unwrap_or_default()
        .split("//")
        .next()
        .unwrap_or_default()
        .trim();
    let value: u64 = digits
        .parse()
        .map_err(|_| io::Error::other(format!("`{digits}` in {source:?} is not a number")))?;
    Ok(if shift { 1 << value } else { value })
}

/// The value a `pub const` in a Rust source is written with, underscores and a type suffix allowed.
fn declared_constant(host: &Path, name: &str) -> io::Result<u64> {
    let text = std::fs::read_to_string(host)?;
    let marker = format!("const {name}: ");
    let start = text
        .find(&marker)
        .ok_or_else(|| io::Error::other(format!("{host:?} does not declare {name}")))?;
    let body = &text[start + marker.len()..];
    let equals = body
        .find('=')
        .ok_or_else(|| io::Error::other(format!("{name} has no value")))?;
    let end = body[equals..]
        .find(';')
        .ok_or_else(|| io::Error::other(format!("{name} is unterminated")))?;
    // **Digits only, and nothing else in the value.** This used to keep the ASCII digits and drop
    // everything else, so `= 25 * 6` read as `256` and would have agreed with an emitted `256`
    // while the constant is `150`, and `= 0x100` read as `100`. A value this cannot read exactly is
    // a refusal, because a pair compared against a misread number is worse than a pair nobody
    // compares.
    let value = body[equals + 1..equals + end].trim();
    let digits: String = value
        .chars()
        .take_while(|character| character.is_ascii_digit() || *character == '_')
        .filter(char::is_ascii_digit)
        .collect();
    let suffix =
        value.trim_start_matches(|character: char| character.is_ascii_digit() || character == '_');
    let suffixed = matches!(
        suffix,
        "" | "u8" | "u16" | "u32" | "u64" | "usize" | "i32" | "i64" | "isize"
    );
    if digits.is_empty() || !suffixed {
        return Err(io::Error::other(format!(
            "{name} is written as `{value}`, which is not a plain number this can compare"
        )));
    }
    digits
        .parse()
        .map_err(|_| io::Error::other(format!("{name} is not a plain number")))
}

/// The assembled program an emitter module carries, whether it is written as a hexadecimal string
/// or as a byte array.
fn carried_program(text: &str, constant: &str) -> io::Result<Vec<u8>> {
    let opening = format!("const {constant}: &str = \"");
    if let Some(start) = text.find(&opening) {
        let body = &text[start + opening.len()..];
        let end = body
            .find('"')
            .ok_or_else(|| io::Error::other("the program is unterminated"))?;
        let digits = &body[..end];
        if !digits.len().is_multiple_of(2) {
            return Err(io::Error::other("the program has half a byte"));
        }
        return (0..digits.len() / 2)
            .map(|index| {
                u8::from_str_radix(&digits[index * 2..index * 2 + 2], 16)
                    .map_err(|_| io::Error::other("the program is not hexadecimal"))
            })
            .collect();
    }
    let opening = format!("const {constant}: &[u8] = &[");
    let start = text
        .find(&opening)
        .ok_or_else(|| io::Error::other(format!("no {constant} in this module")))?
        + opening.len();
    let body = &text[start..];
    let end = body
        .find("];")
        .ok_or_else(|| io::Error::other("the program is unterminated"))?;
    body[..end]
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(|item| {
            let digits = item
                .strip_prefix("0x")
                .ok_or_else(|| io::Error::other("a program byte is not hexadecimal"))?;
            u8::from_str_radix(digits, 16)
                .map_err(|_| io::Error::other("a program byte is not hexadecimal"))
        })
        .collect()
}

/// Assembles one source and returns the text section. The assembler is a toolchain program, the
/// same kind of dependency a linker is; nothing interpreted takes part in a build.
/// Every program constant a module's text carries, as the constant's name.
///
/// **This walks constants, not files.** The first version of this sweep asked whether a *module*
/// appeared in one of the two lists, which cannot see a second program inside a module that is
/// already listed — and there was one: `attention` carries the decode attention as `PROGRAM_HEX`
/// and the unbatched cache append as `KV_APPEND`, and only the first of the two was ever compared
/// with a source. A program is bound or it is not; which file it shares does not enter into it.
fn carried_programs(text: &str) -> Vec<String> {
    let mut names = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_start();
        let body = trimmed
            .strip_prefix("pub(crate) const ")
            .or_else(|| trimmed.strip_prefix("pub(super) const "))
            .or_else(|| trimmed.strip_prefix("pub const "))
            .or_else(|| trimmed.strip_prefix("const "));
        let Some(body) = body else {
            continue;
        };
        let Some((name, rest)) = body.split_once(": ") else {
            continue;
        };
        if rest.starts_with("&str = \"") || rest.starts_with("&[u8] = &[") {
            names.push(name.to_owned());
        }
    }
    names
}

/// The `(module, constant)` programs in an emitter directory that neither list binds to a source.
fn unbound_programs(emitter_directory: &Path) -> io::Result<Vec<String>> {
    let mut unbound = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(emitter_directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<_, _>>()?;
    entries.sort();
    for path in entries {
        let Some(module) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        if path.extension().and_then(|ext| ext.to_str()) != Some("rs")
            || module == "mod"
            || module == "object"
        {
            continue;
        }
        for constant in carried_programs(&std::fs::read_to_string(&path)?) {
            let bound = (constant == "PROGRAM_HEX"
                && EVERY.iter().any(|(_, listed)| *listed == module))
                || VERBATIM
                    .iter()
                    .any(|(_, listed, name)| *listed == module && *name == constant);
            if !bound {
                unbound.push(format!("{module}::{constant}"));
            }
        }
    }
    Ok(unbound)
}

/// **A directory of the system's temporary space that only this call writes**, removed when dropped. A fixed
/// `kernel-forge.o` there was shared by every session on the machine, so two checks at once could read each
/// other's object.
struct Scratch(std::path::PathBuf);

impl Scratch {
    fn new() -> io::Result<Self> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| since.subsec_nanos());
        loop {
            let call = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "kernel-forge-{}-{nanos}-{call}",
                std::process::id()
            ));
            // the owner's alone: another user on the machine reads no object and plants no file in it
            let mut builder = std::fs::DirBuilder::new();
            #[cfg(unix)]
            std::os::unix::fs::DirBuilderExt::mode(&mut builder, 0o700);
            match builder.create(&path) {
                Ok(()) => return Ok(Self(path)),
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => return Err(error),
            }
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The directory `--llvm-bin` names, where the operator wrote one.
static LLVM_BIN: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();

/// ROCm's own install directory of its LLVM tools, the ecosystem's convention.
const ROCM_LLVM_BIN: &str = "/opt/rocm/llvm/bin";

/// **Where an LLVM tool is found**: in the directory `--llvm-bin` names; else ROCm's own install directory where it
/// holds the tool; else the bare name, found on the search path.
fn llvm_tool(name: &str) -> std::path::PathBuf {
    if let Some(directory) = LLVM_BIN.get() {
        return directory.join(name);
    }
    let rocm = Path::new(ROCM_LLVM_BIN).join(name);
    if rocm.is_file() {
        rocm
    } else {
        std::path::PathBuf::from(name)
    }
}

fn assemble(source: &Path) -> io::Result<Vec<u8>> {
    let scratch = Scratch::new()?;
    let object = scratch.0.join("kernel-forge.o");
    let binary = scratch.0.join("kernel-forge.bin");
    let assembler = llvm_tool("llvm-mc");
    let objcopy = llvm_tool("llvm-objcopy");
    let status = std::process::Command::new(&assembler)
        .args([
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx1201",
            "-filetype=obj",
        ])
        .arg(source)
        .arg("-o")
        .arg(&object)
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "{assembler:?} rejected {source:?}"
        )));
    }
    let status = std::process::Command::new(&objcopy)
        .args(["-O", "binary", "--only-section=.text"])
        .arg(&object)
        .arg(&binary)
        .status()?;
    if !status.success() {
        return Err(io::Error::other("the text section could not be extracted"));
    }
    std::fs::read(&binary)
}

/// **Whether a carried program is the one its source assembles to**, judged by its instructions and not their
/// encoding: equal bytes are the same program; otherwise both are disassembled at their addresses and must read as the
/// same instruction text at the same lengths. An assembler's version may fill a field the instruction ignores (LLVM 24
/// writes `src2` of a two-operand VOP3 compare where LLVM 23 wrote zero), so a check of the bytes alone would flip with
/// the toolchain; a check of the instructions does not. A word the disassembler cannot name is judged by its bytes.
fn same_program(carried: &[u8], assembled: &[u8]) -> io::Result<bool> {
    if carried == assembled {
        return Ok(true);
    }
    if carried.len() != assembled.len() {
        return Ok(false);
    }
    let (carried, assembled) = (disassemble(carried)?, disassemble(assembled)?);
    Ok(carried
        .iter()
        .chain(&assembled)
        .all(|line| !line.contains("<unknown>") && !line.starts_with('.'))
        && carried == assembled)
}

/// **A program's instructions as text**, one line an instruction led by its address, its raw words left out.
fn disassemble(program: &[u8]) -> io::Result<Vec<String>> {
    use std::fmt::Write as _;
    let scratch = Scratch::new()?;
    let (source, object) = (
        scratch.0.join("kernel-forge-bytes.s"),
        scratch.0.join("kernel-forge-bytes.o"),
    );
    let mut text = String::from(".text\n");
    for chunk in program.chunks(16) {
        let bytes: Vec<String> = chunk.iter().map(u8::to_string).collect();
        let _ = writeln!(text, ".byte {}", bytes.join(","));
    }
    std::fs::write(&source, text)?;
    let assembler = llvm_tool("llvm-mc");
    let status = std::process::Command::new(&assembler)
        .args([
            "-triple=amdgcn-amd-amdhsa",
            "-mcpu=gfx1201",
            "-filetype=obj",
        ])
        .arg(&source)
        .arg("-o")
        .arg(&object)
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "{assembler:?} rejected a program's bytes"
        )));
    }
    let output = std::process::Command::new(llvm_tool("llvm-objdump"))
        .args(["-d", "--mcpu=gfx1201", "--no-show-raw-insn"])
        .arg(&object)
        .output()?;
    if !output.status.success() {
        return Err(io::Error::other("the program could not be disassembled"));
    }
    Ok(String::from_utf8_lossy(&output.stdout)
        .lines()
        .filter(|line| line.starts_with([' ', '\t']) && !line.trim().is_empty())
        .map(|line| {
            // `instruction  // address: raw words`: the instruction and its address, never its words
            let (instruction, comment) = line.split_once("//").unwrap_or((line, ""));
            let address = comment.split(':').next().unwrap_or("").trim();
            format!("{address} {}", instruction.trim())
        })
        .collect())
}

/// **The highest vector register a source names, ranges included.**
///
/// `v[196:203]` names `v203` and matches no bare `vN`, so a walk that only reads the bare form
/// under-counts a program by as much as seven registers and, on a matrix instruction, by eight.
fn highest_vector_register(text: &str) -> u32 {
    let mut highest = 0;
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'v' && (index == 0 || !bytes[index - 1].is_ascii_alphanumeric()) {
            let mut cursor = index + 1;
            if cursor < bytes.len() && bytes[cursor] == b'[' {
                cursor += 1;
            }
            loop {
                let start = cursor;
                while cursor < bytes.len() && bytes[cursor].is_ascii_digit() {
                    cursor += 1;
                }
                if cursor == start {
                    break;
                }
                if let Ok(number) = text[start..cursor].parse::<u32>() {
                    highest = highest.max(number);
                }
                if cursor < bytes.len() && bytes[cursor] == b':' {
                    cursor += 1;
                    continue;
                }
                break;
            }
            index = cursor.max(index + 1);
        } else {
            index += 1;
        }
    }
    highest
}

/// **Whether a source moves vector registers by `m0` and does not say how far.** Such a move names its first register
/// only, so [`highest_vector_register`] would stop there and the module would be handed fewer registers than it writes:
/// NemoChonk Nano's attention answered another text at 1,024 tokens so (2026-12-23), and no error rose. The source states the reach as
/// `m0 reaches v[first:last]`, which the walk reads as it reads any other range.
fn hides_its_reach(text: &str) -> bool {
    text.contains("v_movrel") && !text.contains("m0 reaches v[")
}

/// The granule the register file is handed out in: eight registers, counted from zero.
fn vgpr_granule(highest: u32) -> u32 {
    (highest + 1).div_ceil(8) - 1
}

/// **Programs whose declaration is deliberately above what they use, and by how much.**
///
/// The granule is a floor and a knob at the same time. Below what a program writes it is a wrong
/// answer; above it, it is how many waves a SIMD holds, and for a program that streams memory that
/// is a number worth choosing. This list is the whole of that choice: anything else above its floor
/// is drift, and `--check` says so.
///
/// This card set five of these to their floor on the reading that anything above it was waste, then
/// measured the reading and found it false. `q4_gemv_wave32` is one wave to a row of weights read
/// once, and crowding more of them onto a SIMD opens more DRAM pages at a time; at its floor it runs
/// `107.22 t/s` and at twelve it runs `111.93`, against a reference of `111.19` on the same board.
/// The other four were measured too: `q6_gemv` is flat between six and seven and worse above, and
/// the three matrix products are flat across their whole range, so those keep their floor.
///
/// **NemoChonk Nano's products over 16-bit codes** take every register a wave may have, which puts five waves on a SIMD.
/// A step of the MXFP4 release took 10.55 ms for one row and 31.6 for 32 so, 10.64 and 32.2 with six waves, 10.70 and
/// 33.4 at their floor's seven, and with a wave held back by group memory four waves gave 10.53 and 31.5 and three 10.62
/// and 31.9 (two R9700s, 2026-12-24).
/// The four products of its prompt over `Q8_0` and MXFP4 rows gain by it too: a prompt of 39 tokens 1.5 %, one of 256 1.0 %,
/// longer ones nothing. The others use every register already.
const DECLARED_OCCUPANCY: &[(&str, u32)] = &[
    ("q4_gemv_wave32", 12),
    ("nano_int8_q8", 31),
    ("nano_int8_q8_up", 31),
    ("nano_int8_mxfp4", 31),
    ("nano_int8_mxfp4_up", 31),
    ("nano_int16_q8", 31),
    ("nano_int16_q8_up", 31),
    ("nano_int16_mxfp4", 31),
    ("nano_int16_mxfp4_up", 31),
    ("nano_int16_q6k", 31),
    ("nano_int16_q6k_up", 31),
    ("nano_int16_q5k", 31),
    ("nano_int16_q5k_up", 31),
    ("nano_int16_q4k", 31),
    ("nano_int16_q4k_up", 31),
    ("nano_int16_iq4xs", 31),
    ("nano_int16_iq4xs_up", 31),
    ("nano_int16_iq3s", 31),
    ("nano_int16_iq3xxs", 31),
    ("nano_int16_iq2s", 31),
    ("nano_int16_iq2xs", 31),
    ("nano_int16_iq2xs_up", 31),
    ("nano_int16_iq2xxs", 31),
    ("nano_int16_iq2xxs_up", 31),
    ("nano_int16_iq1s", 31),
];

/// What a module's granule has to be: its floor, unless it has declared a choice above it.
fn required_granule(module: &str, floor: u32) -> u32 {
    DECLARED_OCCUPANCY
        .iter()
        .find(|(named, _)| *named == module)
        .map_or(floor, |(_, chosen)| *chosen)
}

/// **What `compute_pgm_rsrc1` in the module spec declares, which is what the card allocates.**
///
/// Read from `object.rs` by the spec function's name, because the number is written there by hand
/// and nothing compared it with the program. A program that outgrows its declaration is handed
/// fewer registers than it writes and answers with whatever the neighbouring wave left behind —
/// which on 2026-08-29 was a cosine of `0.68` from a change that touched no arithmetic at all.
fn declared_granule(object: &str, module: &str) -> Option<u32> {
    // Found by the program it carries rather than by its name: two of the specs are not called
    // after their module — `attention` is built by `attention_decode_spec` and `argmax` by
    // `f32_argmax_spec` — and a walk that trusted the name reported those two as declaring nothing.
    // Two modules do not name their program after themselves, and this is the whole list. It does
    // not need a sweep to keep it honest: a module whose program cannot be found reports that it
    // declares no granule, and that is a failure, not a silence.
    const RENAMED: &[(&str, &str)] = &[("argmax", "f32_argmax"), ("attention", "attention_decode")];
    let program = RENAMED
        .iter()
        .find(|(from, _)| *from == module)
        .map_or(module, |(_, to)| to);
    let carries = format!("program: {program}_program()");
    let at = object.find(&carries)?;
    let start = object[..at].rfind("\nfn ")? + 1;
    let end = object[start..].find("\n}")? + start;
    let body = &object[start..end];
    let at = body.find("compute_pgm_rsrc1: 0x")? + "compute_pgm_rsrc1: 0x".len();
    let literal: String = body[at..]
        .chars()
        .take_while(|character| character.is_ascii_hexdigit() || *character == '_')
        .filter(|character| *character != '_')
        .collect();
    u32::from_str_radix(&literal, 16)
        .ok()
        .map(|word| word & 0x3f)
}

/// **What a module declares it needs has to be what its program uses**, for every generated and
/// every hand-written source in `directory`, against the granules `object` (the text of
/// `object.rs`) declares. Each disagreement is one message; the list is empty when all agree.
/// Text only, so `cargo test` runs it without an assembler (TF-P02-088 review, LOW C2-3).
fn granule_mismatches(
    directory: &Path,
    object: &str,
    generated: &[&'static str],
) -> io::Result<Vec<String>> {
    let mut mismatched = Vec::new();
    // Both lists, because a hand-written source outgrows its declaration exactly as a
    // generated one does and has no generator to notice.
    let named = EVERY
        .iter()
        .map(|(_, module)| *module)
        .zip(generated.iter().copied())
        .chain(VERBATIM.iter().map(|(name, module, constant)| {
            // One hand-written program does not live in a module of its own: the unbatched
            // cache append sits in `attention` under its own constant, so the module name
            // resolves to the decode attention's spec and would compare the wrong two
            // numbers. Every other entry is its module.
            let owner = match (*module, *constant) {
                ("attention", "KV_APPEND") => "kv_append",
                _ => *module,
            };
            (owner, *name)
        }));
    for (module, name) in named {
        let source = std::fs::read_to_string(Path::new(directory).join(name))?;
        if hides_its_reach(&source) {
            mismatched.push(format!(
                "{name} moves registers by m0 and states no `m0 reaches v[first:last]`"
            ));
        }
        let floor = vgpr_granule(highest_vector_register(&source));
        let needs = required_granule(module, floor);
        match declared_granule(object, module) {
            Some(declared) if declared == needs => {}
            // Below the floor is a wrong answer: the program reads registers it was not
            // given. Above it without a declared choice is drift, which is the same defect
            // in the other direction — a number nobody is keeping, since the granule is
            // written by hand and the program is generated.
            Some(declared) if declared < floor => mismatched.push(format!(
                "{module} declares granule {declared} and {name} USES {floor}"
            )),
            Some(declared) => mismatched.push(format!(
                "{module} declares granule {declared}, {name} floors at {floor} and the \
                     occupancy this build chose is {needs}"
            )),
            None => mismatched.push(format!("{module} declares no granule")),
        }
    }
    Ok(mismatched)
}

/// **One kernel-forge at a time in a checkout.** `--check` and `--emit` rewrite the shared sources under
/// `backends/amd/asm`, so two runs at once had one assembler read a source the other was half-way through
/// writing. Every run holds an exclusive lock on `.kernel-forge.lock` beside those sources (git-ignored), found
/// from this crate's manifest directory at compile time, and releases it when the run ends; a run that has to
/// wait says so.
fn checkout_lock() -> io::Result<std::fs::File> {
    let path =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../backends/amd/asm/.kernel-forge.lock");
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(&path)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(std::fs::TryLockError::WouldBlock) => {
            eprintln!(
                "kernel-forge: waiting for the kernel-forge lock ({})",
                path.display()
            );
            lock.lock()?;
        }
        Err(std::fs::TryLockError::Error(error)) => return Err(error),
    }
    Ok(lock)
}

fn run() -> io::Result<()> {
    let _lock = checkout_lock()?;
    let mut arguments: Vec<String> = std::env::args().skip(1).collect();
    // `--llvm-bin DIR` (anywhere): the directory of `llvm-mc` and `llvm-objcopy`
    if let Some(at) = arguments.iter().position(|word| word == "--llvm-bin") {
        let directory = arguments
            .get(at + 1)
            .ok_or_else(|| io::Error::other("--llvm-bin names a directory"))?
            .clone();
        arguments.drain(at..at + 2);
        if arguments.iter().any(|word| word == "--llvm-bin") {
            return Err(io::Error::other("--llvm-bin is written once"));
        }
        LLVM_BIN
            .set(std::path::PathBuf::from(directory))
            .map_err(|_| io::Error::other("--llvm-bin is written once"))?;
    }
    match arguments.as_slice() {
        // **A candidate shape of the Q4_K product, for pricing** (`tenta-backend-amd`'s
        // `TF_EXP_<Program>` hook): `variant-q4 TOKEN_TILES ROW_TILES FLAT WAVES HOIST OUT.s`.
        [command, token_tiles, row_tiles, flat, waves, hoist, out] if command == "variant-q4" => {
            let number = |text: &String| text.parse::<usize>().map_err(io::Error::other);
            let text = kernels::gemm_q4::write_pipelined(
                number(token_tiles)?,
                number(row_tiles)?,
                number(flat)? == 1,
                number(waves)?,
                number(hoist)? == 1,
            );
            std::fs::write(out, text)
        }
        // `variant-q8 TOKEN_TILES ROW_TILES FLAT HOIST WAVES OUT.s`
        [command, token_tiles, row_tiles, flat, hoist, waves, out] if command == "variant-q8" => {
            let number = |text: &String| text.parse::<usize>().map_err(io::Error::other);
            let text = kernels::gemm_q8::write_hoisted_grouped(
                number(token_tiles)?,
                number(row_tiles)?,
                number(flat)? == 1,
                number(hoist)? == 1,
                number(waves)?,
            );
            std::fs::write(out, text)
        }
        // `variant-q6 TOKEN_TILES ROW_TILES FLAT WAVES OUT.s`
        [command, token_tiles, row_tiles, flat, waves, out] if command == "variant-q6" => {
            let number = |text: &String| text.parse::<usize>().map_err(io::Error::other);
            let text = kernels::gemm_q6::write_grouped(
                number(token_tiles)?,
                number(row_tiles)?,
                number(flat)? == 1,
                number(waves)?,
            );
            std::fs::write(out, text)
        }
        // **The read and write table of the listed programs** (lever B): `access-table ASM_DIR OUT.rs`.
        [command, directory, out] if command == "access-table" => {
            std::fs::write(out, access::table(Path::new(directory))?)
        }
        // The register granule a source needs: `granule FILE.s`.
        [command, file] if command == "granule" => {
            let text = std::fs::read_to_string(file)?;
            println!("{:#x}", vgpr_granule(highest_vector_register(&text)));
            Ok(())
        }
        [flag, directory, emitter_directory] if flag == "--check" => {
            let mut changed = Vec::new();
            let mut stale = Vec::new();
            let mut generated: Vec<&'static str> = Vec::new();
            for (kernel, module) in EVERY {
                let (text, name) = written(kernel).expect("every listed kernel is known")?;
                generated.push(name);
                let path = Path::new(directory).join(name);
                let existing = std::fs::read_to_string(&path).unwrap_or_default();
                if existing != text {
                    changed.push(name);
                }
                std::fs::write(&path, text)?;
                let module_path = Path::new(emitter_directory).join(format!("{module}.rs"));
                let carried =
                    carried_program(&std::fs::read_to_string(&module_path)?, "PROGRAM_HEX")?;
                if !same_program(&carried, &assemble(&path)?)? {
                    stale.push(*module);
                }
            }
            let workspace = Path::new(emitter_directory)
                .parent()
                .and_then(Path::parent)
                .and_then(Path::parent)
                .and_then(Path::parent)
                .map(Path::to_path_buf)
                .unwrap_or_else(|| Path::new(".").to_path_buf());
            let mut mismatched = Vec::new();
            for entry in every_geometry() {
                let emitted = emitted_number(
                    &Path::new(directory).join(entry.source),
                    entry.instruction,
                    entry.shift,
                )?;
                let declared = declared_constant(&workspace.join(entry.host), entry.constant)?;
                if emitted != declared {
                    mismatched.push(format!(
                        "{} is {declared} and {} dispatches {emitted}",
                        entry.constant, entry.source
                    ));
                }
            }
            for entry in host_constants() {
                let declared = declared_constant(&workspace.join(entry.host), entry.constant)?;
                if entry.generated != declared {
                    mismatched.push(format!(
                        "{} is {declared} and the generator built the program with {}",
                        entry.constant, entry.generated
                    ));
                }
            }
            for (name, module, constant) in VERBATIM {
                let module_path = Path::new(emitter_directory).join(format!("{module}.rs"));
                let carried = carried_program(&std::fs::read_to_string(&module_path)?, constant)?;
                let path = Path::new(directory).join(name);
                let text = std::fs::read_to_string(&path)?;
                if guard::guarded(&text) != text || !same_program(&carried, &assemble(&path)?)? {
                    stale.push(*module);
                }
            }
            // Every emitter module that carries a program has to be one of the two lists. The sweep
            // on 2026-08-19 walked the modules whose constant is called `PROGRAM_HEX`, and the one
            // that calls its `ACCEPTED_PROGRAM_HEX` stayed unbound for a fortnight: a dispatched
            // program whose header named a source of record with nothing comparing the two. A list
            // kept by hand is a list somebody eventually forgets to add to, so this walks the
            // directory instead of trusting that they were remembered.
            let unbound = unbound_programs(Path::new(emitter_directory))?;
            if !unbound.is_empty() {
                println!("kernel_forge unbound={} {unbound:?}", unbound.len());
                return Err(io::Error::other(
                    "an emitter carries a program that nothing binds to a source",
                ));
            }

            // And every geometry operand a generated source emits has to be in the table above,
            // for the same reason: the table is joined by file name, so the single-token form of a
            // product is a different file and was bound by nothing at all.
            let unbound = unbound_geometry(Path::new(directory), &generated)?;
            if !unbound.is_empty() {
                println!(
                    "kernel_forge unbound_geometry={} {unbound:?}",
                    unbound.len()
                );
                return Err(io::Error::other(
                    "a generated program emits a geometry no host constant is compared with",
                ));
            }

            // **And what the module declares it needs has to be what the program uses.** The
            // granule is written by hand in `object.rs` and decides how many registers the card
            // hands the wave. Nothing compared it with the program until now, so a change that
            // widened a register bank and nothing else produced a kernel that read registers it had
            // not been given: it assembled, it dispatched, it returned, and it was wrong.
            let object = std::fs::read_to_string(Path::new(emitter_directory).join("object.rs"))?;
            mismatched.extend(granule_mismatches(
                Path::new(directory),
                &object,
                &generated,
            )?);

            // **And the read and write table the submission reads is the one the sources give** (lever B): a
            // program's argument roles drift with its source, and a stale table skips an acquire a read needs.
            let table_path = Path::new(emitter_directory)
                .parent()
                .map(|source| source.join("kernels").join("access_table.rs"))
                .ok_or_else(|| io::Error::other("the emitter directory has a parent"))?;
            if std::fs::read_to_string(&table_path).unwrap_or_default()
                != access::table(Path::new(directory))?
            {
                mismatched.push(format!(
                    "{} is not what `kernel-forge access-table` derives from the sources",
                    table_path.display()
                ));
            }

            let sources = EVERY.len();
            let programs = EVERY.len() + VERBATIM.len();
            // The granule of every generated program is compared too, so it is counted too.
            let pairs =
                every_geometry().len() + host_constants().len() + EVERY.len() + VERBATIM.len();
            // **The geometry verdict is not conditional on the other two.** It used to be read only
            // inside the `changed=0 stale=0` arm, so a single regenerated source — a comment, a
            // `.amdhsa` directive, anything that never reaches the `.text` bytes — suppressed the
            // report of every caller/program pair and the tool still exited zero. The guard this
            // card exists to make unconditional was fail-open in exactly the state a working day
            // spends most of its time in.
            let geometry = if mismatched.is_empty() {
                format!("geometry={pairs} ok")
            } else {
                format!("geometry={} {mismatched:?}", mismatched.len())
            };
            if changed.is_empty() && stale.is_empty() {
                println!(
                    "kernel_forge checked={sources} changed=0 programs={programs} stale=0 {geometry}"
                );
            } else {
                println!(
                    "kernel_forge checked={sources} changed={} {changed:?} programs={programs} stale={} {stale:?} {geometry}",
                    changed.len(),
                    stale.len(),
                );
            }
            if !mismatched.is_empty() {
                return Err(io::Error::other(
                    "a caller dispatches a geometry the program it dispatches was not generated for",
                ));
            }
            if stale.is_empty() {
                Ok(())
            } else {
                Err(io::Error::other(
                    "an emitter carries an assembly its source no longer produces",
                ))
            }
        }
        [flag, kernel, asm_directory, emitter_directory, module] if flag == "--emit" => {
            let (text, name) = written(kernel)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, USAGE))??;
            let assembly = Path::new(asm_directory).join(name);
            std::fs::write(&assembly, text)?;
            let bytes = assemble(&assembly)?;
            let target = Path::new(emitter_directory).join(format!("{module}.rs"));
            let existing = std::fs::read_to_string(&target)?;
            let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
            let first = existing
                .find("const PROGRAM_HEX: &str = \"")
                .ok_or_else(|| io::Error::other("the emitter module carries no program"))?
                + "const PROGRAM_HEX: &str = \"".len();
            let last = existing[first..]
                .find('"')
                .ok_or_else(|| io::Error::other("the program is unterminated"))?
                + first;
            let mut rewritten = String::with_capacity(existing.len() + hex.len());
            rewritten.push_str(&existing[..first]);
            rewritten.push_str(&hex);
            rewritten.push_str(&existing[last..]);
            std::fs::write(&target, rewritten)?;
            println!(
                "kernel_forge emitted={name} bytes={} module={module}",
                bytes.len()
            );
            Ok(())
        }
        [flag, name, emitter_directory, module] if flag == "--adopt" => {
            // **A hand-written source has no generator, and until now no way to reach its emitter
            // either.** `--emit` assembles what a generator produced; the sources in `VERBATIM` are
            // written by hand, so editing one left `--check` reporting a stale emitter and no tool
            // to make it not stale. The hex was then copied across by hand, which is the step this
            // exists to remove.
            // It is guarded here as a generated one is where it is written.
            let source = Path::new(name);
            let text = guard::guarded(&std::fs::read_to_string(source)?);
            std::fs::write(source, &text)?;
            let bytes = assemble(source)?;
            let target = Path::new(emitter_directory).join(format!("{module}.rs"));
            let existing = std::fs::read_to_string(&target)?;
            let own = |own: &&(&str, &str, &str)| source.ends_with(own.0) && own.1 == module;
            let constant = VERBATIM.iter().find(own).map_or("PROGRAM_HEX", |own| own.2);
            let opening = format!("const {constant}: &str = \"");
            let first = existing
                .find(&opening)
                .ok_or_else(|| io::Error::other("the emitter module carries no program"))?
                + opening.len();
            let last = existing[first..]
                .find('"')
                .ok_or_else(|| io::Error::other("the program is unterminated"))?
                + first;
            let hex: String = bytes.iter().map(|byte| format!("{byte:02x}")).collect();
            let mut rewritten = String::with_capacity(existing.len() + hex.len());
            rewritten.push_str(&existing[..first]);
            rewritten.push_str(&hex);
            rewritten.push_str(&existing[last..]);
            std::fs::write(&target, rewritten)?;
            println!(
                "kernel_forge adopted={} bytes={} module={module} granule={}",
                source.display(),
                bytes.len(),
                vgpr_granule(highest_vector_register(&text))
            );
            Ok(())
        }
        [kernel, output] => {
            let (text, _) = written(kernel)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, USAGE))??;
            std::fs::write(output, text)
        }
        _ => Err(io::Error::new(io::ErrorKind::InvalidInput, USAGE)),
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("kernel-forge: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// **The assembler's scratch directory is the owner's alone and gone when dropped**: mode 0700, two at once are
    /// two directories, and neither stands after its drop, with a file in it.
    #[test]
    fn the_assemblers_scratch_is_private_and_removed() {
        let (first, second) = (
            super::Scratch::new().unwrap(),
            super::Scratch::new().unwrap(),
        );
        assert_ne!(first.0, second.0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&first.0).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o700, "{mode:o}");
        }
        std::fs::write(first.0.join("kernel-forge.o"), b"object").unwrap();
        let paths = (first.0.clone(), second.0.clone());
        drop(first);
        drop(second);
        assert!(!paths.0.exists() && !paths.1.exists());
    }

    /// A directory holding one emitter module, removed when the test ends.
    struct Scratch(std::path::PathBuf);

    impl Scratch {
        fn new(name: &str) -> io::Result<Self> {
            let path =
                std::env::temp_dir().join(format!("kernel-forge-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path)?;
            Ok(Self(path))
        }

        fn write(&self, name: &str, text: &str) -> io::Result<std::path::PathBuf> {
            let path = self.0.join(name);
            let mut file = std::fs::File::create(&path)?;
            file.write_all(text.as_bytes())?;
            Ok(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn an_emitted_number_is_read_as_written_and_as_a_shift() -> io::Result<()> {
        let scratch = Scratch::new("emitted")?;
        let path = scratch.write(
            "one.s",
            "        s_mul_i32 s17, s16, 128\n        s_lshl_b32 s19, s15, 6 // the token tile\n",
        )?;
        assert_eq!(emitted_number(&path, "s_mul_i32 s17, s16,", false)?, 128);
        assert_eq!(emitted_number(&path, "s_lshl_b32 s19, s15,", true)?, 64);
        Ok(())
    }

    #[test]
    fn an_absent_instruction_is_refused_rather_than_defaulted() -> io::Result<()> {
        let scratch = Scratch::new("absent")?;
        let path = scratch.write("two.s", "        s_nop 0\n")?;
        assert!(emitted_number(&path, "s_mul_i32 s17, s16,", false).is_err());
        Ok(())
    }

    #[test]
    fn a_declared_constant_is_read_through_underscores_and_a_suffix() -> io::Result<()> {
        let scratch = Scratch::new("declared")?;
        let path = scratch.write(
            "host.rs",
            "pub const GEMM_Q4_TOKENS_PER_TILE: usize = 64;\npub const KV_APPEND_CACHE_ROW: usize = 1_024;\n",
        )?;
        assert_eq!(declared_constant(&path, "GEMM_Q4_TOKENS_PER_TILE")?, 64);
        assert_eq!(declared_constant(&path, "KV_APPEND_CACHE_ROW")?, 1_024);
        assert!(declared_constant(&path, "NOT_DECLARED").is_err());
        Ok(())
    }

    /// The whole point of the geometry table: a caller and a program that disagree must be seen as
    /// disagreeing. This exercises the comparison itself rather than trusting that it would fire.
    #[test]
    fn a_caller_and_a_program_that_disagree_are_seen_to_disagree() -> io::Result<()> {
        let scratch = Scratch::new("diverged")?;
        let source = scratch.write("three.s", "        s_lshl_b32 s19, s15, 7\n")?;
        let host = scratch.write(
            "host.rs",
            "pub const GEMM_Q4_TOKENS_PER_TILE: usize = 64;\n",
        )?;
        let emitted = emitted_number(&source, "s_lshl_b32 s19, s15,", true)?;
        let declared = declared_constant(&host, "GEMM_Q4_TOKENS_PER_TILE")?;
        assert_eq!(emitted, 128);
        assert_eq!(declared, 64);
        assert_ne!(emitted, declared);
        Ok(())
    }

    #[test]
    fn a_program_is_read_from_a_string_and_from_a_byte_array() -> io::Result<()> {
        assert_eq!(
            carried_program("const PROGRAM_HEX: &str = \"00ff10\";", "PROGRAM_HEX")?,
            vec![0x00, 0xff, 0x10]
        );
        assert_eq!(
            carried_program(
                "pub(super) const KV_APPEND: &[u8] = &[\n    0x01, 0x02,\n];",
                "KV_APPEND"
            )?,
            vec![0x01, 0x02]
        );
        assert!(carried_program("const OTHER: &str = \"00\";", "PROGRAM_HEX").is_err());
        Ok(())
    }

    #[test]
    fn every_program_a_module_carries_is_walked_not_only_the_first() -> io::Result<()> {
        let text = "pub(super) const KV_APPEND: &[u8] = &[\n    0x01,\n];\n\
                    const PROGRAM_HEX: &str = \"0102\";\n";
        assert_eq!(carried_programs(text), vec!["KV_APPEND", "PROGRAM_HEX"]);
        Ok(())
    }

    /// A second program inside a module that is already listed is what the module-keyed walk could
    /// not see. This is that case, with the module bound and the second constant not.
    #[test]
    fn a_second_program_in_a_bound_module_is_reported_unbound() -> io::Result<()> {
        let scratch = Scratch::new("unbound")?;
        scratch.write(
            "attention.rs",
            "pub(super) const SOMETHING_ELSE: &[u8] = &[\n    0x01,\n];\n\
             const PROGRAM_HEX: &str = \"0102\";\n",
        )?;
        let unbound = unbound_programs(&scratch.0)?;
        assert_eq!(unbound, vec!["attention::SOMETHING_ELSE".to_owned()]);
        Ok(())
    }

    #[test]
    fn a_module_carrying_no_program_is_not_reported() -> io::Result<()> {
        let scratch = Scratch::new("quiet")?;
        scratch.write("helper.rs", "pub fn nothing() {}\n")?;
        assert!(unbound_programs(&scratch.0)?.is_empty());
        Ok(())
    }

    /// A value this cannot read exactly is refused rather than misread.
    #[test]
    fn a_constant_that_is_not_a_plain_number_is_refused() -> io::Result<()> {
        let scratch = Scratch::new("shapes")?;
        let path = scratch.write(
            "host.rs",
            "pub const PRODUCT: usize = 25 * 6;\n\
             pub const HEX: usize = 0x100;\n\
             pub const DERIVED: u32 = OTHER.trailing_zeros();\n\
             pub const PLAIN: u16 = 1_024;\n",
        )?;
        assert_eq!(declared_constant(&path, "PLAIN")?, 1_024);
        for name in ["PRODUCT", "HEX", "DERIVED"] {
            assert!(
                declared_constant(&path, name).is_err(),
                "{name} is not a number this can compare"
            );
        }
        Ok(())
    }

    /// The sweep that makes the geometry table stop being a list somebody has to remember: a
    /// generated source carrying a geometry operand that no entry declares is reported.
    #[test]
    fn a_generated_geometry_operand_no_entry_declares_is_reported() -> io::Result<()> {
        let scratch = Scratch::new("geometry")?;
        scratch.write(
            "made_up_gfx1201_v1.s",
            "        s_nop 0\n        s_mul_i32 s17, s16, 32\n",
        )?;
        let unbound = unbound_geometry(&scratch.0, &["made_up_gfx1201_v1.s"])?;
        assert_eq!(unbound.len(), 1, "{unbound:?}");
        assert!(unbound[0].contains("made_up_gfx1201_v1.s"));
        // A source carrying none of the shapes is not reported.
        scratch.write("quiet_gfx1201_v1.s", "        s_nop 0\n")?;
        assert!(unbound_geometry(&scratch.0, &["quiet_gfx1201_v1.s"])?.is_empty());
        Ok(())
    }

    /// Every geometry operand every generated source emits is declared by an entry of the table.
    ///
    /// The three single-token products emitted their row group and their super-block stride with
    /// nothing comparing either, and the tool reported thirteen pairs in agreement while a wave
    /// count had doubled underneath it. This walks the sources the tool writes rather than the
    /// entries somebody remembered to add.
    #[test]
    fn every_generated_source_has_its_geometry_declared() -> io::Result<()> {
        let workspace = workspace_root();
        let directory = workspace.join("backends/amd/asm");
        let mut generated: Vec<&'static str> = Vec::new();
        for (kernel, _) in EVERY {
            let (_, name) = written(kernel).expect("every listed kernel is known")?;
            generated.push(name);
        }
        let unbound = unbound_geometry(&directory, &generated)?;
        assert!(unbound.is_empty(), "{unbound:?}");
        Ok(())
    }

    /// Every pair of the two tables actually agrees, read from the tree.
    ///
    /// The test below this one read both sides and discarded the results, so a green
    /// `cargo test` said nothing at all about any of the pairs; only the `--check` binary compared
    /// them, and there is no CI in this repository that runs it. This compares them.
    #[test]
    fn every_declared_pair_agrees_with_the_program_it_is_paired_with() -> io::Result<()> {
        let workspace = workspace_root();
        let mut mismatched = Vec::new();
        for entry in every_geometry() {
            let source = workspace.join("backends/amd/asm").join(entry.source);
            let emitted = emitted_number(&source, entry.instruction, entry.shift)?;
            let declared = declared_constant(&workspace.join(entry.host), entry.constant)?;
            if emitted != declared {
                mismatched.push(format!(
                    "{} is {declared} and {} dispatches {emitted}",
                    entry.constant, entry.source
                ));
            }
        }
        for entry in host_constants() {
            let declared = declared_constant(&workspace.join(entry.host), entry.constant)?;
            if entry.generated != declared {
                mismatched.push(format!(
                    "{} is {declared} and the generator built the program with {}",
                    entry.constant, entry.generated
                ));
            }
        }
        assert!(mismatched.is_empty(), "{mismatched:?}");
        Ok(())
    }

    /// **Every generated source is, byte for byte, the source of record committed beside it.**
    ///
    /// `--check` rewrites the sources and also assembles them, which needs `llvm-mc`, and the gate
    /// does not run it. This half of the check is text only, so `cargo test` runs it: a generator
    /// call changed in this file alone — say the wide `Q8_0` product's hoist flag turned on —
    /// produces a source that is no longer the committed one, and this fails (TF-P02-088 review,
    /// LOW C2-3). It cannot see an emitter whose carried bytes are stale; that still needs the
    /// assembler, and `--check`.
    #[test]
    fn every_generated_source_is_the_committed_source_of_record() -> io::Result<()> {
        let directory = workspace_root().join("backends/amd/asm");
        let mut changed = Vec::new();
        for (kernel, _) in EVERY {
            let (text, name) = written(kernel).expect("every listed kernel is known")?;
            if std::fs::read_to_string(directory.join(name))? != text {
                changed.push(name);
            }
        }
        assert!(changed.is_empty(), "{changed:?}");
        Ok(())
    }

    /// **Every module's hand-written granule is what its committed source needs**, without an
    /// assembler: a `compute_pgm_rsrc1` that slips back below the registers a program writes —
    /// the wide `Q8_0` product's `0xe00c_0016` lowered to `0xe00c_0015` — fails here and not only
    /// under `--check` (TF-P02-088 review, LOW C2-3).
    #[test]
    fn every_module_declares_the_granule_its_source_needs() -> io::Result<()> {
        let workspace = workspace_root();
        let directory = workspace.join("backends/amd/asm");
        let mut generated: Vec<&'static str> = Vec::new();
        for (kernel, _) in EVERY {
            let (_, name) = written(kernel).expect("every listed kernel is known")?;
            generated.push(name);
        }
        let object = std::fs::read_to_string(workspace.join("backends/amd/src/emitter/object.rs"))?;
        let mismatched = granule_mismatches(&directory, &object, &generated)?;
        assert!(mismatched.is_empty(), "{mismatched:?}");
        Ok(())
    }

    /// **The MLX affine family is in `EVERY` whole, under its own names**: every product of
    /// `kernels::mlx_affine::PRODUCTS` and the gather, each paired with the module the family says
    /// carries it, so the source-of-record, emitter and granule sweeps reach all twenty-seven. The FP8
    /// prompt's affine product (`mlx-affine-q4-w4a8-t256`) is its own generator's, not the family's.
    #[test]
    fn the_mlx_affine_family_is_listed_whole() {
        use kernels::mlx_affine::{GATHER, PRODUCTS};
        let family: Vec<(&str, &str)> = PRODUCTS
            .iter()
            .map(|(kernel, _, _, _, module)| (*kernel, *module))
            .chain(std::iter::once((GATHER.0, GATHER.2)))
            .collect();
        let listed: Vec<(&str, &str)> = EVERY
            .iter()
            .copied()
            .filter(|(kernel, _)| kernel.starts_with("mlx-affine") && !kernel.contains("w4a8"))
            .collect();
        assert_eq!(listed, family);
        for (kernel, _, _, file, module) in PRODUCTS {
            assert_eq!(source(kernel).map(|(_, name)| name), Some(file));
            assert_eq!(format!("{module}_gfx1201_v1.s"), file);
        }
    }

    /// **A source that moves registers by `m0` says how far**, and the reach counts for its granule.
    ///
    /// **Mutation caught:** the move accepted without the statement, or the statement left out of the floor (granule
    /// 0x1a for the attention's scores in `v208` to `v239`, a wrong answer that no error reported).
    #[test]
    fn a_relative_move_states_its_reach() {
        let bare = "        v_movreld_b32 v208, v12\n";
        assert!(hides_its_reach(bare));
        assert_eq!(vgpr_granule(highest_vector_register(bare)), 0x1a);
        let stated = format!("        // m0 reaches v[208:239]\n{bare}");
        assert!(!hides_its_reach(&stated));
        assert_eq!(vgpr_granule(highest_vector_register(&stated)), 0x1d);
        assert!(!hides_its_reach(
            "        s_movrels_b64 s[24:25], s[40:41]\n"
        ));
    }

    fn workspace_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("the tool lives two levels under the workspace")
            .to_path_buf()
    }

    /// Every entry of both tables names a file and a constant that exist. A table entry pointing at
    /// a moved file would make `--check` fail with an unreadable-path error rather than a verdict,
    /// which reads like a broken tool and not like a divergence.
    #[test]
    fn every_geometry_entry_names_a_source_and_a_constant_that_exist() -> io::Result<()> {
        let workspace = workspace_root();
        for entry in every_geometry() {
            let source = workspace.join("backends/amd/asm").join(entry.source);
            emitted_number(&source, entry.instruction, entry.shift)?;
            declared_constant(&workspace.join(entry.host), entry.constant)?;
        }
        for entry in host_constants() {
            declared_constant(&workspace.join(entry.host), entry.constant)?;
        }
        Ok(())
    }
}
