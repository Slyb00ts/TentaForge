// =============================================================================
// File: fp4_gemm_ptx_pins.rs
// Description: The PTX text of the software-pipelined FP4 products (MXFP4's three and its two fused feed-forward
//              kernels, NVFP4's product and its fused feed-forward kernel) and of the FP8 tiled products (the
//              64-token and the 128-token tile, one emitter body) is pinned by hash, so an edit of a shared emitter
//              body that moves any of them is seen as a change of that kernel. No card.
// Example: cargo test -p tenta-backend-nvidia --test fp4_gemm_ptx_pins
// =============================================================================
#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use tenta_backend_nvidia::emitter::kernels::{mxfp4_gemm as g, q8_gemm};
use tenta_backend_nvidia::emitter::{EmitError, PtxKernel};
use tenta_backend_nvidia::kernel::Target;

/// FNV-1a over the kernel's PTX text.
fn hash(kernel: Result<PtxKernel, EmitError>) -> u64 {
    let kernel = kernel.expect("the kernel is emitted");
    kernel
        .image
        .text()
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        })
}

/// **The pipelined FP4 products' and the FP8 tiled products' PTX is what was frozen.** Each family shares one emitter
/// body (`mxfp4_gemm::pipelined`, `q8_gemm::q8_tiled`); a hash that moves names the kernel whose instructions changed.
/// A deliberate change re-freezes its hash beside the card proof that its bits did not move
/// (`tests/nvfp4_gemm_identity.rs`, `tests/fp8_gemm_identity.rs`, the MXFP4 golden digests).
#[test]
fn the_pipelined_fp4_and_tiled_fp8_products_are_the_frozen_ptx() {
    let t = Target::Sm121a;
    let got = [
        (
            "mxfp4 pipelined 128:3:2:2",
            hash(g::mxfp4_w4a4_gemm_pipelined(t, 128, 3, 2, 2)),
        ),
        (
            "mxfp4 pipelined 128:3:2:1",
            hash(g::mxfp4_w4a4_gemm_pipelined(t, 128, 3, 2, 1)),
        ),
        (
            "mxfp4 pipelined 64:3:4:2",
            hash(g::mxfp4_w4a4_gemm_pipelined(t, 64, 3, 4, 2)),
        ),
        (
            "mxfp4 pipelined silu 128:3:2",
            hash(g::mxfp4_w4a4_gemm_pipelined_silu(t, 128, 3, 2)),
        ),
        (
            "mxfp4 pipelined silu 64:3:4",
            hash(g::mxfp4_w4a4_gemm_pipelined_silu(t, 64, 3, 4)),
        ),
        (
            "mxfp4 pipelined geglu 128:3:2",
            hash(g::mxfp4_w4a4_gemm_pipelined_geglu(t, 128, 3, 2)),
        ),
        (
            "mxfp4 pipelined geglu 64:3:4",
            hash(g::mxfp4_w4a4_gemm_pipelined_geglu(t, 64, 3, 4)),
        ),
        (
            "nvfp4 pipelined 128:3:2",
            hash(g::nvfp4_w4a4_gemm_pipelined(t, 128, 3, 2)),
        ),
        (
            "nvfp4 pipelined silu 128:3",
            hash(g::nvfp4_w4a4_gemm_pipelined_silu(t, 128, 3)),
        ),
        (
            "fp8 tiled stages 3",
            hash(q8_gemm::fp8_gemm_tiled_stages(t, 3)),
        ),
        ("fp8 tiled wide 2", hash(q8_gemm::fp8_gemm_tiled_wide(t, 2))),
        ("fp8 tiled wide 3", hash(q8_gemm::fp8_gemm_tiled_wide(t, 3))),
        (
            "fp8 tensor-map 3",
            hash(q8_gemm::fp8_gemm_tiled_wide_tma(t, 3)),
        ),
    ];
    let frozen: [(&str, u64); 13] = [
        ("mxfp4 pipelined 128:3:2:2", 0xaa84_87a8_eb38_1f95),
        ("mxfp4 pipelined 128:3:2:1", 0x7c06_0672_9f0f_2e79),
        ("mxfp4 pipelined 64:3:4:2", 0x267b_9b5e_e040_2c9e),
        ("mxfp4 pipelined silu 128:3:2", 0xea39_cf7e_deea_c0eb),
        ("mxfp4 pipelined silu 64:3:4", 0xda6e_fb97_4ace_91a2),
        // moved by 33c92fefb: emit_exp keeps a NaN where it clamped, and the GeGLU reads it through emit_gelu
        ("mxfp4 pipelined geglu 128:3:2", 0x8b2f_5dd5_21d9_1bf9),
        ("mxfp4 pipelined geglu 64:3:4", 0x60ac_3176_d5a6_fd18),
        // moved by the weight scales tile-major (`mxfp4_gemm::nvfp4_scale_tile_major_repack`): a row's two steps of
        // scales copied from its 128-byte block, the next stage 128 bytes on; every tile the same bytes
        ("nvfp4 pipelined 128:3:2", 0x3cd7_8379_e279_5d1c),
        ("nvfp4 pipelined silu 128:3", 0xfba4_bce8_9e20_8fee),
        ("fp8 tiled stages 3", 0xb3fa_e6a7_79dd_3181),
        // moved by the epilogue's move into `emit_fp8_wide_epilogue`, shared with the tensor-map tile: its registers are
        // numbered after the main loop's; every tile the same bytes (`fp8_gemm_identity`)
        ("fp8 tiled wide 2", 0x7626_e6b7_546f_3ffd),
        ("fp8 tiled wide 3", 0xcdcc_054b_2c8a_c81b),
        // moved by the producer's acquire of the map and the consumers' fence before each release (the review of 4308833c7)
        ("fp8 tensor-map 3", 0xd4de_5709_88ac_9e0e),
    ];
    let moved: Vec<String> = got
        .iter()
        .zip(&frozen)
        .filter(|((_, got), (_, frozen))| got != frozen)
        .map(|((name, got), _)| format!("{name} {got:#018x}"))
        .collect();
    assert!(moved.is_empty(), "the PTX moved: {moved:#?}");
}
