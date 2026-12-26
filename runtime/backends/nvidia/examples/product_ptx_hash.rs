// =============================================================================
// File: product_ptx_hash.rs
// Description: Prints a hash of the PTX text of each family of product kernels for one target, so two trees are compared byte
//              for byte family by family: the K-quant products, splits, chains, quantisers and gathers; the `Q4_0` tile
//              products at every tiling; the `Q4_0` matrix-vector products and quantiser; Gemma 4's quantising norms and
//              GeGLU; its Q6_K head and its F16 per-layer projection; its per-layer inputs; the gated delta rule's kernels. A second argument names a
//              directory the `Q4_0` tile products', the per-layer projection's and the per-layer inputs' PTX is written
//              to (outside the hashes), for `ptxas -v` to assemble them and count their registers.
// Example: product_ptx_hash sm86 | product_ptx_hash sm121a | product_ptx_hash sm86 <dir>
// =============================================================================
use tenta_backend_nvidia::{
    emitter::{
        EmitError, PtxKernel,
        kernels::{
            delta_group::{
                DeltaGroupOutput, delta_group_chain_f32, delta_group_f32,
                delta_group_f32_diagnostic, delta_group_products_f32,
            },
            gemma4_head::{gemma4_norm_q6_f32, gemma4_q6_k_gather_f32, gemma4_q6_k_gemv},
            gemma4_kernels::{
                ActivationBlocks, SandwichThen, gemma4_geglu_f32, gemma4_norm_f32,
                gemma4_per_layer_inputs_f32, gemma4_sandwich_f32,
            },
            gemma4_projection::{gemma4_f16_gemm_tiled, gemma4_f16_gemv},
            kquant_gemm::{
                kquant_quantize_activations, kquant_silu_quantize_activations,
                q4k_embedding_gather, q4k_gemm, q4k_gemm_chain, q4k_gemm_split,
                q5k_embedding_gather, q5k_gemm, q5k_gemm_chain, q5k_gemm_split,
                q6k_embedding_gather, q6k_gemm, q6k_gemm_chain, q6k_gemm_split, q40_gemm,
            },
            q4_0_gemm::{q4_0_gemv, q4_0_quantize_f32},
            recurrence::{
                OutputGate, PageStride, StateFormat, delta_finish_f32, delta_rule_chain_f32_in,
                delta_rule_chunk_f32_in, delta_rule_f32_in,
            },
            recurrence_runs::delta_rule_runs_f32_in,
        },
    },
    kernel::Target,
};

/// One family's FNV-1a hash over its kernels' PTX text in a fixed order (a build that fails is hashed by its error), and
/// the kernels it hashed.
struct Family {
    hash: u64,
    kernels: usize,
}

impl Family {
    fn new() -> Self {
        Self {
            hash: 0xcbf2_9ce4_8422_2325,
            kernels: 0,
        }
    }

    fn add(&mut self, kernel: &Result<PtxKernel, EmitError>) {
        let text = match kernel {
            Ok(kernel) => kernel.image.text().to_owned(),
            Err(error) => format!("{error:?}"),
        };
        for b in text.as_bytes() {
            self.hash = (self.hash ^ u64::from(*b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
        self.kernels += 1;
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let target = match args.get(1).map(String::as_str) {
        Some("sm86") => Target::Sm86,
        Some("sm89") => Target::Sm89,
        Some("sm121a") => Target::Sm121a,
        _ => {
            eprintln!("product_ptx_hash sm86|sm89|sm121a [dir]");
            std::process::exit(2);
        }
    };
    let mut families: Vec<(&str, Family)> = Vec::new();

    let mut kquant = Family::new();
    for rt in [1, 2, 4, 8] {
        for groups in [1, 2, 4, 8] {
            kquant.add(&q4k_gemm(target, rt, groups));
            kquant.add(&q4k_gemm_split(target, rt, groups));
            kquant.add(&q5k_gemm(target, rt, groups));
            kquant.add(&q5k_gemm_split(target, rt, groups));
            kquant.add(&q6k_gemm(target, rt, groups));
            kquant.add(&q6k_gemm_split(target, rt, groups));
        }
    }
    for warps in [2, 4] {
        kquant.add(&q4k_gemm_chain(target, warps));
        kquant.add(&q5k_gemm_chain(target, warps));
        kquant.add(&q6k_gemm_chain(target, warps));
    }
    kquant.add(&kquant_quantize_activations(target));
    kquant.add(&kquant_silu_quantize_activations(target));
    kquant.add(&q4k_embedding_gather(target));
    kquant.add(&q5k_embedding_gather(target));
    kquant.add(&q6k_embedding_gather(target));
    families.push(("k-quant products, chains, quantisers, gathers", kquant));

    let mut tiles = Family::new();
    let mut tile_texts = Vec::new();
    for rt in [1, 2, 4, 8] {
        for groups in [1, 2, 4, 8] {
            let kernel = q40_gemm(target, rt, groups);
            tiles.add(&kernel);
            tile_texts.push(kernel);
        }
    }
    families.push(("q4_0 tile products", tiles));

    let mut gemv = Family::new();
    gemv.add(&q4_0_quantize_f32(target));
    for tokens in 1..=8 {
        for width in [8, 16, 32] {
            for rows in 1..=8 {
                if rows % (32 / width) == 0 {
                    gemv.add(&q4_0_gemv(target, tokens, width, rows));
                }
            }
        }
    }
    families.push(("q4_0 matrix-vector products and quantiser", gemv));

    let mut norms = Family::new();
    norms.add(&gemma4_norm_f32(target, true, ActivationBlocks::Q8));
    norms.add(&gemma4_norm_f32(target, false, ActivationBlocks::Q8));
    for then in [SandwichThen::Norm, SandwichThen::Plain] {
        for scaled in [false, true] {
            for columns in [None, Some(6), Some(10), Some(15), Some(21)] {
                norms.add(&gemma4_sandwich_f32(
                    target,
                    then,
                    scaled,
                    columns,
                    ActivationBlocks::Q8,
                    None,
                ));
            }
        }
    }
    norms.add(&gemma4_geglu_f32(target, ActivationBlocks::Q8));
    families.push(("gemma 4 quantising norms and GeGLU", norms));

    let mut head = Family::new();
    head.add(&gemma4_norm_q6_f32(target));
    head.add(&gemma4_q6_k_gather_f32(target));
    for tokens in 1..=8 {
        head.add(&gemma4_q6_k_gemv(target, tokens));
    }
    let mut written = tile_texts;
    let tiled = gemma4_f16_gemm_tiled(target);
    head.add(&tiled);
    written.push(tiled);
    for tokens in 1..=8 {
        for lanes in [2, 4] {
            for rows in 1..=4 {
                let gemv = gemma4_f16_gemv(target, tokens, lanes, rows);
                head.add(&gemv);
                written.push(gemv);
            }
        }
    }
    families.push(("gemma 4 head and per-layer projection", head));

    let mut inputs = Family::new();
    let per_layer = gemma4_per_layer_inputs_f32(target);
    inputs.add(&per_layer);
    written.push(per_layer);
    families.push(("gemma 4 per-layer inputs", inputs));

    let mut delta = Family::new();
    for format in [StateFormat::F32, StateFormat::F16, StateFormat::Bf16] {
        for width in [64, 128, 256] {
            delta.add(&delta_rule_f32_in(
                target,
                width,
                format,
                OutputGate::Silu,
                PageStride::Packed,
            ));
            delta.add(&delta_rule_runs_f32_in(
                target,
                width,
                format,
                OutputGate::Silu,
                PageStride::Packed,
            ));
            delta.add(&delta_rule_chunk_f32_in(
                target,
                width,
                format,
                OutputGate::Silu,
            ));
            delta.add(&delta_rule_chain_f32_in(target, width, format));
        }
    }
    for width in [64, 128, 256] {
        delta.add(&delta_finish_f32(target, width, OutputGate::Silu));
    }
    for format in [StateFormat::F32, StateFormat::F16] {
        delta.add(&delta_group_products_f32(target, 128, format));
        for output in [DeltaGroupOutput::Raw, DeltaGroupOutput::Final] {
            delta.add(&delta_group_f32(
                target,
                128,
                format,
                output,
                OutputGate::Silu,
                PageStride::Packed,
            ));
            delta.add(&delta_group_chain_f32(
                target,
                128,
                format,
                output,
                OutputGate::Silu,
            ));
            for passes in [0, 2] {
                delta.add(&delta_group_f32_diagnostic(
                    target,
                    128,
                    format,
                    output,
                    OutputGate::Silu,
                    passes,
                ));
            }
        }
    }
    families.push((
        "gated delta rule (decode, runs, chunk, chain, finish, group)",
        delta,
    ));

    for (name, family) in &families {
        println!("{:016x} {:3} kernels  {name}", family.hash, family.kernels);
    }
    if let Some(dir) = args.get(2) {
        for kernel in written.into_iter().flatten() {
            let path = std::path::Path::new(dir).join(format!("{}.ptx", kernel.descriptor.name));
            std::fs::write(&path, kernel.image.text()).expect("writes");
        }
    }
}
