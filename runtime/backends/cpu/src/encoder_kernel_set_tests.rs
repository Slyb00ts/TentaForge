// =============================================================================
// File: encoder_kernel_set_tests.rs
// Description: Every CPU encoder family answers one set of bits at every kernel set the machine runs (owner decision of 2026-11-17): the Llama bidirectional encoder (Nemotron embed and rerank), the Qwen3 dense encoder (Qwen3 and Jina embeddings, the Qwen3 rerankers' selected logits) and EmbeddingGemma 2, in the exact and the integer modes, over Q8_0 planes with 64-wide heads and over K-quant planes with 12-wide heads, each forced through every set of `Isa::kernel_sets`, every set held on aarch64 to the scalar body's bits, and each family's digest held where it was frozen (by architecture and operating system).
// Example: cargo test --release -p tenta-backend-cpu --lib encoder_kernel_set_tests
// =============================================================================

//! **One answer a family, architecture and operating system.** A CPU encoder's float work (the exact product's eight fused lane
//! chains and their fold, the integer product's block epilogue and its ascending block sum, the attention's score chains, softmax
//! and weighted values, the norms) has one order, written as the scalar bodies. On aarch64 every vector body (NEON, NEON with
//! `SDOT`, NEON with `SMMLA`) is asserted here to answer the scalar body's bits. On x86_64 the bodies (AVX2, AVX2 with FMA3,
//! AVX-512, AVX-512 with VNNI) are read to follow the same order but **not yet verified to it**: the digests of every set are
//! printed, and nothing is held there until the x86 machines run this test. The digest of a family also depends on the platform's
//! `libm` (`exp`, `tanh`, `powf`, `sin_cos` are the operating system's), so a pin belongs to one (architecture, operating system)
//! pair: `aarch64`/`linux` holds the GB10's; any other pair prints its digest and holds none until one is frozen on it.

use crate::encoder::{CpuEncoderOutput, CpuEncoderProgram, CpuEncoderScratch};
use crate::encoder_int::Compute;
use tenta_core_types::{ContentHash, ModelShape, SchemaId};
use tenta_execution_artifact::{
    ResidentLayerMetadata, ResidentMetadata, ResidentMetadataSource, ResidentNormReference,
    ResidentPlaneReference, ResidentProfileKind,
};

/// FNV-1a over the bits of every value.
pub(crate) fn digest(values: &[u32]) -> u64 {
    values
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
            value.to_le_bytes().iter().fold(hash, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        })
}

/// A digest frozen on one (`target_arch`, `target_os`) pair.
pub(crate) type Pin = (&'static str, &'static str, u64);

/// The pin of `pins` frozen on this machine's (`std::env::consts::ARCH`, `std::env::consts::OS`), if one was.
pub(crate) fn pin_here(pins: &[Pin]) -> Option<u64> {
    pins.iter()
        .find(|(arch, os, _)| *arch == std::env::consts::ARCH && *os == std::env::consts::OS)
        .map(|(_, _, pin)| *pin)
}

/// **Runs `answer` at every kernel set this CPU has** (each through `encoder_kernels::at_kernel_set`, so every encoder kernel
/// of the call dispatches to it), prints each set's digest, and answers the digest of the first (the scalar body, the
/// definition). On aarch64 every set must answer the scalar body's bits; where `pins` holds a digest for this architecture and
/// operating system the scalar body must answer it; elsewhere the digests are printed, not held.
pub(crate) fn one_answer_at_every_kernel_set(
    family: &str,
    pins: &[Pin],
    answer: impl Fn() -> Vec<u32>,
) -> u64 {
    let mut answered: Vec<(&'static str, u64)> = Vec::new();
    for set in tenta_cpu_simd::Isa::configured().kernel_sets() {
        let bits = crate::encoder_kernels::at_kernel_set(set, &answer);
        assert!(!bits.is_empty(), "{family}: an answer");
        let value = digest(&bits);
        println!(
            "tenta-cpu kernel_set family={family} arch={} os={} set={} digest={value:#018x} values={}",
            std::env::consts::ARCH,
            std::env::consts::OS,
            set.kernel_set(),
            bits.len()
        );
        answered.push((set.kernel_set(), value));
    }
    let (_, definition) = answered[0];
    if cfg!(target_arch = "aarch64") {
        for (set, value) in &answered {
            assert_eq!(
                *value, definition,
                "{family}: the {set} kernels moved a bit from the scalar body"
            );
        }
    }
    match pin_here(pins) {
        Some(pin) => assert_eq!(
            definition,
            pin,
            "{family}: the {}/{} answer moved ({definition:#018x})",
            std::env::consts::ARCH,
            std::env::consts::OS
        ),
        None => println!(
            "tenta-cpu kernel_set family={family} arch={} os={} no pin frozen here: digest={definition:#018x} printed, not held",
            std::env::consts::ARCH,
            std::env::consts::OS
        ),
    }
    definition
}

/// A deterministic stream of 64-bit values (xorshift).
fn stream(seed: u64) -> impl FnMut() -> u64 {
    let mut state = seed;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    }
}

/// The literal Llama-shaped encoder of `encoder::tests::literal` with random `Q8_0` codes, scales of 2^-11 (so the integer
/// and the exact products both see every code) and norms spread around one, a window of 8,192.
fn llama_literal() -> (ResidentMetadata, Vec<u8>, Vec<u8>) {
    let (mut metadata, mut weights, mut constants) = crate::encoder::tests::literal();
    metadata.shape.context = 8192;
    let mut next = stream(0x2545_f491_4f6c_dd1d);
    for block in weights.as_chunks_mut::<272>().0 {
        for scale in block[..16].as_chunks_mut::<2>().0 {
            scale.copy_from_slice(&0x2800_u16.to_le_bytes());
        }
        for byte in &mut block[16..] {
            *byte = (next() >> 24) as u8;
        }
    }
    for (i, value) in constants.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let spread = 1.0 + (((i * 37) % 101) as f32 - 50.0) / 400.0;
        value.copy_from_slice(&spread.to_le_bytes());
    }
    (metadata, weights, constants)
}

/// `metadata` as the causal Qwen3 shape: per-head query and key norms of `head_dim` values, the tied head.
fn as_qwen3(
    (mut metadata, weights, mut constants): (ResidentMetadata, Vec<u8>, Vec<u8>),
) -> (ResidentMetadata, Vec<u8>, Vec<u8>) {
    let head_dim = metadata.shape.head_dim;
    metadata.architecture_name = "qwen3".to_owned();
    metadata.layers[0].layer_kind = 0;
    for (role, name) in [(14, "attn_q_norm"), (15, "attn_k_norm")] {
        let index = metadata.sources.len() as u32;
        let offset = constants.len() as u64;
        metadata
            .sources
            .push(vector(&format!("blk.0.{name}.weight"), head_dim, offset));
        metadata.layers[0].norms.push(ResidentNormReference {
            field_role: role,
            source_index: index,
            destination_offset: offset,
            destination_length: (head_dim * 4) as u64,
        });
        constants.extend((0..head_dim).flat_map(|i| (0.9 + (i % 9) as f32 / 40.0).to_le_bytes()));
    }
    (metadata, weights, constants)
}

fn hash() -> ContentHash {
    ContentHash::new(
        SchemaId::new("cpu-kernel-set-literal", 1).expect("schema"),
        [0; 32],
    )
}

/// An `f32` vector of `values` at byte `offset` of the constants span.
fn vector(name: &str, values: usize, offset: u64) -> ResidentMetadataSource {
    let bytes = (values * 4) as u64;
    ResidentMetadataSource {
        name: name.to_owned(),
        source_artifact_hash: hash(),
        source_byte_offset: 0,
        source_byte_length: bytes,
        source_dimensions: vec![values as u64],
        source_encoding: 0,
        source_content_hash: hash(),
        destination_span: 1,
        destination_offset: offset,
        destination_length: bytes,
        destination_rows: values as u32,
        destination_columns: 1,
        destination_groups: (values as u32).div_ceil(32),
        destination_encoding: 0,
        destination_group_shift: 0,
        destination_row_padding: 0,
        destination_block_bytes: 4,
        destination_alignment: 256,
    }
}

/// The resident plane formats of the K-quant literal: (destination encoding, ggml source type, bytes a 256-column block).
const Q4_K: (u32, u32, usize) = (7, 12, 144);
const Q5_K: (u32, u32, usize) = (tenta_core_types::encoding_code::Q5_K_RESIDENT, 13, 176);
const Q6_K: (u32, u32, usize) = (8, 14, 210);
const Q8_0: (u32, u32, usize) = (6, 8, 272);

/// **A literal Llama-shaped encoder over K-quant planes with 12-wide heads** (so the attention scores key by key through
/// `ScoreBlock`/`SequentialDot` with a tail of four columns, and the integer product runs the K-quant tiles): hidden 256,
/// feed-forward 512, 64 query heads over 32 key heads of 12, the query and up planes `Q4_K`, key, gate and output `Q5_K`, value and
/// down `Q6_K`, the embedding and head `Q8_0`; random codes under small finite scales, norms spread around one, a window of 8,192.
fn kquant_literal() -> (ResidentMetadata, Vec<u8>, Vec<u8>) {
    const HIDDEN: usize = 256;
    const FEED: usize = 512;
    const QUERY_HEADS: usize = 64;
    const KV_HEADS: usize = 32;
    const HEAD_DIM: usize = 12;
    const VOCABULARY: usize = 128;
    let (q, kv) = (QUERY_HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    let mut next = stream(0x9e37_79b9_7f4a_7c15);
    let mut sources = Vec::new();
    let mut weights: Vec<u8> = Vec::new();
    let mut add_plane = |sources: &mut Vec<ResidentMetadataSource>,
                         weights: &mut Vec<u8>,
                         name: &str,
                         rows: usize,
                         columns: usize,
                         (encoding, source_type, block): (u32, u32, usize)|
     -> u32 {
        weights.resize(weights.len().next_multiple_of(256), 0);
        let offset = weights.len();
        let bytes = rows * columns / 256 * block;
        weights.resize(offset + bytes, 0);
        for step in weights[offset..].chunks_exact_mut(block) {
            for byte in step.iter_mut() {
                *byte = (next() >> 24) as u8;
            }
            // finite half scales: 2^-8 and 2^-9 for `d` and `dmin`, 2^-11 for `Q6_K`'s `d` and each `Q8_0` sub-block
            match block {
                144 | 176 => {
                    step[0..2].copy_from_slice(&0x1c00_u16.to_le_bytes());
                    step[2..4].copy_from_slice(&0x1800_u16.to_le_bytes());
                }
                210 => step[208..210].copy_from_slice(&0x1000_u16.to_le_bytes()),
                _ => {
                    for scale in step[..16].as_chunks_mut::<2>().0 {
                        scale.copy_from_slice(&0x2800_u16.to_le_bytes());
                    }
                }
            }
        }
        let index = sources.len() as u32;
        sources.push(ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: hash(),
            source_byte_offset: 0,
            source_byte_length: bytes as u64,
            source_dimensions: vec![columns as u64, rows as u64],
            source_encoding: source_type,
            source_content_hash: hash(),
            destination_span: 0,
            destination_offset: offset as u64,
            destination_length: bytes as u64,
            destination_rows: rows as u32,
            destination_columns: columns as u32,
            destination_groups: rows.div_ceil(32) as u32,
            destination_encoding: encoding,
            destination_group_shift: 5,
            destination_row_padding: 0,
            destination_block_bytes: block as u32,
            destination_alignment: 256,
        });
        index
    };
    let mut planes = Vec::new();
    for (role, name, rows, columns, format) in [
        (0, "attn_q", q, HIDDEN, Q4_K),
        (1, "attn_k", kv, HIDDEN, Q5_K),
        (2, "attn_v", kv, HIDDEN, Q6_K),
        (3, "attn_output", HIDDEN, q, Q5_K),
        (9, "ffn_gate", FEED, HIDDEN, Q5_K),
        (10, "ffn_up", FEED, HIDDEN, Q4_K),
        (11, "ffn_down", HIDDEN, FEED, Q6_K),
    ] {
        let index = add_plane(
            &mut sources,
            &mut weights,
            &format!("blk.0.{name}.weight"),
            rows,
            columns,
            format,
        );
        planes.push(ResidentPlaneReference {
            field_role: role,
            source_index: index,
        });
    }
    let embedding = add_plane(
        &mut sources,
        &mut weights,
        "token_embd.weight",
        VOCABULARY,
        HIDDEN,
        Q8_0,
    );
    let mut constants: Vec<u8> = Vec::new();
    let mut add_vector = |sources: &mut Vec<ResidentMetadataSource>, name: &str| -> u32 {
        let index = sources.len() as u32;
        let offset = constants.len() as u64;
        sources.push(vector(name, HIDDEN, offset));
        for i in 0..HIDDEN {
            let value = 1.0 + (((i * 37 + index as usize * 11) % 101) as f32 - 50.0) / 400.0;
            constants.extend_from_slice(&value.to_le_bytes());
        }
        index
    };
    let attn_norm = add_vector(&mut sources, "blk.0.attn_norm.weight");
    let ffn_norm = add_vector(&mut sources, "blk.0.ffn_norm.weight");
    let output_norm = add_vector(&mut sources, "output_norm.weight");
    let norm = |role: u32, index: u32| ResidentNormReference {
        field_role: role,
        source_index: index,
        destination_offset: sources[index as usize].destination_offset,
        destination_length: (HIDDEN * 4) as u64,
    };
    let norms = vec![norm(12, attn_norm), norm(13, ffn_norm)];
    let metadata = ResidentMetadata {
        metadata_version: 1,
        model_snapshot_hash: hash(),
        architecture_name: "llama".to_owned(),
        shape: ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: 1,
            hidden: HIDDEN,
            feed_forward: FEED,
            query_heads: QUERY_HEADS,
            kv_heads: KV_HEADS,
            head_dim: HEAD_DIM,
            kv_elements: kv,
            rotary_dim: HEAD_DIM,
            rope_base: 500_000.0,
            epsilon: 1e-5,
            context: 8192,
            vocabulary: VOCABULARY,
            recurrence: None,
        },
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: None,
        voice: None,
        vision: None,
        audio: None,
        routed_stream: None,
        post_norm: None,
        gemma4: None,
        vox: None,
        nemochonk: None,
        muse_glimmer: None,
        moe: None,
        sources,
        layers: vec![ResidentLayerMetadata {
            layer_ordinal: 0,
            layer_kind: 2,
            planes,
            norms,
        }],
        head_source_index: embedding,
        output_norm_source_index: output_norm,
        embedding_source_index: embedding,
        schedule_class: 1,
        regions: Vec::new(),
    };
    (metadata, weights, constants)
}

/// Every output of `kind`'s literal in both compute modes: passes of `lengths` positions, the mean and the last hidden rows,
/// and, where the schedule has a vocabulary head, the selected logits of four rows (the rerankers' answer).
fn encoder_bits(
    kind: ResidentProfileKind,
    (metadata, weights, constants): &(ResidentMetadata, Vec<u8>, Vec<u8>),
    vocabulary: usize,
    lengths: &[usize],
) -> Vec<u32> {
    let mut bits = Vec::new();
    for compute in [Compute::Exact, Compute::Int] {
        let mut program =
            CpuEncoderProgram::new(kind, metadata.clone(), constants).expect("a plan");
        program.compute = compute;
        for &length in lengths {
            let tokens: Vec<u32> = (0..length)
                .map(|i| ((i * 53 + 7) % vocabulary) as u32)
                .collect();
            let mut scratch = CpuEncoderScratch::new(&program, length, length).expect("a scratch");
            let selected = [0_u32, 3, 17, (vocabulary - 1) as u32];
            let mut outputs = vec![CpuEncoderOutput::MeanHidden, CpuEncoderOutput::LastHidden];
            if program.has_vocabulary_head {
                outputs.push(CpuEncoderOutput::SelectedLogits(&selected));
            }
            for output in outputs {
                let answer = program
                    .encode(weights, &tokens, output, &mut scratch)
                    .expect("encoded");
                assert!(answer.iter().all(|value| value.is_finite()));
                bits.extend(answer.iter().map(|value| value.to_bits()));
            }
        }
    }
    bits
}

/// **The Llama bidirectional encoder (Nemotron embed and rerank) answers one set of bits at every kernel set** (permanent):
/// the literal with random `Q8_0` planes and 64-wide heads, exact and integer, 1, 9, 64 and 300 positions, the mean, the last
/// row and the selected logits.
///
/// **Mutation caught** (made by hand on the GB10, 2026-11-17, and reverted): a lane of the NEON exact `Dot`'s fold swapped and
/// scaled moved the `neon`, `neon-dot` and `neon-i8mm` digests (those three sets run the one NEON body of a `dispatch_fused`
/// kernel); a term added to `mm::micro_q8`'s step sum moved `neon-i8mm` alone; the same in `dot::micro_q8` moved `neon-dot`
/// alone. The activation quantiser has one body at every set, so no set can split it.
#[test]
fn the_llama_bidirectional_encoder_answers_one_digest_at_every_kernel_set() {
    let literal = llama_literal();
    one_answer_at_every_kernel_set("llama-bidirectional", LLAMA, || {
        encoder_bits(
            ResidentProfileKind::LlamaBidirectional,
            &literal,
            128,
            &[1, 9, 64, 300],
        )
    });
}

/// **The Qwen3 dense encoder (Qwen3 and Jina embeddings, the Qwen3 rerankers) answers one set of bits at every kernel set**
/// (permanent): the causal literal with its per-head norms, the same passes and outputs as the Llama one.
#[test]
fn the_qwen3_dense_encoder_answers_one_digest_at_every_kernel_set() {
    let literal = as_qwen3(llama_literal());
    one_answer_at_every_kernel_set("qwen3-dense", QWEN3, || {
        encoder_bits(
            ResidentProfileKind::Qwen3Dense,
            &literal,
            128,
            &[1, 9, 64, 300],
        )
    });
}

/// **Both encoders over K-quant planes with 12-wide heads answer one set of bits at every kernel set** (permanent): the
/// `Q4_K`/`Q5_K`/`Q6_K` literal as the Llama bidirectional and as the causal Qwen3 shape, exact and integer, 1, 9, 64 and 300
/// positions. Its 12-wide heads score key by key (`ScoreBlock` over `SequentialDot`, eight chains and a tail of four), and its
/// integer products run the K-quant bodies of every set (`block_dot_neon`, `dot::micro_k45`/`micro_k6`,
/// `mm::micro_k45`/`micro_k6`), which the `Q8_0` literals never reach.
///
/// **Mutation caught** (made by hand on the GB10, 2026-11-17, and reverted): a lane of the NEON `SequentialDot`'s fold swapped and
/// scaled moved this test's `neon`, `neon-dot` and `neon-i8mm` digests (one NEON body of a `dispatch_fused` kernel) and none of
/// the `Q8_0` literals' (their 64-wide heads score through `ScoreColumns`); a factor on `dot::micro_k45`'s block value moved
/// `neon-dot` alone; the same on `mm::micro_k45`'s moved `neon-i8mm` alone.
#[test]
fn the_kquant_encoders_with_narrow_heads_answer_one_digest_at_every_kernel_set() {
    let llama = kquant_literal();
    one_answer_at_every_kernel_set("llama-bidirectional-kquant-hd12", LLAMA_KQUANT, || {
        encoder_bits(
            ResidentProfileKind::LlamaBidirectional,
            &llama,
            128,
            &[1, 9, 64, 300],
        )
    });
    let qwen3 = as_qwen3(kquant_literal());
    one_answer_at_every_kernel_set("qwen3-dense-kquant-hd12", QWEN3_KQUANT, || {
        encoder_bits(
            ResidentProfileKind::Qwen3Dense,
            &qwen3,
            128,
            &[1, 9, 64, 300],
        )
    });
}

/// **EmbeddingGemma 2 answers one set of bits at every kernel set** (permanent): `encoder_gemma_tests`' literal (both
/// attention kinds, the per-layer projection), exact and integer, 1, 9, 64 and 600 positions (past the sliding window), the
/// mean and the last rows: the digest `embeddinggemma2_answers_its_bits` holds.
#[test]
fn embeddinggemma2_answers_one_digest_at_every_kernel_set() {
    let literal = crate::encoder_gemma_tests::gemma_literal();
    one_answer_at_every_kernel_set("embeddinggemma2", GEMMA, || {
        encoder_bits(
            ResidentProfileKind::GemmaEmbedding2,
            &literal,
            128,
            &[1, 9, 64, 600],
        )
    });
}

// The digests, each frozen where it was measured: aarch64/linux on the GB10 (Ubuntu, glibc), 2026-11-17, every kernel set
// (scalar, NEON, NEON with `SDOT`, NEON with `SMMLA`) answering it; x86_64/windows on a Ryzen 9 5900X (Windows 11, AVX2, no
// AVX-512), 2026-11-17 at 0c3e2cf08, every kernel set (scalar, AVX2, AVX2 with FMA) answering it; x86_64/linux on a Ryzen 9
// 7950X (glibc), 2026-11-17, every kernel set (scalar, AVX2, AVX2 with FMA, AVX-512, AVX-512 VNNI) answering it. x86_64/linux
// equals aarch64/linux for every family but EmbeddingGemma 2, and x86_64/windows differs from both for every family but
// Whisper: the operating system's libm, not the instruction set, splits them (Gemma has one more architecture-dependent step).
pub(crate) const LLAMA: &[Pin] = &[
    ("aarch64", "linux", 0x9bc1_2789_19bc_5948),
    ("x86_64", "windows", 0xeb01_bfed_8de3_9ddd),
    ("x86_64", "linux", 0x9bc1_2789_19bc_5948),
];
pub(crate) const QWEN3: &[Pin] = &[
    ("aarch64", "linux", 0x4cf2_fbec_dcff_7c04),
    ("x86_64", "windows", 0x2810_1613_1e09_d75b),
    ("x86_64", "linux", 0x4cf2_fbec_dcff_7c04),
];
pub(crate) const LLAMA_KQUANT: &[Pin] = &[
    ("aarch64", "linux", 0xf44d_4c66_56aa_e0ef),
    ("x86_64", "windows", 0xb6b0_3ae9_df7b_39a4),
    ("x86_64", "linux", 0xf44d_4c66_56aa_e0ef),
];
pub(crate) const QWEN3_KQUANT: &[Pin] = &[
    ("aarch64", "linux", 0x67a8_f442_d341_af56),
    ("x86_64", "windows", 0xc642_8870_6639_f39c),
    ("x86_64", "linux", 0x67a8_f442_d341_af56),
];
pub(crate) const GEMMA: &[Pin] = &[
    ("aarch64", "linux", 0x62f0_e6b2_c722_bae7),
    ("x86_64", "windows", 0x2aa6_8dee_a911_8b41),
    ("x86_64", "linux", 0x1a25_f778_0746_bb43),
];
pub(crate) const WHISPER: &[Pin] = &[
    ("aarch64", "linux", 0x6c1b_fdd3_09c9_96c4),
    ("x86_64", "windows", 0x6c1b_fdd3_09c9_96c4),
    ("x86_64", "linux", 0x6c1b_fdd3_09c9_96c4),
];
pub(crate) const VISION: &[Pin] = &[
    ("aarch64", "linux", 0xfb17_7b19_f40d_5c58),
    ("x86_64", "windows", 0x413d_c813_2354_ee12),
    ("x86_64", "linux", 0xfb17_7b19_f40d_5c58),
];
