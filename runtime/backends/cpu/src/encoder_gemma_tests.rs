// =============================================================================
// File: encoder_gemma_tests.rs
// Description: EmbeddingGemma 2's CPU encoder held to its bits: a literal kind-6 model (both attention kinds, the per-layer projection, its norms and gates, random Q8_0 planes) encoded in the exact and the integer modes, its outputs' digest pinned from the code before the per-layer input moved into the scratch's projected rows.
// Example: cargo test --release -p tenta-backend-cpu --lib encoder_gemma_tests
// =============================================================================

use crate::encoder::{CpuEncoderOutput, CpuEncoderProgram, CpuEncoderScratch};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};
use tenta_execution_artifact::{
    GEMMA_EMBEDDING2_ATTENTION_KINDS, ResidentLayerMetadata, ResidentMetadata,
    ResidentMetadataSource, ResidentNormReference, ResidentPlaneReference, ResidentProfileKind,
};

const HIDDEN: usize = 512;
const FEED: usize = 1024;
const VOCABULARY: usize = 128;
const LAYERS: usize = 2;

fn content() -> ContentHash {
    ContentHash::new(
        SchemaId::new("cpu-gemma-literal", 1).expect("schema"),
        [0; 32],
    )
}

/// A resident `Q8_0` plane of `rows` x `columns` at `offset` of the weights span (256 columns a 272-byte step).
fn plane(name: &str, rows: usize, columns: usize, offset: u64) -> ResidentMetadataSource {
    let bytes = (rows * columns / 256 * 272) as u64;
    ResidentMetadataSource {
        name: name.to_owned(),
        source_artifact_hash: content(),
        source_byte_offset: 0,
        source_byte_length: bytes,
        source_dimensions: vec![columns as u64, rows as u64],
        source_encoding: 5,
        source_content_hash: content(),
        destination_span: 0,
        destination_offset: offset,
        destination_length: bytes,
        destination_rows: rows as u32,
        destination_columns: columns as u32,
        destination_groups: rows.div_ceil(32) as u32,
        destination_encoding: 6,
        destination_group_shift: 5,
        destination_row_padding: 0,
        destination_block_bytes: 272,
        destination_alignment: 256,
    }
}

/// An `f32` vector of `values` at byte `offset` of the constants span.
fn vector(name: &str, values: usize, offset: u64) -> ResidentMetadataSource {
    let bytes = (values * 4) as u64;
    ResidentMetadataSource {
        name: name.to_owned(),
        source_artifact_hash: content(),
        source_byte_offset: 0,
        source_byte_length: bytes,
        source_dimensions: vec![values as u64],
        source_encoding: 0,
        source_content_hash: content(),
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

/// A deterministic stream of 64-bit values (xorshift).
struct Stream(u64);

impl Stream {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// **A literal EmbeddingGemma 2 encoder**: two layers, the global attention kind then the sliding one (the production
/// kinds, `GEMMA_EMBEDDING2_ATTENTION_KINDS`), the per-layer projection sliced 512 rows a layer, every plane `Q8_0` with
/// random codes, every vector a deterministic spread around one.
pub(crate) fn gemma_literal() -> (ResidentMetadata, Vec<u8>, Vec<u8>) {
    let mut sources = Vec::new();
    let mut weights: Vec<u8> = Vec::new();
    let mut constants: Vec<u8> = Vec::new();
    let mut stream = Stream(0x5851_f42d_4c95_7f2d);
    let mut add_plane = |sources: &mut Vec<ResidentMetadataSource>,
                         weights: &mut Vec<u8>,
                         name: String,
                         rows: usize,
                         columns: usize|
     -> u32 {
        let index = sources.len() as u32;
        let source = plane(&name, rows, columns, weights.len() as u64);
        let length = source.destination_length as usize;
        sources.push(source);
        let start = weights.len();
        weights.resize(start + length, 0);
        for block in weights[start..].as_chunks_mut::<272>().0 {
            for scale in block[..16].as_chunks_mut::<2>().0 {
                scale.copy_from_slice(&0x2400_u16.to_le_bytes());
            }
            for byte in &mut block[16..] {
                *byte = (stream.next() >> 24) as u8;
            }
        }
        index
    };
    let add_vector = |sources: &mut Vec<ResidentMetadataSource>,
                      constants: &mut Vec<u8>,
                      name: String,
                      values: usize,
                      base: f32|
     -> (u32, u64, u64) {
        let index = sources.len() as u32;
        let offset = constants.len() as u64;
        sources.push(vector(&name, values, offset));
        for i in 0..values {
            // every vector its own values, so no two can stand for each other
            let value = base + (((i * 37 + index as usize * 11) % 101) as f32 - 50.0) / 400.0;
            constants.extend_from_slice(&value.to_le_bytes());
        }
        (index, offset, (values * 4) as u64)
    };
    let norm = |role: u32, (source_index, offset, length): (u32, u64, u64)| ResidentNormReference {
        field_role: role,
        source_index,
        destination_offset: offset,
        destination_length: length,
    };
    let mut layers = Vec::new();
    for (ordinal, kind) in GEMMA_EMBEDDING2_ATTENTION_KINDS.iter().enumerate() {
        let q = (kind.query_heads * kind.head_dim) as usize;
        let k = (kind.kv_heads * kind.head_dim) as usize;
        let hd = kind.head_dim as usize;
        let mut planes = Vec::new();
        for (role, name, rows, columns) in [
            (0, "attn_q", q, HIDDEN),
            (1, "attn_k", k, HIDDEN),
            (2, "attn_v", k, HIDDEN),
            (3, "attn_output", HIDDEN, q),
            (9, "ffn_gate", FEED, HIDDEN),
            (10, "ffn_up", FEED, HIDDEN),
            (11, "ffn_down", HIDDEN, FEED),
            (34, "inp_gate", HIDDEN, HIDDEN),
            (35, "proj", HIDDEN, HIDDEN),
        ] {
            let index = add_plane(
                &mut sources,
                &mut weights,
                format!("blk.{ordinal}.{name}.weight"),
                rows,
                columns,
            );
            planes.push(ResidentPlaneReference {
                field_role: role,
                source_index: index,
            });
        }
        let mut norms = Vec::new();
        for (role, name, values, base) in [
            (12, "attn_norm", HIDDEN, 1.0),
            (13, "ffn_norm", HIDDEN, 1.0),
            (14, "attn_q_norm", hd, 1.0),
            (15, "attn_k_norm", hd, 1.0),
            (32, "post_attention_norm", HIDDEN, 1.0),
            (33, "post_ffw_norm", HIDDEN, 1.0),
            (36, "post_norm", HIDDEN, 1.0),
            (37, "layer_output_scale", 1, 0.9),
        ] {
            let at = add_vector(
                &mut sources,
                &mut constants,
                format!("blk.{ordinal}.{name}.weight"),
                values,
                base,
            );
            norms.push(norm(role, at));
        }
        layers.push(ResidentLayerMetadata {
            layer_ordinal: ordinal as u32,
            layer_kind: kind.layer_kind,
            planes,
            norms,
        });
    }
    add_plane(
        &mut sources,
        &mut weights,
        "per_layer_model_proj.weight".to_owned(),
        LAYERS * 512,
        HIDDEN,
    );
    add_vector(
        &mut sources,
        &mut constants,
        "per_layer_proj_norm.weight".to_owned(),
        512,
        1.0,
    );
    let embedding = add_plane(
        &mut sources,
        &mut weights,
        "token_embd.weight".to_owned(),
        VOCABULARY,
        HIDDEN,
    );
    let (output_norm, _, _) = add_vector(
        &mut sources,
        &mut constants,
        "output_norm.weight".to_owned(),
        HIDDEN,
        1.0,
    );
    let global = &GEMMA_EMBEDDING2_ATTENTION_KINDS[0];
    let metadata = ResidentMetadata {
        metadata_version: 2,
        model_snapshot_hash: content(),
        architecture_name: "gemma-embedding".to_owned(),
        shape: ModelShape {
            kv_layout: None,
            moe: None,
            stream: None,
            layers: LAYERS,
            hidden: HIDDEN,
            feed_forward: FEED,
            query_heads: global.query_heads as usize,
            kv_heads: global.kv_heads as usize,
            head_dim: global.head_dim as usize,
            kv_elements: (global.kv_heads * global.head_dim) as usize,
            rotary_dim: global.rotary_dim as usize,
            rope_base: f32::from_bits(global.rope_base_bits),
            epsilon: 1e-6,
            context: 8192,
            vocabulary: VOCABULARY,
            recurrence: None,
        },
        attention_kinds: GEMMA_EMBEDDING2_ATTENTION_KINDS.to_vec(),
        embedding_scale_bits: (HIDDEN as f32).sqrt().to_bits(),
        per_layer_input: 512,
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
        layers,
        head_source_index: embedding,
        output_norm_source_index: output_norm,
        embedding_source_index: embedding,
        schedule_class: 1,
        regions: Vec::new(),
    };
    (metadata, weights, constants)
}

/// FNV-1a over the bits of every value.
fn digest(values: &[u32]) -> u64 {
    values
        .iter()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, value| {
            value.to_le_bytes().iter().fold(hash, |hash, byte| {
                (hash ^ u64::from(*byte)).wrapping_mul(0x100_0000_01b3)
            })
        })
}

/// **EmbeddingGemma 2's CPU encoder answers its bits** (permanent): the literal kind-6 model encoded in the exact and the
/// integer modes, passes of 1, 9, 64 and 600 positions (600 past the sliding kind's 512-position window) as one sequence,
/// the mean and the last hidden rows; the digest of every output's bits is the one the code answered before the per-layer
/// input moved from its own rows into the scratch's `projected` rows (main at 836e78e3e), so the move changed no bit.
///
/// **Mutation caught:** the per-layer input read from or written to rows the per-layer gate or projection overwrite, or
/// any change to the per-layer path's arithmetic or order.
#[test]
fn embeddinggemma2_answers_its_bits() {
    let (metadata, weights, constants) = gemma_literal();
    let mut bits = Vec::new();
    for compute in [
        crate::encoder_int::Compute::Exact,
        crate::encoder_int::Compute::Int,
    ] {
        let mut program = CpuEncoderProgram::new(
            ResidentProfileKind::GemmaEmbedding2,
            metadata.clone(),
            &constants,
        )
        .expect("a Gemma plan");
        program.compute = compute;
        for length in [1_usize, 9, 64, 600] {
            let tokens: Vec<u32> = (0..length)
                .map(|i| ((i * 53 + 7) % VOCABULARY) as u32)
                .collect();
            let mut scratch = CpuEncoderScratch::new(&program, length, length).expect("a scratch");
            for output in [CpuEncoderOutput::MeanHidden, CpuEncoderOutput::LastHidden] {
                let answer = program
                    .encode(&weights, &tokens, output, &mut scratch)
                    .expect("encoded");
                assert!(answer.iter().all(|value| value.is_finite()));
                bits.extend(answer.iter().map(|value| value.to_bits()));
            }
        }
    }
    let answered = digest(&bits);
    println!(
        "tenta-cpu embeddinggemma2 digest={answered:#018x} values={}",
        bits.len()
    );
    match pinned() {
        Some((kernels, pin)) => {
            assert_eq!(
                answered, pin,
                "EmbeddingGemma 2's outputs moved ({kernels})"
            )
        }
        None => println!(
            "tenta-cpu embeddinggemma2 kernels without a pinned digest: digest={answered:#018x} printed, not held"
        ),
    }
}

/// **The digest this machine answers, where one was frozen.** A digest depends on the architecture and on the operating system's
/// `libm` (`exp`, `tanh`, `powf`, `sin_cos`), so each pin is keyed by the (`target_arch`, `target_os`) it was measured on:
/// - `aarch64`/`linux`: the GB10, where every kernel set (scalar, NEON, NEON with `SDOT`, NEON with `SMMLA`) answers the scalar
///   body's bits (`encoder_kernel_set_tests`, owner decision of 2026-11-17): the digest main at 836e78e3e answered before the
///   per-layer input moved into `projected`.
/// - `x86_64`/`linux`: a Ryzen 9 7950X (glibc), every kernel set (scalar, AVX2, AVX2 with FMA, AVX-512, AVX-512 VNNI) one
///   digest, the same at 6d198f043 and at 2f331fcb4.
/// - `x86_64`/`windows`: a Ryzen 9 5900X under Windows 11, every kernel set (scalar, AVX2, AVX2 with FMA) one digest.
///
/// The pins are the shared table's (`encoder_kernel_set_tests::GEMMA`); any other machine prints its digest and holds none.
fn pinned() -> Option<(&'static str, u64)> {
    crate::encoder_kernel_set_tests::pin_here(crate::encoder_kernel_set_tests::GEMMA)
        .map(|pin| (std::env::consts::OS, pin))
}
