// =============================================================================
// File: voxcpm2_tests.rs
// Description: The VoxCPM2 profile's codec tests: the block against its independent golden, the one placement rule, a small release's metadata built, encoded, finalized into a manifest and decoded back, an MLX affine release's placement and sidecars, and the refusals of every rule the amendment adds.
// Example: cargo test -p tenta-execution-artifact voxcpm2
// =============================================================================

use super::super::CONSTANTS_SPAN_KIND;
use super::*;
use crate::{
    AdmittedSourceDescriptor, BindingSchemaExpectation, ResidentProfile, chunk_leaves,
    resident_profiles,
};
use tenta_core_types::SchemaId;

fn hash(name: &str, value: u8) -> ContentHash {
    ContentHash::new(SchemaId::of_source(name).expect("schema"), [value; 32])
}

fn stack(layers: u32, width: u32, ffn: u32, rope: bool) -> VoxStackMetadata {
    VoxStackMetadata {
        layers,
        width,
        heads: 16,
        kv_heads: 2,
        head_dim: 128,
        ffn,
        eps_bits: 0x3727_c5ac,
        rope,
    }
}

/// The release's 64 LongRoPE short factors as `f32` bits (`goldens/profile-bodies.json`, `voxcpm2_v12`).
const FACTORS: [u32; 64] = [
    0x3f7f6fcd, 0x3f81e053, 0x3f8479d5, 0x3f879b61, 0x3f8b6078, 0x3f8fea0d, 0x3f955f81, 0x3f9befd7,
    0x3fa3d304, 0x3fad4b81, 0x3fb8a7f7, 0x3fc64527, 0x3fd68fe1, 0x3fea0712, 0x40009eda, 0x400e6e3f,
    0x401ed17e, 0x403233df, 0x40490b88, 0x4063d7d3, 0x40818f1c, 0x4093b2bf, 0x40a89767, 0x40c07648,
    0x40db7b89, 0x40f9bfd8, 0x410da0d8, 0x411fefa3, 0x4133a907, 0x4148968f, 0x415e6fa6, 0x4174dcb7,
    0x4185be22, 0x4190f4aa, 0x419be135, 0x41a657fa, 0x41b034ac, 0x41b95c11, 0x41c1bc87, 0x41c94d9b,
    0x41d00eeb, 0x41d606a3, 0x41db3fcd, 0x41dfc8b6, 0x41e3b183, 0x41e70b0c, 0x41e9e601, 0x41ec524d,
    0x41ee5eb5, 0x41f018a2, 0x41f18c0c, 0x41f2c37f, 0x41f3c82b, 0x41f4a1fe, 0x41f557c5, 0x41f5ef4d,
    0x41f66d80, 0x41f6d685, 0x41f72ddc, 0x41f77675, 0x41f7b2c7, 0x41f7e4e0, 0x41f80e78, 0x41f830ff,
];

/// The block of `cstr/voxcpm2-GGUF`'s `Q8_0` release, as `goldens/profile-bodies.json` (`voxcpm2_v12`) states it.
fn release_block() -> VoxMetadata {
    VoxMetadata {
        base_lm: stack(28, 2048, 6144, true),
        residual_lm: stack(8, 2048, 6144, false),
        encoder: stack(12, 1024, 4096, true),
        dit: stack(12, 1024, 4096, true),
        vocab: 73_448,
        patch_frames: 4,
        latent_width: 64,
        fsq_latent: 512,
        fsq_scale_bits: 9.0_f32.to_bits(),
        max_length: 8192,
        rope_theta_bits: 10_000.0_f32.to_bits(),
        inference_cfg_bits: 2.0_f32.to_bits(),
        vae_latent_dim: 64,
        vae_decoder_dim: 2048,
        vae_decoder_rates: vec![8, 6, 5, 2, 2, 2],
        vae_depthwise: true,
        vae_encoder_dim: 128,
        vae_encoder_rates: vec![2, 5, 8, 8],
        reference_rate: 16_000,
        out_rate: 48_000,
        sr_boundaries: vec![20_000, 30_000, 40_000],
        audio_start: 101,
        audio_end: 102,
        ref_start: 103,
        ref_end: 104,
        rope_short_factors: FACTORS.to_vec(),
    }
}

fn profile() -> &'static ResidentProfile {
    resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == crate::VOXCPM2_PROFILE_NAME)
        .expect("the VoxCPM2 profile")
}

/// The bytes a tensor of `dimensions` stores in `encoding`.
fn stored(encoding: u32, dimensions: &[u64]) -> u64 {
    let rows: u64 = dimensions[1..].iter().product();
    let (values, bytes) = match encoding {
        VOX_F32 => (1, 4),
        VOX_F16 => (1, 2),
        _ => (32, 34),
    };
    rows * dimensions[0] / values * bytes
}

/// A small release: a step matrix whose rows pad, a vector, a half matrix and a `Q8_0` matrix of no whole step, laid
/// as the arena's builder lays them (the one placement and packing rules), their file ranges back to back.
fn sources(artifact: &ContentHash) -> (Vec<ResidentMetadataSource>, u64) {
    let tensors: [(&str, u32, Vec<u64>); 4] = [
        ("tslm.blk.0.attn_q.weight", VOX_Q8_0, vec![256, 40]),
        ("tslm.blk.0.attn_norm.weight", VOX_F32, vec![256]),
        ("locdit.time_mlp.weight", VOX_F16, vec![16, 3]),
        ("vae.decoder.weight", VOX_Q8_0, vec![64, 3]),
    ];
    let mut file = 0_u64;
    let mut cursor = 0_u64;
    let mut out = Vec::new();
    for (index, (name, encoding, dimensions)) in tensors.into_iter().enumerate() {
        let length = stored(encoding, &dimensions);
        let placement = vox_placement(encoding, &dimensions, length).expect("placement");
        let offset = vox_plane_offset(cursor).expect("offset");
        out.push(ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: artifact.clone(),
            source_byte_offset: file,
            source_byte_length: length,
            source_dimensions: dimensions,
            source_encoding: encoding,
            source_content_hash: hash("tentaforge-model-source", index as u8 + 1),
            destination_span: WEIGHTS_SPAN_KIND,
            destination_offset: offset,
            destination_length: placement.length,
            destination_rows: placement.rows,
            destination_columns: placement.columns,
            destination_groups: placement.groups,
            destination_encoding: placement.encoding,
            destination_group_shift: placement.group_shift,
            destination_row_padding: placement.row_padding,
            destination_block_bytes: placement.block_bytes,
            destination_alignment: VOX_PLANE_ALIGNMENT,
        });
        file += length;
        cursor = offset + placement.length;
    }
    // placed in the file's order (the release's own case: `tslm` lies before `locdit`); the metadata lists them by name
    (out, file)
}

/// The index of the source named `name`.
fn named(metadata: &ResidentMetadata, name: &str) -> usize {
    metadata
        .sources
        .iter()
        .position(|source| source.name == name)
        .expect(name)
}

const STEP: &str = "tslm.blk.0.attn_q.weight";
const NORM: &str = "tslm.blk.0.attn_norm.weight";
const TIME: &str = "locdit.time_mlp.weight";
const KEPT: &str = "vae.decoder.weight";

struct Fixture {
    metadata: ResidentMetadata,
    admitted: AdmittedSourceDescriptor,
    snapshot: ContentHash,
    binding: BindingSchemaExpectation,
}

fn fixture() -> Fixture {
    let identity = hash("gguf-artifact", 5);
    let (sources, length) = sources(&identity);
    let snapshot = hash("model-snapshot", 6);
    let metadata =
        vox_resident_metadata(release_block(), snapshot.clone(), sources).expect("the metadata");
    Fixture {
        metadata,
        admitted: AdmittedSourceDescriptor { identity, length },
        snapshot,
        binding: BindingSchemaExpectation {
            id: "decode-v1".to_owned(),
            version: 1,
            hash: hash("binding-schema", 7),
        },
    }
}

impl Fixture {
    fn context<'a>(
        &'a self,
        manifest: Option<&'a crate::ExecutionManifest>,
    ) -> ResidentMetadataContext<'a> {
        ResidentMetadataContext {
            profile: profile(),
            manifest,
            admitted_source: &self.admitted,
            expected_model_snapshot: &self.snapshot,
            expected_binding_schema: &self.binding,
        }
    }

    fn encode(&self, metadata: &ResidentMetadata) -> ExecutionArtifactResult<Vec<u8>> {
        metadata.encode(&self.context(None))
    }

    /// Encoded, finalized into a manifest over zero bytes, and decoded back.
    fn round_trip(&self, metadata: &ResidentMetadata) -> ExecutionArtifactResult<ResidentMetadata> {
        let bytes = self.encode(metadata)?;
        let leaves = metadata
            .sources
            .iter()
            .filter(|source| !is_affine_sidecar(source))
            .map(|source| chunk_leaves(&vec![0_u8; source.destination_length as usize]))
            .collect();
        let manifest = vox_manifest(metadata, &bytes, profile(), &self.binding, leaves, "gguf")?;
        let encoded = manifest.encode()?;
        let manifest = crate::ExecutionManifest::decode(&encoded)?;
        ResidentMetadata::decode(&bytes, &self.context(Some(&manifest)))
    }
}

fn reason(result: ExecutionArtifactResult<impl std::fmt::Debug>) -> String {
    format!("{:?}", result.expect_err("a refusal"))
}

/// **The block's bytes are the independent packer's.** `goldens/pack_profile_bodies.py` builds `voxcpm2-v12.bin` from
/// `profile-bodies.json` without calling this codec.
///
/// **Mutation caught.** A field moved, a list without its count or a scale stored as an integer.
#[test]
fn the_vox_block_is_the_golden_the_python_packer_wrote() {
    let mut writer = Writer::with_capacity(0).expect("writer");
    release_block().encode(&mut writer);
    assert_eq!(
        writer.bytes,
        include_bytes!("../goldens/voxcpm2-v12.bin").as_slice()
    );
    assert_eq!(release_block().to_bytes(), writer.bytes);
    assert_eq!(release_block().encoded_len(), writer.bytes.len());
    let mut reader = Reader {
        bytes: &writer.bytes,
        pos: 0,
    };
    assert_eq!(
        VoxMetadata::decode(&mut reader).expect("decode"),
        release_block()
    );
    assert_eq!(reader.pos, writer.bytes.len());
}

/// **The release's shape** (ADR-0071 §4): one key/value kind over both LMs' 36 layers, the base LM's geometry.
#[test]
fn the_shape_is_both_language_models_of_one_kind() {
    let shape = release_block().model_shape().expect("shape");
    assert_eq!(
        (shape.layers, shape.hidden, shape.feed_forward),
        (36, 2048, 6144)
    );
    assert_eq!(
        (
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            shape.kv_elements
        ),
        (16, 2, 128, 256)
    );
    assert_eq!((shape.context, shape.vocabulary), (8192, 73_448));
    assert!(shape.kv_layout.is_none() && shape.recurrence.is_none());
}

#[test]
fn a_small_release_round_trips_through_the_codec_and_its_manifest() {
    let fixture = fixture();
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    assert_eq!(decoded.schedule_class, VOX_SCHEDULE_CLASS);
    assert!(decoded.layers.is_empty() && decoded.regions.is_empty());
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    assert_eq!(&bytes[..28], VOX_METADATA_DOMAIN);
    // the step matrix pads 40 rows to 64, one step each; the vector follows on the next boundary
    let step = &decoded.sources[named(&decoded, STEP)];
    assert_eq!(
        (
            step.destination_encoding,
            step.destination_rows,
            step.destination_row_padding
        ),
        (VOX_Q8_STEP, 64, 24)
    );
    assert_eq!(step.destination_length, 64 * 272);
    assert_eq!(
        decoded.sources[named(&decoded, NORM)].destination_offset,
        64 * 272
    );
    assert_eq!(
        decoded.sources[named(&decoded, TIME)].destination_offset,
        (64 * 272 + 1024_u64).next_multiple_of(256)
    );
    // a `Q8_0` matrix of no whole step is kept as stored
    let kept = &decoded.sources[named(&decoded, KEPT)];
    assert_eq!(
        (kept.destination_encoding, kept.destination_length),
        (VOX_Q8_0, 3 * 2 * 34)
    );
    assert_eq!(
        vox_weight_length(&decoded).expect("length"),
        (kept.destination_offset + kept.destination_length).next_multiple_of(256)
    );
}

/// **The placement rule refuses what no row keeps.**
///
/// **Mutation caught.** The step taken for a row of no whole step, or a length not held to the rows.
#[test]
fn the_placement_refuses_an_encoding_or_a_length_no_row_keeps() {
    assert!(vox_placement(1, &[256, 2], 1024).is_err(), "BF16");
    assert!(
        vox_placement(VOX_Q8_0, &[48, 2], 2 * 51).is_err(),
        "half blocks"
    );
    assert!(
        vox_placement(VOX_Q8_0, &[256, 2], 2 * 272 + 1).is_err(),
        "a length"
    );
    assert!(vox_placement(VOX_F32, &[], 0).is_err(), "no dimension");
    assert!(vox_placement(VOX_F32, &[4, 0], 0).is_err(), "no row");
    let half = vox_placement(VOX_F16, &[512, 3], 512 * 3 * 2).expect("F16");
    assert_eq!(
        (half.encoding, half.groups, half.group_shift),
        (VOX_F16, 0, 0)
    );
    let step = vox_placement(VOX_Q8_0, &[512, 33], 33 * 16 * 34).expect("step");
    assert_eq!(
        (step.rows, step.groups, step.group_shift, step.length),
        (64, 2, 5, 64 * 2 * 272)
    );
}

/// **The `Q4_K` release places**: a `Q4_K` matrix lands in the `Q4_K` step padded to one group of 32 rows, and the
/// release's 64-wide `Q4_0` in-projections are kept as stored; the step is written by the shared transcode.
///
/// **Mutation caught.** The `3 → 7` row padded to the mixed profile's 256, a `Q4_K` matrix kept, a `Q4_0` matrix refused
/// or stepped, or a form read off the wrong code.
#[test]
fn the_q4_k_release_places_its_steps_and_keeps_its_q4_0() {
    let step = vox_placement(VOX_Q4_K, &[2048, 2], 2 * 8 * 144).expect("Q4_K");
    assert_eq!(
        (
            step.encoding,
            step.rows,
            step.row_padding,
            step.groups,
            step.group_shift,
            step.block_bytes,
            step.length
        ),
        (VOX_Q4K_STEP, 32, 30, 8, 5, 144, 32 * 8 * 144)
    );
    assert_eq!(
        VoxPlaneForm::of(step.encoding, VOX_Q4_K, None),
        VoxPlaneForm::Q4kStep
    );
    assert!(
        vox_placement(VOX_Q4_K, &[2048, 2], 2 * 8 * 144 + 1).is_err(),
        "a length"
    );
    let kept = vox_placement(VOX_Q4_0, &[64, 1024], 1024 * 2 * 18).expect("Q4_0");
    assert_eq!(
        (
            kept.encoding,
            kept.rows,
            kept.columns,
            kept.groups,
            kept.group_shift,
            kept.length
        ),
        (VOX_Q4_0, 1024, 64, 0, 0, 1024 * 2 * 18)
    );
    assert_eq!(
        VoxPlaneForm::of(kept.encoding, VOX_Q4_0, None),
        VoxPlaneForm::Q4_0
    );
    // the shared transcode writes the step: each row's blocks whole at their interleaved place, the padding rows zero
    let source = ResidentMetadataSource {
        name: "tslm.blk.0.attn_o.weight".to_owned(),
        source_artifact_hash: hash("tentaforge-model-source", 1),
        source_byte_offset: 0,
        source_byte_length: 2 * 8 * 144,
        source_dimensions: vec![2048, 2],
        source_encoding: VOX_Q4_K,
        source_content_hash: hash("tentaforge-model-source", 2),
        destination_span: WEIGHTS_SPAN_KIND,
        destination_offset: 0,
        destination_length: step.length,
        destination_rows: step.rows,
        destination_columns: step.columns,
        destination_groups: step.groups,
        destination_encoding: step.encoding,
        destination_group_shift: step.group_shift,
        destination_row_padding: step.row_padding,
        destination_block_bytes: step.block_bytes,
        destination_alignment: VOX_PLANE_ALIGNMENT,
    };
    let bytes: Vec<u8> = (0..2 * 8 * 144)
        .map(|index| (index % 251) as u8 + 1)
        .collect();
    let mut resident = vec![0xAA; step.length as usize];
    crate::write_resident_tensor(&source, &bytes, &mut resident).expect("the Q4_K step");
    for row in 0..2 {
        for block in 0..8 {
            let from = (row * 8 + block) * 144;
            let to = (block * 32 + row) * 144;
            assert_eq!(
                &resident[to..to + 144],
                &bytes[from..from + 144],
                "row {row} block {block}"
            );
        }
    }
    for block in 0..8 {
        for row in 2..32 {
            let to = (block * 32 + row) * 144;
            assert!(
                resident[to..to + 144].iter().all(|byte| *byte == 0),
                "padding row {row}"
            );
        }
    }
}

#[test]
fn the_profile_is_nine_rows_on_its_own_schedule() {
    let body = profile().decode_body().expect("body");
    assert_eq!(body.profile_kind, crate::ResidentProfileKind::VoxCpm2);
    assert_eq!(body.recipes[0].formats, crate::vox_format_recipes());
    assert_eq!(body.recipes[0].formats.len(), 9);
    assert_eq!(body.profile_kind.schedule_class(), VOX_SCHEDULE_CLASS);
    assert!(!body.profile_kind.is_mixed() && !body.profile_kind.interleaves());
}

/// **Every rule of the block is held**, each by the block that breaks it.
///
/// **Mutation caught.** A rule dropped from `admit`.
#[test]
fn the_block_refuses_what_the_amendment_refuses() {
    type Break = (&'static str, fn(&mut VoxMetadata));
    let broken: [Break; 16] = [
        ("no layer", |v| v.base_lm.layers = 0),
        ("heads not a multiple of the key heads", |v| {
            v.dit.kv_heads = 3;
        }),
        ("an odd head", |v| v.encoder.head_dim = 127),
        ("a NaN epsilon", |v| v.dit.eps_bits = f32::NAN.to_bits()),
        ("two key/value kinds", |v| v.residual_lm.kv_heads = 4),
        ("no vocabulary", |v| v.vocab = 0),
        ("a zero FSQ scale", |v| v.fsq_scale_bits = 0),
        ("a negative guidance", |v| {
            v.inference_cfg_bits = (-1.0_f32).to_bits();
        }),
        ("no decoder rate", |v| v.vae_decoder_rates.clear()),
        ("a rate past the bound", |v| v.vae_encoder_rates[0] = 65),
        ("unsorted boundaries", |v| v.sr_boundaries.swap(0, 1)),
        ("two tokens alike", |v| v.audio_end = v.audio_start),
        ("a decoder of another latent width", |v| {
            v.vae_latent_dim = 128
        }),
        ("a factor short", |v| {
            v.rope_short_factors.pop();
        }),
        ("a zero factor", |v| v.rope_short_factors[3] = 0),
        ("an infinite factor", |v| {
            v.rope_short_factors[0] = f32::INFINITY.to_bits();
        }),
    ];
    for (name, mutate) in broken {
        let mut block = release_block();
        mutate(&mut block);
        assert!(block.admit().is_err(), "{name} must be refused");
    }
    assert!(release_block().admit().is_ok());
}

#[test]
fn the_structure_refuses_a_moved_plane_a_kept_step_and_a_constant() {
    let fixture = fixture();
    let (step, norm, kept_at) = (
        named(&fixture.metadata, STEP),
        named(&fixture.metadata, NORM),
        named(&fixture.metadata, KEPT),
    );
    let mut moved = fixture.metadata.clone();
    moved.sources[norm].destination_offset += 256;
    assert!(reason(fixture.encode(&moved)).contains("layout is invalid"));
    let mut kept = fixture.metadata.clone();
    kept.sources[step].destination_encoding = VOX_Q8_0;
    assert!(reason(fixture.encode(&kept)).contains("layout is invalid"));
    let mut constant = fixture.metadata.clone();
    constant.sources[norm].destination_span = CONSTANTS_SPAN_KIND;
    assert!(reason(fixture.encode(&constant)).contains("layout is invalid"));
    let mut twice = fixture.metadata.clone();
    twice.sources[3].name = twice.sources[2].name.clone();
    assert!(reason(fixture.encode(&twice)).contains("a name repeats"));
    let mut past = fixture.metadata.clone();
    past.sources[kept_at].source_byte_offset = fixture.admitted.length;
    assert!(reason(fixture.encode(&past)).contains("bounds are invalid"));
    let mut overlapping = fixture.metadata.clone();
    overlapping.sources[norm].source_byte_offset = 0;
    assert!(reason(fixture.encode(&overlapping)).contains("overlap"));
    let mut seated = fixture.metadata.clone();
    seated
        .regions
        .push(crate::metadata::ResidentRegionMetadata {
            region_ordinal: 0,
            region_kind: 0,
            state_role: 1,
            layer_start: 0,
            layer_count: 0,
        });
    assert!(reason(fixture.encode(&seated)).contains("header is not canonical"));
    let mut reshaped = fixture.metadata.clone();
    reshaped.shape.layers = 28;
    assert!(reason(fixture.encode(&reshaped)).contains("header is not canonical"));
}

/// **The sources are listed by name and checked in placement order**: the fixture's list is by name while its planes
/// lie in the file's order, and the same sources in the file's order are refused.
///
/// **Mutation caught.** The layout walked in list order (the fixture is refused), or the name order not held (the
/// file's order admitted).
#[test]
fn the_sources_are_listed_by_name_and_placed_in_file_order() {
    let fixture = fixture();
    let names: Vec<&str> = fixture
        .metadata
        .sources
        .iter()
        .map(|source| source.name.as_str())
        .collect();
    assert_eq!(names, [TIME, NORM, STEP, KEPT]);
    assert!(fixture.encode(&fixture.metadata).is_ok());
    let mut in_file_order = fixture.metadata.clone();
    in_file_order
        .sources
        .sort_by_key(|source| source.destination_offset);
    assert!(reason(fixture.encode(&in_file_order)).contains("not listed by name"));
}

/// **The block and version 12 are VoxCPM2's alone**, and VoxCPM2's profile takes no other block.
#[test]
fn a_vox_block_is_refused_under_another_profile() {
    let fixture = fixture();
    let voice = resident_profiles()
        .expect("registry")
        .iter()
        .find(|profile| profile.name == "post-norm-encoder")
        .expect("post-norm");
    let context = ResidentMetadataContext {
        profile: voice,
        manifest: None,
        admitted_source: &fixture.admitted,
        expected_model_snapshot: &fixture.snapshot,
        expected_binding_schema: &fixture.binding,
    };
    assert!(fixture.metadata.encode(&context).is_err());
    let mut bare = fixture.metadata.clone();
    bare.vox = None;
    assert!(reason(fixture.encode(&bare)).contains("carries the VoxCPM2 block"));
}

/// An MLX int4 release in small, laid as the arena's builder lays it: a resident affine matrix whose 40 rows pad to 128
/// (its `.scales` and `.biases` owning no bytes, at its offset), a 64-wide one kept as code words with its sidecars kept
/// as half planes, and a half vector; their file ranges back to back.
fn affine_sources(artifact: &ContentHash) -> (Vec<ResidentMetadataSource>, u64) {
    let tensors: [(&str, u32, Vec<u64>); 7] = [
        (AFFINE, VOX_AFFINE_CODES, vec![256, 40]),
        ("tslm.blk.0.attn_q.scales", VOX_F16, vec![32, 40]),
        ("tslm.blk.0.attn_q.biases", VOX_F16, vec![32, 40]),
        (SMALL, VOX_AFFINE_CODES, vec![8, 1024]),
        ("locenc.in_proj.scales", VOX_F16, vec![1, 1024]),
        ("locenc.in_proj.biases", VOX_F16, vec![1, 1024]),
        ("tslm.output_norm.weight", VOX_F16, vec![256]),
    ];
    let (mut file, mut cursor) = (0_u64, 0_u64);
    let mut resident_at: Option<(String, u64)> = None;
    let mut out = Vec::new();
    for (index, (name, encoding, dimensions)) in tensors.into_iter().enumerate() {
        let width = if encoding == VOX_AFFINE_CODES { 4 } else { 2 };
        let length = dimensions.iter().product::<u64>() * width;
        let base = name.rsplit_once('.').map(|(base, _)| base.to_owned());
        let (placement, offset) = match (&resident_at, encoding) {
            (Some((codes, at)), VOX_F16) if base.as_deref() == Some(codes.as_str()) => {
                (vox_sidecar_placement(), *at)
            }
            (_, VOX_AFFINE_CODES) => {
                let groups = dimensions[0] * 32 / 4 / 64;
                let offset = vox_plane_offset(cursor).expect("offset");
                match vox_affine_placement(&dimensions, length, &[groups, dimensions[1]], VOX_F16)
                    .expect("an affine placement")
                {
                    Some(placement) => {
                        resident_at = Some((base.clone().expect("a base"), offset));
                        (placement, offset)
                    }
                    None => {
                        resident_at = None;
                        (
                            vox_placement(encoding, &dimensions, length).expect("kept codes"),
                            offset,
                        )
                    }
                }
            }
            _ => (
                vox_placement(encoding, &dimensions, length).expect("placement"),
                vox_plane_offset(cursor).expect("offset"),
            ),
        };
        out.push(ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: artifact.clone(),
            source_byte_offset: file,
            source_byte_length: length,
            source_dimensions: dimensions,
            source_encoding: encoding,
            source_content_hash: hash("tentaforge-model-source", index as u8 + 1),
            destination_span: WEIGHTS_SPAN_KIND,
            destination_offset: offset,
            destination_length: placement.length,
            destination_rows: placement.rows,
            destination_columns: placement.columns,
            destination_groups: placement.groups,
            destination_encoding: placement.encoding,
            destination_group_shift: placement.group_shift,
            destination_row_padding: placement.row_padding,
            destination_block_bytes: placement.block_bytes,
            destination_alignment: VOX_PLANE_ALIGNMENT,
        });
        file += length;
        if placement.length > 0 {
            cursor = offset + placement.length;
        }
    }
    (out, file)
}

const AFFINE: &str = "tslm.blk.0.attn_q.weight";
const SMALL: &str = "locenc.in_proj.weight";

fn affine_fixture() -> Fixture {
    let identity = hash("gguf-artifact", 5);
    let (sources, length) = affine_sources(&identity);
    let snapshot = hash("model-snapshot", 6);
    let metadata =
        vox_resident_metadata(release_block(), snapshot.clone(), sources).expect("the metadata");
    Fixture {
        metadata,
        admitted: AdmittedSourceDescriptor { identity, length },
        snapshot,
        binding: BindingSchemaExpectation {
            id: "decode-v1".to_owned(),
            version: 1,
            hash: hash("binding-schema", 7),
        },
    }
}

/// **The MLX int4 release places** (profile version 3): a 4-bit group-64 matrix of whole 128-value steps lands in the
/// affine layout with half pairs, its rows padded to 128 and its sidecars owning nothing at its offset; a 64-wide one is
/// kept as code words, its sidecars kept beside it; the planes name each form and the manifest no sidecar.
///
/// **Mutation caught.** A matrix of whole steps kept, a 64-wide one stepped, a sidecar given bytes or a tensor, the pairs
/// widened to `f32` (the row's 72-byte step missed), or a form read without its setting.
#[test]
fn the_mlx_int4_release_places_its_affine_matrices_and_their_sidecars() {
    let fixture = affine_fixture();
    let decoded = fixture.round_trip(&fixture.metadata).expect("round trip");
    assert_eq!(decoded, fixture.metadata);
    let codes = &decoded.sources[named(&decoded, AFFINE)];
    assert_eq!(
        (
            codes.destination_encoding,
            codes.destination_rows,
            codes.destination_row_padding,
            codes.destination_columns,
            codes.destination_groups,
            codes.destination_block_bytes,
            codes.destination_length
        ),
        (VOX_AFFINE, 128, 88, 2048, 16, 72, 128 * 16 * 72)
    );
    for sidecar in ["tslm.blk.0.attn_q.scales", "tslm.blk.0.attn_q.biases"] {
        let sidecar = &decoded.sources[named(&decoded, sidecar)];
        assert!(is_affine_sidecar(sidecar));
        assert_eq!(
            (sidecar.destination_offset, sidecar.destination_length),
            (codes.destination_offset, 0)
        );
    }
    let planes: Vec<VoxPlane<'_>> = vox_planes(&decoded).collect();
    assert_eq!(planes.len(), 5, "the resident sidecars are no planes");
    let plane = |name: &str| {
        *planes
            .iter()
            .find(|plane| plane.name == name)
            .expect("a plane")
    };
    let setting = AffineResident::new(4, 64)
        .expect("a setting")
        .with_header(AffineScaleEncoding::F16);
    assert_eq!(plane(AFFINE).form, VoxPlaneForm::Affine(setting));
    assert_eq!((plane(AFFINE).rows, plane(AFFINE).cols), (40, 2048));
    assert_eq!(plane(SMALL).form, VoxPlaneForm::AffineCodes);
    assert_eq!(plane(SMALL).bytes, 8 * 1024 * 4);
    assert_eq!(plane("locenc.in_proj.scales").form, VoxPlaneForm::F16);
    assert!(
        VoxPlaneForm::Affine(setting.with_header(AffineScaleEncoding::Bf16))
            .is_kind_of(VoxPlaneForm::Affine(setting))
    );
    assert!(!VoxPlaneForm::AffineCodes.is_kind_of(VoxPlaneForm::Affine(setting)));
    let bytes = fixture.encode(&fixture.metadata).expect("bytes");
    let leaves = (0..5).map(|_| chunk_leaves(&[0_u8; 4])).collect();
    let manifest = vox_manifest(&decoded, &bytes, profile(), &fixture.binding, leaves, "mlx")
        .expect("the manifest");
    assert_eq!(manifest.tensors.len(), 5);
    assert!(
        manifest
            .tensors
            .iter()
            .all(|tensor| tensor.provenance == "mlx")
    );
}

/// **The affine placement refuses what the profile does not lay out**, and the structure holds every sidecar to its
/// codes.
///
/// **Mutation caught.** `F32` pairs or another setting admitted, a sidecar moved off its codes, a resident matrix's
/// sidecar missing, or a matrix of whole steps kept as code words.
#[test]
fn the_affine_placement_and_its_sidecars_are_held() {
    assert!(vox_affine_placement(&[256, 40], 256 * 40 * 4, &[32, 40], VOX_F32).is_err());
    assert!(
        vox_affine_placement(&[512, 40], 512 * 40 * 4, &[32, 40], VOX_F16).is_err(),
        "8 bits at a group of 128"
    );
    assert!(vox_affine_placement(&[256, 40], 256 * 40 * 4 + 4, &[32, 40], VOX_F16).is_err());
    assert!(vox_affine_placement(&[256, 40], 256 * 40 * 4, &[32, 41], VOX_F16).is_err());
    let fixture = affine_fixture();
    let scales = named(&fixture.metadata, "tslm.blk.0.attn_q.scales");
    let mut moved = fixture.metadata.clone();
    moved.sources[scales].destination_offset += 256;
    assert!(reason(fixture.encode(&moved)).contains("sidecar's encoding or layout"));
    let mut missing = fixture.metadata.clone();
    missing
        .sources
        .retain(|source| source.name != "tslm.blk.0.attn_q.biases");
    assert!(reason(fixture.encode(&missing)).contains("scales and biases"));
    let mut kept = fixture.metadata.clone();
    let codes = named(&kept, AFFINE);
    let as_stored = vox_placement(VOX_AFFINE_CODES, &[256, 40], 256 * 40 * 4).expect("words");
    let source = &mut kept.sources[codes];
    source.destination_encoding = as_stored.encoding;
    source.destination_rows = as_stored.rows;
    source.destination_columns = as_stored.columns;
    source.destination_groups = 0;
    source.destination_group_shift = 0;
    source.destination_row_padding = 0;
    source.destination_block_bytes = as_stored.block_bytes;
    source.destination_length = as_stored.length;
    assert!(
        fixture.encode(&kept).is_err(),
        "a matrix of whole steps kept"
    );
}
