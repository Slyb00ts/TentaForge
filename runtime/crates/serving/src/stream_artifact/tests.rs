// =============================================================================
// File: tests.rs
// Description: The routed-stream producer's tests: the binding schema and identity numbers against the codec's pins and the device crate's, the table constants against the derivation, the re-lay of a unit and a dense matrix against the committed fixture packed independently (round trip both ways, refusals), the stream shape read back from the converter's own keys, and (ignored, real files) the whole production of Qwen3.8-Flash-Next's converted artifact.
// Example: cargo test -p tenta-serving stream_artifact
// =============================================================================

use super::*;
use crate::convert_flash_next::NgramDerivation;
use crate::producer::ManifestProducer;
use tenta_execution_artifact::{
    ResidentProfileKind, STREAM_BINDING_SCHEMA_DIGEST, STREAM_BINDING_SCHEMA_ID, StreamTable,
    flash_next_stream,
};

const FIXTURE: &str = include_str!("stream_relay_fixture.txt");

fn fixture(item: &str) -> Vec<u8> {
    let line = FIXTURE
        .lines()
        .find_map(|line| line.strip_prefix(&format!("{item} ")))
        .expect("the fixture item");
    (0..line.len() / 2)
        .map(|index| u8::from_str_radix(&line[2 * index..2 * index + 2], 16).expect("hex"))
        .collect()
}

/// **`decode-routed-stream` is the schema the codec pins**: sealed by `tenta-plan`, its canonical
/// hash is `STREAM_BINDING_SCHEMA_DIGEST`, and it is not the routed-experts schema.
#[test]
fn the_stream_binding_schema_is_the_pinned_one() {
    let schema = ManifestProducer::stream_decoder_binding_schema().expect("schema");
    assert_eq!(schema.id().as_str(), STREAM_BINDING_SCHEMA_ID);
    assert_eq!(schema.version().get(), 1);
    assert_eq!(schema.canonical_hash().domain().name(), "binding-schema");
    assert_eq!(
        *schema.canonical_hash().digest(),
        STREAM_BINDING_SCHEMA_DIGEST
    );
    let routed = ManifestProducer::routed_decoder_binding_schema().expect("routed");
    assert_ne!(schema.canonical_hash(), routed.canonical_hash());
}

/// **The codec's profile is the device crate's `stream_profile`**: the name, kind 14, schedule
/// class 5 and the binding schema the converter and every backend's refusal name.
#[test]
fn the_codec_names_the_device_crates_stream_profile() {
    use tenta_device::plugin::repr::stream_profile;
    let profile = stream_profile().expect("registered");
    assert_eq!(profile.name, stream_profile::NAME);
    let body = profile.decode_body().expect("body");
    assert_eq!(body.profile_kind, ResidentProfileKind::RoutedStream);
    assert_eq!(body.recipes[0].recipe_kind, stream_profile::KIND);
    assert_eq!(
        body.profile_kind.schedule_class(),
        stream_profile::SCHEDULE_CLASS
    );
    assert_eq!(STREAM_BINDING_SCHEMA_ID, stream_profile::BINDING_SCHEMA);
}

/// **The stream block's table constants are the table's derivation** (the converter's
/// `NgramDerivation`, which the oracle and the file's `I64` buffers are held to).
#[test]
fn the_table_constants_are_the_derivation() {
    let derived = NgramDerivation::of_flash_next();
    let table = StreamTable::flash_next();
    assert_eq!(table.sizes, derived.sizes);
    assert_eq!(table.offsets, derived.offsets);
    assert_eq!(table.multipliers, derived.multipliers);
    assert_eq!(table.padded_rows(), Some(derived.rows));
    assert_eq!(flash_next_stream().table_rows as u64, derived.rows);
}

/// **A unit re-lays into the tile the independent packer wrote, and back**: the committed
/// fixture's `quark-unit/1` unit (H = 64, I = 32, one page) re-lays byte for byte into its
/// `mxfp4-unit-r16` bytes and restores byte for byte; a nonzero padding byte, an E8M0 255 and a
/// unit of another length are refused.
#[test]
fn a_unit_re_lays_into_the_fixtures_tile_and_back() {
    let shape = ExpertShape {
        hidden: 64,
        intermediate: 32,
    };
    let (source, expected) = (fixture("unit_source"), fixture("unit_resident"));
    assert_eq!((source.len(), expected.len()), (4096, 4096));
    let mut relay = UnitRelay::new(shape, 4096).expect("scratch");
    let mut resident = vec![0xa5_u8; 4096];
    relay.relay(&source, &mut resident).expect("re-laid");
    assert_eq!(resident, expected);
    let mut restored = vec![0x5a_u8; 4096];
    relay.restore(&resident, &mut restored).expect("restored");
    assert_eq!(restored, source);
    let mut padded = source.clone();
    padded[4095] = 1;
    assert!(relay.relay(&padded, &mut resident).is_err());
    let mut nan = source.clone();
    // The first scale byte of the gate plane: after 32 rows of 32 code bytes.
    nan[32 * 32] = 255;
    let error = relay.relay(&nan, &mut resident).expect_err("refused");
    assert!(error.to_string().contains("255"), "{error}");
    assert!(relay.relay(&source[..4000], &mut resident).is_err());
    // The Flash-Next unit is the layout's size.
    let flash = UnitRelay::new(ExpertShape::FLASH_NEXT, 2_613_248).expect("scratch");
    assert_eq!(flash.unit_bytes, 2_613_248);
    assert!(UnitRelay::new(ExpertShape::FLASH_NEXT, 2_611_199).is_err());
}

/// **A dense matrix re-lays into the fixture's tile**: ggml's `MXFP4` blocks of a 32 × 64 matrix
/// become the tile bytes the packer wrote; an E8M0 255 is refused.
#[test]
fn a_dense_matrix_re_lays_into_the_fixtures_tile() {
    let (source, expected) = (fixture("dense_source"), fixture("dense_resident"));
    let mut resident = vec![0_u8; expected.len()];
    relay_ggml_plane(&source, 32, 64, &mut resident).expect("re-laid");
    assert_eq!(resident, expected);
    let mut nan = source.clone();
    nan[17] = 255;
    assert!(relay_ggml_plane(&nan, 32, 64, &mut resident).is_err());
    assert!(relay_ggml_plane(&source, 32, 32, &mut resident).is_err());
}

/// **The stream shape read back from a file equals the converter's keys**: a GGUF written with the
/// converter's own `qwen4exp.stream.*` list reads, through the format crate's one reader, into the
/// stream block the codec closes, word for word.
#[test]
fn the_stream_shape_reads_back_the_converters_keys() {
    use tenta_model_formats::{GgufLimits, GgufReadConstruction, GgufReadInput, WrittenValue};
    let keys = crate::convert_flash_next::stream_keys(NgramDerivation::of_flash_next().rows);
    let mut metadata = vec![("qwen4exp.block_count".to_owned(), WrittenValue::Uint32(48))];
    metadata.extend(keys.iter().map(|(name, value)| {
        (
            format!("qwen4exp.stream.{name}"),
            WrittenValue::Uint32(u32::try_from(*value).expect("a word")),
        )
    }));
    let mut bytes = Vec::new();
    tenta_model_formats::write_gguf(&mut bytes, &metadata, &[], |_, _| Ok(())).expect("written");
    let mut source = GgufReadConstruction::holding(
        GgufReadInput::Reader {
            reader: &bytes[..],
            file_len: bytes.len() as u64,
        },
        GgufLimits::default(),
    );
    GgufDocument::read(&mut source, None).expect("read");
    let tenta_model_formats::GgufReadOutcome::Ready(ready) = source.into_ready() else {
        panic!("a completed read");
    };
    let stream = tenta_model_formats::read_stream_shape(ready.document(), "qwen4exp")
        .expect("admitted")
        .expect("present");
    assert_eq!(stream, flash_next_stream());
    let words = [
        stream.branches,
        stream.branch_rank,
        stream.index_heads,
        stream.index_kv_heads,
        stream.index_head_dim,
        stream.index_budget,
        stream.index_block,
        stream.table_layer,
        stream.table_rows,
        stream.table_width,
        stream.table_heads,
        stream.table_conv_kernel,
        stream.table_conv_dilation,
        stream.draft_layers,
    ];
    assert_eq!(keys[0], ("present", 1));
    for ((name, value), word) in keys[1..].iter().zip(words) {
        assert_eq!(*value, word as u64, "{name}");
    }
}

/// **The real converted artifact produces its manifest** (`<test models>/qwen38-flash-next-tenta/`,
/// TF-P02-138 F2b): the frozen file read and held to the converter's manifest, 1,047 sources, 98
/// unit tensors of 25,137 units of 2,613,248 bytes each re-laid exactly, the manifest decoded back,
/// and the `Q4_0` table's 128 regions held to their trees with a check word a page. Prints SKIPPED
/// when the artifact is absent.
#[test]
#[ignore = "reads the 100 GB converted artifact"]
fn the_real_converted_artifact_produces_every_unit() {
    let artifact = std::path::Path::new(tenta_test_models::path("qwen38-flash-next-tenta"));
    if !artifact.join(MANIFEST_FILE).is_file() || !artifact.join(FROZEN_FILE).is_file() {
        println!(
            "SKIPPED: {} holds no converted artifact",
            artifact.display()
        );
        return;
    }
    let threads = std::thread::available_parallelism().map_or(8, std::num::NonZeroUsize::get);
    let started = std::time::Instant::now();
    let key = PageCheckKey::draw().expect("a key");
    let produced =
        ManifestProducer::produce_stream(artifact, StreamTableSource::Q4_0, &key, threads)
            .expect("the routed-stream manifest");
    let seconds = started.elapsed().as_secs_f64();
    let manifest = produced.produced.manifest();
    assert_eq!(manifest.tensors.len(), 1_047);
    assert_eq!(manifest.schedule_class, 5);
    assert_eq!(produced.units.len(), 98);
    assert_eq!(produced.unit_count(), 25_137);
    assert!(
        produced
            .units
            .iter()
            .all(|tensor| tensor.unit_bytes == 2_613_248)
    );
    let mtp = produced
        .units
        .iter()
        .find(|tensor| tensor.tensor == "mtp.layers.0.mlp.expert_units")
        .expect("the MTP units");
    assert_eq!(mtp.trees.len(), 512);
    let unit_tensors: u64 = manifest
        .tensors
        .iter()
        .filter(|tensor| {
            tensor.name.ends_with("expert_units") || tensor.name.ends_with("expert_unit")
        })
        .map(|tensor| tensor.length)
        .sum();
    assert_eq!(unit_tensors, 25_137 * 2_613_248);
    assert_eq!(produced.table.shards.len(), 128);
    assert_eq!(produced.table.encoding, TABLE_ROWS_Q4_0);
    let pages: u64 = produced
        .table
        .shards
        .iter()
        .map(|shard| shard.region_length.div_ceil(4096))
        .sum();
    assert_eq!(produced.table.words() as u64, pages);
    // A page read later is held to its word.
    let shard = &produced.table.shards[64];
    let file = File::open(artifact.join(&shard.file)).expect("the table file");
    let mut page = vec![0_u8; 4096];
    file.read_exact_at(&mut page, shard.region_offset + 4096 * 1000)
        .expect("a page");
    assert!(
        produced
            .table
            .holds(64, shard.region_offset + 4096 * 1000, &page)
    );
    page[17] ^= 1;
    assert!(
        !produced
            .table
            .holds(64, shard.region_offset + 4096 * 1000, &page)
    );
    println!(
        "qwen4-exp manifest: sources={} unit_tensors={} units={} unit_bytes=2613248 \
         unit_total={} weights_span={} manifest_bytes={} metadata_bytes={} table_pages={} \
         content_address={} seconds={seconds:.1}",
        manifest.tensors.len(),
        produced.units.len(),
        produced.unit_count(),
        unit_tensors,
        manifest.spans[0].length,
        manifest.encode().expect("encoded").len(),
        produced.produced.metadata().len(),
        pages,
        crate::convert::hex(manifest.content_address().expect("address").digest()),
    );
}
