// =============================================================================
// File: tests.rs
// Description: The Flash-Next converter's tests: real blocks of the export (committed) decoded and requantized as proven; and, against the real files where they are present, the nibble-order proof over every expert of layer 0, the converted artifact's bytes held to the export's, and layer 0 through the f32 oracle from the converted weights against the BF16 original's.
// Example: cargo test -p tenta-serving --release convert_flash_next -- --ignored --nocapture
// =============================================================================

use crate::osfs::FileExt;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use super::mxfp4::{
    UnitLayout, dequantize_ggml_block, dequantize_quark_row, e2m1_value, e8m0_value,
    quantize_block, quantize_row_quark,
};
use super::*;

/// The export, the BF16 sample and the converted artifact on the development box.
fn export_file() -> &'static str {
    tenta_test_models::path("qwen38-flash-next-quark-mxfp4")
}
fn sample_file() -> &'static str {
    tenta_test_models::path("qwen38-flash-next-bf16-sample")
}
fn artifact_file() -> &'static str {
    tenta_test_models::path("qwen38-flash-next-tenta")
}
/// Where the oracle comparison writes its two one-layer models (removed afterwards).
fn oracle_scratch_file() -> &'static str {
    tenta_test_models::path("a49/conv-oracle")
}
/// `Qwen/Qwen3.8-Flash-Next`'s shard holding layer 0's routed `down_proj`, its shared expert, its
/// router and layer 1's GDN.
const SAMPLE_SHARD: &str = "model-00003-of-00131.safetensors";
/// The experts whose BF16 `gate_up_proj` slices were fetched by byte range.
const RANGED_EXPERTS: [usize; 4] = [0, 1, 255, 511];

/// Real blocks of layer 0's routed `down_proj`, copied from the export with their BF16 originals.
const QUARK_BLOCKS: &str = include_str!("quark_blocks.txt");

struct RealBlock {
    label: String,
    codes: [u8; 16],
    scale: u8,
    bf16: [u16; 32],
    values: [u32; 32],
}

fn real_blocks() -> Vec<RealBlock> {
    let mut blocks = Vec::new();
    let mut lines = QUARK_BLOCKS.lines().filter(|line| !line.is_empty());
    while let Some(label) = lines.next() {
        let field = |line: Option<&str>, key: &str| -> String {
            line.and_then(|line| line.strip_prefix(key))
                .unwrap_or_else(|| panic!("the fixture's `{key}` line"))
                .trim()
                .to_owned()
        };
        let codes = field(lines.next(), "codes");
        let scale = field(lines.next(), "scale").parse().expect("a scale byte");
        let bf16 = field(lines.next(), "bf16");
        let values = field(lines.next(), "values");
        let hex_bytes = |text: &str, at: usize| u8::from_str_radix(&text[2 * at..2 * at + 2], 16);
        blocks.push(RealBlock {
            label: label.to_owned(),
            codes: std::array::from_fn(|at| hex_bytes(&codes, at).expect("hex")),
            scale,
            bf16: {
                let words: Vec<u16> = bf16
                    .split(' ')
                    .map(|word| u16::from_str_radix(word, 16).expect("hex"))
                    .collect();
                words.try_into().expect("32 values")
            },
            values: {
                let words: Vec<u32> = values
                    .split(' ')
                    .map(|word| u32::from_str_radix(word, 16).expect("hex"))
                    .collect();
                words.try_into().expect("32 values")
            },
        });
    }
    blocks
}

fn widen(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// **Real blocks of the export decode as proven and are Quark's quantizer of their originals**
/// (`quark_blocks.txt`: a block with ties, one with a negative value rounded to the positive zero
/// code, one saturating, one plain). Element `2j` is the low nibble, the code is OCP E2M1, the
/// scale `2^(e - 127)`; requantizing the BF16 original gives the export's 16 code bytes and scale
/// byte; the other nibble order decodes values farther from the original.
///
/// Mutation caught: the high nibble read as element `2j`; a two's-complement code table; a tie sent
/// away from the even code; the sign kept on a zero.
#[test]
fn the_real_blocks_decode_and_requantize_as_proven() {
    let blocks = real_blocks();
    assert_eq!(blocks.len(), 4);
    for block in &blocks {
        let mut decoded = [0.0_f32; 32];
        dequantize_quark_row(&block.codes, &[block.scale], &mut decoded).expect("a block");
        let originals: Vec<f32> = block.bf16.iter().map(|bits| widen(*bits)).collect();
        for (index, value) in decoded.iter().enumerate() {
            assert_eq!(
                value.to_bits(),
                block.values[index],
                "{} element {index}",
                block.label
            );
        }
        let (scale, codes) = quantize_block(&originals).expect("finite");
        assert_eq!(scale, block.scale, "{}", block.label);
        let packed: Vec<u8> = codes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[low, high]| low | (high << 4))
            .collect();
        assert_eq!(packed, block.codes, "{}", block.label);
        let scale = e8m0_value(block.scale).expect("finite");
        let error = |swap: bool| -> f64 {
            (0..32)
                .map(|index| {
                    let byte = block.codes[index / 2];
                    let low = index % 2 == 0;
                    let code = if low != swap { byte & 15 } else { byte >> 4 };
                    let residual = f64::from(e2m1_value(code) * scale - originals[index]);
                    residual * residual
                })
                .sum()
        };
        assert!(
            error(true) > error(false),
            "{}: the swapped order is not farther",
            block.label
        );
    }
}

/// Whether every path exists; prints why a real-file test does nothing when one does not.
fn present(test: &str, paths: &[&str]) -> bool {
    match paths.iter().find(|path| !Path::new(path).exists()) {
        None => true,
        Some(missing) => {
            println!("{test}: SKIPPED, {missing} is absent");
            false
        }
    }
}

/// An index of safetensors files read from their headers alone (the tests trust the bytes the
/// conversion verified; the converter itself reads through [`Export::verify`]).
fn indexed(directory: &Path, files: &[&str]) -> Export {
    let mut opened = HashMap::new();
    let mut tensors = HashMap::new();
    for name in files {
        let path = directory.join(name);
        let file = File::open(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
        let length = file.metadata().expect("metadata").len();
        let mut word = [0_u8; 8];
        file.read_exact_at(&mut word, 0).expect("the header length");
        let header_length = u64::from_le_bytes(word);
        let mut header = vec![0_u8; header_length as usize];
        file.read_exact_at(&mut header, 8).expect("the header");
        let document = read_hf_json(&header).expect("a JSON header");
        for (tensor, entry) in document.as_object().expect("an object") {
            if tensor == "__metadata__" {
                continue;
            }
            let text = |key: &str| member(entry, key).and_then(JsonValue::as_text);
            let numbers = |key: &str| -> Vec<u64> {
                member(entry, key)
                    .and_then(JsonValue::as_array)
                    .expect("an array")
                    .iter()
                    .map(|value| value.as_unsigned().ok().flatten().expect("unsigned"))
                    .collect()
            };
            let dtype = match text("dtype") {
                Some("BF16") => SafetensorsDtype::Bf16,
                Some("U8") => SafetensorsDtype::U8,
                Some("I64") => SafetensorsDtype::I64,
                Some("F32") => SafetensorsDtype::F32,
                other => panic!("`{tensor}` is {other:?}"),
            };
            let offsets = numbers("data_offsets");
            tensors.insert(
                tensor.clone(),
                SourceTensor {
                    file: (*name).to_owned(),
                    offset: 8 + header_length + offsets[0],
                    length: offsets[1] - offsets[0],
                    dtype,
                    shape: numbers("shape"),
                },
            );
        }
        opened.insert((*name).to_owned(), (file, length, [0_u8; 32]));
    }
    Export {
        directory: directory.to_path_buf(),
        files: opened,
        tensors,
    }
}

/// The export files the real tests read, by the index.
fn export_files_for(prefixes: &[&str]) -> Vec<String> {
    let index = read_hf_json(
        &std::fs::read(Path::new(export_file()).join("model.safetensors.index.json"))
            .expect("the index"),
    )
    .expect("JSON");
    let map = member(&index, "weight_map").expect("a weight map");
    let mut files: Vec<String> = map
        .as_object()
        .expect("an object")
        .iter()
        .filter(|(name, _)| prefixes.iter().any(|prefix| name.starts_with(prefix)))
        .filter_map(|(_, file)| file.as_text().map(str::to_owned))
        .collect();
    files.sort();
    files.dedup();
    files
}

fn export_for(prefixes: &[&str]) -> Export {
    let files = export_files_for(prefixes);
    let names: Vec<&str> = files.iter().map(String::as_str).collect();
    indexed(Path::new(export_file()), &names)
}

/// Squared error and squared reference of one decoding against its original.
#[derive(Default)]
struct Error {
    residual: f64,
    reference: f64,
}

impl Error {
    fn add(&mut self, decoded: f32, original: f32) {
        let residual = f64::from(decoded) - f64::from(original);
        self.residual += residual * residual;
        self.reference += f64::from(original) * f64::from(original);
    }

    fn relative(&self) -> f64 {
        (self.residual / self.reference).sqrt()
    }
}

/// The three readings of a code byte the proof compares.
fn decodings(codes: &[u8], scales: &[u8], originals: &[f32], errors: &mut [Error; 3]) {
    for (index, original) in originals.iter().enumerate() {
        let scale = e8m0_value(scales[index / 32]).expect("finite");
        let byte = codes[index / 2];
        let (proven, swapped) = if index % 2 == 0 {
            (byte & 15, byte >> 4)
        } else {
            (byte >> 4, byte & 15)
        };
        // a two's-complement four-bit integer in steps of 0.5, the other common table
        let twos = f32::from(((proven << 4) as i8) >> 4) * 0.5;
        errors[0].add(e2m1_value(proven) * scale, *original);
        errors[1].add(e2m1_value(swapped) * scale, *original);
        errors[2].add(twos * scale, *original);
    }
}

/// The proof's tally: the three decodings' errors and the requantized bytes that differ.
#[derive(Default)]
struct Proof {
    errors: [Error; 3],
    bytes: usize,
    mismatched: usize,
}

impl Proof {
    fn compare(&mut self, originals: &[f32], codes: &[u8], scales: &[u8], columns: usize) {
        decodings(codes, scales, originals, &mut self.errors);
        let (mut requantized, mut rescaled) = (Vec::new(), Vec::new());
        for row in originals.chunks_exact(columns) {
            quantize_row_quark(row, &mut requantized, &mut rescaled).expect("finite");
        }
        self.bytes += codes.len() + scales.len();
        self.mismatched += requantized
            .iter()
            .zip(codes)
            .chain(rescaled.iter().zip(scales))
            .filter(|(mine, theirs)| mine != theirs)
            .count();
    }
}

/// **The nibble order and the code table, proven on the real files**: layer 0's 512 routed
/// `down_proj` experts and its shared expert's three matrices from the BF16 sample shard, and the
/// routed `gate_up_proj` slices of the experts fetched by byte range, against the export. Element
/// `2j` in the low nibble under the OCP E2M1 table has the MXFP4 quantization error (about 11 %
/// relative RMS); the swapped order and a two's-complement table have errors near or above the
/// weights themselves; and Quark's static quantizer applied to every BF16 original gives the
/// export's code and scale bytes **exactly**, so the routed gate is rows 0-639 of `gate_up_proj`
/// and the up rows 640-1279. The export's BF16 tensors in the sample shard are the original's bits.
#[test]
#[ignore = "reads the real export and the BF16 sample (about 2 GB); run with --ignored"]
fn the_real_export_packs_element_2j_low_and_is_quarks_quantizer() {
    let sample_shard = format!("{sample_file}/{SAMPLE_SHARD}", sample_file = sample_file());
    if !present(
        "the_real_export_packs_element_2j_low_and_is_quarks_quantizer",
        &[export_file(), &sample_shard],
    ) {
        return;
    }
    let sample = indexed(Path::new(sample_file()), &[SAMPLE_SHARD]);
    let export = export_for(&[
        "model.language_model.layers.0.mlp.",
        "model.language_model.layers.1.linear_attn.",
        "model.language_model.layers.1.attn_hyper_connection.",
    ]);
    let layer = "model.language_model.layers.0.mlp";
    let mut proof = Proof::default();
    let down = sample
        .bf16(&format!("{layer}.experts.down_proj"), &[512, 2560, 640])
        .expect("the routed down_proj");
    for expert in 0..EXPERTS {
        let name = format!("{layer}.experts.{expert}.down_proj.weight");
        let codes = export
            .bytes(&name, SafetensorsDtype::U8, &[2560, 320])
            .expect("codes");
        let scales = export
            .bytes(&format!("{name}_scale"), SafetensorsDtype::U8, &[2560, 20])
            .expect("scales");
        proof.compare(
            &down[expert * 2560 * 640..(expert + 1) * 2560 * 640],
            &codes,
            &scales,
            640,
        );
    }
    let routed = (
        proof.errors[0].relative(),
        proof.errors[1].relative(),
        proof.errors[2].relative(),
    );
    for (projection, rows, columns) in [
        ("gate_proj", 640_u64, 2560_u64),
        ("up_proj", 640, 2560),
        ("down_proj", 2560, 640),
    ] {
        let name = format!("{layer}.shared_expert.{projection}.weight");
        let originals = sample.bf16(&name, &[rows, columns]).expect("shared BF16");
        let codes = export
            .bytes(&name, SafetensorsDtype::U8, &[rows, columns / 2])
            .expect("codes");
        let scales = export
            .bytes(
                &format!("{name}_scale"),
                SafetensorsDtype::U8,
                &[rows, columns / 32],
            )
            .expect("scales");
        proof.compare(&originals, &codes, &scales, columns as usize);
    }
    let ranges = Path::new(sample_file()).join("gate-up-ranges");
    let mut ranged = 0;
    for expert in RANGED_EXPERTS {
        let Ok(slice) = std::fs::read(ranges.join(format!("expert-{expert}.bin"))) else {
            continue;
        };
        ranged += 1;
        let originals: Vec<f32> = slice
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| widen(u16::from_le_bytes(*pair)))
            .collect();
        for (half, projection) in ["gate_proj", "up_proj"].iter().enumerate() {
            let name = format!("{layer}.experts.{expert}.{projection}.weight");
            let codes = export
                .bytes(&name, SafetensorsDtype::U8, &[640, 1280])
                .expect("codes");
            let scales = export
                .bytes(&format!("{name}_scale"), SafetensorsDtype::U8, &[640, 80])
                .expect("scales");
            proof.compare(
                &originals[half * 640 * 2560..(half + 1) * 640 * 2560],
                &codes,
                &scales,
                2560,
            );
        }
    }
    // the export's BF16 tensors are the original's
    let mut identical = 0;
    for name in sample.names() {
        let bf16 = |index: &Export| {
            index
                .tensors
                .get(name)
                .is_some_and(|tensor| tensor.dtype == SafetensorsDtype::Bf16)
        };
        if bf16(&export) && bf16(&sample) {
            let shape = sample.tensor(name).expect("sample").shape.clone();
            assert_eq!(
                sample
                    .bytes(name, SafetensorsDtype::Bf16, &shape)
                    .expect("sample"),
                export
                    .bytes(name, SafetensorsDtype::Bf16, &shape)
                    .expect("export"),
                "`{name}` differs between the export and the original"
            );
            identical += 1;
        }
    }
    println!(
        "nibble_proof routed_down_experts=512 shared_planes=3 ranged_gate_up_experts={ranged} \
         bytes={} requantized_mismatched_bytes={} \
         routed_down_relative_rms: low=2j {:.5} low=2j+1 {:.5} twos_complement {:.5} \
         all_planes_relative_rms: low=2j {:.5} low=2j+1 {:.5} twos_complement {:.5} \
         bf16_tensors_identical={identical}",
        proof.bytes,
        proof.mismatched,
        routed.0,
        routed.1,
        routed.2,
        proof.errors[0].relative(),
        proof.errors[1].relative(),
        proof.errors[2].relative()
    );
    assert_eq!(
        proof.mismatched, 0,
        "Quark's quantizer of the original is the export"
    );
    assert!(proof.errors[0].relative() < 0.15);
    assert!(proof.errors[1].relative() > 1.0 && proof.errors[2].relative() > 0.5);
    assert!(
        identical >= 10,
        "the sample shares BF16 tensors with the export"
    );
}

/// The artifact's manifest: every tensor of the frozen file by name, with its offset and SHA-256.
struct Manifest {
    data_offset: u64,
    tensors: HashMap<String, (String, u64, u64, String)>,
    shards: Vec<ShardRecord>,
}

fn manifest() -> Manifest {
    let text = std::fs::read(Path::new(artifact_file()).join(MANIFEST_FILE)).expect("the manifest");
    let document = read_hf_json(&text).expect("JSON");
    let data_offset = member(&document, "frozen_data_offset")
        .and_then(|value| value.as_unsigned().ok().flatten())
        .expect("the data offset");
    let mut tensors = HashMap::new();
    for entry in member(&document, "frozen_tensors")
        .and_then(JsonValue::as_array)
        .expect("tensors")
    {
        let text = |key: &str| {
            member(entry, key)
                .and_then(JsonValue::as_text)
                .expect("text")
                .to_owned()
        };
        let number = |key: &str| {
            member(entry, key)
                .and_then(|value| value.as_unsigned().ok().flatten())
                .expect("a number")
        };
        tensors.insert(
            text("name"),
            (
                text("type"),
                number("offset"),
                number("bytes"),
                text("sha256"),
            ),
        );
    }
    let shards = member(&document, "ngram_shards")
        .and_then(JsonValue::as_array)
        .expect("shards")
        .iter()
        .map(|line| ShardRecord::parse(line.as_text().expect("a line")).expect("a record"))
        .collect();
    Manifest {
        data_offset,
        tensors,
        shards,
    }
}

impl Manifest {
    fn read(&self, frozen: &File, name: &str) -> Vec<u8> {
        let (_, offset, length, _) = self
            .tensors
            .get(name)
            .unwrap_or_else(|| panic!("the frozen file has no `{name}`"));
        let mut bytes = vec![0_u8; *length as usize];
        frozen
            .read_exact_at(&mut bytes, self.data_offset + offset)
            .expect("a frozen tensor");
        bytes
    }
}

/// **The converted artifact holds the export's bytes** wherever it claims to: every expert unit of
/// layers 0, 1, 24 and 47 and units 0 and 511 of every layer, and every shared unit, are the
/// export's codes and scales byte for byte at the layout's offsets with a zero tail; every BF16 and
/// `I64` tensor's SHA-256 is the export tensor's; the dense matrices of layers 0 and 3 and the MTP
/// layer are Quark's quantizer of their BF16 rows; the MTP units likewise; and the n-gram records
/// point at the right bytes (the BF16 shards' rows are the export tensors', the `Q4_0` shards are
/// the quantizer's rows, every region tree recomputes).
#[test]
#[ignore = "reads the converted artifact and the export (tens of GB); run with --ignored"]
fn the_converted_artifact_holds_the_exports_bytes() {
    let frozen_path = format!(
        "{artifact_file}/{FROZEN_FILE}",
        artifact_file = artifact_file()
    );
    if !present(
        "the_converted_artifact_holds_the_exports_bytes",
        &[export_file(), &frozen_path],
    ) {
        return;
    }
    let manifest = manifest();
    let frozen = File::open(&frozen_path).expect("the frozen file");
    let all: Vec<String> = export_files_for(&["model.", "mtp.", "lm_head"]);
    let names: Vec<&str> = all.iter().map(String::as_str).collect();
    let export = indexed(Path::new(export_file()), &names);
    let layout = UnitLayout::of(HIDDEN, EXPERT_WIDTH);
    let threads = std::thread::available_parallelism().map_or(8, usize::from);
    let mut units_checked = 0;
    for layer in 0..LAYERS {
        let prefix = format!("model.language_model.layers.{layer}.mlp");
        let units = manifest.read(&frozen, &format!("layers.{layer}.mlp.expert_units"));
        let experts: Vec<usize> = if [0, 1, 24, 47].contains(&layer) {
            (0..EXPERTS).collect()
        } else {
            vec![0, EXPERTS - 1]
        };
        let check = |base: &str, unit: &[u8]| {
            let mut expected = vec![0_u8; layout.bytes];
            fill_unit(&export, base, false, &layout, &mut expected).expect("export bytes");
            assert!(
                unit == expected.as_slice(),
                "the unit of `{base}` is not the export's bytes"
            );
        };
        for expert in experts {
            check(
                &format!("{prefix}.experts.{expert}"),
                &units[expert * layout.bytes..(expert + 1) * layout.bytes],
            );
            units_checked += 1;
        }
        let shared = manifest.read(&frozen, &format!("layers.{layer}.mlp.shared_expert_unit"));
        check(&format!("{prefix}.shared_expert"), &shared);
        units_checked += 1;
    }
    // every tensor copied as stored
    let mut copied = 0;
    for name in export.names() {
        let gguf = gguf_name(name);
        let Some((kind, ..)) = manifest.tensors.get(&gguf) else {
            continue;
        };
        if kind != "bf16" && kind != "i64" {
            continue;
        }
        let tensor = export.tensor(name).expect("a tensor");
        let bytes = export
            .bytes(name, tensor.dtype, &tensor.shape)
            .expect("export bytes");
        assert_eq!(
            hex(&table::sha256(&bytes)),
            manifest.tensors[&gguf].3,
            "`{gguf}` is not the export's bytes"
        );
        copied += 1;
    }
    // dense matrices and the MTP units: Quark's quantizer of the BF16 rows
    let mut dense_error = Error::default();
    let mut dense_checked = 0;
    for name in export.names() {
        let gguf = gguf_name(name);
        let in_sample = gguf.starts_with("layers.0.")
            || gguf.starts_with("layers.3.")
            || gguf.starts_with("mtp.");
        if !in_sample || !DENSE_SUFFIXES.iter().any(|suffix| name.ends_with(suffix)) {
            continue;
        }
        let tensor = export.tensor(name).expect("a tensor");
        let values = export.bf16(name, &tensor.shape).expect("BF16");
        let stored = manifest.read(&frozen, &gguf);
        let columns = tensor.shape[1] as usize;
        assert_eq!(
            stored,
            dense_blocks(&values, columns, threads).expect("finite"),
            "`{gguf}` is not the quantizer's blocks"
        );
        for (block, original) in stored
            .as_chunks::<17>()
            .0
            .iter()
            .zip(values.as_chunks::<32>().0)
        {
            for (decoded, value) in dequantize_ggml_block(block)
                .expect("finite")
                .iter()
                .zip(original)
            {
                dense_error.add(*decoded, *value);
            }
        }
        dense_checked += 1;
    }
    let mtp_units = manifest.read(&frozen, "mtp.layers.0.mlp.expert_units");
    let mut mtp_error = Error::default();
    for expert in [0, 7, 255, 511] {
        let base = format!("mtp.layers.0.mlp.experts.{expert}");
        let unit = &mtp_units[expert * layout.bytes..(expert + 1) * layout.bytes];
        let mut expected = vec![0_u8; layout.bytes];
        fill_unit(&export, &base, true, &layout, &mut expected).expect("BF16");
        assert!(
            unit == expected.as_slice(),
            "the MTP unit of `{base}` is not the quantizer's"
        );
        for (projection, plane) in ["gate_proj", "up_proj", "down_proj"]
            .iter()
            .zip(layout.planes())
        {
            let originals = export
                .bf16(
                    &format!("{base}.{projection}.weight"),
                    &[plane.rows as u64, plane.columns as u64],
                )
                .expect("BF16");
            let mut decoded = vec![0.0_f32; originals.len()];
            for (row, out) in decoded.chunks_exact_mut(plane.columns).enumerate() {
                let codes =
                    &unit[plane.codes_offset + row * plane.columns / 2..][..plane.columns / 2];
                let scales =
                    &unit[plane.scales_offset + row * plane.columns / 32..][..plane.columns / 32];
                dequantize_quark_row(codes, scales, out).expect("finite");
            }
            for (value, original) in decoded.iter().zip(&originals) {
                mtp_error.add(*value, *original);
            }
        }
    }
    // the n-gram records
    let rows = 2_500_012_u64;
    let table_file =
        File::open(Path::new(artifact_file()).join(TABLE_Q4_0_FILE)).expect("the table file");
    let mut table_checked = 0;
    let mut table_error = Error::default();
    for shard in [0_u32, 64, 127] {
        let bf16 = manifest
            .shards
            .iter()
            .find(|record| record.encoding == RowEncoding::Bf16 && record.shard == shard)
            .expect("a BF16 record");
        let q4 = manifest
            .shards
            .iter()
            .find(|record| record.encoding == RowEncoding::Q4_0 && record.shard == shard)
            .expect("a Q4_0 record");
        let name = ngram_shard_name(shard as usize);
        let tensor = export.tensor(&name).expect("a shard");
        assert_eq!(
            (bf16.file.as_str(), bf16.offset, bf16.rows),
            (tensor.file.as_str(), tensor.offset, rows)
        );
        let region = export
            .read_at(&bf16.file, bf16.region_offset, bf16.region_length)
            .expect("the region");
        assert_eq!(
            table::region_tree(&region, threads).expect("a tree"),
            bf16.region_tree
        );
        let start = (bf16.offset - bf16.region_offset) as usize;
        let bf16_rows = &region[start..start + (rows * bf16.stride) as usize];
        let mut q4_region = vec![0_u8; q4.region_length as usize];
        table_file
            .read_exact_at(&mut q4_region, q4.region_offset)
            .expect("the Q4_0 region");
        assert_eq!(
            table::region_tree(&q4_region, threads).expect("a tree"),
            q4.region_tree
        );
        let start = (q4.offset - q4.region_offset) as usize;
        let q4_rows = &q4_region[start..start + (rows * q4.stride) as usize];
        let checked_rows = 200_000_usize;
        let mut expected = Vec::new();
        q4_0::quantize_bf16_rows(
            &bf16_rows[..checked_rows * 320],
            TABLE_WIDTH,
            0,
            &mut expected,
            &mut Q4_0Census::default(),
        )
        .expect("finite rows");
        assert!(
            expected == q4_rows[..checked_rows * 90],
            "shard {shard}'s Q4_0 rows"
        );
        // the 4-bit rows' error against the BF16 rows, through the registered decoders
        let (mut original, mut decoded) = (vec![0.0_f32; 160], vec![0.0_f32; 160]);
        for row in 0..checked_rows {
            RowEncoding::Bf16
                .decode_row(&bf16_rows[row * 320..(row + 1) * 320], &mut original)
                .expect("a BF16 row");
            RowEncoding::Q4_0
                .decode_row(&q4_rows[row * 90..(row + 1) * 90], &mut decoded)
                .expect("a Q4_0 row");
            for (value, reference) in decoded.iter().zip(&original) {
                table_error.add(*value, *reference);
            }
        }
        table_checked += 1;
    }
    println!(
        "artifact_check units={units_checked} copied_tensors={copied} dense_tensors={dense_checked} \
         dense_relative_rms={:.5} mtp_relative_rms={:.5} table_shards={table_checked} \
         table_q4_0_relative_rms={:.5}",
        dense_error.relative(),
        mtp_error.relative(),
        table_error.relative()
    );
    let stored = manifest
        .tensors
        .values()
        .filter(|(kind, ..)| kind == "bf16" || kind == "i64")
        .count();
    assert_eq!(copied, stored, "every tensor stored as is was checked");
    assert_eq!(
        dense_checked, 11,
        "layer 0's three, layer 3's four, the MTP layer's four"
    );
}

/// A safetensors file written for the oracle: `tensors` in order, each `(name, shape, bytes)`.
fn write_safetensors(path: &Path, tensors: Vec<(String, Vec<u64>, Vec<u8>)>) {
    let mut offset = 0_u64;
    let mut header = String::from("{");
    for (index, (name, shape, bytes)) in tensors.iter().enumerate() {
        if index > 0 {
            header.push(',');
        }
        let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
        header.push_str(&format!(
            "\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
            shape.join(","),
            offset + bytes.len() as u64
        ));
        offset += bytes.len() as u64;
    }
    header.push('}');
    while (8 + header.len()) % 8 != 0 {
        header.push(' ');
    }
    let mut out = BufWriter::new(File::create(path).expect("a scratch file"));
    out.write_all(&(header.len() as u64).to_le_bytes())
        .expect("written");
    out.write_all(header.as_bytes()).expect("written");
    for (_, _, bytes) in &tensors {
        out.write_all(bytes).expect("written");
    }
    out.flush().expect("written");
}

/// `f32` values that are BF16 numbers as BF16 bytes (every MXFP4 value is one).
fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| {
            assert_eq!(value.to_bits() & 0xffff, 0, "{value} is not a BF16 number");
            ((value.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

/// Layer 0's units of the frozen file as the oracle's fused tensors: `gate_up_proj` `[512, 1280,
/// 2560]` (gate rows then up rows) and `down_proj` `[512, 2560, 640]`, BF16, exactly the values.
fn units_as_bf16(units: &[u8], count: usize) -> (Vec<u8>, Vec<u8>) {
    let layout = UnitLayout::of(HIDDEN, EXPERT_WIDTH);
    let (mut gate_up, mut down) = (Vec::new(), Vec::new());
    for unit in units.chunks_exact(layout.bytes).take(count) {
        for (index, plane) in layout.planes().iter().enumerate() {
            let mut values = vec![0.0_f32; plane.rows * plane.columns];
            for (row, out) in values.chunks_exact_mut(plane.columns).enumerate() {
                let codes =
                    &unit[plane.codes_offset + row * plane.columns / 2..][..plane.columns / 2];
                let scales =
                    &unit[plane.scales_offset + row * plane.columns / 32..][..plane.columns / 32];
                dequantize_quark_row(codes, scales, out).expect("finite");
            }
            let target = if index < 2 { &mut gate_up } else { &mut down };
            target.extend(bf16_bytes(&values));
        }
    }
    (gate_up, down)
}

/// A ggml `MXFP4` tensor's values as BF16 bytes.
fn ggml_as_bf16(blocks: &[u8]) -> Vec<u8> {
    let values: Vec<f32> = blocks
        .as_chunks::<17>()
        .0
        .iter()
        .flat_map(|block| dequantize_ggml_block(block).expect("finite"))
        .collect();
    bf16_bytes(&values)
}

/// The one-layer configuration the comparison runs: the published text configuration with one
/// `linear_attention` layer, no PLE layer and no MTP.
const ONE_LAYER_CONFIG: &str = r#"{"model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 1,
 "layer_types": ["linear_attention"], "vocab_size": 248320, "num_attention_heads": 24,
 "num_key_value_heads": 2, "head_dim": 256, "hc_count": 4, "hc_lowrank": 320,
 "rope_parameters": {"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25},
 "hidden_act": "silu", "output_gate_type": "sigmoid", "eos_token_id": 248044, "rms_norm_eps": 1e-06,
 "indexer_n_heads": 4, "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4,
 "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
 "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4, "num_experts": 512,
 "num_experts_per_tok": 10, "moe_intermediate_size": 640, "shared_expert_intermediate_size": 640,
 "mtp_num_hidden_layers": 0}"#;

/// A real prompt (English and Polish), tokenized by `tokenizers` 0.22.1 with the export's
/// `tokenizer.json`, no special tokens: "The Vistula is the longest river in Poland. It rises in
/// the Silesian Beskids and flows north through Kraków and Warsaw to the Baltic Sea near Gdańsk.
/// Wisła płynie przez całą Polskę."
const PROMPT: [u32; 46] = [
    760, 629, 375, 5432, 369, 279, 21354, 14367, 303, 26707, 13, 1049, 35937, 303, 279, 326, 3533,
    1068, 17539, 71385, 321, 26565, 9897, 1472, 85399, 11913, 321, 69724, 310, 279, 69543, 14593,
    3043, 220193, 18570, 4729, 13, 15364, 20866, 90981, 164295, 36378, 244399, 55784, 81531, 13,
];

/// The steps of one oracle run over the prompt.
fn oracle_run(directory: &Path) -> Vec<tenta_reference::qwen4_exp::Qwen4ExpStep> {
    let file = tenta_reference::safetensors::ReferenceSafetensors::open(directory)
        .expect("the one-layer model");
    let model =
        tenta_reference::qwen4_exp::Qwen4ExpModel::load(&file).expect("the oracle loads it");
    let mut session = model.session();
    session.feed(&model, &PROMPT).expect("the prompt runs")
}

/// KL(p ‖ q) of two logit rows, in nats, in `f64`.
fn kl(reference: &[f32], other: &[f32]) -> f64 {
    let softmax = |row: &[f32]| -> Vec<f64> {
        let peak = row.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
        let exps: Vec<f64> = row
            .iter()
            .map(|x| (f64::from(*x) - f64::from(peak)).exp())
            .collect();
        let total: f64 = exps.iter().sum();
        exps.iter().map(|x| x / total).collect()
    };
    let (p, q) = (softmax(reference), softmax(other));
    p.iter()
        .zip(&q)
        .filter(|(p, _)| **p > 0.0)
        .map(|(p, q)| p * (p / q.max(1e-300)).ln())
        .sum()
}

fn argmax(row: &[f32]) -> usize {
    row.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (index, value)| {
            if *value > best.1 {
                (index, *value)
            } else {
                best
            }
        })
        .0
}

fn top5(row: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then(a.cmp(b)));
    order.truncate(5);
    order
}

/// What two runs differ by, over the prompt.
fn compare_runs(
    label: &str,
    reference: &[tenta_reference::qwen4_exp::Qwen4ExpStep],
    other: &[tenta_reference::qwen4_exp::Qwen4ExpStep],
) -> (f64, f64) {
    let (mut kl_total, mut kl_max, mut top1, mut overlap) = (0.0, 0.0_f64, 0, 0);
    let mut stream = Error::default();
    for (a, b) in reference.iter().zip(other) {
        let divergence = kl(&a.logits, &b.logits);
        kl_total += divergence;
        kl_max = kl_max.max(divergence);
        top1 += usize::from(argmax(&a.logits) == argmax(&b.logits));
        let (x, y) = (top5(&a.logits), top5(&b.logits));
        overlap += x.iter().filter(|index| y.contains(index)).count();
        for (value, original) in b.stream.iter().zip(&a.stream) {
            stream.add(*value, *original);
        }
    }
    let positions = reference.len();
    let mean = kl_total / positions as f64;
    println!(
        "oracle_layer0 {label}: positions={positions} mean_kl={mean:.6} max_kl={kl_max:.6} \
         top1_agreement={top1}/{positions} top5_overlap={:.3} stream_relative_rms={:.6}",
        overlap as f64 / (5 * positions) as f64,
        stream.relative()
    );
    (mean, stream.relative())
}

/// **Layer 0 through the f32 oracle** (`tenta_reference::qwen4_exp`), from the converted
/// artifact's dequantized weights against the BF16 original's, over a real prompt of 46 tokens:
/// a one-layer model (layer 0, a GDN layer, then the final mixer and the head) whose tensors come
///
/// - for **the reference**: the BF16 sample shard for everything it holds of layer 0 (the routed
///   `down_proj`, the shared expert, the router, the MoE gated residual), the export's BF16 tensors
///   for the rest (layer 0's GDN, its attention gated residual, the embedding, the mixer, the head:
///   the original's bits, which the nibble proof shows for the tensors both hold), the BF16 byte
///   ranges for the gate and up rows of experts 0, 1, 255 and 511, and the export's MXFP4 values
///   for the other experts' gate and up rows (the sample shard does not hold them);
/// - for **the converted**: every tensor from the frozen file, dequantized exactly (the GDN
///   projections from the dense MXFP4, the experts from their units);
/// - and a third run, **the reference with the converted GDN**, which isolates the dense
///   quantization.
///
/// Reported: the mean and largest KL of the logits, top-1 agreement, top-5 overlap and the
/// residual stream's relative error after the layer.
#[test]
#[ignore = "writes two one-layer models (about 16 GB) and runs the f32 oracle three times; run with --ignored"]
fn layer_zero_through_the_oracle_from_the_converted_weights() {
    let sample_shard = format!("{sample_file}/{SAMPLE_SHARD}", sample_file = sample_file());
    let frozen_path = format!(
        "{artifact_file}/{FROZEN_FILE}",
        artifact_file = artifact_file()
    );
    if !present(
        "layer_zero_through_the_oracle_from_the_converted_weights",
        &[export_file(), &sample_shard, &frozen_path],
    ) {
        return;
    }
    let manifest = manifest();
    let frozen = File::open(&frozen_path).expect("the frozen file");
    let sample = indexed(Path::new(sample_file()), &[SAMPLE_SHARD]);
    let export = export_for(&[
        "model.language_model.layers.0.",
        "model.language_model.embed_tokens",
        "model.language_model.hyper_connection_mixer.",
        "lm_head",
    ]);
    let scratch = PathBuf::from(oracle_scratch_file());
    std::fs::create_dir_all(&scratch).expect("scratch");
    let mut names: Vec<String> = export
        .names()
        .iter()
        .filter(|name| expert_prefix(name).is_none())
        .filter(|name| {
            name.starts_with("model.language_model.layers.0.")
                || name.starts_with("model.language_model.embed_tokens")
                || name.starts_with("model.language_model.hyper_connection_mixer.")
                || **name == "lm_head.weight"
        })
        .map(|name| (*name).to_owned())
        .collect();
    names.sort();
    let shared = |prefix: &str| -> Vec<(String, Vec<u64>)> {
        ["gate_proj", "up_proj", "down_proj"]
            .iter()
            .zip([[640_u64, 2560], [640, 2560], [2560, 640]])
            .map(|(projection, shape)| {
                (
                    format!("{prefix}.shared_expert.{projection}.weight"),
                    shape.to_vec(),
                )
            })
            .collect()
    };
    let layer = "model.language_model.layers.0.mlp";
    let converted_units = manifest.read(&frozen, "layers.0.mlp.expert_units");
    let (converted_gate_up, converted_down) = units_as_bf16(&converted_units, EXPERTS);
    // the export's units, for the reference's gate and up rows the sample does not hold
    let mut reference_gate_up = converted_gate_up.clone();
    let slice = 1280 * 2560 * 2;
    let mut ranged = Vec::new();
    for expert in RANGED_EXPERTS {
        if let Ok(bytes) = std::fs::read(
            Path::new(sample_file()).join(format!("gate-up-ranges/expert-{expert}.bin")),
        ) {
            reference_gate_up[expert * slice..(expert + 1) * slice].copy_from_slice(&bytes);
            ranged.push(expert);
        }
    }
    // the three models' tensors
    let build = |which: &str| -> Vec<(String, Vec<u64>, Vec<u8>)> {
        let mut tensors = Vec::new();
        for name in &names {
            let tensor = export.tensor(name).expect("a tensor");
            let gguf = gguf_name(name);
            let dense = DENSE_SUFFIXES.iter().any(|suffix| name.ends_with(suffix));
            let bytes = if which == "converted" || (which == "converted-gdn" && dense) {
                if dense {
                    ggml_as_bf16(&manifest.read(&frozen, &gguf))
                } else {
                    manifest.read(&frozen, &gguf)
                }
            } else if sample.tensors.contains_key(name.as_str()) {
                sample
                    .bytes(name, SafetensorsDtype::Bf16, &tensor.shape)
                    .expect("sample")
            } else {
                export
                    .bytes(name, SafetensorsDtype::Bf16, &tensor.shape)
                    .expect("export")
            };
            tensors.push((name.clone(), tensor.shape.clone(), bytes));
        }
        if which == "converted" {
            let unit = manifest.read(&frozen, "layers.0.mlp.shared_expert_unit");
            let (gate_up, down) = units_as_bf16(&unit, 1);
            let half = gate_up.len() / 2;
            let parts = [gate_up[..half].to_vec(), gate_up[half..].to_vec(), down];
            for ((name, shape), bytes) in shared(layer).into_iter().zip(parts) {
                tensors.push((name, shape, bytes));
            }
            tensors.push((
                format!("{layer}.experts.gate_up_proj"),
                vec![512, 1280, 2560],
                converted_gate_up.clone(),
            ));
            tensors.push((
                format!("{layer}.experts.down_proj"),
                vec![512, 2560, 640],
                converted_down.clone(),
            ));
        } else {
            for (name, shape) in shared(layer) {
                let bytes = sample
                    .bytes(&name, SafetensorsDtype::Bf16, &shape)
                    .expect("sample");
                tensors.push((name, shape, bytes));
            }
            tensors.push((
                format!("{layer}.experts.gate_up_proj"),
                vec![512, 1280, 2560],
                reference_gate_up.clone(),
            ));
            let down = format!("{layer}.experts.down_proj");
            let bytes = sample
                .bytes(&down, SafetensorsDtype::Bf16, &[512, 2560, 640])
                .expect("sample");
            tensors.push((down, vec![512, 2560, 640], bytes));
        }
        tensors
    };
    let mut runs = Vec::new();
    for which in ["reference", "converted", "converted-gdn"] {
        let directory = scratch.join(which);
        std::fs::create_dir_all(&directory).expect("scratch");
        std::fs::write(directory.join("config.json"), ONE_LAYER_CONFIG).expect("config");
        write_safetensors(&directory.join("model.safetensors"), build(which));
        let started = std::time::Instant::now();
        runs.push(oracle_run(&directory));
        println!(
            "oracle_layer0 run={which} seconds={:.1}",
            started.elapsed().as_secs_f64()
        );
        std::fs::remove_dir_all(&directory).expect("scratch removed");
    }
    println!("oracle_layer0 bf16_gate_up_experts={ranged:?}");
    let (converted_kl, converted_stream) =
        compare_runs("converted_vs_reference", &runs[0], &runs[1]);
    compare_runs("converted_gdn_only_vs_reference", &runs[0], &runs[2]);
    compare_runs("converted_vs_converted_gdn_only", &runs[2], &runs[1]);
    for step in runs.iter().flatten() {
        assert!(step.logits.iter().all(|value| value.is_finite()));
    }
    assert!(
        converted_stream < 0.2,
        "the stream after layer 0 is within MXFP4's error"
    );
    assert!(converted_kl.is_finite());
}
