// =============================================================================
// File: onnx_reference.rs
// Description: TF-P02-080 S3 controls C3 and C4: the ONNX CPU reference against the independent
//              oracle's goldens (52 per-operator cases, the S1/S2 heads, the S2-C21 random
//              graphs, the conformance head and YuNet on two seeds), plus the reference's own
//              refusals on heads it cannot execute.
// Example: cargo test -p tenta-reference --test onnx_reference
// =============================================================================

//! The fixtures under `tests/fixtures/s3-onnx/` are byte copies of the S3 packet's goldens
//! (`evidence/TF-P02-080/s3-yunet-b4-readiness-20261006/goldens/`) and of S2's YuNet head, pinned
//! by their `MANIFEST.sha256`, with one line changed: `s3-goldens.txt`'s Sigmoid `registry` line
//! names the CPU rule `sigmoid-6-s3-v2` of decision S6-14 (`08d29266…`) in place of S3's `-v1`
//! (`tenta-ir`'s `c1_the_s3_golden_fixtures_name_the_same_registry` checks both copies). No test
//! reads `evidence/`.
//!
//! **Comparison rule (contract 3.1, 4.2).** Any NaN equals any NaN; otherwise the bits must be
//! equal. Digests write every f32 NaN as `0x7FC00000`. Sigmoid computes its `exp` with the
//! project's `tenta-exp` v1 since TF-P02-080 S6-A (decision S6-14), so it is bit-exact on every
//! host and every digest is compared everywhere. The S4 packet review
//! (`s4-packet-review-20261007.md` §1.3) measured that the move changes none of the 2³² binary32
//! Sigmoid outputs on x86_64 (glibc) or the M4 (Apple's libm), and S6-A's ignored exhaustive sweep
//! (`s6_sigmoid_exp.rs`) repeated it against this host's glibc, so the S3 goldens stand unchanged;
//! the gate checks the reference against `tenta-exp`'s own goldens there.

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tenta_execution_artifact::{
    ExecutionManifest, OnnxGraphDimension, OnnxGraphField, OnnxGraphHead, OnnxGraphParseLimits,
    ProfileDescriptor, decode_onnx_graph_head, onnx_graph_body_hash, onnx_graph_dtype_width,
};
use tenta_reference::onnx::{
    DTYPE_F32, DTYPE_INT32, DTYPE_INT64, DTYPE_UINT8, OperatorRefusal, REFERENCE_VALUE_CAP,
    ReferenceRefusal, ReferenceTensor, reshape_dims, resize_nearest_dims, run_onnx_graph,
};

/// `schema_ref` of the `onnx-graph` v1 profile: `onnx-schema-table`/1 (S2 contract).
const SCHEMA_TABLE_DIGEST: &str =
    "afa11847330fe7f87f9263ab3c3e288fc8a0286196f54df9c8913510db922f92";
/// The canonical f32 NaN of the goldens and digests.
const CANONICAL_NAN: [u8; 4] = 0x7FC0_0000_u32.to_le_bytes();

// ---- fixtures ----------------------------------------------------------------------------------

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/s3-onnx")
}

fn read(relative: &str) -> Vec<u8> {
    std::fs::read(dir().join(relative)).unwrap_or_else(|error| panic!("{relative}: {error}"))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn sha(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}

fn goldens() -> String {
    String::from_utf8(read("s3-goldens.txt")).expect("utf-8 goldens")
}

/// The word after `marker` (which ends in `=`) in a golden line.
fn after<'a>(line: &'a str, marker: &str) -> &'a str {
    line.split(marker)
        .nth(1)
        .and_then(|rest| rest.split_whitespace().next())
        .unwrap_or_else(|| panic!("no {marker} in {line}"))
}

/// The value after `key=` in a golden line.
fn field<'a>(line: &'a str, key: &str) -> &'a str {
    line.split_whitespace()
        .find_map(|word| {
            word.strip_prefix(key)
                .and_then(|rest| rest.strip_prefix('='))
        })
        .unwrap_or_else(|| panic!("no {key}= in {line}"))
}

fn files_under(root: &Path, at: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(at).expect("fixture dir") {
        let path = entry.expect("entry").path();
        if path.is_dir() {
            files_under(root, &path, out);
        } else {
            let relative = path.strip_prefix(root).expect("relative");
            out.push(relative.to_string_lossy().replace('\\', "/"));
        }
    }
}

/// The `onnx-graph` v1 profile. Its `schema_ref` is read from a golden head's embedded manifest
/// (this crate does not depend on `tenta-core-types` to spell the hash) and checked against the
/// profile's published identity, so a wrong fixture cannot supply a wrong profile.
fn profile() -> ProfileDescriptor {
    const MAGIC: &[u8] = b"tentaforge-execution-manifest/2";
    let head = read("conformance/onnx-graph-conformance.head");
    let at = head
        .windows(MAGIC.len())
        .position(|window| window == MAGIC)
        .expect("embedded manifest");
    let length = u64::from_le_bytes(head[at - 8..at].try_into().expect("length")) as usize;
    let manifest = ExecutionManifest::decode(&head[at..at + length]).expect("manifest");
    let profile = manifest.profile;
    assert_eq!(profile.name, "onnx-graph");
    assert_eq!(profile.version, 1);
    assert_eq!(
        profile.body_hash,
        onnx_graph_body_hash().expect("body hash")
    );
    assert_eq!(profile.schema_ref.domain().name(), "onnx-schema-table");
    assert_eq!(profile.schema_ref.domain().version(), 1);
    assert_eq!(hex(profile.schema_ref.digest()), SCHEMA_TABLE_DIGEST);
    profile
}

fn decode(bytes: &[u8], profile: &ProfileDescriptor) -> OnnxGraphHead {
    decode_onnx_graph_head(bytes, profile, &OnnxGraphParseLimits::FIXED)
        .expect("golden head decodes")
        .0
}

/// A `TFS3PACK` graph fixture: per entry a label, a head and its weights.
fn unpack(bytes: &[u8]) -> Vec<(String, Vec<u8>, Vec<Vec<u8>>)> {
    let mut at = 0_usize;
    let mut take = |n: usize| {
        let slice = &bytes[at..at + n];
        at += n;
        slice
    };
    assert_eq!(take(8), b"TFS3PACK");
    let count = u32::from_le_bytes(take(4).try_into().expect("u32"));
    let mut out = Vec::new();
    for _ in 0..count {
        let label_length = u16::from_le_bytes(take(2).try_into().expect("u16")) as usize;
        let label = String::from_utf8(take(label_length).to_vec()).expect("label");
        let head_length = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
        let head = take(head_length).to_vec();
        let weight_count = u32::from_le_bytes(take(4).try_into().expect("u32"));
        let mut weights = Vec::new();
        for _ in 0..weight_count {
            let length = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
            weights.push(take(length).to_vec());
        }
        out.push((label, head, weights));
    }
    assert_eq!(at, bytes.len(), "bytes after the last pack entry");
    out
}

// ---- the oracle's input generator (corpus §2) --------------------------------------------------

fn splitmix64(seed: u64, count: usize) -> Vec<u64> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        })
        .collect()
}

#[derive(Clone, Copy)]
enum Generator {
    /// `((z ≫ 40) − 2²³) / 2¹⁶`, exact in f32.
    Signed,
    /// `z ≫ 56`, the integers 0–255.
    Pixels,
}

/// The oracle's `generate`: for f32 the named generator; for the integer dtypes the oracle's
/// `int` rule whatever the name (`z ≫ 56` for uint8, `z` wrapped to the width otherwise).
fn generate(generator: Generator, dtype: u32, count: usize, seed: u64) -> Vec<u8> {
    let raw = splitmix64(seed, count);
    match dtype {
        DTYPE_F32 => raw
            .iter()
            .flat_map(|&z| {
                let value = match generator {
                    Generator::Signed => ((z >> 40) as i64 - (1 << 23)) as f32 / 65536.0,
                    Generator::Pixels => (z >> 56) as f32,
                };
                value.to_le_bytes()
            })
            .collect(),
        DTYPE_UINT8 => raw.iter().map(|&z| (z >> 56) as u8).collect(),
        DTYPE_INT32 => raw.iter().flat_map(|&z| (z as u32).to_le_bytes()).collect(),
        DTYPE_INT64 => raw.iter().flat_map(|&z| z.to_le_bytes()).collect(),
        other => panic!("no generator for dtype {other}"),
    }
}

/// Request input `k` at its port's max bounds, from `generator` with seed `seed(k)`.
fn inputs_at_max(
    head: &OnnxGraphHead,
    generator: Generator,
    seed: impl Fn(usize) -> u64,
) -> Vec<ReferenceTensor> {
    head.inputs
        .iter()
        .enumerate()
        .map(|(k, row)| {
            let dims = row.max[..row.rank as usize].to_vec();
            let count = dims.iter().product::<u64>() as usize;
            ReferenceTensor {
                dtype: row.dtype,
                bytes: generate(generator, row.dtype, count, seed(k)),
                dims,
            }
        })
        .collect()
}

// ---- comparison --------------------------------------------------------------------------------

fn width(dtype: u32) -> usize {
    match dtype {
        DTYPE_F32 | DTYPE_INT32 => 4,
        DTYPE_INT64 => 8,
        DTYPE_UINT8 => 1,
        other => panic!("dtype {other}"),
    }
}

/// Little-endian bytes with every f32 NaN written `0x7FC00000`.
fn canonical(tensor: &ReferenceTensor) -> Vec<u8> {
    if tensor.dtype != DTYPE_F32 {
        return tensor.bytes.clone();
    }
    tensor
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|chunk| {
            let value = f32::from_le_bytes(*chunk);
            if value.is_nan() {
                CANONICAL_NAN
            } else {
                value.to_le_bytes()
            }
        })
        .collect()
}

/// The oracle's `output_digest`: per output port, u32 LE rank, each dim u64 LE, then the bytes
/// with NaN canonical.
fn output_digest(outputs: &[ReferenceTensor]) -> String {
    let mut digest = Sha256::new();
    for tensor in outputs {
        digest.update((tensor.dims.len() as u32).to_le_bytes());
        for extent in &tensor.dims {
            digest.update(extent.to_le_bytes());
        }
        digest.update(canonical(tensor));
    }
    hex(&digest.finalize())
}

/// NaN-aware equality of one output with its golden bytes.
fn assert_matches(label: &str, got: &ReferenceTensor, want: &[u8]) {
    assert_eq!(got.bytes.len(), want.len(), "{label}: byte length");
    if got.dtype != DTYPE_F32 {
        assert!(got.bytes == want, "{label}: integer elements differ");
        return;
    }
    for (index, (g, w)) in got
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(want.as_chunks::<4>().0.iter())
        .enumerate()
    {
        let g = f32::from_le_bytes(*g);
        let w = f32::from_le_bytes(*w);
        let equal = (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits();
        assert!(
            equal,
            "{label}: element {index} is {g:e} ({:#010x}), the oracle has {w:e} ({:#010x})",
            g.to_bits(),
            w.to_bits()
        );
    }
}

fn run(
    head: &OnnxGraphHead,
    weights: &[Vec<u8>],
    inputs: &[ReferenceTensor],
) -> Vec<ReferenceTensor> {
    let weights: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    run_onnx_graph(head, &weights, inputs).expect("the reference runs the head")
}

// ---- C0: the fixture copies --------------------------------------------------------------------

#[test]
fn c0_every_fixture_matches_its_manifest() {
    let manifest = String::from_utf8(read("MANIFEST.sha256")).expect("manifest");
    let mut listed = Vec::new();
    for line in manifest.lines() {
        let (digest, path) = line.split_once("  ").expect("sha256sum line");
        assert_eq!(sha(&read(path)), digest, "{path}");
        listed.push(path.to_owned());
    }
    let mut sorted = listed.clone();
    sorted.sort();
    assert_eq!(listed, sorted, "the manifest is sorted");
    let mut present = Vec::new();
    files_under(&dir(), &dir(), &mut present);
    present.retain(|path| path != "MANIFEST.sha256");
    present.sort();
    assert_eq!(
        present, listed,
        "every fixture is listed, and nothing else is present"
    );
}

// ---- C3: the 52 per-operator cases -------------------------------------------------------------

#[test]
fn c3_every_case_equals_the_oracle() {
    let profile = profile();
    let text = goldens();
    let cases: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("case "))
        .collect();
    assert_eq!(cases.len(), 52);
    for line in cases {
        let name = line.split_whitespace().nth(1).expect("case name");
        let bytes = read(&format!("cases/{name}.head"));
        assert_eq!(sha(&bytes), field(line, "sha256"), "{name}: head");
        let head = decode(&bytes, &profile);
        let inputs: Vec<ReferenceTensor> = head
            .inputs
            .iter()
            .enumerate()
            .map(|(k, row)| ReferenceTensor {
                dtype: row.dtype,
                dims: row.max[..row.rank as usize].to_vec(),
                bytes: read(&format!("cases/{name}.in{k}")),
            })
            .collect();
        let weights: Vec<Vec<u8>> = (0..head.weight_count)
            .map(|k| read(&format!("cases/{name}.w{k}")))
            .collect();
        let outputs = run(&head, &weights, &inputs);
        assert_eq!(outputs.len(), head.outputs.len(), "{name}: outputs");
        for (k, output) in outputs.iter().enumerate() {
            assert_eq!(
                output.bytes.len(),
                output.dims.iter().product::<u64>() as usize * width(output.dtype)
            );
            assert_matches(name, output, &read(&format!("cases/{name}.out{k}")));
        }
        let digest = line.rsplit("outputs sha256=").next().expect("digest");
        assert_eq!(output_digest(&outputs), digest, "{name}: output digest");
    }
}

// ---- C4: graphs --------------------------------------------------------------------------------

/// Runs every accepted graph of a pack against its `graph <label> … outputs sha256=` line.
/// Returns how many digests were compared.
fn check_graphs(pack: &[u8], lines: &str, seed_base: u64) -> usize {
    let profile = profile();
    let mut compared = 0;
    let entries = unpack(pack);
    for (label, head_bytes, weights) in &entries {
        let line = lines
            .lines()
            .find(|line| {
                line.split_whitespace()
                    .take(2)
                    .eq(["graph", label.as_str()])
            })
            .unwrap_or_else(|| panic!("{label}: no golden line"));
        if line.contains(" outcome ") {
            continue;
        }
        let head = decode(head_bytes, &profile);
        let inputs = inputs_at_max(&head, Generator::Signed, |k| seed_base + k as u64);
        let outputs = run(&head, weights, &inputs);
        let digest = line.rsplit("outputs sha256=").next().expect("digest");
        assert_eq!(output_digest(&outputs), digest, "{label}");
        compared += 1;
    }
    compared
}

#[test]
fn c4_the_s1_s2_heads_equal_the_oracle() {
    let text = goldens();
    let pack = read("graphs/s1-s2.pack");
    let entries = unpack(&pack);
    assert_eq!(entries.len(), 39);
    let compared = check_graphs(&pack, &text, 200);
    let accepted = text
        .lines()
        .filter(|line| line.starts_with("graph ") && !line.contains(" outcome "))
        .count();
    assert_eq!(compared, accepted);
    assert!(compared > 0);
}

#[test]
fn c4_the_c21_random_graphs_equal_the_oracle() {
    let text = goldens();
    let runs = String::from_utf8(read("graphs/c21-runs.txt")).expect("runs");
    let line = text
        .lines()
        .find(|line| line.starts_with("c21 accepted="))
        .expect("c21 line");
    assert_eq!(
        sha(runs.as_bytes()),
        field(line, "sha256"),
        "c21-runs.txt is the golden digest's text"
    );
    let accepted: usize = field(line, "accepted").parse().expect("count");
    assert_eq!(unpack(&read("graphs/c21.pack")).len(), accepted);
    let compared = check_graphs(&read("graphs/c21.pack"), &runs, 300);
    let runnable = runs
        .lines()
        .filter(|line| !line.contains(" outcome "))
        .count();
    assert_eq!(compared, runnable);
}

#[test]
fn c4_the_conformance_head_equals_the_oracle() {
    let profile = profile();
    let head = decode(&read("conformance/onnx-graph-conformance.head"), &profile);
    let weights = vec![read("conformance/onnx-graph-conformance.w0")];
    let text = goldens();
    let runs: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("conformance run "))
        .collect();
    assert_eq!(runs.len(), 3);
    for line in runs {
        let s: u64 = field(line, "s").parse().expect("s");
        let state: f32 = field(line, "state").parse().expect("state");
        let state_out: f32 = field(line, "state_out").parse().expect("state_out");
        let inputs = vec![
            ReferenceTensor {
                dtype: DTYPE_F32,
                dims: vec![s, 3],
                bytes: generate(Generator::Signed, DTYPE_F32, s as usize * 3, 100 + s),
            },
            ReferenceTensor {
                dtype: DTYPE_F32,
                dims: vec![1],
                bytes: state.to_le_bytes().to_vec(),
            },
        ];
        let outputs = run(&head, &weights, &inputs);
        assert_eq!(outputs[0].dims, vec![s, 3]);
        assert_eq!(
            outputs[1].bytes,
            state_out.to_le_bytes(),
            "s={s}: state_out"
        );
        assert_eq!(output_digest(&outputs), field(line, "sha256"), "s={s}");
    }
}

/// **The S6 near-miss heads run on the reference** (TF-P02-080 S6 control C13): the three full
/// heads S6-A built with the accepted S2/S3 encoder (`tenta-schedule`'s `s6-onnx` fixtures, pinned
/// there by their manifest) give the S3 oracle's digest on its seeded inputs, so a GPU backend's
/// C13 run has a reference answer.
#[test]
fn c13_the_s6_near_miss_heads_equal_the_oracle() {
    let fixtures =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../schedule/tests/fixtures/s6-onnx");
    let pack = std::fs::read(fixtures.join("near-miss.pack")).expect("near-miss pack");
    let lines = std::fs::read_to_string(fixtures.join("near-miss.txt")).expect("near-miss text");
    let profile = profile();
    let entries = unpack(&pack);
    assert_eq!(entries.len(), 3);
    for (label, head_bytes, weights) in &entries {
        let line = lines
            .lines()
            .find(|line| line.split_whitespace().nth(1) == Some(label.as_str()))
            .unwrap_or_else(|| panic!("{label}: no golden line"));
        assert_eq!(sha(head_bytes), field(line, "head_sha256"), "{label}");
        let head = decode(head_bytes, &profile);
        let inputs = inputs_at_max(&head, Generator::Signed, |k| 6200 + k as u64);
        let outputs = run(&head, weights, &inputs);
        assert_eq!(
            output_digest(&outputs),
            after(line, "outputs sha256="),
            "{label}"
        );
    }
}

#[test]
fn c4_yunet_equals_the_oracle_on_both_seeds() {
    let profile = profile();
    let head = decode(&read("heads/yunet.bin"), &profile);
    let text = goldens();
    let head_line = text
        .lines()
        .find(|line| line.starts_with("yunet head "))
        .expect("yunet head line");
    assert_eq!(sha(&read("heads/yunet.bin")), field(head_line, "sha256"));
    let entries = unpack(&read("graphs/yunet-weights.pack"));
    let [(label, empty, weights)] = entries.as_slice() else {
        panic!("one YuNet weights entry");
    };
    assert_eq!(
        (label.as_str(), empty.len(), weights.len()),
        ("yunet", 0, 106)
    );
    let seeds: Vec<&str> = text
        .lines()
        .filter(|line| line.starts_with("yunet seed="))
        .collect();
    assert_eq!(
        seeds.len(),
        2,
        "the goldens carry YuNet seeds 1001 and 1002"
    );
    for line in seeds {
        let seed: u64 = field(line, "seed").parse().expect("seed");
        let inputs = inputs_at_max(&head, Generator::Pixels, |_| seed);
        assert_eq!(
            sha(&inputs[0].bytes),
            after(line, "input sha256="),
            "seed {seed}: input"
        );
        let started = Instant::now();
        let outputs = run(&head, weights, &inputs);
        eprintln!(
            "yunet seed {seed}: {:.1} s",
            started.elapsed().as_secs_f64()
        );
        let per: Vec<String> = outputs
            .iter()
            .map(|output| sha(&canonical(output))[..16].to_owned())
            .collect();
        assert_eq!(
            per.join(" "),
            line.split("per_output16=")
                .nth(1)
                .expect("per output")
                .trim()
        );
        assert_eq!(
            output_digest(&outputs),
            after(line, "outputs sha256="),
            "seed {seed}"
        );
    }
}

// ---- refusals ----------------------------------------------------------------------------------

/// Zero weights at their declared dims, for heads whose weights the fixtures do not carry.
fn zero_weights(head: &OnnxGraphHead) -> Vec<Vec<u8>> {
    (0..head.weight_count as usize)
        .map(|k| {
            let value = &head.values[head.input_count as usize + k];
            let count: u64 = value
                .dimensions
                .iter()
                .map(|dimension| match dimension {
                    OnnxGraphDimension::Static(extent) => *extent,
                    other => panic!("weight dimension {other:?}"),
                })
                .product();
            let width = onnx_graph_dtype_width(value.dtype).expect("ADR-0045 dtype");
            vec![0; (count * width) as usize]
        })
        .collect()
}

fn hostile(name: &str) -> OnnxGraphHead {
    decode(&read(&format!("hostile/{name}.head")), &profile())
}

fn attempt(
    head: &OnnxGraphHead,
    weights: &[Vec<u8>],
) -> Result<Vec<ReferenceTensor>, ReferenceRefusal> {
    let inputs = inputs_at_max(head, Generator::Signed, |k| 7 + k as u64);
    let weights: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    run_onnx_graph(head, &weights, &inputs)
}

fn case(name: &str) -> (OnnxGraphHead, Vec<Vec<u8>>) {
    let head = decode(&read(&format!("cases/{name}.head")), &profile());
    let weights = (0..head.weight_count)
        .map(|k| read(&format!("cases/{name}.w{k}")))
        .collect();
    (head, weights)
}

#[test]
fn h24_a_conv_whose_declared_result_shape_lies_is_refused() {
    let head = hostile("h24_conv_result_shape_lies");
    let weights = zero_weights(&head);
    assert_eq!(
        attempt(&head, &weights),
        Err(ReferenceRefusal::ResultShape { node: 0 })
    );
}

#[test]
fn h29_a_relu_over_a_symbolic_batch_runs() {
    let head = hostile("h29_relu_symbolic_batch_admitted");
    let weights = zero_weights(&head);
    let inputs = inputs_at_max(&head, Generator::Signed, |k| 7 + k as u64);
    let outputs = attempt(&head, &weights).expect("h29 runs");
    let expected: Vec<u8> = inputs[0]
        .bytes
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|chunk| {
            let value = f32::from_le_bytes(*chunk);
            (if value > 0.0 { value } else { 0.0 }).to_le_bytes()
        })
        .collect();
    assert_eq!(outputs[0].dims, inputs[0].dims);
    assert_eq!(outputs[0].bytes, expected);
}

#[test]
fn h30_a_value_dependent_result_is_refused() {
    let head = hostile("h30_relu_value_dependent_result");
    let weights = zero_weights(&head);
    assert!(
        matches!(
            attempt(&head, &weights),
            Err(ReferenceRefusal::Dimension { .. })
        ),
        "{:?}",
        attempt(&head, &weights)
    );
}

/// Whether the reference's refusal is of the class the backend rule names.
fn same_class(rule: &str, refusal: ReferenceRefusal) -> bool {
    use ReferenceRefusal as R;
    match rule {
        "UnknownOperation" | "NotExecutable" | "DtypeNotRealized" => {
            matches!(refusal, R::Unsupported { .. })
        }
        "RecordShape" | "RecordNotAdmitted" | "RecordValue" => matches!(
            refusal,
            R::Record { .. }
                | R::Operator {
                    refusal: OperatorRefusal::Parameter,
                    ..
                }
        ),
        "NodeArity" | "DtypeMismatch" => matches!(refusal, R::Operands { .. }),
        "OperandShape" => matches!(
            refusal,
            R::Operator {
                refusal: OperatorRefusal::OperandShape,
                ..
            }
        ),
        "ResultExtent" => matches!(
            refusal,
            R::Operator {
                refusal: OperatorRefusal::ResultExtent,
                ..
            }
        ),
        "ResultShape" => matches!(refusal, R::ResultShape { .. } | R::Dimension { .. }),
        "WorkCap" | "ArenaCap" => matches!(refusal, R::ValueCap { .. } | R::WorkCap),
        "WeightEncoding" => matches!(refusal, R::Weight { .. }),
        _ => false,
    }
}

/// Every hostile head of the packet: the reference refuses each one the backend refuses for a
/// reason that changes what executing it would mean. Three are not required to be refused:
/// `h02` (the reference executes by operation name and version and does not consult schema
/// digests, contract 4.1), `h28` (a symbolic spatial extent is a backend admission limit, N4d;
/// the reference evaluates it at the request's extents) and `h29` (admitted).
#[test]
fn every_hostile_head_that_changes_the_semantics_is_refused() {
    let profile = profile();
    let mut refused = 0;
    for line in goldens()
        .lines()
        .filter(|line| line.starts_with("hostile "))
    {
        let name = line.split_whitespace().nth(1).expect("name");
        let head = decode(&read(&format!("hostile/{name}.head")), &profile);
        if name == "h28_conv_symbolic_spatial" {
            // 46 M multiply-adds at its max bounds: correct, but slow in a debug build.
            continue;
        }
        let outcome = attempt(&head, &zero_weights(&head));
        match name {
            "h02_schema_digest_mismatch" | "h29_relu_symbolic_batch_admitted" => {
                assert!(outcome.is_ok(), "{name}: {outcome:?}");
            }
            _ => {
                let refusal = outcome.expect_err(name);
                let rule = line.split(" outcome ").nth(1).expect("outcome");
                let rule = rule.split_whitespace().nth(1).expect("rule");
                assert!(same_class(rule, refusal), "{name}: {rule} but {refusal:?}");
                refused += 1;
            }
        }
    }
    assert_eq!(refused, 44);
}

#[test]
fn a_relu_renamed_constant_is_not_executable() {
    let (mut head, weights) = case("relu01_signed");
    head.operations[0].name = "Constant".to_owned();
    assert_eq!(
        attempt(&head, &weights),
        Err(ReferenceRefusal::Unsupported { node: 0 })
    );
}

#[test]
fn a_record_outside_the_admitted_subset_is_refused() {
    let (mut head, weights) = case("conv01_dense_3x3_bias");
    head.records[0].fields[1] = OnnxGraphField::Ints(vec![2, 2]);
    assert_eq!(
        attempt(&head, &weights),
        Err(ReferenceRefusal::Record { node: 0 })
    );
}

#[test]
fn a_resize_past_the_value_cap_is_refused_before_any_work() {
    let (mut head, weights) = case("resize01_x2_yunet");
    let scale = 4096.0_f32;
    let OnnxGraphField::Floats(scales) = &mut head.records[0].fields[7] else {
        panic!("resize scales");
    };
    let rank = scales.len();
    *scales = vec![scale.to_bits(); rank];
    let input_dims: Vec<u64> = head.inputs[0].max[..rank].to_vec();
    let result = head.nodes[0].results[0] as usize;
    head.values[result].dimensions = input_dims
        .iter()
        .map(|extent| OnnxGraphDimension::Static(extent * 4096))
        .collect();
    assert!(
        input_dims
            .iter()
            .map(|extent| extent * 4096)
            .product::<u64>()
            > REFERENCE_VALUE_CAP
    );
    assert_eq!(
        attempt(&head, &weights),
        Err(ReferenceRefusal::ValueCap { value: result })
    );
}

#[test]
fn a_conv_past_the_work_cap_is_refused_before_any_work() {
    // X f32[1,1,1,1], W f32[1,1,64,64], pads 2100: the result f32[1,1,4138,4138] is below the
    // value cap, and its work 4138² · (64 · 64 + 1) = 70,153,111,268 exceeds 2³⁶.
    let (mut head, _) = case("conv07_kernel_wider_than_input");
    let static_dims = |dims: &[u64]| {
        dims.iter()
            .map(|d| OnnxGraphDimension::Static(*d))
            .collect()
    };
    head.values[0].dimensions = static_dims(&[1, 1, 1, 1]);
    head.inputs[0].min[..4].copy_from_slice(&[1, 1, 1, 1]);
    head.inputs[0].max[..4].copy_from_slice(&[1, 1, 1, 1]);
    head.values[1].dimensions = static_dims(&[1, 1, 64, 64]);
    head.values[2].dimensions = static_dims(&[1, 1, 4138, 4138]);
    head.records[0].fields[3] = OnnxGraphField::Ints(vec![64, 64]);
    head.records[0].fields[4] = OnnxGraphField::Ints(vec![2100; 4]);
    let weights = vec![vec![0_u8; 64 * 64 * 4]];
    assert_eq!(attempt(&head, &weights), Err(ReferenceRefusal::WorkCap));
}

#[test]
fn wrong_inputs_and_weights_are_refused() {
    let (head, weights) = case("conv01_dense_3x3_bias");
    let mut inputs = inputs_at_max(&head, Generator::Signed, |_| 1);
    let short: Vec<&[u8]> = weights[..1].iter().map(Vec::as_slice).collect();
    assert_eq!(
        run_onnx_graph(&head, &short, &inputs),
        Err(ReferenceRefusal::Weight { weight: 1 })
    );
    let all: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    inputs[0].bytes.pop();
    assert_eq!(
        run_onnx_graph(&head, &all, &inputs),
        Err(ReferenceRefusal::Input { port: 0 })
    );
    inputs[0].dims[3] += 1;
    assert_eq!(
        run_onnx_graph(&head, &all, &inputs),
        Err(ReferenceRefusal::Input { port: 0 })
    );
}

/// Mutated heads either run or are refused; none panics.
#[test]
fn mutated_case_heads_never_panic() {
    let text = goldens();
    let interesting: [i64; 7] = [-2, -1, 0, 1, 2, 3, i64::MAX];
    for line in text.lines().filter(|line| line.starts_with("case ")) {
        let name = line.split_whitespace().nth(1).expect("name");
        let (head, weights) = case(name);
        for (record, fields) in head.records.iter().enumerate() {
            for (index, field) in fields.fields.iter().enumerate() {
                let OnnxGraphField::Ints(values) = field else {
                    continue;
                };
                for position in 0..values.len() {
                    for value in interesting {
                        let mut mutated = head.clone();
                        let OnnxGraphField::Ints(values) =
                            &mut mutated.records[record].fields[index]
                        else {
                            unreachable!();
                        };
                        values[position] = value;
                        let _ = attempt(&mutated, &weights);
                    }
                }
            }
        }
        for value in 0..head.values.len() {
            for axis in 0..head.values[value].dimensions.len() {
                for extent in [1, 2, 7, u64::MAX] {
                    let mut mutated = head.clone();
                    mutated.values[value].dimensions[axis] = OnnxGraphDimension::Static(extent);
                    let _ = attempt(&mutated, &weights);
                }
            }
        }
    }
}

// ---- entry functions ---------------------------------------------------------------------------

#[test]
fn resize_extents_use_binary64_from_the_f32_scale() {
    // f32(0.7) < 0.7: ⌊10 · f32(0.7)⌋ = 6 in binary64 (ONNX shape inference), 7 in binary32.
    assert_eq!(resize_nearest_dims(&[10], &[0.7]), Ok(vec![6]));
    assert_eq!(
        resize_nearest_dims(&[1], &[0.5]),
        Err(OperatorRefusal::ResultExtent)
    );
    assert_eq!(
        resize_nearest_dims(&[u64::MAX], &[2.0]),
        Err(OperatorRefusal::ResultExtent)
    );
    assert_eq!(
        resize_nearest_dims(&[4], &[f32::NAN]),
        Err(OperatorRefusal::Parameter)
    );
}

#[test]
fn reshape_dims_follow_reshape_5() {
    assert_eq!(reshape_dims(&[2, 3, 4], &[0, -1]), Ok(vec![2, 12]));
    assert_eq!(reshape_dims(&[2, 3, 4], &[4, 0, 2]), Ok(vec![4, 3, 2]));
    assert_eq!(
        reshape_dims(&[2, 3], &[0, 0, 0]),
        Err(OperatorRefusal::OperandShape)
    );
    assert_eq!(
        reshape_dims(&[2, 3], &[5, -1]),
        Err(OperatorRefusal::OperandShape)
    );
    assert_eq!(
        reshape_dims(&[2, 3], &[-1, -1]),
        Err(OperatorRefusal::Parameter)
    );
    assert_eq!(
        reshape_dims(&[2, 3], &[7]),
        Err(OperatorRefusal::OperandShape)
    );
}
