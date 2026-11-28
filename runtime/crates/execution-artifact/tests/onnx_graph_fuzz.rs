// =============================================================================
// File: onnx_graph_fuzz.rs
// Description: The in-tree deterministic fuzz harness of the `onnx-graph` v1 parser (TF-P02-080 S2,
//              decision S2-3): targets F1-F5 of the packet's fuzz-targets.md, each checking that the
//              parser never panics, accepts only canonical bytes, stays within its budget and a
//              bounded allocation, and refuses stably. No new dependency: a seeded xorshift.
// Example: cargo test -p tenta-execution-artifact --test onnx_graph_fuzz
//          TENTA_FUZZ_ITERATIONS=1000000 TENTA_FUZZ_SEED=7 cargo test ... -- --ignored long_run
// =============================================================================

//! Properties (fuzz-targets.md): P1 every input ends in `Ok` or a typed refusal, never a panic;
//! P2 an accepted input re-encodes to itself; P3 the parse stays inside `V1` and allocates at most
//! a constant multiple of the input length (a thread-local counting allocator measures the peak);
//! P4 refusing the same bytes twice gives the same refusal. Seeds are the packet's golden heads and
//! mutations (`tests/fixtures/onnx-graph/heads/`). A failing input is printed as hex so it can be
//! added to the fixtures.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    ExecutionManifest, ManifestTensorDescriptor, ONNX_GRAPH_PASSES, OnnxGraphClass,
    OnnxGraphDimension, OnnxGraphExpression, OnnxGraphField, OnnxGraphHead, OnnxGraphNode,
    OnnxGraphOperand, OnnxGraphOperation, OnnxGraphParseLimits, OnnxGraphPortRow, OnnxGraphRecord,
    OnnxGraphValue, OnnxGraphWeightBinding, ProfileDescriptor, SpanDescriptor, chunk_leaves,
    decode_onnx_graph_head, onnx_graph_body_hash, onnx_graph_signature, onnx_graph_source_hash,
};

// ---- P3: a thread-local counting allocator -------------------------------------------------------

struct PeakCounting;

thread_local! {
    static TRACK: Cell<(bool, usize, usize)> = const { Cell::new((false, 0, 0)) };
}

unsafe impl GlobalAlloc for PeakCounting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak) = track.get();
            if on {
                let current = current + layout.size();
                track.set((on, current, peak.max(current)));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak) = track.get();
            if on {
                track.set((on, current.saturating_sub(layout.size()), peak));
            }
        });
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static PEAK_COUNTING: PeakCounting = PeakCounting;

/// The peak bytes allocated on this thread while `work` ran.
fn peak_of<T>(work: impl FnOnce() -> T) -> (T, usize) {
    TRACK.with(|track| track.set((true, 0, 0)));
    let result = work();
    let peak = TRACK.with(|track| {
        let (_, _, peak) = track.get();
        track.set((false, 0, 0));
        peak
    });
    (result, peak)
}

// ---- the generator ---------------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
    fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 { 0 } else { self.next() % bound }
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/onnx-graph/heads")
}

fn seeds() -> Vec<Vec<u8>> {
    let mut seeds = Vec::new();
    for directory in [dir(), dir().join("mutations")] {
        let mut paths: Vec<PathBuf> = std::fs::read_dir(&directory)
            .expect("seed directory")
            .map(|entry| entry.expect("entry").path())
            .filter(|path| path.extension().is_some_and(|extension| extension == "bin"))
            .collect();
        paths.sort();
        for path in paths {
            seeds.push(std::fs::read(path).expect("seed"));
        }
    }
    seeds
}

fn schema_ref() -> ContentHash {
    let text = std::fs::read_to_string(dir().join("../s2-goldens.txt")).expect("goldens");
    let digest = text
        .lines()
        .find_map(|line| line.strip_prefix("schema_ref onnx-schema-table/1 sha256="))
        .expect("schema_ref");
    let mut bytes = [0_u8; 32];
    for (index, slot) in bytes.iter_mut().enumerate() {
        *slot = u8::from_str_radix(&digest[2 * index..2 * index + 2], 16).expect("hex");
    }
    ContentHash::new(
        SchemaId::new("onnx-schema-table", 1).expect("schema"),
        bytes,
    )
}

fn profile() -> ProfileDescriptor {
    ProfileDescriptor {
        name: "onnx-graph".to_owned(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body hash"),
        schema_ref: schema_ref(),
    }
}

fn iterations(default: u64) -> u64 {
    std::env::var("TENTA_FUZZ_ITERATIONS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(default)
}

fn seed() -> u64 {
    std::env::var("TENTA_FUZZ_SEED")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(0x5eed_2026_1006)
}

/// P1, P2, P3, P4 on one input.
fn check(bytes: &[u8], profile: &ProfileDescriptor) {
    let started = std::time::Instant::now();
    let (first, peak) =
        peak_of(|| decode_onnx_graph_head(bytes, profile, &OnnxGraphParseLimits::FIXED));
    // P3, time: no input of this size takes the parser seconds (review H-1, M-1).
    let elapsed = started.elapsed();
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "parse took {elapsed:?} on {}",
        hex(bytes)
    );
    let bound = 64 * bytes.len() + (1 << 20);
    assert!(
        peak <= bound,
        "allocation {peak} past {bound} on {}",
        hex(bytes)
    );
    match &first {
        Ok((head, usage)) => {
            assert_eq!(
                head.encode(),
                bytes,
                "non-canonical acceptance: {}",
                hex(bytes)
            );
            let limits = OnnxGraphParseLimits::FIXED;
            assert!(usage.objects <= limits.objects && usage.work <= limits.work);
        }
        Err(refusal) => {
            let second = decode_onnx_graph_head(bytes, profile, &OnnxGraphParseLimits::FIXED);
            assert_eq!(
                second.err().as_ref(),
                Some(refusal),
                "unstable refusal: {}",
                hex(bytes)
            );
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    if bytes.len() > 4096 {
        return format!("<{} bytes>", bytes.len());
    }
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

const PREAMBLE: &[u8] = b"tentaforge-onnx-graph/1\0TFA-OXG1\x01\0\0\0\0\0\0\0";

fn f1(rng: &mut Rng, profile: &ProfileDescriptor, count: u64) {
    for _ in 0..count {
        let length = if rng.chance(95) {
            rng.below(4096)
        } else {
            rng.below(128 * 1024)
        };
        let mut bytes: Vec<u8> = (0..length).map(|_| rng.next() as u8).collect();
        if rng.chance(50) {
            for (slot, byte) in bytes.iter_mut().zip(PREAMBLE) {
                *slot = *byte;
            }
        }
        check(&bytes, profile);
    }
}

fn mutate(rng: &mut Rng, seed: &[u8]) -> Vec<u8> {
    let mut bytes = seed.to_vec();
    let rounds = 1 + rng.below(3);
    for _ in 0..rounds {
        let len = bytes.len().max(1) as u64;
        let at = rng.below(len) as usize;
        match rng.below(7) {
            0 => {
                if let Some(byte) = bytes.get_mut(at) {
                    *byte ^= 1 << rng.below(8);
                }
            }
            1 => {
                let word: u32 = match rng.below(5) {
                    0 => 0,
                    1 => 1,
                    2 => u32::MAX,
                    3 => bytes.len() as u32,
                    _ => rng.next() as u32,
                };
                for (offset, byte) in word.to_le_bytes().into_iter().enumerate() {
                    if let Some(slot) = bytes.get_mut(at + offset) {
                        *slot = byte;
                    }
                }
            }
            2 => bytes.truncate(at),
            3 => bytes.extend((0..1 + rng.below(16)).map(|_| rng.next() as u8)),
            4 => {
                let chunk: Vec<u8> = bytes.iter().skip(at).take(8).copied().collect();
                let into = rng.below(len) as usize;
                for (offset, byte) in chunk.into_iter().enumerate() {
                    if let Some(slot) = bytes.get_mut(into + offset) {
                        *slot = byte;
                    }
                }
            }
            5 => {
                let other = rng.below(len) as usize;
                if at < bytes.len() && other < bytes.len() {
                    bytes.swap(at, other);
                }
            }
            _ => {
                let value = rng.next().to_le_bytes();
                for (offset, byte) in value.into_iter().enumerate() {
                    if let Some(slot) = bytes.get_mut(at + offset) {
                        *slot = byte;
                    }
                }
            }
        }
    }
    bytes
}

fn f2(rng: &mut Rng, profile: &ProfileDescriptor, count: u64) {
    let seeds = seeds();
    for seed in &seeds {
        check(seed, profile);
    }
    for _ in 0..count {
        let seed = &seeds[rng.below(seeds.len() as u64) as usize];
        check(&mutate(rng, seed), profile);
    }
}

fn row(role: u32, dtype: u32, dims: &[(u64, u64, u32)]) -> OnnxGraphPortRow {
    let mut row = OnnxGraphPortRow {
        role,
        pair: 0,
        dtype,
        rank: dims.len() as u32,
        min: [0; 8],
        max: [0; 8],
        symbol: [0; 8],
        value_dependent: 0,
    };
    for (index, (low, high, symbol)) in dims.iter().enumerate() {
        row.min[index] = *low;
        row.max[index] = *high;
        row.symbol[index] = *symbol;
    }
    row
}

/// A random valid head (F3): input ports with static and symbolic dimensions, symbols numbered by
/// first appearance, a compound expression on a result, weights in a real manifest, nodes, outputs
/// naming results, inputs and weights, and runtime or bucketed classes.
fn generate(rng: &mut Rng, profile: &ProfileDescriptor) -> OnnxGraphHead {
    let mut expressions: Vec<OnnxGraphExpression> = Vec::new();
    let mut symbol_bounds: Vec<(u64, u64)> = Vec::new();
    let mut values: Vec<OnnxGraphValue> = Vec::new();
    let mut input_dims: Vec<Vec<(u64, u64, u32)>> = Vec::new();
    let inputs = 1 + rng.below(3);
    for _ in 0..inputs {
        let rank = 1 + rng.below(4);
        let mut dims = Vec::new();
        let mut value_dims = Vec::new();
        for _ in 0..rank {
            if rng.chance(30) {
                // a symbol: reuse an earlier one or declare the next
                let symbol = if !symbol_bounds.is_empty() && rng.chance(40) {
                    1 + rng.below(symbol_bounds.len() as u64) as u32
                } else {
                    let low = 1 + rng.below(16);
                    symbol_bounds.push((low, low + 1 + rng.below(32)));
                    expressions.push(OnnxGraphExpression::Symbol(symbol_bounds.len() as u32));
                    symbol_bounds.len() as u32
                };
                let (low, high) = symbol_bounds[symbol as usize - 1];
                dims.push((low, high, symbol));
                value_dims.push(OnnxGraphDimension::Expression(symbol - 1));
            } else {
                let extent = 1 + rng.below(16);
                dims.push((extent, extent, 0));
                value_dims.push(OnnxGraphDimension::Static(extent));
            }
        }
        input_dims.push(dims);
        values.push(OnnxGraphValue {
            dtype: 66,
            dimensions: value_dims,
        });
    }
    let input_count = values.len() as u32;
    // weights
    let weight_count = rng.below(4) as u32;
    let mut weight_data = Vec::new();
    for _ in 0..weight_count {
        let dims: Vec<u64> = (0..1 + rng.below(3)).map(|_| 1 + rng.below(8)).collect();
        let elements: u64 = dims.iter().product();
        weight_data.push((
            dims.clone(),
            (0..elements * 4)
                .map(|_| rng.next() as u8)
                .collect::<Vec<u8>>(),
        ));
        values.push(OnnxGraphValue {
            dtype: 66,
            dimensions: dims.into_iter().map(OnnxGraphDimension::Static).collect(),
        });
    }
    // operations and nodes: node k is op `Op{k % ops}`; each reads input 0 and, the first time,
    // every weight, then produces one result shaped like input 0 (or, once, a compound extent).
    let op_count = 1 + rng.below(3) as usize;
    let operations: Vec<OnnxGraphOperation> = (0..op_count)
        .map(|k| OnnxGraphOperation {
            namespace: "onnx".to_owned(),
            name: format!("Op{k}"),
            version: 1,
            schema: [k as u8; 32],
        })
        .collect();
    let node_count = op_count + rng.below(3) as usize;
    let mut records: Vec<OnnxGraphRecord> = Vec::new();
    let mut nodes = Vec::new();
    let mut compound_done = false;
    for k in 0..node_count {
        let operation = (k % op_count) as u32;
        let record = OnnxGraphRecord {
            operation,
            fields: vec![
                OnnxGraphField::Int(rng.below(3) as i64),
                OnnxGraphField::Spelling("NOTSET".to_owned()),
            ],
        };
        let index = match records.iter().position(|existing| *existing == record) {
            Some(index) => index,
            None => {
                records.push(record);
                records.len() - 1
            }
        };
        let mut operands = vec![0_u32];
        if k == 0 {
            operands.extend(input_count..input_count + weight_count);
        }
        let mut dims = values[0].dimensions.clone();
        if !compound_done
            && let Some(OnnxGraphDimension::Expression(symbol)) = dims.first().copied()
        {
            expressions.push(OnnxGraphExpression::Add(
                OnnxGraphOperand::Expression(symbol),
                OnnxGraphOperand::Constant(1 + rng.below(4)),
            ));
            dims[0] = OnnxGraphDimension::Expression(expressions.len() as u32 - 1);
            compound_done = true;
        }
        values.push(OnnxGraphValue {
            dtype: 66,
            dimensions: dims,
        });
        nodes.push(OnnxGraphNode {
            operation,
            record: index as u32,
            operands,
            results: vec![values.len() as u32 - 1],
        });
    }
    let bounds_of = |dimension: &OnnxGraphDimension| -> (u64, u64, u32) {
        match *dimension {
            OnnxGraphDimension::Static(extent) => (extent, extent, 0),
            OnnxGraphDimension::Expression(index) => match expressions[index as usize] {
                OnnxGraphExpression::Symbol(symbol) => {
                    let (low, high) = symbol_bounds[symbol as usize - 1];
                    (low, high, symbol)
                }
                OnnxGraphExpression::Add(
                    OnnxGraphOperand::Expression(symbol),
                    OnnxGraphOperand::Constant(c),
                ) => {
                    let (low, high) = symbol_bounds[symbol as usize];
                    (low + c, high + c, 0)
                }
                _ => unreachable!("the generator writes no other expression"),
            },
            OnnxGraphDimension::ValueDependent { min, max } => (min, max, 0),
        }
    };
    // outputs: every result, plus sometimes input 0 and a weight
    let mut output_values: Vec<u32> = (input_count + weight_count..values.len() as u32).collect();
    if rng.chance(30) {
        output_values.push(0);
    }
    if weight_count > 0 && rng.chance(30) {
        output_values.push(input_count);
    }
    output_values.truncate(32);
    let inputs_rows: Vec<OnnxGraphPortRow> =
        input_dims.iter().map(|dims| row(1, 66, dims)).collect();
    let outputs: Vec<(OnnxGraphPortRow, u32)> = output_values
        .iter()
        .map(|value| {
            let dims: Vec<(u64, u64, u32)> = values[*value as usize]
                .dimensions
                .iter()
                .map(bounds_of)
                .collect();
            (row(1, 66, &dims), *value)
        })
        .collect();
    let classes = input_dims
        .iter()
        .map(|dims| {
            if dims.iter().all(|(low, high, _)| low == high) {
                OnnxGraphClass::Exact
            } else if rng.chance(50) {
                OnnxGraphClass::Runtime
            } else {
                let axis = dims
                    .iter()
                    .position(|(low, high, _)| low < high)
                    .expect("a bounded axis");
                let (low, high, _) = dims[axis];
                let mut buckets = vec![vec![high]];
                if high - low > 1 {
                    buckets.insert(0, vec![low + (high - low) / 2]);
                }
                OnnxGraphClass::Bucketed {
                    policy: 1,
                    axes: 1 << axis,
                    buckets,
                }
            }
        })
        .collect();
    let output_rows: Vec<OnnxGraphPortRow> = outputs.iter().map(|(row, _)| *row).collect();
    let signature = onnx_graph_signature(&inputs_rows, &output_rows).expect("signature");
    let source_sha256 = [7_u8; 32];
    let mut tensors = Vec::new();
    let mut end = 0_u64;
    for (k, (dims, data)) in weight_data.iter().enumerate() {
        let offset = if k == 0 { 0 } else { end.div_ceil(64) * 64 };
        tensors.push(ManifestTensorDescriptor {
            role: 0,
            name: format!("w{k:08}"),
            dimensions: dims.clone(),
            encoding: 0,
            span: 0,
            offset,
            length: data.len() as u64,
            alignment: 64,
            chunks: chunk_leaves(data),
            hash: ContentHash::new(
                SchemaId::new("tentaforge-model-tensor", 2).expect("schema"),
                [0; 32],
            ),
            provenance: format!("onnx-initializer {k}"),
        });
        end = offset + data.len() as u64;
    }
    let span_hash = ContentHash::new(
        SchemaId::new("tentaforge-model-span", 2).expect("schema"),
        [0; 32],
    );
    let manifest = ExecutionManifest {
        profile: profile.clone(),
        model_snapshot_hash: onnx_graph_source_hash(source_sha256).expect("source hash"),
        binding_schema_id: "onnx-graph-weights".to_owned(),
        binding_schema_version: 1,
        binding_schema_hash: signature.clone(),
        schedule_class: 0,
        schedule_hash: ContentHash::new(
            SchemaId::new("tentaforge-execution-schedule", 1).expect("schema"),
            [0; 32],
        ),
        spans: if weight_count > 0 {
            vec![SpanDescriptor {
                ordinal: 0,
                kind: 0,
                arena_offset: 0,
                length: end.div_ceil(64) * 64,
                alignment: 64,
                hash: span_hash,
            }]
        } else {
            Vec::new()
        },
        tensors,
        sections: Vec::new(),
        regions: Vec::new(),
    }
    .with_derived_hashes()
    .expect("derived hashes")
    .encode()
    .expect("manifest");
    OnnxGraphHead {
        variant: 0,
        signature,
        source_sha256,
        source_length: 1 + rng.below(1 << 20),
        operations,
        records,
        expressions,
        values,
        input_count,
        weight_count,
        nodes,
        inputs: inputs_rows,
        outputs,
        state: Vec::new(),
        classes,
        manifest,
        bindings: (0..weight_count)
            .map(|k| OnnxGraphWeightBinding {
                value: input_count + k,
                tensor: k,
                lineage: 0,
            })
            .collect(),
        schema_table: schema_ref(),
        passes: ONNX_GRAPH_PASSES.to_vec(),
        specialisation: if rng.chance(30) {
            vec![("N".to_owned(), 1 + rng.below(9))]
        } else {
            Vec::new()
        },
    }
}

fn f3(rng: &mut Rng, profile: &ProfileDescriptor, count: u64) {
    for _ in 0..count {
        let head = generate(rng, profile);
        let bytes = head.encode();
        match decode_onnx_graph_head(&bytes, profile, &OnnxGraphParseLimits::FIXED) {
            Ok((decoded, usage)) => {
                assert_eq!(decoded, head, "decode(encode(s)) != s");
                assert_eq!(head.parse_work(), usage.work, "parse work");
            }
            Err(refusal) => panic!("a generated valid head was refused: {refusal}\n{head:?}"),
        }
    }
}

fn f4(profile: &ProfileDescriptor) {
    for seed in std::fs::read_dir(dir()).expect("heads") {
        let path = seed.expect("entry").path();
        if path.extension().is_none_or(|extension| extension != "bin") {
            continue;
        }
        let bytes = std::fs::read(&path).expect("head");
        let (_, usage) =
            decode_onnx_graph_head(&bytes, profile, &OnnxGraphParseLimits::FIXED).expect("valid");
        assert!(decode_onnx_graph_head(&bytes, profile, &usage).is_ok());
        for index in 0..4 {
            let mut limits = usage;
            let field = match index {
                0 => &mut limits.objects,
                1 => &mut limits.text_bytes,
                2 => &mut limits.work,
                _ => &mut limits.shape_slots,
            };
            if *field == 0 {
                continue;
            }
            *field -= 1;
            let refused = decode_onnx_graph_head(&bytes, profile, &limits);
            assert!(
                matches!(
                    refused,
                    Err(tenta_execution_artifact::OnnxGraphRefusal::Budget { .. })
                ),
                "{}: category {index}",
                path.display()
            );
        }
    }
}

fn f5(rng: &mut Rng, profile: &ProfileDescriptor, count: u64) {
    let base = std::fs::read(dir().join("a01_conv_relu_maxpool.bin")).expect("a01");
    let (head, _) =
        decode_onnx_graph_head(&base, profile, &OnnxGraphParseLimits::FIXED).expect("a01");
    for _ in 0..count {
        let mut mutated = head.clone();
        mutated.manifest = mutate(rng, &head.manifest);
        check(&mutated.encode(), profile);
    }
}

/// F7 (review H-1): g01 with a random expression DAG on its result — deep chains and shared
/// sub-expressions over `Sym1` — accepted or refused under the time bound of P3.
fn f7(rng: &mut Rng, profile: &ProfileDescriptor, count: u64) {
    let base = std::fs::read(dir().join("g01_symbolic_relu.bin")).expect("g01");
    let (head, _) =
        decode_onnx_graph_head(&base, profile, &OnnxGraphParseLimits::FIXED).expect("g01");
    for _ in 0..count {
        let mut mutated = head.clone();
        let span = if rng.chance(10) { 20_000 } else { 200 };
        let length = 1 + rng.below(span) as u32;
        let mut expressions = vec![OnnxGraphExpression::Symbol(1)];
        expressions.push(OnnxGraphExpression::Add(
            OnnxGraphOperand::Expression(0),
            OnnxGraphOperand::Constant(1),
        ));
        for i in 2..=length {
            let a = rng.below(u64::from(i)) as u32;
            let b = a + rng.below(u64::from(i - a)) as u32;
            expressions.push(match rng.below(3) {
                0 if a != b => OnnxGraphExpression::Max(
                    OnnxGraphOperand::Expression(a),
                    OnnxGraphOperand::Expression(b),
                ),
                1 if a != b => OnnxGraphExpression::Min(
                    OnnxGraphOperand::Expression(a),
                    OnnxGraphOperand::Expression(b),
                ),
                _ => OnnxGraphExpression::Max(
                    OnnxGraphOperand::Expression(0),
                    OnnxGraphOperand::Expression(i - 1),
                ),
            });
        }
        mutated.expressions = expressions;
        mutated.values[1].dimensions[0] = OnnxGraphDimension::Expression(length);
        check(&mutated.encode(), profile);
    }
}

fn run_all(scale: u64) {
    let profile = profile();
    let mut rng = Rng(seed() | 1);
    f1(&mut rng, &profile, 20_000 * scale);
    f2(&mut rng, &profile, 20_000 * scale);
    f3(&mut rng, &profile, 2_000 * scale);
    f4(&profile);
    f5(&mut rng, &profile, 5_000 * scale);
    f7(&mut rng, &profile, 200 * scale);
}

#[test]
fn f1_to_f5_fixed_iterations() {
    run_all(1);
}

/// The long run: `TENTA_FUZZ_ITERATIONS` multiplies every target's count; the seed and the count
/// are recorded in evidence whenever it runs.
#[test]
#[ignore = "long run; set TENTA_FUZZ_ITERATIONS and TENTA_FUZZ_SEED"]
fn long_run() {
    run_all(iterations(10));
}
