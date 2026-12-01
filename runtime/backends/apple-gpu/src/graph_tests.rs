// =============================================================================
// File: graph_tests.rs
// Description: The Metal graph programs against the S3 corpus of the tensor-graph group (ADR-0045): every case head of `crates/reference/tests/fixtures/s3-onnx` the Metal realization table admits runs through `GraphEngine` on its golden inputs and is compared with its golden outputs, element by element.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_tests -- --ignored --nocapture
// =============================================================================

//! **The truth is the CPU reference's goldens.** A case that the table refuses at admission is
//! counted, not run. An output element must be bit-equal, or, for a Sigmoid result (the reference
//! computes it in binary64, a GPU cannot), within four units in the last place; and an expected
//! subnormal may come back as zero (the Apple GPU flushes subnormals, as the AMD one does).

use crate::device::MetalDevice;
use crate::device_tests::DEVICE;
use crate::graph_engine::{GraphEngine, GraphJob};
use std::path::PathBuf;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    OnnxGraphParseLimits, ProfileDescriptor, decode_onnx_graph_head, onnx_graph_body_hash,
};
use tenta_schedule::graph::{GPU_F32_REALIZATIONS, admit, fuse};

pub(crate) fn s3(name: &str) -> Vec<u8> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../crates/reference/tests/fixtures/s3-onnx")
        .join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn profile() -> ProfileDescriptor {
    ProfileDescriptor {
        name: "onnx-graph".into(),
        version: 1,
        body_hash: onnx_graph_body_hash().expect("body"),
        schema_ref: ContentHash::new(
            SchemaId::new("onnx-schema-table", 1).expect("id"),
            tenta_device::plugin::conformance::onnx_graph_schema_table_digest(1)
                .expect("profile 1"),
        ),
    }
}

fn ulps(a: f32, b: f32) -> u64 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    let key = |x: f32| {
        let bits = i64::from(x.to_bits() as i32);
        if bits < 0 {
            i64::from(i32::MIN) - bits
        } else {
            bits
        }
    };
    key(a).abs_diff(key(b))
}

#[test]
#[ignore = "runs the S3 corpus on the Metal device"]
fn the_s3_cases_on_the_metal_programs() {
    let goldens = String::from_utf8(s3("s3-goldens.txt")).expect("utf8");
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let device = MetalDevice::open_default().expect("a Metal device");
    let engine = GraphEngine::new(&device, 0).expect("the programs compile");
    let (mut ran, mut refused, mut identical, mut near, mut wrong) = (0, 0, 0, 0, Vec::new());
    for line in goldens.lines().filter(|l| l.starts_with("case ")) {
        let name = line.split_whitespace().nth(1).expect("a name");
        let head_bytes = s3(&format!("cases/{name}.head"));
        let (head, _) =
            decode_onnx_graph_head(&head_bytes, &profile(), &OnnxGraphParseLimits::FIXED)
                .expect("head");
        let Ok(program) = admit(1, &head, &GPU_F32_REALIZATIONS, 1) else {
            refused += 1;
            continue;
        };
        let fused = fuse(&program, false).expect("an unfused plan");
        let weights: Vec<Vec<u8>> = (0..head.weight_count)
            .map(|k| s3(&format!("cases/{name}.w{k}")))
            .collect();
        let mut span = Vec::new();
        let mut offsets = Vec::new();
        for weight in &weights {
            offsets.push(span.len() as u64);
            span.extend_from_slice(weight);
            span.resize(span.len().next_multiple_of(16), 0);
        }
        let mut weight_buffer = device.allocate(span.len().max(16)).expect("weights");
        weight_buffer.as_bytes_mut()[..span.len()].copy_from_slice(&span);
        let mut arena = device
            .allocate((fused.arena.arena_bytes_per_seat as usize).max(16))
            .expect("arena");
        let inputs: Vec<Vec<u8>> = (0..head.input_count)
            .map(|k| s3(&format!("cases/{name}.in{k}")))
            .collect();
        let shapes: Vec<Vec<u64>> = head
            .inputs
            .iter()
            .map(|row| row.max[..row.rank as usize].to_vec())
            .collect();
        let shape_refs: Vec<&[u64]> = shapes.iter().map(Vec::as_slice).collect();
        let symbols = program.bind(&shape_refs).expect("symbols");
        let mut outputs: Vec<Vec<u8>> = program
            .outputs
            .iter()
            .map(|value| vec![0_u8; program.bytes_with(*value, &symbols).expect("bytes") as usize])
            .collect();
        let job = GraphJob {
            program: &program,
            fused: &fused,
            elided: &[],
            groups: &[],
            pads: &[],
            symbols: &symbols,
            weight_offsets: &offsets,
            bytes: &[],
        };
        let input_refs: Vec<&[u8]> = inputs.iter().map(Vec::as_slice).collect();
        // what a load makes at its seal: the tap weights and one seat's buffers
        let filters =
            crate::graph_host::tap_filters(&program, &fused, &offsets).expect("the filters");
        let packed = |lengths: &mut dyn Iterator<Item = usize>| -> usize {
            lengths
                .map(|bytes| bytes.next_multiple_of(16))
                .sum::<usize>()
                .max(16)
        };
        let mut kept = crate::graph_engine::KeptRun::at_load(
            &filters,
            device
                .allocate(crate::graph_engine::tap_filter_bytes(&filters).max(16))
                .expect("the tap weights"),
            &weight_buffer,
            vec![
                device
                    .allocate(packed(&mut inputs.iter().map(Vec::len)))
                    .expect("inputs"),
            ],
            vec![
                device
                    .allocate(packed(&mut outputs.iter().map(Vec::len)))
                    .expect("outputs"),
            ],
            vec![
                device.allocate(16).expect("a stand-in"),
                device.allocate(16).expect("a stand-in"),
            ],
        )
        .expect("what the load keeps");
        let mut output_refs: Vec<&mut [u8]> = outputs.iter_mut().map(Vec::as_mut_slice).collect();
        engine
            .run(
                &device,
                &job,
                crate::graph_engine::RunMemory {
                    kept: &mut kept,
                    arenas: &mut [&mut arena],
                    weights: &mut weight_buffer,
                    first: 0,
                    in_flight: None,
                },
                &[&input_refs],
                &mut [&mut output_refs],
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        ran += 1;
        let sigmoid = program
            .nodes
            .iter()
            .any(|node| matches!(node.op, tenta_schedule::graph::GraphOp::Sigmoid));
        let mut case_ok = true;
        for (port, got) in outputs.iter().enumerate() {
            let want = s3(&format!("cases/{name}.out{port}"));
            assert_eq!(got.len(), want.len(), "{name} out{port} length");
            for (g, w) in got.as_chunks::<4>().0.iter().zip(want.as_chunks::<4>().0) {
                let (g, w) = (f32::from_le_bytes(*g), f32::from_le_bytes(*w));
                if g.to_bits() == w.to_bits() {
                    identical += 1;
                } else if (sigmoid && ulps(g, w) <= 4) || (g == 0.0 && w.is_subnormal()) {
                    near += 1;
                } else {
                    if case_ok {
                        eprintln!(
                            "{name} out{port}: got {g:e} ({:08x}) want {w:e} ({:08x})",
                            g.to_bits(),
                            w.to_bits()
                        );
                    }
                    case_ok = false;
                }
            }
        }
        if !case_ok {
            wrong.push(name.to_owned());
        }
    }
    eprintln!(
        "s3 cases on Metal: ran {ran}, refused at admission {refused}, identical elements {identical}, \
         within 4 ulp or flushed {near}, cases that differ {wrong:?}"
    );
    assert!(wrong.is_empty(), "{wrong:?}");
    assert_eq!((ran, refused), (41, 11));
}
