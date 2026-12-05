// =============================================================================
// File: graph_device_tests.rs
// Description: The S3 corpus through `GraphSession` on the Metal plugin, in this process: group 13's graph words and group 21 end to end (the host's admission, the verified weight writes, the seal, `run_graph`), against the oracle's goldens.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu graph_device -- --ignored --nocapture
// =============================================================================

//! One GPU process at a time: the device lock and the plugin lock are taken for the whole test.
//! A case the host's registry or the realization table refuses at load is counted, not run; a case
//! that runs must equal its golden bit for bit, a Sigmoid result within four ulp, and an expected
//! subnormal may come back as zero (the Apple GPU flushes subnormals).

use crate::device_tests::DEVICE;
use crate::executor;
use crate::graph_tests::s3;
use crate::hosting;
use std::num::NonZeroUsize;
use std::sync::Arc;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::repr::SecurityEnvelope;
use tenta_device::plugin::session::{
    EventRetentionPolicy, TrustedExecutionHost, TrustedSessionTransport,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_device::plugin::{
    OriginalSourceParent, OriginalSourceParentConstruction, StartupConstruction,
};
use tenta_execution_artifact::{OnnxGraphParseLimits, decode_onnx_graph_head};
use tenta_serving::graph::{GraphSession, HostTensor};
use tenta_serving::graph_charges::{GraphAccountLimits, GraphCharges};

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};
const REALIZATION: &str = "apple-gpu";
const UNREACHED_LIMIT: u64 = 1 << 40;

pub(crate) fn floats(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

pub(crate) fn ulps(a: f32, b: f32) -> u64 {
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

/// Opens the Metal plugin behind the typed host, one session over its device, and hands both to
/// `body`; the device, the row and the backend are closed after it.
pub(crate) fn with_session(
    body: impl FnOnce(
        &mut GraphSession<'_>,
        &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
        &Arc<GraphCharges>,
    ),
) {
    with_target(Target::Metal, body);
}

/// The plugin a session is opened on.
#[derive(Clone, Copy)]
pub(crate) enum Target {
    Metal,
    /// The CPU plugin, the oracle for the operations the reference crate does not implement.
    Cpu,
}

pub(crate) fn with_cpu_session(
    body: impl FnOnce(
        &mut GraphSession<'_>,
        &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
        &Arc<GraphCharges>,
    ),
) {
    with_target(Target::Cpu, body);
}

fn with_target(
    target: Target,
    body: impl FnOnce(
        &mut GraphSession<'_>,
        &tenta_device::plugin::CurrentSourceOperation<'_, ()>,
        &Arc<GraphCharges>,
    ),
) {
    let _plugin = executor::plugin_lock();
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let (adapter, physical, security, realization): (
        Box<dyn TrustedSessionTransport>,
        u64,
        SecurityEnvelope,
        &str,
    ) = match target {
        Target::Metal => (
            Box::new(hosting::in_process_adapter(1).expect("the Apple plugin hosts")),
            hosting::default_physical_device().expect("a Metal device"),
            SECURITY,
            REALIZATION,
        ),
        Target::Cpu => {
            tenta_backend_cpu::host::reset();
            let world = tenta_backend_cpu::CpuWorld::fixed();
            (
                Box::new(
                    tenta_backend_cpu::hosting::in_process_adapter(1)
                        .expect("the CPU plugin hosts"),
                ),
                world.physical_device,
                world.security,
                "cpu",
            )
        }
    };
    let generation = adapter.generation();
    let owner = TrustedExecutionHost::from_owned(
        adapter,
        generation,
        EventRetentionPolicy::new(NonZeroUsize::new(4096).expect("nonzero")),
    )
    .expect("the session");
    let execution = owner.execution();
    let port = owner.model_port();
    let mut startup = StartupConstruction::holding();
    startup.acquire_process_entry_channel();
    let parent: OriginalSourceParent<()> =
        OriginalSourceParentConstruction::holding(startup, vec![()])
            .complete_unenforced(&port)
            .unwrap_or_else(|cause| panic!("the parent: {:?}", cause.cause()));
    let backend = execution
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation: u32::try_from(generation).expect("a small generation"),
            security,
        })
        .expect("created");
    let device = execution
        .open_device(&backend, physical, security)
        .expect("opened");
    parent.install_device(&port, &device).expect("installed");
    parent.publish(&port, &[&device]).expect("published");
    parent
        .admit_row(0, &port, &device, security)
        .expect("the device row");
    let loan = parent.issue(0).expect("the source loan");
    let source = loan.current().expect("the operation");
    let charges = Arc::new(GraphCharges::of_limits(GraphAccountLimits {
        host: UNREACHED_LIMIT,
        device: Some(UNREACHED_LIMIT),
    }));
    {
        let mut session = GraphSession::open(
            &execution,
            &port,
            &device,
            security,
            realization,
            Arc::clone(&charges),
        )
        .expect("a graph session");
        body(&mut session, &source, &charges);
    }
    assert_eq!(charges.charged(), 0, "every charge came back");
    assert!(loan.settle().is_ok());
    parent.retire_row(0).expect("the row retires");
    execution.close_device(&device).expect("the device closes");
    execution.destroy(&backend).expect("destroyed");
    owner.shutdown().expect("the session closes");
}

#[test]
#[ignore = "runs the S3 corpus on the Metal device through the plugin words"]
fn the_s3_cases_through_the_plugin_words() {
    with_session(|session, source, _charges| {
        let goldens = String::from_utf8(s3("s3-goldens.txt")).expect("utf8");
        let (mut ran, mut refused, mut identical, mut near) = (0, 0, 0, 0);
        let mut wrong = Vec::new();
        for name in goldens
            .lines()
            .filter(|l| l.starts_with("case "))
            .map(|l| l.split_whitespace().nth(1).expect("a name"))
        {
            let head_bytes = s3(&format!("cases/{name}.head"));
            let profile = crate::graph_host::profile_of(1).expect("profile").0;
            let (head, _) =
                decode_onnx_graph_head(&head_bytes, &profile, &OnnxGraphParseLimits::FIXED)
                    .expect("head");
            let weights: Vec<Vec<u8>> = (0..head.weight_count)
                .map(|k| s3(&format!("cases/{name}.w{k}")))
                .collect();
            let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
            let graph = match session.load_head(source, &head_bytes, &refs, 1, 1) {
                Ok(graph) => graph,
                Err(failure) => {
                    eprintln!("{name}: refused at load: {:?}", failure.cause);
                    refused += 1;
                    continue;
                }
            };
            let inputs: Vec<HostTensor> = head
                .inputs
                .iter()
                .enumerate()
                .map(|(k, row)| HostTensor {
                    dtype: row.dtype,
                    dims: row.max[..row.rank as usize].to_vec(),
                    bytes: s3(&format!("cases/{name}.in{k}")),
                })
                .collect();
            let views: Vec<_> = inputs
                .iter()
                .enumerate()
                .map(|(k, t)| t.view(u32::try_from(k).expect("port")))
                .collect();
            let got = session
                .run(source, &graph, 0, &views)
                .unwrap_or_else(|r| panic!("{name}: {r:?}"))
                .outputs;
            ran += 1;
            let sigmoid = name.starts_with("sigmoid");
            let mut ok = true;
            for (k, output) in got.iter().enumerate() {
                let want = floats(&s3(&format!("cases/{name}.out{k}")));
                let have = floats(&output.bytes);
                assert_eq!(have.len(), want.len(), "{name} out{k}");
                for (g, w) in have.iter().zip(&want) {
                    if g.to_bits() == w.to_bits() {
                        identical += 1;
                    } else if (sigmoid && ulps(*g, *w) <= 4) || (*g == 0.0 && w.is_subnormal()) {
                        near += 1;
                    } else {
                        ok = false;
                    }
                }
            }
            if !ok {
                wrong.push(name.to_owned());
            }
            session
                .release(source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        eprintln!(
            "s3 through the plugin on Metal: ran {ran}, refused at load {refused}, identical {identical}, \
         within 4 ulp or flushed {near}, cases that differ {wrong:?}"
        );
        assert!(wrong.is_empty(), "{wrong:?}");
        assert_eq!((ran, refused), (41, 11));
    });
}

/// The entries of a `TFS3PACK` file: label, head, weights.
fn unpack(bytes: &[u8]) -> Vec<(String, Vec<u8>, Vec<Vec<u8>>)> {
    let mut at = 0_usize;
    let mut take = |n: usize| {
        let slice = bytes[at..at + n].to_vec();
        at += n;
        slice
    };
    assert_eq!(take(8), b"TFS3PACK");
    let count = u32::from_le_bytes(take(4).try_into().expect("u32"));
    (0..count)
        .map(|_| {
            let n = u16::from_le_bytes(take(2).try_into().expect("u16")) as usize;
            let label = String::from_utf8(take(n)).expect("label");
            let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
            let head = take(n);
            let weights = u32::from_le_bytes(take(4).try_into().expect("u32"));
            let weights = (0..weights)
                .map(|_| {
                    let n = u64::from_le_bytes(take(8).try_into().expect("u64")) as usize;
                    take(n)
                })
                .collect();
            (label, head, weights)
        })
        .collect()
}

/// SplitMix64 pixels in 0..256, the S3 corpus's generator shape (any fixed input judges the same).
fn pixels(seed: u64, count: usize) -> Vec<u8> {
    let mut state = seed;
    (0..count)
        .flat_map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            ((z >> 11) as f32 / (1_u64 << 53) as f32 * 255.0).to_le_bytes()
        })
        .collect()
}

/// YuNet at 640x640 through the plugin words against the CPU reference: every element bit-equal,
/// a Sigmoid result within four ulp, a subnormal flushed.
#[test]
#[ignore = "runs YuNet on the Metal device through the plugin words"]
fn yunet_through_the_plugin_words() {
    let entries = unpack(&s3("graphs/yunet-weights.pack"));
    let [(_, _, weights)] = entries.as_slice() else {
        panic!("one YuNet weights entry");
    };
    let head_bytes = s3("heads/yunet.bin");
    let profile = crate::graph_host::profile_of(1).expect("profile").0;
    let (head, _) =
        decode_onnx_graph_head(&head_bytes, &profile, &OnnxGraphParseLimits::FIXED).expect("head");
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let input = HostTensor {
        dtype: tenta_reference::onnx::DTYPE_F32,
        dims: vec![1, 3, 640, 640],
        bytes: pixels(1001, 3 * 640 * 640),
    };
    let want = tenta_reference::onnx::run_onnx_graph(
        &head,
        &refs,
        &[tenta_reference::onnx::ReferenceTensor {
            dtype: input.dtype,
            dims: input.dims.clone(),
            bytes: input.bytes.clone(),
        }],
    )
    .expect("the reference runs YuNet");
    with_session(|session, source, _charges| {
        let graph = session
            .load_head(source, &head_bytes, &refs, 1, 1)
            .unwrap_or_else(|f| panic!("{:?}", f.cause));
        let started = std::time::Instant::now();
        let got = session
            .run(source, &graph, 0, &[input.view(0)])
            .unwrap_or_else(|r| panic!("{r:?}"))
            .outputs;
        let wall = started.elapsed();
        let (mut identical, mut near, mut worst) = (0_u64, 0_u64, 0_u64);
        let mut bad = 0_u64;
        let mut worst_scaled = 0.0_f32;
        for (output, reference) in got.iter().zip(&want) {
            let (have, expected) = (floats(&output.bytes), floats(&reference.bytes));
            assert_eq!(have.len(), expected.len());
            // The pointwise convolutions run on the matrix units, in another order of the sum (Conv
            // is held to its dot bound, not to the bit), so an element is within 4 ulp, or within
            // 1e-5 of the output's largest value.
            let scale = expected.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            for (g, w) in have.iter().zip(&expected) {
                if g.to_bits() == w.to_bits() {
                    identical += 1;
                } else if (*g == 0.0 && w.is_subnormal()) || ulps(*g, *w) <= 4 {
                    near += 1;
                    worst = worst.max(ulps(*g, *w));
                } else if (g - w).abs() <= 1e-5 * scale {
                    near += 1;
                    worst_scaled = worst_scaled.max((g - w).abs() / scale);
                } else {
                    bad += 1;
                }
            }
        }
        eprintln!(
            "yunet on Metal through the plugin: {} outputs, identical {identical}, within 4 ulp or flushed {near} \
             (worst {worst} ulp, worst scaled {worst_scaled:e}), beyond {bad}; first run {wall:?}",
            got.len()
        );
        assert_eq!(bad, 0);
        let again = session
            .run(source, &graph, 0, &[input.view(0)])
            .unwrap_or_else(|r| panic!("{r:?}"))
            .outputs;
        assert!(
            again.iter().zip(&got).all(|(a, b)| a.bytes == b.bytes),
            "a second run gives the same bits"
        );
        session
            .release(source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
    });
}

/// **A load's kept dispatch list and kept buffers answer what a fresh load answers.** A load keeps
/// its last dispatch lists and its run's transient buffers between requests
/// (`graph_engine::KeptRun`): a second request must read nothing the first left. YuNet runs one
/// input, then another, then the first again on one load, and the second input alone on a fresh
/// load: the first input's two answers are one, and the second's is the fresh load's, bit for bit.
#[test]
#[ignore = "runs YuNet on the Metal device through the plugin words"]
fn a_kept_dispatch_list_answers_a_fresh_loads_bytes() {
    let entries = unpack(&s3("graphs/yunet-weights.pack"));
    let [(_, _, weights)] = entries.as_slice() else {
        panic!("one YuNet weights entry");
    };
    let head_bytes = s3("heads/yunet.bin");
    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
    let input = |seed: u64| HostTensor {
        dtype: tenta_reference::onnx::DTYPE_F32,
        dims: vec![1, 3, 640, 640],
        bytes: pixels(seed, 3 * 640 * 640),
    };
    let (one, other) = (input(1001), input(2002));
    with_session(|session, source, _charges| {
        macro_rules! run_of {
            ($session:expr, $source:expr, $graph:expr, $tensor:expr) => {
                $session
                    .run($source, $graph, 0, &[$tensor.view(0)])
                    .unwrap_or_else(|r| panic!("{r:?}"))
                    .outputs
                    .into_iter()
                    .map(|output| output.bytes)
                    .collect::<Vec<Vec<u8>>>()
            };
        }
        let kept = session
            .load_head(source, &head_bytes, &refs, 1, 1)
            .unwrap_or_else(|f| panic!("{:?}", f.cause));
        let first = run_of!(session, source, &kept, &one);
        let second = run_of!(session, source, &kept, &other);
        let third = run_of!(session, source, &kept, &one);
        assert!(first != second, "the two inputs answer differently");
        assert!(
            first == third,
            "an input's answer does not depend on the request before it"
        );
        session
            .release(source, kept)
            .map_err(|(_, r)| r)
            .expect("released");
        let fresh = session
            .load_head(source, &head_bytes, &refs, 1, 1)
            .unwrap_or_else(|f| panic!("{:?}", f.cause));
        let alone = run_of!(session, source, &fresh, &other);
        assert!(
            second == alone,
            "a kept list and kept buffers answer a fresh load's bytes"
        );
        session
            .release(source, fresh)
            .map_err(|(_, r)| r)
            .expect("released");
    });
}

/// **Every request of a call answers the bytes it answers alone.** A load of four seats runs a
/// call's requests at once, request `i` in seat `i`'s arena (`run_graph`'s overlap rule): YuNet,
/// YOLOX-tiny and the PP-OCR detector (its batch, height and width are symbols, bound at the
/// load) each answer four different inputs alone, then in calls of two, three and four, and every
/// answer of a call is its request's own, bit for bit. Each such call is counted as overlapped,
/// and each load's promise is used up by its seal: it priced the seats and the tap weights exactly.
#[test]
#[ignore = "runs YuNet, YOLOX-tiny and the PP-OCR detector on the Metal device through the plugin words"]
fn every_request_of_a_call_answers_the_bytes_it_answers_alone() {
    const SEATS: u32 = 4;
    let tensor = |seed: u64, dims: [u64; 4]| HostTensor {
        dtype: tenta_reference::onnx::DTYPE_F32,
        bytes: pixels(seed, dims.iter().product::<u64>() as usize),
        dims: dims.to_vec(),
    };
    let entries = unpack(&s3("graphs/yunet-weights.pack"));
    let [(_, _, yunet_weights)] = entries.as_slice() else {
        panic!("one YuNet weights entry");
    };
    let yunet_head = s3("heads/yunet.bin");
    let yunet_refs: Vec<&[u8]> = yunet_weights.iter().map(Vec::as_slice).collect();
    let file = |relative: &str| std::fs::read(tenta_test_models::cached(relative)).ok();
    let yolox = file("yolox/yolox_tiny.onnx");
    let detector = file("ppocr-v5-detection/ppocrv5_det.onnx");
    if yolox.is_none() || detector.is_none() {
        eprintln!("SKIPPED in part: YOLOX-tiny or the PP-OCR detector is not cached");
    }
    with_session(|session, source, _charges| {
        // The answers of a call, a request each, as bytes a port.
        macro_rules! call_of {
            ($name:expr, $graph:expr, $call:expr) => {
                session
                    .run_many_on(source, $graph, 0, $call)
                    .unwrap_or_else(|r| panic!("{}: {r:?}", $name))
                    .into_iter()
                    .map(|run| {
                        run.outputs
                            .into_iter()
                            .map(|o| o.bytes)
                            .collect::<Vec<Vec<u8>>>()
                    })
                    .collect::<Vec<_>>()
            };
        }
        macro_rules! check {
            ($name:expr, $graph:expr, $dims:expr) => {{
                let name: &str = $name;
                // The load's promise priced what its seal made (the span, four seats' arenas and
                // buffers, the tap weights) to the byte.
                assert_eq!(
                    crate::executor::graph_words::seal_promise_left(),
                    0,
                    "{name}: the load's promise closes at its seal"
                );
                let inputs: Vec<HostTensor> = (0..u64::from(SEATS))
                    .map(|k| tensor(7000 + 13 * k, $dims))
                    .collect();
                let alone: Vec<Vec<Vec<u8>>> = inputs
                    .iter()
                    .map(|input| call_of!(name, $graph, &[(&[input.view(0)], None)]).remove(0))
                    .collect();
                for a in 0..alone.len() {
                    for b in a + 1..alone.len() {
                        assert!(
                            alone[a] != alone[b],
                            "{name}: inputs {a} and {b} answer differently"
                        );
                    }
                }
                for width in 2..=SEATS as usize {
                    let before = crate::executor::graph_words::overlapped_calls();
                    let views: Vec<_> = inputs[..width]
                        .iter()
                        .map(|input| [input.view(0)])
                        .collect();
                    let call: Vec<_> = views.iter().map(|view| (view.as_slice(), None)).collect();
                    let together = call_of!(name, $graph, &call);
                    assert_eq!(
                        crate::executor::graph_words::overlapped_calls(),
                        before + 1,
                        "{name}: a call of {width} equal requests runs at once on the seats"
                    );
                    for (k, answer) in together.iter().enumerate() {
                        assert!(
                            *answer == alone[k],
                            "{name}: request {k} of a call of {width} differs from the request alone"
                        );
                    }
                }
                // The inputs in the other order: every seat's arena and kept buffers last held
                // another request's bytes, and none of them shows.
                let views: Vec<_> = inputs.iter().rev().map(|input| [input.view(0)]).collect();
                let call: Vec<_> = views.iter().map(|view| (view.as_slice(), None)).collect();
                let reversed = call_of!(name, $graph, &call);
                for (k, answer) in reversed.iter().enumerate() {
                    assert!(
                        *answer == alone[alone.len() - 1 - k],
                        "{name}: request {k} of the reversed call differs from the request alone"
                    );
                }
                // And a request alone after the wide calls answers what it answered before them.
                for k in [3, 0] {
                    let after = call_of!(name, $graph, &[(&[inputs[k].view(0)], None)]).remove(0);
                    assert!(
                        after == alone[k],
                        "{name}: request {k} alone after the calls differs"
                    );
                }
                alone
            }};
        }
        let graph = session
            .load_head(source, &yunet_head, &yunet_refs, SEATS, SEATS)
            .unwrap_or_else(|f| panic!("{:?}", f.cause));
        check!("yunet", &graph, [1, 3, 640, 640]);
        session
            .release(source, graph)
            .map_err(|(_, r)| r)
            .expect("released");
        if let Some(bytes) = &yolox {
            let graph = session
                .load_onnx(source, bytes, Vec::new(), SEATS, SEATS)
                .unwrap_or_else(|f| panic!("{:?}", f.cause));
            check!("yolox-tiny", &graph, [1, 3, 416, 416]);
            session
                .release(source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
        if let Some(bytes) = &detector {
            let bindings = [
                ("DynamicDimension.0", 1_u64),
                ("DynamicDimension.1", 960),
                ("DynamicDimension.2", 960),
            ]
            .map(|(name, extent)| (name.to_owned(), extent))
            .to_vec();
            let graph = session
                .load_onnx(source, bytes, bindings, SEATS, SEATS)
                .unwrap_or_else(|f| panic!("{:?}", f.cause));
            check!("the detector at 960", &graph, [1, 3, 960, 960]);
            session
                .release(source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
        }
    });
}

/// A graph of the placed-copies control: its name, its document, its input's extents and the
/// dispatches its placement takes out.
type PlacedCase = (&'static str, Vec<u8>, [u64; 4], usize);

/// A split block written by hand: a computed value cut in two halves, one of them computed on twice,
/// the four joined, the join computed on, and two of the joined values read again afterwards into
/// the output's own Concat (a port's parts stay copies). Placed, the two halves are the bytes of
/// the value they cut and all four operands are written where the join lies: six dispatches go.
fn split_block_document() -> Vec<u8> {
    use crate::graph_ops_tests::{int_attribute, int64s, model, node, value_info};
    model(
        &[
            node("Relu", &["x"], &["x0"], &[]),
            node(
                "Split",
                &["x0", "sizes"],
                &["a", "b"],
                &[int_attribute("axis", 1)],
            ),
            node("Relu", &["b"], &["c"], &[]),
            node("Sigmoid", &["c"], &["d"], &[]),
            node(
                "Concat",
                &["a", "b", "c", "d"],
                &["j"],
                &[int_attribute("axis", 1)],
            ),
            node("Relu", &["j"], &["k"], &[]),
            node("Add", &["c", "d"], &["e"], &[]),
            node("Concat", &["k", "e"], &["y"], &[int_attribute("axis", 1)]),
        ],
        &[int64s("sizes", &[16, 16])],
        &[value_info("x", &[1, 32, 8, 8])],
        &value_info("y", &[1, 80, 8, 8]),
        13,
    )
}

/// **The placed copies answer the copy dispatches' bytes** (the ADR-0045 amendment of 2026-11-30,
/// `plan_graph_list` over the shared `place_copies`). A written split block and the five
/// detectors are each loaded with every Slice and Concat part a copy dispatch, then with the
/// contiguous ones placed, and answer two inputs each: every output byte is equal. The placed
/// load of the split block and of each YOLO graph runs fewer dispatches, and its promise closes at
/// its seal as the other's does.
///
/// **Mutation.** `plan_graph_list` keeps the arena plan it had (the dispatches go, the values
/// stay where they lay): the split block's and every YOLO's outputs differ.
#[test]
#[ignore = "runs a written graph and the five detectors on the Metal device through the plugin words"]
fn the_placed_copies_answer_the_copy_dispatches_bytes() {
    struct Placing;
    impl Drop for Placing {
        fn drop(&mut self) {
            crate::executor::graph_words::place_copies_at_loads(true);
        }
    }
    let file = |relative: &str| std::fs::read(tenta_test_models::cached(relative)).ok();
    // (name, the document, the input's extents, the dispatches its placement takes out)
    let mut graphs: Vec<PlacedCase> =
        vec![("the split block", split_block_document(), [1, 32, 8, 8], 6)];
    for (name, relative, dims, placed) in [
        (
            "yunet",
            "yunet/face_detection_yunet_2023mar.onnx",
            [1, 3, 640, 640],
            0,
        ),
        ("scrfd", "scrfd/det_500m.onnx", [1, 3, 640, 640], 0),
        ("yolox-tiny", "yolox/yolox_tiny.onnx", [1, 3, 416, 416], 36),
        (
            "yolov8n-pose",
            "yolov8n-pose/onnx/model.onnx",
            [1, 3, 640, 640],
            66,
        ),
        (
            "yolo11n-face",
            "yolo11n-face/model.onnx",
            [1, 3, 640, 640],
            73,
        ),
    ] {
        match file(relative) {
            Some(bytes) => graphs.push((name, bytes, dims, placed)),
            None => eprintln!("SKIPPED in part: {name} is not cached"),
        }
    }
    with_session(|session, source, _charges| {
        let _restore = Placing;
        for (name, document, dims, want) in &graphs {
            let inputs: Vec<HostTensor> = [9100_u64, 9113]
                .iter()
                .map(|seed| HostTensor {
                    dtype: tenta_reference::onnx::DTYPE_F32,
                    bytes: pixels(*seed, dims.iter().product::<u64>() as usize),
                    dims: dims.to_vec(),
                })
                .collect();
            let mut answers = Vec::new();
            let mut taken = [0_usize; 2];
            for (k, placing) in [false, true].into_iter().enumerate() {
                crate::executor::graph_words::place_copies_at_loads(placing);
                let graph = session
                    .load_onnx(source, document, Vec::new(), 1, 1)
                    .unwrap_or_else(|f| panic!("{name}: {:?}", f.cause));
                taken[k] = crate::executor::graph_words::last_load_placed();
                assert_eq!(
                    crate::executor::graph_words::seal_promise_left(),
                    0,
                    "{name}: the load's promise closes at its seal (placing {placing})"
                );
                let bytes: Vec<Vec<Vec<u8>>> = inputs
                    .iter()
                    .map(|input| {
                        session
                            .run_many_on(source, &graph, 0, &[(&[input.view(0)], None)])
                            .unwrap_or_else(|r| panic!("{name}: {r:?}"))
                            .remove(0)
                            .outputs
                            .into_iter()
                            .map(|o| o.bytes)
                            .collect()
                    })
                    .collect();
                session
                    .release(source, graph)
                    .map_err(|(_, r)| r)
                    .expect("released");
                answers.push(bytes);
            }
            assert_eq!(
                taken[0], 0,
                "{name}: the unplaced load takes no dispatch out"
            );
            assert_eq!(taken[1], *want, "{name}: dispatches placed");
            assert!(
                answers[0][0] != answers[0][1],
                "{name}: the two inputs answer differently"
            );
            assert!(
                answers[0] == answers[1],
                "{name}: the placed load's bytes differ from the copy dispatches'"
            );
            eprintln!("{name}: {} dispatches placed, bytes equal", taken[1]);
        }
    });
}

/// **A grouped list answers the bytes of the list run dispatch by dispatch** (the ADR-0045
/// amendment of 2026-11-30, grouped steps: `graph_host::plan_graph_list` over the shared
/// `group_steps`). Each of the seven served graphs is loaded with every dispatch on its own, then
/// grouped, and answers two inputs each: every output byte is equal. The grouped load runs fewer
/// dispatches, its seat's arena is no larger, and its promise closes at its seal. The recognizer
/// is loaded at two bindings of its width. A load through this file's document road binds every
/// symbol to one extent, so a group judged over a range of a symbol is not run here: the served
/// answers hold that (one load of each OCR graph answers images of many shapes).
///
/// **Mutation.** `chain::group_step` writes a held operand as a memory read: every graph with a
/// SiLU or a hard swish answers other bytes (or the request is refused).
#[test]
#[ignore = "runs the seven served graphs on the Metal device through the plugin words"]
fn the_grouped_list_answers_the_ungrouped_lists_bytes() {
    struct Grouping;
    impl Drop for Grouping {
        fn drop(&mut self) {
            crate::executor::graph_words::group_steps_at_loads(true);
        }
    }
    const DETECTION: &str = "ppocr-v5-detection/ppocrv5_det.onnx";
    const RECOGNITION: &str = "ppocr-v5-recognition/ppocrv5_rec.onnx";
    let mut graphs = Vec::new();
    for (name, relative, dims) in [
        (
            "yunet",
            "yunet/face_detection_yunet_2023mar.onnx",
            vec![1_u64, 3, 640, 640],
        ),
        ("scrfd", "scrfd/det_500m.onnx", vec![1, 3, 640, 640]),
        ("yolox-tiny", "yolox/yolox_tiny.onnx", vec![1, 3, 416, 416]),
        (
            "yolov8n-pose",
            "yolov8n-pose/onnx/model.onnx",
            vec![1, 3, 640, 640],
        ),
        (
            "yolo11n-face",
            "yolo11n-face/model.onnx",
            vec![1, 3, 640, 640],
        ),
        ("ppocr-v5-detection at 960", DETECTION, vec![1, 3, 960, 960]),
        (
            "ppocr-v5-recognition at 320",
            RECOGNITION,
            vec![1, 3, 48, 320],
        ),
        (
            "ppocr-v5-recognition at 1280",
            RECOGNITION,
            vec![1, 3, 48, 1280],
        ),
    ] {
        // the symbols of an OCR graph, bound at the load to the input's extents
        let bindings: Vec<(String, u64)> = match relative {
            DETECTION => vec![(0, dims[0]), (1, dims[2]), (2, dims[3])],
            RECOGNITION => vec![(0, dims[0]), (1, dims[3])],
            _ => Vec::new(),
        }
        .into_iter()
        .map(|(symbol, extent)| (format!("DynamicDimension.{symbol}"), extent))
        .collect();
        match std::fs::read(tenta_test_models::cached(relative)) {
            Ok(bytes) => graphs.push((name, bytes, bindings, dims)),
            Err(_) => eprintln!("SKIPPED in part: {name} is not cached"),
        }
    }
    with_session(|session, source, _charges| {
        let _restore = Grouping;
        for (name, document, bindings, dims) in &graphs {
            let inputs: Vec<HostTensor> = [9200_u64, 9213]
                .iter()
                .map(|seed| HostTensor {
                    dtype: tenta_reference::onnx::DTYPE_F32,
                    bytes: pixels(*seed, dims.iter().product::<u64>() as usize),
                    dims: dims.clone(),
                })
                .collect();
            let mut answers = Vec::new();
            let mut plans = [(0_usize, 0_u64); 2];
            let mut dispatches = [0_usize; 2];
            let mut own = [0_usize; 2];
            for (k, grouping) in [false, true].into_iter().enumerate() {
                crate::executor::graph_words::group_steps_at_loads(grouping);
                let graph = session
                    .load_onnx(source, document, bindings.clone(), 1, 1)
                    .unwrap_or_else(|f| panic!("{name}: {:?}", f.cause));
                plans[k] = crate::executor::graph_words::last_load_grouped();
                assert_ne!(
                    crate::executor::graph_words::PREPARED_CHAINS
                        .load(std::sync::atomic::Ordering::Relaxed),
                    usize::MAX,
                    "{name}: the seal's plan was refused"
                );
                assert_eq!(
                    crate::executor::graph_words::seal_promise_left(),
                    0,
                    "{name}: the load's promise closes at its seal (grouping {grouping})"
                );
                let bytes: Vec<Vec<Vec<u8>>> = inputs
                    .iter()
                    .map(|input| {
                        session
                            .run_many_on(source, &graph, 0, &[(&[input.view(0)], None)])
                            .unwrap_or_else(|r| panic!("{name}: {r:?}"))
                            .remove(0)
                            .outputs
                            .into_iter()
                            .map(|o| o.bytes)
                            .collect()
                    })
                    .collect();
                dispatches[k] = crate::graph_engine::LAST_LIST_DISPATCHES
                    .load(std::sync::atomic::Ordering::Relaxed);
                own[k] = crate::graph_engine::LAST_LIST_OWN_PIPELINES
                    .load(std::sync::atomic::Ordering::Relaxed);
                session
                    .release(source, graph)
                    .map_err(|(_, r)| r)
                    .expect("released");
                answers.push(bytes);
            }
            assert_eq!(plans[0].0, 0, "{name}: the ungrouped load has no group");
            // the grouped list's epilogues of at most four operations run on the pipelines the
            // seal built for their chains, and their bytes are the ungrouped list's below
            assert_eq!(own[0], 0, "{name}: an ungrouped list has no chain");
            assert!(
                own[1] > 0,
                "{name}: no chain runs on a pipeline built for it"
            );
            assert!(plans[1].0 > 0, "{name}: no group was made");
            assert!(
                dispatches[1] < dispatches[0],
                "{name}: the grouped list runs no fewer dispatches ({} against {})",
                dispatches[1],
                dispatches[0]
            );
            assert!(
                plans[1].1 <= plans[0].1,
                "{name}: the grouped plan's arena grew ({} > {})",
                plans[1].1,
                plans[0].1
            );
            assert!(
                answers[0][0] != answers[0][1],
                "{name}: the two inputs answer differently"
            );
            assert!(
                answers[0] == answers[1],
                "{name}: the grouped list's bytes differ from the ungrouped list's"
            );
            eprintln!(
                "{name}: {} groups, {} -> {} dispatches ({} on their chains' own pipelines), arena {} -> {} bytes a seat, bytes equal",
                plans[1].0, dispatches[0], dispatches[1], own[1], plans[0].1, plans[1].1
            );
        }
    });
}

/// **A graph served from its file grouped answers the bytes of its list run dispatch by dispatch**: Supertonic-3's four
/// graphs, with groups across a stream's axes of one (the ADR-0045 amendment of 2026-12-01, a group across axes of one: the
/// estimator's erf GELU reads its one-row pointwise Conv through a Squeeze, and the group runs it in that Conv's epilogue),
/// and the three cuts of MoveNet, the palm detector and the hand landmarks, whose Relu6 (a Clip) runs in its Conv's
/// epilogue, and whose two Gemm heads (the hand's) run their bias and Sigmoid in the row product's epilogue. Each graph,
/// as it is served (`graph_file`), is loaded with every dispatch on its own, then grouped, and answers two inputs each:
/// every output byte is equal, the grouped list runs no more dispatches, at least one group crosses an axis of one (the
/// estimator's), and the hand runs at most 52 dispatches (the heads grouped; 55 without them).
///
/// **Mutation.** `takes` refusing a group whose members' dimensions differ (the guard this test replaced): no group crosses
/// an axis and the test fails. `chain::operand` reading a channel operand with its two periods swapped: the estimator answers
/// other bytes. `chain::classify` giving a Clip its two bounds swapped: the cuts answer other bytes. `chain_plan` refusing a
/// stream of one element read as a scalar: the hand's flag head is not grouped and the hand runs 54 dispatches.
#[test]
#[ignore = "runs the speech graphs on the Metal device through the plugin words"]
fn the_served_files_grouped_answer_the_ungrouped_bytes() {
    struct Grouping;
    impl Drop for Grouping {
        fn drop(&mut self) {
            crate::executor::graph_words::group_steps_at_loads(true);
        }
    }
    const TEXT: &[(&str, u64)] = &[("batch_size", 1), ("text_length", 128)];
    const LATENT: &[(&str, u64)] = &[
        ("batch_size", 1),
        ("text_length", 128),
        ("latent_length", 96),
    ];
    const VOCODER: &[(&str, u64)] = &[("batch_size", 1), ("latent_length", 96)];
    const NONE: &[(&str, u64)] = &[];
    let mut graphs = Vec::new();
    for (name, relative, cached, bindings) in [
        (
            "duration",
            "supertonic-3/onnx/duration_predictor.onnx",
            true,
            TEXT,
        ),
        (
            "text encoder",
            "supertonic-3/onnx/text_encoder.onnx",
            true,
            TEXT,
        ),
        (
            "estimator",
            "supertonic-3/onnx/vector_estimator.onnx",
            true,
            LATENT,
        ),
        ("vocoder", "supertonic-3/onnx/vocoder.onnx", true, VOCODER),
        ("movenet", "onnx/movenet-lightning/model.onnx", false, NONE),
        (
            "palm",
            "onnx/mediapipe-palm/palm_detection_mediapipe_2023feb.onnx",
            false,
            NONE,
        ),
        (
            "hand",
            "onnx/mediapipe-hand/handpose_estimation_mediapipe_2023feb.onnx",
            false,
            NONE,
        ),
    ] {
        let place = if cached {
            tenta_test_models::cached(relative)
        } else {
            tenta_test_models::path(relative)
        };
        match std::fs::read(place) {
            Ok(bytes) => graphs.push((
                name,
                tenta_serving::graph::graph_file(
                    bytes,
                    REALIZATION,
                    &std::sync::Arc::new(tenta_serving::graph_charges::GraphCharges::new(1 << 40)),
                )
                .unwrap_or_else(|r| panic!("{name}: {r:?}"))
                .bytes,
                bindings,
            )),
            Err(_) => eprintln!("SKIPPED in part: {name} is not on this machine"),
        }
    }
    for needed in ["estimator", "movenet", "palm", "hand"] {
        assert!(
            graphs.iter().any(|(name, ..)| *name == needed),
            "{needed} is not on this machine: the test would hold neither the groups across axes of one nor a Clip"
        );
    }
    with_session(|session, source, _charges| {
        let _restore = Grouping;
        let mut across_axes = 0;
        for (name, document, bindings) in &graphs {
            let bindings: Vec<(String, u64)> = bindings
                .iter()
                .map(|(symbol, extent)| ((*symbol).to_owned(), *extent))
                .collect();
            let mut answers = Vec::new();
            let mut groups = [0_usize; 2];
            let mut across = 0;
            let mut dispatches = [0_usize; 2];
            for (k, grouping) in [false, true].into_iter().enumerate() {
                crate::executor::graph_words::group_steps_at_loads(grouping);
                let graph = session
                    .load_onnx(source, document, bindings.clone(), 1, 1)
                    .unwrap_or_else(|f| panic!("{name}: {:?}", f.cause));
                groups[k] = crate::executor::graph_words::last_load_grouped().0;
                across = crate::executor::graph_words::last_load_groups_across_axes();
                let bytes: Vec<Vec<Vec<u8>>> = [0x5eed_u64, 0x5eed + 7919]
                    .iter()
                    .map(|seed| {
                        let inputs = family_inputs(&graph, *seed);
                        let views: Vec<_> = inputs
                            .iter()
                            .enumerate()
                            .map(|(port, tensor)| tensor.view(port as u32))
                            .collect();
                        session
                            .run_many_on(source, &graph, 0, &[(views.as_slice(), None)])
                            .unwrap_or_else(|r| panic!("{name}: {r:?}"))
                            .remove(0)
                            .outputs
                            .into_iter()
                            .map(|o| o.bytes)
                            .collect()
                    })
                    .collect();
                dispatches[k] = crate::graph_engine::LAST_LIST_DISPATCHES
                    .load(std::sync::atomic::Ordering::Relaxed);
                session
                    .release(source, graph)
                    .map_err(|(_, r)| r)
                    .expect("released");
                answers.push(bytes);
            }
            assert_eq!(groups[0], 0, "{name}: the ungrouped load has no group");
            assert!(
                dispatches[1] <= dispatches[0],
                "{name}: the grouped list runs more dispatches ({} against {})",
                dispatches[1],
                dispatches[0]
            );
            assert!(
                answers[0][0] != answers[0][1],
                "{name}: the two inputs answer differently"
            );
            assert!(
                answers[0] == answers[1],
                "{name}: the grouped list's bytes differ from the ungrouped list's"
            );
            across_axes += across;
            if *name == "hand" {
                assert!(
                    dispatches[1] <= 52,
                    "hand: {} dispatches; its two Gemm heads do not run their bias and Sigmoid in their epilogue",
                    dispatches[1]
                );
            }
            eprintln!(
                "{name}: {} groups ({across} across axes of one), {} -> {} dispatches, bytes equal",
                groups[1], dispatches[0], dispatches[1]
            );
        }
        assert!(
            across_axes > 0,
            "no group of the speech graphs crosses an axis of one: the test holds nothing new"
        );
    });
}

fn splitmix(seed: u64, count: usize) -> Vec<u64> {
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

pub(crate) fn signed(seed: u64, count: usize) -> Vec<u8> {
    splitmix(seed, count)
        .into_iter()
        .map(|z| (((z >> 40) as i64 - (1 << 23)) as f32) / 65536.0)
        .flat_map(f32::to_le_bytes)
        .collect()
}

/// The oracle's propagated bounds of a pack's graphs (the S6 baseline), per label.
fn oracle_bounds(set: &str) -> std::collections::BTreeMap<String, Vec<f32>> {
    let goldens = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-080/s6-0-baseline-oracle-20261009/goldens/bounds");
    let index = std::fs::read_to_string(goldens.join(format!("{set}.index.txt"))).expect("index");
    let values = floats(&std::fs::read(goldens.join(format!("{set}.preserve.f32"))).expect("f32"));
    let mut at = 0;
    let mut bounds = std::collections::BTreeMap::new();
    for line in index.lines().filter(|l| l.starts_with("graph ")) {
        let words: Vec<&str> = line.split_whitespace().collect();
        let Some(elements) = words[2].strip_prefix("elements=") else {
            continue;
        };
        let elements: usize = elements.parse().expect("count");
        bounds.insert(words[1].to_owned(), values[at..at + elements].to_vec());
        at += elements;
    }
    bounds
}

/// The S1/S2 heads and the S2-C21 graphs against the CPU reference: each element bit-equal or
/// within the oracle's propagated bound. What the realization table does not admit is counted as
/// refused at load; the test prints both counts and every graph that differs.
#[test]
#[ignore = "runs the S1/S2 and C21 packs on the Metal device through the plugin words"]
fn the_graph_packs_through_the_plugin_words() {
    for (set, pack, seed_base) in [
        ("s1s2", "graphs/s1-s2.pack", 200_u64),
        ("c21", "graphs/c21.pack", 300_u64),
    ] {
        let entries = unpack(&s3(pack));
        let bounds = oracle_bounds(set);
        let (mut ran, mut refused, mut identical, mut within) = (0_u32, 0_u32, 0_u64, 0_u64);
        let mut wrong: Vec<String> = Vec::new();
        let mut why: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
        for batch in entries.chunks(32) {
            with_session(|session, source, _charges| {
                for (label, head_bytes, weights) in batch {
                    let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
                    let graph = match session.load_head(source, head_bytes, &refs, 1, 1) {
                        Ok(graph) => graph,
                        Err(failure) => {
                            refused += 1;
                            let text = format!("{:?}", failure.cause);
                            *why.entry(text.chars().take(70).collect()).or_default() += 1;
                            continue;
                        }
                    };
                    let (head, _) = decode_onnx_graph_head(
                        head_bytes,
                        &crate::graph_host::profile_of(1).expect("profile").0,
                        &OnnxGraphParseLimits::FIXED,
                    )
                    .or_else(|_| {
                        (2..=7)
                            .find_map(|v| {
                                crate::graph_host::profile_of(v).ok().and_then(|(p, _)| {
                                    decode_onnx_graph_head(
                                        head_bytes,
                                        &p,
                                        &OnnxGraphParseLimits::FIXED,
                                    )
                                    .ok()
                                })
                            })
                            .ok_or(())
                    })
                    .expect("the head parses");
                    let inputs: Vec<HostTensor> = head
                        .inputs
                        .iter()
                        .enumerate()
                        .map(|(k, row)| {
                            let dims: Vec<u64> = row.max[..row.rank as usize].to_vec();
                            let count = dims.iter().product::<u64>() as usize;
                            HostTensor {
                                dtype: row.dtype,
                                bytes: signed(seed_base + k as u64, count),
                                dims,
                            }
                        })
                        .collect();
                    let reference: Vec<_> = inputs
                        .iter()
                        .map(|t| tenta_reference::onnx::ReferenceTensor {
                            dtype: t.dtype,
                            dims: t.dims.clone(),
                            bytes: t.bytes.clone(),
                        })
                        .collect();
                    let want = tenta_reference::onnx::run_onnx_graph(&head, &refs, &reference)
                        .unwrap_or_else(|r| panic!("{set} {label}: the reference {r:?}"));
                    let views: Vec<_> = inputs
                        .iter()
                        .enumerate()
                        .map(|(k, t)| t.view(u32::try_from(k).expect("port")))
                        .collect();
                    let got = session
                        .run(source, &graph, 0, &views)
                        .unwrap_or_else(|r| panic!("{set} {label}: {r:?}"))
                        .outputs;
                    ran += 1;
                    let flat_got: Vec<f32> = got.iter().flat_map(|t| floats(&t.bytes)).collect();
                    let flat_want: Vec<f32> = want.iter().flat_map(|t| floats(&t.bytes)).collect();
                    let bound = bounds.get(label.as_str());
                    let mut ok = flat_got.len() == flat_want.len();
                    for (i, (g, w)) in flat_got.iter().zip(&flat_want).enumerate() {
                        if g.to_bits() == w.to_bits() {
                            identical += 1;
                        } else if bound.is_some_and(|b| (g - w).abs() <= b[i])
                            || (g.is_nan() && w.is_nan())
                        {
                            within += 1;
                        } else {
                            ok = false;
                        }
                    }
                    if !ok {
                        wrong.push(label.clone());
                    }
                    session
                        .release(source, graph)
                        .map_err(|(_, r)| r)
                        .expect("released");
                }
            });
        }
        eprintln!(
            "{set} through the plugin on Metal: {} graphs, ran {ran}, refused at load {refused}, identical elements {identical}, \
             within the oracle bound {within}, differ: {wrong:?}",
            entries.len()
        );
        for (reason, count) in &why {
            eprintln!("  refused {count}: {reason}");
        }
        assert!(wrong.is_empty(), "{set}: {wrong:?}");
    }
}

/// **Two loads of one graph file hold one weights span** (ABI 39, ADR-0013 amendment of
/// 2026-11-01): the second load takes a reference on the first's span (the host calls
/// `share_graph_weights` on the match of their span root hashes), both answer the same bits, and the span goes with its last holder whichever is released first.
#[test]
#[ignore = "runs S3 cases with weights on the Metal device through the plugin words"]
fn two_loads_of_one_graph_share_one_weights_span() {
    with_session(|session, source, charges| {
        let goldens = String::from_utf8(s3("s3-goldens.txt")).expect("utf8");
        let (mut shared, mut saved) = (0, 0);
        for name in goldens
            .lines()
            .filter(|l| l.starts_with("case "))
            .map(|l| l.split_whitespace().nth(1).expect("a name"))
        {
            let head_bytes = s3(&format!("cases/{name}.head"));
            let profile = crate::graph_host::profile_of(1).expect("profile").0;
            let (head, _) =
                decode_onnx_graph_head(&head_bytes, &profile, &OnnxGraphParseLimits::FIXED)
                    .expect("head");
            if head.weight_count == 0 {
                continue;
            }
            let weights: Vec<Vec<u8>> = (0..head.weight_count)
                .map(|k| s3(&format!("cases/{name}.w{k}")))
                .collect();
            let refs: Vec<&[u8]> = weights.iter().map(Vec::as_slice).collect();
            let Ok(first) = session.load_head(source, &head_bytes, &refs, 1, 1) else {
                continue;
            };
            let one = charges.charged();
            let second = session
                .load_head_beside(source, &head_bytes, &refs, 1, 1, &[&first])
                .unwrap_or_else(|r| panic!("{name}: {:?}", r.cause));
            let two = charges.charged();
            assert!(two <= 2 * one, "{name}: ({one} then {two})");
            saved += usize::from(two < 2 * one);
            let inputs: Vec<HostTensor> = head
                .inputs
                .iter()
                .map(|row| HostTensor {
                    dtype: row.dtype,
                    dims: row.max[..row.rank as usize].to_vec(),
                    bytes: s3(&format!("cases/{name}.in{}", 0)),
                })
                .collect();
            if inputs.len() == 1 {
                let views = [inputs[0].view(0)];
                let a = session
                    .run(source, &first, 0, &views)
                    .expect("first")
                    .outputs;
                let b = session
                    .run(source, &second, 0, &views)
                    .expect("second")
                    .outputs;
                for (x, y) in a.iter().zip(&b) {
                    assert_eq!(
                        x.bytes, y.bytes,
                        "{name}: the shared span answers the same bits"
                    );
                }
            }
            // The first load goes first: the second still runs on the span and the span goes last.
            session
                .release(source, first)
                .map_err(|(_, r)| r)
                .expect("released");
            if inputs.len() == 1 {
                let views = [inputs[0].view(0)];
                session
                    .run(source, &second, 0, &views)
                    .expect("the span outlives its first holder");
            }
            session
                .release(source, second)
                .map_err(|(_, r)| r)
                .expect("released");
            assert_eq!(charges.charged(), 0, "{name}: every charge came back");
            shared += 1;
            if shared == 3 {
                break;
            }
        }
        assert!(shared > 0, "a case with weights shared its span");
        eprintln!("shared spans: {shared} cases, {saved} charged less than twice");
    });
}

/// **A graph load the device could never hold is refused `UNSUPPORTED` at its begin, nothing taken** (the ADR-0047
/// amendment of 2026-12-01): a document whose arena holds a 4 GiB `Expand` between two small ports asks for about
/// 256 GiB over its 64 seats, past any Apple GPU's whole working set; that is no wait's `BUSY`.
#[test]
#[ignore = "opens the Metal device"]
fn a_graph_load_past_the_whole_device_is_refused_for_good() {
    use crate::graph_ops_tests::{int64s, model, node, value_info};
    let document = model(
        &[
            node("Expand", &["x", "shape"], &["big"], &[]),
            node("Slice", &["big", "starts", "ends", "axes"], &["y"], &[]),
        ],
        &[
            int64s("shape", &[1 << 20, 1024]),
            int64s("starts", &[1]),
            int64s("ends", &[2]),
            int64s("axes", &[0]),
        ],
        &[value_info("x", &[1, 1024])],
        &value_info("y", &[1, 1024]),
        19,
    );
    with_session(|session, source, _charges| {
        let Err(failure) = session.load_onnx(source, &document, Vec::new(), 64, 64) else {
            panic!("a load past the whole device is refused");
        };
        assert!(
            matches!(
                failure.cause,
                tenta_serving::graph::GraphSessionRefusal::Plugin {
                    step: tenta_serving::graph::GraphStep::Begin,
                    refusal: tenta_device::plugin::PluginRefusal::LateUnsupported {
                        group: tenta_device::plugin::FunctionGroup::TensorGraph,
                        function: tenta_device::plugin::GroupFunction::BeginGraphLoad,
                    },
                }
            ),
            "refused for good at the begin, not a wait: {:?}",
            failure.cause
        );
    });
}

/// One call of the `onnx-graph` conformance head (Relu on data `[s, 3]`, the state plus one): its inputs, kept until its
/// collect.
struct HeadCall {
    rows: u64,
    data: tenta_device::plugin::graph::TensorStorage,
    state: tenta_device::plugin::graph::TensorStorage,
}

impl HeadCall {
    fn new(rows: u64, first: f32, state: f32) -> Self {
        use tenta_device::plugin::graph::TensorStorage;
        let function = tenta_device::plugin::groups::GroupFunction::EnqueueGraph;
        let data: Vec<u8> = (0..rows * 3)
            .flat_map(|index| (first + index as f32 * 0.5).to_le_bytes())
            .collect();
        Self {
            rows,
            data: TensorStorage::copied(&data, function).expect("data"),
            state: TensorStorage::copied(&state.to_le_bytes(), function).expect("state"),
        }
    }

    fn inputs(&self) -> [tenta_device::plugin::graph::GraphTensor<'_>; 2] {
        use tenta_device::plugin::graph::{GRAPH_DTYPE_F32, GraphTensor};
        let mut data = [0_u64; 8];
        data[..2].copy_from_slice(&[self.rows, 3]);
        let mut one = [0_u64; 8];
        one[0] = 1;
        [
            GraphTensor {
                port: 0,
                dtype: GRAPH_DTYPE_F32,
                rank: 2,
                shape: data,
                bytes: self.data.as_bytes(),
            },
            GraphTensor {
                port: 1,
                dtype: GRAPH_DTYPE_F32,
                rank: 1,
                shape: one,
                bytes: self.state.as_bytes(),
            },
        ]
    }

    /// Zeroed outputs for this call: the data port at `data` bytes' capacity and the state.
    fn outputs(data: usize) -> [tenta_device::plugin::graph::TensorStorage; 2] {
        let function = tenta_device::plugin::groups::GroupFunction::EnqueueGraph;
        [data, 4].map(|capacity| {
            tenta_device::plugin::graph::TensorStorage::zeroed(capacity, function).expect("out")
        })
    }
}

/// The written bytes of each output port of each request, after an `OK`.
type HeadAnswers = Vec<Vec<Vec<u8>>>;

/// Runs or enqueues (`ticket`) or collects (`collect`) `calls` on `seat` through the raw adapter, answering the
/// outputs' written bytes on an `OK`.
fn head_word(
    adapter: &mut dyn tenta_device::plugin::hosting::TrustedModelTransport,
    seat: &tenta_device::plugin::repr::SeatContextRepr,
    calls: &[&HeadCall],
    word: HeadWord,
) -> tenta_device::plugin::PluginResult<HeadAnswers> {
    use tenta_device::plugin::graph::{GRAPH_DTYPE_F32, GraphOutput, GraphRequest};
    let inputs: Vec<_> = calls.iter().map(|call| call.inputs()).collect();
    let data = match word {
        HeadWord::CollectShort(_) => 4,
        _ => 48,
    };
    let mut storage: Vec<_> = calls.iter().map(|_| HeadCall::outputs(data)).collect();
    let mut outputs: Vec<Vec<GraphOutput<'_>>> = storage
        .iter_mut()
        .map(|ports| {
            ports
                .iter_mut()
                .enumerate()
                .map(|(port, bytes)| GraphOutput {
                    port: port as u32,
                    dtype: GRAPH_DTYPE_F32,
                    bytes: bytes.as_bytes_mut(),
                    rank: 0,
                    shape: [0; 8],
                    written: 0,
                })
                .collect()
        })
        .collect();
    let mut requests: Vec<GraphRequest<'_, '_>> = inputs
        .iter()
        .zip(outputs.iter_mut())
        .map(|(inputs, outputs)| GraphRequest {
            inputs: match word {
                HeadWord::Collect(_) | HeadWord::CollectShort(_) => &[],
                _ => inputs.as_slice(),
            },
            outputs: outputs.as_mut_slice(),
        })
        .collect();
    match word {
        HeadWord::Run => adapter.run_graph(seat, &mut requests).map(drop)?,
        HeadWord::Enqueue(ticket) => adapter.enqueue_graph(seat, &mut requests, ticket)?,
        HeadWord::Collect(ticket) | HeadWord::CollectShort(ticket) => adapter
            .collect_graph(seat, ticket, &mut requests)
            .map(drop)?,
    }
    drop(requests);
    Ok(outputs
        .iter()
        .map(|ports| {
            ports
                .iter()
                .map(|port| port.bytes[..port.written as usize].to_vec())
                .collect()
        })
        .collect())
}

/// The plugin's own `collect_graph` word for `requests` requests of the conformance head whose data destination is
/// 4 bytes, shorter than any of its outputs: the backend's check, past the host's.
fn raw_short_collect(
    seat: &tenta_device::plugin::repr::SeatContextRepr,
    ticket: u64,
    requests: usize,
) -> tenta_device::plugin::status::Status {
    use tenta_device::plugin::repr::{GraphOutputRepr, GraphRequestRepr, MutSliceRepr, SliceRepr};
    let mut storage = vec![[0_u8; 4]; 2 * requests];
    let mut outputs: Vec<[GraphOutputRepr; 2]> = storage
        .chunks_mut(2)
        .map(|pair| {
            let [data, state] = pair else {
                unreachable!("pairs")
            };
            [(0, data), (1, state)].map(|(port, bytes)| GraphOutputRepr {
                struct_size: std::mem::size_of::<GraphOutputRepr>(),
                port,
                dtype: tenta_device::plugin::graph::GRAPH_DTYPE_F32,
                rank: 0,
                reserved: 0,
                shape: [0; 8],
                bytes: MutSliceRepr::of(&mut bytes[..]),
                written: 0,
            })
        })
        .collect();
    let requests: Vec<GraphRequestRepr> = outputs
        .iter_mut()
        .map(|ports| GraphRequestRepr {
            struct_size: std::mem::size_of::<GraphRequestRepr>(),
            inputs: SliceRepr::empty(),
            outputs: MutSliceRepr::of(&mut ports[..]),
        })
        .collect();
    let mut answered = 0_u64;
    (crate::plugin::tensor_graph_async_table()
        .collect_graph
        .expect("collect_graph"))(seat, ticket, SliceRepr::of(&requests), &raw mut answered)
}

/// Lets the device's held command buffers go when dropped, whatever the test did before ([`crate::ffi::hold`]).
struct Hold;

impl Drop for Hold {
    fn drop(&mut self) {
        crate::ffi::hold::release();
    }
}

#[derive(Clone, Copy)]
enum HeadWord {
    Run,
    Enqueue(u64),
    Collect(u64),
    /// A collect whose data destination is shorter than the output.
    CollectShort(u64),
}

/// **Two graph calls in flight answer what each answers alone** (ABI 67, group 47): checks 27 and 58 on the `onnx-graph`
/// conformance head (`onnx_graph_check`, `onnx_graph_async_check`), then check 58's script again with what it does not
/// reach (the calls held on the device, calls of two requests, four distinct inputs, a short collect): one-request calls on seats 0 and 1 and two-request calls on seats 0 to 1 and 2 to 3, each
/// pair with different inputs and collected in the other order, answer the bytes of the requests run alone; while two are
/// in flight a third call, a run and a release of the load are `BUSY` with no effect; a poll answers; a collected ticket
/// is `INVALID`; a collect into a short destination is `INVALID` and leaves its ticket live. The first call of each pair is
/// held on the device (`ffi::hold`, pending to its poll) until the second, of other row counts, is enqueued: the host
/// writes the second's inputs while the first has not read its own. With every
/// collect reading seat set 0's outputs the answers differ. One geometry buffer for both sets is not caught, and cannot be
/// on this backend today: geometry words come only from map reads (broadcasts, Slice, Concat parts, Resize) and differ
/// between requests only by a symbol a request sets, and no load has both (an ONNX document's symbols are bound at the
/// load, and the conformance heads, whose `s` a request sets, run no map read). Each set's own geometry is held for the
/// first load that does.
#[test]
#[ignore = "runs the onnx-graph conformance head on the Metal device through the raw plugin words"]
fn two_graph_calls_in_flight_answer_the_runs_alone() {
    use tenta_device::plugin::conformance::{
        CheckOutcome, onnx_conformance_chunk_hash, onnx_conformance_head,
        onnx_conformance_head_hash, onnx_conformance_load, onnx_conformance_ports,
        onnx_conformance_weight, onnx_graph_async_check, onnx_graph_check,
    };
    use tenta_device::plugin::hosting::{BackendAdapter, TrustedModelTransport};
    use tenta_device::plugin::repr::{
        ModelLoadContextRepr, SeatContextRepr, SourceOperationContext,
    };
    use tenta_device::plugin::status::Status;
    let _plugin = executor::plugin_lock();
    let _turn = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut adapter = hosting::in_process_adapter(1).expect("the Apple plugin hosts");
    let generation = u32::try_from(adapter.generation()).expect("a small generation");
    let backend = adapter
        .create(BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation,
            security: SECURITY,
        })
        .expect("created");
    let device = adapter
        .open_device(
            backend,
            hosting::default_physical_device().expect("a Metal device"),
            SECURITY,
        )
        .expect("opened");
    let context = ModelLoadContextRepr {
        struct_size: std::mem::size_of::<ModelLoadContextRepr>() as u64,
        security: SECURITY,
        device_incarnation: device.generation(),
        source_operation: SourceOperationContext {
            struct_size: std::mem::size_of::<SourceOperationContext>() as u64,
            revision: 1,
            reserved: 0,
            endpoint_id: 1,
            parent_incarnation: 1,
            row_id: 1,
            row_incarnation: 1,
            transport_incarnation: 1,
            operation_nonce: 1,
        },
    };
    assert_eq!(
        onnx_graph_check(&mut adapter, device, &context),
        CheckOutcome::Held,
        "check 27 on the onnx-graph conformance head"
    );
    assert_eq!(
        onnx_graph_async_check(&mut adapter, device, &context),
        CheckOutcome::Held,
        "check 58 on the onnx-graph conformance head"
    );
    let (inputs, outputs) = onnx_conformance_ports();
    let load = onnx_conformance_load(&inputs, &outputs, 4, 4);
    let answer = adapter
        .begin_graph_load(
            device,
            &context,
            onnx_conformance_head(),
            onnx_conformance_head_hash(),
            &load,
        )
        .expect("begun");
    adapter
        .write_model_chunk(
            answer.load,
            &context,
            0,
            0,
            onnx_conformance_weight(),
            onnx_conformance_chunk_hash(),
        )
        .expect("written");
    let model = adapter
        .seal_model(answer.load, answer.workspace, &context)
        .expect("sealed");
    let seat = |slot: u32| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: SECURITY,
        device_incarnation: device.generation(),
        model,
        workspace: answer.workspace,
        slot,
        reserved: 0,
    };
    let busy = |result: tenta_device::plugin::PluginResult<HeadAnswers>| matches!(result, Err(ref refusal) if refusal.status() == Status::BUSY);
    let calls = [
        HeadCall::new(2, 0.25, 0.0),
        HeadCall::new(1, 7.5, 3.0),
        HeadCall::new(3, 1.0, -2.0),
        HeadCall::new(2, 4.0, 10.0),
    ];
    let alone: Vec<Vec<Vec<u8>>> = calls
        .iter()
        .map(|call| {
            head_word(&mut adapter, &seat(0), &[call], HeadWord::Run)
                .expect("a run alone")
                .remove(0)
        })
        .collect();
    for (k, answer) in alone.iter().enumerate() {
        assert_eq!(
            answer[0],
            calls[k].data.as_bytes(),
            "Relu answers its input"
        );
        assert_ne!(alone[(k + 1) % 4], *answer, "the calls answer differently");
    }
    // one request a call on seats 0 and 1, then two a call on seats 0 to 1 and 2 to 3
    for width in [1_usize, 2] {
        let (first, second) = calls.split_at(width);
        let first: Vec<&HeadCall> = first.iter().collect();
        let second: Vec<&HeadCall> = second[..width].iter().collect();
        let at = width as u32;
        // The first call is held on the device until the second is enqueued: the host writes the second's inputs into
        // its own seats' buffers while the first has not read its own.
        let hold = Hold;
        crate::ffi::hold::arm();
        head_word(&mut adapter, &seat(0), &first, HeadWord::Enqueue(1)).expect("the first call");
        assert!(crate::ffi::hold::disarm(), "the first call is held");
        head_word(&mut adapter, &seat(at), &second, HeadWord::Enqueue(2)).expect("the second call");
        assert!(
            busy(head_word(
                &mut adapter,
                &seat(3),
                &[&calls[2]],
                HeadWord::Enqueue(3)
            )),
            "a third call in flight is BUSY"
        );
        assert!(
            busy(head_word(
                &mut adapter,
                &seat(0),
                &[&calls[0]],
                HeadWord::Run
            )),
            "a run of a load with a call in flight is BUSY"
        );
        assert!(
            matches!(adapter.release_workspace(answer.workspace, &context), Err(ref refusal) if refusal.status() == Status::BUSY),
            "a release of a load with a call in flight is BUSY"
        );
        let held = adapter.poll_graph(&seat(0), 1).expect("a poll answers");
        assert_eq!(
            held,
            tenta_device::plugin::repr::StepStateRepr::pending(),
            "a held call is pending"
        );
        drop(hold);
        assert!(
            matches!(head_word(&mut adapter, &seat(at), &second, HeadWord::CollectShort(2)), Err(ref refusal) if refusal.status() == Status::INVALID),
            "the host refuses a collect into a short destination"
        );
        assert_eq!(
            raw_short_collect(&seat(at), 2, width),
            Status::INVALID,
            "the plugin refuses a collect into a short destination"
        );
        assert!(
            adapter.poll_graph(&seat(at), 2).is_ok(),
            "and the ticket stays live"
        );
        let later = head_word(&mut adapter, &seat(at), &second, HeadWord::Collect(2))
            .expect("the second collected first");
        let earlier = head_word(&mut adapter, &seat(0), &first, HeadWord::Collect(1))
            .expect("the first collected last");
        assert!(
            matches!(adapter.poll_graph(&seat(0), 1), Err(ref refusal) if refusal.status() == Status::INVALID),
            "a collected ticket is INVALID"
        );
        for (k, answer) in earlier.iter().chain(&later).enumerate() {
            assert_eq!(
                *answer, alone[k],
                "request {k} of the calls in flight of {width} differs from the request alone"
            );
        }
    }
    // the load runs again after its calls, and its handles release
    assert_eq!(
        head_word(&mut adapter, &seat(2), &[&calls[1]], HeadWord::Run)
            .expect("a run after the calls")
            .remove(0),
        alone[1]
    );
    adapter
        .release_workspace(answer.workspace, &context)
        .expect("the workspace releases");
    adapter
        .release_model(model, &context)
        .expect("the model releases");
    adapter.close_device(device).expect("closed");
    adapter.destroy(backend).expect("destroyed");
    executor::reset();
}

/// A graph family of the in-flight test: its name, its file (`true`: under the engine's cache, `false`: under the test
/// models) and its load's bindings.
type FamilyGraph = (
    &'static str,
    &'static str,
    bool,
    &'static [(&'static str, u64)],
);

/// One request's inputs for every input port of `graph`, at the port's largest extents: pseudo-random values in
/// `(0, 1)` at an `f32` port, the value one at an `int64` port (token ids), and a pseudo-random low byte at any other
/// (an image's bytes or pixels).
fn family_inputs(graph: &tenta_serving::graph::LoadedGraph, seed: u64) -> Vec<HostTensor> {
    let mut state = seed;
    let mut next = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        state >> 40
    };
    graph
        .inputs()
        .iter()
        .map(|port| {
            let dims: Vec<u64> = port.max[..port.rank as usize].to_vec();
            let elements: u64 = dims.iter().product();
            let bytes = if port.dtype == tenta_reference::onnx::DTYPE_F32 {
                (0..elements)
                    .flat_map(|_| ((next() as f32 + 0.5) / (1_u64 << 24) as f32).to_le_bytes())
                    .collect()
            } else {
                let width = tenta_execution_artifact::onnx_graph_dtype_width(port.dtype)
                    .expect("a width") as usize;
                let ids = port.dtype == tenta_device::plugin::graph::GRAPH_DTYPE_I64;
                (0..elements)
                    .flat_map(|_| {
                        let mut value = vec![0_u8; width];
                        value[0] = if ids { 1 } else { next() as u8 };
                        value
                    })
                    .collect()
            };
            HostTensor {
                dtype: port.dtype,
                bytes,
                dims,
            }
        })
        .collect()
}

/// **Every graph family answers the same bytes alone and in either set of two calls in flight** (ABI 67, group 47; the
/// permanent solo-versus-in-flight test of the ADR-0013 amendment of 2026-12-01). Each served graph, as it is served
/// here (`graph_file`: a profile's cut, a detector's byte input, the recognizer's pick), is loaded on four seats; four different inputs are run alone; then, for calls of one and of two requests (`w`), the first `w` are
/// enqueued on seats `[0, w)` and held on the device (`ffi::hold`) while the next `w` are enqueued on seats `[w, 2w)`,
/// the second call is collected first, and then the two sets are swapped. Every request answers the bytes it answers
/// alone, in either set, and the four inputs answer differently.
///
/// **Mutation.** Collect every call from seat set 0's outputs: the requests of the second set differ. Not caught: both
/// calls on seat 0's arenas, since only the device writes an arena and it ran the held call's command buffers before the
/// second's; each call's own arenas hold for a device that overlaps them.
#[test]
#[ignore = "runs the served graphs on the Metal device through the plugin words"]
fn every_graph_family_answers_its_bytes_alone_and_in_flight() {
    const TEXT: &[(&str, u64)] = &[("batch_size", 1), ("text_length", 128)];
    const DETECTION: &[(&str, u64)] = &[
        ("DynamicDimension.0", 1),
        ("DynamicDimension.1", 960),
        ("DynamicDimension.2", 960),
    ];
    const RECOGNITION: &[(&str, u64)] = &[("DynamicDimension.0", 1), ("DynamicDimension.1", 320)];
    let families: [FamilyGraph; 15] = [
        (
            "yunet",
            "yunet/face_detection_yunet_2023mar.onnx",
            true,
            &[],
        ),
        ("scrfd", "scrfd/det_500m.onnx", true, &[]),
        ("yolox-tiny", "yolox/yolox_tiny.onnx", true, &[]),
        ("yolov8n-pose", "yolov8n-pose/onnx/model.onnx", true, &[]),
        ("yolo11n-face", "yolo11n-face/model.onnx", true, &[]),
        (
            "ppocr-v5-detection",
            "ppocr-v5-detection/ppocrv5_det.onnx",
            true,
            DETECTION,
        ),
        (
            "ppocr-v5-recognition",
            "ppocr-v5-recognition/ppocrv5_rec.onnx",
            true,
            RECOGNITION,
        ),
        (
            "hsemotion",
            "onnx/hsemotion/enet_b0_8_best_afew.onnx",
            false,
            &[],
        ),
        ("movenet", "onnx/movenet-lightning/model.onnx", false, &[]),
        (
            "palm",
            "onnx/mediapipe-palm/palm_detection_mediapipe_2023feb.onnx",
            false,
            &[],
        ),
        (
            "hand",
            "onnx/mediapipe-hand/handpose_estimation_mediapipe_2023feb.onnx",
            false,
            &[],
        ),
        (
            "supertonic duration",
            "supertonic-3/onnx/duration_predictor.onnx",
            true,
            TEXT,
        ),
        (
            "supertonic text encoder",
            "supertonic-3/onnx/text_encoder.onnx",
            true,
            TEXT,
        ),
        (
            "supertonic estimator",
            "supertonic-3/onnx/vector_estimator.onnx",
            true,
            &[
                ("batch_size", 1),
                ("text_length", 128),
                ("latent_length", 96),
            ],
        ),
        (
            "supertonic vocoder",
            "supertonic-3/onnx/vocoder.onnx",
            true,
            &[("batch_size", 1), ("latent_length", 96)],
        ),
    ];
    let mut graphs = Vec::new();
    for (name, relative, cached, bindings) in families {
        let place = if cached {
            tenta_test_models::cached(relative)
        } else {
            tenta_test_models::path(relative)
        };
        match std::fs::read(place) {
            // the bytes the file is served as here: a profile's cut, a detector's byte input, the recognizer's pick
            Ok(bytes) => graphs.push((
                name,
                tenta_serving::graph::graph_file(
                    bytes,
                    REALIZATION,
                    &std::sync::Arc::new(tenta_serving::graph_charges::GraphCharges::new(1 << 40)),
                )
                .unwrap_or_else(|r| panic!("{name}: {r:?}"))
                .bytes,
                bindings,
            )),
            Err(_) => eprintln!(
                "SKIPPED in part: {name} is not under {}",
                if cached {
                    "the engine's downloaded models"
                } else {
                    "the test models"
                }
            ),
        }
    }
    assert!(!graphs.is_empty(), "no graph family is on this machine");
    with_session(|session, source, _charges| {
        for (name, document, bindings) in &graphs {
            let bindings: Vec<(String, u64)> = bindings
                .iter()
                .map(|(symbol, extent)| ((*symbol).to_owned(), *extent))
                .collect();
            let graph = session
                .load_onnx(source, document, bindings, 4, 2)
                .unwrap_or_else(|f| panic!("{name}: {:?}", f.cause));
            let inputs: Vec<Vec<HostTensor>> = (0..4_u64)
                .map(|k| family_inputs(&graph, 0x9e37_79b9 + 7919 * k))
                .collect();
            let views: Vec<Vec<_>> = inputs
                .iter()
                .map(|ports| {
                    ports
                        .iter()
                        .enumerate()
                        .map(|(port, tensor)| tensor.view(port as u32))
                        .collect()
                })
                .collect();
            let bytes_of = |runs: Vec<tenta_serving::ports::GraphRun>| -> Vec<Vec<Vec<u8>>> {
                runs.into_iter()
                    .map(|run| run.outputs.into_iter().map(|o| o.bytes).collect())
                    .collect()
            };
            let alone: Vec<Vec<Vec<u8>>> = views
                .iter()
                .map(|view| {
                    bytes_of(
                        session
                            .run_many_on(source, &graph, 0, &[(view.as_slice(), None)])
                            .unwrap_or_else(|r| panic!("{name}: {r:?}")),
                    )
                    .remove(0)
                })
                .collect();
            for a in 0..alone.len() {
                for b in a + 1..alone.len() {
                    assert!(
                        alone[a] != alone[b],
                        "{name}: inputs {a} and {b} answer differently"
                    );
                }
            }
            for width in [1_usize, 2] {
                for swapped in [false, true] {
                    // the requests of each seat set: the first `width` inputs and the next, or the other way round
                    let (low, high): (Vec<usize>, Vec<usize>) = if swapped {
                        ((width..2 * width).collect(), (0..width).collect())
                    } else {
                        ((0..width).collect(), (width..2 * width).collect())
                    };
                    let call = |which: &[usize]| -> Vec<_> {
                        which.iter().map(|&k| (views[k].as_slice(), None)).collect()
                    };
                    let hold = Hold;
                    crate::ffi::hold::arm();
                    let first = session
                        .enqueue_many_on(source, &graph, 0, &call(&low), 1)
                        .unwrap_or_else(|r| panic!("{name}: the first call: {r:?}"));
                    assert!(crate::ffi::hold::disarm(), "{name}: the first call is held");
                    let second = session
                        .enqueue_many_on(source, &graph, width as u32, &call(&high), 2)
                        .unwrap_or_else(|r| panic!("{name}: the second call: {r:?}"));
                    drop(hold);
                    let later = bytes_of(
                        session
                            .collect_many_on(source, &graph, second)
                            .unwrap_or_else(|r| panic!("{name}: the second collect: {r:?}")),
                    );
                    let earlier = bytes_of(
                        session
                            .collect_many_on(source, &graph, first)
                            .unwrap_or_else(|r| panic!("{name}: the first collect: {r:?}")),
                    );
                    for (k, answer) in low.iter().zip(&earlier).chain(high.iter().zip(&later)) {
                        assert!(
                            *answer == alone[*k],
                            "{name}: input {k} in flight (calls of {width}, swapped {swapped}) differs from the input alone"
                        );
                    }
                }
            }
            session
                .release(source, graph)
                .map_err(|(_, r)| r)
                .expect("released");
            eprintln!("{name}: four inputs alone and in flight in either set, bytes equal");
        }
    });
}
