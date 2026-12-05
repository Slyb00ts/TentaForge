// =============================================================================
// File: graph_storage_word.rs
// Description: The storage word of a graph's activation roles on the card (ADR-0050 amendment of 2026-12-02): PP-OCRv5
//              detection, YOLOX-tiny and YOLO11n-face loaded through the plugin with every float arena value stored as
//              binary16 answer storage 1, answer each image the same bits alone and inside a call of several, stay close
//              to the f32-stored load, and hold less of the card.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test graph_storage_word
//          -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

//! **What is held.** Each model is loaded twice through `GraphSession` over the NVIDIA plugin hosted in this process, its
//! activation roles `FP16` with the operand pairs, once with the storage word `0` and once with `1`:
//!
//! - (a) the load answers the word it was asked;
//! - (b) under storage `1` every image of a call of several (each on its own seat) is the same bits as the image alone;
//! - (c) the half answers are close to the `f32`-stored ones (the largest absolute difference of every output is printed; no bit is
//!   asserted across the two, which round differently by definition);
//! - (d) the load under storage `1` takes less of the card than the load under `0` (its seats are sized from the half plan's arena);
//! - (e) the host's own account holds the half plan's smaller arena, as the plan's answer carries it (ABI 69).

use std::num::NonZeroUsize;
use std::sync::Arc;

use tenta_backend_nvidia::plugin::hosting;
use tenta_core_types::encoding_code::PLAN_FP16;
use tenta_device::plugin::api::BackendCreateInfo;
use tenta_device::plugin::graph::GRAPH_DTYPE_F32;
use tenta_device::plugin::hosting::BackendAdapter;
use tenta_device::plugin::repr::{
    PrecisionRoleRepr as Role, SecurityEnvelope, precision_role as role,
};
use tenta_device::plugin::session::{
    BackendFront, DeviceFront, EventRetentionPolicy, ExecutionFront, ModelPort,
    TrustedExecutionHost,
};
use tenta_device::plugin::version::PLUGIN_ABI_VERSION;
use tenta_device::plugin::{
    OriginalSourceParent, OriginalSourceParentConstruction, SourceOperationLoan,
    StartupConstruction,
};
use tenta_serving::graph::{GraphSession, HostTensor, LoadedGraph, NVIDIA_REALIZATION_ID};
use tenta_serving::graph_charges::{GraphAccountLimits, GraphCharges};

const SECURITY: SecurityEnvelope = SecurityEnvelope {
    security_context: 11,
    tenant: 23,
};
/// An account limit no test load reaches.
const AMPLE: u64 = 1 << 40;
/// The seats a load holds and the requests of a call.
const SEATS: u32 = 4;

/// The NVIDIA plugin behind the typed host, in this process, on card 0.
struct Hosted {
    execution: ExecutionFront,
    port: ModelPort,
    device: DeviceFront,
    parent: OriginalSourceParent<()>,
    backend: BackendFront,
    owner: TrustedExecutionHost,
}

impl Hosted {
    fn open() -> Self {
        let adapter = hosting::in_process_adapter(1).expect("the NVIDIA plugin hosts");
        let generation = adapter.generation();
        let policy = EventRetentionPolicy::new(NonZeroUsize::new(4096).expect("nonzero"));
        let owner = TrustedExecutionHost::from_owned(Box::new(adapter), generation, policy)
            .expect("the session");
        let execution = owner.execution();
        let port = owner.model_port();
        let mut startup = StartupConstruction::holding();
        startup.acquire_process_entry_channel();
        let construction = OriginalSourceParentConstruction::holding(startup, vec![()]);
        let parent = construction
            .complete_unenforced(&port)
            .unwrap_or_else(|cause| panic!("the parent: {:?}", cause.cause()));
        let backend = execution
            .create(BackendCreateInfo {
                struct_size: std::mem::size_of::<BackendCreateInfo>(),
                abi_version: PLUGIN_ABI_VERSION,
                generation: u32::try_from(generation).expect("a small generation"),
                security: SECURITY,
            })
            .expect("created");
        // physical device 1 is card 0
        let device = execution
            .open_device(&backend, 1, SECURITY)
            .expect("card 0 opens");
        parent
            .install_device(&port, &device)
            .expect("the device installation");
        parent.publish(&port, &[&device]).expect("published");
        parent
            .admit_row(0, &port, &device, SECURITY)
            .expect("the device row");
        Self {
            execution,
            port,
            device,
            parent,
            backend,
            owner,
        }
    }

    fn session(&self) -> GraphSession<'_> {
        GraphSession::open(
            &self.execution,
            &self.port,
            &self.device,
            SECURITY,
            NVIDIA_REALIZATION_ID,
            Arc::new(GraphCharges::of_limits(GraphAccountLimits {
                host: AMPLE,
                device: Some(AMPLE),
            })),
        )
        .expect("a graph session")
    }

    fn source(&self) -> SourceOperationLoan<()> {
        self.parent.issue(0).expect("the source loan")
    }

    fn device_free(&self) -> u64 {
        self.execution
            .placement_capabilities(&self.device)
            .expect("a report")
            .device_free
    }

    fn close(self) {
        self.parent.retire_row(0).expect("the row retires");
        self.execution
            .close_device(&self.device)
            .expect("the device closes");
        self.execution.destroy(&self.backend).expect("destroyed");
        self.owner.shutdown().expect("the session closes");
    }
}

/// The plan of a detection graph: the operand pairs (`FP16`, no term count), the storage word `storage` and the Conv its binary16
/// storage starts at (`from`, zero the whole graph), both roles required.
fn plan(storage: u64, from: u64) -> Vec<Role> {
    [role::PROMPT_ACTIVATION, role::DECODE_ACTIVATION]
        .into_iter()
        .map(|which| Role::request(which, Role::REQUIRED, PLAN_FP16, [0, storage, from, 0]))
        .collect()
}

/// `count` pseudo-random `f32` values in `(0, 1)`, as bytes.
fn frame(count: u64, state: &mut u64) -> Vec<u8> {
    (0..count)
        .flat_map(|_| {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            ((*state >> 40) as f32 / (1_u64 << 24) as f32).to_le_bytes()
        })
        .collect()
}

/// The outputs of one model's frames under one storage word.
struct Answers {
    /// Each frame alone, every output port's bytes.
    alone: Vec<Vec<Vec<u8>>>,
    /// The frames in one call, every output port's bytes.
    together: Vec<Vec<Vec<u8>>>,
    /// The card bytes the load took (the device's free memory before the load less after it).
    took: u64,
    /// The storage word the load answered (`parameters[1]` of its activation roles).
    answered: Vec<u64>,
    /// The Conv its binary16 storage starts at as answered (`parameters[2]`).
    answered_from: Vec<u64>,
    /// The arena a seat the host's account charged the load (the plan's answer, ABI 69).
    arena: u64,
}

/// Loads `file` with the storage word `storage` from the Conv `from` (zero the whole graph), runs every frame of `frames` alone and
/// then all of them in one call of as many requests, and releases it.
fn answers(
    hosted: &Hosted,
    file: &[u8],
    bindings: &[(&str, u64)],
    (storage, from): (u64, u64),
    frames: &[HostTensor],
) -> Answers {
    let loan = hosted.source();
    let source = loan.current().expect("the operation");
    let mut session = hosted.session();
    session.set_precision_plan(plan(storage, from));
    let before = hosted.device_free();
    let loaded: LoadedGraph = session
        .load_onnx(
            &source,
            file,
            bindings
                .iter()
                .map(|(name, extent)| ((*name).to_owned(), *extent))
                .collect(),
            SEATS,
            SEATS,
        )
        .unwrap_or_else(|failure| panic!("the load: {:?}", failure.cause));
    let took = before.saturating_sub(hosted.device_free());
    let arena = loaded.arena_bytes_per_seat();
    let (answered, answered_from) = loaded
        .precision()
        .iter()
        .filter(|entry| {
            matches!(
                entry.role,
                role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
            )
        })
        .map(|entry| {
            assert!(entry.honoured(), "an activation role is honoured");
            (entry.parameters[1], entry.parameters[2])
        })
        .unzip();
    let bytes_of = |run: tenta_serving::ports::GraphRun| -> Vec<Vec<u8>> {
        run.outputs
            .iter()
            .map(|output| output.bytes.clone())
            .collect()
    };
    let alone = frames
        .iter()
        .map(|frame| {
            let views = [frame.view(0)];
            bytes_of(
                session
                    .run(&source, &loaded, 0, &views)
                    .expect("a frame alone"),
            )
        })
        .collect();
    let views: Vec<[tenta_serving::tensor_frame::FrameTensor<'_>; 1]> =
        frames.iter().map(|frame| [frame.view(0)]).collect();
    let batch: Vec<_> = views.iter().map(|view| (&view[..], None)).collect();
    let together = session
        .run_many_on(&source, &loaded, 0, &batch)
        .expect("the frames in one call")
        .into_iter()
        .map(bytes_of)
        .collect();
    session
        .release(&source, loaded)
        .map_err(|(_, refusal)| refusal)
        .expect("released");
    assert!(loan.settle().is_ok());
    Answers {
        alone,
        together,
        took,
        answered,
        answered_from,
        arena,
    }
}

/// The largest absolute difference between two outputs of `f32` values, the largest magnitude of the second, and whether every value of
/// both is finite.
fn widest(a: &[u8], b: &[u8]) -> (f32, f32, bool) {
    let values = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect()
    };
    let (a, b) = (values(a), values(b));
    assert_eq!(a.len(), b.len(), "the two loads answer the same extents");
    let finite = a.iter().chain(&b).all(|value| value.is_finite());
    let most = a
        .iter()
        .zip(&b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f32, f32::max);
    let magnitude = b.iter().map(|value| value.abs()).fold(0.0_f32, f32::max);
    (most, magnitude, finite)
}

/// One model's storage-word control: (a) to (d) of the module, with `bound` the largest absolute difference against the `f32` storage
/// an output may show, as a share of the output's largest `f32` magnitude.
fn holds(name: &str, path: &str, bindings: &[(&str, u64)], dims: &[u64], bound: f32) {
    let Ok(file) = std::fs::read(tenta_test_models::path(path)) else {
        eprintln!("skipped: {name} is not under the test models ({path})");
        return;
    };
    let hosted = Hosted::open();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let frames: Vec<HostTensor> = (0..SEATS)
        .map(|_| HostTensor {
            dtype: GRAPH_DTYPE_F32,
            dims: dims.to_vec(),
            bytes: frame(dims.iter().product(), &mut state),
        })
        .collect();
    let exact = answers(&hosted, &file, bindings, (0, 0), &frames);
    let half = answers(&hosted, &file, bindings, (1, 0), &frames);
    hosted.close();
    // (a) the word as asked
    assert_eq!(exact.answered, [0, 0], "{name}: storage 0 answered");
    assert_eq!(half.answered, [1, 1], "{name}: storage 1 answered");
    // (b) an image's bits alone and inside a call of several, under either word
    for (word, answers) in [(0, &exact), (1, &half)] {
        for (k, (alone, together)) in answers.alone.iter().zip(&answers.together).enumerate() {
            assert!(
                alone == together,
                "{name}, storage {word}: image {k} differs between alone and together"
            );
        }
        assert!(
            answers.alone[0] != answers.alone[1],
            "{name}, storage {word}: different images answer different bits"
        );
    }
    // (c) the half answers beside the f32-stored ones
    for (k, (half_image, exact_image)) in half.alone.iter().zip(&exact.alone).enumerate() {
        for (port, (h, e)) in half_image.iter().zip(exact_image).enumerate() {
            let (most, magnitude, finite) = widest(h, e);
            eprintln!(
                "{name}: image {k} output {port}: largest absolute difference half against f32 {most:e} \
                 (largest f32 magnitude {magnitude:e})"
            );
            assert!(finite, "{name}: image {k} output {port} is finite");
            assert!(
                most <= bound * magnitude,
                "{name}: image {k} output {port} differs by {most} against f32 storage"
            );
        }
        assert!(
            half_image != exact_image,
            "{name}: the half storage rounds its arena values"
        );
    }
    // (d) the half load takes less of the card
    eprintln!(
        "{name}: the load took {} bytes of the card under storage 0 and {} under storage 1 ({SEATS} seats)",
        exact.took, half.took
    );
    assert!(
        half.took < exact.took,
        "{name}: the half load takes {} bytes, the f32 load {}",
        half.took,
        exact.took
    );
    // (e) the host's account holds the half plan's arena, not the begin's f32 one
    assert!(
        half.arena < exact.arena,
        "{name}: the host charged a half seat {} bytes, an f32 seat {}",
        half.arena,
        exact.arena
    );
}

/// **PP-OCRv5 detection under the storage word `1`** (the ADR-0050 amendment of 2026-12-02): the load answers storage `1`, four images in
/// one call on four seats are each the same bits as alone, the probability map differs from the `f32`-stored load's by at most 5 % of its
/// largest value, and the load takes less of the card than the `f32`-stored one.
///
/// **Mutation.** Answer storage `1` without storing half (the maps equal the `f32` ones and the card bytes do not drop), or pass a
/// launch's kernel the `f32` width of an operand stored as binary16 (a half value read as `f32`: every image answers the same garbage):
/// an assertion fails. Letting two width variants share a cached kernel is caught by YOLOX-tiny's test (its alone and together differ).
/// Both read mutations checked by a temporary edit on the GB10.
#[test]
#[ignore = "opens card 0"]
fn ppocr_detection_half_stored_answers_alone_and_together() {
    holds(
        "PP-OCRv5 detection",
        "onnx/ppocrv5/ppocrv5_det.onnx",
        &[
            ("DynamicDimension.0", 1),
            ("DynamicDimension.1", 960),
            ("DynamicDimension.2", 960),
        ],
        &[1, 3, 960, 960],
        0.05,
    );
}

/// **YOLOX-tiny under the storage word `1`**: as PP-OCRv5 detection, its output (the head's raw box, objectness and class values)
/// differing from the `f32`-stored load's by at most 5 % of its largest value.
///
/// **Mutation.** As [`ppocr_detection_half_stored_answers_alone_and_together`].
#[test]
#[ignore = "opens card 0"]
fn yolox_half_stored_answers_alone_and_together() {
    holds(
        "YOLOX-tiny",
        "onnx/yolox-tiny/yolox_tiny.onnx",
        &[],
        &[1, 3, 416, 416],
        0.05,
    );
}

/// **YOLO11n-face under the storage word `1`** (the profile `yolo-face-v1`, half-stored by default on sm_121a: item 6 of the
/// ADR-0050 amendment of 2026-12-02, a listed family's permanent solo-versus-batch test on the half road): as PP-OCRv5
/// detection, its output (the head's raw boxes and scores) differing from the `f32`-stored load's by at most 5 % of its
/// largest value.
///
/// **Mutation.** As [`ppocr_detection_half_stored_answers_alone_and_together`].
#[test]
#[ignore = "opens card 0"]
fn yolo_face_half_stored_answers_alone_and_together() {
    holds(
        "YOLO11n-face",
        "onnx/yolov11n-face/model.onnx",
        &[],
        &[1, 3, 640, 640],
        0.05,
    );
}

/// **PP-OCRv5 detection half-stored from its neck** (the ADR-0050 amendment of 2026-12-04, half storage from a Conv; the owner's decision
/// for the GB10's row): loaded with the storage word `1` from its 34th Conv, the load answers that Conv; four images in one call on four
/// seats are each the same bits as alone; every output is closer to the `f32`-stored load's than the whole-graph half load's is (the
/// backbone's values keep `f32`); and its arena lies between the two loads'.
///
/// **Mutation.** Ignore the Conv (the cut answers the whole-graph half's bits, no closer), cut at the program's first Conv (the same), or
/// answer the word without storing anything half (the bits equal the `f32` load's): an assertion fails.
#[test]
#[ignore = "opens card 0"]
fn ppocr_detection_half_stored_from_its_neck() {
    let path = "onnx/ppocrv5/ppocrv5_det.onnx";
    let Ok(file) = std::fs::read(tenta_test_models::path(path)) else {
        eprintln!("skipped: PP-OCRv5 detection is not under the test models ({path})");
        return;
    };
    let bindings = [
        ("DynamicDimension.0", 1),
        ("DynamicDimension.1", 960),
        ("DynamicDimension.2", 960),
    ];
    let hosted = Hosted::open();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let frames: Vec<HostTensor> = (0..SEATS)
        .map(|_| HostTensor {
            dtype: GRAPH_DTYPE_F32,
            dims: vec![1, 3, 960, 960],
            bytes: frame(3 * 960 * 960, &mut state),
        })
        .collect();
    let exact = answers(&hosted, &file, &bindings, (0, 0), &frames);
    let whole = answers(&hosted, &file, &bindings, (1, 0), &frames);
    let neck = answers(&hosted, &file, &bindings, (1, 34), &frames);
    hosted.close();
    assert_eq!(neck.answered, [1, 1], "storage 1 answered");
    assert_eq!(neck.answered_from, [34, 34], "the Conv answered");
    assert_eq!(whole.answered_from, [0, 0], "the whole graph answered");
    for (k, (alone, together)) in neck.alone.iter().zip(&neck.together).enumerate() {
        assert!(
            alone == together,
            "image {k} differs between alone and together"
        );
    }
    for (k, ((cut, half), exact)) in neck
        .alone
        .iter()
        .zip(&whole.alone)
        .zip(&exact.alone)
        .enumerate()
    {
        assert!(cut != exact, "image {k}: the neck's values round");
        for (port, ((c, h), e)) in cut.iter().zip(half).zip(exact).enumerate() {
            let (from_neck, _, finite) = widest(c, e);
            let (from_start, _, _) = widest(h, e);
            eprintln!(
                "image {k} output {port}: largest difference against f32, from the neck {from_neck:e}, the whole graph {from_start:e}"
            );
            assert!(finite, "image {k} output {port} is finite");
            assert!(
                from_neck < from_start,
                "image {k} output {port}: the neck's cut is no closer to f32 ({from_neck} against {from_start})"
            );
        }
    }
    eprintln!(
        "arena a seat: f32 {}, from the neck {}, the whole graph {}",
        exact.arena, neck.arena, whole.arena
    );
    assert!(whole.arena <= neck.arena && neck.arena <= exact.arena);
}
