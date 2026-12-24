// =============================================================================
// File: refusal_golden_tests.rs
// Description: The status and the group 39 record (code and detail) of every refusal this backend
//              answers, pinned to a golden table (ADR-0069 step 1: the Apple GPU answers its
//              refusals through tenta-device's refusal layer).
// Example: cargo test -p tenta-backend-apple-gpu --lib refusal_golden
// =============================================================================

//! The table was first captured from the code **before** the backend moved onto `tenta_device::plugin::refusal`
//! (d910e02e9's tree, 255 lines, SHA-256 `bd1ed3b6...b90dfa0c`); [`GOLDEN`] is what the adopted code answers (281
//! lines: seven graph rows and the graph class's shortfall were added after the capture, then the typed input and
//! streamed-arena refusals with the vision tower's own sentence, then the torn pool's `DEVICE_LOST`, then the disk
//! directory's refusal of ABI 66 group 46, then a verify's shadow shortage, `records-short`, then a step's claim the block table could not give,
//! `pool_room_short`, then VoxCPM2's and NemoChonk Nano's streamed
//! arena). No status moved. One line a case: `label<TAB>status<TAB>code<TAB>detail<TAB>display` (`-` for a refusal
//! that records nothing; the detail is the record's text, the display the error's `Display`, a graph error's its
//! `Debug`, all `{:?}`-quoted). The rows that moved, each named in
//! `evidence/TF-P02-104/apple-refusal-layer-20261119.md`: the shared word rules in place of this backend's own text
//! classifier; four refusals that recorded nothing are recorded; a `BUSY` for something still held
//! records `OTHER`; a graph error of the backend's own checks is recorded as that refusal is.

use crate::error::MetalError;
use crate::graph_host::MetalGraphError;
use crate::refusal::AppleRefusal;
use tenta_device::plugin::refusal::{BackendRefusal as _, record_of};
use tenta_device::plugin::repr::RefusalReasonRepr as Reason;
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::LeafRefusal;
use tenta_schedule::graph::GraphRefusal;

/// One Metal error of every variant.
fn metal_errors() -> Vec<MetalError> {
    vec![
        MetalError::NoDevice,
        MetalError::UnsupportedFamily {
            found: Some(3),
            minimum: 7,
        },
        MetalError::UnsupportedFamily {
            found: None,
            minimum: 7,
        },
        MetalError::NoQueue,
        MetalError::EmptyBuffer,
        MetalError::BufferTooLarge {
            requested: 9,
            maximum: 8,
        },
        MetalError::AllocationFailed { bytes: 4096 },
        MetalError::LengthMismatch {
            expected: 8,
            actual: 4,
        },
        MetalError::Compile("line 3: unknown type".to_owned()),
        MetalError::MissingFunction("gemm".to_owned()),
        MetalError::Pipeline {
            function: "gemm".to_owned(),
            reason: "no memory for the pipeline".to_owned(),
        },
        MetalError::UnsupportedSimdWidth {
            function: "gemm".to_owned(),
            width: 16,
        },
        MetalError::InvalidThreadgroup {
            requested: 2048,
            maximum: 1024,
        },
        MetalError::EmptyGrid,
        MetalError::TooManyArguments {
            count: 40,
            maximum: 31,
        },
        MetalError::InvalidInlineBytes { bytes: 5000 },
        MetalError::BufferTooSmall {
            argument: "weights",
            needed: 8,
            actual: 4,
        },
        MetalError::ParameterSize {
            function: "gemm".to_owned(),
            index: 2,
            given: 12,
            expected: 16,
        },
        MetalError::ParameterUnreflected {
            function: "gemm".to_owned(),
            index: 2,
        },
        MetalError::InvalidView {
            offset: 2,
            length: 8,
            buffer: 8,
        },
        MetalError::Execution("the GPU timed out".to_owned()),
        MetalError::MatrixUnitSelfTest {
            device: "Apple M9".to_owned(),
            case: "gemm 16x16".to_owned(),
            detail: "row 3 differs".to_owned(),
        },
        MetalError::KernelSelfTest {
            device: "Apple M9".to_owned(),
            kernel: "pick_rows_f32",
            detail: "answers row 3 wrong".to_owned(),
        },
    ]
}

/// The sentences a worded refusal is read by: one naming each code's words, the words the
/// classifiers read apart, and one whose rule word lies past the record's 256 bytes.
fn sentences() -> Vec<String> {
    let mut all: Vec<String> = [
        "nothing a rule names",
        "no memory is left for the pool",
        "the budget holds 3 bytes",
        "9 bytes exceed the window",
        "a step at position 9 does not fit a seat of 8 positions",
        "a head width of 96 is not served",
        "a head of 96 values at this width",
        "a head dimension of 96",
        "head_dim 96",
        "a width of 7 columns is not served",
        "4 rows of 7 columns is empty",
        "an encoding no kernel reads",
        "a plane of encoded storage",
        "a width under an encoding",
        "the layout of the operands is not the hand-mapped one",
        "Q2K is a format no kernel serves",
        "a quantization no kernel serves",
        "a format under an encoding",
        "a non-finite value in row 3",
        "the geometry of plane 4 is not the manifest's",
    ]
    .iter()
    .map(|sentence| (*sentence).to_owned())
    .collect();
    all.push(format!("{} memory", "a".repeat(260)));
    all.push(format!("{}é width", "b".repeat(255)));
    all
}

/// Every refusal the table walks: one of every variant (`AppleRefusal::all_shapes`), every Metal
/// error as the device's, and every worded variant over every sentence.
fn refusals() -> Vec<(String, AppleRefusal)> {
    let mut all: Vec<(String, AppleRefusal)> = AppleRefusal::all_shapes()
        .into_iter()
        .map(|refusal| ("shape".to_owned(), refusal))
        .collect();
    for error in metal_errors() {
        all.push(("device".to_owned(), AppleRefusal::Device(error)));
    }
    for (index, sentence) in sentences().into_iter().enumerate() {
        let fixed: &'static str = Box::leak(sentence.clone().into_boxed_str());
        for (name, refusal) in [
            (
                "shape-refused",
                AppleRefusal::Device(MetalError::InvalidShape {
                    kernel: "gemm",
                    reason: sentence.clone(),
                }),
            ),
            ("manifest", AppleRefusal::ModelManifest(sentence.clone())),
            ("tiers", AppleRefusal::WeightTiers(sentence.clone())),
            (
                "precision",
                AppleRefusal::PrecisionRefused(sentence.clone()),
            ),
            ("no-engine", AppleRefusal::NoEngine(fixed)),
            ("not-computed", AppleRefusal::NotComputed(sentence.clone())),
            ("placement", AppleRefusal::PlacementUnanswered(fixed)),
        ] {
            all.push((format!("{name}:{index}"), refusal));
        }
    }
    // a voice's own bounds: its sentence is typed, so no word rule reads it
    all.push((
        "voice-refused".to_owned(),
        AppleRefusal::VoiceRefused(
            "a request of 700 ids, more than the 512 a request may hold".to_owned(),
        ),
    ));
    // the vision tower's own sentence: the word rules read its "exceed" as room, its typed refusal does not
    all.push((
        "input-refused".to_owned(),
        AppleRefusal::InputRefused(
            "image-rows-past-the-region: 4 rows held and 8 more exceed the 8 a seat holds"
                .to_owned(),
        ),
    ));
    all
}

/// Every graph error the table walks.
fn graph_errors() -> Vec<MetalGraphError> {
    let mut all = vec![
        MetalGraphError::Invalid("a port of no elements"),
        MetalGraphError::Invalid("a port that does not fit its memory"),
        MetalGraphError::Unsupported("an operation no kernel runs"),
        MetalGraphError::Unsupported("a weight encoding no kernel reads"),
        MetalGraphError::Unsupported("a width of 7 columns"),
        MetalGraphError::Unsupported("a tensor format no kernel serves"),
        MetalGraphError::Unsupported("a layout the kernels do not map"),
        MetalGraphError::Busy("the graph class is full"),
        MetalGraphError::Busy("a run holds the slot"),
        MetalGraphError::Denied,
        MetalGraphError::AlreadyReleased,
        MetalGraphError::Admission(GraphRefusal::UnknownOperation { operation: 3 }),
        MetalGraphError::Admission(GraphRefusal::NodeArity { node: 2 }),
        MetalGraphError::Admission(GraphRefusal::WeightEncoding { weight: 1 }),
        MetalGraphError::Admission(GraphRefusal::PlanCap),
        MetalGraphError::Leaf(LeafRefusal::OutsideSpan),
        MetalGraphError::Leaf(LeafRefusal::LeafMismatch),
    ];
    for refusal in [
        AppleRefusal::StillHeld(crate::refusal::AppleHandleKind::Model),
        AppleRefusal::LifecycleOutOfOrder,
        AppleRefusal::OutOfDeviceMemory {
            charged: 2,
            free: 1,
        },
        AppleRefusal::Device(MetalError::Execution("the GPU timed out".to_owned())),
        AppleRefusal::Device(MetalError::AllocationFailed { bytes: 4096 }),
        AppleRefusal::ModelAlreadyReleased,
        AppleRefusal::NotAcceptingWork(tenta_device::plugin::lifecycle::LifecyclePhase::Draining),
    ] {
        all.push(MetalGraphError::Backend(refusal));
    }
    for why in [
        "the graph class is held by other loads",
        "the weights span could not be allocated",
        "an arena could not be allocated",
        "the span is poisoned",
        "span",
        "arena",
    ] {
        all.push(MetalGraphError::Busy(why));
    }
    all
}

/// One line of the table.
fn line(label: &str, status: Status, record: Option<Reason>, display: &str) -> String {
    let record = record.map_or_else(
        || "-\t-".to_owned(),
        |record| {
            format!(
                "{}\t{:?}",
                Reason::code_name(record.code).unwrap_or("?"),
                record.text().unwrap_or("<not utf-8>")
            )
        },
    );
    format!("{label}\t{}\t{record}\t{display:?}", status.0)
}

/// The status and record of a refusal.
fn answer_of(refusal: &AppleRefusal) -> (Status, Option<Reason>) {
    (refusal.status(), record_of(refusal))
}

/// The status and record of a graph error.
fn graph_answer_of(error: &MetalGraphError) -> (Status, Option<Reason>) {
    (error.class().status(), record_of(error))
}

/// The table this build answers.
fn table() -> Vec<String> {
    let mut lines = Vec::new();
    for (label, refusal) in refusals() {
        let (status, record) = answer_of(&refusal);
        lines.push(line(&label, status, record, &refusal.to_string()));
    }
    for error in graph_errors() {
        let (status, record) = graph_answer_of(&error);
        lines.push(line("graph", status, record, &format!("{error:?}")));
    }
    lines
}

/// What this build answers, line for line (the module's doc says where it differs from the capture made before the move).
const GOLDEN: &str = r#"shape	1	-	-	"unknown backend handle"
shape	3	other	"a backend is still held"	"a backend is still held"
shape	1	-	-	"unknown device handle"
shape	3	other	"a device is still held"	"a device is still held"
shape	1	-	-	"unknown queue handle"
shape	3	other	"a queue is still held"	"a queue is still held"
shape	1	-	-	"unknown event handle"
shape	3	other	"a event is still held"	"a event is still held"
shape	1	-	-	"unknown allocation handle"
shape	3	other	"a allocation is still held"	"a allocation is still held"
shape	1	-	-	"unknown model handle"
shape	3	other	"a model is still held"	"a model is still held"
shape	1	-	-	"unknown executable handle"
shape	3	other	"a executable is still held"	"a executable is still held"
shape	5	-	-	"handle of generation 1, live generation is 2"
shape	1	-	-	"submit identity: struct size"
shape	1	-	-	"submit identity: missing intent"
shape	8	-	-	"submit identity: security context"
shape	8	-	-	"submit identity: tenant"
shape	4	-	-	"not accepting work in active"
shape	4	-	-	"not accepting work in draining"
shape	4	-	-	"not accepting work in quiesced"
shape	4	-	-	"not accepting work in released"
shape	4	-	-	"not accepting work in detached"
shape	3	other	"a Request is still outstanding"	"a Request is still outstanding"
shape	3	other	"a Lease is still outstanding"	"a Lease is still outstanding"
shape	3	other	"a Callback is still outstanding"	"a Callback is still outstanding"
shape	1	-	-	"lifecycle transition out of order"
shape	1	-	-	"malformed struct: probe"
shape	1	-	-	"a byte range outside its allocation"
shape	1	-	-	"an allocation of zero bytes"
shape	1	memory	"an allocation of 2 bytes exceeds the device maximum of 1"	"an allocation of 2 bytes exceeds the device maximum of 1"
shape	3	memory	"an allocation charged 2 bytes exceeds the 1 bytes the device's working set has free"	"an allocation charged 2 bytes exceeds the 1 bytes the device's working set has free"
shape	3	memory	"the device refused a map of 2 bytes the pool's budget had given: pool_shrunk=1"	"the device refused a map of 2 bytes the pool's budget had given: pool_shrunk=1"
shape	3	memory	"a record of 2 bytes does not fit the 1 bytes the pool's budget has free"	"a record of 2 bytes does not fit the 1 bytes the pool's budget has free"
shape	3	memory	"pool_room_short: seat 0's step through 32 needs 1 blocks and the pool lets it map 0 now landing=0 bytes_short=196608"	"pool_room_short: seat 0's step through 32 needs 1 blocks and the pool lets it map 0 now landing=0 bytes_short=196608"
shape	3	memory	"records-short bytes=2 need=shadow"	"records-short bytes=2 need=shadow"
shape	3	memory	"a load of 2 bytes does not fit the 1 bytes the device's graph class has under its cap"	"a load of 2 bytes does not fit the 1 bytes the device's graph class has under its cap"
shape	1	other	"the device refused: the system has no Metal device"	"the device refused: the system has no Metal device"
shape	3	memory	"the device refused: the device refused an allocation of 1 bytes"	"the device refused: the device refused an allocation of 1 bytes"
shape	6	other	"the device refused: the command buffer failed: probe"	"the device refused: the command buffer failed: probe"
shape	1	-	-	"every operation completes inside its call; none is in flight"
shape	1	-	-	"this backend imports no external memory"
shape	1	other	"no placement figure: probe"	"no placement figure: probe"
shape	1	other	"not computed by this backend: probe"	"not computed by this backend: probe"
shape	1	other	"the model artifact: probe"	"the model artifact: probe"
shape	1	other	"a hash that is not the hash of the bytes it names"	"a hash that is not the hash of the bytes it names"
shape	1	other	"leaf 1 of tensor probe is not the manifest's"	"leaf 1 of tensor probe is not the manifest's"
shape	1	-	-	"the load was poisoned by an earlier refusal"
shape	6	other	"the pool's block table no longer matches its map (a refused cut could not put its rows back); the model is fenced"	"the pool's block table no longer matches its map (a refused cut could not put its rows back); the model is fenced"
shape	11	-	-	"the model host reference was already released"
shape	1	other	"the disk tier: probe"	"the disk tier: probe"
shape	1	other	"the precision plan: probe"	"the precision plan: probe"
shape	1	other	"no model engine: probe"	"no model engine: probe"
shape	1	-	-	"an execute carries at least one precondition and one publication contract"
shape	1	-	-	"the executable is not bound"
shape	1	-	-	"a bind carries no exact state requirement"
shape	1	-	-	"malformed step payload: probe"
shape	1	-	-	"the execute of intent 1 was already waited on and is not run again"
shape	1	other	"not computed by this backend: probe"	"not computed by this backend: probe"
shape	1	other	"the voice refuses: probe"	"the voice refuses: probe"
shape	1	other	"the disk tier: the hybrid Metal engine was cut for an arena held in memory"	"the disk tier: the hybrid Metal engine was cut for an arena held in memory"
shape	1	other	"the disk tier: the hybrid Metal engine was cut for a streamed run and the arena names none"	"the disk tier: the hybrid Metal engine was cut for a streamed run and the arena names none"
shape	1	other	"the disk tier: the Metal encoder holds every layer in memory"	"the disk tier: the Metal encoder holds every layer in memory"
shape	1	other	"the disk tier: the Metal speech engine holds every layer in memory"	"the disk tier: the Metal speech engine holds every layer in memory"
shape	1	other	"the disk tier: the Metal VoxCPM2 engine reads every plane in place from memory"	"the disk tier: the Metal VoxCPM2 engine reads every plane in place from memory"
shape	1	other	"the disk tier: the Metal NemoChonk Nano engine reads every plane in place from memory"	"the disk tier: the Metal NemoChonk Nano engine reads every plane in place from memory"
shape	1	other	"the disk tier: a Metal vision tower reads every plane in place from memory"	"the disk tier: a Metal vision tower reads every plane in place from memory"
shape	3	memory	"an allocation charged 2 bytes exceeds the 1 bytes the device's report leaves free (the device could give more now; the host planned from the report)"	"an allocation charged 2 bytes exceeds the 1 bytes the device's report leaves free (the device could give more now; the host planned from the report)"
shape	3	other	"a transfer in flight: probe"	"a transfer in flight: probe"
shape	3	other	"a step is in flight: probe"	"a step is in flight: probe"
shape	3	other	"a step is in flight: a-prompt-pass-cut"	"a step is in flight: a-prompt-pass-cut"
shape	3	other	"a step is in flight: a-tower-pass-cut"	"a step is in flight: a-tower-pass-cut"
shape	1	other	"the disk directory: probe"	"the disk directory: probe"
device	1	other	"the device refused: the system has no Metal device"	"the device refused: the system has no Metal device"
device	1	other	"the device refused: Apple GPU family 3 is older than the minimum, family 7"	"the device refused: Apple GPU family 3 is older than the minimum, family 7"
device	1	other	"the device refused: the GPU is not an Apple GPU; family 7 is the minimum"	"the device refused: the GPU is not an Apple GPU; family 7 is the minimum"
device	1	other	"the device refused: the Metal device gave no command queue"	"the device refused: the Metal device gave no command queue"
device	1	other	"the device refused: a buffer of zero bytes was requested"	"the device refused: a buffer of zero bytes was requested"
device	1	memory	"the device refused: a buffer of 9 bytes exceeds the device maximum of 8"	"the device refused: a buffer of 9 bytes exceeds the device maximum of 8"
device	3	memory	"the device refused: the device refused an allocation of 4096 bytes"	"the device refused: the device refused an allocation of 4096 bytes"
device	1	other	"the device refused: 4 bytes were given for a buffer of 8"	"the device refused: 4 bytes were given for a buffer of 8"
device	1	other	"the device refused: the Metal source did not compile: line 3: unknown type"	"the device refused: the Metal source did not compile: line 3: unknown type"
device	1	other	"the device refused: the library has no function `gemm`"	"the device refused: the library has no function `gemm`"
device	1	other	"the device refused: no pipeline for `gemm`: no memory for the pipeline"	"the device refused: no pipeline for `gemm`: no memory for the pipeline"
device	1	other	"the device refused: `gemm` runs 16-lane SIMD groups; its kernel is written for 32"	"the device refused: `gemm` runs 16-lane SIMD groups; its kernel is written for 32"
device	1	other	"the device refused: a threadgroup of 2048 threads is outside 1..=1024"	"the device refused: a threadgroup of 2048 threads is outside 1..=1024"
device	1	other	"the device refused: a dispatch with no threadgroups"	"the device refused: a dispatch with no threadgroups"
device	1	other	"the device refused: 40 arguments exceed the 31 buffer slots"	"the device refused: 40 arguments exceed the 31 buffer slots"
device	1	other	"the device refused: 5000 inline bytes are outside 1..=4096"	"the device refused: 5000 inline bytes are outside 1..=4096"
device	1	other	"the device refused: `weights` holds 4 bytes where 8 are needed"	"the device refused: `weights` holds 4 bytes where 8 are needed"
device	1	other	"the device refused: `gemm` takes a 16-byte parameter block at index 2 and was given 12 bytes"	"the device refused: `gemm` takes a 16-byte parameter block at index 2 and was given 12 bytes"
device	1	other	"the device refused: `gemm` was given a parameter block at index 2, where the compiler reflected no buffer size, so it cannot be checked"	"the device refused: `gemm` was given a parameter block at index 2, where the compiler reflected no buffer size, so it cannot be checked"
device	1	other	"the device refused: a view of 8 bytes at offset 2 does not fit a 8-byte buffer on a four-byte boundary"	"the device refused: a view of 8 bytes at offset 2 does not fit a 8-byte buffer on a four-byte boundary"
device	6	other	"the device refused: the command buffer failed: the GPU timed out"	"the device refused: the command buffer failed: the GPU timed out"
device	1	self-test	"the device refused: the device Apple M9 is refused: its matrix-unit kernels answer gemm 16x16 wrong (row 3 differs); this backend serves M5-class (NAX) GPUs only"	"the device refused: the device Apple M9 is refused: its matrix-unit kernels answer gemm 16x16 wrong (row 3 differs); this backend serves M5-class (NAX) GPUs only"
device	1	self-test	"the device refused: the device Apple M9 is refused: its `pick_rows_f32` kernel answers row 3 wrong"	"the device refused: the device Apple M9 is refused: its `pick_rows_f32` kernel answers row 3 wrong"
shape-refused:0	1	other	"the device refused: `gemm` refuses the shape: nothing a rule names"	"the device refused: `gemm` refuses the shape: nothing a rule names"
manifest:0	1	other	"the model artifact: nothing a rule names"	"the model artifact: nothing a rule names"
tiers:0	1	other	"the disk tier: nothing a rule names"	"the disk tier: nothing a rule names"
precision:0	1	other	"the precision plan: nothing a rule names"	"the precision plan: nothing a rule names"
no-engine:0	1	other	"no model engine: nothing a rule names"	"no model engine: nothing a rule names"
not-computed:0	1	other	"not computed by this backend: nothing a rule names"	"not computed by this backend: nothing a rule names"
placement:0	1	other	"no placement figure: nothing a rule names"	"no placement figure: nothing a rule names"
shape-refused:1	1	memory	"the device refused: `gemm` refuses the shape: no memory is left for the pool"	"the device refused: `gemm` refuses the shape: no memory is left for the pool"
manifest:1	1	memory	"the model artifact: no memory is left for the pool"	"the model artifact: no memory is left for the pool"
tiers:1	1	memory	"the disk tier: no memory is left for the pool"	"the disk tier: no memory is left for the pool"
precision:1	1	memory	"the precision plan: no memory is left for the pool"	"the precision plan: no memory is left for the pool"
no-engine:1	1	memory	"no model engine: no memory is left for the pool"	"no model engine: no memory is left for the pool"
not-computed:1	1	memory	"not computed by this backend: no memory is left for the pool"	"not computed by this backend: no memory is left for the pool"
placement:1	1	other	"no placement figure: no memory is left for the pool"	"no placement figure: no memory is left for the pool"
shape-refused:2	1	memory	"the device refused: `gemm` refuses the shape: the budget holds 3 bytes"	"the device refused: `gemm` refuses the shape: the budget holds 3 bytes"
manifest:2	1	memory	"the model artifact: the budget holds 3 bytes"	"the model artifact: the budget holds 3 bytes"
tiers:2	1	memory	"the disk tier: the budget holds 3 bytes"	"the disk tier: the budget holds 3 bytes"
precision:2	1	memory	"the precision plan: the budget holds 3 bytes"	"the precision plan: the budget holds 3 bytes"
no-engine:2	1	memory	"no model engine: the budget holds 3 bytes"	"no model engine: the budget holds 3 bytes"
not-computed:2	1	memory	"not computed by this backend: the budget holds 3 bytes"	"not computed by this backend: the budget holds 3 bytes"
placement:2	1	other	"no placement figure: the budget holds 3 bytes"	"no placement figure: the budget holds 3 bytes"
shape-refused:3	1	memory	"the device refused: `gemm` refuses the shape: 9 bytes exceed the window"	"the device refused: `gemm` refuses the shape: 9 bytes exceed the window"
manifest:3	1	memory	"the model artifact: 9 bytes exceed the window"	"the model artifact: 9 bytes exceed the window"
tiers:3	1	memory	"the disk tier: 9 bytes exceed the window"	"the disk tier: 9 bytes exceed the window"
precision:3	1	memory	"the precision plan: 9 bytes exceed the window"	"the precision plan: 9 bytes exceed the window"
no-engine:3	1	memory	"no model engine: 9 bytes exceed the window"	"no model engine: 9 bytes exceed the window"
not-computed:3	1	memory	"not computed by this backend: 9 bytes exceed the window"	"not computed by this backend: 9 bytes exceed the window"
placement:3	1	other	"no placement figure: 9 bytes exceed the window"	"no placement figure: 9 bytes exceed the window"
shape-refused:4	1	memory	"the device refused: `gemm` refuses the shape: a step at position 9 does not fit a seat of 8 positions"	"the device refused: `gemm` refuses the shape: a step at position 9 does not fit a seat of 8 positions"
manifest:4	1	memory	"the model artifact: a step at position 9 does not fit a seat of 8 positions"	"the model artifact: a step at position 9 does not fit a seat of 8 positions"
tiers:4	1	memory	"the disk tier: a step at position 9 does not fit a seat of 8 positions"	"the disk tier: a step at position 9 does not fit a seat of 8 positions"
precision:4	1	memory	"the precision plan: a step at position 9 does not fit a seat of 8 positions"	"the precision plan: a step at position 9 does not fit a seat of 8 positions"
no-engine:4	1	memory	"no model engine: a step at position 9 does not fit a seat of 8 positions"	"no model engine: a step at position 9 does not fit a seat of 8 positions"
not-computed:4	1	memory	"not computed by this backend: a step at position 9 does not fit a seat of 8 positions"	"not computed by this backend: a step at position 9 does not fit a seat of 8 positions"
placement:4	1	other	"no placement figure: a step at position 9 does not fit a seat of 8 positions"	"no placement figure: a step at position 9 does not fit a seat of 8 positions"
shape-refused:5	1	head-width	"the device refused: `gemm` refuses the shape: a head width of 96 is not served"	"the device refused: `gemm` refuses the shape: a head width of 96 is not served"
manifest:5	1	head-width	"the model artifact: a head width of 96 is not served"	"the model artifact: a head width of 96 is not served"
tiers:5	1	head-width	"the disk tier: a head width of 96 is not served"	"the disk tier: a head width of 96 is not served"
precision:5	1	head-width	"the precision plan: a head width of 96 is not served"	"the precision plan: a head width of 96 is not served"
no-engine:5	1	head-width	"no model engine: a head width of 96 is not served"	"no model engine: a head width of 96 is not served"
not-computed:5	1	head-width	"not computed by this backend: a head width of 96 is not served"	"not computed by this backend: a head width of 96 is not served"
placement:5	1	other	"no placement figure: a head width of 96 is not served"	"no placement figure: a head width of 96 is not served"
shape-refused:6	1	unsupported-width	"the device refused: `gemm` refuses the shape: a head of 96 values at this width"	"the device refused: `gemm` refuses the shape: a head of 96 values at this width"
manifest:6	1	unsupported-width	"the model artifact: a head of 96 values at this width"	"the model artifact: a head of 96 values at this width"
tiers:6	1	unsupported-width	"the disk tier: a head of 96 values at this width"	"the disk tier: a head of 96 values at this width"
precision:6	1	unsupported-width	"the precision plan: a head of 96 values at this width"	"the precision plan: a head of 96 values at this width"
no-engine:6	1	unsupported-width	"no model engine: a head of 96 values at this width"	"no model engine: a head of 96 values at this width"
not-computed:6	1	unsupported-width	"not computed by this backend: a head of 96 values at this width"	"not computed by this backend: a head of 96 values at this width"
placement:6	1	other	"no placement figure: a head of 96 values at this width"	"no placement figure: a head of 96 values at this width"
shape-refused:7	1	head-width	"the device refused: `gemm` refuses the shape: a head dimension of 96"	"the device refused: `gemm` refuses the shape: a head dimension of 96"
manifest:7	1	head-width	"the model artifact: a head dimension of 96"	"the model artifact: a head dimension of 96"
tiers:7	1	head-width	"the disk tier: a head dimension of 96"	"the disk tier: a head dimension of 96"
precision:7	1	head-width	"the precision plan: a head dimension of 96"	"the precision plan: a head dimension of 96"
no-engine:7	1	head-width	"no model engine: a head dimension of 96"	"no model engine: a head dimension of 96"
not-computed:7	1	head-width	"not computed by this backend: a head dimension of 96"	"not computed by this backend: a head dimension of 96"
placement:7	1	other	"no placement figure: a head dimension of 96"	"no placement figure: a head dimension of 96"
shape-refused:8	1	head-width	"the device refused: `gemm` refuses the shape: head_dim 96"	"the device refused: `gemm` refuses the shape: head_dim 96"
manifest:8	1	head-width	"the model artifact: head_dim 96"	"the model artifact: head_dim 96"
tiers:8	1	head-width	"the disk tier: head_dim 96"	"the disk tier: head_dim 96"
precision:8	1	head-width	"the precision plan: head_dim 96"	"the precision plan: head_dim 96"
no-engine:8	1	head-width	"no model engine: head_dim 96"	"no model engine: head_dim 96"
not-computed:8	1	head-width	"not computed by this backend: head_dim 96"	"not computed by this backend: head_dim 96"
placement:8	1	other	"no placement figure: head_dim 96"	"no placement figure: head_dim 96"
shape-refused:9	1	unsupported-width	"the device refused: `gemm` refuses the shape: a width of 7 columns is not served"	"the device refused: `gemm` refuses the shape: a width of 7 columns is not served"
manifest:9	1	unsupported-width	"the model artifact: a width of 7 columns is not served"	"the model artifact: a width of 7 columns is not served"
tiers:9	1	unsupported-width	"the disk tier: a width of 7 columns is not served"	"the disk tier: a width of 7 columns is not served"
precision:9	1	unsupported-width	"the precision plan: a width of 7 columns is not served"	"the precision plan: a width of 7 columns is not served"
no-engine:9	1	unsupported-width	"no model engine: a width of 7 columns is not served"	"no model engine: a width of 7 columns is not served"
not-computed:9	1	unsupported-width	"not computed by this backend: a width of 7 columns is not served"	"not computed by this backend: a width of 7 columns is not served"
placement:9	1	other	"no placement figure: a width of 7 columns is not served"	"no placement figure: a width of 7 columns is not served"
shape-refused:10	1	other	"the device refused: `gemm` refuses the shape: 4 rows of 7 columns is empty"	"the device refused: `gemm` refuses the shape: 4 rows of 7 columns is empty"
manifest:10	1	other	"the model artifact: 4 rows of 7 columns is empty"	"the model artifact: 4 rows of 7 columns is empty"
tiers:10	1	other	"the disk tier: 4 rows of 7 columns is empty"	"the disk tier: 4 rows of 7 columns is empty"
precision:10	1	other	"the precision plan: 4 rows of 7 columns is empty"	"the precision plan: 4 rows of 7 columns is empty"
no-engine:10	1	other	"no model engine: 4 rows of 7 columns is empty"	"no model engine: 4 rows of 7 columns is empty"
not-computed:10	1	other	"not computed by this backend: 4 rows of 7 columns is empty"	"not computed by this backend: 4 rows of 7 columns is empty"
placement:10	1	other	"no placement figure: 4 rows of 7 columns is empty"	"no placement figure: 4 rows of 7 columns is empty"
shape-refused:11	1	unsupported-encoding	"the device refused: `gemm` refuses the shape: an encoding no kernel reads"	"the device refused: `gemm` refuses the shape: an encoding no kernel reads"
manifest:11	1	unsupported-encoding	"the model artifact: an encoding no kernel reads"	"the model artifact: an encoding no kernel reads"
tiers:11	1	unsupported-encoding	"the disk tier: an encoding no kernel reads"	"the disk tier: an encoding no kernel reads"
precision:11	1	unsupported-encoding	"the precision plan: an encoding no kernel reads"	"the precision plan: an encoding no kernel reads"
no-engine:11	1	unsupported-encoding	"no model engine: an encoding no kernel reads"	"no model engine: an encoding no kernel reads"
not-computed:11	1	unsupported-encoding	"not computed by this backend: an encoding no kernel reads"	"not computed by this backend: an encoding no kernel reads"
placement:11	1	other	"no placement figure: an encoding no kernel reads"	"no placement figure: an encoding no kernel reads"
shape-refused:12	1	unsupported-encoding	"the device refused: `gemm` refuses the shape: a plane of encoded storage"	"the device refused: `gemm` refuses the shape: a plane of encoded storage"
manifest:12	1	unsupported-encoding	"the model artifact: a plane of encoded storage"	"the model artifact: a plane of encoded storage"
tiers:12	1	unsupported-encoding	"the disk tier: a plane of encoded storage"	"the disk tier: a plane of encoded storage"
precision:12	1	unsupported-encoding	"the precision plan: a plane of encoded storage"	"the precision plan: a plane of encoded storage"
no-engine:12	1	unsupported-encoding	"no model engine: a plane of encoded storage"	"no model engine: a plane of encoded storage"
not-computed:12	1	unsupported-encoding	"not computed by this backend: a plane of encoded storage"	"not computed by this backend: a plane of encoded storage"
placement:12	1	other	"no placement figure: a plane of encoded storage"	"no placement figure: a plane of encoded storage"
shape-refused:13	1	unsupported-encoding	"the device refused: `gemm` refuses the shape: a width under an encoding"	"the device refused: `gemm` refuses the shape: a width under an encoding"
manifest:13	1	unsupported-encoding	"the model artifact: a width under an encoding"	"the model artifact: a width under an encoding"
tiers:13	1	unsupported-encoding	"the disk tier: a width under an encoding"	"the disk tier: a width under an encoding"
precision:13	1	unsupported-encoding	"the precision plan: a width under an encoding"	"the precision plan: a width under an encoding"
no-engine:13	1	unsupported-encoding	"no model engine: a width under an encoding"	"no model engine: a width under an encoding"
not-computed:13	1	unsupported-encoding	"not computed by this backend: a width under an encoding"	"not computed by this backend: a width under an encoding"
placement:13	1	other	"no placement figure: a width under an encoding"	"no placement figure: a width under an encoding"
shape-refused:14	1	other	"the device refused: `gemm` refuses the shape: the layout of the operands is not the hand-mapped one"	"the device refused: `gemm` refuses the shape: the layout of the operands is not the hand-mapped one"
manifest:14	1	other	"the model artifact: the layout of the operands is not the hand-mapped one"	"the model artifact: the layout of the operands is not the hand-mapped one"
tiers:14	1	other	"the disk tier: the layout of the operands is not the hand-mapped one"	"the disk tier: the layout of the operands is not the hand-mapped one"
precision:14	1	other	"the precision plan: the layout of the operands is not the hand-mapped one"	"the precision plan: the layout of the operands is not the hand-mapped one"
no-engine:14	1	other	"no model engine: the layout of the operands is not the hand-mapped one"	"no model engine: the layout of the operands is not the hand-mapped one"
not-computed:14	1	other	"not computed by this backend: the layout of the operands is not the hand-mapped one"	"not computed by this backend: the layout of the operands is not the hand-mapped one"
placement:14	1	other	"no placement figure: the layout of the operands is not the hand-mapped one"	"no placement figure: the layout of the operands is not the hand-mapped one"
shape-refused:15	1	unsupported-format	"the device refused: `gemm` refuses the shape: Q2K is a format no kernel serves"	"the device refused: `gemm` refuses the shape: Q2K is a format no kernel serves"
manifest:15	1	unsupported-format	"the model artifact: Q2K is a format no kernel serves"	"the model artifact: Q2K is a format no kernel serves"
tiers:15	1	unsupported-format	"the disk tier: Q2K is a format no kernel serves"	"the disk tier: Q2K is a format no kernel serves"
precision:15	1	unsupported-format	"the precision plan: Q2K is a format no kernel serves"	"the precision plan: Q2K is a format no kernel serves"
no-engine:15	1	unsupported-format	"no model engine: Q2K is a format no kernel serves"	"no model engine: Q2K is a format no kernel serves"
not-computed:15	1	unsupported-format	"not computed by this backend: Q2K is a format no kernel serves"	"not computed by this backend: Q2K is a format no kernel serves"
placement:15	1	other	"no placement figure: Q2K is a format no kernel serves"	"no placement figure: Q2K is a format no kernel serves"
shape-refused:16	1	unsupported-format	"the device refused: `gemm` refuses the shape: a quantization no kernel serves"	"the device refused: `gemm` refuses the shape: a quantization no kernel serves"
manifest:16	1	unsupported-format	"the model artifact: a quantization no kernel serves"	"the model artifact: a quantization no kernel serves"
tiers:16	1	unsupported-format	"the disk tier: a quantization no kernel serves"	"the disk tier: a quantization no kernel serves"
precision:16	1	unsupported-format	"the precision plan: a quantization no kernel serves"	"the precision plan: a quantization no kernel serves"
no-engine:16	1	unsupported-format	"no model engine: a quantization no kernel serves"	"no model engine: a quantization no kernel serves"
not-computed:16	1	unsupported-format	"not computed by this backend: a quantization no kernel serves"	"not computed by this backend: a quantization no kernel serves"
placement:16	1	other	"no placement figure: a quantization no kernel serves"	"no placement figure: a quantization no kernel serves"
shape-refused:17	1	unsupported-encoding	"the device refused: `gemm` refuses the shape: a format under an encoding"	"the device refused: `gemm` refuses the shape: a format under an encoding"
manifest:17	1	unsupported-encoding	"the model artifact: a format under an encoding"	"the model artifact: a format under an encoding"
tiers:17	1	unsupported-encoding	"the disk tier: a format under an encoding"	"the disk tier: a format under an encoding"
precision:17	1	unsupported-encoding	"the precision plan: a format under an encoding"	"the precision plan: a format under an encoding"
no-engine:17	1	unsupported-encoding	"no model engine: a format under an encoding"	"no model engine: a format under an encoding"
not-computed:17	1	unsupported-encoding	"not computed by this backend: a format under an encoding"	"not computed by this backend: a format under an encoding"
placement:17	1	other	"no placement figure: a format under an encoding"	"no placement figure: a format under an encoding"
shape-refused:18	1	other	"the device refused: `gemm` refuses the shape: a non-finite value in row 3"	"the device refused: `gemm` refuses the shape: a non-finite value in row 3"
manifest:18	1	other	"the model artifact: a non-finite value in row 3"	"the model artifact: a non-finite value in row 3"
tiers:18	1	other	"the disk tier: a non-finite value in row 3"	"the disk tier: a non-finite value in row 3"
precision:18	1	other	"the precision plan: a non-finite value in row 3"	"the precision plan: a non-finite value in row 3"
no-engine:18	1	other	"no model engine: a non-finite value in row 3"	"no model engine: a non-finite value in row 3"
not-computed:18	1	other	"not computed by this backend: a non-finite value in row 3"	"not computed by this backend: a non-finite value in row 3"
placement:18	1	other	"no placement figure: a non-finite value in row 3"	"no placement figure: a non-finite value in row 3"
shape-refused:19	1	other	"the device refused: `gemm` refuses the shape: the geometry of plane 4 is not the manifest's"	"the device refused: `gemm` refuses the shape: the geometry of plane 4 is not the manifest's"
manifest:19	1	other	"the model artifact: the geometry of plane 4 is not the manifest's"	"the model artifact: the geometry of plane 4 is not the manifest's"
tiers:19	1	other	"the disk tier: the geometry of plane 4 is not the manifest's"	"the disk tier: the geometry of plane 4 is not the manifest's"
precision:19	1	other	"the precision plan: the geometry of plane 4 is not the manifest's"	"the precision plan: the geometry of plane 4 is not the manifest's"
no-engine:19	1	other	"no model engine: the geometry of plane 4 is not the manifest's"	"no model engine: the geometry of plane 4 is not the manifest's"
not-computed:19	1	other	"not computed by this backend: the geometry of plane 4 is not the manifest's"	"not computed by this backend: the geometry of plane 4 is not the manifest's"
placement:19	1	other	"no placement figure: the geometry of plane 4 is not the manifest's"	"no placement figure: the geometry of plane 4 is not the manifest's"
shape-refused:20	1	memory	"the device refused: `gemm` refuses the shape: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"the device refused: `gemm` refuses the shape: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
manifest:20	1	memory	"the model artifact: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"the model artifact: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
tiers:20	1	memory	"the disk tier: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"the disk tier: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
precision:20	1	memory	"the precision plan: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"the precision plan: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
no-engine:20	1	memory	"no model engine: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"no model engine: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
not-computed:20	1	memory	"not computed by this backend: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"not computed by this backend: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
placement:20	1	other	"no placement figure: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"	"no placement figure: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa memory"
shape-refused:21	1	unsupported-width	"the device refused: `gemm` refuses the shape: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"	"the device refused: `gemm` refuses the shape: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbé width"
manifest:21	1	unsupported-width	"the model artifact: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"	"the model artifact: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbé width"
tiers:21	1	unsupported-width	"the disk tier: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"	"the disk tier: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbé width"
precision:21	1	unsupported-width	"the precision plan: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"	"the precision plan: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbé width"
no-engine:21	1	unsupported-width	"no model engine: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"	"no model engine: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbé width"
not-computed:21	1	unsupported-width	"not computed by this backend: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"	"not computed by this backend: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbé width"
placement:21	1	other	"no placement figure: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"	"no placement figure: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbé width"
voice-refused	1	other	"the voice refuses: a request of 700 ids, more than the 512 a request may hold"	"the voice refuses: a request of 700 ids, more than the 512 a request may hold"
input-refused	1	other	"not computed by this backend: image-rows-past-the-region: 4 rows held and 8 more exceed the 8 a seat holds"	"not computed by this backend: image-rows-past-the-region: 4 rows held and 8 more exceed the 8 a seat holds"
graph	1	other	"Invalid(\"a port of no elements\")"	"Invalid(\"a port of no elements\")"
graph	1	other	"Invalid(\"a port that does not fit its memory\")"	"Invalid(\"a port that does not fit its memory\")"
graph	2	other	"Unsupported(\"an operation no kernel runs\")"	"Unsupported(\"an operation no kernel runs\")"
graph	2	unsupported-encoding	"Unsupported(\"a weight encoding no kernel reads\")"	"Unsupported(\"a weight encoding no kernel reads\")"
graph	2	unsupported-width	"Unsupported(\"a width of 7 columns\")"	"Unsupported(\"a width of 7 columns\")"
graph	2	unsupported-format	"Unsupported(\"a tensor format no kernel serves\")"	"Unsupported(\"a tensor format no kernel serves\")"
graph	2	other	"Unsupported(\"a layout the kernels do not map\")"	"Unsupported(\"a layout the kernels do not map\")"
graph	3	memory	"Busy(\"the graph class is full\")"	"Busy(\"the graph class is full\")"
graph	3	other	"Busy(\"a run holds the slot\")"	"Busy(\"a run holds the slot\")"
graph	8	-	-	"Denied"
graph	11	-	-	"AlreadyReleased"
graph	2	other	"Admission(UnknownOperation { operation: 3 })"	"Admission(UnknownOperation { operation: 3 })"
graph	1	other	"Admission(NodeArity { node: 2 })"	"Admission(NodeArity { node: 2 })"
graph	2	unsupported-encoding	"Admission(WeightEncoding { weight: 1 })"	"Admission(WeightEncoding { weight: 1 })"
graph	2	other	"Admission(PlanCap)"	"Admission(PlanCap)"
graph	1	other	"Leaf(OutsideSpan)"	"Leaf(OutsideSpan)"
graph	1	other	"Leaf(LeafMismatch)"	"Leaf(LeafMismatch)"
graph	3	other	"a model is still held"	"Backend(StillHeld(Model))"
graph	1	-	-	"Backend(LifecycleOutOfOrder)"
graph	3	memory	"an allocation charged 2 bytes exceeds the 1 bytes the device's working set has free"	"Backend(OutOfDeviceMemory { charged: 2, free: 1 })"
graph	6	other	"the device refused: the command buffer failed: the GPU timed out"	"Backend(Device(Execution(\"the GPU timed out\")))"
graph	3	memory	"the device refused: the device refused an allocation of 4096 bytes"	"Backend(Device(AllocationFailed { bytes: 4096 }))"
graph	11	-	-	"Backend(ModelAlreadyReleased)"
graph	4	-	-	"Backend(NotAcceptingWork(Draining))"
graph	3	memory	"Busy(\"the graph class is held by other loads\")"	"Busy(\"the graph class is held by other loads\")"
graph	3	memory	"Busy(\"the weights span could not be allocated\")"	"Busy(\"the weights span could not be allocated\")"
graph	3	memory	"Busy(\"an arena could not be allocated\")"	"Busy(\"an arena could not be allocated\")"
graph	3	other	"Busy(\"the span is poisoned\")"	"Busy(\"the span is poisoned\")"
graph	3	other	"Busy(\"span\")"	"Busy(\"span\")"
graph	3	other	"Busy(\"arena\")"	"Busy(\"arena\")""#;

#[test]
fn every_refusal_answers_its_golden_status_and_record() {
    let answered = table();
    let golden: Vec<&str> = GOLDEN.lines().collect();
    let differs: Vec<String> = answered
        .iter()
        .enumerate()
        .filter(|(index, line)| golden.get(*index) != Some(&line.as_str()))
        .map(|(index, line)| format!("{index}: {line}\n   golden: {:?}", golden.get(index)))
        .collect();
    assert!(
        differs.is_empty() && golden.len() == answered.len(),
        "{} lines differ ({} golden, {} answered):\n{}\n--- the table this build answers ---\n{}",
        differs.len(),
        golden.len(),
        answered.len(),
        differs.join("\n"),
        answered.join("\n")
    );
}

/// **After a `BUSY` the host reads the code** (memory waits for room at the head of its queue, anything else does not):
/// every `BUSY` this backend answers records one, room as `MEMORY` and nothing else as `MEMORY`.
#[test]
fn every_busy_names_room_or_names_another_rule() {
    let room = |refusal: &AppleRefusal| {
        matches!(
            refusal,
            AppleRefusal::OutOfDeviceMemory { .. }
                | AppleRefusal::PastReportedFree { .. }
                | AppleRefusal::PoolShrunk { .. }
                | AppleRefusal::BudgetShort { .. }
                | AppleRefusal::RoomShort(_)
                | AppleRefusal::RecordsShort { .. }
                | AppleRefusal::ClassShort { .. }
                | AppleRefusal::Device(MetalError::AllocationFailed { .. })
        )
    };
    let mut seen = 0;
    for (label, refusal) in refusals() {
        let (status, record) = answer_of(&refusal);
        if status != Status::BUSY {
            continue;
        }
        seen += 1;
        let code = record.map(|record| record.code);
        let expected = if room(&refusal) {
            Reason::MEMORY
        } else {
            Reason::OTHER
        };
        assert_eq!(code, Some(expected), "{label}: {refusal}");
    }
    assert!(seen >= 14, "the table holds every BUSY shape ({seen})");
    for error in graph_errors() {
        let (status, record) = graph_answer_of(&error);
        if status != Status::BUSY {
            continue;
        }
        let room = match &error {
            MetalGraphError::Busy(why) => {
                // a poisoned span, a size no word holds and a run that holds the slot are not room
                !matches!(
                    *why,
                    "the span is poisoned" | "span" | "arena" | "a run holds the slot"
                )
            }
            MetalGraphError::Backend(refusal) => room(refusal),
            _ => false,
        };
        let expected = if room { Reason::MEMORY } else { Reason::OTHER };
        assert_eq!(
            record.map(|record| record.code),
            Some(expected),
            "{error:?}"
        );
    }
}
