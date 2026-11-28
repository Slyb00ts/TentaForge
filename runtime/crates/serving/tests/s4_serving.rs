// =============================================================================
// File: s4_serving.rs
// Description: TF-P02-080 S4c2c request-owned tensor-graph payload controls: independent literal
//              frames, allocation-counted hostile bodies and the native JSON class refusal.
// Example: cargo test -p tenta-serving --features fixture --test s4_serving
// =============================================================================

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use tenta_serving::auth::PresentedCredential;
use tenta_serving::error::ServingRefusal;
use tenta_serving::request::{ServiceClass, ServingRequest};
use tenta_serving::tensor_frame::TensorFrame;
use tenta_serving::wire::read_request;
use tenta_structured_output::limits::GrammarLimits;

const EMPTY: &[u8] = include_bytes!("fixtures/tensor-frame/empty.frame");
const TYPES: &[u8] = include_bytes!("fixtures/tensor-frame/all-dtypes.frame");
const RANKS: &[u8] = include_bytes!("fixtures/tensor-frame/ranks.frame");
const ZEROS: &[u8] = include_bytes!("fixtures/tensor-frame/zero-extents.frame");
const MAXIMUM: &[u8] = include_bytes!("fixtures/tensor-frame/max-name-and-count.frame");
const PADDING: &[u8] = include_bytes!("fixtures/tensor-frame/inter-padding.frame");

thread_local! {
    static TRACK: Cell<(bool, usize, usize, usize)> = const { Cell::new((false, 0, 0, 0)) };
}

struct CountedAllocator;

unsafe impl GlobalAlloc for CountedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let pointer = unsafe { System.alloc(layout) };
        if !pointer.is_null() {
            let _ = TRACK.try_with(|track| {
                let (on, current, peak, count) = track.get();
                if on {
                    let current = current + layout.size();
                    track.set((on, current, peak.max(current), count + 1));
                }
            });
        }
        pointer
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        let _ = TRACK.try_with(|track| {
            let (on, current, peak, count) = track.get();
            if on {
                track.set((on, current.saturating_sub(layout.size()), peak, count));
            }
        });
        unsafe { System.dealloc(pointer, layout) };
    }
}

#[global_allocator]
static ALLOCATOR: CountedAllocator = CountedAllocator;

/// Runs `work` with this thread's allocations counted: (result, peak live bytes, allocations).
fn counted<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    TRACK.with(|track| track.set((true, 0, 0, 0)));
    let result = work();
    let (_, _, peak, count) = TRACK.with(|track| {
        let result = track.get();
        track.set((false, 0, 0, 0));
        result
    });
    (result, peak, count)
}

fn credential() -> PresentedCredential {
    PresentedCredential::presented("graph-request-credential")
}

/// An independent hand-written frame for the fixture catalog's model: one F32 (code 66) port of
/// shape [2], written byte by byte from ADR-0047's table rather than by the codec under test.
fn literal_fixture_model_frame() -> Vec<u8> {
    let name = b"fixture-model";
    let mut body = Vec::new();
    body.extend_from_slice(b"TFTRFRM1");
    body.extend_from_slice(&1_u32.to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.extend_from_slice(&(name.len() as u32).to_le_bytes());
    body.extend_from_slice(name);
    // 20 + 13 = 33, padded with zeros to 40.
    body.extend_from_slice(&[0; 7]);
    body.extend_from_slice(&1_u32.to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());
    // Descriptor: port 0, dtype 66, rank 1, reserved, shape [2, 0 x 7], payload length 8.
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.extend_from_slice(&66_u32.to_le_bytes());
    body.extend_from_slice(&1_u32.to_le_bytes());
    body.extend_from_slice(&0_u32.to_le_bytes());
    body.extend_from_slice(&2_u64.to_le_bytes());
    body.extend_from_slice(&[0; 56]);
    body.extend_from_slice(&8_u64.to_le_bytes());
    // Payload: -0.0 and a quiet NaN with a payload, preserved as opaque bytes.
    body.extend_from_slice(&[0, 0, 0, 128, 1, 0, 192, 127]);
    assert_eq!(body.len(), 48 + 88 + 8);
    body
}

#[test]
fn a_graph_request_owns_its_frame_and_is_named_by_it() {
    let literal = literal_fixture_model_frame();
    let mut bodies = vec![literal.clone()];
    bodies.extend(
        [EMPTY, TYPES, RANKS, ZEROS, MAXIMUM, PADDING]
            .iter()
            .map(|body| body.to_vec()),
    );
    for body in bodies {
        let expected_model = TensorFrame::decode(&body)
            .expect("an admitted literal frame")
            .model()
            .to_owned();
        let address = body.as_ptr();
        let original = body.clone();
        let credential = credential();
        let (request, peak, allocations) =
            counted(move || ServingRequest::tensor_graph(credential, body));
        let request = request.expect("a canonical frame becomes a graph request");
        // The body is moved, never copied: the only allocation is the model name, once.
        assert_eq!(
            (peak, allocations),
            (
                expected_model.len(),
                usize::from(!expected_model.is_empty())
            )
        );
        assert_eq!(request.service(), ServiceClass::TensorGraph);
        assert_eq!(request.model(), expected_model);
        assert!(request.turns().is_empty() && request.inputs().is_empty());
        let (frame, peak, allocations) = counted(|| request.tensor_frame());
        assert_eq!((peak, allocations), (0, 0));
        let frame = frame.expect("the owned frame re-admits");
        assert_eq!(
            frame,
            TensorFrame::decode(&original).expect("the same frame")
        );
        assert_eq!(frame.encoded_len(), original.len());
        for tensor in frame.tensors() {
            let start = tensor.bytes.as_ptr() as usize;
            assert!(
                start >= address as usize
                    && start + tensor.bytes.len() <= address as usize + original.len()
            );
        }
    }
    let request =
        ServingRequest::tensor_graph(credential(), literal).expect("the literal frame admits");
    assert_eq!(request.model(), "fixture-model");
    let frame = request.tensor_frame().expect("the literal frame");
    let tensor = frame.tensors().next().expect("one tensor");
    assert_eq!((tensor.port, tensor.dtype, tensor.rank), (0, 66, 1));
    assert_eq!(tensor.shape, [2, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(tensor.bytes, [0, 0, 0, 128, 1, 0, 192, 127]);
}

/// One body per structural rule, each refused as content with zero allocations.
#[test]
fn hostile_bodies_refuse_as_tensor_frame_content_without_allocating() {
    let literal = literal_fixture_model_frame();
    let edit = |offset: usize, byte: u8| {
        let mut body = literal.clone();
        body[offset] = byte;
        body
    };
    let mut hostile = vec![
        Vec::new(),
        edit(0, b'X'), // magic
        edit(8, 2),    // version 2
        edit(12, 1),   // reserved word after the version
        edit(16, 200), // name length past the body
        {
            let mut body = literal.clone();
            body[16..20].copy_from_slice(&257_u32.to_le_bytes());
            body
        }, // name length past the 256-byte bound
        edit(33, 1),   // name padding byte
        edit(40, 33),  // tensor count 33
        edit(44, 1),   // reserved word after the count
        edit(48, 1),   // port index 1 at position 0
        edit(52, 1),   // dtype code 1 (a fixed weight code)
        edit(56, 9),   // rank 9
        edit(60, 1),   // descriptor reserved word
        edit(72, 1),   // unused shape slot
        edit(128, 9),  // payload length disagrees with the shape
        edit(20, 0xff), // invalid UTF-8 in the model name
    ];
    let mut trailing = literal.clone();
    trailing.push(0);
    hostile.push(trailing);
    for end in 0..literal.len() {
        hostile.push(literal[..end].to_vec());
    }
    for (index, body) in hostile.into_iter().enumerate() {
        let credential = credential();
        let (result, peak, allocations) =
            counted(move || ServingRequest::tensor_graph(credential, body));
        assert_eq!(
            result.as_ref().err(),
            Some(&ServingRefusal::TensorFrame),
            "hostile body {index}"
        );
        assert_eq!((peak, allocations), (0, 0), "hostile body {index}");
        assert_eq!(ServingRefusal::TensorFrame.http_status(), 400);
    }
    // A legal body after all of the refusals is still admitted.
    assert!(ServingRequest::tensor_graph(credential(), literal).is_ok());
}

#[test]
fn a_graph_class_without_an_owned_frame_has_no_frame_to_offer() {
    let request = ServingRequest::encoder(
        credential(),
        ServiceClass::TensorGraph,
        "fixture-model",
        vec!["text".to_owned()],
    );
    let (frame, peak, allocations) = counted(|| request.tensor_frame());
    assert_eq!(frame.err(), Some(ServingRefusal::TensorFrame));
    assert_eq!((peak, allocations), (0, 0));
    let text = ServingRequest::generation(credential(), "fixture-model", Vec::new());
    assert_eq!(text.tensor_frame().err(), Some(ServingRefusal::TensorFrame));
}

#[test]
fn the_native_json_grammar_refuses_the_tensor_graph_class() {
    assert_eq!(
        ServiceClass::parse("tensor-graph"),
        Ok(ServiceClass::TensorGraph)
    );
    assert!(!ServiceClass::TensorGraph.is_autoregressive());
    for body in [
        r#"{"service":"tensor-graph","model":"fixture-model"}"#,
        r#"{"service":"tensor-graph","model":"fixture-model","input":["x"]}"#,
    ] {
        let refusal = read_request(body.as_bytes(), credential(), &GrammarLimits::strict())
            .expect_err("a JSON tensor graph is refused");
        assert!(
            matches!(
                refusal,
                ServingRefusal::RequestFieldWrongType {
                    field: "service",
                    ..
                }
            ),
            "{refusal:?}"
        );
        assert_eq!(refusal.http_status(), 400);
    }
    let legal = read_request(
        br#"{"service":"embedding","model":"fixture-model","input":["x"]}"#,
        credential(),
        &GrammarLimits::strict(),
    )
    .expect("an embedding body still reads");
    assert_eq!(legal.service(), ServiceClass::Embedding);
}
