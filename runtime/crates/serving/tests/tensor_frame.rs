// =============================================================================
// File: tensor_frame.rs
// Description: Independent literal ADR-0047 byte controls and allocation-counted hostile frames, exact transport boundary, writer failure and seeded F11.
// Example: cargo test -p tenta-serving --test tensor_frame
// =============================================================================

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::time::{Duration, Instant};
use tenta_execution_artifact::ONNX_GRAPH_TRANSPORT_BOUND;
use tenta_serving::tensor_frame::{FrameTensor, TensorFrame, TensorFrameRefusal};

const EMPTY: &[u8] = include_bytes!("fixtures/tensor-frame/empty.frame");
const TYPES: &[u8] = include_bytes!("fixtures/tensor-frame/all-dtypes.frame");
const RANKS: &[u8] = include_bytes!("fixtures/tensor-frame/ranks.frame");
const ZEROS: &[u8] = include_bytes!("fixtures/tensor-frame/zero-extents.frame");
const MAXIMUM: &[u8] = include_bytes!("fixtures/tensor-frame/max-name-and-count.frame");
const PADDING: &[u8] = include_bytes!("fixtures/tensor-frame/inter-padding.frame");
const LIMIT_HEADER: &[u8] = include_bytes!("fixtures/tensor-frame/limit-header.bin");
const FIXTURES: [&[u8]; 6] = [EMPTY, TYPES, RANKS, ZEROS, MAXIMUM, PADDING];

thread_local! {
    static TRACK: Cell<(bool, usize, usize, usize)> = const { Cell::new((false, 0, 0, 0)) };
    static FAIL_NEXT: Cell<bool> = const { Cell::new(false) };
}

struct CountedAllocator;

unsafe impl GlobalAlloc for CountedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if FAIL_NEXT
            .try_with(|fail| fail.replace(false))
            .unwrap_or(false)
        {
            return std::ptr::null_mut();
        }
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

fn counted<T>(work: impl FnOnce() -> T) -> (T, usize, usize) {
    TRACK.with(|track| track.set((true, 0, 0, 0)));
    let opened = Instant::now();
    let result = work();
    let (_, _, peak, count) = TRACK.with(|track| {
        let result = track.get();
        track.set((false, 0, 0, 0));
        result
    });
    assert!(opened.elapsed() < Duration::from_secs(2));
    (result, peak, count)
}

fn refused(body: &[u8]) {
    let (result, peak, count) = counted(|| TensorFrame::decode(body));
    assert_eq!(result, Err(TensorFrameRefusal));
    assert_eq!((peak, count), (0, 0));
}

#[test]
fn literal_frames_borrow_exact_bytes_and_have_one_canonical_encoding() {
    for body in FIXTURES {
        let (parsed, peak, allocations) = counted(|| TensorFrame::decode(body));
        assert_eq!((peak, allocations), (0, 0));
        let frame = parsed.unwrap();
        assert_eq!(frame.encoded_len(), body.len());
        for tensor in frame.tensors() {
            let start = tensor.bytes.as_ptr() as usize;
            let base = body.as_ptr() as usize;
            assert!(start >= base && start + tensor.bytes.len() <= base + body.len());
        }
        let (encoded, peak, allocations) = counted(|| frame.encode());
        assert_eq!(encoded.unwrap(), body);
        assert_eq!((peak, allocations), (body.len(), 1));
        let parts: Vec<_> = frame.tensors().copied().collect();
        let (from_parts, peak, allocations) =
            counted(|| TensorFrame::from_parts(frame.model(), &parts));
        assert_eq!((peak, allocations), (0, 0));
        assert_eq!(from_parts.unwrap().encode().unwrap(), body);
    }
    let empty = TensorFrame::decode(EMPTY).unwrap();
    assert_eq!(
        (empty.model(), empty.tensor_count(), empty.encoded_len()),
        ("", 0, 32)
    );
    let maximal = TensorFrame::decode(MAXIMUM).unwrap();
    assert_eq!(maximal.model(), format!("{}é", "x".repeat(254)));
    assert_eq!(
        (
            maximal.model().len(),
            maximal.tensor_count(),
            maximal.encoded_len()
        ),
        (256, 32, 3353)
    );
    let padded = TensorFrame::decode(PADDING).unwrap();
    assert_eq!(padded.model(), "pad");
    let payloads: Vec<_> = padded.tensors().map(|tensor| tensor.bytes).collect();
    assert_eq!(payloads, [b"abc".as_slice(), b"12345".as_slice()]);
    assert_eq!(padded.encoded_len(), 221);
}

#[test]
fn all_twelve_dtypes_preserve_signed_zero_nan_payloads_and_full_integer_ranges() {
    let frame = TensorFrame::decode(TYPES).unwrap();
    assert_eq!((frame.model(), frame.tensor_count()), ("types", 12));
    let expected: [(u32, &[u8]); 12] = [
        (66, &[0, 0, 0, 128, 69, 35, 161, 127]),
        (
            98,
            &[
                0, 0, 0, 0, 0, 0, 0, 128, 255, 255, 255, 255, 255, 255, 255, 127,
            ],
        ),
        (80, &[0, 0, 0, 128, 255, 255, 255, 127]),
        (100, &[0, 255]),
        (68, &[0, 128, 85, 125]),
        (70, &[0, 128, 165, 127]),
        (64, &[0, 0, 0, 0, 0, 0, 0, 128, 66, 0, 0, 0, 0, 0, 240, 127]),
        (82, &[128, 127]),
        (96, &[0, 128, 255, 127]),
        (102, &[0, 0, 255, 255]),
        (104, &[0, 0, 0, 0, 255, 255, 255, 255]),
        (
            106,
            &[
                0, 0, 0, 0, 0, 0, 0, 0, 255, 255, 255, 255, 255, 255, 255, 255,
            ],
        ),
    ];
    for ((index, tensor), (dtype, bytes)) in frame.tensors().enumerate().zip(expected) {
        assert_eq!(
            (tensor.port, tensor.dtype, tensor.rank),
            (index as u32, dtype, 1)
        );
        assert_eq!(tensor.shape, [2, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(tensor.bytes, bytes);
    }
    assert_eq!(frame.encode().unwrap(), TYPES);
}

#[test]
fn scalar_all_ranks_and_zero_extents_use_checked_sequential_geometry() {
    let ranks = TensorFrame::decode(RANKS).unwrap();
    assert_eq!((ranks.model(), ranks.tensor_count()), ("rank🙂", 9));
    for (rank, tensor) in ranks.tensors().enumerate() {
        assert_eq!(
            (tensor.port, tensor.dtype, tensor.rank),
            (rank as u32, 100, rank as u32)
        );
        assert_eq!(tensor.bytes, [0xa0 + rank as u8]);
        for (index, extent) in tensor.shape.iter().enumerate() {
            assert_eq!(*extent, u64::from(index < rank));
        }
    }
    let zeros = TensorFrame::decode(ZEROS).unwrap();
    assert_eq!(zeros.tensor_count(), 2);
    assert!(zeros.tensors().all(|tensor| tensor.bytes.is_empty()));
    assert_eq!(zeros.encode().unwrap(), ZEROS);
    let tensor = FrameTensor {
        port: 0,
        dtype: 66,
        rank: 3,
        shape: [u64::MAX, 2, 0, 0, 0, 0, 0, 0],
        bytes: &[],
    };
    let (result, peak, count) = counted(|| TensorFrame::from_parts("overflow", &[tensor]));
    assert_eq!(result, Err(TensorFrameRefusal));
    assert_eq!((peak, count), (0, 0));
}

#[test]
fn every_truncation_reserved_word_and_padding_byte_refuses_without_allocation() {
    for body in FIXTURES {
        for end in 0..body.len() {
            refused(&body[..end]);
        }
        for suffix in [0, 1, 255] {
            let mut extra = body.to_vec();
            extra.push(suffix);
            refused(&extra);
        }
    }
    for offset in [
        12, 13, 14, 15, 36, 37, 38, 39, 25, 26, 27, 28, 29, 30, 31, 1130, 1131, 1132, 1133, 1134,
        1135, 1140, 1141, 1142, 1143, 1148, 1149, 1150, 1151, 1170, 1171, 1172, 1173, 1174, 1175,
        1180, 1181, 1182, 1183, 1188, 1189, 1190, 1191,
    ] {
        let mut bad = TYPES.to_vec();
        bad[offset] = 1;
        refused(&bad);
    }
    for port in 0..12 {
        let descriptor = 40 + port * 88;
        for offset in descriptor + 12..descriptor + 16 {
            let mut bad = TYPES.to_vec();
            bad[offset] = 1;
            refused(&bad);
        }
        for slot in 1..8 {
            let mut bad = TYPES.to_vec();
            bad[descriptor + 16 + slot * 8] = 1;
            refused(&bad);
        }
    }
    let mut no_gap = PADDING.to_vec();
    no_gap.drain(211..216);
    refused(&no_gap);
    let mut extra_gap = PADDING.to_vec();
    extra_gap.insert(216, 0);
    refused(&extra_gap);
}

fn replace_u32(body: &[u8], offset: usize, value: u32) -> Vec<u8> {
    let mut bad = body.to_vec();
    bad[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
    bad
}

#[test]
fn counts_ports_dtypes_lengths_utf8_and_overflow_are_content_refusals() {
    for offset in 0..8 {
        let mut bad = TYPES.to_vec();
        bad[offset] ^= 0x80;
        refused(&bad);
    }
    for version in [0, 2, u32::MAX] {
        refused(&replace_u32(TYPES, 8, version));
    }
    for count in [13, 33, u32::MAX] {
        refused(&replace_u32(TYPES, 32, count));
    }
    for name_len in [256, 257, u32::MAX] {
        refused(&replace_u32(TYPES, 16, name_len));
    }
    let mut utf8 = TYPES.to_vec();
    utf8[20] = 255;
    refused(&utf8);
    for port in 0..12 {
        let descriptor = 40 + port * 88;
        for wrong in [port as u32 + 1, u32::MAX] {
            refused(&replace_u32(TYPES, descriptor, wrong));
        }
        for dtype in [0, 1, 67, 92, u32::MAX] {
            refused(&replace_u32(TYPES, descriptor + 4, dtype));
        }
        for rank in [0, 2, 9, u32::MAX] {
            refused(&replace_u32(TYPES, descriptor + 8, rank));
        }
        for length in [0_u64, 1, u64::MAX] {
            let mut bad = TYPES.to_vec();
            bad[descriptor + 80..descriptor + 88].copy_from_slice(&length.to_le_bytes());
            refused(&bad);
        }
        let mut overflow = TYPES.to_vec();
        overflow[descriptor + 16..descriptor + 24].copy_from_slice(&u64::MAX.to_le_bytes());
        refused(&overflow);
    }
    let too_long = "a".repeat(257);
    let (result, peak, count) = counted(|| TensorFrame::from_parts(&too_long, &[]));
    assert_eq!(result, Err(TensorFrameRefusal));
    assert_eq!((peak, count), (0, 0));
    let valid = FrameTensor {
        port: 0,
        dtype: 100,
        rank: 0,
        shape: [0; 8],
        bytes: &[123],
    };
    let mut rows = [valid; 33];
    for (index, row) in rows.iter_mut().enumerate() {
        row.port = index as u32;
    }
    let (result, peak, count) = counted(|| TensorFrame::from_parts("count", &rows));
    assert_eq!(result, Err(TensorFrameRefusal));
    assert_eq!((peak, count), (0, 0));
    for invalid in [
        FrameTensor { port: 1, ..valid },
        FrameTensor { dtype: 0, ..valid },
        FrameTensor {
            rank: 9,
            shape: [1; 8],
            ..valid
        },
        FrameTensor {
            bytes: &[],
            ..valid
        },
        FrameTensor {
            shape: [1; 8],
            ..valid
        },
    ] {
        let (result, peak, count) = counted(|| TensorFrame::from_parts("bad", &[invalid]));
        assert_eq!(result, Err(TensorFrameRefusal));
        assert_eq!((peak, count), (0, 0));
    }
}

#[test]
fn the_exact_existing_transport_limit_is_admitted_and_limit_plus_one_refuses() {
    let limit = ONNX_GRAPH_TRANSPORT_BOUND as usize;
    let mut body = LIMIT_HEADER.to_vec();
    body.resize(limit + 1, 0xa5);
    let (parsed, peak, count) = counted(|| TensorFrame::decode(&body[..limit]));
    assert_eq!((peak, count), (0, 0));
    let frame = parsed.unwrap();
    assert_eq!(frame.encoded_len(), limit);
    let (encoded, peak, count) = counted(|| frame.encode());
    assert!(
        encoded.unwrap() == body[..limit],
        "the exact-cap frame bytes changed"
    );
    assert_eq!((peak, count), (limit, 1));
    refused(&body);
    let payload = &body[120..];
    let part = FrameTensor {
        port: 0,
        dtype: 100,
        rank: 1,
        shape: [(payload.len() - 1) as u64, 0, 0, 0, 0, 0, 0, 0],
        bytes: &payload[..payload.len() - 1],
    };
    assert_eq!(
        TensorFrame::from_parts("", &[part]).unwrap().encoded_len(),
        limit
    );
    let excess = FrameTensor {
        shape: [payload.len() as u64, 0, 0, 0, 0, 0, 0, 0],
        bytes: payload,
        ..part
    };
    let (result, peak, count) = counted(|| TensorFrame::from_parts("", &[excess]));
    assert!(matches!(result, Err(TensorFrameRefusal)));
    assert_eq!((peak, count), (0, 0));
    println!("tensor frame limit={limit} B; borrowed read=0 B; writer peak={limit} B");
}

#[test]
fn a_writer_retains_the_raw_allocator_error_and_the_same_frame_remains_usable() {
    let frame = TensorFrame::decode(TYPES).unwrap();
    FAIL_NEXT.with(|fail| fail.set(true));
    let (result, peak, count) = counted(|| frame.encode());
    assert!(result.is_err());
    assert_eq!((peak, count), (0, 0));
    let error: std::collections::TryReserveError = result.unwrap_err();
    let source: &dyn std::error::Error = &error;
    assert!(source.to_string().contains("memory allocation failed"));
    assert_eq!(frame.encode().unwrap(), TYPES);
    assert_eq!(TensorFrame::decode(EMPTY).unwrap().encode().unwrap(), EMPTY);
}

/// A sink that accepts at most `step` bytes a call into a fixed buffer, so a vectored writer has to
/// resume part-way through a slice; it never allocates.
struct Trickle<'a> {
    into: &'a mut [u8],
    at: usize,
    step: usize,
}

impl std::io::Write for Trickle<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        let take = bytes.len().min(self.step).min(self.into.len() - self.at);
        self.into[self.at..self.at + take].copy_from_slice(&bytes[..take]);
        self.at += take;
        Ok(take)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// **S4d E3: the answer is written without building the frame.** For every literal fixture,
/// `write_after` puts a head and then exactly the fixture's bytes on the wire — through a sink
/// that takes 1, 7 or 4096 bytes a call, so the vectored stream resumes inside the head, the
/// envelope, the padding and the payloads — and allocates nothing. A sink that accepts nothing is
/// `WriteZero`, not a hang.
///
/// **Mutations.** Drop the inter-payload padding, or pad the name to the wrong boundary: a fixture
/// with padding or a name differs. Stop after one `write_vectored`: the 1-byte sink is short.
#[test]
fn a_frame_is_written_after_a_head_without_allocating() {
    let head = b"HTTP/1.1 200 OK\r\n\r\n";
    for body in FIXTURES {
        let frame = TensorFrame::decode(body).unwrap();
        for step in [1, 7, 4096] {
            let mut wire = vec![0_u8; head.len() + body.len()];
            let mut sink = Trickle {
                into: &mut wire,
                at: 0,
                step,
            };
            let (written, peak, allocations) = counted(|| frame.write_after(head, &mut sink));
            written.unwrap();
            assert_eq!((peak, allocations), (0, 0), "step {step}");
            assert_eq!(sink.at, head.len() + body.len(), "step {step}");
            assert_eq!(&wire[..head.len()], head);
            assert_eq!(&wire[head.len()..], body, "step {step}");
        }
    }
    let frame = TensorFrame::decode(PADDING).unwrap();
    let mut full: [u8; 0] = [];
    let mut stuck = Trickle {
        into: &mut full,
        at: 0,
        step: 1,
    };
    assert_eq!(
        frame.write_after(b"", &mut stuck).unwrap_err().kind(),
        std::io::ErrorKind::WriteZero
    );
}

/// **S4d E4: the model is read from the first bytes alone.** Each fixture's first
/// `min(len, 288)` bytes name its model, allocation-free; a wrong magic, version or reserved word,
/// a name past 256 bytes, a name cut short and invalid UTF-8 are content refusals.
#[test]
fn a_frame_prefix_names_its_model_before_the_rest_arrives() {
    for body in FIXTURES {
        let prefix = &body[..body.len().min(288)];
        let (model, peak, allocations) = counted(|| TensorFrame::prefix_model(prefix));
        assert_eq!((peak, allocations), (0, 0));
        assert_eq!(model, Ok(TensorFrame::decode(body).unwrap().model()));
    }
    let maximal = &MAXIMUM[..288];
    assert_eq!(
        TensorFrame::prefix_model(&maximal[..275]),
        Err(TensorFrameRefusal)
    );
    for (offset, value) in [(0, 0x5846_5446), (8, 2), (12, 1), (16, 257)] {
        let mut changed = PADDING[..PADDING.len().min(288)].to_vec();
        changed[offset..offset + 4].copy_from_slice(&u32::to_le_bytes(value));
        assert_eq!(
            TensorFrame::prefix_model(&changed),
            Err(TensorFrameRefusal),
            "offset {offset}"
        );
    }
    let mut invalid = PADDING[..PADDING.len().min(288)].to_vec();
    invalid[20] = 0xff;
    assert_eq!(TensorFrame::prefix_model(&invalid), Err(TensorFrameRefusal));
    assert_eq!(TensorFrame::prefix_model(&[]), Err(TensorFrameRefusal));
}

fn random(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn fuzz(seed: u64, iterations: usize) {
    let mut state = seed;
    let mut accepted = 0;
    for index in 0..iterations {
        let original = FIXTURES[index % FIXTURES.len()];
        let mut body = original.to_vec();
        match index % 5 {
            0 => {
                let offset = random(&mut state) as usize % body.len();
                body[offset] ^= 1 << (random(&mut state) % 8);
            }
            1 => {
                let end = random(&mut state) as usize % body.len();
                body.truncate(end);
            }
            2 => body.push(random(&mut state) as u8),
            3 => {
                for _ in 0..4 {
                    let offset = random(&mut state) as usize % body.len();
                    body[offset] = random(&mut state) as u8;
                }
            }
            _ => {}
        }
        let (result, peak, allocations) = counted(|| TensorFrame::decode(&body));
        assert_eq!((peak, allocations), (0, 0));
        if let Ok(frame) = result {
            let (encoded, peak, allocations) = counted(|| frame.encode());
            assert_eq!(encoded.unwrap(), body);
            assert_eq!((peak, allocations), (body.len(), 1));
            accepted += 1;
        }
    }
    assert!(accepted > 0);
    println!(
        "F11: seed {seed}; {iterations} frames; {accepted} accepted; reader zero allocations; writer at most body bytes"
    );
}

#[test]
fn f11_seeded_field_byte_and_truncation_mutations_preserve_canonical_cover() {
    fuzz(0x0047_2026_1008_0001, 256);
}

#[test]
#[ignore = "F11 long run; choose iterations and seed explicitly"]
fn f11_long_run() {
    let iterations = std::env::var("TENTA_FUZZ_ITERATIONS")
        .unwrap_or_else(|_| "10000".to_owned())
        .parse()
        .unwrap();
    let seed = std::env::var("TENTA_FUZZ_SEED")
        .unwrap_or_else(|_| "78203287109633".to_owned())
        .parse()
        .unwrap();
    fuzz(seed, iterations);
}
