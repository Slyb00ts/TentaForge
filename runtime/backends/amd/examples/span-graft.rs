// =============================================================================
// File: span-graft.rs
// Description: Checks that grafting a key/value span to another position lands the bytes where the addressing says it does, and times the graft, before anything at model level is asked to trust it.
// Example: cargo run --release -p tenta-backend-amd --features amd --example span-graft
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **What it decides, and what it deliberately does not.** `NativePrefillEngine::graft_span` does two
// things: it puts a span of cache at a position range it was not computed at, and it turns the keys
// through the distance. This file checks only the first — that the bytes land at the positions the
// arithmetic claims, in every layer, in key and in value, and that nothing outside the span moves.
//
// That is the half a mistake would be silent in. A graft that lands one block early answers a
// plausible continuation of the wrong context, and no model-level agreement number would say which
// of the two obstacles it had run into. The rotation's own exactness was settled separately, against
// a fresh rotation rather than a formula, in `rotary-reposition.rs`; how far a grafted span is from
// what a prefill would have produced is `ADR-0010`'s question and is measured at model level, by
// `tenta agreement`, not here.

use std::io;
use tenta_backend_amd::kernels::chunk::{KV_ELEMENTS, NativePrefillEngine, ProgramShape};
use tenta_backend_amd::kernels::gemm::{half_bits, half_value};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;
use tenta_reference::rotary_interleaved;

const LAYERS: usize = 4;
const HIDDEN: usize = 4096;
const QUERY_HEADS: usize = 32;
const FEED_FORWARD: usize = 14_336;
const RMS_EPSILON: f32 = 1.0e-5;
/// The rope base the table is built on, and the one the reference is asked for.
const ROPE_BASE: f32 = 10_000.0;
/// Elements one head holds. The rotary pairs `i` with `i + 1` inside this width.
const HEAD_ELEMENTS: usize = 128;

/// The seat's whole extent, and the span moved inside it.
const POSITIONS: usize = 1024;
const SPAN: usize = 256;
/// Where the span is grafted. A block boundary, which `graft_span` requires.
const TO: usize = 512;

/// A half whose value is a function of its own index, so a dropped or shifted range is a mismatch at
/// a named offset rather than a plausible number.
///
/// **Finite and bounded, deliberately.** A stamp that was bit patterns rather than values put
/// infinities in the span, and the reference the card is compared against refuses those before it
/// rotates anything — which is the correct refusal and not a comparison. These are the magnitudes a
/// key actually carries.
fn stamp(index: usize) -> u16 {
    let step = (index as u32).wrapping_mul(2_654_435_761) >> 20;
    half_bits((step as f32) / 1_024.0 - 2.0)
}

fn main() -> io::Result<()> {
    let context = NativeContext::open_primary()?;
    let shape = ProgramShape {
        query_heads: QUERY_HEADS,
        hidden: HIDDEN,
        kv_elements: KV_ELEMENTS,
    };
    let mut engine = NativePrefillEngine::with_cache(
        1 << 20,
        LAYERS,
        1,
        POSITIONS,
        RMS_EPSILON,
        FEED_FORWARD,
        shape,
    )?;

    // The distance the second graft turns through reads this table.
    engine.build_rotary_table(ROPE_BASE)?;

    let whole = engine.prefix_bytes(POSITIONS)?.to_allocate() as usize;
    let span_bytes = engine.prefix_bytes(SPAN)?.to_allocate() as usize;
    // Every layer holds key then value, so one layer's key block is a quarter of what the two of
    // them occupy across the two halves. Derived rather than assumed: the engine owns the row.
    let row_bytes = whole / (POSITIONS * 2 * LAYERS);
    println!(
        "span-graft positions={POSITIONS} span={SPAN} to={TO} layers={LAYERS} \
         whole_bytes={whole} span_bytes={span_bytes} row_bytes={row_bytes}"
    );

    // A seat filled with one stamp, so anything the graft touches outside its span shows up.
    let mut background = vec![0u8; whole];
    for (index, half) in background.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        half.copy_from_slice(&stamp(index).to_le_bytes());
    }
    engine.restore_prefix_bytes(POSITIONS, &background)?;

    // The span, stamped from a disjoint range so no byte of it could be mistaken for background.
    let mut span = vec![0u8; span_bytes];
    for (index, half) in span.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        half.copy_from_slice(&stamp(index + 1_000_000_000).to_le_bytes());
    }

    // Distance zero: a placement and nothing else, which is what makes this a test of addressing.
    let elapsed = engine.graft_span(TO, TO, SPAN, &span)?;
    println!("span-graft placed micros={}", elapsed.as_micros());

    let readback = MemoryBuffer::allocate(&context, whole as u64, MemoryKind::HostData)?;
    engine.capture_prefix(POSITIONS, &readback)?;
    let mut seen = vec![0u8; whole];
    readback.read(0, &mut seen)?;

    let layer_whole = POSITIONS * row_bytes;
    let layer_span = SPAN * row_bytes;
    let mut wrong_inside = 0usize;
    let mut wrong_outside = 0usize;
    let mut first: Option<(usize, usize, usize)> = None;
    for layer in 0..LAYERS {
        for half in 0..2 {
            let base = (layer * 2 + half) * layer_whole;
            let source = (layer * 2 + half) * layer_span;
            for byte in 0..layer_whole {
                let position = byte / row_bytes;
                let expected = if (TO..TO + SPAN).contains(&position) {
                    span[source + (byte - TO * row_bytes)]
                } else {
                    background[base + byte]
                };
                if seen[base + byte] == expected {
                    continue;
                }
                if (TO..TO + SPAN).contains(&position) {
                    wrong_inside += 1;
                } else {
                    wrong_outside += 1;
                }
                first.get_or_insert((layer, half, byte));
            }
        }
    }
    println!(
        "span-graft wrong_inside={wrong_inside} wrong_outside={wrong_outside} first={first:?}"
    );

    // And with a distance, which is the graft a blend actually asks for. The bytes must change —
    // a rotation that left them alone would be a rotation that never ran — and must change only
    // inside the span, in the key half, because values carry no angle.
    engine.graft_span(0, TO, SPAN, &span)?;
    engine.capture_prefix(POSITIONS, &readback)?;
    let mut turned = vec![0u8; whole];
    readback.read(0, &mut turned)?;
    let mut keys_moved = 0usize;
    let mut values_moved = 0usize;
    let mut outside_moved = 0usize;
    for layer in 0..LAYERS {
        for half in 0..2 {
            let base = (layer * 2 + half) * layer_whole;
            for byte in 0..layer_whole {
                if turned[base + byte] == seen[base + byte] {
                    continue;
                }
                let position = byte / row_bytes;
                if !(TO..TO + SPAN).contains(&position) {
                    outside_moved += 1;
                } else if half == 0 {
                    keys_moved += 1;
                } else {
                    values_moved += 1;
                }
            }
        }
    }
    println!(
        "span-graft turned keys_moved={keys_moved} values_moved={values_moved} \
         outside_moved={outside_moved}"
    );

    // **And the angle itself, against a reference that is not this file's arithmetic.**
    //
    // `tenta_reference::rotary_interleaved` is the CPU rotary the frozen contract is written
    // against. Every head of every position of the grafted span is rotated by the distance on the
    // host and compared with what the card left in the cache. The comparison is in half precision
    // because that is what the cache holds: the reference's `f32` result is narrowed the same way
    // the kernel narrows its own, so a mismatch is the kernel's and not the format's.
    let mut worst = 0.0f32;
    let mut worst_at = None;
    let heads = row_bytes / 2 / HEAD_ELEMENTS;
    for layer in 0..LAYERS {
        let key = (layer * 2) * layer_span;
        for position in 0..SPAN {
            for head in 0..heads {
                let base = key + position * row_bytes + head * HEAD_ELEMENTS * 2;
                let source: Vec<f32> = (0..HEAD_ELEMENTS)
                    .map(|element| {
                        let at = base + element * 2;
                        half_value(u16::from_le_bytes([span[at], span[at + 1]]))
                    })
                    .collect();
                let expected = rotary_interleaved(&source, TO as u32, ROPE_BASE)
                    .map_err(|error| io::Error::other(format!("{error:?}")))?;
                let seat = (layer * 2) * layer_whole
                    + (TO + position) * row_bytes
                    + head * HEAD_ELEMENTS * 2;
                for (element, want) in expected.iter().enumerate() {
                    let at = seat + element * 2;
                    let got = half_value(u16::from_le_bytes([turned[at], turned[at + 1]]));
                    let want = half_value(half_bits(*want));
                    let off = (got - want).abs();
                    if off > worst {
                        worst = off;
                        worst_at = Some((layer, position, head, element, got, want));
                    }
                }
            }
        }
    }
    println!("span-graft against_reference worst={worst:.6} at={worst_at:?}");
    Ok(())
}
