// =============================================================================
// File: int4-graft-differential.rs
// Description: A span of a four-bit key cache grafted to another position, on the card, against a reference that decodes the stored row, turns it and quantizes it again — byte for byte, with the value stream held to not moving at all.
// Example: TF_CACHE_ENCODING=int4/fp8-e4m3 TENTA_WRONG_ANSWERS_ARE_FINE=1 cargo run --release -p tenta-backend-amd --features amd --example int4-graft-differential
// =============================================================================

//! **The one operation a narrow cache could not do, and why it is not a byte copy.**
//!
//! Parking and restoring a prefix move bytes and work over any row. A graft also **turns** the key
//! to the position the span moved to, and a four-bit code carries no exponent of its own: it stands
//! under a scale chosen for its block, and the turn changes what that block's largest magnitude is.
//! Writing the turned values back under the old scale would clip everything the rotation made
//! larger and waste the grid on everything it made smaller, so `Program::RotaryInt4` chooses the
//! scale again from what the turn produced.
//!
//! **That is a second lossy step**, and this file measures the one thing that has to be exact about
//! it: that the card's second quantization is the reference's second quantization.
//!
//! **The criteria, written before the run.**
//!
//! - `A` — every packed key byte of the grafted span is **byte for byte** what
//!   `encode_int4_row(rotary(decode_int4_row(stored)))` produces. Zero tolerance: both sides decode
//!   under the same block scale, turn in single precision in the same operation order, choose a
//!   scale from the same peak by the same three steps, and pick a code against the same midpoints.
//! - `B` — the value stream of the span is **unchanged**, byte for byte. A value carries no angle,
//!   and a turn that moved one would be a turn reaching a stream it has no business in.
//! - `C` — nothing outside the span moves, in either stream. A graft that lands one block early
//!   answers a plausible continuation of the wrong context.
//! - `D` — reported: how far the twice-quantized span is from the values a single quantization of
//!   the turned numbers would have held. This is what a graft costs a narrow cache and it has no
//!   counterpart in the half-precision one.

use std::io;

use tenta_backend_amd::kernels::chunk::{
    INT4_KEY_ROW_BYTES, KV_ELEMENTS, NativePrefillEngine, ProgramShape,
};
use tenta_backend_amd::memory::{MemoryBuffer, MemoryKind};
use tenta_backend_amd::submit::NativeContext;
use tenta_reference::rotary_interleaved;
use tenta_state::encoding::codec::{decode_int4_row, e4m3_from_f32, encode_int4_row};

const LAYERS: usize = 4;
const HIDDEN: usize = 4096;
const QUERY_HEADS: usize = 32;
const FEED_FORWARD: usize = 14_336;
const RMS_EPSILON: f32 = 1.0e-5;
const ROPE_BASE: f32 = 10_000.0;
/// Elements one head holds; the rotary pairs `i` with `i + 1` inside this width.
const HEAD_ELEMENTS: usize = 128;
/// The seat's extent, the span moved inside it, and where it lands. A block boundary, which
/// `graft_span` requires, and a multiple of a hundred and twenty-eight, which the packed row's copy
/// requires.
const POSITIONS: usize = 1024;
const SPAN: usize = 256;
const FROM: usize = 0;
const TO: usize = 512;

fn stir(state: &mut u32) -> f32 {
    *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    let unit = (*state >> 8) as f32 / 16_777_216.0;
    (unit - 0.5) * 2.0
}

/// One row turned by the distance the graft moves it, head by head, on the host.
fn turned(row: &[f32], distance: usize) -> io::Result<Vec<f32>> {
    let mut out = Vec::with_capacity(row.len());
    for head in 0..row.len() / HEAD_ELEMENTS {
        let source = &row[head * HEAD_ELEMENTS..(head + 1) * HEAD_ELEMENTS];
        out.extend(
            rotary_interleaved(source, distance as u32, ROPE_BASE)
                .map_err(|error| io::Error::other(format!("{error:?}")))?,
        );
    }
    Ok(out)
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
    engine.build_rotary_table(ROPE_BASE)?;

    let whole = engine.prefix_bytes(POSITIONS)?.to_allocate() as usize;
    let span_bytes = engine.prefix_bytes(SPAN)?.to_allocate() as usize;
    let key_row = INT4_KEY_ROW_BYTES;
    let value_row = span_bytes / LAYERS - key_row * SPAN;
    let value_row = value_row / SPAN;
    println!(
        "int4_graft positions={POSITIONS} span={SPAN} from={FROM} to={TO} layers={LAYERS} \
         key_row_bytes={key_row} value_row_bytes={value_row} span_bytes={span_bytes}"
    );

    // A background nothing in the span should reach, and a span whose blocks land on different
    // scales so the turn walks more than one exponent.
    let mut state = 0x0c0f_fee1u32;
    let mut background = vec![0u8; whole];
    for (index, byte) in background.iter_mut().enumerate() {
        *byte = (index % 251) as u8;
    }
    engine.restore_prefix_bytes(POSITIONS, &background)?;

    let mut rows: Vec<Vec<f32>> = Vec::with_capacity(LAYERS * SPAN);
    let mut values: Vec<Vec<f32>> = Vec::with_capacity(LAYERS * SPAN);
    let mut span = Vec::with_capacity(span_bytes);
    for _ in 0..LAYERS {
        let mut keys = Vec::new();
        let mut coded = Vec::new();
        for _ in 0..SPAN {
            let row: Vec<f32> = (0..KV_ELEMENTS)
                .map(|index| stir(&mut state) * (1.0 + (index / 32 % 7) as f32))
                .collect();
            keys.extend(encode_int4_row(&row).map_err(io::Error::other)?);
            rows.push(row);
            let value: Vec<f32> = (0..KV_ELEMENTS).map(|_| stir(&mut state)).collect();
            coded.extend(value.iter().copied().map(e4m3_from_f32));
            values.push(value);
        }
        span.extend(keys);
        span.extend(coded);
    }
    if span.len() != span_bytes {
        return Err(io::Error::other(format!(
            "the staged span is {} bytes and the engine says {span_bytes}",
            span.len()
        )));
    }

    let elapsed = engine.graft_span(FROM, TO, SPAN, &span)?;
    println!("int4_graft turned micros={}", elapsed.as_micros());

    let readback = MemoryBuffer::allocate(&context, whole as u64, MemoryKind::HostData)?;
    engine.capture_prefix(POSITIONS, &readback)?;
    let mut seen = vec![0u8; whole];
    readback.read(0, &mut seen)?;

    let distance = TO - FROM;
    let key_layer = POSITIONS * key_row;
    let value_layer = POSITIONS * value_row;
    let layer_bytes = key_layer + value_layer;
    let mut key_disagreements = 0usize;
    let mut value_moved = 0usize;
    let mut outside_moved = 0usize;
    let mut first = None;
    let mut worst_second = 0.0f32;
    for layer in 0..LAYERS {
        let key_base = layer * layer_bytes;
        let value_base = key_base + key_layer;
        for position in 0..SPAN {
            // `A` — the row the card left, against the reference's own second quantization.
            let stored =
                &span[layer * (SPAN * (key_row + value_row)) + position * key_row..][..key_row];
            let decoded = decode_int4_row(stored, KV_ELEMENTS).map_err(io::Error::other)?;
            let rotated = turned(&decoded, distance)?;
            let wanted = encode_int4_row(&rotated).map_err(io::Error::other)?;
            let at = key_base + (TO + position) * key_row;
            for (byte, (left, right)) in wanted.iter().zip(&seen[at..at + key_row]).enumerate() {
                if left != right {
                    key_disagreements += 1;
                    first.get_or_insert((layer, position, byte, *left, *right));
                }
            }
            // `D` — how far a twice-quantized row is from the turned numbers themselves.
            let twice = decode_int4_row(&wanted, KV_ELEMENTS).map_err(io::Error::other)?;
            let scale = rotated
                .iter()
                .fold(0.0f32, |held, value| held.max(value.abs()))
                .max(f32::MIN_POSITIVE);
            for (once, again) in rotated.iter().zip(&twice) {
                worst_second = worst_second.max((once - again).abs() / scale);
            }
            // `B` — the value stream of the span is untouched.
            let source =
                layer * (SPAN * (key_row + value_row)) + SPAN * key_row + position * value_row;
            let at = value_base + (TO + position) * value_row;
            value_moved += span[source..source + value_row]
                .iter()
                .zip(&seen[at..at + value_row])
                .filter(|(left, right)| left != right)
                .count();
        }
        // `C` — nothing outside the span, in either stream.
        for position in 0..POSITIONS {
            if (TO..TO + SPAN).contains(&position) {
                continue;
            }
            for (base, row) in [(key_base, key_row), (value_base, value_row)] {
                let at = base + position * row;
                outside_moved += background[at..at + row]
                    .iter()
                    .zip(&seen[at..at + row])
                    .filter(|(left, right)| left != right)
                    .count();
            }
        }
    }
    if let Some((layer, position, byte, wanted, answered)) = first {
        println!(
            "int4_graft first_disagreement layer={layer} position={position} byte={byte} \
             reference={wanted:#04x} device={answered:#04x}"
        );
    }
    println!(
        "int4_graft keys bytes={} disagreements={key_disagreements} criterion=A_zero",
        LAYERS * SPAN * key_row
    );
    println!("int4_graft values moved={value_moved} criterion=B_zero");
    println!("int4_graft outside moved={outside_moved} criterion=C_zero");
    println!("int4_graft second_quantization worst_relative={worst_second:e} criterion=D_reported");
    let failures = key_disagreements + value_moved + outside_moved;
    println!(
        "int4_graft verdict={}",
        if failures == 0 {
            "the_card_turns_and_repacks_a_span_as_the_reference_says"
        } else {
            "the_card_and_the_reference_disagree"
        }
    );
    if failures != 0 {
        return Err(io::Error::other("the grafted span is not the reference's"));
    }
    Ok(())
}
