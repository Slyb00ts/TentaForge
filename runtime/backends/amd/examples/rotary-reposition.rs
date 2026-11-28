// =============================================================================
// File: rotary-reposition.rs
// Description: Asks whether a key block computed at one position can be moved to another exactly, by rotating it through the difference, because that is the one part of non-prefix reuse that might be exact.
// Example: cargo run --release -p tenta-backend-amd --features amd --example rotary-reposition
// =============================================================================
//
// A development example. It is not in the measured binary's dependency closure and no production
// path reaches it.
//
// **The question, and why it comes before any of the rest.** Reusing a piece of a prompt that is
// not a prefix runs into two obstacles. The second — that a token's key and value in every layer
// above the first depend on the whole context before it — is a property of causal attention and has
// no exact answer. The first is position: rotary encoding rotates a key by an angle proportional to
// where the token sits, so a block computed at positions `p..q` is wrong at `r..s`.
//
// That one *might* be exact, because rotation composes: a key already rotated by `p` and then
// rotated by `r - p` is the key rotated by `r`. If that holds on this hardware in half precision,
// the position obstacle is solved by a kernel this engine already dispatches. If it does not, the
// whole line is dead and this is where it dies.
//
// The comparison is against a **fresh** rotation of the same values straight to the target
// position — not against a formula written here, which would be this file grading its own answer.

use std::io;
use tenta_backend_amd::kernels::chunk::{KV_ELEMENTS, NativePrefillEngine, ProgramShape};

const LAYERS: usize = 1;
const HIDDEN: usize = 4096;
const QUERY_HEADS: usize = 32;
const FEED_FORWARD: usize = 14_336;
const RMS_EPSILON: f32 = 1.0e-5;
const POSITIONS: usize = 512;

/// The block is moved from here to there.
const FROM: u32 = 200;
const TO: u32 = 511;

fn main() -> io::Result<()> {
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
    engine.build_rotary_table(10_000.0)?;

    // One token's worth of key elements, the same values twice.
    let values: Vec<f32> = (0..KV_ELEMENTS)
        .map(|index| ((index % 37) as f32 - 18.0) / 11.0)
        .collect();

    // The direct road: rotate straight to `TO`.
    let direct = engine.rotate_probe(&values, TO)?;
    // The two-step road: rotate to `FROM`, then by the difference.
    let staged = engine.rotate_probe(&values, FROM)?;
    let moved = engine.rotate_probe(&staged, TO - FROM)?;

    let mut worst = 0.0f32;
    let mut worst_at = 0usize;
    for (index, (left, right)) in moved.iter().zip(direct.iter()).enumerate() {
        let difference = (left - right).abs();
        if difference > worst {
            worst = difference;
            worst_at = index;
        }
    }
    println!(
        "rotary-reposition from={FROM} to={TO} elements={KV_ELEMENTS} worst_difference={worst:.6} \
         at={worst_at} direct={:.6} moved={:.6}",
        direct.get(worst_at).copied().unwrap_or(0.0),
        moved.get(worst_at).copied().unwrap_or(0.0)
    );
    let exact = moved == direct;
    println!("rotary-reposition bit_exact={exact}");
    Ok(())
}
