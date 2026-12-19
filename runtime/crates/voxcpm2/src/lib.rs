// =============================================================================
// File: lib.rs
// Description: VoxCPM2's host side that reads files (ADR-0071): the release's shape and weights, the tokenizer, reference audio and the CPU oracle.
// Example: let oracle = tenta_voxcpm2::oracle::Oracle::load(&model_path)?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **What this crate is.** `TF-P02-082`: VoxCPM2 read from its release on the host. Every backend
//! depends on `tenta-tts`, which reaches no model format, so the readers live here: the shape and
//! the weights of the GGUF file, upstream's tokenizer with its CJK split, a reference recording at
//! 16 kHz and the CPU oracle, upstream's arithmetic in `f32` that every backend's kernels answer
//! within the bounds of `oracle::reference_tests`.

use tenta_tts::TtsRefusal;

pub mod mlx;
pub mod normalize;
pub mod oracle;
pub mod q4k_step;
pub mod reference;
pub mod resident;
pub mod served;
pub mod shape;
pub mod tokenize;
pub mod weights;

/// A reference recording as the encoder takes it: mono at 16 kHz, whatever the file's own rate
/// and channels.
pub fn reference_16k(bytes: &[u8]) -> Result<Vec<f32>, TtsRefusal> {
    tenta_audio::to_16k_mono(bytes, &tenta_audio::Limits::default())
        .map_err(|error| TtsRefusal(format!("the reference recording is refused: {error:?}")))
}
