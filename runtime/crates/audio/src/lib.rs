// =============================================================================
// File: lib.rs
// Description: The audio front end of speech recognition, the same on every backend: WAV decode with checked bounds, down-mix, resampling to 16 kHz and Whisper's log-mel spectrogram.
// Example: let mono = tenta_audio::to_16k_mono(&bytes, &tenta_audio::Limits::default())?;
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

//! **What this crate is.** The host half of `TF-P02-081`'s backend-neutral split
//! (`evidence/TF-P02-081/backend-neutral-contract-20261027.md` §3): everything between the bytes a
//! client uploads and the `bins x frames` matrix a backend's encoder takes. No backend implements any
//! of it, so two backends differ only where their encoders do.
//!
//! - [`wav`]: RIFF/WAVE with PCM 8/16/24/32-bit and IEEE float 32/64, checked against [`Limits`]
//!   before any sample is allocated.
//! - [`resample`]: down-mix to mono (the mean of the channels, in `f32`) and a polyphase
//!   windowed-sinc resampler to 16 kHz, computed in `f64`.
//! - [`mel`]: the log-mel spectrogram, 80 or 128 Slaney-scale bins over a 400-point window with a hop
//!   of 160, exactly as Whisper defines it.
//!
//! **Numerics.** Every stage is a function of its input samples. The transforms run in `f64` and the
//! results are rounded to `f32` once; the platform's `sin`, `cos`, `ln` and `log10` may differ in the
//! last `f64` bit between machines, and that difference is below the `f32` rounding of the outputs
//! except on a value that sits within one `f64` ulp of an `f32` rounding boundary, which the tests
//! state as a tolerance (`1e-5`), not as bit equality.

pub mod asr_window;
mod error;
pub mod mel;
pub mod resample;
pub mod wav;

pub use error::AudioError;
pub use wav::{Limits, Pcm};

/// The sample rate every speech model takes.
pub const SPEECH_SAMPLE_RATE: u32 = 16_000;

/// **Upload bytes to 16 kHz mono**: decode, down-mix, resample, under `limits`.
///
/// # Errors
///
/// Whatever [`wav::decode`] or [`resample::to_16k`] refuses.
pub fn to_16k_mono(bytes: &[u8], limits: &Limits) -> Result<Vec<f32>, AudioError> {
    let pcm = wav::decode(bytes, limits)?;
    let mono = resample::downmix(&pcm.samples, pcm.channels);
    resample::to_16k(&mono, pcm.sample_rate)
}

#[cfg(test)]
mod tests;
