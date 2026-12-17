// =============================================================================
// File: lib.rs
// Description: Text to speech without a backend: a Piper VITS file's weights and config, the host steps between the network's stages, a seeded noise source and the WAV writer.
// Example: let weights = tenta_tts::weights::PiperWeights::from_onnx(&bytes)?;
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

//! **What this crate is.** `TF-P02-082`: the part of speech synthesis that is the same on every
//! backend. A backend runs the network (text encoder, duration predictor, flow, vocoder); what
//! decides the lengths, draws the noise, maps phonemes to ids and writes the audio file is here.

pub mod config;
pub mod english;
pub mod german;
pub mod noise;
pub mod plan;
pub mod polish;
pub mod supertonic;
pub mod timescale;
pub mod unicode;
pub mod voxcpm2;
pub mod wav;
pub mod weights;

/// A refusal of a voice file, a config or a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TtsRefusal(pub String);

impl std::fmt::Display for TtsRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "text to speech: {}", self.0)
    }
}

impl std::error::Error for TtsRefusal {}

pub(crate) fn refuse<T>(message: impl Into<String>) -> Result<T, TtsRefusal> {
    Err(TtsRefusal(message.into()))
}

#[cfg(test)]
mod tests;
