// =============================================================================
// File: mod.rs
// Description: VoxCPM2's host half, the same on every backend (ADR-0071): the flow's arithmetic, the prompt layout and the VAE's stream state; a backend supplies kernels only.
// Example: let walk = tenta_tts::voxcpm2::flow::schedule(tenta_tts::voxcpm2::flow::DEFAULT_STEPS);
// =============================================================================

pub mod flow;
pub mod layout;
pub mod stream_state;
