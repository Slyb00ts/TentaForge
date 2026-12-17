// =============================================================================
// File: mod.rs
// Description: VoxCPM2's arithmetic the same on every backend (ADR-0071): the flow's walk and mix, the prompt layout, the VAE's stream state and the rotation and time tables; the readers and the CPU oracle are the host's (tenta-voxcpm2).
// Example: let walk = tenta_tts::voxcpm2::flow::schedule(tenta_tts::voxcpm2::flow::DEFAULT_STEPS);
// =============================================================================

pub mod flow;
pub mod layout;
pub mod stream_state;
pub mod tables;
