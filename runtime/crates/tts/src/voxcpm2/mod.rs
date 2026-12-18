// =============================================================================
// File: mod.rs
// Description: VoxCPM2's arithmetic the same on every backend (ADR-0071): the flow's walk and mix, the prompt layout, the VAE's stream state and the rotation and time tables; the readers and the CPU oracle are the host's (tenta-voxcpm2).
// Example: let walk = tenta_tts::voxcpm2::flow::schedule(tenta_tts::voxcpm2::flow::DEFAULT_STEPS);
// =============================================================================

pub mod flow;
pub mod layout;
pub mod stream_state;
pub mod tables;

/// **The most positions one VoxCPM2 prompt pass takes**, on every backend (ADR-0071): each sizes its prompt scratch by
/// it, and `get_speech_patches` answers it (cut to the seat's window) as `max_prompt_positions`, the most positions one
/// `prefill_speech` call holds, all its rows together (ABI 88). The window itself, `max_positions`, is the release's
/// `max_length`.
pub const MOST_PROMPT: usize = 2_048;

/// **The most patches one VoxCPM2 request speaks** (upstream's `generate(max_len=2000)`, ADR-0013 amendment of
/// 2026-12-17's table), on every backend: `get_speech_patches` answers it (cut to the window less one position) as
/// `max_patches`.
pub const MOST_PATCHES: u32 = 2_000;
