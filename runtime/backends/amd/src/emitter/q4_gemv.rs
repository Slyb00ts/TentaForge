// =============================================================================
// File: q4_gemv.rs
// Description: Closed gfx1201 single-row Q4_K GEMV program selected by the primary emitter entry point.
// Example: Emitter::gfx1201().emit_q4_gemv()
// =============================================================================

pub(super) fn program() -> Vec<u8> {
    super::q4_gemv_wave32::program()
}
