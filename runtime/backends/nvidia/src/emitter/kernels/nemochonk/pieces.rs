// =============================================================================
// File: pieces.rs
// Description: Copies pieces of one sparse layer's cache between the blocks of a card's pool and places that lie one behind another.
// Example: let launch = nano_pieces_grid(480, 3840)?;
// =============================================================================

//! The cards of a group keep every position once. A prompt's pass reads a layer whole, so each card lays its own pieces of the
//! pass's seats together, sends them on as one stretch, and takes the pieces with the pass's rows back into its pool.

use crate::emitter::kernels::nano_chain::LAYER_BLOCK;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

const PIECE_THREADS: usize = 128;
/// The bytes of a load, and the loads of a thread.
const LINE: usize = 16;
const LINES: usize = LAYER_BLOCK / (PIECE_THREADS * LINE);
const _: () = assert!(LINES * PIECE_THREADS * LINE == LAYER_BLOCK);

/// Bytes of a pair of places: a piece's block in the pool and its number in the room.
pub const PAIR: usize = 8;

/// The launch of so many pieces, whose pairs take exactly `bytes`.
#[must_use]
pub fn nano_pieces_grid(pieces: usize, bytes: usize) -> Option<LaunchConfig> {
    let grid = u32::try_from(pieces).ok().filter(|n| *n > 0)?;
    (grid < 1 << 16 && bytes == pieces * PAIR).then_some(LaunchConfig {
        grid: [grid, 1, 1],
        block: [PIECE_THREADS as u32, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Copy a piece a block. Bind the pairs, the first piece of the side that is read and the bytes from one of its places to the next,
/// those of the side that is written, and which number of a pair names the side that is read.
///
/// # Errors
/// Invalid PTX or unsupported target.
pub fn nano_pieces(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_pieces")?;
    k.exact_block([PIECE_THREADS as u32, 1, 1])?;
    k.param("pairs", ArgKind::Ptr)?;
    for side in ["from", "to"] {
        k.param(side, ArgKind::Ptr)?;
        k.param(&format!("{side}_step"), ArgKind::U32)?;
    }
    k.param("read", ArgKind::U32)?;
    let [pairs, from, to] = ["pairs", "from", "to"].map(|name| k.ld_param(name));
    let (pairs, sides) = (pairs?, [from?, to?]);
    let [from_step, to_step, read] = ["from_step", "to_step", "read"].map(|name| k.ld_param(name));
    let (steps, read) = ([from_step?, to_step?], read?);
    let [index, first, second, thread, turned] = std::array::from_fn(|_| k.reg(RegClass::B32));
    let test = k.reg(RegClass::Pred);
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.wide.u32 {pairs}, {index}, {PAIR}, {pairs};"));
    k.line(format!(
        "ld.global.v2.u32 {{{first}, {second}}}, [{pairs}];"
    ));
    k.line(format!("setp.eq.u32 {test}, {read}, 0;"));
    k.line(format!("selp.b32 {turned}, {first}, {second}, {test};"));
    k.line(format!("selp.b32 {second}, {second}, {first}, {test};"));
    k.line(format!("mov.u32 {thread}, %tid.x;"));
    for ((side, step), place) in sides.into_iter().zip(steps).zip([turned, second]) {
        k.line(format!("mad.wide.u32 {side}, {place}, {step}, {side};"));
        k.line(format!("mad.wide.u32 {side}, {thread}, {LINE}, {side};"));
    }
    let held: [[_; 4]; LINES] =
        std::array::from_fn(|_| std::array::from_fn(|_| k.reg(RegClass::B32)));
    for (i, [a, b, c, d]) in held.iter().enumerate() {
        let far = i * PIECE_THREADS * LINE;
        k.line(format!(
            "ld.global.v4.u32 {{{a}, {b}, {c}, {d}}}, [{}+{far}];",
            sides[0]
        ));
    }
    for (i, [a, b, c, d]) in held.iter().enumerate() {
        let far = i * PIECE_THREADS * LINE;
        k.line(format!(
            "st.global.v4.u32 [{}+{far}], {{{a}, {b}, {c}, {d}}};",
            sides[1]
        ));
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_has_a_block_a_piece() {
        assert_eq!(nano_pieces_grid(480, 3840).unwrap().grid, [480, 1, 1]);
        assert!(nano_pieces_grid(0, 0).is_none() && nano_pieces_grid(2, 8).is_none());
        for target in [Target::Sm86, Target::Sm121a] {
            let text = nano_pieces(target).unwrap();
            assert_eq!(text.image.text().matches("ld.global.v4").count(), LINES);
        }
    }
}
