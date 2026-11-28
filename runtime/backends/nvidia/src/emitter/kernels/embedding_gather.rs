// =============================================================================
// File: embedding_gather.rs
// Description: Token embedding gather: row `ids[r]` of a BF16 table `[vocab, w]` widened to `f32` into row `r`
//              of the output. A widening is exact, and each element is one load and one store, so a row's bits
//              depend on its id alone. An id at or above `vocab` writes a NaN row rather than reading outside
//              the table.
// Example: embedding_gather_bf16_f32(Target::Sm121a)?
// =============================================================================

//! **Launch**: block `(256, 1, 1)`, grid `(ceil(W / 256), M, 1)`; `W` elements a row, table rows `W` apart.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The bits written for an out-of-range id (a quiet NaN).
pub const GATHER_NAN_BITS: u32 = 0x7fc0_0000;

/// Builds `embedding_gather_bf16_f32` for `target`.
///
/// # Errors
/// Only a builder error.
pub fn embedding_gather_bf16_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "embedding_gather_bf16_f32")?;
    k.exact_block([256, 1, 1])?;
    for name in ["table", "ids", "y"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["w", "vocab"] {
        k.param(name, ArgKind::U32)?;
    }
    let (table, ids, y) = (k.ld_param("table")?, k.ld_param("ids")?, k.ld_param("y")?);
    let (w, vocab) = (k.ld_param("w")?, k.ld_param("vocab")?);
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let (tid, col, row, id, bits) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (addr, out, off) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let (outside, bad_id) = (p(&mut k), p(&mut k));
    let h = k.reg(RegClass::B16);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {col}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {col}, {col}, 256, {tid};"));
    k.line(format!("mov.u32 {row}, %ctaid.y;"));
    k.line(format!("setp.ge.u32 {outside}, {col}, {w};"));
    k.line(format!("@{outside} ret;"));
    k.line(format!("mad.wide.u32 {addr}, {row}, 4, {ids};"));
    k.line(format!("ld.global.u32 {id}, [{addr}];"));
    k.line(format!("setp.ge.u32 {bad_id}, {id}, {vocab};"));
    k.line(format!("mov.b32 {bits}, {GATHER_NAN_BITS};"));
    k.line(format!("@{bad_id} bra store;"));
    // table + (id * w + col) * 2
    k.line(format!("mul.wide.u32 {off}, {id}, {w};"));
    k.line(format!("cvt.u64.u32 {addr}, {col};"));
    k.line(format!("add.u64 {off}, {off}, {addr};"));
    k.line(format!("shl.b64 {off}, {off}, 1;"));
    k.line(format!("add.u64 {addr}, {table}, {off};"));
    k.line(format!("ld.global.u16 {h}, [{addr}];"));
    k.line(format!("cvt.u32.u16 {bits}, {h};"));
    k.line(format!("shl.b32 {bits}, {bits}, 16;"));
    k.label("store")?;
    k.line(format!("mul.wide.u32 {out}, {row}, {w};"));
    k.line(format!("cvt.u64.u32 {addr}, {col};"));
    k.line(format!("add.u64 {out}, {out}, {addr};"));
    k.line(format!("shl.b64 {out}, {out}, 2;"));
    k.line(format!("add.u64 {out}, {out}, {y};"));
    k.line(format!("st.global.u32 [{out}], {bits};"));
    k.line("ret;");
    k.finish()
}

/// The launch for `rows` ids of `width` elements.
///
/// # Errors
/// `None` for zero rows or zero width, or more rows than a grid's `y` dimension holds.
#[must_use]
pub fn launch_config(rows: u32, width: u32) -> Option<LaunchConfig> {
    (rows > 0 && width > 0 && rows <= 65_535).then_some(LaunchConfig {
        grid: [width.div_ceil(256), rows, 1],
        block: [256, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The CPU reference: the BF16 elements of row `id`, widened (bits shifted left sixteen), or a NaN row.
#[must_use]
pub fn embedding_gather_reference(
    table: &[u16],
    width: usize,
    vocab: usize,
    id: usize,
) -> Vec<u32> {
    if id >= vocab {
        return vec![GATHER_NAN_BITS; width];
    }
    table[id * width..(id + 1) * width]
        .iter()
        .map(|&b| u32::from(b) << 16)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_with_an_exact_block_and_refuses_empty_launches() {
        let kernel = embedding_gather_bf16_f32(Target::Sm121a).unwrap();
        assert_eq!(kernel.descriptor.bounds.exact_block, Some([256, 1, 1]));
        assert!(launch_config(0, 5120).is_none());
        assert_eq!(launch_config(3, 5120).unwrap().grid, [20, 3, 1]);
    }

    #[test]
    fn the_reference_widens_and_marks_a_bad_id() {
        let table = [0x3f80u16, 0xc000, 0x0000, 0x8000];
        assert_eq!(
            embedding_gather_reference(&table, 2, 2, 0),
            vec![0x3f80_0000, 0xc000_0000]
        );
        assert_eq!(
            embedding_gather_reference(&table, 2, 2, 2),
            vec![GATHER_NAN_BITS; 2]
        );
    }
}
