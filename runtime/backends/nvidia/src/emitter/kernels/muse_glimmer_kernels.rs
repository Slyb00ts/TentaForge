// =============================================================================
// File: muse_glimmer_kernels.rs
// Description: Muse Glimmer's own kernels beside the per-token INT8 product (`q4k_token_gemm`): the head's
//              multiplier, each logit times `logit_scale` by one f32 multiply after the head's product (ADR-0016
//              amendment of 2026-12-19, never folded into the weights; the soft cap stays the host's).
// Example: let scale = muse_glimmer_logit_scale_f32(Target::Sm121a)?;
// =============================================================================

//! **The head's multiplier.** The definition writes `m · (W h)`: the product's `f32` logit, then one `mul.rn.f32` by
//! `m` (`muse-glimmer.logit_scale`, 0.19611613 in the 30B), in place over the logits rows. Each element is a function of
//! itself alone, so a row's bits are the same alone and in any batch; the cap `cap · tanh(z / cap)` (20) is applied by
//! the host's picks (ABI 71), never here.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Threads of a block.
const MUSE_GLIMMER_THREADS: u32 = 256;

/// Builds `muse_glimmer_logit_scale_f32`: parameters `z, n, scale`, `z[i] = z[i] * scale` for `i < n`, one
/// `mul.rn.f32` an element, in place. Launch: [`logit_scale_launch`].
///
/// # Errors
/// Only a builder error.
pub fn muse_glimmer_logit_scale_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "muse_glimmer_logit_scale_f32")?;
    k.exact_block([MUSE_GLIMMER_THREADS, 1, 1])?;
    k.param("z", ArgKind::Ptr)?;
    k.param("n", ArgKind::U32)?;
    k.param("scale", ArgKind::F32)?;
    let (z, n, scale) = (k.ld_param("z")?, k.ld_param("n")?, k.ld_param("scale")?);
    let (tid, idx) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    let (past, off, at) = (
        k.reg(RegClass::Pred),
        k.reg(RegClass::B64),
        k.reg(RegClass::B64),
    );
    let value = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!(
        "mad.lo.u32 {idx}, {idx}, {MUSE_GLIMMER_THREADS}, {tid};"
    ));
    k.line(format!("setp.ge.u32 {past}, {idx}, {n};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mul.wide.u32 {off}, {idx}, 4;"));
    k.line(format!("add.u64 {at}, {z}, {off};"));
    k.line(format!("ld.global.f32 {value}, [{at}];"));
    k.line(format!("mul.rn.f32 {value}, {value}, {scale};"));
    k.line(format!("st.global.f32 [{at}], {value};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`muse_glimmer_logit_scale_f32`] over `n` logits; `None` for none.
#[must_use]
pub fn logit_scale_launch(n: u32) -> Option<LaunchConfig> {
    (n > 0).then_some(LaunchConfig {
        grid: [n.div_ceil(MUSE_GLIMMER_THREADS), 1, 1],
        block: [MUSE_GLIMMER_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The host's definition of one scaled logit: the product's `z` times `scale`, rounded once.
#[must_use]
pub fn logit_scale_reference(z: f32, scale: f32) -> f32 {
    z * scale
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The multiplier is one rounded multiply an element, in place**: the build is its one `mul.rn.f32` between one
    /// load and one store of the same address, so a logit is `z · m` rounded once (the reference's), never a fused or
    /// folded form.
    ///
    /// **Mutation.** Emit `mul.f32` (no rounding mode) or a second store: the counts below fail.
    #[test]
    fn the_head_multiplier_is_one_rounded_multiply_in_place() {
        for target in [Target::Sm86, Target::Sm121a] {
            let kernel = muse_glimmer_logit_scale_f32(target).expect("built");
            let ptx = kernel.image.text();
            assert_eq!(ptx.matches("mul.rn.f32").count(), 1, "{target:?}");
            assert_eq!(ptx.matches("ld.global.f32").count(), 1, "{target:?}");
            assert_eq!(ptx.matches("st.global.f32").count(), 1, "{target:?}");
        }
        assert_eq!(logit_scale_launch(0), None);
        let launch = logit_scale_launch(202_048).expect("a launch");
        assert!(launch.grid[0] * launch.block[0] >= 202_048);
        assert_eq!(logit_scale_reference(2.0, 0.196_116_13), 2.0 * 0.196_116_13);
    }
}
