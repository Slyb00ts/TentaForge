// =============================================================================
// File: nano_tower_program.rs
// Description: The program list of NemoChonk Nano's vision tower (ADR-0016 amendment of 2026-12-23): its own eight programs
//              between the products, and of the text model's the quantizer, the `Q8_0` product and the FP32 product.
// Example: let module = NanoTowerKernel::Attend.build(Emitter::gfx1201())?;
// =============================================================================

//! What a program computes is said by its generator, `kernel-forge`'s `kernels::nano_tower` and `kernels::nano_int8`.

use super::{Emitter, EmitterError, NativeModule};
use crate::kernels::program::Program;

/// The bytes of the argument block of the tower's own programs, and of the widest one of the list.
const OWN_BYTES: u16 = 64;
const WIDEST_BYTES: u16 = 80;

/// **The tower's programs.**
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum NanoTowerKernel {
    /// The norm of the stream behind an update, into token tiles; into FP32 rows.
    Norm,
    NormRows,
    /// Sums to the panels of query, key and value.
    Turn,
    Attend,
    /// Sums to the rows of the way back, and the tanh GELU.
    Gate,
    Gelu,
    /// Four patches to a cell, and sums to image rows.
    Merge,
    Lines,
    Quantize,
    Product,
    ExactProduct,
    /// No program of the tower and not in [`Self::ALL`]: the instructions `kernel-forge`'s wave interpreter learnt for the
    /// tower, over the operands of `fixtures/nano_tower_instructions.txt`.
    Probe,
}

impl NanoTowerKernel {
    pub(crate) const ALL: [Self; 11] = [
        Self::Norm,
        Self::NormRows,
        Self::Turn,
        Self::Attend,
        Self::Gate,
        Self::Gelu,
        Self::Merge,
        Self::Lines,
        Self::Quantize,
        Self::Product,
        Self::ExactProduct,
    ];

    /// The text model's program it is, for the three the tower borrows.
    pub(crate) const fn shared(self) -> Option<Program> {
        match self {
            Self::Quantize => Some(Program::NanoInt16Quantize),
            Self::Product => Some(Program::NanoInt16Q8),
            Self::ExactProduct => Some(Program::NanoProductTiles),
            _ => None,
        }
    }

    pub(crate) const fn index(self) -> usize {
        self as usize
    }

    /// The norm's group is eight waves, whose sums of squares meet in the group's memory.
    pub(crate) const fn threads(self) -> u16 {
        match (self, self.shared()) {
            (_, Some(program)) => program.threads(),
            (Self::Norm | Self::NormRows, None) => 256,
            _ => 32,
        }
    }

    pub(crate) const fn kernarg_bytes(self) -> u16 {
        match self {
            Self::Quantize | Self::Product => WIDEST_BYTES,
            _ => OWN_BYTES,
        }
    }

    pub(crate) const fn group_segment(self) -> u32 {
        match (self, self.shared()) {
            (_, Some(program)) => program.group_segment(),
            (Self::Norm | Self::NormRows, None) => 512,
            _ => 0,
        }
    }

    /// The canonical source record that the manifest of one of the tower's own programs hashes.
    pub(super) fn source_ir(self) -> [u8; 24] {
        let name: &[u8; 16] = match self {
            Self::Norm => b"tf.nanotower.nrm",
            Self::NormRows => b"tf.nanotower.nrr",
            Self::Turn => b"tf.nanotower.trn",
            Self::Attend => b"tf.nanotower.att",
            Self::Gate => b"tf.nanotower.gat",
            Self::Gelu => b"tf.nanotower.gel",
            Self::Merge => b"tf.nanotower.mrg",
            Self::Lines => b"tf.nanotower.lin",
            Self::Probe => b"tf.nanotower.prb",
            Self::Quantize | Self::Product | Self::ExactProduct => b"tf.nanotower.shr",
        };
        let mut bytes = [0; 24];
        bytes[..16].copy_from_slice(name);
        bytes[16..18].copy_from_slice(&self.threads().to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes().to_le_bytes());
        bytes
    }

    /// Emits its code object.
    ///
    /// # Errors
    /// The emitter's own refusal; none is expected for a closed program.
    pub(crate) fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        match self.shared() {
            Some(program) => program.build(emitter),
            None => emitter.emit_nano_tower(self),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_program_states_its_block_and_workgroup() {
        for (at, kernel) in NanoTowerKernel::ALL.into_iter().enumerate() {
            assert_eq!(kernel.index(), at);
            assert!(kernel.kernarg_bytes() <= WIDEST_BYTES);
            let module = kernel.build(Emitter::gfx1201()).expect("a closed program");
            assert!(!module.image.is_empty(), "{kernel:?}");
        }
    }
}
