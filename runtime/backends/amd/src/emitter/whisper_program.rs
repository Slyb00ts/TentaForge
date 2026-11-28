// =============================================================================
// File: whisper_program.rs
// Description: The Whisper engine's gfx1201 programs (TF-P02-129, ADR-0060) as their own list, apart from `kernels::program::Program` and its shared code buffer, with the bytes of their argument blocks and the local memory each declares.
// Example: WhisperKernel::Gemm4x4.build(Emitter::gfx1201())
// =============================================================================

//! **Why a separate list.** As for the tensor-graph programs: `Program` is the one code buffer every
//! decoder engine shares, and a Whisper engine carries only these ten, in a code buffer of its own
//! ([`WHISPER_CODE_BYTES`]) that its load allocates and charges. No decoder carries them. Two of
//! them, the flash attention over heads padded to 80 and the rotary by a table, are the vision
//! tower's (ADR-0065), which runs as an engine of the same kind over the same list.
//!
//! **Numerics.** Every program keeps single- and half-precision denormals (`0xe00f_00NN`, as the
//! graph programs do), so a small activation is not flushed before it is rounded to half.
//!
//! **Every program is one wave of 32 lanes a workgroup but the decoder attention**, eight waves
//! that meet at barriers; the generator
//! (`kernel-forge`'s `kernels::whisper`) documents each one's arguments, geometry and order of
//! summation.

use super::{Emitter, EmitterError, NativeModule};

/// Threads of every Whisper program's workgroup: one wave.
pub(crate) const WHISPER_THREADS: u16 = 32;

/// Bytes one program's code object is given: the shared list's slot, so a module fits.
pub(crate) const WHISPER_MODULE_BYTES: u64 = crate::kernels::program::MODULE_BYTES;

/// `k` steps of sixteen the staged decoder product loads a stage (`GEMM_DECODE_STEPS`).
pub(crate) const WHISPER_GEMM_DECODE_STEPS: u32 = 8;
/// Query tiles of sixteen one flash-attention wave holds (`FLASH_QUERY_TILES`).
pub(crate) const WHISPER_FLASH_QUERY_TILES: u32 = 2;
/// The flash attention's argument block (`FLASH_KERNARG_BYTES`).
pub(crate) const WHISPER_FLASH_KERNARG_BYTES: u16 = 64;

/// **The per-engine code buffer**: one slot a program.
pub(crate) const WHISPER_CODE_BYTES: u64 = WHISPER_MODULE_BYTES * WhisperKernel::COUNT as u64;

/// **The product's argument block** (`kernel-forge`'s `GEMM_KERNARG_BYTES`).
pub(crate) const WHISPER_GEMM_KERNARG_BYTES: u16 = 96;
/// The product's epilogue flags (`kernel-forge`'s `GEMM_GELU`, `GEMM_HALF`, `GEMM_HALF_TRANSPOSED`).
pub(crate) const WHISPER_GEMM_GELU: u32 = 1;
pub(crate) const WHISPER_GEMM_HALF: u32 = 2;
pub(crate) const WHISPER_GEMM_HALF_TRANSPOSED: u32 = 4;
/// Beside `WHISPER_GEMM_GELU`, the tanh form of GELU in place of the erf form (`GEMM_GELU_TANH`).
pub(crate) const WHISPER_GEMM_GELU_TANH: u32 = 8;
/// The padded head of the vision tower's flash attention (`FLASH_D80_HEAD_WIDTH`).
pub(crate) const WHISPER_FLASH_D80_HEAD_WIDTH: u32 = 80;
/// The rotary's padded head, its rotated pairs and its argument block (`ROTARY_HEAD_WIDTH`,
/// `ROTARY_PAIRS`, `ROTARY_KERNARG_BYTES`).
pub(crate) const WHISPER_ROTARY_HEAD_WIDTH: u32 = 80;
pub(crate) const WHISPER_ROTARY_PAIRS: u32 = 36;
pub(crate) const WHISPER_ROTARY_KERNARG_BYTES: u16 = 32;
/// The widest row the LayerNorm, the gather and the store hold (`ROW_CHUNKS` chunks of 128).
pub(crate) const WHISPER_ROW_CHUNKS: u32 = 10;
/// The most keys the softmax and the attention hold (`MAX_KEYS`).
pub(crate) const WHISPER_KEYS_HELD: u32 = 2048;
/// Waves of the decoder attention's workgroup (`ATTENTION_WAVES`).
pub(crate) const WHISPER_ATTENTION_WAVES: u32 = 8;
/// The attention's local memory (`ATTENTION_LDS_BYTES`): the probabilities, a fold a wave, a
/// maximum and a sum a wave, and a row a wave.
pub(crate) const WHISPER_ATTENTION_LDS_BYTES: u32 = 11328;
const _: () = assert!(
    WHISPER_ATTENTION_LDS_BYTES
        == 4 * WHISPER_KEYS_HELD + (128 + 8 + 256) * WHISPER_ATTENTION_WAVES
);

/// **Every Whisper program**, one realization each.
///
/// Not `#[non_exhaustive]`, for the reason `Program` gives: every match over it is exhaustive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum WhisperKernel {
    /// The product, four weight tiles by four activation tiles a wave (the encoder's).
    Gemm4x4,
    /// The product, four weight tiles by one activation tile a wave (the decoder's few rows).
    Gemm4x1,
    /// LayerNorm of a row into half precision.
    LayerNorm,
    /// The decoder's attention of a row and a head over a seat's keys and values.
    Attention,
    /// The decoder's input rows: the token embedding and the position row.
    Embed,
    /// The decoder's key and value store into a seat's cache.
    KvStore,
    /// The encoder's bidirectional attention, flash style on the matrix unit (S4).
    Flash,
    /// The product, one weight tile by one activation tile a wave, eight `k` steps a stage: the
    /// decoder's few rows, latency hidden by depth (S4).
    Gemm1x1s8,
    /// The vision tower's bidirectional attention over heads padded to 80 (ADR-0065).
    FlashD80,
    /// The vision tower's rotary by a per-row cosine and sine table, in place on half heads padded
    /// to 80 (ADR-0065).
    RotaryTable,
}

impl WhisperKernel {
    pub const COUNT: usize = 10;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Gemm4x4,
        Self::Gemm4x1,
        Self::LayerNorm,
        Self::Attention,
        Self::Embed,
        Self::KvStore,
        Self::Flash,
        Self::Gemm1x1s8,
        Self::FlashD80,
        Self::RotaryTable,
    ];

    /// Its slot in an engine's code buffer.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Gemm4x4 => 0,
            Self::Gemm4x1 => 1,
            Self::LayerNorm => 2,
            Self::Attention => 3,
            Self::Embed => 4,
            Self::KvStore => 5,
            Self::Flash => 6,
            Self::Gemm1x1s8 => 7,
            Self::FlashD80 => 8,
            Self::RotaryTable => 9,
        }
    }

    /// Bytes of the argument block it reads.
    #[must_use]
    pub const fn kernarg_bytes(self) -> u16 {
        match self {
            Self::Gemm4x4 | Self::Gemm4x1 | Self::Gemm1x1s8 => WHISPER_GEMM_KERNARG_BYTES,
            Self::LayerNorm | Self::Embed => 48,
            Self::Attention | Self::KvStore => 64,
            Self::Flash | Self::FlashD80 => WHISPER_FLASH_KERNARG_BYTES,
            Self::RotaryTable => WHISPER_ROTARY_KERNARG_BYTES,
        }
    }

    /// Threads of its workgroup: one wave, but for the decoder attention's eight.
    #[must_use]
    pub const fn threads(self) -> u16 {
        match self {
            Self::Attention => WHISPER_THREADS * WHISPER_ATTENTION_WAVES as u16,
            _ => WHISPER_THREADS,
        }
    }

    /// Local memory it declares.
    #[must_use]
    pub const fn group_segment(self) -> u32 {
        match self {
            Self::LayerNorm => 128,
            Self::Attention => WHISPER_ATTENTION_LDS_BYTES,
            Self::Gemm4x4
            | Self::Gemm4x1
            | Self::Gemm1x1s8
            | Self::Embed
            | Self::KvStore
            | Self::Flash
            | Self::FlashD80
            | Self::RotaryTable => 0,
        }
    }

    /// The canonical 24-byte source record its manifest hashes.
    #[must_use]
    pub(super) fn source_ir(self) -> [u8; 24] {
        let name = match self {
            Self::Gemm4x4 => b"tf.whisper.gemm44".as_slice(),
            Self::Gemm4x1 => b"tf.whisper.gemm41",
            Self::LayerNorm => b"tf.whisper.lnorm",
            Self::Attention => b"tf.whisper.attn",
            Self::Embed => b"tf.whisper.embed",
            Self::KvStore => b"tf.whisper.kvst",
            Self::Flash => b"tf.whisper.flash",
            Self::Gemm1x1s8 => b"tf.whisper.gemm11s8",
            Self::FlashD80 => b"tf.whisper.fla80",
            Self::RotaryTable => b"tf.whisper.rotab",
        };
        let mut bytes = [0_u8; 24];
        let length = name.len().min(16);
        bytes[..length].copy_from_slice(&name[..length]);
        bytes[16..18].copy_from_slice(&self.threads().to_le_bytes());
        bytes[18..20].copy_from_slice(&self.kernarg_bytes().to_le_bytes());
        bytes
    }

    /// Emits its code object.
    ///
    /// # Errors
    /// The emitter's own refusal; none is expected for a closed program.
    pub fn build(self, emitter: Emitter) -> Result<NativeModule, EmitterError> {
        match self {
            Self::Gemm4x4 => emitter.emit_whisper_gemm_w4x4(),
            Self::Gemm4x1 => emitter.emit_whisper_gemm_w4x1(),
            Self::LayerNorm => emitter.emit_whisper_layer_norm(),
            Self::Attention => emitter.emit_whisper_attention(),
            Self::Embed => emitter.emit_whisper_embed(),
            Self::KvStore => emitter.emit_whisper_kv_store(),
            Self::Flash => emitter.emit_whisper_flash(),
            Self::Gemm1x1s8 => emitter.emit_whisper_gemm_w1x1s8(),
            Self::FlashD80 => emitter.emit_whisper_flash_d80(),
            Self::RotaryTable => emitter.emit_whisper_rotary_table(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every program builds, fits its slot and declares the argument block it reads.**
    #[test]
    fn every_whisper_program_builds_into_its_slot() {
        for (position, kernel) in WhisperKernel::ALL.iter().enumerate() {
            assert_eq!(kernel.index(), position);
            let module = kernel.build(Emitter::gfx1201()).expect("builds");
            assert!(module.image.len() as u64 <= WHISPER_MODULE_BYTES);
            assert_eq!(module.manifest.target, "gfx1201");
        }
    }

    /// **The vision tower's programs have source records of their own**: the name is cut at
    /// sixteen bytes, so two programs whose names agree there hash as one. `Gemm4x4` and `Gemm4x1`
    /// do (`tf.whisper.gemm4`), which predates this check and is left as it is, since renaming
    /// either moves a Whisper program's manifest.
    #[test]
    fn the_vision_programs_have_source_records_of_their_own() {
        for kernel in [WhisperKernel::FlashD80, WhisperKernel::RotaryTable] {
            let same = WhisperKernel::ALL
                .iter()
                .filter(|other| other.source_ir() == kernel.source_ir())
                .count();
            assert_eq!(same, 1, "{kernel:?}");
        }
    }
}
