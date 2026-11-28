// =============================================================================
// File: vits_program.rs
// Description: The Piper VITS voice's gfx1201 programs (TF-P02-082, ABI 35 group 34) as their own list, apart from `kernels::program::Program` and its shared code buffer, with the bytes of their argument blocks, the threads of their workgroups and the local memory each declares.
// Example: VitsKernel::Conv.build(Emitter::gfx1201())
// =============================================================================

//! **Why a separate list.** As for the Whisper and the tensor-graph programs: `Program` is the one
//! code buffer every decoder engine shares, and a voice carries only these six, in a code buffer of
//! its own ([`VITS_CODE_BYTES`]) that its seal allocates. No decoder carries them.
//!
//! **Numerics.** Every program keeps single- and double-precision denormals (`0xe00f_00NN`), the
//! transcendental steps computing in IEEE binary64. The generator (`kernel-forge`'s
//! `kernels::vits`) documents each one's arguments, geometry and order of summation; the backend's
//! `kernels::piper` repeats that arithmetic on the CPU, and the card is held to it bit for bit.

use super::{Emitter, EmitterError, NativeModule};

/// Bytes one program's code object is given: the shared list's slot, so a module fits.
pub(crate) const VITS_MODULE_BYTES: u64 = crate::kernels::program::MODULE_BYTES;

/// **The per-voice code buffer**: one slot a program.
pub(crate) const VITS_CODE_BYTES: u64 = VITS_MODULE_BYTES * VitsKernel::COUNT as u64;

/// Output channels one convolution wave accumulates (`kernel-forge`'s `CONV_TILE`).
pub(crate) const VITS_CONV_TILE: u32 = 16;
/// Time steps one convolution wave covers (`CONV_STEPS`).
pub(crate) const VITS_CONV_STEPS: u32 = 64;
/// The convolutions' flag bits (`CONV_BIAS`, `CONV_RESIDUAL`, `CONV_SLOPE`).
pub(crate) const VITS_CONV_BIAS: u32 = 1;
pub(crate) const VITS_CONV_RESIDUAL: u32 = 2;
pub(crate) const VITS_CONV_SLOPE: u32 = 4;

/// The pointwise program's operations (`OP_*`).
pub(crate) const VITS_OP_ADD: u32 = 0;
pub(crate) const VITS_OP_SUB: u32 = 1;
pub(crate) const VITS_OP_RELU: u32 = 2;
/// The leaky ReLU standalone; the voice fuses it into its convolutions, so only the checks run it.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) const VITS_OP_LEAKY: u32 = 3;
pub(crate) const VITS_OP_DIVIDE: u32 = 4;
pub(crate) const VITS_OP_AFFINE: u32 = 5;
pub(crate) const VITS_OP_COPY: u32 = 6;
pub(crate) const VITS_OP_FLIP: u32 = 7;
pub(crate) const VITS_OP_EMBED: u32 = 8;
pub(crate) const VITS_OP_TANH: u32 = 9;
pub(crate) const VITS_OP_GELU: u32 = 10;
pub(crate) const VITS_OP_GATE: u32 = 11;
pub(crate) const VITS_OP_EXPAND: u32 = 12;

/// The longest token sequence and the widest head the attention holds (`ATTENTION_MAX_TOKENS`,
/// `ATTENTION_MAX_KEY_CHANNELS`), and its local memory (`ATTENTION_LDS_BYTES`).
pub(crate) const VITS_ATTENTION_MAX_TOKENS: u32 = 1024;
pub(crate) const VITS_ATTENTION_MAX_KEY_CHANNELS: u32 = 128;
pub(crate) const VITS_ATTENTION_LDS_BYTES: u32 = 4608;
const _: () = assert!(
    VITS_ATTENTION_LDS_BYTES == 4 * (VITS_ATTENTION_MAX_KEY_CHANNELS + VITS_ATTENTION_MAX_TOKENS)
);

/// Threads of a flat program's workgroup (one element, column or token a thread).
pub(crate) const VITS_FLAT_THREADS: u16 = 256;
/// Threads of a wave program's workgroup.
pub(crate) const VITS_WAVE_THREADS: u16 = 32;

/// **Every VITS program**, one realization each.
///
/// Not `#[non_exhaustive]`, for the reason `Program` gives: every match over it is exhaustive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum VitsKernel {
    /// The 1-D convolution: groups, dilation, a leaky input, a bias and a residual.
    Conv,
    /// The strided transposed 1-D convolution.
    ConvTranspose,
    /// The channel LayerNorm.
    LayerNorm,
    /// The pointwise steps, chosen by an argument word.
    Pointwise,
    /// The windowed relative-position attention of one query and one head.
    Attention,
    /// The inverse rational-quadratic spline of the duration flow.
    Spline,
}

impl VitsKernel {
    pub const COUNT: usize = 6;

    pub const ALL: [Self; Self::COUNT] = [
        Self::Conv,
        Self::ConvTranspose,
        Self::LayerNorm,
        Self::Pointwise,
        Self::Attention,
        Self::Spline,
    ];

    /// Its slot in a voice's code buffer.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Conv => 0,
            Self::ConvTranspose => 1,
            Self::LayerNorm => 2,
            Self::Pointwise => 3,
            Self::Attention => 4,
            Self::Spline => 5,
        }
    }

    /// Bytes of the argument block it reads.
    #[must_use]
    pub const fn kernarg_bytes(self) -> u16 {
        match self {
            Self::Conv | Self::ConvTranspose => 128,
            Self::LayerNorm | Self::Spline => 48,
            Self::Pointwise => 64,
            Self::Attention => 80,
        }
    }

    /// Threads of its workgroup.
    #[must_use]
    pub const fn threads(self) -> u16 {
        match self {
            Self::Conv | Self::ConvTranspose | Self::Attention => VITS_WAVE_THREADS,
            Self::LayerNorm | Self::Pointwise | Self::Spline => VITS_FLAT_THREADS,
        }
    }

    /// Local memory it declares.
    #[must_use]
    pub const fn group_segment(self) -> u32 {
        match self {
            Self::Attention => VITS_ATTENTION_LDS_BYTES,
            _ => 0,
        }
    }

    /// The canonical 24-byte source record its manifest hashes.
    #[must_use]
    pub(super) fn source_ir(self) -> [u8; 24] {
        let name = match self {
            Self::Conv => b"tf.vits.conv".as_slice(),
            Self::ConvTranspose => b"tf.vits.convt",
            Self::LayerNorm => b"tf.vits.lnorm",
            Self::Pointwise => b"tf.vits.point",
            Self::Attention => b"tf.vits.attn",
            Self::Spline => b"tf.vits.spline",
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
            Self::Conv => emitter.emit_vits_conv(),
            Self::ConvTranspose => emitter.emit_vits_conv_transpose(),
            Self::LayerNorm => emitter.emit_vits_layer_norm(),
            Self::Pointwise => emitter.emit_vits_pointwise(),
            Self::Attention => emitter.emit_vits_attention(),
            Self::Spline => emitter.emit_vits_spline(),
        }
    }
}
