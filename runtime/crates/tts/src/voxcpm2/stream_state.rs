// =============================================================================
// File: stream_state.rs
// Description: The AudioVAE decoder's stream state: every causal convolution's left context in the decoder's order, and the bytes a VoxCPM2 seat holds beside its keys and values (ADR-0071).
// Example: let floats = decoder_contexts(&VaeShape::VOXCPM2).iter().map(Context::floats).sum::<usize>();
// =============================================================================

/// The kernel width of every residual unit's dilated convolution and of the decoder's first and last convolutions.
pub const KERNEL: usize = 7;

/// The dilations of a decoder block's three residual units.
pub const DILATIONS: [usize; 3] = [1, 3, 9];

/// **The decoder's shape**, as the release declares it (`audio_vae_config`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VaeShape {
    pub latent_dim: usize,
    pub decoder_dim: usize,
    pub decoder_rates: Vec<usize>,
    /// Upstream's `depthwise` (the release's default, true): the first convolution and every residual unit's
    /// dilated one are per-channel.
    pub depthwise: bool,
}

impl VaeShape {
    /// VoxCPM2's decoder: latents of 64, 2,048 channels halving through rates 8, 6, 5, 2, 2, 2.
    #[must_use]
    pub fn voxcpm2() -> Self {
        Self {
            latent_dim: 64,
            decoder_dim: 2048,
            decoder_rates: vec![8, 6, 5, 2, 2, 2],
            depthwise: true,
        }
    }

    /// The samples one latent frame becomes: the product of the rates (1,920 for VoxCPM2).
    #[must_use]
    pub fn samples_per_frame(&self) -> usize {
        self.decoder_rates.iter().product()
    }
}

/// What one convolution keeps of its input between two chunks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ContextOf {
    /// The decoder's first convolution, on the latents.
    First,
    /// Block `block`'s transposed convolution, on its input.
    Upsample { block: usize },
    /// Block `block`'s residual unit `unit`'s dilated convolution.
    Residual { block: usize, unit: usize },
    /// The last convolution, to one channel.
    Last,
}

/// **One convolution's left context**: `frames` input frames of `channels` channels, the last ones the convolution saw,
/// kept frame-major as the decoder's activations are (`frame x channels + channel`), oldest frame first, zeros before the
/// first chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Context {
    pub of: ContextOf,
    pub channels: usize,
    pub frames: usize,
}

impl Context {
    #[must_use]
    pub const fn floats(&self) -> usize {
        self.channels * self.frames
    }
}

/// **Every left context of the decoder, in the order the decoder runs**, as upstream's `StreamingVAEDecoder` keeps them:
/// a causal convolution of kernel `k` and dilation `d` keeps `(k - 1) d` frames; a transposed convolution of kernel `2s`
/// and stride `s` keeps `(2s - 1) / s` = 1 frame; a convolution of kernel 1 keeps none.
#[must_use]
pub fn decoder_contexts(shape: &VaeShape) -> Vec<Context> {
    let mut contexts = vec![Context {
        of: ContextOf::First,
        channels: shape.latent_dim,
        frames: KERNEL - 1,
    }];
    let mut output = shape.decoder_dim;
    for (block, &rate) in shape.decoder_rates.iter().enumerate() {
        let input = shape.decoder_dim >> block;
        output = shape.decoder_dim >> (block + 1);
        contexts.push(Context {
            of: ContextOf::Upsample { block },
            channels: input,
            frames: (2 * rate - 1) / rate,
        });
        for (unit, dilation) in DILATIONS.into_iter().enumerate() {
            contexts.push(Context {
                of: ContextOf::Residual { block, unit },
                channels: output,
                frames: (KERNEL - 1) * dilation,
            });
        }
    }
    contexts.push(Context {
        of: ContextOf::Last,
        channels: output,
        frames: KERNEL - 1,
    });
    contexts
}

/// **The bytes a seat holds beside its keys and values** (`SpeechPatchesInfoRepr::stream_state_bytes`): the decoder's
/// contexts, the last patch (the next flow's condition) and both LMs' last hidden states, all `f32`.
#[must_use]
pub fn seat_state_bytes(shape: &VaeShape, patch_width: usize, lm_width: usize) -> u64 {
    let contexts: usize = decoder_contexts(shape).iter().map(Context::floats).sum();
    ((contexts + patch_width + 2 * lm_width) * std::mem::size_of::<f32>()) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voxcpm2s_decoder_keeps_its_contexts() {
        let shape = VaeShape::voxcpm2();
        let contexts = decoder_contexts(&shape);
        assert_eq!(contexts.len(), 1 + 6 * 4 + 1);
        assert_eq!(shape.samples_per_frame(), 1920);
        let floats: usize = contexts.iter().map(Context::floats).sum();
        // 64 x 6 first, 4,032 upsampling inputs, 2,016 channels x 78 residual frames, 32 x 6 last
        assert_eq!(floats, 384 + 4032 + 2016 * 78 + 192);
        assert_eq!(
            seat_state_bytes(&shape, 256, 2048),
            ((floats + 256 + 4096) * 4) as u64
        );
        assert_eq!(contexts.last().map(|context| context.channels), Some(32));
    }
}
