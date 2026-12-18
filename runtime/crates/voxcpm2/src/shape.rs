// =============================================================================
// File: shape.rs
// Description: VoxCPM2 recognised by its own metadata (ADR-0070, ADR-0071): the four transformers' shapes, the patch, the scalar quantizer, the AudioVAE and the special tokens, read from a `voxcpm2` GGUF's keys and tensor directory.
// Example: let shape = VoxShape::of_gguf(file.header())?;
// =============================================================================

//! The file names its family (`general.architecture` = `voxcpm2`) and its keys give every size; what no
//! key names (the local encoder's and the DiT's key/value heads, the residual LM's widths, which upstream
//! copies from the base LM) is read from the tensors' own dimensions, and each tensor the oracle reads is
//! checked against the shape when it is read. Nothing is read from a checksum.

use tenta_execution_artifact::{VoxMetadata, VoxStackMetadata};
use tenta_model_formats::{GgufMetadata, MetadataArray, MetadataValue};

use tenta_tts::TtsRefusal;
use tenta_tts::voxcpm2::layout::SpecialTokens;
use tenta_tts::voxcpm2::stream_state::VaeShape;

use crate::weights::GgufTensors;

/// The family name a VoxCPM2 file declares: the `voxcpm2` profile's own.
pub const ARCHITECTURE: &str = tenta_execution_artifact::VOX_ARCHITECTURE;

/// **One MiniCPM-4 stack's shape**: pre-norm attention and SiLU-gated FFN, no residual scaling (`use_mup` off).
#[derive(Clone, Debug, PartialEq)]
pub struct StackShape {
    /// The tensor name's stem (`tslm`, `ralm`, `locenc`, `locdit`).
    pub stem: &'static str,
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    /// Whether the stack rotates its queries and keys (every stack but the residual LM).
    pub rope: bool,
}

impl StackShape {
    #[must_use]
    pub const fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }

    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// **VoxCPM2's whole shape.**
#[derive(Clone, Debug, PartialEq)]
pub struct VoxShape {
    pub base_lm: StackShape,
    pub residual_lm: StackShape,
    pub encoder: StackShape,
    pub dit: StackShape,
    pub vocab: usize,
    pub patch_frames: usize,
    pub latent_width: usize,
    pub fsq_latent: usize,
    pub fsq_scale: f32,
    pub max_length: usize,
    pub vae: VaeShape,
    pub vae_encoder_dim: usize,
    pub vae_encoder_rates: Vec<usize>,
    pub reference_rate: u32,
    pub out_rate: u32,
    pub sr_boundaries: Vec<u32>,
    pub special: SpecialTokens,
    /// The token that closes the audio (`voxcpm2.audio_end_token`), which the prompt layout never writes.
    pub audio_end: u32,
    pub inference_cfg: f32,
    /// The rotation's base: every rotating stack turns by `position / factor[i] · theta^(-2i / head_dim)`, its two
    /// halves rotated as NeoX, the factors LongRoPE's short ones ([`Self::rope_short_factors`]; a scale of one, since
    /// `max_pos` equals the original).
    pub rope_theta: f32,
    /// The base LM's LongRoPE short factors, `head_dim / 2` of them: the GGUF's `tslm.rope_short_factors` (a release's
    /// `config.json`, as the door reads it), carried in the profile's block (metadata version 12).
    pub rope_short_factors: Vec<f32>,
}

/// The tensor a `voxcpm2` GGUF stores the rotation's short factors in.
/// The tensor of the base LM's LongRoPE short factors, a GGUF's and the release door's.
pub const FACTORS: &str = "tslm.rope_short_factors";

fn refused(text: impl Into<String>) -> TtsRefusal {
    TtsRefusal(text.into())
}

struct Keys<'a, M: GgufMetadata>(&'a M);

impl<M: GgufMetadata> Keys<'_, M> {
    fn value(&self, key: &str) -> Result<&MetadataValue, TtsRefusal> {
        self.0
            .metadata(key)
            .ok_or_else(|| refused(format!("the file declares no `{key}`")))
    }

    fn unsigned(&self, key: &str) -> Result<usize, TtsRefusal> {
        match self.value(key)? {
            MetadataValue::Unsigned(value) => usize::try_from(*value).ok(),
            MetadataValue::Signed(value) => usize::try_from(*value).ok(),
            _ => None,
        }
        .ok_or_else(|| refused(format!("`{key}` is not a count")))
    }

    fn float(&self, key: &str) -> Result<f32, TtsRefusal> {
        self.value(key)?
            .as_f64()
            .map(|value| value as f32)
            .ok_or_else(|| refused(format!("`{key}` is not a number")))
    }

    fn flag(&self, key: &str) -> Result<bool, TtsRefusal> {
        match self.value(key)? {
            MetadataValue::Bool(value) => Ok(*value),
            _ => Err(refused(format!("`{key}` is not a flag"))),
        }
    }

    fn text(&self, key: &str) -> Result<&str, TtsRefusal> {
        match self.value(key)? {
            MetadataValue::String(value) => Ok(value.as_str()),
            _ => Err(refused(format!("`{key}` is not text"))),
        }
    }

    fn counts(&self, key: &str) -> Result<Vec<usize>, TtsRefusal> {
        let array = self
            .0
            .array(key)
            .ok_or_else(|| refused(format!("the file declares no `{key}`")))?;
        let values: Option<Vec<usize>> = match array {
            MetadataArray::Uint32(values) => {
                values.iter().map(|v| usize::try_from(*v).ok()).collect()
            }
            MetadataArray::Int32(values) => {
                values.iter().map(|v| usize::try_from(*v).ok()).collect()
            }
            MetadataArray::Uint64(values) => {
                values.iter().map(|v| usize::try_from(*v).ok()).collect()
            }
            MetadataArray::Int64(values) => {
                values.iter().map(|v| usize::try_from(*v).ok()).collect()
            }
            _ => None,
        };
        values.ok_or_else(|| refused(format!("`{key}` is not a list of counts")))
    }

    /// A tensor's dimensions in the file's order.
    fn dimensions(&self, name: &str) -> Result<&[u64], TtsRefusal> {
        self.0
            .tensors()
            .iter()
            .find(|tensor| tensor.name == name)
            .map(|tensor| tensor.dimensions.as_slice())
            .ok_or_else(|| refused(format!("the file holds no tensor `{name}`")))
    }

    fn token(&self, key: &str) -> Result<u32, TtsRefusal> {
        u32::try_from(self.unsigned(key)?).map_err(|_| refused(format!("`{key}` is past 32 bits")))
    }
}

/// **Whether a GGUF names the `voxcpm2` family** (`general.architecture`, ADR-0070): the road a file takes is chosen by
/// it, and [`VoxShape::of_gguf`] then admits or refuses the file by name.
#[must_use]
pub fn names_voxcpm2<M: GgufMetadata>(metadata: &M) -> bool {
    Keys(metadata)
        .text("general.architecture")
        .is_ok_and(|family| family == ARCHITECTURE)
}

impl VoxShape {
    /// **Recognises a `voxcpm2` model** by the keys and tensor directory of `file` (a GGUF or a release directory), its
    /// rotation factors read from its `tslm.rope_short_factors`.
    ///
    /// # Errors
    ///
    /// As [`Self::of_gguf`], or a factor tensor that cannot be read.
    pub fn of_tensors(file: &mut GgufTensors) -> Result<Self, TtsRefusal> {
        let count = match Keys(file.header()).dimensions(FACTORS)? {
            [count] => usize::try_from(*count).map_err(|_| refused("too many factors"))?,
            other => return Err(refused(format!("`{FACTORS}` is {other:?}"))),
        };
        let factors = file.floats(FACTORS, &[count])?;
        Self::of_gguf(file.header(), factors)
    }

    /// **Recognises a `voxcpm2` GGUF** by its own keys and tensor directory, `rope_short_factors` the values of its
    /// `tslm.rope_short_factors`.
    ///
    /// # Errors
    ///
    /// Another family, a key absent or of another type, a stack whose tensors disagree with its keys, factors that are
    /// not the tensor's count, or a stack that asks for residual scaling (`use_mup`), which no road computes.
    pub fn of_gguf<M: GgufMetadata>(
        metadata: &M,
        rope_short_factors: Vec<f32>,
    ) -> Result<Self, TtsRefusal> {
        let keys = Keys(metadata);
        let family = keys.text("general.architecture")?;
        if family != ARCHITECTURE {
            return Err(refused(format!(
                "the file's family is `{family}`, not `{ARCHITECTURE}`"
            )));
        }
        if keys.flag("voxcpm2.tslm.use_mup")? {
            return Err(refused(
                "`voxcpm2.tslm.use_mup` asks for residual scaling, which no road computes",
            ));
        }
        let eps = keys.float("voxcpm2.tslm.rms_norm_eps")?;
        let theta = keys.float("voxcpm2.tslm.rope_theta")?;
        if keys.unsigned("voxcpm2.tslm.max_pos")?
            != keys.unsigned("voxcpm2.tslm.rope_orig_max_pos")?
        {
            return Err(refused(
                "a LongRoPE scale past one (`max_pos` past `rope_orig_max_pos`) is not computed",
            ));
        }
        let factors = match keys.dimensions(FACTORS)? {
            [count] if *count as usize == rope_short_factors.len() => rope_short_factors.len(),
            other => {
                return Err(refused(format!(
                    "`{FACTORS}` is {other:?}, not the {} factors given",
                    rope_short_factors.len()
                )));
            }
        };
        let kv_heads_of = |stem: &str, head_dim: usize| -> Result<usize, TtsRefusal> {
            let dims = keys.dimensions(&format!("{stem}.blk.0.attn_k.weight"))?;
            match dims {
                [_, rows] if head_dim > 0 && (*rows as usize).is_multiple_of(head_dim) => {
                    Ok(*rows as usize / head_dim)
                }
                _ => Err(refused(format!("`{stem}.blk.0.attn_k.weight` is {dims:?}"))),
            }
        };
        let base_lm = StackShape {
            stem: "tslm",
            layers: keys.unsigned("voxcpm2.tslm.n_layers")?,
            width: keys.unsigned("voxcpm2.tslm.d_model")?,
            heads: keys.unsigned("voxcpm2.tslm.n_heads")?,
            kv_heads: keys.unsigned("voxcpm2.tslm.n_kv_heads")?,
            head_dim: keys.unsigned("voxcpm2.tslm.head_dim")?,
            ffn: keys.unsigned("voxcpm2.tslm.ff_dim")?,
            eps,
            rope: true,
        };
        // upstream copies the base LM's configuration and changes the layer count and the rotation alone
        let residual_lm = StackShape {
            stem: "ralm",
            layers: keys.unsigned("voxcpm2.ralm.n_layers")?,
            rope: !keys.flag("voxcpm2.ralm.no_rope")?,
            ..base_lm.clone()
        };
        let local = |stem: &'static str| -> Result<StackShape, TtsRefusal> {
            let head_dim = keys.unsigned(&format!("voxcpm2.{stem}.head_dim"))?;
            Ok(StackShape {
                stem,
                layers: keys.unsigned(&format!("voxcpm2.{stem}.n_layers"))?,
                width: keys.unsigned(&format!("voxcpm2.{stem}.d_model"))?,
                heads: keys.unsigned(&format!("voxcpm2.{stem}.n_heads"))?,
                kv_heads: kv_heads_of(stem, head_dim)?,
                head_dim,
                ffn: keys.unsigned(&format!("voxcpm2.{stem}.ff_dim"))?,
                eps,
                rope: true,
            })
        };
        let encoder = local("locenc")?;
        let dit = local("locdit")?;
        for stack in [&base_lm, &residual_lm, &encoder, &dit] {
            if kv_heads_of(stack.stem, stack.head_dim)? != stack.kv_heads
                || stack.kv_heads == 0
                || stack.heads % stack.kv_heads != 0
                || stack.head_dim % 2 != 0
            {
                return Err(refused(format!(
                    "the `{}` stack's heads disagree with its tensors",
                    stack.stem
                )));
            }
        }
        if factors * 2 != base_lm.head_dim {
            return Err(refused("the rotation's factors are not half a head"));
        }
        let vae = VaeShape {
            latent_dim: keys.unsigned("voxcpm2.vae.latent_dim")?,
            decoder_dim: keys.unsigned("voxcpm2.vae.decoder_dim")?,
            decoder_rates: keys.counts("voxcpm2.vae.decoder_rates")?,
            depthwise: true,
        };
        let sr_boundaries = keys
            .counts("voxcpm2.vae.sr_bin_boundaries")?
            .into_iter()
            .map(|value| u32::try_from(value).unwrap_or(u32::MAX))
            .collect();
        let rate = |key: &str| -> Result<u32, TtsRefusal> {
            u32::try_from(keys.unsigned(key)?)
                .map_err(|_| refused(format!("`{key}` is past 32 bits")))
        };
        Ok(Self {
            vocab: keys.unsigned("voxcpm2.tslm.vocab_size")?,
            patch_frames: keys.unsigned("voxcpm2.patch_size")?,
            latent_width: keys.unsigned("voxcpm2.feat_dim")?,
            fsq_latent: keys.unsigned("voxcpm2.fsq.latent_dim")?,
            fsq_scale: keys.unsigned("voxcpm2.fsq.scale")? as f32,
            max_length: keys.unsigned("voxcpm2.max_length")?,
            vae_encoder_dim: keys.unsigned("voxcpm2.vae.encoder_dim")?,
            vae_encoder_rates: keys.counts("voxcpm2.vae.encoder_rates")?,
            reference_rate: rate("voxcpm2.vae.sample_rate")?,
            out_rate: rate("voxcpm2.vae.out_sample_rate")?,
            sr_boundaries,
            special: SpecialTokens {
                audio_start: keys.token("voxcpm2.audio_start_token")?,
                ref_start: keys.token("voxcpm2.ref_audio_start_token")?,
                ref_end: keys.token("voxcpm2.ref_audio_end_token")?,
            },
            audio_end: keys.token("voxcpm2.audio_end_token")?,
            inference_cfg: keys.float("voxcpm2.cfm.inference_cfg_rate")?,
            rope_theta: theta,
            rope_short_factors,
            base_lm,
            residual_lm,
            encoder,
            dit,
            vae,
        })
    }

    /// **The `voxcpm2` profile's block of this shape** (metadata version 11): what a backend cuts its engine by, with
    /// no file reader.
    ///
    /// # Errors
    ///
    /// A figure past 32 bits, or a block the profile does not admit.
    pub fn metadata_block(&self) -> Result<VoxMetadata, TtsRefusal> {
        let word = |value: usize| {
            u32::try_from(value).map_err(|_| refused(format!("{value} is past 32 bits")))
        };
        let words = |values: &[usize]| -> Result<Vec<u32>, TtsRefusal> {
            values.iter().map(|value| word(*value)).collect()
        };
        let stack = |shape: &StackShape| -> Result<VoxStackMetadata, TtsRefusal> {
            Ok(VoxStackMetadata {
                layers: word(shape.layers)?,
                width: word(shape.width)?,
                heads: word(shape.heads)?,
                kv_heads: word(shape.kv_heads)?,
                head_dim: word(shape.head_dim)?,
                ffn: word(shape.ffn)?,
                eps_bits: shape.eps.to_bits(),
                rope: shape.rope,
            })
        };
        let block = VoxMetadata {
            base_lm: stack(&self.base_lm)?,
            residual_lm: stack(&self.residual_lm)?,
            encoder: stack(&self.encoder)?,
            dit: stack(&self.dit)?,
            vocab: word(self.vocab)?,
            patch_frames: word(self.patch_frames)?,
            latent_width: word(self.latent_width)?,
            fsq_latent: word(self.fsq_latent)?,
            fsq_scale_bits: self.fsq_scale.to_bits(),
            max_length: word(self.max_length)?,
            rope_theta_bits: self.rope_theta.to_bits(),
            inference_cfg_bits: self.inference_cfg.to_bits(),
            vae_latent_dim: word(self.vae.latent_dim)?,
            vae_decoder_dim: word(self.vae.decoder_dim)?,
            vae_decoder_rates: words(&self.vae.decoder_rates)?,
            vae_depthwise: self.vae.depthwise,
            vae_encoder_dim: word(self.vae_encoder_dim)?,
            vae_encoder_rates: words(&self.vae_encoder_rates)?,
            reference_rate: self.reference_rate,
            out_rate: self.out_rate,
            sr_boundaries: self.sr_boundaries.clone(),
            audio_start: self.special.audio_start,
            audio_end: self.audio_end,
            ref_start: self.special.ref_start,
            ref_end: self.special.ref_end,
            rope_short_factors: self
                .rope_short_factors
                .iter()
                .map(|v| v.to_bits())
                .collect(),
        };
        block
            .admit()
            .map_err(|error| refused(format!("the VoxCPM2 block is refused: {error}")))?;
        Ok(block)
    }

    /// The latent values of one patch (`frames × width`, 256 for VoxCPM2).
    #[must_use]
    pub const fn patch_values(&self) -> usize {
        self.patch_frames * self.latent_width
    }

    /// The output samples of one patch (7,680 for VoxCPM2).
    #[must_use]
    pub fn patch_samples(&self) -> usize {
        self.patch_frames * self.vae.samples_per_frame()
    }

    /// The reference samples one patch encodes (2,560 for VoxCPM2).
    #[must_use]
    pub fn reference_patch_samples(&self) -> usize {
        self.patch_frames * self.vae_encoder_rates.iter().product::<usize>()
    }

    /// The sample-rate condition's bucket for the output rate: `torch.bucketize(rate, boundaries)`, the count
    /// of boundaries below the rate (3 for 48 kHz).
    #[must_use]
    pub fn sr_bucket(&self) -> usize {
        self.sr_boundaries
            .iter()
            .filter(|boundary| **boundary < self.out_rate)
            .count()
    }
}
