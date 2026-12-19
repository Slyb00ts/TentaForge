// =============================================================================
// File: muse_glimmer.rs
// Description: Muse Glimmer's text decoder's resident profile metadata (ADR-0016 amendment of 2026-12-19): the Muse Glimmer text block of metadata version 13 (the model's constants and the per-layer table), the closed source table of a GGUF release, every tensor kept in its file's encoding, the structural validation that holds a manifest to them, and the builders of its metadata and manifest.
// Example: let metadata = muse_glimmer_resident_metadata(block, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `muse-glimmer-text` (profile kind 18, schedule class 1, no recurrence): Muse Glimmer's causal
//! text decoder (Muse Glimmer 1.5 30B). Every tensor of the file is a source under its own name, kept in the encoding the
//! file stores it in, byte for byte (decision 5): `Q4_K` for every matrix (the word table, the untied head and every
//! layer's projections), `F32` for the norms and the query and key gains. A matrix (two dimensions) lies row-major in the
//! weights span on a 256-byte boundary; a vector lies in the constants span.
//!
//! **The block** carries what the tensors cannot say alone (decision 3): the widths (hidden, query heads, key/value heads,
//! one head width on every layer, feed-forward), the vocabulary, the context, the sliding window, the one rotary base,
//! the RMS epsilon, the post-norms' epsilon (the family's 1e-8, which a GGUF does not carry), the head's multiplier
//! (`logit_scale`), the soft cap, the rotary pairs' order a release's q and k rows are laid in, and per layer its
//! attention (sliding or full) and whether it rotates (a full layer rotates nothing). The query's `qk_scale_factor` is
//! no word: a GGUF carries it as `attn_q_norm`'s gain, which a backend reads as a weight.
//!
//! There are no layer records: the sources are found by name and the block's table, as Gemma 4's are. Two regions
//! (prefill and decode) cover every layer with the key/value cache's state role. Every layer owns its keys and values.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, MAX_SOURCES, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, ResidentRegionMetadata, WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, refusal};
use tenta_core_types::{AttentionWidths, ContentHash, KvLayout, ModelShape};

/// The domain of metadata version 13, which only this profile carries: one byte longer than the domains of versions 1
/// to 9, as versions 10 and 12 are.
pub const MUSE_GLIMMER_METADATA_DOMAIN: &[u8; 28] = b"tentaforge-model-metadata/13";
/// The metadata version of the Muse Glimmer text block.
pub const MUSE_GLIMMER_METADATA_VERSION: u32 = 13;
/// The architecture name a Muse Glimmer text manifest declares (the file's `general.architecture`).
pub const MUSE_GLIMMER_ARCHITECTURE: &str = "muse-glimmer";
/// Muse Glimmer's causal decoder runs on Gemma 4's text schedule (the mixed engine's, class 1), with no recurrent layer.
pub const MUSE_GLIMMER_SCHEDULE_CLASS: u32 = 1;
/// A layer's attention in the block's table: causal, over the last [`MuseGlimmerMetadata::sliding_window`] positions.
pub const MUSE_GLIMMER_SLIDING_ATTENTION: u32 = 0;
/// A layer's attention in the block's table: causal, over every earlier position.
pub const MUSE_GLIMMER_FULL_ATTENTION: u32 = 1;
/// **The rotary pairs of a GGUF release**: llama.cpp's converter un-permutes each q and k head's rows into ggml's
/// interleaved order, so a rotating layer turns the pairs `(2i, 2i + 1)` of a head (ggml's `NORM` rope).
pub const MUSE_GLIMMER_PAIRS_INTERLEAVED: u32 = 0;
/// **The rotary pairs of a Hugging Face release**: the rows as `transformers` lays them, a rotating layer turning the
/// pairs `(i, i + d/2)` of a head (rotate-half, ggml's `NEOX` rope).
pub const MUSE_GLIMMER_PAIRS_HALVES: u32 = 1;
/// **The post-attention and post-feed-forward norms' epsilon** where the file does not carry it (a GGUF): the
/// definition's default and llama.cpp's constant, the family's (decision 3).
pub const MUSE_GLIMMER_POST_NORM_EPSILON: f32 = 1e-8;
/// The encodings the profile keeps, each as the file stores it: `F32` vectors and `Q4_K` matrices row-major.
pub const MUSE_GLIMMER_F32: u32 = 0;
pub const MUSE_GLIMMER_Q4_K: u32 = 3;
/// The values and bytes of one `Q4_K` block: ggml's 144-byte superblock of 256 values.
const Q4_K_BLOCK: (u64, u64) = (256, 144);
/// The state role of the two regions: the key/value cache (the dense decoders').
const KV_STATE_ROLE: u32 = 1;
/// The weights span's matrices start on this boundary.
const WEIGHT_ALIGNMENT: u64 = 256;
/// The constants cursor's metadata alignment.
const METADATA_ALIGNMENT: u64 = 8;
/// The widest width the block admits.
const MAX_WIDTH: u32 = 1 << 16;
/// The widest feed-forward the block admits.
const MAX_FEED_FORWARD: u32 = 1 << 18;
/// The widest head the block admits.
const MAX_HEAD_WIDTH: u32 = 1024;
/// The most layers the block admits.
const MAX_LAYERS: u32 = 256;
/// The longest context the block admits.
const MAX_CONTEXT: u32 = 1 << 24;
/// The largest vocabulary the block admits.
const MAX_VOCABULARY: u32 = 1 << 20;
/// The words of the block's header.
const HEADER_WORDS: usize = 15;
/// The words of one layer's row.
const LAYER_WORDS: usize = 2;

/// **One layer's row of the block's table.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuseGlimmerLayer {
    /// [`MUSE_GLIMMER_SLIDING_ATTENTION`] or [`MUSE_GLIMMER_FULL_ATTENTION`].
    pub attention: u32,
    /// 1 where the layer rotates its queries and keys by the block's one base, 0 where it rotates nothing (NoPE).
    pub rotates: u32,
}

/// **The Muse Glimmer text block of metadata version 13.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseGlimmerMetadata {
    /// `muse-glimmer.embedding_length` (6,656).
    pub hidden: u32,
    /// `muse-glimmer.attention.head_count` (32).
    pub query_heads: u32,
    /// `muse-glimmer.attention.head_count_kv` (2).
    pub kv_heads: u32,
    /// `muse-glimmer.attention.key_length`, equal to `value_length` (128), on every layer.
    pub head_width: u32,
    /// `muse-glimmer.feed_forward_length` (19,968).
    pub feed_forward: u32,
    /// The rows of the word table (202,048).
    pub vocabulary: u32,
    /// `muse-glimmer.context_length` (1,048,576).
    pub context: u32,
    /// `muse-glimmer.attention.sliding_window` (2,048): a sliding layer's query sees the last this many positions, its
    /// own included.
    pub sliding_window: u32,
    /// [`MUSE_GLIMMER_PAIRS_INTERLEAVED`] (a GGUF) or [`MUSE_GLIMMER_PAIRS_HALVES`] (a Hugging Face release).
    pub rotary_pairs: u32,
    /// `muse-glimmer.rope.freq_base` (5e5) as `f32` bits: the rotating layers turn their whole head by it.
    pub rope_base_bits: u32,
    /// `muse-glimmer.attention.layer_norm_rms_epsilon` (1e-5) as `f32` bits: the embedding, the pre-norms, the q and k
    /// norms and the final norm.
    pub epsilon_bits: u32,
    /// The post-attention and post-feed-forward norms' epsilon (1e-8, [`MUSE_GLIMMER_POST_NORM_EPSILON`]) as `f32` bits.
    pub post_epsilon_bits: u32,
    /// `muse-glimmer.logit_scale` (0.19611613) as `f32` bits: the head writes `m · (W h)`.
    pub logit_scale_bits: u32,
    /// `muse-glimmer.final_logit_softcapping` (20) as `f32` bits: the host's cap, `cap · tanh(z / cap)` (ABI 71).
    pub soft_cap_bits: u32,
    /// One row a layer, in layer order.
    pub layers: Vec<MuseGlimmerLayer>,
}

/// **The per-layer table a file's keys determine**: a layer is sliding where
/// `muse-glimmer.attention.sliding_window_pattern` says so and full elsewhere, and it rotates exactly where it is
/// sliding (the definition's `layer_rope_theta`, llama.cpp's `rope_pattern = is_swa`).
#[must_use]
pub fn muse_glimmer_layer_table(sliding: &[bool]) -> Vec<MuseGlimmerLayer> {
    sliding
        .iter()
        .map(|&is_sliding| MuseGlimmerLayer {
            attention: if is_sliding {
                MUSE_GLIMMER_SLIDING_ATTENTION
            } else {
                MUSE_GLIMMER_FULL_ATTENTION
            },
            rotates: u32::from(is_sliding),
        })
        .collect()
}

/// **Muse Glimmer 1.5 30B's block** (the `unsloth` `UD-Q4_K_XL` GGUF, the amendment's first file): 52 layers of width
/// 6,656, three sliding layers then one full, thirteen times; 32 query heads over 2 key/value heads of 128;
/// feed-forward 19,968; the file's constants, its rotary pairs interleaved. `muse_glimmer_artifact::muse_glimmer_block`
/// reads the same block from the file's keys.
#[must_use]
pub fn muse_glimmer_30b_block() -> MuseGlimmerMetadata {
    let sliding: Vec<bool> = (0..52).map(|layer| layer % 4 != 3).collect();
    MuseGlimmerMetadata {
        hidden: 6656,
        query_heads: 32,
        kv_heads: 2,
        head_width: 128,
        feed_forward: 19_968,
        vocabulary: 202_048,
        context: 1_048_576,
        sliding_window: 2048,
        rotary_pairs: MUSE_GLIMMER_PAIRS_INTERLEAVED,
        rope_base_bits: 500_000.0_f32.to_bits(),
        epsilon_bits: 1e-5_f32.to_bits(),
        post_epsilon_bits: MUSE_GLIMMER_POST_NORM_EPSILON.to_bits(),
        logit_scale_bits: 0.196_116_13_f32.to_bits(),
        soft_cap_bits: 20.0_f32.to_bits(),
        layers: muse_glimmer_layer_table(&sliding),
    }
}

impl MuseGlimmerMetadata {
    /// Whether the layers of `attention` rotate (the first such layer's word; [`MuseGlimmerMetadata::admit`] holds every
    /// layer of a kind to one).
    fn kind_rotates(&self, attention: u32) -> bool {
        self.layers
            .iter()
            .find(|layer| layer.attention == attention)
            .is_some_and(|layer| layer.rotates == 1)
    }

    /// **Admits a block the amendment describes**: every count positive and bounded, the query heads a multiple of the
    /// key/value heads, an even head width, the window inside the context, each float finite and positive, a known
    /// rotary order, and a per-layer table of known attentions whose layers of one kind all rotate or all do not.
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        let layers = u32::try_from(self.layers.len()).unwrap_or(u32::MAX);
        if self.hidden == 0
            || self.hidden > MAX_WIDTH
            || layers == 0
            || layers > MAX_LAYERS
            || self.query_heads == 0
            || self.query_heads > MAX_WIDTH
            || self.kv_heads == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || self.head_width == 0
            || self.head_width > MAX_HEAD_WIDTH
            || !self.head_width.is_multiple_of(2)
            || self.feed_forward == 0
            || self.feed_forward > MAX_FEED_FORWARD
            || self.vocabulary == 0
            || self.vocabulary > MAX_VOCABULARY
            || self.context == 0
            || self.context > MAX_CONTEXT
            || self.sliding_window == 0
            || self.sliding_window > self.context
        {
            return Err(refusal(
                "the Muse Glimmer text block is not a Muse Glimmer geometry",
            ));
        }
        if !matches!(
            self.rotary_pairs,
            MUSE_GLIMMER_PAIRS_INTERLEAVED | MUSE_GLIMMER_PAIRS_HALVES
        ) {
            return Err(refusal("the Muse Glimmer rotary pair order is unknown"));
        }
        for bits in [
            self.rope_base_bits,
            self.epsilon_bits,
            self.post_epsilon_bits,
            self.logit_scale_bits,
            self.soft_cap_bits,
        ] {
            let value = f32::from_bits(bits);
            if !(value.is_finite() && value > 0.0) {
                return Err(refusal(
                    "a Muse Glimmer text block constant is not finite and positive",
                ));
            }
        }
        // one rotation an attention kind: the key/value layout states a kind's rotated pairs once
        let mut rotation = [None::<u32>; 2];
        for layer in &self.layers {
            let kind = match layer.attention {
                MUSE_GLIMMER_SLIDING_ATTENTION => 0,
                MUSE_GLIMMER_FULL_ATTENTION => 1,
                _ => return Err(refusal("a Muse Glimmer layer's attention is unknown")),
            };
            if layer.rotates > 1 {
                return Err(refusal("a Muse Glimmer layer's rotation word is unknown"));
            }
            match rotation.get_mut(kind) {
                Some(slot @ None) => *slot = Some(layer.rotates),
                Some(Some(held)) if *held == layer.rotates => {}
                _ => {
                    return Err(refusal(
                        "a Muse Glimmer attention kind has layers that rotate and layers that do not",
                    ));
                }
            }
        }
        Ok(())
    }

    /// **The key/value layers the block's table states** (decision 4): every layer owns its keys and values of
    /// `kv_heads` heads of the one head width; a sliding layer is a ring of the block's window, a full layer keeps every
    /// position; a kind's rotated pairs are its whole head where its layers rotate and none where they do not (the 30B:
    /// 39 sliding layers turning 64 pairs, 13 full layers turning none).
    ///
    /// # Errors
    ///
    /// A block [`MuseGlimmerMetadata::admit`] refuses, or one past the layout's bounds.
    pub fn kv_layout(&self) -> ExecutionArtifactResult<KvLayout> {
        self.admit()?;
        let head = self.head_width as usize;
        let kind = |attention: u32, window: Option<usize>| AttentionWidths {
            kv_elements: self.kv_heads as usize * head,
            head_dim: head,
            rotated_pairs: if self.kind_rotates(attention) {
                head / 2
            } else {
                0
            },
            window,
        };
        let windowed: Vec<bool> = self
            .layers
            .iter()
            .map(|layer| layer.attention == MUSE_GLIMMER_SLIDING_ATTENTION)
            .collect();
        KvLayout::new(
            &windowed,
            self.layers.len(),
            kind(
                MUSE_GLIMMER_SLIDING_ATTENTION,
                Some(self.sliding_window as usize),
            ),
            kind(MUSE_GLIMMER_FULL_ATTENTION, None),
        )
        .ok_or_else(|| refusal("the Muse Glimmer per-layer table is not a key/value layout"))
    }

    /// **The model shape the block determines**: its [`KvLayout`] ([`MuseGlimmerMetadata::kv_layout`]), the widths, a
    /// rotary of the whole head by the one base where any layer rotates, the RMS epsilon, no recurrence.
    ///
    /// # Errors
    ///
    /// A block [`MuseGlimmerMetadata::admit`] refuses.
    pub fn model_shape(&self) -> ExecutionArtifactResult<ModelShape> {
        let kv_layout = self.kv_layout()?;
        let head_dim = self.head_width as usize;
        let rotates = self.layers.iter().any(|layer| layer.rotates == 1);
        Ok(ModelShape {
            kv_layout: Some(kv_layout),
            moe: None,
            stream: None,
            layers: self.layers.len(),
            hidden: self.hidden as usize,
            feed_forward: self.feed_forward as usize,
            query_heads: self.query_heads as usize,
            kv_heads: self.kv_heads as usize,
            head_dim,
            kv_elements: self.kv_heads as usize * head_dim,
            rotary_dim: if rotates { head_dim } else { 0 },
            rope_base: f32::from_bits(self.rope_base_bits),
            epsilon: f32::from_bits(self.epsilon_bits),
            context: self.context as usize,
            vocabulary: self.vocabulary as usize,
            recurrence: None,
        })
    }

    fn header(&self) -> [u32; HEADER_WORDS] {
        [
            self.hidden,
            u32::try_from(self.layers.len()).unwrap_or(u32::MAX),
            self.query_heads,
            self.kv_heads,
            self.head_width,
            self.feed_forward,
            self.vocabulary,
            self.context,
            self.sliding_window,
            self.rotary_pairs,
            self.rope_base_bits,
            self.epsilon_bits,
            self.post_epsilon_bits,
            self.logit_scale_bits,
            self.soft_cap_bits,
        ]
    }

    fn words(&self) -> impl Iterator<Item = u32> + '_ {
        self.header().into_iter().chain(
            self.layers
                .iter()
                .flat_map(|layer| [layer.attention, layer.rotates]),
        )
    }

    /// The block's words as little-endian bytes, in wire order (a snapshot hash covers them).
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.words().flat_map(u32::to_le_bytes).collect()
    }

    pub(super) fn encode(&self, writer: &mut Writer) {
        for word in self.words() {
            writer.u32(word);
        }
    }

    pub(super) fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let mut header = [0_u32; HEADER_WORDS];
        for word in &mut header {
            *word = reader.u32()?;
        }
        let [
            hidden,
            layer_count,
            query_heads,
            kv_heads,
            head_width,
            feed_forward,
            vocabulary,
            context,
            sliding_window,
            rotary_pairs,
            rope_base_bits,
            epsilon_bits,
            post_epsilon_bits,
            logit_scale_bits,
            soft_cap_bits,
        ] = header;
        if layer_count == 0 || layer_count > MAX_LAYERS {
            return Err(refusal(
                "the Muse Glimmer text block's layer count is invalid",
            ));
        }
        let mut layers = Vec::with_capacity(layer_count as usize);
        for _ in 0..layer_count {
            layers.push(MuseGlimmerLayer {
                attention: reader.u32()?,
                rotates: reader.u32()?,
            });
        }
        Ok(Self {
            hidden,
            query_heads,
            kv_heads,
            head_width,
            feed_forward,
            vocabulary,
            context,
            sliding_window,
            rotary_pairs,
            rope_base_bits,
            epsilon_bits,
            post_epsilon_bits,
            logit_scale_bits,
            soft_cap_bits,
            layers,
        })
    }

    /// The block's encoded length: the header's words and two words a layer.
    #[must_use]
    pub fn encoded_len(&self) -> usize {
        (HEADER_WORDS + LAYER_WORDS * self.layers.len()) * 4
    }
}

/// The suffixes of every layer's tensors: eight matrices and six vectors.
const LAYER_SUFFIXES: [&str; 14] = [
    "attn_gate.weight",
    "attn_k.weight",
    "attn_k_norm.weight",
    "attn_norm.weight",
    "attn_output.weight",
    "attn_q.weight",
    "attn_q_norm.weight",
    "attn_v.weight",
    "ffn_down.weight",
    "ffn_gate.weight",
    "ffn_norm.weight",
    "ffn_up.weight",
    "post_attention_norm.weight",
    "post_ffw_norm.weight",
];

/// The word table, read by gather, one row a token.
const WORD_TABLE: &str = "token_embd.weight";
/// The untied head.
const HEAD: &str = "output.weight";
/// The final norm.
const OUTPUT_NORM: &str = "output_norm.weight";

/// **Every source name the block determines**, in byte order (the order the metadata holds them): fourteen a layer and
/// the model's three.
#[must_use]
pub fn muse_glimmer_source_names(block: &MuseGlimmerMetadata) -> Vec<String> {
    let mut names = Vec::with_capacity(block.layers.len() * LAYER_SUFFIXES.len() + 3);
    for layer in 0..block.layers.len() {
        for suffix in LAYER_SUFFIXES {
            names.push(format!("blk.{layer}.{suffix}"));
        }
    }
    names.extend([WORD_TABLE, HEAD, OUTPUT_NORM].map(str::to_owned));
    names.sort_unstable();
    names
}

/// **A source's dimensions (GGUF order, innermost first) and its encoding**, as the block determines them: a matrix
/// `[inputs, outputs]` and a table `[width, rows]`, every matrix `Q4_K`, every vector `F32`.
///
/// # Errors
///
/// A name the block does not determine.
pub fn muse_glimmer_source_tensor(
    block: &MuseGlimmerMetadata,
    name: &str,
) -> ExecutionArtifactResult<(Vec<u64>, u32)> {
    let hidden = u64::from(block.hidden);
    let head = u64::from(block.head_width);
    let queries = u64::from(block.query_heads) * head;
    let keys = u64::from(block.kv_heads) * head;
    let feed_forward = u64::from(block.feed_forward);
    let not_canonical = || refusal("a Muse Glimmer source name is not canonical");
    Ok(match name {
        WORD_TABLE | HEAD => (vec![hidden, u64::from(block.vocabulary)], MUSE_GLIMMER_Q4_K),
        OUTPUT_NORM => (vec![hidden], MUSE_GLIMMER_F32),
        _ => {
            let (index, suffix) = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split_once('.'))
                .and_then(|(text, suffix)| {
                    text.parse::<usize>()
                        .ok()
                        .filter(|index| index.to_string() == text)
                        .map(|index| (index, suffix))
                })
                .ok_or_else(not_canonical)?;
            if index >= block.layers.len() {
                return Err(not_canonical());
            }
            match suffix {
                "attn_q.weight" | "attn_gate.weight" => (vec![hidden, queries], MUSE_GLIMMER_Q4_K),
                "attn_k.weight" | "attn_v.weight" => (vec![hidden, keys], MUSE_GLIMMER_Q4_K),
                "attn_output.weight" => (vec![queries, hidden], MUSE_GLIMMER_Q4_K),
                "ffn_gate.weight" | "ffn_up.weight" => {
                    (vec![hidden, feed_forward], MUSE_GLIMMER_Q4_K)
                }
                "ffn_down.weight" => (vec![feed_forward, hidden], MUSE_GLIMMER_Q4_K),
                "attn_q_norm.weight" | "attn_k_norm.weight" => (vec![head], MUSE_GLIMMER_F32),
                "attn_norm.weight"
                | "post_attention_norm.weight"
                | "ffn_norm.weight"
                | "post_ffw_norm.weight" => (vec![hidden], MUSE_GLIMMER_F32),
                _ => return Err(not_canonical()),
            }
        }
    })
}

/// **Where a source lands**, kept as stored: `(span, rows, columns, block bytes, alignment, length)`. A matrix (two
/// dimensions) is its last dimension's rows of its first, row-major in the weights span on a 256-byte boundary, its rows
/// whole `Q4_K` blocks; a vector is an `F32` constant of `count` rows of one.
///
/// # Errors
///
/// An encoding the profile does not keep, a row that is not whole blocks, or a tensor of another rank.
pub fn muse_glimmer_destination(
    dimensions: &[u64],
    encoding: u32,
) -> ExecutionArtifactResult<(u32, u64, u64, u32, u64, u64)> {
    let overflow = || refusal("a Muse Glimmer tensor's length overflows");
    match (encoding, dimensions) {
        (MUSE_GLIMMER_F32, [count]) if *count > 0 => Ok((
            CONSTANTS_SPAN_KIND,
            *count,
            1,
            4,
            4,
            count.checked_mul(4).ok_or_else(overflow)?,
        )),
        (MUSE_GLIMMER_Q4_K, [columns, rows])
            if *columns > 0 && *rows > 0 && columns.is_multiple_of(Q4_K_BLOCK.0) =>
        {
            let length = (columns / Q4_K_BLOCK.0)
                .checked_mul(Q4_K_BLOCK.1)
                .and_then(|row| row.checked_mul(*rows))
                .ok_or_else(overflow)?;
            Ok((
                WEIGHTS_SPAN_KIND,
                *rows,
                *columns,
                Q4_K_BLOCK.1 as u32,
                WEIGHT_ALIGNMENT,
                length,
            ))
        }
        _ => Err(refusal(
            "a Muse Glimmer tensor is not an F32 vector or a Q4_K matrix of whole blocks",
        )),
    }
}

/// **Where a source stands in the constructor order**: a layer's query, key, value and gate matrices first and in that
/// order, so the four lie back to back in the weights span as one plane of their rows (the four products of the
/// layer's normed input; a backend may read them as one), then the layer's other tensors in name order; the layers and
/// the model's own tensors in name order.
fn constructor_key(name: &str) -> (&str, u8, &str) {
    let Some(rest) = name.strip_prefix("blk.") else {
        return (name, 4, name);
    };
    let Some(dot) = rest.find('.') else {
        return (name, 4, name);
    };
    let (prefix, suffix) = name.split_at("blk.".len() + dot + 1);
    let rank = match suffix {
        "attn_q.weight" => 0,
        "attn_k.weight" => 1,
        "attn_v.weight" => 2,
        "attn_gate.weight" => 3,
        _ => 4,
    };
    (prefix, rank, name)
}

/// **The constructor layout of `sources`** (held in name order) **in the constructor order** ([`constructor_key`]):
/// every matrix at the weights cursor, each rounded up to 256 bytes after; every constant at the constants cursor, back
/// to back. Answers each source's expected destination offset, in the sources' own order, and the layout.
fn constructor_offsets(
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<(Vec<u64>, ConstructorLayout)> {
    let mut offsets = vec![0_u64; sources.len()];
    let (mut weights, mut constants) = (0_u64, 0_u64);
    let mut order: Vec<(usize, &ResidentMetadataSource)> = sources.iter().enumerate().collect();
    order.sort_by(|left, right| constructor_key(&left.1.name).cmp(&constructor_key(&right.1.name)));
    for (index, source) in order {
        let slot = offsets
            .get_mut(index)
            .ok_or_else(|| refusal("a source past its list"))?;
        if source.destination_span == WEIGHTS_SPAN_KIND {
            *slot = weights;
            weights = align_up(
                weights
                    .checked_add(source.destination_length)
                    .ok_or_else(|| refusal("weight cursor overflow"))?,
                WEIGHT_ALIGNMENT,
            )?;
        } else {
            constants = align_up(constants, source.destination_alignment.max(1))?;
            *slot = constants;
            constants = constants
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("constants offset overflow"))?;
        }
    }
    Ok((
        offsets,
        ConstructorLayout {
            weight_length: weights,
            metadata_offset: align_up(constants, METADATA_ALIGNMENT)?,
        },
    ))
}

/// The two regions of a decoder: prefill and decode, each over every layer with the key/value cache's state role.
fn regions(block: &MuseGlimmerMetadata) -> Vec<ResidentRegionMetadata> {
    (0..2)
        .map(|ordinal| ResidentRegionMetadata {
            region_ordinal: ordinal,
            region_kind: ordinal,
            state_role: KV_STATE_ROLE,
            layer_start: 0,
            layer_count: block.layers.len() as u32,
        })
        .collect()
}

/// The index of the source named `name` in name-ordered `sources`.
fn index_of(sources: &[ResidentMetadataSource], name: &str) -> ExecutionArtifactResult<u32> {
    sources
        .iter()
        .position(|source| source.name == name)
        .and_then(|index| u32::try_from(index).ok())
        .ok_or_else(|| refusal("a Muse Glimmer model tensor is missing"))
}

/// **Holds Muse Glimmer text metadata to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let block = metadata.muse_glimmer.as_ref().ok_or_else(|| {
        refusal("a Muse Glimmer text manifest carries the Muse Glimmer text block")
    })?;
    if metadata.metadata_version != MUSE_GLIMMER_METADATA_VERSION
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || metadata.vision.is_some()
        || metadata.audio.is_some()
        || metadata.moe.is_some()
        || metadata.routed_stream.is_some()
        || metadata.post_norm.is_some()
        || metadata.gemma4.is_some()
        || metadata.vox.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != MUSE_GLIMMER_ARCHITECTURE
        || metadata.schedule_class != MUSE_GLIMMER_SCHEDULE_CLASS
        || metadata.shape != block.model_shape()?
        || formats != crate::muse_glimmer_format_recipes().as_slice()
        || !metadata.layers.is_empty()
        || metadata.regions != regions(block)
    {
        return Err(refusal(
            "the Muse Glimmer text metadata header is not canonical",
        ));
    }
    if metadata.model_snapshot_hash != *context.expected_model_snapshot
        || context.manifest.is_some_and(|manifest| {
            manifest.profile != context.profile.descriptor()
                || metadata.schedule_class != manifest.schedule_class
        })
    {
        return Err(refusal("resident metadata identity is inconsistent"));
    }
    let names = muse_glimmer_source_names(block);
    if metadata.sources.len() != names.len() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal(
            "the Muse Glimmer source count does not match its block",
        ));
    }
    if metadata.head_source_index != index_of(&metadata.sources, HEAD)?
        || metadata.embedding_source_index != index_of(&metadata.sources, WORD_TABLE)?
        || metadata.output_norm_source_index != index_of(&metadata.sources, OUTPUT_NORM)?
    {
        return Err(refusal(
            "the Muse Glimmer head, embedding or output norm index is not canonical",
        ));
    }
    let (offsets, layout) = constructor_offsets(&metadata.sources)?;
    let mut ranges = Vec::with_capacity(names.len());
    for ((source, name), offset) in metadata.sources.iter().zip(&names).zip(offsets) {
        if &source.name != name {
            return Err(refusal("the Muse Glimmer source name set is not canonical"));
        }
        let end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != 1
            || is_zero(source.source_content_hash.digest())
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        let (dimensions, encoding) = muse_glimmer_source_tensor(block, name)?;
        let (span, rows, columns, block_bytes, alignment, length) =
            muse_glimmer_destination(&dimensions, encoding)?;
        if source.source_encoding != encoding
            || source.source_dimensions != dimensions
            || source.destination_encoding != encoding
            || source.destination_span != span
            || u64::from(source.destination_rows) != rows
            || u64::from(source.destination_columns) != columns
            || source.destination_groups != 0
            || source.destination_group_shift != 0
            || source.destination_row_padding != 0
            || source.destination_block_bytes != block_bytes
            || source.destination_alignment != alignment
            || source.destination_length != length
            || source.source_byte_length != length
            || source.destination_offset != offset
        {
            return Err(refusal(
                "the Muse Glimmer source encoding or layout is invalid",
            ));
        }
        ranges.push((source.source_byte_offset, end));
    }
    ranges.sort_unstable_by_key(|(offset, _)| *offset);
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("source ranges overlap"));
    }
    Ok(layout)
}

/// **One tensor as the file holds it**: its name, where its payload is, its dimensions (GGUF order), its encoding (the
/// profile's code of the file's type) and the `tentaforge-model-source`/1 hash of its payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MuseGlimmerSourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub content_hash: ContentHash,
}

/// **The resident metadata of a Muse Glimmer text file**: every source of `spans` held to the block's names, dimensions
/// and encodings, then placed in name order. The result still passes through [`ResidentMetadata::encode`], which checks
/// every rule again.
///
/// # Errors
///
/// A block the amendment does not admit, or a file whose tensors are not the block's set, dimensions or encodings (a
/// tensor in another encoding is refused by its name and code).
pub fn muse_glimmer_resident_metadata(
    block: MuseGlimmerMetadata,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[MuseGlimmerSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    block.admit()?;
    let names = muse_glimmer_source_names(&block);
    if spans.len() != names.len() {
        return Err(refusal(
            "the file's tensors are not the set the Muse Glimmer text block names",
        ));
    }
    let mut sources = Vec::with_capacity(names.len());
    for name in &names {
        let span = spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| {
                refusal(&format!(
                    "the file lacks {name}, which the Muse Glimmer text block names"
                ))
            })?;
        let (dimensions, encoding) = muse_glimmer_source_tensor(&block, name)?;
        if span.encoding != encoding {
            return Err(refusal(&format!(
                "{name} is stored in encoding {}; muse-glimmer-text keeps it in encoding {encoding} as stored",
                span.encoding
            )));
        }
        if span.dimensions != dimensions {
            return Err(refusal(&format!(
                "{name} is {:?}, not the block's {dimensions:?}",
                span.dimensions
            )));
        }
        let (span_kind, rows, columns, block_bytes, alignment, length) =
            muse_glimmer_destination(&dimensions, encoding)?;
        if span.length != length {
            return Err(refusal(&format!("{name}'s payload is not its dimensions")));
        }
        sources.push(ResidentMetadataSource {
            name: span.name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: span.dimensions.clone(),
            source_encoding: span.encoding,
            source_content_hash: span.content_hash.clone(),
            destination_span: span_kind,
            destination_offset: 0,
            destination_length: length,
            destination_rows: u32::try_from(rows).map_err(|_| refusal("rows exceed limit"))?,
            destination_columns: u32::try_from(columns)
                .map_err(|_| refusal("columns exceed limit"))?,
            destination_groups: 0,
            destination_encoding: encoding,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: block_bytes,
            destination_alignment: alignment,
        });
    }
    let (offsets, _) = constructor_offsets(&sources)?;
    for (source, offset) in sources.iter_mut().zip(offsets) {
        source.destination_offset = offset;
    }
    let head = index_of(&sources, HEAD)?;
    let embedding = index_of(&sources, WORD_TABLE)?;
    let output_norm = index_of(&sources, OUTPUT_NORM)?;
    Ok(ResidentMetadata {
        metadata_version: MUSE_GLIMMER_METADATA_VERSION,
        model_snapshot_hash,
        architecture_name: MUSE_GLIMMER_ARCHITECTURE.to_owned(),
        shape: block.model_shape()?,
        attention_kinds: Vec::new(),
        embedding_scale_bits: 1.0_f32.to_bits(),
        per_layer_input: 0,
        speech: None,
        voice: None,
        vision: None,
        audio: None,
        routed_stream: None,
        moe: None,
        post_norm: None,
        regions: regions(&block),
        gemma4: None,
        vox: None,
        muse_glimmer: Some(block),
        sources,
        layers: Vec::new(),
        head_source_index: head,
        output_norm_source_index: output_norm,
        embedding_source_index: embedding,
        schedule_class: MUSE_GLIMMER_SCHEDULE_CLASS,
    })
}

/// **The weights arena's length and where the metadata section starts** in the constants span, for metadata
/// [`muse_glimmer_resident_metadata`] laid out.
pub fn muse_glimmer_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<(u64, u64)> {
    let (_, layout) = constructor_offsets(&metadata.sources)?;
    Ok((layout.weight_length, layout.metadata_offset))
}

/// **The finalized manifest of Muse Glimmer text metadata**: the two spans, one tensor a source (`leaves` in source
/// order, each the `TREE_CHUNK_BYTES` leaves of the source's bytes, which are its destination's: the profile keeps every
/// encoding as stored), the metadata section, and the two regions.
pub fn muse_glimmer_manifest(
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    profile: &crate::ResidentProfile,
    binding: &super::BindingSchemaExpectation,
    leaves: Vec<Vec<crate::ChunkDigest>>,
) -> ExecutionArtifactResult<crate::ExecutionManifest> {
    use crate::{ManifestTensorDescriptor, RegionDescriptor, SectionDescriptor, SpanDescriptor};
    use sha2::{Digest, Sha256};
    use tenta_core_types::SchemaId;
    let derived = |name: &str, version: u32| -> ExecutionArtifactResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(name, version).map_err(|_| refusal("a manifest schema is invalid"))?,
            [0; 32],
        ))
    };
    let (weight_length, metadata_offset) = muse_glimmer_layout(metadata)?;
    if leaves.len() != metadata.sources.len() {
        return Err(refusal("a source has no destination leaves"));
    }
    let metadata_length =
        u64::try_from(metadata_bytes.len()).map_err(|_| refusal("metadata length"))?;
    let spans = vec![
        SpanDescriptor {
            ordinal: 0,
            kind: WEIGHTS_SPAN_KIND,
            arena_offset: 0,
            length: weight_length,
            alignment: WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: CONSTANTS_SPAN_KIND,
            arena_offset: align_up(weight_length, WEIGHT_ALIGNMENT)?,
            length: metadata_offset
                .checked_add(metadata_length)
                .ok_or_else(|| refusal("constants span overflow"))?,
            alignment: WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    let mut tensors = Vec::with_capacity(metadata.sources.len());
    for (source, chunks) in metadata.sources.iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            // the manifest's role is the generic rule's: an `F32` source is role 1
            role: u32::from(source.source_encoding == MUSE_GLIMMER_F32),
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: "gguf".to_owned(),
        });
    }
    let metadata_hash = ContentHash::new(
        SchemaId::new("tentaforge-model-section", 1)
            .map_err(|_| refusal("metadata section schema is invalid"))?,
        Sha256::digest(metadata_bytes).into(),
    );
    let regions = metadata
        .regions
        .iter()
        .map(|region| RegionDescriptor {
            ordinal: region.region_ordinal,
            kind: region.region_kind,
            section_start: 0,
            section_count: 1,
            state_role: region.state_role,
            hash: metadata.model_snapshot_hash.clone(),
        })
        .collect();
    crate::ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: metadata.model_snapshot_hash.clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class: MUSE_GLIMMER_SCHEDULE_CLASS,
        schedule_hash: metadata_hash.clone(),
        spans,
        tensors,
        sections: vec![SectionDescriptor {
            kind: super::METADATA_SECTION_KIND,
            span: 1,
            offset: metadata_offset,
            length: metadata_length,
            alignment: 8,
            hash: metadata_hash,
        }],
        regions,
    }
    .with_derived_hashes()
}

#[cfg(test)]
#[path = "muse_glimmer_tests.rs"]
mod tests;
