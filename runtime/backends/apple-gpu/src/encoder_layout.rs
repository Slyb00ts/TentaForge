// =============================================================================
// File: encoder_layout.rs
// Description: Exact resident and working-buffer sizes for the verified Metal encoder shapes.
// Example: let buffers = encoder_buffers(shape, seats, positions)?;
// =============================================================================

use crate::shape::{ENCODER_TILE_ROWS, ENCODER_TILE_WORDS};
use tenta_device::plugin::repr::ModelShapeRepr;

pub(crate) const MAX_ENCODER_POSITIONS: usize = 8192;

/// The most inputs one packed encode pass holds (its result buffer has a row of the hidden width
/// for each).
pub(crate) const ENCODER_PACK_MAX_INPUTS: usize = 64;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EncoderFamily {
    Nemotron,
    Gemma,
    Qwen3Small,
    Qwen3Large,
    JinaSmall,
    JinaReranker,
}

impl EncoderFamily {
    pub(crate) fn of(shape: &ModelShapeRepr) -> Option<Self> {
        if shape.recurrence_present != 0 {
            return None;
        }
        let family = match (
            shape.layers,
            shape.hidden,
            shape.feed_forward,
            shape.query_heads,
            shape.kv_heads,
            shape.head_dim,
            shape.rotary_dim,
            shape.kv_elements,
            shape.vocabulary,
        ) {
            (16, 2048, 8192, 32, 8, 64, 64, 512, 128256) => Some(Self::Nemotron),
            (24, 512, 2048, 4, 1, 512, 512, 512, 262144) => Some(Self::Gemma),
            (28, 1024, 3072, 16, 8, 128, 128, 1024, 151669) => Some(Self::Qwen3Small),
            (36, 2560, 9728, 32, 8, 128, 128, 1024, 151669) => Some(Self::Qwen3Large),
            (28, 1024, 3072, 16, 8, 128, 128, 1024, 151936)
                if matches!(shape.context, 32768 | 40960) =>
            {
                Some(Self::JinaSmall)
            }
            (28, 1024, 3072, 16, 8, 128, 128, 1024, 151936) if shape.context == 131072 => {
                Some(Self::JinaReranker)
            }
            _ => None,
        }?;
        let (context, rope, epsilon) = match family {
            Self::Nemotron => (131072, 500000.0_f32, 1.0e-5_f32),
            Self::Gemma => (262144, 1000000.0_f32, 1.0e-6_f32),
            Self::Qwen3Small | Self::Qwen3Large => (40960, 1000000.0_f32, 1.0e-6_f32),
            Self::JinaSmall => (shape.context, 3500000.0_f32, 1.0e-6_f32),
            Self::JinaReranker => (131072, 1000000.0_f32, 1.0e-6_f32),
        };
        (shape.context == context
            && shape.rope_base_bits == rope.to_bits()
            && shape.epsilon_bits == epsilon.to_bits())
        .then_some(family)
    }

    pub(crate) const fn vector_elements(self) -> usize {
        match self {
            Self::Nemotron => 67648,
            Self::Gemma => 77593 + 512,
            Self::Qwen3Small | Self::JinaSmall | Self::JinaReranker => 65664,
            Self::Qwen3Large => 196224,
        }
    }

    pub(crate) const fn hidden(self) -> usize {
        match self {
            Self::Nemotron => 2048,
            Self::Gemma => 512,
            Self::Qwen3Small | Self::JinaSmall | Self::JinaReranker => 1024,
            Self::Qwen3Large => 2560,
        }
    }

    pub(crate) const fn is_qwen3(self) -> bool {
        matches!(
            self,
            Self::Qwen3Small | Self::Qwen3Large | Self::JinaSmall | Self::JinaReranker
        )
    }

    /// **Whether an input longer than one pass runs as several passes over its seat's cache**: the Qwen3 rerankers
    /// and embeddings, whose attention is causal and whose answer is the last row's. A pass holds
    /// `MAX_ENCODER_POSITIONS` rows (the window where it is shorter); the passes after the first read the keys the
    /// earlier ones wrote, so the caches hold the whole window. A family that attends both ways or answers the mean
    /// of every row needs every row in one pass and is bounded by it.
    pub(crate) const fn passes_long_inputs(self) -> bool {
        matches!(self, Self::Qwen3Small | Self::Qwen3Large)
    }

    pub(crate) const fn kv_elements(self) -> u64 {
        if self.is_qwen3() { 1024 } else { 512 }
    }

    pub(crate) const fn query_elements(self) -> usize {
        if matches!(self, Self::Qwen3Large) {
            4096
        } else {
            2048
        }
    }

    pub(crate) fn pass_bytes(self, rows: usize) -> Option<Vec<u64>> {
        let h = self.hidden();
        let ff = match self {
            Self::Nemotron => 8192,
            Self::Gemma => 2048,
            Self::Qwen3Small | Self::JinaSmall | Self::JinaReranker => 3072,
            Self::Qwen3Large => 9728,
        };
        let q = self.query_elements();
        let kv = self.kv_elements() as usize;
        let gemma = self == Self::Gemma;
        let widths = [
            h,
            h,
            h,
            q,
            kv,
            kv,
            if gemma || self.is_qwen3() { q } else { 0 },
            if gemma || self.is_qwen3() { kv } else { 0 },
            if gemma { 512 } else { 0 },
            q,
            h,
            ff,
            ff,
            ff,
            if gemma { h } else { 0 },
            if gemma { h } else { 0 },
            h,
        ];
        let mut bytes: Vec<u64> = widths
            .into_iter()
            .map(|width| {
                width
                    .checked_mul(rows)?
                    .checked_mul(4)
                    .map(|n| n.max(4) as u64)
            })
            .collect::<Option<_>>()?;
        bytes.push((h * 4 * ENCODER_PACK_MAX_INPUTS) as u64);
        // The vocabulary head's answer: a row of logits for each input of a pass.
        bytes.push(match self {
            Self::Nemotron => 128256 * 4 * ENCODER_PACK_MAX_INPUTS,
            Self::Gemma => 4,
            Self::Qwen3Small | Self::Qwen3Large => 151669 * 4 * ENCODER_PACK_MAX_INPUTS,
            Self::JinaSmall | Self::JinaReranker => 151936 * 4 * ENCODER_PACK_MAX_INPUTS,
        } as u64);
        bytes.push(rows.checked_mul(4)? as u64);
        // The half copy of a product's input, as wide as the widest input a layer feeds.
        bytes.push(rows.checked_mul(h.max(q).max(ff))?.checked_mul(2)? as u64);
        // The row map of a pass: two words a row (its position in its input and in the cache), then
        // five words a tile of 64 rows, at most one more tile than 64 rows per input needs.
        let tiles = rows.div_ceil(ENCODER_TILE_ROWS as usize) + ENCODER_PACK_MAX_INPUTS;
        bytes.push(
            rows.checked_mul(2)?
                .checked_add(tiles.checked_mul(ENCODER_TILE_WORDS)?)?
                .checked_mul(4)? as u64,
        );
        Some(bytes)
    }
}

pub(crate) fn encoder_buffers(
    shape: &ModelShapeRepr,
    seats: u64,
    positions: u64,
) -> Option<Vec<u64>> {
    let family = EncoderFamily::of(shape)?;
    if seats == 0 || positions == 0 {
        return None;
    }
    allocation_bytes(
        family,
        shape.layers,
        seats,
        positions,
        pass_pool_blocks(family, positions),
    )
}

/// **The blocks an encoder's pool holds: one input's** (the memory plan's S1a, no seat term): an
/// encode maps its seat through its inputs, runs and gives the seat back before the next encode, so
/// the caches hold the widest pass (`MAX_ENCODER_POSITIONS`, or the window where it is shorter)
/// whatever the seat count, and the whole window for a family whose long inputs run as several passes
/// ([`EncoderFamily::passes_long_inputs`]).
///
/// The positions are the shared rule's (`tenta_cache::kv_extents::encode_request_positions`, one encode request's
/// reservation on every device): a family that passes long inputs is a causal encoder with no continuation reader,
/// any other is read whole in one pass (the packed bound is the pass).
pub(crate) fn pass_pool_blocks(family: EncoderFamily, window: u64) -> u64 {
    let block = crate::placement::METAL_BLOCK_POSITIONS;
    let positions = tenta_cache::kv_extents::encode_request_positions(
        block as usize,
        !family.passes_long_inputs(),
        false,
        MAX_ENCODER_POSITIONS,
        usize::try_from(window).unwrap_or(usize::MAX),
    )
    .unwrap_or(MAX_ENCODER_POSITIONS);
    (positions as u64).div_ceil(block).max(1)
}

pub(crate) fn allocation_bytes(
    family: EncoderFamily,
    layers: u64,
    seats: u64,
    positions: u64,
    pool_blocks: u64,
) -> Option<Vec<u64>> {
    let blocks = positions.div_ceil(crate::placement::METAL_BLOCK_POSITIONS);
    let cache = family
        .kv_elements()
        .checked_mul(crate::placement::METAL_BLOCK_POSITIONS)?
        .checked_mul(pool_blocks.max(1))?
        .checked_mul(2)?;
    let mut bytes = vec![cache; usize::try_from(layers.checked_mul(2)?).ok()?];
    bytes.push((family.vector_elements() * 4) as u64);
    bytes.push(blocks.checked_add(1)?.checked_mul(seats)?.checked_mul(4)?);
    bytes.extend(
        family.pass_bytes(usize::try_from(positions.min(MAX_ENCODER_POSITIONS as u64)).ok()?)?,
    );
    Some(bytes)
}

/// **An encoder's pool holds one input**: the Qwen3 families hold the window (the shared `encode_request_positions`
/// rule for a causal encoder), the others one pass under it.
#[test]
fn an_encoder_pool_holds_one_input() {
    let block = crate::placement::METAL_BLOCK_POSITIONS;
    assert_eq!(
        pass_pool_blocks(EncoderFamily::Qwen3Large, 40_960),
        40_960 / block
    );
    assert_eq!(
        pass_pool_blocks(EncoderFamily::Qwen3Small, 1_000),
        1_000_u64.div_ceil(block)
    );
    assert_eq!(
        pass_pool_blocks(EncoderFamily::Nemotron, 131_072),
        MAX_ENCODER_POSITIONS as u64 / block
    );
    assert_eq!(pass_pool_blocks(EncoderFamily::Gemma, 2_048), 2_048 / block);
}
