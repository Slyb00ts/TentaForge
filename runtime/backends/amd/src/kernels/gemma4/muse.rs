//! **Muse Glimmer 1.5 30B on Gemma 4's road** (ADR-0016 amendment of 2026-12-19, profile kind 18): its text block read
//! as Gemma 4's layered block, so the engine's lanes, rings, records, waves, cuts and chunk runs are Gemma 4's, and its
//! own figures (the post norms' epsilon, the head's logit scale, which layers rotate, the eight-bit activations) switch
//! the programs where the two models differ: the 6,656-wide norm, the head norm of 128 with its rotary over adjacent
//! pairs and its plain value head, the attention's sigmoid gate and the SwiGLU, the `Q4_K` products and the untied head.

use std::io;
use tenta_execution_artifact::{
    GEMMA4_FULL_ATTENTION, GEMMA4_SLIDING_ATTENTION, GEMMA4_VALUES_OWN, Gemma4Layer,
    Gemma4Metadata, MUSE_GLIMMER_FULL_ATTENTION, MUSE_GLIMMER_PAIRS_INTERLEAVED,
    MuseGlimmerMetadata, ResidentMetadata, gemma4_embedding_scale_bits,
};

/// **The Gemma 4 block a Muse Glimmer block is read as**: its widths, window, rotary base and epsilon, every layer its
/// own producer of two key heads of 128 and its own values, and the figures Gemma 4's admission holds (its embedding
/// scale, which Muse Glimmer's road never reads; its soft cap, which the host applies, ABI 71).
pub(crate) fn as_gemma4(block: &MuseGlimmerMetadata) -> Gemma4Metadata {
    Gemma4Metadata {
        hidden: block.hidden,
        query_heads: block.query_heads,
        vocabulary: block.vocabulary,
        context: block.context,
        sliding_window: block.sliding_window,
        per_layer_input: 0,
        sliding_rope_base_bits: block.rope_base_bits,
        full_rope_base_bits: block.rope_base_bits,
        soft_cap_bits: block.soft_cap_bits,
        embedding_scale_bits: gemma4_embedding_scale_bits(block.hidden),
        epsilon_bits: block.epsilon_bits,
        layers: block
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| Gemma4Layer {
                attention: if layer.attention == MUSE_GLIMMER_FULL_ATTENTION {
                    GEMMA4_FULL_ATTENTION
                } else {
                    GEMMA4_SLIDING_ATTENTION
                },
                producer: u32::try_from(index).unwrap_or(u32::MAX),
                feed_forward: block.feed_forward,
                head_width: block.head_width,
                kv_heads: block.kv_heads,
                values: GEMMA4_VALUES_OWN,
            })
            .collect(),
    }
}

/// **A resident image's metadata as the Gemma 4 road reads it**: a Muse Glimmer image's with its block read as Gemma
/// 4's ([`as_gemma4`]) beside its own, every other image's as it is. Every decode of the plugin reads it so.
pub(crate) fn onto_gemma4_road(mut metadata: ResidentMetadata) -> ResidentMetadata {
    if metadata.gemma4.is_none()
        && let Some(block) = &metadata.muse_glimmer
    {
        metadata.gemma4 = Some(as_gemma4(block));
    }
    metadata
}

/// The same resident block selects Muse allocations at pricing and load time.
pub(super) fn resident_block<'a>(
    metadata: &'a ResidentMetadata,
    block: &Gemma4Metadata,
) -> Option<&'a MuseGlimmerMetadata> {
    metadata
        .muse_glimmer
        .as_ref()
        .filter(|_| reads_as_muse(block))
}

/// **A layered shape as the Gemma 4 road prices it** (`tenta_pool_runtime::layered_of`, ABI 75): a Gemma 4 size's honest
/// shape and block, a Muse Glimmer size's honest shape and its block read as Gemma 4's ([`as_gemma4`]), none for a shape
/// with no layout.
///
/// # Errors
///
/// The shared sentences of `layered_of`.
pub(crate) fn layered_on_gemma4_road(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Result<Option<(tenta_core_types::ModelShape, Gemma4Metadata)>, &'static str> {
    Ok(match tenta_pool_runtime::layered_of(shape)? {
        None => None,
        Some(tenta_pool_runtime::LayeredShape::Gemma4 { shape, block }) => Some((shape, block)),
        Some(tenta_pool_runtime::LayeredShape::MuseGlimmer { shape, block }) => {
            Some((shape, as_gemma4(&block)))
        }
    })
}

/// **Muse Glimmer's own figures in the engine.**
#[derive(Clone, Debug)]
pub(crate) struct MuseFigures {
    /// The post norms' epsilon (`1e-8`).
    pub(crate) post_epsilon: f32,
    /// The head's `m` in `m · (W h)` (0.19611613).
    pub(crate) logit_scale: f32,
    /// Whether each layer rotates its queries and keys (the sliding layers; the full layers are NoPE).
    pub(crate) rotates: Vec<bool>,
    /// **Which passes' products read per-token eight-bit activations** (`tenta_quant::token_int8`, ADR-0050 amendment of
    /// 2026-12-19): the plan's `INT8` word on each activation role, admitted over the planes
    /// ([`super::Gemma4Engine::admit_muse_int8`]); the exact `Q4_K` products over the half tile otherwise.
    pub(crate) int8: crate::kernels::precision::TokenInt8,
}

/// **The refusal of a Muse Glimmer block this road does not read**: a Hugging Face release's halves rotary (the GGUF's
/// adjacent pairs are the head norm's), or a layer that rotates where it is full or keeps still where it slides.
pub(crate) const MUSE_SHAPE_REFUSED: &str = "a Muse Glimmer block this backend does not read: its rotary pairs are \
     not the GGUF's adjacent pairs, or a layer rotates where it does not slide";

impl MuseFigures {
    /// # Errors
    /// [`MUSE_SHAPE_REFUSED`].
    pub(crate) fn of(block: &MuseGlimmerMetadata) -> io::Result<Self> {
        let rotates: Vec<bool> = block
            .layers
            .iter()
            .map(|layer| layer.rotates != 0)
            .collect();
        let slides_where_rotates = block
            .layers
            .iter()
            .all(|layer| (layer.rotates != 0) == (layer.attention != MUSE_GLIMMER_FULL_ATTENTION));
        if block.rotary_pairs != MUSE_GLIMMER_PAIRS_INTERLEAVED || !slides_where_rotates {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                MUSE_SHAPE_REFUSED,
            ));
        }
        Ok(Self {
            post_epsilon: f32::from_bits(block.post_epsilon_bits),
            logit_scale: f32::from_bits(block.logit_scale_bits),
            rotates,
            int8: crate::kernels::precision::TokenInt8::NONE,
        })
    }
}

/// **Whether a model's shape is Muse Glimmer's**: a shape of layer kinds (ABI 75 `kv_layout`, which on this backend only
/// Gemma 4 and Muse Glimmer state) whose widest head is 128 wide, [`reads_as_muse`] read on the shape a plan is resolved
/// over.
pub(crate) fn shape_reads_as_muse(shape: &tenta_core_types::ModelShape) -> bool {
    shape.kv_layout.is_some()
        && shape.head_dim as u64 == crate::emitter::gemma4_program::MUSE_HEAD_WIDTH
}

/// **Whether a Gemma 4 road block is Muse Glimmer's** ([`as_gemma4`]'s): every layer's head is 128 wide, which no Gemma
/// 4 size's is (E2B, E4B, the 12B and the 31B have heads of 256 and 512). One reading for the engine and its price.
pub(crate) fn reads_as_muse(block: &Gemma4Metadata) -> bool {
    !block.layers.is_empty()
        && block.layers.iter().all(|layer| {
            u64::from(layer.head_width) == crate::emitter::gemma4_program::MUSE_HEAD_WIDTH
        })
}

/// **Bytes of a `Q4_K` block's head**: its `d`, its `dmin` and its twelve packed scale bytes, all `tenta_quant::q4_k_one_run`
/// reads of it.
const Q4_K_HEAD_BYTES: usize = 16;

/// **A load's watch for a product plane off the trained grid** (ADR-0050 amendment of 2026-12-19, admission): every
/// weights write of a Muse Glimmer image's `Q4_K` product planes (every one but the word table, which no product reads)
/// has each superblock's head read as it arrives (`tenta_quant::q4_k_one_run`), so the first plane holding one that is not
/// one run is named at the seal, and the exact products serve it; a head a write's edge cuts is kept until its other part
/// arrives.
#[derive(Debug, Default)]
pub(crate) struct GridWatch {
    /// The first plane found off the grid.
    off: Option<String>,
    /// Heads a write's edge cut: `(tensor, block)` to the bytes seen and a bit a byte.
    parts: std::collections::HashMap<(usize, u64), ([u8; Q4_K_HEAD_BYTES], u16)>,
}

impl GridWatch {
    /// **Whether a load of `profile` watches a tensor** named `name` of `encoding` in weights span `span`: a Muse Glimmer
    /// image's `Q4_K` product planes.
    pub(crate) fn watches(profile: &str, (name, encoding, span): (&str, u32, u32)) -> bool {
        profile == tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME
            && encoding == tenta_execution_artifact::MUSE_GLIMMER_Q4_K
            && span == 0
            && name != "token_embd.weight"
    }

    /// **Reads the heads of `bytes`, written at `relative` within tensor `index` (`name`)**: each head whole in them checked
    /// on up to `threads` threads, a head cut by their edges kept until it is whole.
    pub(crate) fn watch(
        &mut self,
        (index, name): (usize, &str),
        relative: u64,
        bytes: &[u8],
        threads: usize,
    ) {
        if self.off.is_some() || bytes.is_empty() {
            return;
        }
        let block = tenta_quant::Q4_K_BLOCK_BYTES as u64;
        let end = relative + bytes.len() as u64;
        let (first, last) = (relative / block, (end - 1) / block);
        let head_of = |k: u64| k * block..k * block + Q4_K_HEAD_BYTES as u64;
        let whole = |k: u64| {
            let head = head_of(k);
            head.start >= relative && head.end <= end
        };
        let one_run = |head: &[u8]| {
            let mut block = [0_u8; tenta_quant::Q4_K_BLOCK_BYTES];
            block[..Q4_K_HEAD_BYTES].copy_from_slice(head);
            tenta_quant::q4_k_one_run(&block).is_some()
        };
        // the heads whole in the write, in parts a thread
        let inner = (first..=last).filter(|&k| whole(k));
        let (low, count) = match (inner.clone().next(), inner.count()) {
            (Some(low), count) => (low, count as u64),
            (None, _) => (0, 0),
        };
        let per = count.div_ceil(threads.max(1) as u64).max(1);
        let all = std::thread::scope(|scope| {
            let parts: Vec<_> = (0..count)
                .step_by(per as usize)
                .map(|from| {
                    let to = (from + per).min(count);
                    scope.spawn(move || {
                        (low + from..low + to).all(|k| {
                            let at = (k * block - relative) as usize;
                            one_run(&bytes[at..at + Q4_K_HEAD_BYTES])
                        })
                    })
                })
                .collect();
            parts.into_iter().all(|part| part.join().unwrap_or(false))
        });
        let mut off = !all;
        // the heads the write's edges cut
        for k in [first, last] {
            let head = head_of(k);
            if whole(k) || head.end <= relative || head.start >= end {
                continue;
            }
            let (bytes_seen, mask) = self
                .parts
                .entry((index, k))
                .or_insert(([0; Q4_K_HEAD_BYTES], 0));
            for at in head.start.max(relative)..head.end.min(end) {
                let byte = (at - head.start) as usize;
                bytes_seen[byte] = bytes[(at - relative) as usize];
                *mask |= 1 << byte;
            }
            if *mask == u16::MAX {
                let head = *bytes_seen;
                self.parts.remove(&(index, k));
                off |= !one_run(&head);
            }
        }
        if off {
            self.off = Some(name.to_owned());
        }
    }

    /// The first plane found off the grid, `None` where every head read is one run.
    pub(crate) fn off_grid(&self) -> Option<&str> {
        self.off.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::GridWatch;

    /// A `Q4_K` block of one run (`sc` 5 and `m` 3 in every sub-block, `d` and `dmin` 1.0), its sub-block `odd`'s scale 6
    /// where asked.
    fn block(odd: Option<usize>) -> [u8; tenta_quant::Q4_K_BLOCK_BYTES] {
        let mut block = [0_u8; tenta_quant::Q4_K_BLOCK_BYTES];
        block[..4].copy_from_slice(&[0x00, 0x3c, 0x00, 0x3c]);
        let scales = &mut block[4..16];
        scales[..4].fill(5);
        scales[4..8].fill(3);
        scales[8..].fill(0x35);
        if let Some(odd) = odd {
            scales[odd] = 6;
        }
        block
    }

    /// The plane's bytes written in the pieces `cuts` makes of them, in `order`.
    fn watched(plane: &[u8], cuts: &[usize], order: &[usize]) -> Option<String> {
        let mut edges = vec![0];
        edges.extend_from_slice(cuts);
        edges.push(plane.len());
        let mut grid = GridWatch::default();
        for &piece in order {
            let (from, to) = (edges[piece], edges[piece + 1]);
            grid.watch((4, "blk.0.ffn_up.weight"), from as u64, &plane[from..to], 3);
        }
        grid.off_grid().map(str::to_owned)
    }

    /// **The watch names a plane holding a superblock off the trained grid, and only such a plane**, its head whole in a
    /// write or cut by a write's edge (inside the head, at its first byte, past it), the pieces in any order: forty
    /// blocks of one run pass at every cut, and one block whose second sub-block's scale differs is found wherever it
    /// lies.
    ///
    /// **Mutation caught.** A head cut by an edge left unread passes the odd block where its head is cut (1,880); a head
    /// read at the block's end (`(k + 1) · 144 − 16`) passes it everywhere.
    #[test]
    fn the_grid_watch_names_a_plane_off_the_trained_grid_at_every_cut() {
        let cuts: [&[usize]; 4] = [&[], &[1_880], &[1_872, 1_888], &[100, 1_010, 1_874, 4_000]];
        for odd in [None, Some(13), Some(0), Some(39)] {
            let plane: Vec<u8> = (0..40)
                .flat_map(|k| block((odd == Some(k)).then_some(1)))
                .collect();
            for cut in cuts {
                let forward: Vec<usize> = (0..=cut.len()).collect();
                let backward: Vec<usize> = forward.iter().rev().copied().collect();
                for order in [forward, backward] {
                    let found = watched(&plane, cut, &order);
                    assert_eq!(
                        found.is_some(),
                        odd.is_some(),
                        "odd {odd:?} cut {cut:?} order {order:?}"
                    );
                }
            }
        }
        assert!(GridWatch::watches(
            tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME,
            (
                "blk.0.ffn_up.weight",
                tenta_execution_artifact::MUSE_GLIMMER_Q4_K,
                0
            )
        ));
        assert!(!GridWatch::watches(
            tenta_execution_artifact::MUSE_GLIMMER_TEXT_PROFILE_NAME,
            (
                "token_embd.weight",
                tenta_execution_artifact::MUSE_GLIMMER_Q4_K,
                0
            )
        ));
    }
}
