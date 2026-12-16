// =============================================================================
// File: dense_shard.rs
// Description: What one rank of a tensor group of the dense engine holds: its piece of every tensor of the weights
//              span as the shared residency rule's runs cut it (`ShardModel::split_runs`), read as the ggml rows the
//              dense engine's one-card fill repacks, and the check that a rank read exactly what the rule names.
// Example: let cut = DenseCut::of(&model, rank, ranks)?;
//          let mut source = DenseShardSource { inner: &mut weights, records, read: &read, cut: &cut, held: vec![] };
// =============================================================================

//! **The cut is the shared rule's, read.** Rank `r` of `N` keeps what `tenta_tensor_parallel::residency` names for
//! the dense engine, the rule the host's span ledger and AMD's dense group read: its rows of `ffn_gate`, `ffn_up`,
//! `attn_q`, `attn_k` and `attn_v` (whole 256-row units of the feed-forward, its key heads and the query heads that
//! read them), its 256-column steps of every row of `ffn_down` and, past a pair, of `attn_output`; the embedding, the
//! head and every norm whole. This module does no slicing arithmetic of its own: a split tensor's piece is its kept
//! runs of the weights span packed in order, its shape the one [`SplitRuns`] states.
//!
//! **Why the packed runs are the engine's rows.** The dense profile stores `Q4_K` and `Q6_K` as ggml's rows (codes 3
//! and 4), each a row of self-contained 256-element super-blocks; the Gemma 4 profile stores its matrices as GGUF's
//! `Q4_0` rows, each a row of self-contained 32-element blocks, so a 256-column step is eight of them. A row share's run is whole rows; a contraction
//! share's runs are each row's own super-blocks of its steps, so packed they are rows of the piece's width. Either is
//! the ggml rows [`WeightSource::kquant`] answers, and the one-card fill repacks them tile-major as it repacks a whole
//! matrix (a row share is whole 32-row groups, so whole 16-row tiles). The cut reads bytes per step, so any encoding
//! stored as rows of whole steps is one road; an interleaved record's runs are groups of 32 rows, not ggml rows, and
//! a split one is refused by name.

use std::collections::BTreeMap;

use tenta_execution_artifact::{COMPONENT_WEIGHTS, ResidentMetadataSource};
use tenta_tensor_parallel::residency::{
    AttentionCut, AttentionInputs, AttentionSplit, ShardEngine, ShardModel, SplitRuns,
    attention_split,
};

use crate::engine::{EngineError, KQuantWeight, Mxfp4Weight, WeightKind, WeightSource};

type R<T> = Result<T, EngineError>;

fn refused(why: String) -> EngineError {
    EngineError(why)
}

/// **Rank `rank`'s cut of a dense model over `ranks` cards**: the residency rule's runs of every split tensor, keyed by
/// the tensor's offset in the weights span, under the attention's key-head split.
pub(crate) struct DenseCut<'m> {
    model: &'m ShardModel,
    rank: usize,
    ranks: usize,
    attention: AttentionCut,
    splits: BTreeMap<u64, SplitRuns>,
}

/// **A rank's piece of one tensor**: the runs of the weights span it packs, in order, and its `k` (elements a row)
/// and `n` (rows).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RankPiece {
    pub runs: Vec<(u64, u64)>,
    pub k: u32,
    pub n: u32,
    /// Whether the cut splits the tensor (a whole tensor's one run is its extent).
    pub split: bool,
}

impl RankPiece {
    /// The bytes the piece packs.
    pub(crate) fn bytes(&self) -> u64 {
        self.runs.iter().map(|(start, end)| end - start).sum()
    }

    /// **The piece's bytes**: each run read by `read` (an offset of the weights span and the bytes to fill), packed in
    /// order.
    ///
    /// # Errors
    /// What `read` refuses, or a piece past the host's memory.
    pub(crate) fn read(&self, read: &dyn Fn(u64, &mut [u8]) -> R<()>) -> R<Vec<u8>> {
        let total = usize::try_from(self.bytes())
            .map_err(|_| refused("a piece past the host's memory".to_owned()))?;
        let mut out = vec![0_u8; total];
        let mut at = 0_usize;
        for (start, end) in &self.runs {
            let length = (end - start) as usize;
            read(*start, &mut out[at..at + length])?;
            at += length;
        }
        Ok(out)
    }
}

impl<'m> DenseCut<'m> {
    /// **Rank `rank`'s cut of `model`** (the residency rule's reading of the manifest), refused by name where the dense
    /// group does not run the model: a model of the hybrid engine, an attention the rule keeps whole over `ranks` cards
    /// (each card would attend every head, and the dense group splits its attention by key heads), or a cut the rule
    /// refuses (a feed-forward that is not whole 256-row units, an odd count of units on a pair, a rank outside the
    /// group).
    ///
    /// # Errors
    /// Each refusal names its reason.
    pub(crate) fn of(model: &'m ShardModel, rank: usize, ranks: usize) -> R<Self> {
        if model.engine != ShardEngine::Dense {
            return Err(refused(
                "the dense engine's tensor group cuts a model of the dense engine; this manifest's schedule is the \
                 hybrid engine's"
                    .to_owned(),
            ));
        }
        // a shape of layer kinds (Gemma 4) is cut layer by layer, each by its own kind's heads
        // (`tp::gemma4_group::rank_heads` holds every layer to a split the program runs)
        let attention = match attention_split(&model.shape, ranks, AttentionInputs::default()) {
            _ if model.shape.layer_kinds.is_some() => AttentionCut::Layered,
            AttentionSplit::Whole(why) => {
                return Err(refused(format!(
                    "the dense engine's tensor group splits its attention by key heads, and over {ranks} cards this \
                     model's attention stays whole ({}): {} query heads over {} key heads of {}",
                    why.reason(),
                    model.shape.query_heads,
                    model.shape.kv_heads,
                    model.shape.head_dim
                )));
            }
            split => split.cut(),
        };
        let splits = model
            .split_runs(rank, ranks, attention)
            .map_err(|error| {
                refused(format!(
                    "the dense engine's tensor group cannot cut this model over {ranks} cards: {error}"
                ))
            })?
            .into_iter()
            .map(|split| (split.extent.0, split))
            .collect();
        Ok(Self {
            model,
            rank,
            ranks,
            attention,
            splits,
        })
    }

    /// **The piece of the tensor at `extent` of the weights span** whose whole shape is `whole` (`k`, `n`): its kept
    /// runs and the rule's shape where the cut splits it, the extent whole otherwise.
    ///
    /// # Errors
    /// A tensor that starts where a split tensor does and ends elsewhere, or a piece past 32 bits.
    pub(crate) fn piece(&self, extent: (u64, u64), whole: (u32, u32)) -> R<RankPiece> {
        let Some(split) = self.splits.get(&extent.0) else {
            return Ok(RankPiece {
                runs: vec![extent],
                k: whole.0,
                n: whole.1,
                split: false,
            });
        };
        if split.extent != extent {
            return Err(refused(format!(
                "a tensor at {}..{} of the weights span where the cut splits {}..{}: the records are not the \
                 manifest's tensors",
                extent.0, extent.1, split.extent.0, split.extent.1
            )));
        }
        let narrow = |value: usize| {
            u32::try_from(value).map_err(|_| refused(format!("a piece of {value} past 32 bits")))
        };
        Ok(RankPiece {
            runs: split.kept.clone(),
            k: narrow(split.columns)?,
            n: narrow(split.rows)?,
            split: true,
        })
    }

    /// **The rank's shape and where its attended rows go**, read off its pieces of layer zero (every layer is cut alike):
    /// its query and key heads from `attn_q`'s and `attn_k`'s rows, its feed-forward from `ffn_gate`'s, and the whole
    /// attention width where the rule keeps `attn_output` whole (its columns past the rank's attention: a pair gathers
    /// them), `None` where the rank holds its own columns of it.
    ///
    /// # Errors
    /// A model of no layer or no attention, or pieces that are no whole heads of `whole`.
    pub(crate) fn rank_shape(
        &self,
        whole: &crate::dense::DenseShape,
    ) -> R<(crate::dense::DenseShape, Option<u32>)> {
        let layer = self
            .model
            .layers
            .first()
            .ok_or_else(|| refused("a dense model of no layer".to_owned()))?;
        let attention = layer
            .attention
            .as_ref()
            .ok_or_else(|| refused("a dense model's layer zero names no attention".to_owned()))?;
        let piece = |tensor: &tenta_tensor_parallel::residency::ShardTensor, role: &str| {
            let narrow = |value: usize| {
                u32::try_from(value).map_err(|_| refused(format!("{role}: a width past 32 bits")))
            };
            self.piece(
                (tensor.offset, tensor.offset + tensor.length),
                (narrow(tensor.columns)?, narrow(tensor.rows)?),
            )
        };
        let heads = |rows: u32, role: &str| -> R<u32> {
            if whole.head_dim != 0 && rows.is_multiple_of(whole.head_dim) {
                Ok(rows / whole.head_dim)
            } else {
                Err(refused(format!(
                    "rank {} of {}: {role}'s {rows} rows are no whole heads of {}",
                    self.rank, self.ranks, whole.head_dim
                )))
            }
        };
        let key = attention
            .key
            .as_ref()
            .ok_or_else(|| refused("a dense model's layer zero names no attn_k".to_owned()))?;
        let output = attention
            .output
            .as_ref()
            .ok_or_else(|| refused("a dense model's layer zero names no attn_output".to_owned()))?;
        let q_heads = heads(piece(&attention.query, "attn_q")?.n, "attn_q")?;
        let kv_heads = heads(piece(key, "attn_k")?.n, "attn_k")?;
        let feed_forward = piece(&layer.ffn_gate, "ffn_gate")?.n;
        let output_k = piece(output, "attn_output")?.k;
        let shape = crate::dense::DenseShape {
            q_heads,
            kv_heads,
            feed_forward,
            ..*whole
        };
        Ok((
            shape,
            (output_k != q_heads * whole.head_dim).then_some(output_k),
        ))
    }

    /// **The weight bytes the rule places on the rank** (`ShardModel::rank_weight_bytes`): its tensors and the span's
    /// bytes between them, the figure the group's placement answers.
    ///
    /// # Errors
    /// What the rule refuses.
    pub(crate) fn rank_weight_bytes(&self) -> R<u64> {
        self.model
            .rank_weight_bytes(self.rank, self.ranks, self.attention)
            .map_err(|error| refused(format!("rank {} of {}: {error}", self.rank, self.ranks)))
    }

    /// **The bytes the rank's weights take on its card**: the dense engine's upload of the manifest's `tensors` under
    /// `profile` (`held::weights_on_card_bytes`, the one card's pricing of the same build), each tensor the cut splits
    /// at its piece's dimensions and bytes. The rank's build counts the same allocations (`DenseEngine::held_on_card_bytes`).
    ///
    /// # Errors
    /// A piece the cut refuses, or tensors the dense pricing does not model.
    pub(crate) fn rank_weights_on_card(
        &self,
        profile: &str,
        tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
        integrated: bool,
    ) -> R<u64> {
        let narrow = |value: u64, name: &str| {
            u32::try_from(value).map_err(|_| refused(format!("{name}: a width past 32 bits")))
        };
        let pieces = tensors
            .iter()
            .map(|tensor| {
                let whole = match tensor.dimensions.as_slice() {
                    [k, n] if tensor.span == COMPONENT_WEIGHTS => {
                        (narrow(*k, &tensor.name)?, narrow(*n, &tensor.name)?)
                    }
                    _ => return Ok(tensor.clone()),
                };
                let piece = self.piece((tensor.offset, tensor.offset + tensor.length), whole)?;
                Ok(if piece.split {
                    tenta_execution_artifact::ManifestTensorDescriptor {
                        dimensions: vec![u64::from(piece.k), u64::from(piece.n)],
                        length: piece.bytes(),
                        ..tensor.clone()
                    }
                } else {
                    tensor.clone()
                })
            })
            .collect::<R<Vec<_>>>()?;
        crate::engine::held::weights_on_card_bytes(profile, &pieces, None, integrated, 0)
            .ok_or_else(|| {
                refused(format!(
                    "rank {} of {}: the dense pricing models no upload of this manifest's tensors",
                    self.rank, self.ranks
                ))
            })
    }

    /// **Holds what a rank read to the rule**: `read` (ranges of the weights span, in any order) must be the ranges
    /// the rule answers for the rank over `base`, the extents of every tensor of the weights span
    /// (`ShardModel::rank_ranges`). Answers the bytes held, which are `ShardModel::rank_weight_bytes` less the
    /// span's bytes between its tensors (alignment), which no tensor holds and no rank reads.
    ///
    /// # Errors
    /// A rank that read another range than the rule names, or tensors whose extents overlap.
    pub(crate) fn hold_to_residency(&self, base: &[(u64, u64)], read: &[(u64, u64)]) -> R<u64> {
        let residency = |error: tenta_tensor_parallel::error::TensorParallelError| {
            refused(format!("rank {} of {}: {error}", self.rank, self.ranks))
        };
        let named = self
            .model
            .rank_ranges(base, self.rank, self.ranks, self.attention)
            .map_err(residency)?;
        let mut held = read.to_vec();
        held.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(held.len());
        for (start, end) in held {
            match merged.last_mut() {
                Some(last) if start <= last.1 => last.1 = last.1.max(end),
                _ => merged.push((start, end)),
            }
        }
        let bytes = |ranges: &[(u64, u64)]| ranges.iter().map(|(a, b)| b - a).sum::<u64>();
        if merged != named {
            return Err(refused(format!(
                "rank {} of {} read {} bytes in {} ranges of the weights span and the residency rule names {} bytes \
                 in {}: the rank's pieces are not its share",
                self.rank,
                self.ranks,
                bytes(&merged),
                merged.len(),
                bytes(&named),
                named.len()
            )));
        }
        let whole = self
            .model
            .rank_weight_bytes(self.rank, self.ranks, self.attention)
            .map_err(residency)?;
        let mut extents = base.to_vec();
        extents.sort_unstable();
        let between = self.model.arena_bytes.saturating_sub(bytes(&extents));
        if bytes(&named) != whole.saturating_sub(between) {
            return Err(refused(format!(
                "rank {} of {} holds {} bytes of tensors and the residency rule places {whole} with {between} \
                 between them",
                self.rank,
                self.ranks,
                bytes(&named)
            )));
        }
        Ok(bytes(&named))
    }
}

/// **Whether the cut may split `record`**: a matrix stored row-major in whole steps, its runs the rows its product reads
/// (`Q4_K` and `Q6_K` as ggml's rows, codes 3 and 4; `Q4_0` as GGUF stores it, Gemma 4's matrices), at no group shift.
///
/// # Errors
/// Any other encoding or an interleaved record, by name.
pub(crate) fn admit_split_record(record: &ResidentMetadataSource) -> R<()> {
    // a K-quant record counts its 32-row groups (`destination_groups`) at shift 0 too: the shift alone names an interleave
    if record.destination_group_shift == 0
        && matches!(
            record.destination_encoding,
            3 | 4 | tenta_core_types::encoding_code::Q4_0_SOURCE
        )
    {
        return Ok(());
    }
    Err(refused(format!(
        "the dense engine's tensor group cuts matrices stored row-major in whole steps (Q4_K and Q6_K as ggml's rows, \
         codes 3 and 4, and Q4_0, code {}); {} is destination encoding {} at group shift {}",
        tenta_core_types::encoding_code::Q4_0_SOURCE,
        record.name,
        record.destination_encoding,
        record.destination_group_shift
    )))
}

/// **A rank's weights**: every tensor of `inner` (the whole model's one-card source over the same records), each
/// split tensor of the weights span answered as the rank's piece read through `read`, every other one whole through
/// `inner`. `held` gathers the ranges of the weights span the rank read, for [`Self::hold_to_residency`].
pub(crate) struct DenseShardSource<'a> {
    pub inner: &'a mut dyn WeightSource,
    /// The records of the sealed arena, sorted by name.
    pub records: &'a [ResidentMetadataSource],
    /// Reads bytes at an offset of the weights span.
    pub read: &'a dyn Fn(u64, &mut [u8]) -> R<()>,
    pub cut: &'a DenseCut<'a>,
    pub held: Vec<(u64, u64)>,
}

impl DenseShardSource<'_> {
    /// The record named `name`.
    fn record(&self, name: &str) -> R<&ResidentMetadataSource> {
        crate::plugin::source_named(self.records, name)
            .ok_or_else(|| refused(format!("no resident tensor {name}")))
    }

    /// **The rank's piece of record `name`**; `None` for a record of the constants span, which the rule never cuts.
    fn piece(&self, name: &str) -> R<Option<RankPiece>> {
        let record = self.record(name)?;
        if record.destination_span != COMPONENT_WEIGHTS {
            return Ok(None);
        }
        let extent = (
            record.destination_offset,
            record
                .destination_offset
                .checked_add(record.destination_length)
                .ok_or_else(|| refused(format!("resident tensor {name} past u64")))?,
        );
        let narrow = |value: u64| {
            u32::try_from(value).map_err(|_| refused(format!("{name}: a width past 32 bits")))
        };
        let whole = match record.source_dimensions.as_slice() {
            [k] => (narrow(*k)?, 1),
            [k, n] => (narrow(*k)?, narrow(*n)?),
            other => {
                return Err(refused(format!(
                    "resident tensor {name} has dimensions {other:?}, not a matrix's"
                )));
            }
        };
        let piece = self.cut.piece(extent, whole)?;
        if piece.split {
            admit_split_record(record)?;
        }
        Ok(Some(piece))
    }

    /// **Holds what the rank read to the residency rule** ([`DenseCut::hold_to_residency`] over every record of the
    /// weights span): the bytes of tensors the rank holds.
    ///
    /// # Errors
    /// A rank that read another range than the rule names.
    pub(crate) fn hold_to_residency(&self) -> R<u64> {
        let base: Vec<(u64, u64)> = self
            .records
            .iter()
            .filter(|record| record.destination_span == COMPONENT_WEIGHTS)
            .map(|record| {
                (
                    record.destination_offset,
                    record.destination_offset + record.destination_length,
                )
            })
            .collect();
        self.cut.hold_to_residency(&base, &self.held)
    }
}

impl WeightSource for DenseShardSource<'_> {
    /// A launch word every rank reads whole.
    fn scalar(&mut self, name: &str) -> R<Option<f32>> {
        self.inner.scalar(name)
    }

    /// The dense group reads K-quants and `f32` constants; an MXFP4 matrix is the hybrid group's.
    fn mxfp4(&mut self, name: &str) -> R<Mxfp4Weight> {
        Err(refused(format!(
            "{name}: the dense engine's tensor group reads K-quant and f32 tensors, not MXFP4"
        )))
    }

    /// A BF16 tensor is the hybrid group's, as MXFP4 is.
    fn bf16(&mut self, name: &str) -> R<Vec<u8>> {
        Err(refused(format!(
            "{name}: the dense engine's tensor group reads K-quant and f32 tensors, not BF16"
        )))
    }

    fn kind(&mut self, name: &str) -> R<WeightKind> {
        self.inner.kind(name)
    }

    /// The rank's piece's `(k, n)` where the cut splits the tensor, the whole tensor's otherwise.
    fn dims(&mut self, name: &str) -> R<(u32, u32)> {
        match self.piece(name)? {
            Some(piece) if piece.split => Ok((piece.k, piece.n)),
            _ => self.inner.dims(name),
        }
    }

    /// The rank's piece of ggml's rows, read run by run, where the cut splits the tensor; the whole tensor through the
    /// inner source otherwise.
    fn kquant(&mut self, name: &str) -> R<KQuantWeight> {
        match self.piece(name)? {
            Some(piece) if piece.split => {
                let raw = piece.read(self.read)?;
                self.held.extend_from_slice(&piece.runs);
                Ok(KQuantWeight {
                    raw,
                    k: piece.k,
                    n: piece.n,
                })
            }
            Some(piece) => {
                let whole = self.inner.kquant(name)?;
                self.held.extend_from_slice(&piece.runs);
                Ok(whole)
            }
            None => self.inner.kquant(name),
        }
    }

    /// A tensor of `f32` values, whole: the rule cuts no vector.
    fn f32s(&mut self, name: &str) -> R<Vec<u8>> {
        match self.piece(name)? {
            Some(piece) if piece.split => Err(refused(format!(
                "{name}: the dense engine's tensor group reads f32 tensors whole, and the cut splits this one"
            ))),
            Some(piece) => {
                let whole = self.inner.f32s(name)?;
                self.held.extend_from_slice(&piece.runs);
                Ok(whole)
            }
            None => self.inner.f32s(name),
        }
    }
}

#[cfg(test)]
#[path = "dense_shard_tests.rs"]
mod tests;
