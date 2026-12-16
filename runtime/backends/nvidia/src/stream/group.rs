// =============================================================================
// File: stream/group.rs
// Description: A rank of the `Stream` engine's tensor group (design A, ADR-0049 amendment of 2026-12-16): its place
//              (its whole experts, its sequence slice), its shape (its own heads, its shared expert's laid width) and the
//              piece of every tensor it holds by the shared rule `tenta_tensor_parallel::residency::StreamGroupShape`,
//              cut from the record's bytes as the file stores them.
// Example: let cut = RankCut::of(&metadata, &engine, 1, 2)?; let bytes = cut.piece_of(name, &read)?;
// =============================================================================

//! **A rank is the one-card engine over its own pieces.** The rank's [`super::StreamEngineShape`] states its query and
//! key heads, its recurrence's key and value heads and its shared expert's laid width ([`RankCut::shape`]), so the
//! engine's buffers, pool, pages and kernels are cut for its share unchanged; its whole experts are named by its
//! [`GroupPlace`], which the routed block's ordering reads (`stream_group`'s `first`). Each tensor the rule splits is
//! named a [`RankPiece`]: the engine's cut sizes its destination by the piece, and the group's fill pulls the piece's bytes
//! ([`RankPiece::cut`]). Every other tensor is whole, its bytes as they lie.
//!
//! **The pieces of a rank of `N`** (rank `r`; Qwen4-35B-A3B's names):
//!
//! - `ffn_gate_up_exps` (or `ffn_gate_exps` and `ffn_up_exps`) and `ffn_down_exps`: the rank's experts' planes, one run;
//! - `attn_qkv_gate` (the joined `[q k v | z]`): the rows [`StreamGroupShare::joined_rows`] names, in its order;
//!   `ssm_conv1d`: the same channels' taps; `ssm_beta_alpha`: the rank's value heads' rows of each half; `ssm_a` and
//!   `ssm_dt.bias`: its value heads; `ssm_out`: its value columns;
//! - `attn_q`: its query heads' query and gate rows; `attn_k` and `attn_v`: its key heads' rows; `attn_output`: its
//!   query heads' columns;
//! - `ffn_gate_shexp` and `ffn_up_shexp`: its shared rows, then zero rows to the laid width; `ffn_down_shexp`: the same
//!   columns, then zero columns;
//! - every other tensor whole (the vocabulary head on rank zero alone, which runs the final mix and the head).

use std::collections::HashMap;
use std::ops::Range;

use tenta_execution_artifact::{
    ResidentMetadata, StreamForm, StreamGateUp, StreamMixerTensors, StreamTensors,
};
use tenta_tensor_parallel::residency::{RecurrenceFacts, StreamGroupShape, StreamGroupShare};

use crate::engine::{EngineError, EngineShape};

type R<T> = Result<T, EngineError>;

/// **A rank's place in the group**: its rank, the group's size, its whole experts and its sequence slice of its key
/// heads (one slice where the group does not pass the key heads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GroupPlace {
    pub(crate) rank: u32,
    pub(crate) ranks: u32,
    pub(crate) first_expert: u32,
    pub(crate) own_experts: u32,
    pub(crate) slice: u32,
    pub(crate) slices: u32,
}

/// **The piece of a tensor a rank holds**, as the file stores the tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RankPiece {
    /// Runs of a row-major matrix's rows (whole rows of its bytes), then zero rows to `laid` rows.
    Rows {
        runs: Vec<Range<usize>>,
        laid: usize,
    },
    /// Contraction columns of a `Q8_0` matrix: each row's blocks of `columns`, then zero blocks to `laid` columns.
    Columns { columns: Range<usize>, laid: usize },
    /// The planes of an expert tensor laid end to end.
    Experts(Range<usize>),
    /// Runs of a vector's values (`f32`).
    Values(Vec<Range<usize>>),
}

impl RankPiece {
    /// The rows the piece lays (a [`RankPiece::Rows`]'s `laid`), else `whole`.
    pub(crate) fn rows(&self, whole: u32) -> u32 {
        match self {
            Self::Rows { laid, .. } => *laid as u32,
            _ => whole,
        }
    }

    /// The columns the piece lays (a [`RankPiece::Columns`]'s `laid`), else `whole`.
    pub(crate) fn columns(&self, whole: u32) -> u32 {
        match self {
            Self::Columns { laid, .. } => *laid as u32,
            _ => whole,
        }
    }

    /// The values the piece holds (a [`RankPiece::Values`]'s count), else `whole`.
    pub(crate) fn values(&self, whole: u64) -> u64 {
        match self {
            Self::Values(runs) => runs.iter().map(|run| run.len() as u64).sum(),
            _ => whole,
        }
    }

    /// **The piece's bytes of a record of `length` bytes** (`rows` rows, `planes` planes), read by `read(offset,
    /// into)` at offsets inside the record: only the runs the piece holds are read.
    ///
    /// # Errors
    /// A record that is not whole rows, blocks or planes of the piece, or what `read` refuses.
    pub(crate) fn cut(
        &self,
        (length, rows, planes): (usize, usize, usize),
        read: &dyn Fn(usize, &mut [u8]) -> R<()>,
    ) -> R<Vec<u8>> {
        let whole =
            |what: &str| EngineError(format!("a record of {length} bytes is not whole {what}"));
        match self {
            Self::Rows { runs, laid } => {
                if rows == 0 || !length.is_multiple_of(rows) {
                    return Err(whole("rows"));
                }
                let row = length / rows;
                let mut bytes = Vec::with_capacity(laid * row);
                for run in runs {
                    if run.end > rows {
                        return Err(whole("rows of the piece"));
                    }
                    let at = bytes.len();
                    bytes.resize(at + run.len() * row, 0);
                    read(run.start * row, &mut bytes[at..])?;
                }
                if bytes.len() > laid * row {
                    return Err(whole("rows within the laid width"));
                }
                bytes.resize(laid * row, 0);
                Ok(bytes)
            }
            Self::Columns { columns, laid } => {
                if rows == 0
                    || !length.is_multiple_of(rows)
                    || !(length / rows).is_multiple_of(super::Q8_BLOCK_BYTES)
                {
                    return Err(whole("Q8_0 rows"));
                }
                if !columns.start.is_multiple_of(32)
                    || !columns.end.is_multiple_of(32)
                    || !laid.is_multiple_of(32)
                {
                    return Err(whole("32-column blocks of the piece"));
                }
                let row = length / rows;
                let (first, count, laid_blocks) =
                    (columns.start / 32, columns.len() / 32, laid / 32);
                if (first + count) * super::Q8_BLOCK_BYTES > row || count > laid_blocks {
                    return Err(whole("blocks of the piece"));
                }
                let mut whole_row = vec![0_u8; row];
                let mut bytes = Vec::with_capacity(rows * laid_blocks * super::Q8_BLOCK_BYTES);
                for r in 0..rows {
                    read(r * row, &mut whole_row)?;
                    bytes.extend_from_slice(
                        &whole_row[first * super::Q8_BLOCK_BYTES
                            ..(first + count) * super::Q8_BLOCK_BYTES],
                    );
                    bytes.resize(
                        bytes.len() + (laid_blocks - count) * super::Q8_BLOCK_BYTES,
                        0,
                    );
                }
                Ok(bytes)
            }
            Self::Experts(experts) => {
                if planes == 0 || !length.is_multiple_of(planes) || experts.end > planes {
                    return Err(whole("expert planes"));
                }
                let plane = length / planes;
                let mut bytes = vec![0_u8; experts.len() * plane];
                read(experts.start * plane, &mut bytes)?;
                Ok(bytes)
            }
            Self::Values(runs) => {
                let mut bytes = Vec::new();
                for run in runs {
                    if run.end * 4 > length {
                        return Err(whole("values of the piece"));
                    }
                    let at = bytes.len();
                    bytes.resize(at + run.len() * 4, 0);
                    read(run.start * 4, &mut bytes[at..])?;
                }
                Ok(bytes)
            }
        }
    }
}

/// **The rule's figures of a `qwen4-exp` model** of `engine` (its heads, its recurrence) and its stream block's experts
/// and shared expert's width.
///
/// # Errors
/// A model with no stream block.
pub(crate) fn group_shape(
    engine: &EngineShape,
    metadata: &ResidentMetadata,
) -> R<StreamGroupShape> {
    let shape = super::StreamEngineShape::of(engine, &metadata.shape)?;
    Ok(StreamGroupShape {
        query_heads: engine.q_heads as usize,
        kv_heads: engine.kv_heads as usize,
        head_dim: engine.head_dim as usize,
        recurrence: RecurrenceFacts {
            value_heads: engine.value_heads as usize,
            key_heads: engine.key_heads as usize,
            state: engine.width as usize,
        },
        experts: shape.experts as usize,
        shared_width: shape.shared_width as usize,
    })
}

/// **Rank `rank` of `ranks`'s cut of a `qwen4-exp` model**: its share by the shared rule, its place, its engine shape
/// and the piece of every tensor the rule splits, by the tensor's GGUF name.
#[derive(Clone, Debug)]
pub(crate) struct RankCut {
    pub(crate) share: StreamGroupShare,
    pub(crate) place: GroupPlace,
    pub(crate) pieces: HashMap<String, RankPiece>,
    /// The final mix's and the head's tensors, which rank zero alone reads.
    pub(crate) head: Vec<String>,
}

impl RankCut {
    /// **The cut of rank `rank` of `ranks`** of the model `metadata` describes, whose engine shape is `engine`.
    ///
    /// # Errors
    /// What the rule refuses (by name), or a model whose tensors are not the stream's.
    pub(crate) fn of(
        metadata: &ResidentMetadata,
        engine: &EngineShape,
        rank: usize,
        ranks: usize,
    ) -> R<Self> {
        let whole = group_shape(engine, metadata)?;
        let shares = whole
            .shares(ranks)
            .map_err(|refusal| EngineError(refusal.to_string()))?;
        let share = shares
            .into_iter()
            .nth(rank)
            .ok_or_else(|| EngineError(format!("no rank {rank} of {ranks}")))?;
        // the engine holds a rank's key heads whole: a key head held by several ranks as sequence slices is not built,
        // so the placement and the seal refuse it alike
        if share.attention.slices > 1 {
            return Err(EngineError(format!(
                "{ranks} cards over {} key heads: the Stream engine's tensor group holds whole key heads a rank, and a key \
                 head's sequence slices over {} ranks are not built",
                engine.kv_heads, share.attention.slices
            )));
        }
        let tensors =
            StreamTensors::of_sources(&metadata.shape, StreamForm::LlamaCpp, &metadata.sources)
                .map_err(|refusal| EngineError(refusal.to_string()))?;
        let narrow = |value: usize| {
            u32::try_from(value).map_err(|_| EngineError("a rank's figure past 32 bits".into()))
        };
        let place = GroupPlace {
            rank: narrow(rank)?,
            ranks: narrow(ranks)?,
            first_expert: narrow(share.experts.start)?,
            own_experts: narrow(share.experts.len())?,
            slice: narrow(share.attention.slice)?,
            slices: narrow(share.attention.slices)?,
        };
        let mut pieces = HashMap::new();
        let mut name = |tensor: &str, piece: RankPiece| {
            pieces.insert(tensor.to_owned(), piece);
        };
        let state = whole.recurrence.state;
        let taps = engine.taps as usize;
        let values = share.value_heads.clone();
        let value_heads = whole.recurrence.value_heads;
        for layer in &tensors.layers {
            match &layer.mixer {
                StreamMixerTensors::Gdn(t) => {
                    let joined = t.qkv_gate.merged().ok_or_else(|| {
                        EngineError("a group reads the recurrence's projection joined".into())
                    })?;
                    let runs = share.joined_rows(&whole);
                    name(
                        &joined.name,
                        RankPiece::Rows {
                            laid: runs.iter().map(Range::len).sum(),
                            runs,
                        },
                    );
                    let beta_alpha = t.beta_alpha.merged().ok_or_else(|| {
                        EngineError("a group reads the recurrence's beta and alpha joined".into())
                    })?;
                    name(
                        &beta_alpha.name,
                        RankPiece::Rows {
                            runs: vec![
                                values.clone(),
                                value_heads + values.start..value_heads + values.end,
                            ],
                            laid: 2 * values.len(),
                        },
                    );
                    name(
                        &t.conv.name,
                        RankPiece::Values(
                            share
                                .channel_rows(&whole)
                                .into_iter()
                                .map(|rows| rows.start * taps..rows.end * taps)
                                .collect(),
                        ),
                    );
                    name(&t.a.name, RankPiece::Values(vec![values.clone()]));
                    name(&t.dt_bias.name, RankPiece::Values(vec![values.clone()]));
                    let columns = share.value_columns(&whole);
                    name(
                        &t.out.name,
                        RankPiece::Columns {
                            laid: columns.len(),
                            columns,
                        },
                    );
                }
                StreamMixerTensors::Qsa(t) => {
                    name(
                        &t.q.name,
                        RankPiece::Rows {
                            runs: vec![share.query_rows(&whole)],
                            laid: share.query_rows(&whole).len(),
                        },
                    );
                    for kv in [&t.k, &t.v] {
                        name(
                            &kv.name,
                            RankPiece::Rows {
                                runs: vec![share.kv_rows(&whole)],
                                laid: share.kv_rows(&whole).len(),
                            },
                        );
                    }
                    let columns = share.output_columns(&whole);
                    name(
                        &t.out.name,
                        RankPiece::Columns {
                            laid: columns.len(),
                            columns,
                        },
                    );
                }
            }
            let routed = &layer.routed;
            match &routed.gate_up {
                StreamGateUp::Merged(merged) => {
                    name(&merged.name, RankPiece::Experts(share.experts.clone()))
                }
                StreamGateUp::Split { gate, up } => {
                    name(&gate.name, RankPiece::Experts(share.experts.clone()));
                    name(&up.name, RankPiece::Experts(share.experts.clone()));
                }
            }
            name(&routed.down.name, RankPiece::Experts(share.experts.clone()));
            let rows = share.shared_rows.clone();
            for gate_up in &routed.shared[..2] {
                name(
                    &gate_up.name,
                    RankPiece::Rows {
                        runs: vec![rows.clone()],
                        laid: share.shared_laid,
                    },
                );
            }
            name(
                &routed.shared[2].name,
                RankPiece::Columns {
                    columns: rows,
                    laid: share.shared_laid,
                },
            );
        }
        // (the state's width is every piece's unit above; a recurrence of another width is the rule's refusal)
        let _ = state;
        let m = &tensors.final_mix;
        let head = [
            Some(m.norm.name.clone()),
            m.down_inject.merged().map(|t| t.name.clone()),
            Some(m.up.name.clone()),
            Some(tensors.head.name.clone()),
        ]
        .into_iter()
        .flatten()
        .collect();
        Ok(Self {
            share,
            place,
            pieces,
            head,
        })
    }

    /// **The rank's engine shape**: the whole model's with its own query and key heads, its recurrence's own key and
    /// value heads; the shared expert's laid width is the stream shape's ([`super::StreamEngineShape::in_group`]).
    pub(crate) fn engine_shape(&self, whole: &EngineShape) -> EngineShape {
        let share = &self.share;
        EngineShape {
            q_heads: share.attention.query_heads.len() as u32,
            kv_heads: share.attention.key_heads.len() as u32,
            key_heads: share.key_heads.len() as u32,
            value_heads: share.value_heads.len() as u32,
            ..*whole
        }
    }

    /// Whether the rank runs the final mix and the head (rank zero).
    pub(crate) const fn holds_head(&self) -> bool {
        self.place.rank == 0
    }

    /// **The bytes the rank's weights take on its card**, priced as the one-card engine's ([`super::weight_sizes`]) over
    /// the manifest's `tensors` each cut to the rank's piece (rows, columns, expert planes or values), the final mix and
    /// the head on rank zero alone; `None` for a record the cut does not price.
    pub(crate) fn weight_bytes(
        &self,
        tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
    ) -> Option<u64> {
        let cut: Vec<_> = tensors
            .iter()
            .filter(|tensor| self.holds_head() || !self.head.contains(&tensor.name))
            .map(|tensor| {
                let mut tensor = tensor.clone();
                let d = &mut tensor.dimensions;
                match self.piece(&tensor.name) {
                    Some(RankPiece::Rows { laid, .. }) if d.len() >= 2 => d[1] = *laid as u64,
                    Some(RankPiece::Columns { laid, .. }) if !d.is_empty() => d[0] = *laid as u64,
                    Some(RankPiece::Experts(experts)) if d.len() >= 3 => {
                        d[2] = experts.len() as u64
                    }
                    Some(piece @ RankPiece::Values(_)) => *d = vec![piece.values(0)],
                    _ => {}
                }
                tensor
            })
            .collect();
        super::weight_sizes(&cut).map(crate::engine::held::packed_bytes)
    }

    /// The piece of `name` the rank holds; `None` for a tensor it holds whole.
    pub(crate) fn piece(&self, name: &str) -> Option<&RankPiece> {
        self.pieces.get(name)
    }
}
