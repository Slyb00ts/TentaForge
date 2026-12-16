// =============================================================================
// File: residency_stream_group.rs
// Description: The residency rule of a routed stream's tensor group (Qwen4-35B-A3B, ADR-0049 amendment of 2026-12-16,
//              design A): whole experts a rank, the recurrence by its own value heads, the attention by key heads and,
//              past them, by sequence slices of a key head, the shared expert by its width and the indexer whole.
// Example: let shares = StreamGroupShape { .. }.shares(4)?; let experts = &shares[1].experts;
// =============================================================================

//! **What a rank of a routed stream's group holds** (rank `r` of `N`, [`StreamGroupShape::shares`]):
//!
//! - **whole experts** ([`whole_expert_shares`]): experts `[E·r/N, E·(r+1)/N)` of every routed layer, each expert's
//!   gate, up and down planes whole. An expert tensor stores its planes end to end, so a rank's experts are one run of
//!   each. A rank computes the slots its experts were routed, and the layer's partial is the sum over its own slots;
//!   the router is whole on every rank, so every rank routes every row alike. This is the cut where an expert's width
//!   is no whole number of contraction blocks a rank (Qwen4-35B-A3B's 512-wide `Q4_K` down products over four cards: two
//!   256-element super-blocks for four ranks); where the width divides, AMD's pair splits every expert's width instead
//!   (ADR-0049 amendment of 2026-12-07) and that rule is unchanged;
//! - **its own value heads of each recurrent layer** and only the key heads they read (the own-heads cut's,
//!   [`OwnHeadsShape`](super::OwnHeadsShape): value head `v` reads key head `v mod key_heads` in a GGUF file's order),
//!   their rows of the joined projection, their gate rows, convolution channels, coefficient rows and per-head vectors,
//!   and their contraction columns of the output projection;
//! - **the attention by key heads, then by sequence slices** ([`stream_attention_places`]): a group of at most as many
//!   ranks as key heads holds a key head share a rank (two cards of Qwen4-35B-A3B: one key head each); past them a key
//!   head is held by `N / key_heads` ranks, each caching and attending one sequence slice of every block of its key head
//!   (four cards: one key head and one of two slices a card). Every rank projects the queries of its key head's query
//!   heads and contracts the output projection over their columns; two ranks of one key head exchange only each row's
//!   running maximum and sum a query head, so each scales its own slice's partial to the whole softmax before its
//!   output product, and the group's sum of the partial products is the layer's output. **The key/value cache is never
//!   whole on a rank**: each card holds its key head's keys and values of its own slice alone;
//! - **the indexer whole on every rank**: its projections and every block's pooled key (the indexer's lane), which are
//!   the block selection's index and not the attention's keys and values, so every rank selects the same blocks for a
//!   row; its slice of those blocks is what a rank attends;
//! - **the shared expert by its width** ([`StreamGroupShape::shared_rows`]): `width / N` rows of its gate and up and the
//!   same contraction columns of its down product, laid at a whole 256-element step (four cards of a 512-wide shared
//!   expert lay their 128 rows beside 128 zero rows, whose activation is zero, so the padded product adds nothing);
//! - **everything else whole**: the word table, the router and the shared expert's gate, every norm, the gated
//!   residual's mixes, the n-gram layer and the vocabulary head (computed on rank zero alone).

use std::ops::Range;

use super::RecurrenceFacts;
use crate::error::{TensorParallelError, TensorParallelResult};
use crate::partition::{STEP_COLUMNS, floor_partition, key_head_shares, recurrence_shares};

fn refused(reason: String) -> TensorParallelError {
    TensorParallelError::Residency { reason }
}

/// **Whole experts a rank** (design A): rank `r` of `ranks` holds experts `[experts·r/ranks, experts·(r+1)/ranks)`, one
/// contiguous run of every expert tensor. Every rank holds as many experts as every other.
///
/// # Errors
/// No expert, or experts that do not divide between the ranks.
pub fn whole_expert_shares(
    experts: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<Range<usize>>> {
    if experts == 0 || ranks == 0 || !experts.is_multiple_of(ranks) {
        return Err(refused(format!(
            "{experts} experts do not divide between {ranks} cards as whole experts"
        )));
    }
    floor_partition(experts, ranks)
}

/// **A rank's place in a routed stream's attention**: the key heads it caches and the query heads that read them, and
/// its sequence slice of each block of them (`slice` of `slices`; one slice where the ranks do not pass the key heads).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamAttentionPlace {
    pub key_heads: Range<usize>,
    pub query_heads: Range<usize>,
    pub slice: usize,
    pub slices: usize,
}

/// **Every rank's attention place in a group of `ranks`** (the module's doc): key-head shares up to the key heads, then
/// `ranks / key_heads` sequence slices of each key head, rank `r` on key head `r / slices` and slice `r % slices`.
///
/// # Errors
/// Query heads that are not whole groups of the key heads, or ranks that neither divide nor are a multiple of the key
/// heads.
pub fn stream_attention_places(
    query_heads: usize,
    key_heads: usize,
    ranks: usize,
) -> TensorParallelResult<Vec<StreamAttentionPlace>> {
    if key_heads == 0 || !query_heads.is_multiple_of(key_heads) {
        return Err(refused(format!(
            "{query_heads} query heads are not whole groups of {key_heads} key heads"
        )));
    }
    if ranks <= key_heads {
        return Ok(key_head_shares(query_heads, key_heads, ranks)?
            .into_iter()
            .map(|share| StreamAttentionPlace {
                key_heads: share.key,
                query_heads: share.query,
                slice: 0,
                slices: 1,
            })
            .collect());
    }
    if !ranks.is_multiple_of(key_heads) {
        return Err(refused(format!(
            "{ranks} cards over {key_heads} key heads: a key head's sequence slices are one count for every key head"
        )));
    }
    let slices = ranks / key_heads;
    let group = query_heads / key_heads;
    Ok((0..ranks)
        .map(|rank| {
            let head = rank / slices;
            StreamAttentionPlace {
                key_heads: head..head + 1,
                query_heads: head * group..(head + 1) * group,
                slice: rank % slices,
                slices,
            }
        })
        .collect())
}

/// **A routed stream as its group's rule reads it**: the attention's heads and width, the recurrence, the experts, the
/// shared expert's width and the vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamGroupShape {
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub recurrence: RecurrenceFacts,
    pub experts: usize,
    pub shared_width: usize,
}

/// **One rank's share of a routed stream's group** ([`StreamGroupShape::shares`]), every range in the whole model's
/// numbering.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamGroupShare {
    pub rank: usize,
    pub ranks: usize,
    /// The rank's whole experts.
    pub experts: Range<usize>,
    /// The recurrence's value heads.
    pub value_heads: Range<usize>,
    /// The key heads held, in order: local key head `j` is key head `(value_heads.start + j) mod key_heads`.
    pub key_heads: Vec<usize>,
    /// The attention's place: its key heads, their query heads and its sequence slice.
    pub attention: StreamAttentionPlace,
    /// The shared expert's rows (of its gate and up; its down product's contraction columns).
    pub shared_rows: Range<usize>,
    /// The width the rank's shared expert is laid at: its rows, then zero rows to a whole 256-element step.
    pub shared_laid: usize,
}

impl StreamGroupShape {
    /// **Every rank's share of a group of `ranks`**, in rank order.
    ///
    /// # Errors
    /// Fewer than two cards, experts or value heads that do not divide between them, an attention the rule does not
    /// place, or a shared expert whose rows do not divide into whole 32-row blocks a rank.
    pub fn shares(&self, ranks: usize) -> TensorParallelResult<Vec<StreamGroupShare>> {
        if ranks < 2 {
            return Err(refused(format!(
                "a group of {ranks} cards: one card holds the whole model"
            )));
        }
        let experts = whole_expert_shares(self.experts, ranks)?;
        let recurrence = self.recurrence;
        let values = recurrence_shares(
            recurrence.value_heads,
            recurrence.key_heads,
            recurrence.state,
            ranks,
        )?;
        let first = values.first().map(|share| share.heads.len());
        if values.iter().any(|share| Some(share.heads.len()) != first) {
            return Err(refused(format!(
                "{} value heads do not divide evenly between {ranks} cards",
                recurrence.value_heads
            )));
        }
        let places = stream_attention_places(self.query_heads, self.kv_heads, ranks)?;
        experts
            .into_iter()
            .zip(values)
            .zip(places)
            .enumerate()
            .map(|(rank, ((experts, values), attention))| {
                let value_heads = values.heads;
                let shared_rows = self.shared_rows(rank, ranks)?;
                Ok(StreamGroupShare {
                    rank,
                    ranks,
                    experts,
                    key_heads: (0..value_heads.len().min(recurrence.key_heads))
                        .map(|j| (value_heads.start + j) % recurrence.key_heads)
                        .collect(),
                    value_heads,
                    attention,
                    shared_laid: shared_rows.len().next_multiple_of(STEP_COLUMNS),
                    shared_rows,
                })
            })
            .collect::<TensorParallelResult<Vec<_>>>()
    }

    /// **The shared expert's rows rank `rank` of `ranks` computes**: `width / ranks` of them, whole 32-row blocks.
    ///
    /// # Errors
    /// A width that does not divide into whole blocks a rank.
    pub fn shared_rows(&self, rank: usize, ranks: usize) -> TensorParallelResult<Range<usize>> {
        let width = self.shared_width;
        if ranks == 0 || !width.is_multiple_of(ranks) || !(width / ranks).is_multiple_of(32) {
            return Err(refused(format!(
                "a shared expert of {width} rows does not divide into whole 32-row blocks over {ranks} cards"
            )));
        }
        let share = width / ranks;
        Ok(rank * share..(rank + 1) * share)
    }
}

impl StreamGroupShare {
    /// **The rows of the recurrence's joined projection `[q k v | z]` the rank holds, in its order** (also its
    /// convolution's channels, the `z` rows aside): each local key head's query rows, each local key head's key rows,
    /// its value heads' value rows, then its value heads' gate rows.
    #[must_use]
    pub fn joined_rows(&self, shape: &StreamGroupShape) -> Vec<Range<usize>> {
        let mut rows = self.channel_rows(shape);
        let facts = shape.recurrence;
        let channels = (2 * facts.key_heads + facts.value_heads) * facts.state;
        let gate = self.value_columns(shape);
        rows.push(channels + gate.start..channels + gate.end);
        rows
    }

    /// The rank's convolution channels (its rows of the projection's `q k v` part), in its order.
    #[must_use]
    pub fn channel_rows(&self, shape: &StreamGroupShape) -> Vec<Range<usize>> {
        let state = shape.recurrence.state;
        let key_span = shape.recurrence.key_heads * state;
        let heads = |base: usize| {
            self.key_heads
                .iter()
                .map(move |&head| base + head * state..base + (head + 1) * state)
        };
        heads(0)
            .chain(heads(key_span))
            .chain(std::iter::once(
                2 * key_span + self.value_heads.start * state
                    ..2 * key_span + self.value_heads.end * state,
            ))
            .collect()
    }

    /// The rank's value columns: its gate rows' offset in the gate part, and its contraction columns of the
    /// recurrence's output projection.
    #[must_use]
    pub fn value_columns(&self, shape: &StreamGroupShape) -> Range<usize> {
        let state = shape.recurrence.state;
        self.value_heads.start * state..self.value_heads.end * state
    }

    /// The rank's rows of the gated query projection: its query heads' query and gate rows (`2 · head_dim` a head).
    #[must_use]
    pub fn query_rows(&self, shape: &StreamGroupShape) -> Range<usize> {
        let rows = 2 * shape.head_dim;
        let heads = &self.attention.query_heads;
        heads.start * rows..heads.end * rows
    }

    /// The rank's rows of the key and value projections.
    #[must_use]
    pub fn kv_rows(&self, shape: &StreamGroupShape) -> Range<usize> {
        let heads = &self.attention.key_heads;
        heads.start * shape.head_dim..heads.end * shape.head_dim
    }

    /// The rank's contraction columns of the attention's output projection: its query heads' attended columns.
    #[must_use]
    pub fn output_columns(&self, shape: &StreamGroupShape) -> Range<usize> {
        let heads = &self.attention.query_heads;
        heads.start * shape.head_dim..heads.end * shape.head_dim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4-35B-A3B's figures.
    const QWEN4: StreamGroupShape = StreamGroupShape {
        query_heads: 16,
        kv_heads: 2,
        head_dim: 256,
        recurrence: RecurrenceFacts {
            value_heads: 32,
            key_heads: 16,
            state: 128,
        },
        experts: 256,
        shared_width: 512,
    };

    /// **A pair holds one key head and half the experts a card, four cards one key head's slice and a quarter**:
    /// every expert, value head, key head and query head is held, the cache never whole on a rank.
    ///
    /// **Mutation caught:** experts cut by width (no whole range), a slice count of one on four cards (a key head held
    /// whole twice), or value heads read by `v / 2` (rank 1's key heads 8..16 on four cards).
    #[test]
    fn a_routed_streams_group_holds_whole_experts_and_its_own_slice() {
        let pair = QWEN4.shares(2).expect("a pair");
        assert_eq!(pair[0].experts, 0..128);
        assert_eq!(pair[1].experts, 128..256);
        assert_eq!(pair[1].value_heads, 16..32);
        assert_eq!(pair[1].key_heads, (0..16).collect::<Vec<_>>());
        assert_eq!(pair[1].attention.key_heads, 1..2);
        assert_eq!(pair[1].attention.query_heads, 8..16);
        assert_eq!((pair[1].attention.slice, pair[1].attention.slices), (0, 1));
        assert_eq!(
            (pair[1].shared_rows.clone(), pair[1].shared_laid),
            (256..512, 256)
        );
        let four = QWEN4.shares(4).expect("four cards");
        let places: Vec<(Range<usize>, usize, usize)> = four
            .iter()
            .map(|share| {
                (
                    share.attention.key_heads.clone(),
                    share.attention.slice,
                    share.attention.slices,
                )
            })
            .collect();
        assert_eq!(
            places,
            vec![(0..1, 0, 2), (0..1, 1, 2), (1..2, 0, 2), (1..2, 1, 2)]
        );
        assert_eq!(four[3].experts, 192..256);
        assert_eq!(four[1].value_heads, 8..16);
        assert_eq!(four[1].key_heads, (8..16).collect::<Vec<_>>());
        assert_eq!(
            (four[2].shared_rows.clone(), four[2].shared_laid),
            (256..384, 256)
        );
        // every rank's joined rows: its key heads' q and k, its value rows, then its gate rows past the 8,192 channels
        let rows = four[1].joined_rows(&QWEN4);
        assert_eq!(rows.first(), Some(&(1024..1152)));
        assert_eq!(rows.last(), Some(&(8192 + 1024..8192 + 2048)));
        assert_eq!(four[2].output_columns(&QWEN4), 2048..4096);
        assert_eq!(four[2].query_rows(&QWEN4), 4096..8192);
    }

    /// **What the rule refuses, by name**: three cards (256 experts are no whole share), one card, and a shared
    /// expert of less than a 32-row block a rank.
    #[test]
    fn a_routed_streams_group_refuses_what_it_does_not_divide() {
        assert!(QWEN4.shares(3).is_err());
        assert!(QWEN4.shares(1).is_err());
        let narrow = StreamGroupShape {
            shared_width: 64,
            ..QWEN4
        };
        assert!(narrow.shares(4).is_err());
    }
}
