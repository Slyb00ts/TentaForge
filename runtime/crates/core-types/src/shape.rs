// =============================================================================
// File: shape.rs
// Description: The shape of a model, in the one form every engine takes. A dense transformer and a mixed recurrence/attention schedule differ in what the file declares, not in which type describes them. Reading it out of a file is the format crate's; this is the vocabulary both sides speak.
// Example: match shape.kind_of(layer) { LayerKind::FullAttention => .., LayerKind::GatedRecurrence => .. }
// =============================================================================

// **A vocabulary type and not a reader.** `TF-P02-055` step five moved it here from
// `tenta-model-formats`, whose `read_shape` still builds one out of a GGUF document. The reason is
// the crate graph: `runtime/backends/amd` may not depend on the format crate at run time — a
// backend that reached a format reader would be a second road into a model file — and the plan
// builder that has to ask `kind_of` lives there. Every crate in this workspace already depends on
// this one.

/// **What the file says a layer is made of.**
///
/// A dense transformer is not a different kind of model from a mixed one — it is a mixed one whose
/// every layer is full attention. Writing it that way is what lets one plan builder serve both:
/// the loop over layers asks this, and the answer decides which stages that layer emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Query, key and value projections, rotary, a cache append, attention, and the feed-forward
    /// block behind it.
    FullAttention,
    /// A gated linear recurrence with its own convolution and recurrent state, in place of the
    /// attention. The feed-forward block behind it is the same one.
    GatedRecurrence,
}

/// The widths a gated linear recurrence needs, present exactly when the file declares them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrenceShape {
    /// Elements of one recurrent head's state.
    pub state: usize,
    /// Heads of the key stream.
    pub key_heads: usize,
    /// Heads of the value stream.
    pub value_heads: usize,
    /// Taps of the causal convolution in front of the recurrence.
    pub conv_kernel: usize,
    /// One in this many layers is full attention; the rest are recurrent. Every producer refuses
    /// zero; should one reach a shape anyway, [`RecurrenceShape::attends`] is the one place that
    /// decides what it means (no full-attention layer), so no reader divides by it.
    pub full_attention_interval: usize,
}

impl RecurrenceShape {
    /// Whether block `layer` is full attention: every `full_attention_interval`-th block, counted
    /// from one. An interval of zero names no full-attention block (and never divides).
    #[must_use]
    pub const fn attends(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.full_attention_interval)
    }

    /// How many of `layers` blocks [`RecurrenceShape::attends`] answers true for.
    #[must_use]
    pub const fn attention_layers(&self, layers: usize) -> usize {
        match layers.checked_div(self.full_attention_interval) {
            Some(count) => count,
            None => 0,
        }
    }

    /// Channels the convolution covers: the value stream and both key streams.
    #[must_use]
    pub const fn conv_channels(&self) -> usize {
        self.value_heads * self.state + 2 * self.key_heads * self.state
    }
}

/// **The routed feed-forward of a mixture-of-experts model** (ADR-0066, ABI 40): what the sizing words
/// need of it. Which layers carry the routed block (the rest, the leading dense ones included, run the
/// ordinary feed-forward of [`ModelShape::feed_forward`]) is the manifest's per-layer list; the shape
/// carries only how many there are, and the router's semantics are the profile's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeShape {
    /// Experts a routed layer holds.
    pub expert_count: usize,
    /// Experts a token uses.
    pub top_k: usize,
    /// The feed-forward width of one expert.
    pub expert_width: usize,
    /// Always-on shared experts of a routed layer (zero for OLMoE).
    pub shared_experts: usize,
    /// The feed-forward width of **each** shared expert.
    pub shared_width: usize,
    /// Layers that carry the routed block.
    pub moe_layers: usize,
    /// **Whether the shared expert's output is scaled by a sigmoid scalar a row** (ABI 47,
    /// ADR-0068 section 13.1): `false` for no shared expert or an ungated one.
    pub shared_gate: bool,
}

/// **The residual-stream block of a hyper-connected hybrid model** (ABI 47, ADR-0068 section
/// 13.1): the branches of its residual stream and their gated-residual rank, the sparse attention's
/// indexer, the n-gram table layer and its convolution, and the drafter's layers. Present only for
/// a model that declares one (Qwen3.8-Flash-Next, profile `qwen4-exp`); the n-gram constants
/// (multipliers, sub-table sizes, offsets) are manifest metadata, not shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamShape {
    /// Branches of the residual stream, each `hidden` wide.
    pub branches: usize,
    /// The rank of the gated residual's read and write maps.
    pub branch_rank: usize,
    /// Heads of the sparse attention's indexer.
    pub index_heads: usize,
    /// Key heads of the indexer.
    pub index_kv_heads: usize,
    /// Elements of one indexer head.
    pub index_head_dim: usize,
    /// Positions the indexer selects for a query.
    pub index_budget: usize,
    /// Positions under one block key.
    pub index_block: usize,
    /// The layer index the n-gram table is read at.
    pub table_layer: usize,
    /// Rows of the n-gram table.
    pub table_rows: usize,
    /// Elements of one n-gram table row.
    pub table_width: usize,
    /// Heads the n-gram rows of a token are gathered for.
    pub table_heads: usize,
    /// Taps of the n-gram layer's depthwise convolution.
    pub table_conv_kernel: usize,
    /// The dilation of that convolution.
    pub table_conv_dilation: usize,
    /// Layers of the model's own drafter (the MTP module), zero for none.
    pub draft_layers: usize,
}

/// **Every width an execution plan is built from, and nothing an engine had to know by name.**
///
/// One type for both families. `TF-P02-055`: two engines each read their own shape into their own
/// struct, which is the first place a model-specific branch could start, and the branch then ran
/// all the way down to two plan builders and two caches. The file declares the same key set for
/// both families under different architecture prefixes; the recurrence fields are what one of them
/// declares and the other does not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelShape {
    /// Blocks the model has.
    pub layers: usize,
    /// The model width.
    pub hidden: usize,
    /// The feed-forward width behind every block.
    pub feed_forward: usize,
    /// Query heads of a full-attention block.
    pub query_heads: usize,
    /// Grouped key-and-value heads of a full-attention block.
    pub kv_heads: usize,
    /// Elements one key head or value head occupies.
    pub head_dim: usize,
    /// Elements one cache position occupies: `kv_heads * head_dim`.
    pub kv_elements: usize,
    /// Elements of a head the rotary turns; the rest of the head is carried through unrotated.
    pub rotary_dim: usize,
    /// The rotary's frequency base.
    pub rope_base: f32,
    /// The RMS-normalization epsilon.
    pub epsilon: f32,
    /// The longest context this file was trained for, which is what a command naming none takes.
    pub context: usize,
    /// Rows of the output head, which is how many tokens a distribution covers.
    ///
    /// Read from the head tensor rather than from metadata, because that is where both engines
    /// already read it and no key carries it. A file with tied embeddings and no `output.weight`
    /// is refused: every path in this tree reads the head as its own tensor.
    pub vocabulary: usize,
    /// Present when the file declares a recurrence; absent for a dense transformer.
    pub recurrence: Option<RecurrenceShape>,
    /// Present when the file declares a routed feed-forward (ADR-0066); absent otherwise.
    pub moe: Option<MoeShape>,
    /// Present when the model declares a hyper-connected residual stream (ADR-0068); absent
    /// otherwise.
    pub stream: Option<StreamShape>,
}

impl ModelShape {
    /// What block `layer` is made of.
    ///
    /// A model with no recurrence answers `FullAttention` for every layer, which is the arm that
    /// makes a dense transformer a schedule rather than a separate case.
    #[must_use]
    pub const fn kind_of(&self, layer: usize) -> LayerKind {
        match self.recurrence {
            None => LayerKind::FullAttention,
            Some(recurrence) => {
                if recurrence.attends(layer) {
                    LayerKind::FullAttention
                } else {
                    LayerKind::GatedRecurrence
                }
            }
        }
    }

    /// **Whether a seat of this model can be cut back to a shorter prefix and resumed from there.**
    ///
    /// A dense transformer's key and value cache is the whole of what a position leaves behind, so
    /// giving back the positions above `p` leaves exactly the state a prefill of `p` tokens would.
    /// A gated recurrence folds every position it took into one state and one convolution window,
    /// and nothing can take a position back out of them: a seat of a model that declares one can
    /// be emptied or kept whole, and nothing between. Derived from the shape rather than declared,
    /// so no engine or executor has a flag of its own to forget. See [`truncation_is_exact`].
    #[must_use]
    pub const fn rewinds(&self) -> bool {
        self.recurrence.is_none()
    }

    /// How many blocks of the model are full attention, which is how many hold a key and value
    /// cache.
    #[must_use]
    pub fn attention_layers(&self) -> usize {
        match self.recurrence {
            None => self.layers,
            Some(recurrence) => recurrence.attention_layers(self.layers),
        }
    }
}

/// **Whether cutting a seat that holds `holds` positions to `positions` leaves a state that is
/// exactly the state of its first `positions` positions.**
///
/// The one rule every truncation and every prefix reuse in this tree asks, so a seat that cannot
/// rewind (see [`ModelShape::rewinds`]) is never resumed from a point its recurrent state has
/// already passed: zero is exact because the next step at position zero clears the state, and
/// anything at or above what the seat holds changes nothing; every cut strictly between the two is
/// a state that still folds the positions it was asked to forget.
#[must_use]
pub const fn truncation_is_exact(rewinds: bool, positions: u64, holds: u64) -> bool {
    rewinds || positions == 0 || positions >= holds
}

#[cfg(test)]
mod tests {
    use super::{LayerKind, ModelShape, RecurrenceShape, truncation_is_exact};

    fn shape(recurrence: Option<RecurrenceShape>) -> ModelShape {
        ModelShape {
            moe: None,
            stream: None,
            layers: 4,
            hidden: 8,
            feed_forward: 16,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 4,
            kv_elements: 4,
            rotary_dim: 4,
            rope_base: 10_000.0,
            epsilon: 1e-6,
            context: 64,
            vocabulary: 32,
            recurrence,
        }
    }

    /// A dense seat rewinds anywhere; a recurrent one only to zero or to what it holds.
    #[test]
    fn a_recurrent_seat_is_cut_to_zero_or_to_what_it_holds() {
        let dense = shape(None);
        let mixed = shape(Some(RecurrenceShape {
            state: 4,
            key_heads: 1,
            value_heads: 1,
            conv_kernel: 4,
            full_attention_interval: 4,
        }));
        assert!(dense.rewinds());
        assert!(!mixed.rewinds());
        assert!(truncation_is_exact(dense.rewinds(), 16, 40));
        assert!(truncation_is_exact(mixed.rewinds(), 0, 40));
        assert!(truncation_is_exact(mixed.rewinds(), 40, 40));
        assert!(truncation_is_exact(mixed.rewinds(), 64, 40));
        assert!(!truncation_is_exact(mixed.rewinds(), 16, 40));
        assert!(!truncation_is_exact(mixed.rewinds(), 39, 40));
    }

    /// `kind_of` and `attention_layers` answer from one rule, for every interval including the
    /// zero every producer refuses (no full-attention layer, no division).
    #[test]
    fn layer_kinds_and_the_attention_count_agree_for_every_interval() {
        for layers in 0..=12 {
            for interval in 0..=5 {
                let mut mixed = shape(Some(RecurrenceShape {
                    state: 4,
                    key_heads: 1,
                    value_heads: 1,
                    conv_kernel: 4,
                    full_attention_interval: interval,
                }));
                mixed.layers = layers;
                let counted = (0..layers)
                    .filter(|&layer| mixed.kind_of(layer) == LayerKind::FullAttention)
                    .count();
                assert_eq!(counted, mixed.attention_layers(), "{layers} / {interval}");
                // The plain quotient on every interval that has one.
                if let Some(quotient) = layers.checked_div(interval) {
                    assert_eq!(counted, quotient);
                }
            }
        }
        assert_eq!(shape(None).attention_layers(), 4);
    }
}
