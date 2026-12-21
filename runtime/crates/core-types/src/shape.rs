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

/// A closed, non-periodic GDP schedule. A decoder must match all four
/// shape words before constructing this value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GdpSchedule {
    NanoPreview,
}

impl GdpSchedule {
    /// Sparse layer bits, value width, corrections per token, residual streams.
    #[must_use]
    pub const fn words(self) -> [u64; 4] {
        match self {
            Self::NanoPreview => [
                (1 << 3)
                    | (1 << 7)
                    | (1 << 12)
                    | (1 << 17)
                    | (1 << 22)
                    | (1 << 27)
                    | (1 << 32)
                    | (1 << 36),
                64,
                3,
                3,
            ],
        }
    }
}

/// The widths a gated linear recurrence needs, present exactly when the file declares them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrenceShape {
    /// An explicit GDP schedule replaces the periodic interval.
    pub gdp: Option<GdpSchedule>,
    /// Elements of one recurrent head's state.
    pub state: usize,
    /// Heads of the key stream.
    pub key_heads: usize,
    /// Heads of the value stream.
    pub value_heads: usize,
    /// Taps of the causal convolution in front of the recurrence.
    pub conv_kernel: usize,
    /// One in this many layers is attention. Zero is reserved for explicit GDP.
    pub full_attention_interval: usize,
}

impl RecurrenceShape {
    /// Whether this block attends according to the explicit mask or periodic schedule.
    #[must_use]
    pub const fn attends(&self, layer: usize) -> bool {
        if let Some(schedule) = self.gdp {
            return layer < 64 && schedule.words()[0] & (1_u64 << layer) != 0;
        }
        self.full_attention_interval != 0
            && layer % self.full_attention_interval == self.full_attention_interval - 1
    }

    /// How many of `layers` blocks [`RecurrenceShape::attends`] answers true for.
    #[must_use]
    pub const fn attention_layers(&self, layers: usize) -> usize {
        if let Some(schedule) = self.gdp {
            let prefix = if layers >= 64 {
                u64::MAX
            } else {
                (1_u64 << layers) - 1
            };
            return (schedule.words()[0] & prefix).count_ones() as usize;
        }
        match layers.checked_div(self.full_attention_interval) {
            Some(count) => count,
            None => 0,
        }
    }

    /// Channels the convolution covers: the value stream and both key streams.
    #[must_use]
    pub const fn conv_channels(&self) -> usize {
        if let Some(schedule) = self.gdp {
            let [_, value, corrections, _] = schedule.words();
            return self.key_heads * self.state
                + corrections as usize
                    * (self.key_heads * self.state + self.value_heads * value as usize);
        }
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

/// The most layers a [`KvLayout`] states.
pub const KV_LAYOUT_MAX_LAYERS: usize = 256;

/// **One attention kind's figures** in a [`KvLayout`]: what a layer of that kind holds a position and how it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWidths {
    /// Elements one cache position of one layer of this kind holds: its key/value heads times its head width.
    pub kv_elements: usize,
    /// Elements of one head.
    pub head_dim: usize,
    /// The frequency pairs of a head the rotary turns; the rest of the head is carried through unrotated.
    pub rotated_pairs: usize,
    /// The positions a query sees, its own included (a sliding window); `None` for every earlier position.
    pub window: Option<usize>,
}

/// **What one layer holds and reads of the key/value cache**, as [`ModelShape::layer_kv`] states it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerKv {
    /// The layer whose keys and values this layer reads: itself where it owns them.
    pub producer: usize,
    /// The layer's own attention figures (its widths, its rotated pairs, its window).
    pub widths: AttentionWidths,
}

impl LayerKv {
    /// Whether layer `layer` (this statement's) writes keys and values of its own.
    #[must_use]
    pub const fn owns(&self, layer: usize) -> bool {
        self.producer == layer
    }
}

/// **A model's key/value layers stated one by one** (ADR-0016 amendment of 2026-12-02, slice 4): every layer is of one
/// of two attention kinds (a windowed kind and a full kind, each with its own widths, rotated pairs and window); the
/// first [`KvLayout::owning_layers`] layers own their keys and values, and every later layer owns none and reads the last
/// owning layer of its own kind (Gemma 4's shared key/value layers). A model whose every layer owns the keys and values
/// of one width states none: [`ModelShape::layer_kv`] answers that model from the shape's own figures.
///
/// `Copy` and fixed in size, as [`ModelShape`] is: the layers' kinds are one bit a layer, at most
/// [`KV_LAYOUT_MAX_LAYERS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvLayout {
    layers: usize,
    owning: usize,
    /// Bit `l` set: layer `l` is of the windowed kind.
    windowed: [u64; KV_LAYOUT_MAX_LAYERS / 64],
    windowed_kind: AttentionWidths,
    full_kind: AttentionWidths,
}

impl KvLayout {
    /// **The layout of `windowed.len()` layers**, `windowed[l]` saying layer `l` is of the windowed kind, the first
    /// `owning` owning their keys and values. `None` where there is no layer or more than [`KV_LAYOUT_MAX_LAYERS`], no
    /// owning layer or more owning layers than layers, a shared layer whose kind no owning layer has, a kind whose figures
    /// are empty or rotate more pairs than half its head, the windowed kind without a positive window or the full kind with
    /// one.
    #[must_use]
    pub fn new(
        windowed: &[bool],
        owning: usize,
        windowed_kind: AttentionWidths,
        full_kind: AttentionWidths,
    ) -> Option<Self> {
        let layers = windowed.len();
        if layers == 0 || layers > KV_LAYOUT_MAX_LAYERS || owning == 0 || owning > layers {
            return None;
        }
        let kind_admitted = |kind: &AttentionWidths| {
            kind.kv_elements > 0
                && kind.head_dim > 0
                && kind.kv_elements.is_multiple_of(kind.head_dim)
                && kind.rotated_pairs <= kind.head_dim / 2
        };
        if !kind_admitted(&windowed_kind)
            || !kind_admitted(&full_kind)
            || windowed_kind.window.is_none_or(|window| window == 0)
            || full_kind.window.is_some()
        {
            return None;
        }
        let mut bits = [0_u64; KV_LAYOUT_MAX_LAYERS / 64];
        for (layer, _) in windowed.iter().enumerate().filter(|(_, it)| **it) {
            if let Some(word) = bits.get_mut(layer / 64) {
                *word |= 1 << (layer % 64);
            }
        }
        let layout = Self {
            layers,
            owning,
            windowed: bits,
            windowed_kind,
            full_kind,
        };
        (owning..layers)
            .all(|layer| layout.producer(layer).is_some())
            .then_some(layout)
    }

    /// Layers the layout states.
    #[must_use]
    pub const fn layers(&self) -> usize {
        self.layers
    }

    /// The layers that own their keys and values: the first ones.
    #[must_use]
    pub const fn owning_layers(&self) -> usize {
        self.owning
    }

    /// The windowed kind's figures, whether or not a layer is of it.
    #[must_use]
    pub const fn windowed_kind(&self) -> AttentionWidths {
        self.windowed_kind
    }

    /// The full kind's figures, whether or not a layer is of it.
    #[must_use]
    pub const fn full_kind(&self) -> AttentionWidths {
        self.full_kind
    }

    /// **The widest key/value heads and the widest head of any layer** (`kv_elements / head_dim` and `head_dim` of
    /// the kinds the layers are of): what [`ModelShape::kv_heads`] and [`ModelShape::head_dim`] state where a layout is
    /// present.
    #[must_use]
    pub fn widest(&self) -> (usize, usize) {
        (0..self.layers)
            .map(|layer| self.kind_of(layer))
            .fold((0, 0), |(heads, width), kind| {
                (
                    heads.max(kind.kv_elements / kind.head_dim.max(1)),
                    width.max(kind.head_dim),
                )
            })
    }

    /// Whether layer `layer` is of the windowed kind.
    #[must_use]
    pub fn is_windowed(&self, layer: usize) -> bool {
        layer < self.layers
            && self
                .windowed
                .get(layer / 64)
                .is_some_and(|word| (word >> (layer % 64)) & 1 == 1)
    }

    /// The figures of layer `layer`'s kind.
    #[must_use]
    pub fn kind_of(&self, layer: usize) -> AttentionWidths {
        if self.is_windowed(layer) {
            self.windowed_kind
        } else {
            self.full_kind
        }
    }

    /// The layer whose keys and values layer `layer` reads: itself where it owns them, else the last owning layer of its
    /// kind. `None` past the layers, or for a shared layer whose kind no owning layer has.
    #[must_use]
    pub fn producer(&self, layer: usize) -> Option<usize> {
        if layer >= self.layers {
            return None;
        }
        if layer < self.owning {
            return Some(layer);
        }
        let windowed = self.is_windowed(layer);
        (0..self.owning)
            .rev()
            .find(|earlier| self.is_windowed(*earlier) == windowed)
    }

    /// What layer `layer` holds and reads, `None` past the layers.
    #[must_use]
    pub fn layer(&self, layer: usize) -> Option<LayerKv> {
        Some(LayerKv {
            producer: self.producer(layer)?,
            widths: self.kind_of(layer),
        })
    }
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
    /// **The key/value layers stated one by one** where they differ (ADR-0016 amendment of 2026-12-02, slice 4: Gemma
    /// 4's owning and shared layers, its two head widths, its window and its rotated pairs); absent where every attention
    /// layer owns keys and values of [`ModelShape::kv_elements`], rotates [`ModelShape::rotary_dim`] and sees every
    /// earlier position. Where it is present, `kv_elements`, `head_dim` and `rotary_dim` are the widest layer's, never a
    /// price: [`ModelShape::layer_kv`] and the figures behind it are what a pool is priced by. It crosses the Plugin
    /// ABI as `ModelShapeRepr::kv_layout` (ABI 75, ADR-0013 amendment of 2026-12-06).
    pub kv_layout: Option<KvLayout>,
}

impl ModelShape {
    /// Closed logical geometry of the Nano Preview target (ADR-0013, ABI 90).
    #[must_use]
    pub const fn nemochonk_nano() -> Self {
        Self {
            layers: 40,
            hidden: 3072,
            feed_forward: 12288,
            query_heads: 16,
            kv_heads: 1,
            head_dim: 256,
            kv_elements: 256,
            rotary_dim: 0,
            rope_base: 0.0,
            epsilon: 1e-5,
            context: 1048576,
            vocabulary: 262144,
            recurrence: Some(RecurrenceShape {
                gdp: Some(GdpSchedule::NanoPreview),
                state: 128,
                key_heads: 24,
                value_heads: 24,
                conv_kernel: 4,
                full_attention_interval: 0,
            }),
            moe: Some(MoeShape {
                expert_count: 512,
                top_k: 10,
                expert_width: 4096,
                shared_experts: 1,
                shared_width: 4096,
                moe_layers: 28,
                shared_gate: false,
            }),
            kv_layout: None,
            stream: None,
        }
    }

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

    /// How many blocks of the model are full attention (a [`KvLayout`]'s layers among them, owning or not).
    #[must_use]
    pub fn attention_layers(&self) -> usize {
        match self.recurrence {
            None => self.layers,
            Some(recurrence) => recurrence.attention_layers(self.layers),
        }
    }

    /// **What layer `layer` holds and reads of the key/value cache**: the layout's statement where the shape carries
    /// one; else, for an attention layer, its own keys and values of [`ModelShape::kv_elements`] rotating
    /// `rotary_dim / 2` pairs over every earlier position; `None` for a recurrent layer and past the layers.
    #[must_use]
    pub fn layer_kv(&self, layer: usize) -> Option<LayerKv> {
        if layer >= self.layers {
            return None;
        }
        if let Some(layout) = &self.kv_layout {
            return layout.layer(layer);
        }
        (self.kind_of(layer) == LayerKind::FullAttention).then_some(LayerKv {
            producer: layer,
            widths: AttentionWidths {
                kv_elements: self.kv_elements,
                head_dim: self.head_dim,
                rotated_pairs: self.rotary_dim / 2,
                window: None,
            },
        })
    }

    /// **The layers that hold keys and values of their own**: a layout's owning layers, every attention layer otherwise.
    #[must_use]
    pub fn kv_layers(&self) -> usize {
        (0..self.layers)
            .filter(|layer| self.layer_kv(*layer).is_some_and(|kv| kv.owns(*layer)))
            .count()
    }

    /// **The key/value elements one position holds over every owning layer**, each at its own width: what a pool
    /// position is priced by (one side; keys and values are two).
    #[must_use]
    pub fn kv_elements_per_position(&self) -> usize {
        (0..self.layers)
            .filter_map(|layer| {
                self.layer_kv(layer)
                    .filter(|kv| kv.owns(layer))
                    .map(|kv| kv.widths.kv_elements)
            })
            .sum()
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
    use super::{
        AttentionWidths, KvLayout, LayerKind, ModelShape, RecurrenceShape, truncation_is_exact,
    };

    fn shape(recurrence: Option<RecurrenceShape>) -> ModelShape {
        ModelShape {
            moe: None,
            stream: None,
            kv_layout: None,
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
            gdp: None,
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
                    gdp: None,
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

    /// **A layout states each layer's ownership, producer and widths, and the pricing counts the owning layers at
    /// theirs**: E2B's 35 layers (four sliding then one full, seven times), the first 15 owning, the later ones reading
    /// layer 13 (sliding) or 14 (full); 12 sliding layers of 256 and 3 full of 512 hold 4,608 elements a position. A
    /// shape without a layout answers every attention layer its own, as before.
    ///
    /// **Mutation caught:** a shared layer reading the first owning layer of its kind instead of the last, a shared
    /// layer counted in the price, or the producer rule ignoring the kind.
    #[test]
    fn a_layout_states_its_owning_and_shared_layers_and_prices_the_owning_ones() {
        let sliding = AttentionWidths {
            kv_elements: 256,
            head_dim: 256,
            rotated_pairs: 128,
            window: Some(512),
        };
        let full = AttentionWidths {
            kv_elements: 512,
            head_dim: 512,
            rotated_pairs: 256,
            window: None,
        };
        let windowed: Vec<bool> = (0..35).map(|layer| layer % 5 != 4).collect();
        let layout = KvLayout::new(&windowed, 15, sliding, full).expect("E2B's layout");
        let mut e2b = shape(None);
        e2b.layers = 35;
        e2b.kv_elements = 512;
        e2b.kv_layout = Some(layout);
        assert_eq!(e2b.kv_layers(), 15);
        assert_eq!(e2b.kv_elements_per_position(), 12 * 256 + 3 * 512);
        assert_eq!(
            e2b.layer_kv(3).map(|kv| (kv.producer, kv.widths)),
            Some((3, sliding))
        );
        assert_eq!(
            e2b.layer_kv(14).map(|kv| (kv.producer, kv.widths)),
            Some((14, full))
        );
        assert_eq!(e2b.layer_kv(15).map(|kv| kv.producer), Some(13));
        assert_eq!(e2b.layer_kv(19).map(|kv| kv.producer), Some(14));
        assert_eq!(
            e2b.layer_kv(34).map(|kv| (kv.producer, kv.widths)),
            Some((14, full))
        );
        assert!(e2b.layer_kv(15).is_some_and(|kv| !kv.owns(15)));
        assert_eq!(e2b.layer_kv(35), None);
        // no shared layer without an owning layer of its kind, no windowed kind without a window, no full kind with one
        assert_eq!(KvLayout::new(&[false, true], 1, sliding, full), None);
        assert_eq!(
            KvLayout::new(
                &[true],
                1,
                AttentionWidths {
                    window: None,
                    ..sliding
                },
                full
            ),
            None
        );
        assert_eq!(
            KvLayout::new(
                &[true],
                1,
                sliding,
                AttentionWidths {
                    window: Some(4),
                    ..full
                }
            ),
            None
        );
        assert_eq!(KvLayout::new(&[true], 0, sliding, full), None);
        // without a layout: every attention layer its own, a recurrent one none
        let dense = shape(None);
        assert_eq!(dense.kv_layers(), 4);
        assert_eq!(dense.kv_elements_per_position(), 16);
        assert_eq!(dense.layer_kv(2).map(|kv| kv.widths.rotated_pairs), Some(2));
        let mixed = shape(Some(RecurrenceShape {
            gdp: None,
            state: 4,
            key_heads: 1,
            value_heads: 1,
            conv_kernel: 4,
            full_attention_interval: 4,
        }));
        assert_eq!(mixed.layer_kv(0), None);
        assert_eq!(mixed.kv_layers(), mixed.attention_layers());
    }
}

#[test]
fn nano_explicit_sparse_indices_and_gdp_history_are_exact() {
    let shape = ModelShape::nemochonk_nano();
    let recurrence = shape.recurrence.unwrap();
    let sparse = [3, 7, 12, 17, 22, 27, 32, 36];
    for layer in 0..=65 {
        assert_eq!(recurrence.attends(layer), sparse.contains(&layer));
        assert_eq!(
            recurrence.attention_layers(layer),
            sparse.iter().filter(|&&i| i < layer).count()
        );
        assert_eq!(shape.layer_kv(layer).is_some(), sparse.contains(&layer));
    }
    assert_eq!(shape.attention_layers(), 8);
    assert_eq!(shape.kv_elements_per_position(), 2048);
    assert_eq!(recurrence.conv_channels(), 16896);
    assert!(!shape.rewinds());
}
