// =============================================================================
// File: kv_rows.rs
// Description: The one per-layer layout of a key/value pool's rows (ADR-0016 amendment of 2026-12-02, slice 4), and the one recognition of a Gemma 4 size from its placement words by its layout block (ABI 75; a fine-tune's vocabulary, context, rotary base and epsilon its own, a layout of no size refused by name): which model layers own rows, where each owning layer's keys and values lie in a row (its row and its offset, the first row with room for it), a shared layer mapped to its producer's place and holding none, and the block bytes a pool is priced by, every owning layer at its own width; each row of one kind, the rows grouped into lanes of one width (ADR-0069 amendment of 2026-12-05).
// Example: let rows = KvRows::of(&shape).ok_or(refusal)?; let bytes = rows.block_bytes(16, 2); gemma4_of(&repr)? finds a Gemma 4 size's honest shape by its layout.
// =============================================================================

//! **What a pool's row is.** A pool is cut into arenas of one row width each (a position's keys, or its values, of one
//! row). A model whose every attention layer owns keys and values of one width gives each attention layer its own row,
//! as every pool did before this module: its rows are its attention layers and its row width is its `kv_elements`, so
//! its block bytes are byte for byte what they were. A model that states its layers one by one (a
//! [`tenta_core_types::KvLayout`]: Gemma 4) has rows of its widest owning layer's width, its owning layers packed into
//! them in layer order, each into the first row with room left for it (else it opens the next row), and its shared
//! layers hold no row: each maps to the place of the layer it reads.
//!
//! E2B: 12 sliding layers of 256 and 3 full layers of 512 pack into 9 rows of 512 (two sliding layers a row), 4,608
//! elements a position, against the 15 rows of 512 a layer a row would hold and the 35 the widest shape states.
//!
//! **The first row with room, not only the last** (2026-12-04): a layer narrower than the row that opened a row leaves
//! the rest of it to the next layer that fits there, of whichever kind. The 12B's full layers (one head of 512) share
//! rows of 2,048 four a row, 42 rows where taking only the last row held 48; E4B's fifth sliding layer of a run (512)
//! fills the half its run left beside the full layer's row, 14 rows where it held 16. A layer's place is only where its
//! keys and values lie, so no product, attention or pick reads another bit.
//!
//! **A row holds one kind** (ADR-0069 amendment of 2026-12-05, decision 1): a layer goes into the first row with room
//! among the rows of its own window, so a sliding layer's row and a full layer's row are never one. With rows of the
//! widest layer's width and two kinds, room alone already kept them apart (a row one kind opened has less room left
//! than a layer of the other needs); the kind in the rule makes that a promise the lanes ([`KvRows::lanes`]) rest on.
//!
//! **The attached lanes** (ADR-0050 amendment of 2026-12-08, plan role 24 `drafter-lane`): a drafter that keeps its
//! context in its target's pool asks [`KvRows::with_attached`] for rows of its own, one a drafter layer, appended after
//! the target's rows as whole full lanes of the target's lane width. No target layer has a place in them; a seat holds
//! them as it holds every other lane (its promise, its map, its images, its spill, its prefix handles, its release), so a
//! drafter's context is records of `P` and every road below the card moves it with the seat.
//!
//! **One layout every device reads.** A backend writes and reads a layer's keys and values at [`KvRows::place`] and
//! prices its pool by [`KvRows::rows`] and [`KvRows::block_bytes`]; it decides neither.

use tenta_core_types::{LayerKv, ModelShape};

/// **Where one layer's keys and values lie in a pool's rows**: row `row`, elements `offset .. offset + width` of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowPlace {
    pub row: usize,
    pub offset: usize,
    pub width: usize,
}

/// **The rows of a model's key/value pool and every layer's place in them.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvRows {
    row_elements: usize,
    rows: usize,
    /// **Each row's kind**: the window of the layers it holds (`None`: full attention). A row holds layers of one kind
    /// (ADR-0069 amendment of 2026-12-05, decision 1).
    windows: Vec<Option<usize>>,
    /// One a model layer: its producer's place; `None` for a layer that reads no cache (a recurrent layer).
    places: Vec<Option<RowPlace>>,
    /// **The attached layers** ([`Self::with_attached`]): a drafter's layers whose context the pool holds, one a row
    /// after the model's; zero for none.
    attached: usize,
}

impl KvRows {
    /// **The rows of `shape`'s pool**: its owning layers packed in layer order into rows of the widest owning layer's
    /// width, each shared layer at its producer's place. `None` for a shape with no owning layer, a layer wider than
    /// the row, or a shared layer whose producer owns no place.
    #[must_use]
    pub fn of(shape: &ModelShape) -> Option<Self> {
        let layers: Vec<Option<LayerKv>> = (0..shape.layers)
            .map(|layer| shape.layer_kv(layer))
            .collect();
        let row_elements = layers
            .iter()
            .enumerate()
            .filter_map(|(layer, kv)| kv.filter(|kv| kv.owns(layer)))
            .map(|kv| kv.widths.kv_elements)
            .max()
            .filter(|width| *width > 0)?;
        let mut places: Vec<Option<RowPlace>> = vec![None; layers.len()];
        // the elements of each open row already taken, and the kind (window) of its layers
        let mut taken: Vec<usize> = Vec::new();
        let mut windows: Vec<Option<usize>> = Vec::new();
        for (layer, kv) in layers.iter().enumerate() {
            let Some(kv) = kv.filter(|kv| kv.owns(layer)) else {
                continue;
            };
            let width = kv.widths.kv_elements;
            let window = kv.widths.window;
            let room = taken
                .iter()
                .zip(&windows)
                .position(|(used, kind)| *kind == window && used + width <= row_elements);
            let row = match room {
                Some(row) => row,
                None => {
                    taken.push(0);
                    windows.push(window);
                    taken.len() - 1
                }
            };
            let used = taken.get_mut(row)?;
            let offset = *used;
            *used += width;
            *places.get_mut(layer)? = Some(RowPlace { row, offset, width });
        }
        let rows = taken.len();
        for (layer, kv) in layers.iter().enumerate() {
            if let Some(kv) = kv.filter(|kv| !kv.owns(layer)) {
                let producer = (*places.get(kv.producer)?)?;
                if producer.width != kv.widths.kv_elements {
                    return None;
                }
                *places.get_mut(layer)? = Some(producer);
            }
        }
        Some(Self {
            row_elements,
            rows,
            windows,
            places,
            attached: 0,
        })
    }

    /// **The rows with `layers` attached layers** (ADR-0050 amendment of 2026-12-08, plan role 24 `drafter-lane`): a
    /// drafter whose `layers` layers each keep one row of the pool, at offset zero and at most [`Self::row_elements`]
    /// wide, beside the model's. They take [`Self::attached_lanes`] whole full lanes of the model's lane width, after the
    /// model's rows, and no model layer has a place in them. Zero layers is the model's own rows.
    #[must_use]
    pub fn with_attached(self, layers: usize) -> Self {
        Self {
            attached: layers,
            ..self
        }
    }

    /// **The model's own lane width** (`g` of [`Self::lanes`]): the greatest common divisor of its kinds' row counts.
    fn model_lane_width(&self) -> usize {
        let mut counts: Vec<(Option<usize>, usize)> = Vec::new();
        for window in &self.windows {
            match counts.iter_mut().find(|(kind, _)| kind == window) {
                Some((_, count)) => *count += 1,
                None => counts.push((*window, 1)),
            }
        }
        counts
            .iter()
            .map(|(_, count)| *count)
            .fold(0, greatest_common_divisor)
    }

    /// **The full lanes the attached layers take**: `ceil(layers / g)`, zero for none.
    #[must_use]
    pub fn attached_lanes(&self) -> usize {
        self.attached.div_ceil(self.model_lane_width().max(1))
    }

    /// **The row attached layer `layer` keeps** (at offset zero): the `layer`-th row after the model's; `None` past the
    /// attached layers. A backend reads the row's lane and slot from [`KvLanes::of_row`].
    #[must_use]
    pub fn attached_row(&self, layer: usize) -> Option<usize> {
        (layer < self.attached).then_some(self.rows + layer)
    }

    /// **The pool's lanes** (ADR-0069 amendment of 2026-12-05, decision 2): the rows grouped by kind into lanes of
    /// `g` rows each, `g` the greatest common divisor of the kinds' row counts, each kind's rows in row order. A pool
    /// block is one lane's positions. A model of one kind has one lane of every row.
    #[must_use]
    pub fn lanes(&self) -> KvLanes {
        let mut kinds: Vec<(Option<usize>, Vec<usize>)> = Vec::new();
        for (row, window) in self.windows.iter().enumerate() {
            match kinds.iter_mut().find(|(kind, _)| kind == window) {
                Some((_, rows)) => rows.push(row),
                None => kinds.push((*window, vec![row])),
            }
        }
        let width = self.model_lane_width();
        // (the attached lanes are their own full lanes after the model's: never merged into the model's full rows, which
        // would change `g`)
        let attached = self.attached_lanes() * width;
        kinds.push((None, (self.rows..self.rows + attached).collect()));
        kinds.retain(|(_, rows)| !rows.is_empty());
        let mut lanes = Vec::new();
        let mut of_row = vec![(0, 0); self.rows + attached];
        for (window, rows) in &kinds {
            for chunk in rows.chunks(width.max(1)) {
                for (slot, row) in chunk.iter().enumerate() {
                    if let Some(place) = of_row.get_mut(*row) {
                        *place = (lanes.len(), slot);
                    }
                }
                lanes.push(KvLane {
                    window: *window,
                    rows: chunk.to_vec(),
                });
            }
        }
        KvLanes {
            width,
            lanes,
            of_row,
        }
    }

    /// **The pool as one lane of every row** (ADR-0069 amendment of 2026-12-05, decision 8): what a backend that has
    /// not adopted the rings (or runs with them off) declares, every row a slot of the one unwindowed lane, so its
    /// arenas, table and pricing are what they were before the lanes.
    #[must_use]
    pub fn one_lane(&self) -> KvLanes {
        let rows = self.rows();
        KvLanes {
            width: rows,
            lanes: vec![KvLane {
                window: None,
                rows: (0..rows).collect(),
            }],
            of_row: (0..rows).map(|row| (0, row)).collect(),
        }
    }

    /// **The window of row `row`'s layers**: `None` for full attention or past the rows.
    #[must_use]
    pub fn row_window(&self, row: usize) -> Option<usize> {
        self.windows.get(row).copied().flatten()
    }

    /// **The pool's rows**: the arenas a pool holds a side of (its `cache_layers`), the attached lanes' rows
    /// ([`Self::with_attached`]) among them.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows + self.attached_lanes() * self.model_lane_width()
    }

    /// The elements of one row: the widest owning layer's key/value elements.
    #[must_use]
    pub const fn row_elements(&self) -> usize {
        self.row_elements
    }

    /// **Where layer `layer` reads and (where it owns them) writes its keys and values**: its producer's place; `None`
    /// for a layer that reads no cache or past the layers.
    #[must_use]
    pub fn place(&self, layer: usize) -> Option<RowPlace> {
        self.places.get(layer).copied().flatten()
    }

    /// **The staging set of each slot of the pool laid out by `lanes`** for a staged pass that reads the layers in
    /// order ([`crate::stage_reads::stage_sets_of_rows`] over each layer's slot, one a pool arena): a slot its layers read
    /// apart is read from the tier again each time, into the set its first read took. **Only the full lanes' layers
    /// read the tier** (a staged seat's rings stay on the card, ADR-0069 amendment of 2026-12-05): a ring's layer reads
    /// its own blocks and is no load. One lane of every row ([`Self::one_lane`]) is every layer's row, as before the
    /// lanes. `None` where the order cannot be staged over the sets.
    #[must_use]
    pub fn stage_sets(&self, lanes: &KvLanes) -> Option<Vec<usize>> {
        let reads: Vec<usize> = self
            .places
            .iter()
            .flatten()
            .filter_map(|place| lanes.load_of_row(place.row))
            .collect();
        crate::stage_reads::stage_sets_of_rows(&reads, lanes.width())
    }

    /// The key/value elements one position holds in the pool, one side: every row at its width.
    #[must_use]
    pub fn elements_per_position(&self) -> usize {
        self.rows() * self.row_elements
    }

    /// **One row's block of `block_positions` positions at `element_bytes` an element, one side**: what a pool block
    /// costs a row (`key_bytes_per_block`, and the same for the values), `None` past 64 bits.
    #[must_use]
    pub fn block_bytes(&self, block_positions: u64, element_bytes: u64) -> Option<u64> {
        (self.row_elements as u64)
            .checked_mul(block_positions)?
            .checked_mul(element_bytes)
    }
}

/// **One lane of a pool** (ADR-0069 amendment of 2026-12-05): rows of one kind, a block's positions of each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvLane {
    /// The window of the lane's layers; `None` for full attention.
    pub window: Option<usize>,
    /// The lane's rows, in row order; slot `j` of the lane is `rows[j]`.
    pub rows: Vec<usize>,
}

/// **A pool's rows grouped into lanes of one width** ([`KvRows::lanes`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvLanes {
    width: usize,
    lanes: Vec<KvLane>,
    /// One a row: its lane and its slot in the lane.
    of_row: Vec<(usize, usize)>,
}

impl KvLanes {
    /// **The rows a lane holds**: every lane's `g`.
    #[must_use]
    pub const fn width(&self) -> usize {
        self.width
    }

    /// The lanes, each kind's in row order, the kinds in the order of their first rows.
    #[must_use]
    pub fn lanes(&self) -> &[KvLane] {
        &self.lanes
    }

    /// **Row `row`'s lane and its slot in the lane**; `None` past the rows.
    #[must_use]
    pub fn of_row(&self, row: usize) -> Option<(usize, usize)> {
        self.of_row.get(row).copied()
    }

    /// **The load a staged pass reads row `row` by**: its slot (the pool arena that holds it) where its lane is a full
    /// one, whose blocks a staged seat keeps on the tier; `None` for a ring's row (a staged seat's rings stay on the
    /// card) and a row past the pool. One lane of every row: the row itself.
    #[must_use]
    pub fn load_of_row(&self, row: usize) -> Option<usize> {
        let (lane, slot) = self.of_row(row)?;
        self.lanes
            .get(lane)
            .is_some_and(|lane| lane.window.is_none())
            .then_some(slot)
    }
}

const fn greatest_common_divisor(a: usize, b: usize) -> usize {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let rest = a % b;
        a = b;
        b = rest;
    }
    a
}

/// **Why a shape that states layer kinds is refused where it names no Gemma 4 size** (ABI 75): the layout block is a
/// Gemma 4 load's alone, and a shape whose other figures are none of the supported sizes' would otherwise be priced by
/// its widest figures (E2B's 35 layers of 512, 3.9 times its rows). Every backend's placement words answer this
/// sentence.
pub const GEMMA4_LAYOUT_OF_NO_SIZE: &str = "the shape states its layer kinds (ABI 75) but its figures are none of \
     Gemma 4's supported sizes (E2B, E4B, 12B, 31B): no road prices a layout of attention kinds by its widest figures";

/// **Why a shape that states layer kinds is refused where its rotary base is not positive** (ABI 75): Gemma 4 rotates
/// every layer, and a fine-tune's rotary base is the file's own (ADR-0070), so a base of zero, below zero or not a number
/// is no Gemma 4 file's, refused by its own sentence before any size is looked for.
pub const GEMMA4_ROPE_BASE_NOT_POSITIVE: &str = "the shape states its layer kinds (ABI 75) with a rotary base that is \
     not a positive number: every Gemma 4 layer rotates its heads";

/// **The Gemma 4 text shape a placement shape names, with a sizing block** (ADR-0016 amendment of 2026-12-02; by its
/// layout since ABI 75, the a2 review's M3): a shape whose layout block is present and whose every figure is one of
/// `tenta_execution_artifact::gemma4_text_shapes`' files' but its vocabulary, context, rotary base and epsilon (a
/// fine-tune or a quantization of a supported size; ADR-0070: those are the file's own) answers that size's honest
/// shape, those four figures the wire's, and its block. **The block is a sizing block, not a load's**: its figures are
/// the size's but the four the wire states, so its sliding rotary base, soft-cap and embedding scale are the closed
/// size's, never read from the file; a load reads its own block from the resident metadata.
///
/// `Ok(None)` for a shape with no layout; [`GEMMA4_ROPE_BASE_NOT_POSITIVE`] for a layout beside a rotary base that is not
/// positive; [`GEMMA4_LAYOUT_OF_NO_SIZE`] for a shape with a layout that names no size.
/// The one recognition of a kind-16 shape before a load, every backend's.
///
/// # Errors
///
/// [`GEMMA4_ROPE_BASE_NOT_POSITIVE`] or [`GEMMA4_LAYOUT_OF_NO_SIZE`], which every backend's placement words surface by
/// name.
pub fn gemma4_of(
    shape: &tenta_device::plugin::repr::ModelShapeRepr,
) -> Result<Option<(ModelShape, tenta_execution_artifact::Gemma4Metadata)>, &'static str> {
    if shape.kv_layout.layout_present != 1 {
        return Ok(None);
    }
    let rope_base = f32::from_bits(shape.rope_base_bits);
    if rope_base.is_nan() || rope_base <= 0.0 {
        return Err(GEMMA4_ROPE_BASE_NOT_POSITIVE);
    }
    let found = (|| {
        let vocabulary = u32::try_from(shape.vocabulary).ok()?;
        let context = u32::try_from(shape.context).ok()?;
        tenta_execution_artifact::gemma4_text_shapes()
            .ok()?
            .into_iter()
            .find_map(|(_, mut block)| {
                block.vocabulary = vocabulary;
                block.context = context;
                if block.has_full_layer() {
                    block.full_rope_base_bits = shape.rope_base_bits;
                } else {
                    block.sliding_rope_base_bits = shape.rope_base_bits;
                }
                block.epsilon_bits = shape.epsilon_bits;
                let honest = block.model_shape().ok()?;
                shape.is_exactly(&honest).then_some((honest, block))
            })
    })();
    found.map(Some).ok_or(GEMMA4_LAYOUT_OF_NO_SIZE)
}

#[cfg(test)]
#[path = "kv_rows_tests.rs"]
mod tests;
