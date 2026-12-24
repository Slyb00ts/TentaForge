// =============================================================================
// File: nano_tower.rs
// Description: The geometry of NemoChonk Nano's vision tower, the rows a window leaves and the turns of its rotary, read once
//              for every backend whose kernels multiply its mmproj as it is stored (ADR-0016 amendment of 2026-12-23).
// Example: let shape = NanoTowerShape::stored(&metadata, [2048, 128])?; let rows = shape.rows_of([84, 62]);
// =============================================================================

//! `tenta_vision_tower::nemochonk_rows` is the definition of the graph; what is here is what a backend needs before it has a
//! kernel: which tensors there are and in which encoding, how wide each matrix is, how many rows a picture leaves, and by
//! how much a pair of channels turns.

use tenta_execution_artifact::{ResidentMetadata, VisionMetadata};

/// Patches of a merged cell a side.
pub const CELL_SIDE: usize = 2;
/// The columns a product's rows are padded to.
pub const PADDED: usize = 256;

/// The two matrices the file stores as `F32`, and the row between two lines of cells.
pub const EMBEDDING: &str = "v.patch_embd.weight";
pub const MERGER: &str = "mm.patch_merger.weight";
pub const BREAK_ROW: &str = "v.token_embd.img_break";
/// The gains ahead of the first block and behind the last, and the two matrices behind the merger.
pub const FIRST_GAIN: &str = "v.pre_ln.weight";
pub const LAST_GAIN: &str = "mm.input_norm.weight";
pub const PROJECTION: [&str; 2] = ["mm.1.weight", "mm.2.weight"];

/// The resident encodings the products read: a vector and the two matrices above are `F32`, the rest `Q8_0`.
const PLAIN_F32: u32 = 0;
const Q8_0: u32 = 9;
/// The names of the encodings a Nano mmproj may hold, by resident code.
const STORED: [(u32, &str); 8] = [
    (PLAIN_F32, "F32"),
    (1, "BF16"),
    (2, "F16"),
    (3, "Q4_K"),
    (4, "Q6_K"),
    (Q8_0, "Q8_0"),
    (120, "Q5_K"),
    (132, "IQ4_XS"),
];

/// **The geometry of the tower.**
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NanoTowerShape {
    pub hidden: usize,
    pub heads: usize,
    /// The feed-forward width.
    pub wide: usize,
    pub blocks: usize,
    /// Values of a patch, and the columns its row is padded to.
    pub patch: usize,
    pub padded: usize,
    /// The most patches a side.
    pub side: usize,
    pub output: usize,
    pub epsilon: f32,
    pub theta: f64,
}

impl NanoTowerShape {
    /// The geometry of a tower of heads of `head` channels.
    ///
    /// # Errors
    /// Why no kernel computes it.
    pub fn of(vision: &VisionMetadata, head: usize) -> Result<Self, String> {
        let count = |value: u32| value as usize;
        let patch = count(vision.patch_size).pow(2) * count(vision.channels);
        let shape = Self {
            hidden: count(vision.hidden),
            heads: count(vision.heads),
            wide: count(vision.feed_forward),
            blocks: count(vision.blocks),
            patch,
            padded: patch.next_multiple_of(PADDED),
            side: count(vision.position_side),
            output: count(vision.projection),
            epsilon: f32::from_bits(vision.epsilon_bits),
            theta: f64::from(f32::from_bits(vision.rope_theta_bits)),
        };
        let whole = |columns: usize| columns > 0 && columns.is_multiple_of(PADDED);
        if shape.heads * head != shape.hidden
            || count(vision.spatial_merge) != CELL_SIDE
            || ![shape.hidden, shape.wide, shape.output]
                .into_iter()
                .all(whole)
            || shape.blocks == 0
            || patch == 0
            || !patch.is_multiple_of(4)
            || !(CELL_SIDE..=256).contains(&shape.side)
        {
            return Err(format!(
                "{} heads over {} channels, a branch of {} and rows of {}, where a head is {head}",
                shape.heads, shape.hidden, shape.wide, shape.output
            ));
        }
        Ok(shape)
    }

    /// [`Self::of`] a tower whose every tensor is of the encoding that a product of `Q8_0` rows and one of `F32` rows read,
    /// over a stream of `hidden` channels.
    ///
    /// # Errors
    /// Why not: another geometry, or by name a tensor of another encoding.
    pub fn stored(metadata: &ResidentMetadata, [hidden, head]: [usize; 2]) -> Result<Self, String> {
        let vision = metadata
            .vision
            .as_ref()
            .ok_or("the metadata carries no vision block")?;
        let shape = Self::of(vision, head)?;
        if shape.hidden != hidden {
            return Err(format!(
                "a stream of {} channels, where the kernels compute one of {hidden}",
                shape.hidden
            ));
        }
        for source in &metadata.sources {
            let plain = source.source_dimensions.len() == 1
                || matches!(source.name.as_str(), EMBEDDING | MERGER);
            let reads = if plain { PLAIN_F32 } else { Q8_0 };
            if source.destination_encoding != reads {
                let stored = STORED
                    .iter()
                    .find(|own| own.0 == source.destination_encoding);
                return Err(format!(
                    "{} is stored as {}, which no product here reads: serve the model with its Q8_0 mmproj",
                    source.name,
                    stored.map_or("an encoding of no name", |own| own.1)
                ));
            }
        }
        Ok(shape)
    }

    /// The most patches of a window.
    #[must_use]
    pub const fn most_patches(&self) -> usize {
        self.side * self.side
    }

    /// The rows that a window of `[across, down]` patches leaves: a row a cell, and one behind each line of cells but the
    /// last.
    #[must_use]
    pub const fn rows_of(&self, [across, down]: [usize; 2]) -> usize {
        let lines = down / CELL_SIDE;
        across / CELL_SIDE * lines + lines - 1
    }

    /// The most rows of a window.
    #[must_use]
    pub const fn most_rows(&self) -> usize {
        self.rows_of([self.side, self.side])
    }

    /// (cos, sin) of every pair of channels of a head's first half at each row, then of its second half's at each column:
    /// with `n` pairs a head, pair `j` of the first half turns by `theta^(-2j / n)` a row, of the second by
    /// `theta^(-(2j + 1) / n)` a column.
    fn pairs(&self) -> impl Iterator<Item = [f32; 2]> {
        let pairs = self.hidden / self.heads / 2;
        let section = pairs / 2;
        (0..2)
            .flat_map(|half| (0..self.side).map(move |at| (half, at)))
            .flat_map(move |(half, at)| (0..section).map(move |pair| (at, 2 * pair + half)))
            .map(move |(at, step)| {
                let angle = at as f64 * self.theta.powf(-(step as f64) / pairs as f64);
                [angle.cos() as f32, angle.sin() as f32]
            })
    }

    /// The table of the turns as the kernels read it: `f32`, a cosine and a sine a pair.
    #[must_use]
    pub fn turns(&self) -> Vec<u8> {
        self.pairs().flatten().flat_map(f32::to_le_bytes).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: NanoTowerShape = NanoTowerShape {
        hidden: 2048,
        heads: 16,
        wide: 6144,
        blocks: 30,
        patch: 588,
        padded: 768,
        side: 110,
        output: 3072,
        epsilon: 1e-5,
        theta: 1e4,
    };

    /// A row a cell and a break behind each line but the last: the largest picture leaves 55 lines of 55 cells.
    #[test]
    fn a_picture_leaves_a_row_a_cell_and_the_breaks_between_its_lines() {
        assert_eq!(SHAPE.rows_of([110, 110]), 3079);
        assert_eq!(SHAPE.most_rows(), 3079);
        assert_eq!(SHAPE.rows_of([84, 62]), 42 * 31 + 30);
        assert_eq!(SHAPE.rows_of([2, 2]), 1);
    }

    /// The first half's pairs turn by the row at even steps, the second half's by the column at odd ones; place zero turns
    /// nothing.
    #[test]
    fn the_first_half_turns_by_the_row_and_the_second_by_the_column() {
        let turns = SHAPE.pairs().collect::<Vec<_>>();
        assert_eq!(SHAPE.turns().len(), turns.len() * 8);
        assert_eq!(turns.len(), 2 * 110 * 32);
        assert!(turns[..32].iter().all(|own| *own == [1.0, 0.0]));
        let at = |half: usize, place: usize, pair: usize| turns[(half * 110 + place) * 32 + pair];
        let of = |place: f64, step: f64| {
            let angle = place * 1e4_f64.powf(-step / 64.0);
            [angle.cos() as f32, angle.sin() as f32]
        };
        assert_eq!(at(0, 3, 5), of(3.0, 10.0));
        assert_eq!(at(1, 109, 31), of(109.0, 63.0));
    }
}
