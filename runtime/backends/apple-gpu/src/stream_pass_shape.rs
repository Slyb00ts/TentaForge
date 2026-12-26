// =============================================================================
// File: stream_pass_shape.rs
// Description: The geometry of the Metal Stream program's slice-4 kernels (`stream.metal`, TF-P02-140 phase 3): a pass's
//              rows as seat runs (position, first and last row, record, block table), the QSA indexer's strides and the
//              rotary angles it reads, the attention over the selected blocks and the n-gram layer, each held to what
//              its kernels compute before a dispatch is made, with the parameter words the kernels read.
// Example: let rows = StreamRows::new(&[StreamSeatRun { first_position: 0, rows: 4, record: 0, table: 0 }])?;
// =============================================================================

//! Host code, compiled on every platform so its refusals are tested everywhere; the dispatches are `stream_kernels`'
//! (Metal only). Every figure is a function of the pass's rows and the model's shape alone: no kernel's split or order
//! is chosen by the row count.

use crate::error::MetalError;
use crate::placement::METAL_BLOCK_POSITIONS;
use crate::stream_shape::words;
use tenta_schedule::qsa::{
    BLOCK_POSITIONS, INDEX_HEADS, INDEX_ROTARY_HALF, INDEX_WIDTH, attended_blocks, mask_words,
    visible_blocks,
};
use tenta_schedule::rotary::{half_frequencies, rotary_angles};

/// Words a pass row takes (`STREAM_ROW_WORDS`): its position, its seat's first and last row of the pass, its seat's
/// record and the word of its seat's block table's first entry.
pub(crate) const STREAM_ROW_WORDS: usize = 5;
/// Threads of the indexer's prep (an element of a head each).
pub(crate) const QSA_PREP_THREADS: usize = INDEX_WIDTH;
/// Threads of a score threadgroup (`QSA_SCORE_THREADS`, a block each).
pub(crate) const QSA_SCORE_THREADS: usize = 256;
/// Rows of a tiled score threadgroup (`QSA_SCORE_ROWS`): rows of one seat read each block key once for all of them.
pub(crate) const QSA_SCORE_ROWS: usize = 8;
/// **The fewest threadgroups a tiled score grid keeps** ([`QsaShape::score_rows`]): a grid that tiles into fewer (a
/// short pass at a shallow position, a decode step) takes a row a threadgroup, eight times as many. Both tilings answer
/// the same bits (`the_scores_are_the_same_bits_a_row_or_eight_a_threadgroup`).
pub(crate) const QSA_TILED_GROUPS_LEAST: usize = 512;
/// Threads of the selection's threadgroup (`QSA_SELECT_THREADS`).
pub(crate) const QSA_SELECT_THREADS: usize = 256;
/// Values of the index product's output a row: its query heads, then its raw key.
pub(crate) const QSA_PROJECTED: usize = (INDEX_HEADS + 1) * INDEX_WIDTH;
/// Values of a row's angles: the cosines and sines of its position, then of its block's first.
pub(crate) const QSA_TURNS: usize = 4 * INDEX_ROTARY_HALF;
/// Block keys of a pool block (`QSA_KEYS_PER_POOL_BLOCK`).
pub(crate) const QSA_KEYS_PER_POOL_BLOCK: usize = METAL_BLOCK_POSITIONS as usize / BLOCK_POSITIONS;
/// Bytes of one pool block of the index lane: its block keys in half.
pub(crate) const QSA_LANE_BLOCK_BYTES: usize = QSA_KEYS_PER_POOL_BLOCK * INDEX_WIDTH * 2;
/// Values of a seat's ring: its open block's raw keys.
pub(crate) const QSA_RING_VALUES: usize = BLOCK_POSITIONS * INDEX_WIDTH;
/// Threads of the attention over the selected blocks: 32 SIMD groups (`MASKED_SIMD_GROUPS`).
pub(crate) const MASKED_ATTENTION_THREADS: usize = 1_024;
/// The widest head that attention holds (`MASKED_MOST_WIDTH`).
pub(crate) const MASKED_MOST_WIDTH: usize = 256;
/// The threadgroups a long row's query heads fill (`MASKED_SPLIT_THREADGROUPS`): a (head, row) takes at most this over
/// the heads splits (clamped to 1..[`MASKED_MOST_SPLITS`]), one a 64 attended blocks. Two for Qwen4's 16 heads: of one,
/// two, four and eight, two walked a decode row's selection after 32K the fastest (`the_masked_attention_rates`, 2026-12-10).
pub(crate) const MASKED_SPLIT_THREADGROUPS: usize = 32;
/// The most splits a (head, row) takes (`MASKED_MOST_SPLITS`).
pub(crate) const MASKED_MOST_SPLITS: usize = 8;
/// Threads of the combine of a (head, row)'s splits: a column each (`stream_masked_combine_f32`).
pub(crate) const MASKED_COMBINE_THREADS: usize = MASKED_MOST_WIDTH;

// The kernels' constants are the shared rule's (`QSA_HEADS`, `QSA_WIDTH`, `QSA_PAIRS`, `QSA_BLOCK`, `QSA_BUDGET`).
const _: () = assert!(
    INDEX_HEADS == 4
        && INDEX_WIDTH == 128
        && INDEX_ROTARY_HALF == 32
        && BLOCK_POSITIONS == 4
        && tenta_schedule::qsa::BUDGET_BLOCKS == 512
        && QSA_KEYS_PER_POOL_BLOCK == 4
);

fn refused(kernel: &'static str, reason: String) -> MetalError {
    MetalError::InvalidShape { kernel, reason }
}

fn narrow(kernel: &'static str, value: usize, what: &str) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| refused(kernel, format!("{what} of {value} past 32 bits")))
}

/// **One seat's rows of a pass**: `rows` consecutive rows from position `first_position`, its record (the indexer's
/// ring and the n-gram history are records of that index) and the word of its block table's first entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StreamSeatRun {
    pub(crate) first_position: u32,
    pub(crate) rows: u32,
    pub(crate) record: u32,
    pub(crate) table: u32,
}

/// **A pass's rows** as the slice-4 kernels read them: its seats' runs back to back, each seat once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StreamRows {
    runs: Vec<StreamSeatRun>,
    rows: usize,
}

impl StreamRows {
    const KERNEL: &'static str = "stream rows";

    /// The rows of `runs`, in that order.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for no run, an empty run, a run whose last position passes 32 bits, or a record
    /// two runs name (their rings and histories would be written twice).
    pub(crate) fn new(runs: &[StreamSeatRun]) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        if runs.is_empty() {
            return Err(refused(k, "a pass of no rows".to_owned()));
        }
        let mut records: Vec<u32> = runs.iter().map(|run| run.record).collect();
        records.sort_unstable();
        if let Some([twice, _]) = records.array_windows::<2>().find(|[a, b]| a == b) {
            return Err(refused(
                k,
                format!("record {twice} is the record of two runs of one pass"),
            ));
        }
        let mut rows = 0_usize;
        for run in runs {
            if run.rows == 0 || run.first_position.checked_add(run.rows - 1).is_none() {
                return Err(refused(
                    k,
                    format!(
                        "a run of {} rows from position {}",
                        run.rows, run.first_position
                    ),
                ));
            }
            rows += run.rows as usize;
        }
        narrow(k, rows, "rows")?;
        Ok(Self {
            runs: runs.to_vec(),
            rows,
        })
    }

    /// **The rows a rows buffer holds** (`rows` of [`STREAM_ROW_WORDS`] words), each row held to its run.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for fewer bytes, or a row whose first and last rows, position, record or table are
    /// not its run's.
    #[cfg(test)]
    pub(crate) fn read(bytes: &[u8], rows: usize) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        let needed = rows.saturating_mul(STREAM_ROW_WORDS * 4);
        if rows == 0 || bytes.len() < needed {
            return Err(refused(k, format!("{rows} rows in {} bytes", bytes.len())));
        }
        let word = |row: usize, field: usize| {
            let at = (row * STREAM_ROW_WORDS + field) * 4;
            u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
        };
        let mut runs = Vec::new();
        let mut row = 0_usize;
        while row < rows {
            let (position, first, last) = (word(row, 0), word(row, 1), word(row, 2));
            if first as usize != row || (last as usize) < row || last as usize >= rows {
                return Err(refused(
                    k,
                    format!("row {row} names rows {first} to {last} as its run"),
                ));
            }
            let run = StreamSeatRun {
                first_position: position,
                rows: last - first + 1,
                record: word(row, 3),
                table: word(row, 4),
            };
            for (offset, member) in (row..=last as usize).enumerate() {
                let expected = [
                    position.checked_add(offset as u32),
                    Some(first),
                    Some(last),
                    Some(run.record),
                    Some(run.table),
                ];
                if (0..STREAM_ROW_WORDS).any(|field| Some(word(member, field)) != expected[field]) {
                    return Err(refused(
                        k,
                        format!("row {member} is not row {offset} of the run from row {first}"),
                    ));
                }
            }
            runs.push(run);
            row = last as usize + 1;
        }
        Self::new(&runs)
    }

    /// Rows of the pass.
    pub(crate) const fn rows(&self) -> usize {
        self.rows
    }

    /// **Whether the indexer's prep writes the rings itself** (`QsaPrepParams::ring_inside`): every run of the pass is
    /// one row, so no row's prep reads a ring slot another row of the pass writes. A pass of longer runs keeps the ring
    /// launch after its prep.
    pub(crate) fn rings_in_prep(&self) -> bool {
        self.runs.iter().all(|run| run.rows == 1)
    }

    /// The seats' runs, in pass order.
    pub(crate) fn runs(&self) -> &[StreamSeatRun] {
        &self.runs
    }

    /// Every row's position, in pass order.
    pub(crate) fn positions(&self) -> impl Iterator<Item = u32> + '_ {
        self.runs
            .iter()
            .flat_map(|run| (0..run.rows).map(move |offset| run.first_position + offset))
    }

    /// The words of the rows buffer.
    pub(crate) fn bytes(&self) -> Vec<u8> {
        let mut fields = Vec::with_capacity(self.rows * STREAM_ROW_WORDS);
        let mut first = 0_u32;
        for run in &self.runs {
            let last = first + run.rows - 1;
            for offset in 0..run.rows {
                fields.extend_from_slice(&[
                    run.first_position + offset,
                    first,
                    last,
                    run.record,
                    run.table,
                ]);
            }
            first = last + 1;
        }
        words(&fields)
    }

    /// Records a buffer of records must hold: the largest named, and one.
    pub(crate) fn records(&self) -> usize {
        self.runs
            .iter()
            .map(|run| run.record as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// **Every table entry a row reads is in the table and names a pool block below `pool_blocks`**: a run's entries
    /// from its table word to the one of its last position.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] naming the run and the entry.
    pub(crate) fn hold_table(
        &self,
        kernel: &'static str,
        table: &[u8],
        pool_blocks: usize,
    ) -> Result<(), MetalError> {
        for run in &self.runs {
            let last = (run.first_position + run.rows - 1) as usize;
            let entries = last / METAL_BLOCK_POSITIONS as usize + 1;
            let first = run.table as usize;
            for at in first..first + entries {
                let entry = table
                    .get(at * 4..at * 4 + 4)
                    .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]));
                match entry {
                    Some(block) if (block as usize) < pool_blocks => {}
                    Some(block) => {
                        return Err(refused(
                            kernel,
                            format!("table word {at} names pool block {block} of {pool_blocks}"),
                        ));
                    }
                    None => {
                        return Err(refused(
                            kernel,
                            format!(
                                "a run to position {last} reads table word {at}, past the table's {}",
                                table.len() / 4
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

/// **The angles the indexer turns a row by**: [`QSA_TURNS`] values a row, the cosines and sines of the shared rotary
/// (`tenta_schedule::rotary`, frequencies `theta^(-2i/64)`) at the row's position, then at its block's first position.
pub(crate) fn qsa_turns(rows: &StreamRows, theta: f32) -> Vec<f32> {
    let frequencies = half_frequencies(2 * INDEX_ROTARY_HALF, theta);
    let mut turns = vec![0.0_f32; rows.rows() * QSA_TURNS];
    for (row, position) in rows.positions().enumerate() {
        let position = position as usize;
        let (query, key) =
            turns[row * QSA_TURNS..(row + 1) * QSA_TURNS].split_at_mut(QSA_TURNS / 2);
        rotary_angles(&frequencies, position, query);
        rotary_angles(
            &frequencies,
            position / BLOCK_POSITIONS * BLOCK_POSITIONS,
            key,
        );
    }
    turns
}

/// **The indexer's strides of a pass**: the index product's row, the epsilon of its norms, a record's ring, a row's
/// scores and a row's mask words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct QsaShape {
    projected_stride: u32,
    epsilon: f32,
    ring_stride: u32,
    score_stride: u32,
    mask_stride: u32,
}

impl QsaShape {
    const KERNEL: &'static str = "stream_qsa";

    /// The strides `rows` need at their least: a row's scores for the most complete blocks a row sees, its mask
    /// words for the most blocks it attends, a ring of [`QSA_RING_VALUES`].
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for an index row shorter than [`QSA_PROJECTED`], or a negative or non-finite
    /// epsilon.
    pub(crate) fn for_rows(
        rows: &StreamRows,
        projected_stride: usize,
        epsilon: f32,
    ) -> Result<Self, MetalError> {
        let last = rows.positions().max().unwrap_or(0) as usize;
        Self::new(
            projected_stride,
            epsilon,
            QSA_RING_VALUES,
            visible_blocks(last).max(1),
            mask_words(attended_blocks(last)),
        )
    }

    /// The strides as given.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for an index row shorter than [`QSA_PROJECTED`], a ring shorter than
    /// [`QSA_RING_VALUES`], an empty stride, or a negative or non-finite epsilon.
    pub(crate) fn new(
        projected_stride: usize,
        epsilon: f32,
        ring_stride: usize,
        score_stride: usize,
        mask_stride: usize,
    ) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        if projected_stride < QSA_PROJECTED || ring_stride < QSA_RING_VALUES {
            return Err(refused(
                k,
                format!(
                    "an index row of {projected_stride} or a ring of {ring_stride} values, under the {QSA_PROJECTED} and \
                     {QSA_RING_VALUES} the indexer reads"
                ),
            ));
        }
        if score_stride == 0 || mask_stride == 0 {
            return Err(refused(
                k,
                format!("{score_stride} scores or {mask_stride} mask words a row"),
            ));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(refused(k, format!("epsilon {epsilon}")));
        }
        Ok(Self {
            projected_stride: narrow(k, projected_stride, "an index row")?,
            epsilon,
            ring_stride: narrow(k, ring_stride, "a ring")?,
            score_stride: narrow(k, score_stride, "a score row")?,
            mask_stride: narrow(k, mask_stride, "a mask row")?,
        })
    }

    /// **The rows held to the strides**: every row's complete blocks within its score row and its attended blocks
    /// within its mask row.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] naming the first row past them.
    pub(crate) fn hold(&self, rows: &StreamRows) -> Result<(), MetalError> {
        let last = rows.positions().max().unwrap_or(0) as usize;
        if visible_blocks(last) > self.score_stride as usize
            || mask_words(attended_blocks(last)) > self.mask_stride as usize
        {
            return Err(refused(
                Self::KERNEL,
                format!(
                    "a row at position {last} sees {} blocks and attends {} mask words, past the {} scores and {} \
                     words a row",
                    visible_blocks(last),
                    mask_words(attended_blocks(last)),
                    self.score_stride,
                    self.mask_stride
                ),
            ));
        }
        Ok(())
    }

    pub(crate) const fn projected_stride(&self) -> usize {
        self.projected_stride as usize
    }

    pub(crate) const fn ring_stride(&self) -> usize {
        self.ring_stride as usize
    }

    pub(crate) const fn score_stride(&self) -> usize {
        self.score_stride as usize
    }

    pub(crate) const fn mask_stride(&self) -> usize {
        self.mask_stride as usize
    }

    /// `QsaPrepParams` (the rings written by the prep where [`StreamRows::rings_in_prep`]).
    pub(crate) fn prep_words(&self, rows: &StreamRows) -> Vec<u8> {
        words(&[
            rows.rows() as u32,
            self.projected_stride,
            self.epsilon.to_bits(),
            self.ring_stride,
            u32::from(rows.rings_in_prep()),
        ])
    }

    /// `QsaRingParams`.
    pub(crate) fn ring_words(&self, rows: &StreamRows) -> Vec<u8> {
        words(&[rows.rows() as u32, self.projected_stride, self.ring_stride])
    }

    /// `QsaScoreParams`.
    pub(crate) fn score_words(&self, rows: &StreamRows, group_rows: usize) -> Vec<u8> {
        words(&[rows.rows() as u32, self.score_stride, group_rows as u32])
    }

    /// `QsaSelectParams`.
    pub(crate) fn select_words(&self, rows: &StreamRows) -> Vec<u8> {
        words(&[rows.rows() as u32, self.score_stride, self.mask_stride])
    }

    /// **The rows a score threadgroup takes for `rows`**: [`QSA_SCORE_ROWS`] where that grid keeps at least
    /// [`QSA_TILED_GROUPS_LEAST`] threadgroups, else one. A choice by the pass's rows that moves no bit.
    pub(crate) fn score_rows(&self, rows: &StreamRows) -> usize {
        let tiled = self.score_groups(rows, QSA_SCORE_ROWS);
        if tiled[0] * tiled[1] >= QSA_TILED_GROUPS_LEAST {
            QSA_SCORE_ROWS
        } else {
            1
        }
    }

    /// The score grid: blocks of [`QSA_SCORE_THREADS`] up to the most a row sees, `group_rows` rows each.
    pub(crate) fn score_groups(&self, rows: &StreamRows, group_rows: usize) -> [usize; 3] {
        let last = rows.positions().max().unwrap_or(0) as usize;
        [
            visible_blocks(last).div_ceil(QSA_SCORE_THREADS).max(1),
            rows.rows().div_ceil(group_rows.max(1)),
            1,
        ]
    }
}

/// **The attention over a row's selected blocks**: its query heads, key heads and head width, and its mask words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct MaskedAttentionShape {
    query_heads: u32,
    kv_heads: u32,
    width: u32,
    mask_stride: u32,
    /// The output gate's values between two (row, head), zero where the pass writes its outputs ungated.
    gate_stride: u32,
    /// Every row walks every block it attends, its mask unread ([`Self::every_block`]).
    every_block: bool,
}

impl MaskedAttentionShape {
    const KERNEL: &'static str = "stream_masked_attention_f16";

    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a head wider than [`MASKED_MOST_WIDTH`] or empty, query heads that are not
    /// whole groups of the key heads, or no mask word.
    pub(crate) fn new(
        query_heads: usize,
        kv_heads: usize,
        width: usize,
        mask_stride: usize,
    ) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        if width == 0 || width > MASKED_MOST_WIDTH {
            return Err(refused(
                k,
                format!("a head of {width}, past the {MASKED_MOST_WIDTH} it holds"),
            ));
        }
        if kv_heads == 0 || query_heads == 0 || !query_heads.is_multiple_of(kv_heads) {
            return Err(refused(
                k,
                format!("{query_heads} query heads over {kv_heads} key heads"),
            ));
        }
        if mask_stride == 0 {
            return Err(refused(k, "no mask word a row".to_owned()));
        }
        Ok(Self {
            query_heads: narrow(k, query_heads, "query heads")?,
            kv_heads: narrow(k, kv_heads, "key heads")?,
            width: narrow(k, width, "a head")?,
            mask_stride: narrow(k, mask_stride, "a mask row")?,
            gate_stride: 0,
            every_block: false,
        })
    }

    /// **The same attention over every block each row attends**, its mask unread: what the selection's mask gives a
    /// row that selects nothing (`tenta_schedule::qsa::selects`: every block it sees), so a pass none of whose rows
    /// selects runs no selection. The same walk, bit for bit.
    #[must_use]
    pub(crate) const fn every_block(self) -> Self {
        Self {
            every_block: true,
            ..self
        }
    }

    /// **The same attention writing each output gated** as `sigmoid_gate_f32` gates it (the same bits): the gate of
    /// (row, head)'s column `c` at value `(row · query_heads + head) · gate_stride + c` of the gate binding.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a stride under a head's width.
    pub(crate) fn gated(self, gate_stride: usize) -> Result<Self, MetalError> {
        if gate_stride < self.width as usize {
            return Err(refused(
                Self::KERNEL,
                format!(
                    "a gate stride of {gate_stride}, under a head of {}",
                    self.width
                ),
            ));
        }
        Ok(Self {
            gate_stride: narrow(Self::KERNEL, gate_stride, "a gate stride")?,
            ..self
        })
    }

    /// Bytes the gate binding of `rows` rows holds at least: none where ungated.
    pub(crate) const fn gate_bytes(&self, rows: usize) -> usize {
        if self.gate_stride == 0 || rows == 0 {
            0
        } else {
            ((rows * self.query_heads as usize - 1) * self.gate_stride as usize
                + self.width as usize)
                * 4
        }
    }

    pub(crate) const fn query_heads(&self) -> usize {
        self.query_heads as usize
    }

    pub(crate) const fn mask_stride(&self) -> usize {
        self.mask_stride as usize
    }

    /// Values a row's queries and outputs take.
    pub(crate) const fn row_values(&self) -> usize {
        self.query_heads as usize * self.width as usize
    }

    /// **The most splits a (head, row) takes** (`masked_most_splits`): [`MASKED_SPLIT_THREADGROUPS`] over the query
    /// heads, clamped to 1..[`MASKED_MOST_SPLITS`]. A row's own count is the kernel's, of its attended blocks and the
    /// heads alone.
    pub(crate) const fn most_splits(&self) -> usize {
        let splits = MASKED_SPLIT_THREADGROUPS / self.query_heads as usize;
        if splits < 1 {
            1
        } else if splits > MASKED_MOST_SPLITS {
            MASKED_MOST_SPLITS
        } else {
            splits
        }
    }

    /// Bytes of `rows` rows' split parts: each (head, row, split) its maximum, its sum and its unscaled columns.
    pub(crate) const fn partial_bytes(&self, rows: usize) -> usize {
        rows * self.query_heads as usize * self.most_splits() * (self.width as usize + 2) * 4
    }

    /// Bytes of one pool block of the half key (or value) cache.
    pub(crate) const fn pool_block_bytes(&self) -> usize {
        METAL_BLOCK_POSITIONS as usize * self.kv_heads as usize * self.width as usize * 2
    }

    /// **The rows held to the mask**: every row's attended blocks within its mask row.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] naming the row's position.
    pub(crate) fn hold(&self, rows: &StreamRows) -> Result<(), MetalError> {
        let last = rows.positions().max().unwrap_or(0) as usize;
        if mask_words(attended_blocks(last)) > self.mask_stride as usize {
            return Err(refused(
                Self::KERNEL,
                format!(
                    "a row at position {last} attends {} mask words, past the {} a row",
                    mask_words(attended_blocks(last)),
                    self.mask_stride
                ),
            ));
        }
        Ok(())
    }

    /// Whether the heads are as wide as the kernels take ([`MASKED_MOST_WIDTH`]): `stream_masked_attention_w256_f16` runs them.
    pub(crate) const fn widest(&self) -> bool {
        self.width as usize == MASKED_MOST_WIDTH
    }

    /// `MaskedAttentionParams`: the scale is the oracle's `1 / sqrt(width)`.
    pub(crate) fn words(&self, rows: &StreamRows) -> Vec<u8> {
        let scale = 1.0_f32 / (self.width as f32).sqrt();
        words(&[
            rows.rows() as u32,
            self.query_heads,
            self.kv_heads,
            self.width,
            scale.to_bits(),
            self.mask_stride,
            self.gate_stride,
            u32::from(self.every_block),
        ])
    }
}

/// **The n-gram layer of a pass**: the stream's hidden width and branches, the key and value products' row strides,
/// the epsilon of its norms and its convolution (taps, dilation, the rows of history a seat keeps and a record's
/// values).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct NgramShape {
    hidden: u32,
    branches: u32,
    key_stride: u32,
    value_stride: u32,
    epsilon: f32,
    taps: u32,
    dilation: u32,
    history_rows: u32,
    history_stride: u32,
}

impl NgramShape {
    const KERNEL: &'static str = "stream_ngram";

    /// The layer of a stream of `branches` copies of `hidden`, a convolution of `taps` taps `dilation` apart, its
    /// products' outputs packed and a record's history of exactly its rows.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for an empty figure, a convolution that keeps no history, a negative or non-finite
    /// epsilon, or a figure past 32 bits.
    pub(crate) fn new(
        hidden: usize,
        branches: usize,
        taps: usize,
        dilation: usize,
        epsilon: f32,
    ) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        if hidden == 0 || branches == 0 || taps < 2 || dilation == 0 {
            return Err(refused(
                k,
                format!(
                    "hidden {hidden}, {branches} branches, {taps} taps {dilation} apart is no convolution over a stream"
                ),
            ));
        }
        if !epsilon.is_finite() || epsilon < 0.0 {
            return Err(refused(k, format!("epsilon {epsilon}")));
        }
        let width = hidden
            .checked_mul(branches)
            .ok_or_else(|| refused(k, "a stream row overflows".to_owned()))?;
        let history_rows = (taps - 1)
            .checked_mul(dilation)
            .ok_or_else(|| refused(k, "a history overflows".to_owned()))?;
        let history_stride = history_rows
            .checked_mul(width)
            .ok_or_else(|| refused(k, "a history overflows".to_owned()))?;
        Ok(Self {
            hidden: narrow(k, hidden, "hidden")?,
            branches: narrow(k, branches, "branches")?,
            key_stride: narrow(k, width, "a stream row")?,
            value_stride: narrow(k, hidden, "hidden")?,
            epsilon,
            taps: narrow(k, taps, "taps")?,
            dilation: narrow(k, dilation, "a dilation")?,
            history_rows: narrow(k, history_rows, "history rows")?,
            history_stride: narrow(k, history_stride, "a history")?,
        })
    }

    /// The same layer over products whose output rows are `key_stride` and `value_stride` values apart.
    ///
    /// # Errors
    ///
    /// [`MetalError::InvalidShape`] for a stride shorter than the row it holds.
    #[cfg(test)]
    pub(crate) fn with_strides(
        self,
        key_stride: usize,
        value_stride: usize,
    ) -> Result<Self, MetalError> {
        let k = Self::KERNEL;
        let (key, value) = (
            narrow(k, key_stride, "a key stride")?,
            narrow(k, value_stride, "a value stride")?,
        );
        if key < self.hidden * self.branches || value < self.hidden {
            return Err(refused(
                k,
                format!("strides {key} and {value} under their rows"),
            ));
        }
        Ok(Self {
            key_stride: key,
            value_stride: value,
            ..self
        })
    }

    /// The stream's values a row.
    pub(crate) const fn width(&self) -> usize {
        self.hidden as usize * self.branches as usize
    }

    pub(crate) const fn branches(&self) -> usize {
        self.branches as usize
    }

    pub(crate) const fn key_stride(&self) -> usize {
        self.key_stride as usize
    }

    pub(crate) const fn value_stride(&self) -> usize {
        self.value_stride as usize
    }

    pub(crate) const fn taps(&self) -> usize {
        self.taps as usize
    }

    /// Values of one record's history.
    pub(crate) const fn history_stride(&self) -> usize {
        self.history_stride as usize
    }

    /// `NgramGateParams`: the root is the oracle's `sqrt(hidden)` in `f32`.
    pub(crate) fn gate_words(&self) -> Vec<u8> {
        let root = (self.hidden as f32).sqrt();
        words(&[
            self.hidden,
            self.branches,
            self.key_stride,
            self.value_stride,
            self.epsilon.to_bits(),
            root.to_bits(),
        ])
    }

    /// `NgramConvParams` (the convolution's and the keep's).
    pub(crate) fn conv_words(&self, rows: &StreamRows) -> Vec<u8> {
        words(&[
            rows.rows() as u32,
            self.hidden * self.branches,
            self.taps,
            self.dilation,
            self.history_rows,
            self.history_stride,
        ])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(first_position: u32, rows: u32, record: u32, table: u32) -> StreamSeatRun {
        StreamSeatRun {
            first_position,
            rows,
            record,
            table,
        }
    }

    #[test]
    fn a_pass_reads_its_rows_back_and_refuses_a_torn_run() {
        let rows = StreamRows::new(&[run(5, 3, 1, 0), run(0, 2, 0, 64)]).expect("two seats");
        assert_eq!(rows.rows(), 5);
        assert_eq!(rows.records(), 2);
        assert_eq!(rows.positions().collect::<Vec<_>>(), [5, 6, 7, 0, 1]);
        let bytes = rows.bytes();
        assert_eq!(bytes.len(), 5 * STREAM_ROW_WORDS * 4);
        assert_eq!(StreamRows::read(&bytes, 5).expect("read back"), rows);
        // row 1 of the first run moved to another position
        let mut torn = bytes.clone();
        torn[STREAM_ROW_WORDS * 4] = 9;
        assert!(StreamRows::read(&torn, 5).is_err());
        // a run past the buffer's rows
        assert!(StreamRows::read(&bytes, 4).is_err());
        assert!(StreamRows::read(&bytes[..8], 5).is_err());
        for refused in [
            StreamRows::new(&[]),
            StreamRows::new(&[run(0, 0, 0, 0)]),
            StreamRows::new(&[run(u32::MAX, 2, 0, 0)]),
            StreamRows::new(&[run(0, 2, 3, 0), run(9, 1, 3, 8)]),
        ] {
            assert!(matches!(refused, Err(MetalError::InvalidShape { .. })));
        }
    }

    #[test]
    fn a_table_is_held_to_the_runs_reach_and_the_pool() {
        // positions 14 to 17 reach the second entry of the table
        let rows = StreamRows::new(&[run(14, 4, 0, 1)]).expect("a run");
        let table = words(&[9, 3, 4]);
        assert!(rows.hold_table("t", &table, 5).is_ok());
        assert!(rows.hold_table("t", &table, 4).is_err());
        assert!(rows.hold_table("t", &table[..8], 5).is_err());
    }

    #[test]
    fn the_angles_are_the_shared_rotarys_at_the_row_and_its_block() {
        let rows = StreamRows::new(&[run(6, 3, 0, 0)]).expect("a run");
        let turns = qsa_turns(&rows, 1.0e7);
        assert_eq!(turns.len(), 3 * QSA_TURNS);
        let frequencies = half_frequencies(64, 1.0e7);
        let mut at = vec![0.0_f32; 64];
        for (row, position) in [6_usize, 7, 8].into_iter().enumerate() {
            rotary_angles(&frequencies, position, &mut at);
            assert_eq!(&turns[row * QSA_TURNS..row * QSA_TURNS + 64], &at[..]);
            rotary_angles(&frequencies, position / 4 * 4, &mut at);
            assert_eq!(&turns[row * QSA_TURNS + 64..(row + 1) * QSA_TURNS], &at[..]);
        }
    }

    #[test]
    fn the_indexer_strides_hold_the_rows_they_were_made_for() {
        let rows = StreamRows::new(&[run(2_098, 3, 0, 0)]).expect("a run");
        let shape = QsaShape::for_rows(&rows, QSA_PROJECTED, 1e-6).expect("strides");
        assert_eq!(shape.score_stride(), visible_blocks(2_100));
        assert_eq!(shape.mask_stride(), mask_words(attended_blocks(2_100)));
        assert!(shape.hold(&rows).is_ok());
        let longer = StreamRows::new(&[run(4_000, 1, 0, 0)]).expect("a run");
        assert!(shape.hold(&longer).is_err());
        assert_eq!(shape.score_groups(&rows, QSA_SCORE_ROWS), [3, 1, 1]);
        assert_eq!(shape.score_groups(&rows, 1), [3, 3, 1]);
        assert_eq!(shape.score_rows(&rows), 1);
        assert_eq!(shape.prep_words(&rows).len(), 20);
        assert_eq!(shape.select_words(&rows).len(), 12);
        for refused in [
            QsaShape::new(QSA_PROJECTED - 1, 1e-6, QSA_RING_VALUES, 1, 1),
            QsaShape::new(QSA_PROJECTED, 1e-6, QSA_RING_VALUES - 1, 1, 1),
            QsaShape::new(QSA_PROJECTED, 1e-6, QSA_RING_VALUES, 0, 1),
            QsaShape::new(QSA_PROJECTED, f32::NAN, QSA_RING_VALUES, 1, 1),
        ] {
            assert!(matches!(refused, Err(MetalError::InvalidShape { .. })));
        }
    }

    #[test]
    fn the_attention_and_the_ngram_layer_are_held_to_their_kernels() {
        let attention = MaskedAttentionShape::new(16, 2, 256, 3).expect("Qwen4-35B-A3B's heads");
        assert_eq!(attention.row_values(), 4096);
        assert_eq!(attention.pool_block_bytes(), 16 * 2 * 256 * 2);
        let rows = StreamRows::new(&[run(95, 1, 0, 0)]).expect("a run");
        assert!(attention.hold(&rows).is_ok());
        let past = StreamRows::new(&[run(384, 1, 0, 0)]).expect("a run");
        assert!(attention.hold(&past).is_err());
        assert_eq!(attention.words(&rows).len(), 32);
        for refused in [
            MaskedAttentionShape::new(16, 2, 512, 3),
            MaskedAttentionShape::new(15, 2, 256, 3),
            MaskedAttentionShape::new(16, 2, 256, 0),
        ] {
            assert!(matches!(refused, Err(MetalError::InvalidShape { .. })));
        }
        let ngram = NgramShape::new(2048, 4, 4, 3, 1e-6).expect("Qwen4-35B-A3B's layer");
        assert_eq!(ngram.width(), 8192);
        assert_eq!(ngram.history_stride(), 9 * 8192);
        assert_eq!(ngram.gate_words().len(), 24);
        assert_eq!(ngram.conv_words(&rows).len(), 24);
        assert!(ngram.with_strides(8191, 2048).is_err());
        assert_eq!(
            ngram
                .with_strides(8192, 2304)
                .expect("padded")
                .value_stride(),
            2304
        );
        assert!(NgramShape::new(2048, 4, 1, 3, 1e-6).is_err());
        assert!(NgramShape::new(0, 4, 4, 3, 1e-6).is_err());
    }
}
