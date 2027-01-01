// =============================================================================
// File: price.rs
// Description: The tensors of a NemoChonk target by name, and the bytes a seat of it holds on every card and on the host.
// Example: let quote = NemochonkQuote::of(manifest, &allowance, &seat)?; let cards = quote.cards()?;
// =============================================================================

//! The price is read from the manifest alone, before any buffer exists. The load allocates each buffer from the
//! same field, and refuses a buffer that is larger than its price. What a card's runner holds since it was opened
//! (its queue, its code and its argument blocks) belongs to the caller, and so do the file and the upload's chunks.

use super::decode::StepProducts;
use super::lead::unit_bytes;
use super::matrix::{CodeWidth, lane_table};
use super::plan::{
    DECAYS, DELTA_WORDS, HEAD_BANDS, HEAD_UNIT, INPUT_BYTES, LANDED_WORDS, MIXED_WORDS, NANO_TAPS,
    ProductPair, QUAD_BYTES, RECURRENT_MATRICES, RESULT_WORDS, TILE_LIMIT, TILE_RECORD,
    TileStorage, head_runs,
};
use super::round::{PLAN_BYTES, round_bytes, unsure_bytes, waiting_behind};
use super::script::LedPlaces;
use super::seats::{CacheBlock, RecordShape, STANDING_RECORDS, SeatRoomShape};
use super::single::{self, SingleProduct};
use super::sparse::{
    INDEX_WORDS, NANO_CHOSEN_POSITIONS, NANO_INDEX_COLUMNS, NANO_INDEX_HEADS, SCORED_POSITIONS,
};
use super::{
    BLOCK_ROWS, GATES, LATENT_WORDS, NANO, PAIR_CARDS, PAIR_WORDS, QUERY_WORDS, STREAM_WORDS,
    WINDOW, expert_shares, malformed, other, refused,
};
use crate::kernels::qwen::allocation_bytes;
use crate::memory::{PAGE_BYTES, mapping_overhead_bytes};
use std::collections::BTreeMap;
use std::io;
use std::ops::Range;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_execution_artifact::{
    ExecutionManifest, NEMOCHONK_EXPERTS, NEMOCHONK_RELEASE_SOURCE, NanoRowGeometry,
    nemochonk_branches,
};
use tenta_tensor_parallel::TensorParallelResult;
use tenta_tensor_parallel::nemochonk::{
    ExpertShares, NanoGdpLayout, NanoRankLayout, seat_state, sparse_backing,
};

/// Where one tensor lies in the manifest, and its stored rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PlacedTensor {
    pub(super) span: u32,
    pub(super) offset: u64,
    pub(super) geometry: NanoRowGeometry,
}

impl PlacedTensor {
    /// Whether its elements are BF16.
    fn is_half(&self) -> bool {
        self.geometry.ggml_type == 30
    }
}

/// The tensors of the target by name.
#[derive(Clone, Debug, Default)]
pub(super) struct Directory {
    tensors: BTreeMap<String, PlacedTensor>,
    /// Whether they are those of the original release, and not of a GGUF file in the same types.
    original: bool,
}

impl Directory {
    pub(super) fn of(manifest: &ExecutionManifest) -> io::Result<Self> {
        let mut table = BTreeMap::new();
        for tensor in &manifest.tensors {
            let stored = PlacedTensor {
                span: tensor.span,
                offset: tensor.offset,
                geometry: tensor.nano_row_geometry().map_err(malformed)?,
            };
            table.insert(tensor.name.clone(), stored);
        }
        let mut origins = manifest.tensors.iter().map(|tensor| &tensor.provenance);
        Ok(Self {
            original: !table.is_empty() && origins.all(|from| from == NEMOCHONK_RELEASE_SOURCE),
            tensors: table,
        })
    }
    #[cfg(test)]
    pub(super) fn made(tensors: impl IntoIterator<Item = (String, PlacedTensor)>) -> Self {
        Self {
            tensors: tensors.into_iter().collect(),
            original: false,
        }
    }
    /// The same tensors, out of the original release.
    #[cfg(test)]
    pub(super) fn released(self) -> Self {
        Self {
            original: true,
            ..self
        }
    }
    pub(super) fn get(&self, name: &str) -> io::Result<&PlacedTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| refused(&format!("the file has no {name}")))
    }
    /// A tensor of an exact shape, which a kernel or the host reads by it.
    pub(super) fn shaped(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> io::Result<&PlacedTensor> {
        let stored = self.get(name)?;
        let shape = (stored.geometry.rows, stored.geometry.columns);
        if shape != (rows as u64, columns as u64) {
            return Err(refused(&format!(
                "{name} has {} rows of {}, not {rows} of {columns}",
                shape.0, shape.1
            )));
        }
        Ok(stored)
    }
    /// A matrix of an exact shape in a type the lone-row programs read. Another type is refused by name.
    pub(super) fn matrix(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> io::Result<(&PlacedTensor, TileStorage)> {
        let stored = self.shaped(name, rows, columns)?;
        let code = stored.geometry.ggml_type;
        let storage = TileStorage::of(code).ok_or_else(|| {
            refused(&format!(
                "{name} is stored in GGUF type {code}, which no matrix product of this backend reads"
            ))
        })?;
        Ok((stored, storage))
    }
    /// Whether the integer matrix unit has a product for every matrix of a prompt block but five that stay with the
    /// tiles: the last row's readout, the router, the weights of the index's heads, and the strengths and decays of a
    /// recurrent layer, which are too few. The keys of the index stay there too where a file keeps them in 16 bits.
    pub(super) fn takes_units(&self) -> io::Result<bool> {
        let plain = |storage: TileStorage| storage.tiled() && !storage.indexed();
        let mut all = true;
        for (name, rows, columns) in matrices()? {
            let (_, storage) = self.matrix(&name, rows, columns)?;
            let router = name.ends_with(".ffn_gate_inp.weight");
            all &= if name == READOUT.0 {
                true
            } else if router {
                storage.tiled()
            } else if name.ends_with(".ssm_beta.weight") {
                let decays = name.replace("ssm_beta", "ssm_alpha");
                let decays = self.matrix(&decays, DECAYS, STREAM_WORDS);
                // A type with a lane table would need it on the card for these rows alone.
                plain(storage) && decays.is_ok_and(|(_, storage)| plain(storage))
            } else if name.ends_with(".indexer.proj.weight") {
                plain(storage)
            } else {
                let kept =
                    name.ends_with(".indexer.attn_k.weight") && matches!(storage.code, 0 | 30);
                // an up projection leaves the activations of its sums
                kept || CodeWidth::Int8
                    .programs(storage.code)
                    .is_some_and(|(_, up)| up.is_some() || !name.contains(".ffn_up"))
            };
        }
        Ok(all)
    }
    /// How a pair's steps over several rows multiply by the matrices of this file, or none where it has no such steps. A
    /// matrix in BF16 stays in FP32. The experts have to have a program over codes, and both matrices of a pair the same
    /// kind of product.
    pub(super) fn steps(&self) -> io::Result<Option<StepProducts>> {
        if self.takes_units()? {
            return Ok(Some(StepProducts::Codes));
        }
        let half = |name: &str| Ok::<_, io::Error>(self.get(name)?.is_half());
        for (name, ..) in matrices()? {
            if !half(&name)? {
                continue;
            }
            let other = match name.contains(".ffn_up") {
                true => name.replace(".ffn_up", ".ffn_down"),
                false => name.replace(".ffn_down", ".ffn_up"),
            };
            if name.ends_with("_exps.weight") || !half(&other)? {
                return Ok(None);
            }
        }
        // The other matrices have to be what the matrix units take, as they would be beside `Q8_0` in the place of BF16.
        let mut others = self.clone();
        for stored in others.tensors.values_mut() {
            if stored.is_half() {
                stored.geometry.ggml_type = 8;
            }
        }
        Ok(others.takes_units()?.then_some(StepProducts::Mixed))
    }
    /// Whether the cards share a product of a step over codes, each with some columns of a matrix ([`StepProducts`]).
    fn parts(&self) -> io::Result<bool> {
        let mut any = false;
        for (name, ..) in matrices()? {
            let shared = [
                ".ffn_up.weight",
                ".ffn_up_shexp.weight",
                ".attn_output.weight",
            ];
            let shared = shared.iter().any(|key| name.ends_with(key));
            any |= shared && !self.get(&name)?.is_half();
        }
        Ok(any)
    }
    /// Whether a prompt can run on activations of one BF16 term: over the original release alone, whose experts are in MXFP4,
    /// with a program for every matrix that reads them. The other matrices keep their tiles.
    pub(super) fn takes_single(&self) -> io::Result<bool> {
        let mut all = self.original && self.tiled()?;
        for (name, rows, columns) in matrices()? {
            let code = self.matrix(&name, rows, columns)?.1.code;
            all &= match single::product_of(&name)? {
                SingleProduct::Exact => true,
                SingleProduct::Grouped => single::takes_grouped(code, rows, columns),
                SingleProduct::Expert => {
                    single::takes_expert(code, rows / NEMOCHONK_EXPERTS, columns)
                }
            };
        }
        Ok(all)
    }
    /// Whether every matrix but the readout has a tile program, so that a prompt can run in blocks the host leads.
    pub(super) fn tiled(&self) -> io::Result<bool> {
        let mut all = true;
        for (name, rows, columns) in matrices()? {
            all &= name == READOUT.0 || self.matrix(&name, rows, columns)?.1.tiled();
        }
        Ok(all)
    }
    /// Refuses, by name, a tensor the host reads in a type it does not decode.
    pub(super) fn readable(&self) -> io::Result<()> {
        let (name, rows, columns) = TOKEN_ROWS;
        let embedding = self.shaped(name, rows, columns)?;
        super::target::decoder(name, embedding)?;
        for (name, stored) in self.vectors() {
            super::target::decoder(name, stored)?;
        }
        let recurrent =
            |&layer: &usize| nemochonk_branches(layer).is_some_and(|(sparse, _)| !sparse);
        for layer in (0..NANO.layers).filter(recurrent) {
            let name = named(layer, "ssm_alpha.weight");
            super::target::decoder(&name, self.shaped(&name, DECAYS, STREAM_WORDS)?)?;
        }
        Ok(())
    }
    /// The residual and gain vectors the host keeps in binary32.
    pub(super) fn vectors(&self) -> impl Iterator<Item = (&str, &PlacedTensor)> {
        self.tensors.iter().filter_map(|(name, stored)| {
            let mixes =
                name.ends_with(".hc_attn_mix.weight") || name.ends_with(".hc_ffn_mix.weight");
            (stored.geometry.rows == 1 || mixes).then_some((name.as_str(), stored))
        })
    }
}

/// The full name of a layer's tensor.
pub(super) fn named(layer: usize, key: &str) -> String {
    format!("blk.{layer}.{key}")
}

/// A matrix of a layer: its key, its rows and its columns.
pub(super) type MatrixShape = (&'static str, usize, usize);

/// The matrices of a sparse attention: the products over the residual row, the output, the index's query over the normed
/// row, and the weights of the index's heads.
pub(super) const SPARSE_MATRICES: [MatrixShape; 7] = [
    ("attn_q", QUERY_WORDS, STREAM_WORDS),
    ("attn_k", 256, STREAM_WORDS),
    ("attn_v", 256, STREAM_WORDS),
    ("indexer.attn_k", NANO_INDEX_COLUMNS, STREAM_WORDS),
    ("attn_output", STREAM_WORDS, QUERY_WORDS),
    ("indexer.attn_q_b", INDEX_WORDS, STREAM_WORDS),
    ("indexer.proj", NANO_INDEX_HEADS, STREAM_WORDS),
];

/// The positions a layer's index has room for. A launch of the scores reads whole runs of them.
pub(super) const fn index_room(positions: usize) -> usize {
    positions.next_multiple_of(SCORED_POSITIONS)
}
pub(super) const DENSE_PAIR: [MatrixShape; 2] = [
    ("ffn_up", NANO.feed_forward, STREAM_WORDS),
    ("ffn_down", STREAM_WORDS, NANO.feed_forward),
];
const _: () = assert!(NANO.feed_forward <= (GATES + 1) * PAIR_WORDS);
/// The router, the way into the experts' width, and the way back.
pub(super) const ROUTED_MATRICES: [MatrixShape; 3] = [
    ("ffn_gate_inp", NEMOCHONK_EXPERTS, STREAM_WORDS),
    ("ffn_latent_down", LATENT_WORDS, STREAM_WORDS),
    ("ffn_latent_up", STREAM_WORDS, LATENT_WORDS),
];
pub(super) const SHARED_PAIR: [MatrixShape; 2] = [
    ("ffn_up_shexp", PAIR_WORDS, STREAM_WORDS),
    ("ffn_down_shexp", STREAM_WORDS, PAIR_WORDS),
];
/// Whole banks of 512 experts.
pub(super) const EXPERT_BANKS: [MatrixShape; 2] = [
    ("ffn_up_exps", NEMOCHONK_EXPERTS * PAIR_WORDS, LATENT_WORDS),
    (
        "ffn_down_exps",
        NEMOCHONK_EXPERTS * LATENT_WORDS,
        PAIR_WORDS,
    ),
];

/// Every matrix a block reads, with its full name.
pub(super) fn matrices() -> io::Result<Vec<(String, usize, usize)>> {
    let (name, rows, columns) = READOUT;
    let mut all = vec![(name.to_owned(), rows, columns)];
    for layer in 0..NANO.layers {
        let (sparse, forward) =
            nemochonk_branches(layer).ok_or_else(|| refused("a layer of no kind"))?;
        let attention: &[MatrixShape] = if sparse {
            &SPARSE_MATRICES
        } else {
            &RECURRENT_MATRICES
        };
        let forward: [&[MatrixShape]; 3] = match forward {
            0 => [&[], &[], &[]],
            1 => [&DENSE_PAIR, &[], &[]],
            _ => [&ROUTED_MATRICES, &SHARED_PAIR, &EXPERT_BANKS],
        };
        for &(key, rows, columns) in attention.iter().chain(forward.into_iter().flatten()) {
            all.push((named(layer, &format!("{key}.weight")), rows, columns));
        }
    }
    Ok(all)
}

/// The taps of a recurrent layer's convolution, a row a channel, and the gain of its norm.
pub(super) const TAPS: MatrixShape = ("ssm_conv1d", MIXED_WORDS, NANO_TAPS);
pub(super) const GAIN: MatrixShape = ("ssm_norm", 1, DELTA_WORDS);

/// The projection of a recurrent layer's decays, and the product behind its heads.
pub(super) const DECAY: MatrixShape = ("ssm_alpha", DECAYS, STREAM_WORDS);
pub(super) const OUTPUT: MatrixShape = RECURRENT_MATRICES[5];

/// Whole stored rows of a tensor of the first card that a card keeps a copy of.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Piece {
    pub(super) name: String,
    /// The rows and the columns of the whole tensor.
    pub(super) shape: (usize, usize),
    pub(super) rows: Range<usize>,
}

/// The copies of the card `rank`, which steps `heads` of every recurrent layer, in the order they lie there. The
/// first card has none: it reads its arena. Another card has the shared pairs, and of the first card's what its heads read:
/// their strengths and gain. The rows of q, k, v, the gate and the taps that belong to its heads lie in its own arena, and
/// nowhere else. Where it takes its part of the first card's products (`rows`), it has every matrix of the layers but the
/// other card's experts and heads.
pub(super) fn pieces(rank: usize, heads: &Range<usize>, rows: bool) -> io::Result<Vec<Piece>> {
    let whole = |(_, rows, _): MatrixShape| std::iter::once(0..rows).collect::<Vec<_>>();
    let mut all = Vec::new();
    for layer in 0..NANO.layers {
        let (sparse, forward) =
            nemochonk_branches(layer).ok_or_else(|| refused("a layer of no kind"))?;
        let mut keep = |(key, rows, columns): MatrixShape, runs: Vec<Range<usize>>| {
            all.extend(runs.into_iter().map(|run| Piece {
                name: named(layer, &format!("{key}.weight")),
                shape: (rows, columns),
                rows: run,
            }));
        };
        if rank > 0 && forward == 2 {
            for shape in SHARED_PAIR {
                keep(shape, whole(shape));
            }
        }
        if rank > 0 && rows {
            let forward: &[MatrixShape] = match forward {
                0 => &[],
                1 => &DENSE_PAIR,
                _ => &ROUTED_MATRICES,
            };
            let attention: &[MatrixShape] = if sparse {
                &SPARSE_MATRICES
            } else {
                &[DECAY, OUTPUT]
            };
            for &shape in forward.iter().chain(attention) {
                keep(shape, whole(shape));
            }
        }
        if sparse || heads.is_empty() {
            continue;
        }
        if rank > 0 {
            let (strengths, (bands, width)) = (RECURRENT_MATRICES[3], HEAD_BANDS[3]);
            keep(strengths, head_runs(bands, width, heads));
            if rows {
                // The strengths of the other card's heads.
                keep(strengths, head_runs(bands, width, &(0..heads.start)));
            }
            keep(GAIN, whole(GAIN));
        }
    }
    Ok(all)
}

/// The seats of a target, and the precision their cache was asked for and answered with.
pub(crate) struct NemochonkSeats<'a> {
    pub(crate) count: usize,
    /// How many of them have to find room for their whole window. The others take what the cards have left.
    pub(crate) whole: usize,
    /// The window of each.
    pub(crate) positions: usize,
    /// Whether the prompt is asked for activations of eight bits on the integer matrix unit.
    pub(crate) units: bool,
    /// Whether the steps are to read codes there too.
    pub(crate) coded: bool,
    /// Whether steps that read codes are to have room for rows that may be taken back, which a verify needs.
    pub(crate) tries: bool,
    /// Whether the prompt is asked for activations of one BF16 term.
    pub(crate) single: bool,
    pub(crate) requested: &'a [PrecisionRoleRepr],
    pub(crate) effective: &'a [PrecisionRoleRepr],
}

/// The bytes a load may still take: on each card, and of host memory.
pub(crate) struct NemochonkAllowance {
    pub(crate) cards: Vec<u64>,
    /// The most of them that may be weights, where the operator named one.
    pub(crate) weights: Option<u64>,
    pub(crate) host: u64,
}

/// What a load takes of one card, by what it is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NemochonkHolding {
    /// The rank's weights, its copies of the first card's, and the lane tables they are read through.
    pub(crate) weights: u64,
    /// What the seats take that are priced whole: the records, with those that stand beside them, the blocks, and the lists
    /// of all seats.
    pub(crate) seats: [u64; 3],
    /// What every block and every step writes over again.
    pub(crate) working: u64,
    /// A bound on the page tables of all three.
    pub(crate) tables: u64,
}

/// The buffers of a card that every block and every step writes over again, as the allocator maps them. Together they
/// are [`NemochonkHolding::working`]. A part of zero has no buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NemochonkWorking {
    /// The rows a card is sent, and the results it answers.
    pub(crate) exchange: [u64; 2],
    /// The records that name a launch's tiles.
    pub(crate) table: u64,
    /// What blocks and steps share, each over what the other left there, and then what a block on the matrix units and what
    /// a step have for themselves. Among a step's lie the tables of both.
    pub(crate) scratch: [u64; 3],
}

impl NemochonkHolding {
    /// All of it.
    pub(crate) fn total(&self) -> io::Result<u64> {
        [self.weights, self.working, self.tables]
            .into_iter()
            .chain(self.seats)
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(|| refused("a card's bytes overflow"))
    }
}

/// The bytes of one card's buffers. A part of zero bytes has no buffer.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(super) struct CardPrice {
    /// The heads of the recurrent layers the card steps, which size its copies and its recurrence.
    pub(super) heads: Range<usize>,
    /// The rows of the readout among the card's weights: half of them each on a pair, or all of them on the first card where
    /// the second one has no room for its half.
    pub(super) readout: Range<usize>,
    /// The rank's weights, and the quad a flat copy may read past them.
    pub(super) arena: u64,
    /// The [`Self::pieces`] of the first card's tensors.
    pub(super) copies: u64,
    /// Whether they are all that a row reads: a block on the matrix units has some of its rows on the second card, and a step
    /// that reads codes has some of the columns of each product there.
    pub(super) rows: bool,
    /// The tables of each indexed type.
    pub(super) maps: BTreeMap<u32, u64>,
    pub(super) input: u64,
    pub(super) staged: u64,
    pub(super) table: u64,
    /// What holds nothing between two layers of a block or between two steps, in one buffer: the most any of them takes.
    pub(super) scratch: u64,
    /// What the seats keep on the card.
    pub(super) seats: SeatPrice,
    /// What a prompt block on the matrix units keeps beside that until its end, or zero.
    pub(super) units: u64,
    /// What the steps keep.
    pub(super) step: u64,
    /// Whether its scratch has room for the rows of a verify.
    pub(super) tries: bool,
}

/// The bytes of a card's part of what the seats keep: how many pieces of so many bytes those take that are priced whole.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct SeatPrice {
    /// The record of the recurrent layers.
    pub(super) records: [u64; 2],
    /// The blocks of the sparse layers' cache, in extents.
    pub(super) extents: [u64; 2],
    /// The lists of the blocks of all seats, in one buffer.
    pub(super) lists: u64,
}

/// What the allocator maps for a buffer of `bytes`.
pub(crate) fn mapped_bytes(bytes: u64) -> io::Result<u64> {
    if bytes == 0 {
        return Ok(0);
    }
    allocation_bytes(bytes)
        .checked_next_multiple_of(PAGE_BYTES)
        .ok_or_else(|| refused("a buffer past the address space"))
}

/// The seats a card's budget has room for before the head takes memory from it.
const DRAFTING_CROWD: usize = 16;

/// The least budget of a card that the head is worth its memory beside: the records of [`DRAFTING_CROWD`] seats and those that
/// always stand, and the blocks and the head's rows of one request of `positions` positions. The rows of a verify wait in memory of
/// the load.
pub(crate) fn drafting_budget(positions: usize) -> io::Result<u64> {
    let records = NanoGdpLayout::for_ranks(PAIR_CARDS).map_err(other)?;
    let extents = SeatRoomShape::whole(1, positions).extents() as u64;
    let mut most = 0;
    for (rank, record) in records.iter().enumerate() {
        let extent = SeatRoomShape::extent_bytes(CacheBlock::of(rank, PAIR_CARDS));
        let head = if rank + 1 == PAIR_CARDS {
            let pieces = SeatRoomShape::head_pieces(extents as usize) as u64;
            pieces * mapped_bytes(SeatRoomShape::HEAD_PIECE_BYTES)?
        } else {
            0
        };
        let records = (DRAFTING_CROWD + STANDING_RECORDS) as u64;
        let records = records * mapped_bytes(RecordShape::of(record).bytes as u64)?;
        most = most.max(records + extents * mapped_bytes(extent)? + head);
    }
    Ok(most)
}

/// The token embeddings, which lie in host memory.
pub(super) const TOKEN_ROWS: MatrixShape = ("token_embd.weight", NANO.vocabulary, STREAM_WORDS);

/// The matrix behind the last hidden row.
pub(super) const READOUT: MatrixShape = ("output.weight", NANO.vocabulary, STREAM_WORDS);

impl CardPrice {
    /// The [`pieces`] of the card `rank`.
    pub(super) fn pieces(&self, rank: usize) -> io::Result<Vec<Piece>> {
        pieces(rank, &self.heads, self.rows)
    }
    /// The card's buffers that hold nothing between two blocks.
    pub(super) fn working(&self) -> io::Result<NemochonkWorking> {
        Ok(NemochonkWorking {
            exchange: [mapped_bytes(self.input)?, mapped_bytes(self.staged)?],
            table: mapped_bytes(self.table)?,
            scratch: [
                mapped_bytes(self.scratch)?,
                mapped_bytes(self.units)?,
                mapped_bytes(self.step)?,
            ],
        })
    }
    /// The card's bytes by what they are for, as the allocator maps them.
    pub(super) fn holding(&self) -> io::Result<NemochonkHolding> {
        let pieces = |[count, bytes]: [u64; 2]| {
            let whole = mapped_bytes(bytes)?.checked_mul(count);
            whole.ok_or_else(|| refused("a card's bytes overflow"))
        };
        let mapped = |parts: &[u64]| {
            parts.iter().try_fold(0u64, |sum, &bytes| {
                sum.checked_add(mapped_bytes(bytes)?)
                    .ok_or_else(|| refused("a card's bytes overflow"))
            })
        };
        let maps = self.maps.values().copied().collect::<Vec<_>>();
        let NemochonkWorking {
            exchange: [input, staged],
            table,
            scratch: [scratch, units, step],
        } = self.working()?;
        let held = NemochonkHolding {
            weights: mapped(&[self.arena, self.copies])?
                .checked_add(mapped(&maps)?)
                .ok_or_else(|| refused("a card's bytes overflow"))?,
            seats: [
                pieces(self.seats.records)?,
                pieces(self.seats.extents)?,
                mapped_bytes(self.seats.lists)?,
            ],
            working: mapped(&[input, staged, table, scratch, units, step])?,
            tables: 0,
        };
        Ok(NemochonkHolding {
            tables: mapping_overhead_bytes(held.total()?),
            ..held
        })
    }
    /// The card's bytes with the bound on its page tables, or the part that has no size.
    #[cfg(test)]
    pub(super) fn total(&self) -> io::Result<u64> {
        self.holding()?.total()
    }
}

/// A bound on the words of host memory a target keeps for each row of its largest block: the three streams, the two
/// rows read from them, the embedding as stored and as decoded, a routed layer's shared row, and at most 20,000 words
/// of the rest. That is 8,960 words of latents, queries and heads, which stay between layers, a position's cache row, what
/// the index is asked with and the list it answers, and the lists that name a routed launch's products.
const HOST_ROW_WORDS: usize = 8 * STREAM_WORDS + 20_000;

/// A bound on the host memory of the scripts of a block on the matrix units.
const UNIT_SCRIPT_BYTES: u64 = 4 << 20;

/// The bytes of a target.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Price {
    /// The window of a seat.
    positions: usize,
    pub(super) cards: Vec<CardPrice>,
    /// How the steps multiply.
    products: StepProducts,
    /// The results of each card in host memory.
    pub(super) results: u64,
    /// The token embeddings, the results of all cards, the vectors, the decays, the experts' addresses, a bound on a block's rows, one on the
    /// packets of the steps, their signals and the rows they answer.
    pub(super) host: u64,
    /// The part of them that the token embeddings are.
    pub(super) tokens: u64,
    pub(super) workers: u64,
}

impl Price {
    /// Whether the prompt runs on the matrix units.
    pub(super) fn units(&self) -> bool {
        self.cards.iter().any(|card| card.units > 0)
    }

    /// Whether the steps read codes, for several seats at once.
    pub(super) fn coded(&self) -> bool {
        self.products.coded()
    }

    /// How the steps multiply.
    pub(super) fn products(&self) -> StepProducts {
        self.products
    }

    /// Whether the second card has a copy of every matrix that a row reads.
    pub(super) fn copied(&self) -> bool {
        self.cards.iter().any(|card| card.rows)
    }

    /// Whether rows that may be taken back have room.
    pub(super) fn tries(&self) -> bool {
        self.cards.iter().any(|card| card.tries)
    }

    /// The heads of both cards of a pair whose blocks and steps run on the matrix units.
    fn paired(&self) -> io::Result<[Range<usize>; PAIR_CARDS]> {
        let heads = self.cards.iter().map(|card| card.heads.clone());
        let heads = <[_; PAIR_CARDS]>::try_from(heads.collect::<Vec<_>>());
        let both = heads
            .ok()
            .filter(|heads| heads.iter().all(|heads| !heads.is_empty()));
        both.ok_or_else(|| refused("the matrix units off a pair of cards that both step heads"))
    }

    /// The price with the planes of the blocks on the matrix units, and the copies the second card multiplies its rows by.
    pub(super) fn with_units(mut self, directory: &Directory) -> io::Result<Self> {
        let heads = self.paired()?;
        let (cards, host) = unit_bytes(heads.each_ref(), self.positions);
        for (card, units) in self.cards.iter_mut().zip(cards) {
            card.units = units.kept;
            card.scratch = card.scratch.max(units.scratch);
        }
        self.host += host + UNIT_SCRIPT_BYTES;
        self.with_rows(directory)
    }

    /// The price with a copy of every matrix that a row reads on the second card.
    fn with_rows(mut self, directory: &Directory) -> io::Result<Self> {
        for (rank, card) in self.cards.iter_mut().enumerate() {
            card.rows = true;
            card.copies = copied(directory, &card.pieces(rank)?)?;
        }
        Ok(self)
    }

    /// The price with steps of other products than a lone exact row's.
    fn with_steps(mut self, products: StepProducts) -> io::Result<Self> {
        let heads = self.paired()?;
        let (_, exact) = round_bytes(&heads, self.positions, StepProducts::Exact)?;
        let (steps, host) = round_bytes(&heads, self.positions, products)?;
        for (card, step) in self.cards.iter_mut().zip(steps) {
            card.step = step.kept;
            card.scratch = card.scratch.max(step.scratch);
        }
        self.host += host - exact;
        self.products = products;
        Ok(self)
    }

    /// The price with exact steps of a row for each of `seats`, [`super::decode::EXACT_ROWS`] at the most. One seat costs what
    /// [`Self::of`] says. The planes hold that many rows and no more, and the sheet of tiles rounds them up to whole tiles.
    pub(super) fn with_seats(self, seats: usize) -> io::Result<Self> {
        self.with_steps(StepProducts::exact(seats))
    }

    /// The price with steps that read codes, for several seats at once.
    pub(super) fn with_codes(mut self, directory: &Directory) -> io::Result<Self> {
        let products = directory.steps()?;
        let products = products.ok_or_else(|| refused("steps over codes for another file"))?;
        self = self.with_steps(products)?;
        // Products in FP32 are whole, and the second card has those of its heads and the shared pairs without more copies.
        if products == StepProducts::Codes || directory.parts()? {
            self = self.with_rows(directory)?;
        }
        Ok(self)
    }

    /// The price with room for the rows of a verify, behind [`Self::with_codes`].
    pub(super) fn with_tries(mut self) -> io::Result<Self> {
        let heads = self.paired()?;
        let fronts = waiting_behind(&heads, self.positions, self.products)?;
        let rooms = fronts.into_iter().zip(unsure_bytes(&heads)?);
        for (card, (front, waiting)) in self.cards.iter_mut().zip(rooms) {
            card.scratch = card.scratch.max(front + waiting);
            card.tries = true;
        }
        Ok(self)
    }

    /// The price with the recurrent heads on as many cards as have room for their part, `most` at the most. A start
    /// that fits with all heads on the first card is never refused for the others. `ways` are the weights with the heads on one
    /// card, on two and so on. The readout lies on two cards where a start fits so: the heads are placed first, and no start is
    /// refused for the readout.
    /// Blocks on the matrix units and steps that read codes are priced where the seats ask for them, the file has the types
    /// and they fit, and a verify's rows where they fit beside those.
    /// A pair gives several seats of the original release exact steps of a row for each. Where those do not fit, the start is
    /// refused and not served a row at a time.
    ///
    /// # Errors
    ///
    /// As [`Self::of`], or the refusal of [`Self::admit`]: with the steps of several seats, or with all heads on the first card.
    pub(super) fn admitted(
        directory: &Directory,
        ways: &[LaidWeights],
        seat: &NemochonkSeats<'_>,
        allowance: &NemochonkAllowance,
        most: usize,
    ) -> io::Result<Self> {
        let laid = |stepping: usize| {
            let way = stepping.checked_sub(1).and_then(|index| ways.get(index));
            way.ok_or_else(|| refused("recurrent heads on no or too many cards"))
        };
        let of = |stepping: usize| Self::of(directory, &laid(stepping)?.whole, seat, stepping);
        let fitting = |price: &Self| {
            let halves = laid(price.stepping())?.halves.as_deref();
            let halved = halves.map(|arena| price.clone().halved(arena));
            let mut ways = halved.into_iter().chain([price.clone()]);
            Ok::<_, io::Error>(ways.find(|price| price.admit(allowance).is_ok()))
        };
        let most = most.min(ways.len()).min(DECAYS / HEAD_UNIT);
        let pair = (most, allowance.cards.len()) == (PAIR_CARDS, PAIR_CARDS);
        let units = pair && seat.units && directory.takes_units()?;
        let coded = pair && seat.coded && directory.steps()?.is_some();
        if units || coded {
            let mut price = of(PAIR_CARDS)?;
            if units {
                price = price.with_units(directory)?;
            }
            if coded {
                price = price.with_codes(directory)?;
            }
            if coded
                && seat.tries
                && let Some(trying) = fitting(&price.clone().with_tries()?)?
            {
                return Ok(trying);
            }
            if let Some(price) = fitting(&price)? {
                return Ok(price);
            }
        }
        if pair && directory.original && seat.count > 1 {
            let price = of(PAIR_CARDS)?.with_seats(seat.count)?;
            if let Some(price) = fitting(&price)? {
                return Ok(price);
            }
            let alone = NemochonkSeats {
                count: 1,
                whole: 1,
                ..*seat
            };
            let alone = Self::admitted(directory, ways, &alone, allowance, most).is_ok();
            let advice = if alone {
                "Lower --max-sequences or --positions: one seat of this window fits (--max-sequences 1)"
            } else {
                "Lower --positions: not even one seat of this window fits (--max-sequences 1)"
            };
            let refusal = |short: io::Error| {
                let rows = price.products.rows();
                let said = format!(
                    "{short}, with exact steps of {rows} rows. {advice}. Cards count from 0 in the order of --devices"
                );
                io::Error::new(short.kind(), said)
            };
            return price.admit(allowance).map_err(refusal).map(|()| price);
        }
        for stepping in (2..=most).rev() {
            if let Some(price) = fitting(&of(stepping)?)? {
                return Ok(price);
            }
        }
        let price = of(1)?;
        fitting(&price)?.map_or_else(|| price.admit(allowance).map(|()| price), Ok)
    }

    /// The price with `arena` as the weights, which have the first half of the readout's rows on the first card and the second
    /// half on the second.
    pub(super) fn halved(mut self, arena: &[u64]) -> Self {
        const HALF: usize = READOUT.1 / 2;
        let rows = [0..HALF, HALF..READOUT.1];
        for ((card, &weights), rows) in self.cards.iter_mut().zip(arena).zip(rows) {
            card.arena = weights + QUAD_BYTES as u64;
            card.readout = rows;
        }
        self
    }

    /// The cards that step heads of the recurrent layers.
    pub(super) fn stepping(&self) -> usize {
        let cards = self.cards.iter();
        cards.filter(|card| !card.heads.is_empty()).count()
    }

    /// Whether the readout lies on two cards.
    pub(super) fn is_halved(&self) -> bool {
        self.cards
            .get(1)
            .is_some_and(|card| !card.readout.is_empty())
    }

    /// Price a target over `arena.len()` cards, `arena` being the weights the rank layout gives each. The first
    /// `stepping` of them share the heads of the recurrent layers.
    ///
    /// # Errors
    ///
    /// A seat of no or too many positions, a tensor of another shape, a matrix in a type the tile program does not
    /// read, a cache of another precision, or heads on no or too many cards.
    pub(super) fn of(
        directory: &Directory,
        arena: &[u64],
        seat: &NemochonkSeats<'_>,
        stepping: usize,
    ) -> io::Result<Self> {
        if arena.len() > PAIR_CARDS {
            return Err(refused("a one-token step runs on one card or on a pair"));
        }
        if !(1..=arena.len()).contains(&stepping) {
            return Err(refused("recurrent heads on no or too many cards"));
        }
        if !(1..=WINDOW).contains(&seat.positions) {
            return Err(refused(&format!(
                "a seat of {} positions: the model has 1 to {WINDOW}",
                seat.positions
            )));
        }
        if seat.positions > NANO_CHOSEN_POSITIONS && arena.len() != PAIR_CARDS {
            return Err(refused(&format!(
                "a seat of {} positions off a pair of cards: past {NANO_CHOSEN_POSITIONS} the second card chooses for the first",
                seat.positions
            )));
        }
        let mut maps = BTreeMap::new();
        let registry = tenta_quant::NumericRegistry::with_standard_formats().map_err(other)?;
        for (name, rows, columns) in matrices()? {
            let (_, storage) = directory.matrix(&name, rows, columns)?;
            if storage.indexed() && !maps.contains_key(&storage.code) {
                let table = lane_table(&registry, storage.code)?;
                maps.insert(storage.code, table.len() as u64);
            }
        }
        let single = |words: usize| (words * 4) as u64;
        // The shared crate says whether the plan's cache is the one this target has.
        let pages = vec![PAGE_BYTES; arena.len()];
        let plan = (seat.requested, seat.effective);
        sparse_backing(seat.positions, 0, &pages, plan, None).map_err(other)?;
        if !(1..=seat.count).contains(&seat.whole) {
            return Err(refused("no seats, or no room for one"));
        }
        let room = SeatRoomShape::whole(seat.count, seat.positions);
        let whole = SeatRoomShape::whole(seat.whole, seat.positions);
        let shares = seat_state(1, stepping).map_err(other)?;
        let recurrent = NanoGdpLayout::for_ranks(stepping).map_err(other)?;
        let own = |rank: usize| shares.get(rank).map_or(0..0, |share| share.heads.clone());
        let heads = (0..arena.len()).map(own).collect::<Vec<_>>();
        let (steps, stepping) = round_bytes(&heads, seat.positions, StepProducts::Exact)?;
        let mut cards = Vec::with_capacity(arena.len());
        for (rank, &weights) in arena.iter().enumerate() {
            let heads = own(rank);
            let record = recurrent
                .get(rank)
                .map_or(0, |layout| RecordShape::of(layout).bytes as u64);
            let extent = SeatRoomShape::extent_bytes(CacheBlock::of(rank, arena.len()));
            let copies = copied(directory, &pieces(rank, &heads, false)?)?;
            cards.push(CardPrice {
                scratch: steps[rank].scratch.max(LedPlaces::over(0, &heads).bytes),
                heads,
                readout: 0..if rank == 0 { READOUT.1 } else { 0 },
                arena: weights + QUAD_BYTES as u64,
                copies,
                rows: false,
                maps: maps.clone(),
                input: INPUT_BYTES as u64,
                staged: single(RESULT_WORDS),
                table: single(TILE_LIMIT * TILE_RECORD),
                seats: SeatPrice {
                    records: [(seat.whole + STANDING_RECORDS) as u64, record],
                    extents: [whole.extents() as u64, extent],
                    lists: room.list_bytes(),
                },
                units: 0,
                step: steps[rank].kept,
                tries: false,
            });
        }
        let results = single(LANDED_WORDS);
        let vectors = directory
            .vectors()
            .map(|(_, stored)| stored.geometry.rows * stored.geometry.columns * 4)
            .sum::<u64>();
        let kinds = (0..NANO.layers).filter_map(nemochonk_branches);
        let decays = kinds.clone().filter(|(sparse, _)| !sparse).count();
        let routed = kinds.filter(|&(_, forward)| forward == 2).count();
        let workers = super::host::pool_bytes();
        let (name, rows, columns) = TOKEN_ROWS;
        let tokens = mapped_bytes(directory.shaped(name, rows, columns)?.geometry.bytes())?;
        let host = mapped_bytes(results)? * cards.len() as u64
            + vectors
            + single(decays * DECAYS * STREAM_WORDS)
            + (routed * NEMOCHONK_EXPERTS * size_of::<ProductPair>()) as u64
            + single(BLOCK_ROWS * HOST_ROW_WORDS)
            + PLAN_BYTES * cards.len() as u64
            + stepping
            + workers
            + tokens
            // Bound both the fetched bytes and their contiguous copy while binding decay matrices.
            + 2 * single(DECAYS * STREAM_WORDS);
        Ok(Self {
            positions: seat.positions,
            cards,
            products: StepProducts::Exact,
            results,
            tokens,
            host,
            workers,
        })
    }

    /// Refuses a start whose card or host has less room than its price, before anything is allocated.
    pub(super) fn admit(&self, allowance: &NemochonkAllowance) -> io::Result<()> {
        if self.cards.len() != allowance.cards.len() {
            return Err(refused("one allowance a card"));
        }
        for (rank, (price, &room)) in self.cards.iter().zip(&allowance.cards).enumerate() {
            let held = price.holding()?;
            if let Some(most) = allowance.weights.filter(|&most| held.weights > most) {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!(
                        "NemoChonk: card {rank} needs {} bytes of weights and may take {most}",
                        held.weights
                    ),
                ));
            }
            let need = held.total()?;
            if need > room {
                return Err(io::Error::new(
                    io::ErrorKind::OutOfMemory,
                    format!("NemoChonk: card {rank} needs {need} bytes and may take {room}"),
                ));
            }
        }
        if self.host > allowance.host {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                format!(
                    "NemoChonk: the host needs {} bytes, {} of them for the token embeddings, and may take {}",
                    self.host, self.tokens, allowance.host
                ),
            ));
        }
        Ok(())
    }
}

/// The weights the rank layout gives each card for one number of cards that share the recurrent heads: with the readout whole
/// on the first card, and in halves on a pair.
#[derive(Clone, Debug)]
pub(super) struct LaidWeights {
    pub(super) whole: Vec<u64>,
    pub(super) halves: Option<Vec<u64>>,
}

/// The price of one load, read from its manifest before a card is asked for a byte. The load allocates what it names.
#[derive(Clone, Debug)]
pub(crate) struct NemochonkQuote {
    pub(super) directory: Directory,
    /// The weights the rank layout gives each card.
    pub(super) arena: Vec<u64>,
    pub(super) price: Price,
    pub(super) room: SeatRoomShape,
    pub(super) single: bool,
}

impl NemochonkQuote {
    /// Prices the seats of the manifest's target over `allowance.cards.len()` cards.
    ///
    /// # Errors
    ///
    /// A manifest that is not this target's, a tensor in a type this engine does not read, a seat or a cache it does
    /// not serve, or the card or the host that is short of room, which is an [`io::ErrorKind::OutOfMemory`].
    pub(crate) fn of(
        manifest: &ExecutionManifest,
        allowance: &NemochonkAllowance,
        seat: &NemochonkSeats<'_>,
    ) -> io::Result<Self> {
        Self::over(manifest, allowance, seat, allowance.cards.len())
    }

    /// [`Self::of`] with the recurrent heads on at most `most` cards, which a test keeps on the first one.
    pub(super) fn over(
        manifest: &ExecutionManifest,
        allowance: &NemochonkAllowance,
        seat: &NemochonkSeats<'_>,
        most: usize,
    ) -> io::Result<Self> {
        // The price names the short card, so the layout is asked without a limit.
        let limits = vec![u64::MAX; allowance.cards.len()];
        let shares = expert_shares(limits.len())?;
        let arena = |stepping: usize, halves: bool| {
            let layout = NanoRankLayout::with_shares(manifest, &limits, &shares, stepping, halves);
            Ok::<_, io::Error>(layout.map_err(malformed)?.arena_bytes().to_vec())
        };
        let way = |stepping: usize| {
            let halves = (limits.len() == PAIR_CARDS).then(|| arena(stepping, true));
            Ok(LaidWeights {
                whole: arena(stepping, false)?,
                halves: halves.transpose()?,
            })
        };
        let mut ways = (1..=limits.len())
            .map(way)
            .collect::<io::Result<Vec<_>>>()?;
        let directory = Directory::of(manifest)?;
        directory.readable()?;
        let price = Price::admitted(&directory, &ways, seat, allowance, most)?;
        let LaidWeights { whole, halves } = ways.swap_remove(price.stepping() - 1);
        let arena = halves.filter(|_| price.is_halved()).unwrap_or(whole);
        // Its rows, records and fault words lie in the buffers of the exact blocks, so it has no price of its own.
        let single = seat.single && !price.units() && directory.takes_single()?;
        Ok(Self {
            single,
            directory,
            arena,
            price,
            room: SeatRoomShape::whole(seat.count, seat.positions),
        })
    }

    /// Where the weights of the priced manifest lie.
    pub(super) fn layout(
        &self,
        manifest: &ExecutionManifest,
        shares: &ExpertShares,
    ) -> TensorParallelResult<NanoRankLayout> {
        let (stepping, halves) = (self.price.stepping(), self.price.is_halved());
        NanoRankLayout::with_shares(manifest, &self.arena, shares, stepping, halves)
    }

    /// Whether every product of the experts reads codes: then the load lays their MXFP4 downs out by their columns.
    pub(super) fn turned(&self) -> bool {
        self.price.cards.len() == PAIR_CARDS && self.price.units() && self.price.coded()
    }

    /// Whether the load runs its prompt on the integer matrix unit. It does not where the file, the cards or their room
    /// do not allow it.
    pub(crate) fn units(&self) -> bool {
        self.price.units()
    }

    /// Whether it runs its prompt on activations of one BF16 term. Either every matrix that takes them does, or none.
    pub(crate) fn single(&self) -> bool {
        self.single
    }

    /// Whether its steps read codes, for several seats at once.
    pub(crate) fn coded(&self) -> bool {
        self.price.coded()
    }

    /// Whether the file's matrices allow a prompt on the matrix units, and steps over codes.
    pub(crate) fn allows(&self) -> io::Result<[bool; 2]> {
        let steps = self.directory.steps()?.is_some();
        Ok([self.directory.takes_units()?, steps])
    }

    /// Whether steps over codes multiply by some matrices of the file in FP32.
    ///
    /// # Errors
    ///
    /// A manifest that is not this target's.
    pub(crate) fn mixes(manifest: &ExecutionManifest) -> io::Result<bool> {
        Ok(Directory::of(manifest)?.steps()? == Some(StepProducts::Mixed))
    }

    /// Whether they have room for rows that may be taken back.
    pub(crate) fn tries(&self) -> bool {
        self.price.tries()
    }

    /// The positions of a seat.
    pub(crate) fn window(&self) -> u64 {
        self.room.window as u64
    }

    /// Whether both prices share the target out over the cards in the same way, whatever their windows.
    pub(crate) fn arranged_as(&self, other: &Self) -> bool {
        let of = |quote: &Self| {
            let cards = quote.price.cards.iter();
            cards
                .map(|card| (card.heads.clone(), card.readout.clone(), card.units > 0))
                .collect::<Vec<_>>()
        };
        of(self) == of(other) && self.tries() == other.tries()
    }

    /// What the load takes of each card.
    pub(crate) fn cards(&self) -> io::Result<Vec<NemochonkHolding>> {
        self.price.cards.iter().map(CardPrice::holding).collect()
    }

    /// The working buffers of each card, one by one.
    pub(crate) fn working(&self) -> io::Result<Vec<NemochonkWorking>> {
        self.price.cards.iter().map(CardPrice::working).collect()
    }

    /// The host memory the load takes for all of its cards together.
    pub(crate) fn host(&self) -> u64 {
        self.price.host
    }
}

/// The bytes of a card's copies of `pieces`, in their order.
fn copied(directory: &Directory, pieces: &[Piece]) -> io::Result<u64> {
    pieces.iter().try_fold(0, |end, piece| {
        let (rows, columns) = piece.shape;
        let stored = directory.shaped(&piece.name, rows, columns)?;
        copy_end(end, stored, piece.rows.len())
    })
}

/// Where `rows` copied rows of a tensor end in their card's copies, once `from` bytes of them are taken. A copy
/// starts on a multiple of 256, as the arena's tensors do.
pub(super) fn copy_end(from: u64, stored: &PlacedTensor, rows: usize) -> io::Result<u64> {
    (rows as u64)
        .checked_mul(stored.geometry.stride)
        .and_then(|bytes| from.checked_next_multiple_of(256)?.checked_add(bytes))
        .ok_or_else(|| refused("the copies of a card overflow"))
}

/// The vectors [`tenta_schedule::nemochonk::advance_rows`] reads for a layer, and their words.
pub(super) fn residual_vectors(forward: u32) -> Vec<(&'static str, usize)> {
    let mut all = vec![
        ("hc_attn_read.weight", 3),
        ("attn_norm.weight", STREAM_WORDS),
        ("hc_attn_mix.weight", 9),
        ("hc_attn_write.weight", 3),
    ];
    if forward != 0 {
        all.extend([
            ("hc_ffn_read.weight", 3),
            ("ffn_norm.weight", STREAM_WORDS),
            ("hc_ffn_mix.weight", 9),
            ("hc_ffn_write.weight", 3),
        ]);
    }
    if forward == 2 {
        all.extend([
            ("hc_moe_read.weight", 3),
            ("ffn_pre_exp_norm.weight", STREAM_WORDS),
        ]);
    }
    all
}
