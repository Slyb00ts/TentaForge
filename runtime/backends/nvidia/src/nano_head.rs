// =============================================================================
// File: nano_head.rs
// Description: The model's own prediction head on the last card of a Nano target: rows that it reads into the cache of their
//              seat, and the token that it proposes behind the last of them.
// Example: session.attach_head(weights, &tensors, tokens)?; let picks = session.run_head(&runs, &places)?;
// =============================================================================

//! The head is one more layer of the target, sparse and routed, over one residual in the place of the three streams. So it runs
//! the target's own programs: its residual is the first stream, the mix of a write is the identity and a read takes that stream
//! alone, which adds nothing to a bit. In front of the layer lies the join of a token's embedding with the target's readout of
//! the row before it, and behind it the target's output matrix.
//!
//! Its keys, values and index rows lie in the blocks of the seat, behind those of the target's sparse layers, so a cut, a cached
//! prefix and a parked seat carry them as they carry the target's. It reads a prompt as the target's passes end. What it answers
//! is a proposal that the target checks, and no token of a text.

use super::super::context::SparseContext;
use super::super::{
    Answers, Gains, Lookup, MODEL, NanoOperators, ROUND_ROWS, RowToken, debit, picks, recurrence,
    vector,
};
use super::recorded::{self, RowPart};
use super::{EngineError, NanoSession, NanoTurn, PromptShape, error, invalid};
use crate::driver::{
    Arg, DeviceBuffer, DeviceView, Event, LoadedKernel, ModuleMap, PinnedBuffer, Stream, StreamKind,
};
use crate::emitter::kernels::nemochonk::int8::{Int8Codes, head_shares, head_shares_grid};
use crate::emitter::kernels::nemochonk::join::{
    NANO_LEFT, nano_join, nano_join_grid, nano_leave, nano_leave_grid,
};
use crate::engine::target_of;
use crate::nano_arena::products::{ROW_AT, ROWS_WORK, block_work};
use crate::nano_arena::{HEAD_LAYER, NanoArenas, STREAMS, routed, tables};
use crate::nano_attention::{self, AttentionShape, POSITIONS, RowOrder, SeatRun};
use crate::nano_seats::NanoSeats;
use crate::row_staging::{RowStaging, Uploads};
use proposals::Proposals;
use std::collections::BTreeSet;
use std::ops::Range;
use std::sync::Arc;
use tenta_execution_artifact::ManifestTensorDescriptor;
use tenta_pool_runtime::head_drafts::SEAT_READOUTS;

#[path = "nano_proposals.rs"]
mod proposals;

const ROW: usize = 4 * MODEL.hidden;
const _: () = assert!(STREAMS == 3 * ROW);
/// The most rows of a pass, as many as the target's own decode passes have.
pub const HEAD_ROWS: usize = PromptShape::ROWS.rows;
/// The most rows of a prompt that a pass reads, which only join the cache of their seats.
const READ_ROWS: usize = PromptShape::HEAD.rows;
/// The readouts that wait on the card for the head, of all seats together: those of decode rows, enough for 32 seats that nobody
/// asks for a while, the last rows of prompt blocks, and the few that a pass on the cards still writes.
pub(in crate::nano_arena) const READOUTS: usize = 32 * SEAT_READOUTS;
/// Bytes of a region of staged uploads: a pass's own, the table of the readouts that a prompt pass leaves and the blocks that
/// a seat gained.
const REGION: usize = 256 << 10;
/// Where each part of the head's own small memory starts: a pass's embeddings, the addresses of its readouts, the two gains of
/// the join and the table of the copies.
const PLACES_AT: usize = READ_ROWS * ROW;
const GAINS_AT: usize = (PLACES_AT + 8 * READ_ROWS).next_multiple_of(256);
const COPIES_AT: usize = GAINS_AT + 2 * ROW;
/// The most readouts that one pass of the target leaves.
pub(in crate::nano_arena) const MOST_LEFT: usize = 1024;
/// Where the shares of a pass's picks lie, a float each, and the records of a pass that the host reads: its picks, then these.
const SHARES_AT: usize = (COPIES_AT + MOST_LEFT * NANO_LEFT).next_multiple_of(256);
const OWN: usize = SHARES_AT + 4 * HEAD_ROWS;
const RECORDS: usize = HEAD_ROWS * (picks::RECORD + 4);

/// **Whether a draft ends where the head is unsure on a card of `target`** (`tenta_pool_runtime::head_chance`): on those where the
/// served cell gained with every kind of text (`evidence/TF-P02-142/nano-certainty-and-copy-20261225.md`).
#[must_use]
pub const fn nano_head_ends_drafts(target: Option<(u32, u32)>) -> bool {
    matches!(target, Some((12, 1) | (8, 6)))
}

/// What the head picks behind a row: the words of `GreedyPickRepr`, and the pick's share of the softmax over its candidates where
/// drafts end by it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct HeadPick {
    pub(crate) record: [u32; 4],
    pub(crate) share: Option<f32>,
}

/// A row that the head reads: a token, and the address of the target's readout of the position before it. Zero for none.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::nano_arena) struct NanoHeadRow {
    pub(in crate::nano_arena) token: u32,
    pub(in crate::nano_arena) before: u64,
}

/// Consecutive rows of one seat.
#[derive(Clone, Debug)]
pub(in crate::nano_arena) struct NanoHeadRun {
    pub(in crate::nano_arena) seat: usize,
    /// The position of the first.
    pub(in crate::nano_arena) first: usize,
    pub(in crate::nano_arena) rows: Vec<NanoHeadRow>,
}

/// Consecutive rows of a seat in a prompt pass of the target, which the head reads once the pass has left them.
pub(in crate::nano_arena) struct PromptRead<'a> {
    pub(in crate::nano_arena) seat: usize,
    /// The position of the first, and its row of the pass.
    pub(in crate::nano_arena) first: usize,
    pub(in crate::nano_arena) row: usize,
    pub(in crate::nano_arena) tokens: &'a [RowToken],
    /// The address of the readout of the position before the first. Zero for none.
    pub(in crate::nano_arena) before: u64,
}

/// The embeddings of the head's rows, which come from the card of the target's first layer.
pub(in crate::nano_arena) struct HeadEmbeddings {
    /// The head has a stream of its own there, which does not wait behind the layers of a prompt. The card's wait leaves its
    /// work out, so it goes before the memory that the work uses.
    stream: Stream,
    /// The first stage's weights, whose alias the lookup reads.
    _weights: Arc<NanoArenas>,
    arena: DeviceBuffer,
    lookup: Lookup,
    out: DeviceBuffer,
    staging: RowStaging,
    done: Event,
}

/// The bytes that the head's embeddings take of the target's first card.
pub(in crate::nano_arena) const HEAD_TOKENS: [usize; 2] =
    [Lookup::work(READ_ROWS), READ_ROWS * ROW];

/// The bytes that the model's prediction head takes of the target's last card beside its image: its programs' memory and the
/// readouts that wait for it. Its cache lies in the blocks of the seats.
///
/// # Errors
/// More bytes than an address reaches.
pub fn nano_head_bytes() -> Result<u64, EngineError> {
    NanoPredictionHead::work()
}

impl HeadEmbeddings {
    /// Queue the embeddings of some tokens to the start of `to`, whose card waits for them on `link`.
    /// `taken` ends the copy of the pass before.
    fn queue(
        &mut self,
        tokens: &[RowToken],
        to: &DeviceBuffer,
        (link, taken): (&Stream, &Event),
    ) -> Result<(), EngineError> {
        let Self {
            arena,
            lookup,
            out,
            staging,
            stream,
            done,
            ..
        } = self;
        let bytes = tokens.len() * ROW;
        let into = out.view(0, bytes)?;
        stream.wait_peer_event(taken)?;
        staging.begin(stream)?;
        let put = &mut |view: &DeviceView<'_>, bytes: &[u8]| staging.put(view, bytes, stream);
        lookup.queue(arena, tokens, &into, put, Some(stream))?;
        done.record(Some(stream))?;
        link.wait_peer_event(done)?;
        to.copy_from_async(out, bytes, link)?;
        Ok(taken.record(Some(link))?)
    }
}

/// The head beside the last stage of a target.
pub(super) struct NanoPredictionHead {
    ops: NanoOperators,
    sparse: SparseContext,
    /// The parts of a pass of each row count, recorded when the first such pass comes.
    passes: [Option<Vec<RowPart>>; HEAD_ROWS],
    tokens: HeadEmbeddings,
    uploads: Uploads,
    readouts: DeviceBuffer,
    own: DeviceBuffer,
    join: Arc<LoadedKernel>,
    leave: Arc<LoadedKernel>,
    /// What finds the tokens of a few readouts, where the output matrix has a coarse copy.
    proposals: Option<Proposals>,
    /// What says how sure the head is of its picks, where drafts end by it.
    shares: Option<Arc<LoadedKernel>>,
    records: PinnedBuffer,
    /// It takes turns with the default stream, which every operator runs on.
    link: Stream,
    /// Once the card has the embeddings of a pass.
    taken: Event,
}

/// Any seats of a target in any window, so that the head's price names no server's.
const SHAPE: AttentionShape = AttentionShape {
    seats: ROUND_ROWS,
    window: MODEL.context,
    rows: READ_ROWS,
    slices: 1,
    lanes: PromptShape::HEAD.lanes,
    most: usize::MAX,
    units: false,
    collect: false,
};

/// The coefficients that let the programs of three streams carry one: a write leaves the update on the first stream alone, and
/// a read takes that one.
pub(in crate::nano_arena::operators) fn one_stream(gains: &mut Gains) -> Result<(), EngineError> {
    let missing = || EngineError::from("missing Nano head gain");
    let own = gains.get_mut(HEAD_LAYER).ok_or_else(missing)?;
    let identity = vec![1., 0., 0., 0., 1., 0., 0., 0., 1.];
    for key in ["hc_attn_mix.weight", "hc_ffn_mix.weight"] {
        own.insert(key.to_owned(), identity.clone());
    }
    for key in [
        "hc_attn_write.weight",
        "hc_ffn_write.weight",
        "hc_attn_read.weight",
        "hc_ffn_read.weight",
        "hc_moe_read.weight",
        "hc_head_read.weight",
    ] {
        own.insert(key.to_owned(), vec![1., 0., 0.]);
    }
    let last = own.get("nextn.shared_head_norm.weight").cloned();
    own.insert("output_norm.weight".to_owned(), last.ok_or_else(missing)?);
    Ok(())
}

impl NanoPredictionHead {
    /// Card bytes of the head beside its weights, whose matrices need no lane tables.
    fn work() -> Result<u64, EngineError> {
        let mut left = u64::MAX;
        tables::debit(&BTreeSet::new(), &mut left)?;
        for bytes in [
            routed::work(PromptShape::HEAD, false),
            recurrence::WORK,
            4 * (MODEL.hidden + MODEL.vocabulary),
            block_work(PromptShape::HEAD),
            ROWS_WORK,
            nano_attention::work(SHAPE),
            recorded::WORK,
            READOUTS * ROW,
            OWN,
            picks::WORK,
            proposals::WORK[0],
            proposals::WORK[1],
        ] {
            debit(&mut left, bytes)?;
        }
        Ok(u64::MAX - left)
    }

    fn bind(
        weights: Arc<NanoArenas>,
        tensors: &[ManifestTensorDescriptor],
        tokens: HeadEmbeddings,
        proposals: Option<Proposals>,
    ) -> Result<Self, EngineError> {
        let card = Arc::clone(weights.buffers[0].card());
        let (mut ops, _, _) = NanoOperators::bind(weights, tensors, &[u64::MAX], u64::MAX)?;
        let sparse = SparseContext::bind(&ops, SHAPE, &mut { u64::MAX })?;
        ops.products.raise_into(sparse.faults(READ_ROWS)?);
        let modules = ModuleMap::new();
        let target = target_of(&card)?;
        let load = |kernel: Result<crate::emitter::PtxKernel, crate::emitter::EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            let loaded = modules.load(&card, &kernel.descriptor, &kernel.image);
            loaded.map_err(error)
        };
        let shares = nano_head_ends_drafts(Some(card.info().compute_capability));
        let shares = shares.then(|| load(head_shares(target))).transpose()?;
        let own = card.alloc(OWN)?;
        let gains = [
            vector(&ops.gains, HEAD_LAYER, "nextn.enorm.weight")?,
            vector(&ops.gains, HEAD_LAYER, "nextn.hnorm.weight")?,
        ];
        let gains = gains.concat();
        let gains: Vec<_> = gains.iter().flat_map(|gain| gain.to_le_bytes()).collect();
        own.view(GAINS_AT, 2 * ROW)?.write(&gains)?;
        Ok(Self {
            ops,
            sparse,
            passes: [const { None }; HEAD_ROWS],
            tokens,
            uploads: Uploads::new(&card, REGION)?,
            readouts: card.alloc(READOUTS * ROW)?,
            own,
            join: load(nano_join(target))?,
            leave: load(nano_leave(target))?,
            proposals,
            shares,
            records: card.alloc_pinned(RECORDS)?,
            link: card.create_stream(StreamKind::blocking())?,
            taken: card.create_event()?,
        })
    }

    /// Queue a pass over the rows of some seats, which join their cache in `seats`. With `copies` the rows go through the whole
    /// layer, a row a seat, lie at the start of the pass's scratch and are copied as [`Self::leave`] says. A prompt's rows are a
    /// block, whose products read codes as the target's do; a row that the target decoded is a decode row here too.
    fn pass(
        &mut self,
        seats: &NanoSeats,
        runs: &[NanoHeadRun],
        (prompt, copies): (bool, &[[u64; 2]]),
    ) -> Result<(), EngineError> {
        let answers = !copies.is_empty();
        let invalid = || EngineError::from("invalid Nano head rows");
        let rows: Vec<_> = runs.iter().flat_map(|run| &run.rows).copied().collect();
        let count = rows.len();
        if !(1..=if prompt { READ_ROWS } else { HEAD_ROWS }).contains(&count)
            || prompt && answers
            || runs.iter().any(|run| run.rows.is_empty())
            || answers && count != runs.len()
        {
            return Err(invalid());
        }
        let pass = if prompt {
            NanoTurn::Block(count)
        } else {
            NanoTurn::Rows(count)
        };
        let ids: Vec<_> = rows.iter().map(|row| RowToken::Id(row.token)).collect();
        self.tokens
            .queue(&ids, &self.own, (&self.link, &self.taken))?;
        self.uploads.begin()?;
        self.sparse.faults(READ_ROWS)?.fill(0)?;
        let own = runs.iter().map(|run| SeatRun {
            seat: run.seat,
            first: run.first,
            rows: run.rows.len(),
        });
        let blocks = seats.places().blocks;
        let tiles = RowOrder::Tiles;
        self.sparse
            .open(&[own.collect()], tiles, blocks, &mut self.uploads)?;
        let before: Vec<_> = rows
            .iter()
            .flat_map(|row| row.before.to_le_bytes())
            .collect();
        let before_at = self.own.view(PLACES_AT, before.len())?;
        self.uploads.put(&before_at, &before)?;
        put_copies(&self.own, &mut self.uploads, copies)?;
        {
            let embeddings = self.own.view(0, count * ROW)?;
            let gains = self.own.view(GAINS_AT, 2 * ROW)?;
            let joined = self.ops.products.joined(pass)?;
            let views = [&embeddings, &before_at, &gains, &joined];
            let grid = nano_join_grid(count, views.map(|view| view.len())).ok_or_else(invalid)?;
            let launched = self.join.launch(&grid, &views.map(Arg::View), None);
            launched.map_err(error)?;
        }
        self.ops.products.queue_join(pass)?;
        let cache = seats.head_planes()?;
        if prompt {
            self.ops.open_embedded(count)?;
            self.sparse.store(&mut self.ops, HEAD_LAYER, &cache, pass)?;
            // the block ends in front of its attention
            return self.ops.put_aside().map(drop);
        }
        let known = &mut self.passes[count - 1];
        if known.is_none() {
            let layer = HEAD_LAYER..HEAD_LAYER + 1;
            *known = Some(RowPart::all(&mut self.ops, &self.sparse, &layer, pass)?);
        }
        let Some([first, last]) = known.as_deref() else {
            return Err(invalid());
        };
        first.run(&mut self.ops, &self.sparse)?;
        if answers {
            self.sparse
                .attend(&mut self.ops, HEAD_LAYER, &cache, pass)?;
            last.run(&mut self.ops, &self.sparse)?;
        } else {
            self.sparse.store(&mut self.ops, HEAD_LAYER, &cache, pass)?;
        }
        self.ops.close(pass, Answers::Nothing)?;
        self.leave(copies.len())
    }

    /// Name the blocks of a seat, as its target does.
    pub(super) fn place_seat(&mut self, seat: usize, blocks: &[u32]) -> Result<(), EngineError> {
        self.sparse.place_seat(seat, blocks, &mut self.uploads)
    }

    /// Answer the token that each readout of a pass proposes.
    fn propose(&self, pass: NanoTurn) -> Result<Vec<HeadPick>, EngineError> {
        let rows = pass.tokens();
        let proposals = self.proposals.as_ref().ok_or("no Nano proposals")?;
        proposals.queue(&self.ops.products.rows(ROW_AT, pass)?, rows)?;
        let scores = proposals.scores(rows)?;
        let (words, shares) = self.told(&proposals.picks(rows)?, &scores, rows)?;
        let words = words.as_chunks::<{ proposals::PICK }>().0.iter();
        let words = words.map(|word| proposals::record_of(u64::from_le_bytes(*word)));
        Ok(head_picks(words, shares))
    }

    /// The bytes of the queued `picks` of some rows, and the share of each in the softmax over its row of `scores`, where drafts end
    /// by it.
    fn told(
        &self,
        picks: &DeviceView<'_>,
        scores: &DeviceView<'_>,
        rows: usize,
    ) -> Result<(&[u8], Option<&[u8]>), EngineError> {
        let bytes = picks.len();
        let own = 4 * rows;
        if let Some(program) = &self.shares {
            let shares = self.own.view(SHARES_AT, own)?;
            let count = (scores.len() / own) as u32;
            let grid = head_shares_grid(count, rows as u32).ok_or("invalid Nano scores")?;
            let args = [Arg::View(scores), Arg::View(&shares), Arg::U32(count)];
            program.launch(&grid, &args, None).map_err(error)?;
            shares.read_async(&self.records, bytes, &self.link)?;
        }
        picks.read_async(&self.records, 0, &self.link)?;
        self.link.synchronize()?;
        let (words, behind) = self.records.as_slice().split_at(bytes);
        Ok((words, self.shares.as_ref().map(|_| &behind[..own])))
    }

    /// Queue the first `count` copies of the table, which [`put_copies`] has written.
    fn leave(&self, count: usize) -> Result<(), EngineError> {
        if count == 0 {
            return Ok(());
        }
        let table = self.own.view(COPIES_AT, count * NANO_LEFT)?;
        let grid = nano_leave_grid(table.len()).ok_or("invalid Nano readouts")?;
        let launched = self.leave.launch(&grid, &[Arg::View(&table)], None);
        launched.map_err(error).map(drop)
    }
}

/// Picks beside their shares.
fn head_picks(records: impl Iterator<Item = [u32; 4]>, shares: Option<&[u8]>) -> Vec<HeadPick> {
    let shares = shares.map(|own| own.as_chunks::<4>().0);
    let share = |at: usize| Some(f32::from_le_bytes(*shares?.get(at)?));
    let picks = records.enumerate();
    let picks = picks.map(|(at, record)| HeadPick {
        record,
        share: share(at),
    });
    picks.collect()
}

/// Write the table of the copies of some hidden rows, each from one address to another, at most [`MOST_LEFT`]. It goes with the
/// uploads that open the pass of these rows: they take turns with the default stream, so one behind the pass would stop the card
/// twice more.
fn put_copies(
    own: &DeviceBuffer,
    uploads: &mut Uploads,
    copies: &[[u64; 2]],
) -> Result<(), EngineError> {
    if copies.is_empty() {
        return Ok(());
    }
    let table = copies.as_flattened().iter().flat_map(|at| at.to_le_bytes());
    let table: Vec<_> = table.collect();
    Ok(uploads.put(&own.view(COPIES_AT, table.len())?, &table)?)
}

impl NanoSession {
    /// The codes that the products of a decode row read.
    pub(in crate::nano_arena) fn turns(&self) -> Option<Int8Codes> {
        self.ops.weights.turns()
    }

    /// What the head needs of the target's first stage, `None` from every other.
    pub(in crate::nano_arena) fn head_tokens(&self) -> Result<Option<HeadEmbeddings>, EngineError> {
        let Some(lookup) = &self.ops.lookup else {
            return Ok(None);
        };
        let weights = Arc::clone(&self.ops.weights);
        let card = Arc::clone(self.card());
        Ok(Some(HeadEmbeddings {
            arena: weights.buffers[0].alias(0, weights.buffers[0].len())?,
            _weights: weights,
            lookup: lookup.beside(READ_ROWS)?,
            out: card.alloc(READ_ROWS * ROW)?,
            staging: RowStaging::new(&card, READ_ROWS * 16)?,
            stream: card.create_stream(StreamKind::non_blocking())?,
            done: card.create_event()?,
        }))
    }

    /// The lock only lets the session cross threads by reference, as its other streams do.
    fn own_head(&mut self) -> Result<&mut Option<Box<NanoPredictionHead>>, EngineError> {
        self.head.get_mut().map_err(error)
    }

    /// Let the last stage hold the head of these weights. Answers where the readouts lie that wait for it.
    pub(in crate::nano_arena) fn attach_head(
        &mut self,
        weights: Arc<NanoArenas>,
        tensors: &[ManifestTensorDescriptor],
        tokens: HeadEmbeddings,
    ) -> Result<u64, EngineError> {
        if self.ops.picks.is_none() || self.own_head()?.is_some() {
            return Err("no place for a Nano head".into());
        }
        let proposals = Proposals::bind(
            self.ops.products.vocabulary()?,
            &self.ops.picks()?.suppressed,
        )?;
        let mut head = NanoPredictionHead::bind(weights, tensors, tokens, proposals)?;
        for seat in 0..self.seats.places().seats {
            head.place_seat(seat, self.sparse.blocks(seat))?;
        }
        let at = head.readouts.view(0, ROW)?.address();
        *self.own_head()? = Some(Box::new(head));
        Ok(at)
    }

    /// The tokens that no later pass of a head proposes.
    pub(in crate::nano_arena) fn hush_head(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        let head = self.own_head()?.as_ref();
        let proposals = head.and_then(|head| head.proposals.as_ref());
        proposals.map_or(Ok(()), |own| own.hush(tokens))
    }

    /// The bytes of the readout that lies `at` behind the first one.
    #[cfg(test)]
    pub(in crate::nano_arena) fn readout(
        &mut self,
        at: u64,
    ) -> Result<DeviceView<'_>, EngineError> {
        let head = self.own_head()?.as_ref().ok_or("no Nano head")?;
        Ok(head.readouts.view(at as usize, ROW)?)
    }

    pub(in crate::nano_arena) fn detach_head(&mut self) -> Result<(), EngineError> {
        if self.own_head()?.is_some() {
            self.card().synchronize()?;
        }
        *self.own_head()? = None;
        Ok(())
    }

    /// The copies that leave the readouts of some rows of a pass at their places among those of the head.
    fn copies(&self, pass: NanoTurn, rows: &[(usize, u64)]) -> Result<Vec<[u64; 2]>, EngineError> {
        let from = self.ops.products.rows(ROW_AT, pass)?.address();
        let copies = rows.iter().map(|&(row, to)| {
            let inside = row < pass.tokens() && to != 0;
            inside.then_some([from + (row * ROW) as u64, to])
        });
        let copies: Option<_> = copies.collect();
        Ok(copies.ok_or("invalid Nano readouts")?)
    }

    /// Let the decode pass that is queued next leave the readouts of some of its rows, each at its place among those of the
    /// head. [`Self::leave_next`] queues the copies behind it, before another pass writes over the rows.
    pub(in crate::nano_arena) fn leaves_next(
        &mut self,
        pass: NanoTurn,
        rows: &[(usize, u64)],
    ) -> Result<(), EngineError> {
        self.leaves = self.copies(pass, rows)?;
        if self.leaves.len() > MOST_LEFT || !self.leaves.is_empty() && self.own_head()?.is_none() {
            return Err("invalid Nano readouts".into());
        }
        Ok(())
    }

    /// Write the table of [`Self::leaves_next`] with the uploads that open the pass.
    pub(super) fn put_leaves(&mut self) -> Result<(), EngineError> {
        match self.head.get_mut().map_err(error)? {
            Some(head) => put_copies(&head.own, &mut self.uploads, &self.leaves),
            None => Ok(()),
        }
    }

    /// Queue the copies of [`Self::leaves_next`] behind their pass.
    pub(in crate::nano_arena) fn leave_next(&mut self) -> Result<(), EngineError> {
        let count = std::mem::take(&mut self.leaves).len();
        self.guarded(|session| match session.own_head()? {
            Some(head) => head.leave(count),
            None => Ok(()),
        })
    }

    /// Keep the readouts of some rows of the prompt pass that was queued last, each at its place among those of the head. The
    /// next pass writes over what the pass left.
    pub(in crate::nano_arena) fn leave_readouts(
        &mut self,
        pass: NanoTurn,
        rows: &[(usize, u64)],
    ) -> Result<(), EngineError> {
        if rows.is_empty() {
            return Ok(());
        }
        let copies = self.copies(pass, rows)?;
        self.guarded(|session| {
            let head = session.own_head()?.as_mut();
            let head = head.ok_or("a readout without a Nano head")?;
            head.uploads.begin()?;
            for copies in copies.chunks(MOST_LEFT) {
                put_copies(&head.own, &mut head.uploads, copies)?;
                head.leave(copies.len())?;
            }
            Ok(())
        })
    }

    /// Let the head read the rows of a prompt pass that has ended. A picture's row has no token, so its place holds zeros.
    pub(in crate::nano_arena) fn head_reads(
        &mut self,
        pass: NanoTurn,
        reads: &[PromptRead<'_>],
    ) -> Result<(), EngineError> {
        if reads.is_empty() {
            return Ok(());
        }
        let began = self.reading_begins()?;
        let from = self.ops.products.rows(ROW_AT, pass)?.address();
        let mut runs: Vec<NanoHeadRun> = Vec::new();
        let mut holes = Vec::new();
        for read in reads {
            let mut open = false;
            for (at, token) in read.tokens.iter().enumerate() {
                let position = read.first + at;
                let RowToken::Id(token) = *token else {
                    holes.push((read.seat, position..position + 1));
                    open = false;
                    continue;
                };
                let before = match at {
                    0 => read.before,
                    _ => from + ((read.row + at - 1) * ROW) as u64,
                };
                if !open {
                    runs.push(NanoHeadRun {
                        seat: read.seat,
                        first: position,
                        rows: Vec::new(),
                    });
                    open = true;
                }
                let run = runs.last_mut().ok_or_else(invalid)?;
                run.rows.push(NanoHeadRow { token, before });
            }
        }
        for (seat, hole) in holes {
            self.clear_head(seat, hole)?;
        }
        if runs.is_empty() {
            return Ok(());
        }
        self.head_beside(&runs, &[], true)?;
        self.reading_ends(began, reads.iter().map(|read| read.tokens.len()).sum())
    }

    /// Queue zeros over the head's rows of some positions of a seat, so that no row of an earlier holder of its blocks is read.
    pub(in crate::nano_arena) fn clear_head(
        &mut self,
        seat: usize,
        positions: Range<usize>,
    ) -> Result<(), EngineError> {
        self.beside_kept(|session| {
            let cache = session.seats.head_planes()?;
            let blocks = session.sparse.blocks(seat);
            let mut at = positions.start;
            while at < positions.end {
                let end = positions.end.min((at / POSITIONS + 1) * POSITIONS);
                let block = blocks.get(at / POSITIONS).ok_or_else(invalid)?;
                cache.clear(*block, at % POSITIONS..at % POSITIONS + end - at)?;
                at = end;
            }
            Ok(())
        })
    }

    /// Run the head over rows of some seats that the target decoded, and answer its greedy pick behind the last row of each, whose
    /// own readouts go to `places`. Without places the rows only join the cache of their seats.
    pub(in crate::nano_arena) fn run_head(
        &mut self,
        runs: &[NanoHeadRun],
        places: &[u64],
    ) -> Result<Vec<HeadPick>, EngineError> {
        self.head_beside(runs, places, false)
    }

    fn head_beside(
        &mut self,
        runs: &[NanoHeadRun],
        places: &[u64],
        prompt: bool,
    ) -> Result<Vec<HeadPick>, EngineError> {
        self.beside_kept(|session| {
            let mut head = session.own_head()?.take().ok_or("no Nano head")?;
            let ran = session.head_over(&mut head, runs, (places, prompt));
            *session.own_head()? = Some(head);
            ran
        })
    }

    fn head_over(
        &mut self,
        head: &mut NanoPredictionHead,
        runs: &[NanoHeadRun],
        (places, prompt): (&[u64], bool),
    ) -> Result<Vec<HeadPick>, EngineError> {
        if !places.is_empty() && places.len() != runs.len() {
            return Err("invalid Nano head places".into());
        }
        // The rows before a seat's last answer nothing, so their keys and values are all that a later row needs of them.
        let most = if prompt { READ_ROWS } else { HEAD_ROWS };
        let mut before: Vec<Vec<NanoHeadRun>> = Vec::new();
        let mut room = 0;
        let mut last = Vec::with_capacity(runs.len());
        for run in runs {
            let own = run.rows.len() - usize::from(!places.is_empty());
            let mut done = 0;
            while done < own {
                if room == 0 {
                    before.push(Vec::new());
                    room = most;
                }
                let rows = room.min(own - done);
                let pass = before.last_mut().ok_or("no Nano head pass")?;
                pass.push(NanoHeadRun {
                    seat: run.seat,
                    first: run.first + done,
                    rows: run.rows[done..done + rows].to_vec(),
                });
                (done, room) = (done + rows, room - rows);
            }
            last.push(NanoHeadRun {
                seat: run.seat,
                first: run.first + own,
                rows: run.rows[own..].to_vec(),
            });
        }
        for pass in &before {
            head.pass(&self.seats, pass, (prompt, &[]))?;
        }
        if places.is_empty() {
            return Ok(Vec::new());
        }
        let mut answers = Vec::with_capacity(runs.len());
        for (runs, places) in last.chunks(HEAD_ROWS).zip(places.chunks(HEAD_ROWS)) {
            let rows = runs.len();
            let pass = NanoTurn::Rows(rows);
            let [from, to] = [&head.ops, &self.ops].map(|ops| ops.products.rows(ROW_AT, pass));
            let (from, to) = (from?.address(), to?.address());
            let coarse = head.proposals.is_some() && rows <= proposals::MOST;
            let copies = places.iter().enumerate().flat_map(|(row, &place)| {
                let at = (row * ROW) as u64;
                // the target's picks read its own rows
                let own = (!coarse).then_some([from + at, to + at]);
                [Some([from + at, place]), own].into_iter().flatten()
            });
            head.pass(&self.seats, runs, (false, &copies.collect::<Vec<_>>()))?;
            if coarse {
                answers.extend(head.propose(pass)?);
                continue;
            }
            self.ops.products.queue_scores_rows(pass)?;
            self.ops.picks()?.queue(true, rows)?;
            let [records, scores] = self.ops.picks()?.answers(true, rows)?;
            let records = records.view(0, rows * picks::RECORD)?;
            let scores = scores.view(0, scores.len())?;
            let (words, shares) = head.told(&records, &scores, rows)?;
            let words = words.as_chunks::<{ picks::RECORD }>().0.iter();
            let words = words.map(|own| {
                let own = own.as_chunks::<4>().0;
                [0, 1, 2, 3].map(|at| u32::from_le_bytes(own[at]))
            });
            answers.extend(head_picks(words, shares));
        }
        Ok(answers)
    }
}
