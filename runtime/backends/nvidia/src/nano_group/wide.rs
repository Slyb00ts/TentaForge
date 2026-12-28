// =============================================================================
// File: wide.rs
// Description: The wide prompt pass of a Nano tensor group: rows with an owner, heads and hidden units that every card runs for all.
// Example: wide.pass((&ranks, &embeddings, head), &runs, blocks)?;
// =============================================================================

//! The chain of [`super::table`] gives every row of a pass its jobs, which is what a few rows need. A prompt has thousands, and
//! for them a card is fast where it multiplies many rows by one matrix. So a row of a prompt has an owner
//! ([`NanoOwner`]), the card that runs everything for it that all cards hold whole, and the cards share what they hold in parts:
//! the heads of the recurrence and the hidden units of the experts. The rows with an owner, and two lanes of them of which one
//! computes while the other's bytes cross, are QEngine's idea.
//!
//! **A layer of a lane** goes: the owners' picks and fronts, the first exchange (the picks with the coded latent rows, then what
//! the heads read, or the cache rows of a sparse layer), the shares, the second exchange (what the heads answer, and a line a part
//! of the hidden units), and the owners' backs, which are queued with the fronts of the next layer. The experts take the rows of
//! all lanes in one launch, whose tiles are fuller so, and every card lists them for itself from the picks. So no number comes back
//! to the host before a pass ends: it queues a pass a few layers ahead of the cards. Picks by the owner, lists on every card and one
//! launch for both lanes are QEngine's ideas as well. The recurrence of a card's few heads waits for its
//! own results and leaves the card nearly idle, so it runs on a stream beside the experts. A card pulls what it needs from one
//! peer after another, on a stream of its own.
//!
//! **Bits.** The sums cross in FP32 and an owner adds them in the order of the hidden units, so a row has the same bits in any
//! lane, on any owner and beside any other rows, and on one, two and four cards.

use super::error;
use super::head::GroupHead;
use super::load::Embeddings;
use super::places::{LATENT, Layer, Mixer, SPARSE, WIDTH, record_bytes};
use crate::driver::{
    Arg, Card, DeviceBuffer, DriverError, Event, LoadedKernel, ModuleMap, PinnedBuffer, Stream,
    StreamKind,
};
use crate::emitter::kernels::nemochonk::block::heads::{
    ANSWER, CONSTANTS, PACKET, PAST, RECORD, nano_history_heads, nano_history_heads_grid,
    nano_recurrence_heads, nano_recurrence_heads_grid,
};
use crate::emitter::kernels::nemochonk::block::{MOST_RUNS, RUN, nano_run};
use crate::emitter::kernels::nemochonk::int8::{
    Int8Codes, Int8Form, Int8Matrix, Int8Out, Int8Weights, int8_picks_grid, int8_product,
    int8_row_bytes,
};
use crate::emitter::kernels::nemochonk::lists::{LIST_MARKS, LIST_STARTS, ListStep, NanoLists};
use crate::emitter::kernels::nemochonk::residual::{
    NANO_PACKET_HEAD, nano_latent_share, nano_latent_share_grid,
};
use crate::emitter::{EmitError, PtxKernel};
use crate::engine::{EngineError, target_of};
use crate::kernel::Target;
use crate::nano_arena::{LANES, NanoOwner, PLANES, READOUT, Readout};
use crate::nano_attention::{CachePlanes, SeatRun};
use crate::nano_seats::NanoSeatPlaces;
use std::ops::Range;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{ManifestTensorDescriptor, nemochonk_branches};
use tenta_schedule::nemochonk::{BlockTimes, Clock, WalkRows};
use tenta_tensor_parallel::nemochonk::NanoRankLayout;
use tenta_tensor_parallel::nemochonk::pass::{NanoPassShare, NanoPassShares};

/// The threads that read the embeddings of one card's rows.
const EMBEDDERS: usize = 4;

/// The experts of a row.
const PICKED: usize = 10;
/// Bytes of a latent row in codes, and of a line of an expert or of a part of a sum.
const CODED: usize = int8_row_bytes(LATENT);
const LINE: usize = 4 * LATENT;
/// The ends of layers that the host still reads: of the one that runs, of the one that it queues behind it, and of the one before
/// both, where the first began.
const ENDS: usize = 3;
/// What a pass costs beside its rows, in rows, against one of up to twice as many.
const PASS_ROWS: usize = 256;

/// Whether the layer ahead of this one is sparse without experts: nothing of it comes back to the owners, so nothing else says
/// that its planes have been handed out and read.
fn unread(id: usize) -> bool {
    id > 0 && matches!(nemochonk_branches(id - 1), Some((true, 0 | 1)))
}

/// The rows of a card whose readouts stay, with the place of the first of each stretch of rows whose places follow one another
/// as the rows do.
fn stretches(left: impl IntoIterator<Item = (usize, u64)>) -> Vec<(Range<usize>, u64)> {
    let mut all: Vec<(Range<usize>, u64)> = Vec::new();
    for (row, place) in left {
        match all.last_mut() {
            Some((rows, first))
                if rows.end == row && *first + rows.len() as u64 * READOUT == place =>
            {
                rows.end += 1;
            }
            _ => all.push((row..row + 1, place)),
        }
    }
    all
}

/// How far a call has walked a pass: up to the layer it stopped in front of, or to its end, whose last layer was done then.
enum Walked {
    Stopped(usize),
    Ended(Instant),
}

/// One where the pass leaves readouts for the head, which takes longer behind the last layer, and zero where it leaves none.
fn scored(head: Option<&GroupHead>, runs: &[WideRun<'_>]) -> usize {
    usize::from(head.is_some() && runs.iter().any(|run| !run.left.is_empty()))
}

fn invalid() -> EngineError {
    EngineError::from("invalid wide Nano pass")
}

/// What a card has beside its share of the model: the matrices that every card holds whole.
pub(super) struct RowsLoad {
    pub layout: Arc<NanoRankLayout>,
    pub address: ContentHash,
    pub buffers: Vec<DeviceBuffer>,
}

/// What a card holds in parts of a layer.
pub(super) struct WideLayer {
    pub mixer: WideMixer,
    pub experts: Option<WideExperts>,
}

pub(super) enum WideMixer {
    /// The constants of the card's heads and their place in a seat's record.
    Heads { constants: u64, record: usize },
    /// The layer's number among the sparse ones.
    Sparse { number: usize },
}

/// The card's hidden units of every expert, tiles of `MXFP4`: the parts of an expert one behind another, and the bank of the
/// answers of each part.
pub(super) struct WideExperts {
    pub units: u64,
    pub answers: Vec<u64>,
}

impl WideLayer {
    /// What the wide pass reads of a card's share of a layer: none where the experts are no tiles of `MXFP4`.
    pub fn of(layer: &Layer) -> Option<Self> {
        let experts = match layer.feed.as_ref().and_then(|feed| feed.routed.as_ref()) {
            None => None,
            Some(own) if own.units.fp4 && own.answers.iter().all(|part| part.fp4) => {
                Some(WideExperts {
                    units: own.units.at,
                    answers: own.answers.iter().map(|part| part.at).collect(),
                })
            }
            Some(_) => return None,
        };
        let mixer = match layer.mixer {
            Mixer::Heads {
                constants, record, ..
            } => WideMixer::Heads { constants, record },
            Mixer::Sparse { number, .. } => WideMixer::Sparse { number },
        };
        Some(Self { mixer, experts })
    }
}

/// What a card holds in parts, and where its seats lie.
pub(super) struct WideCard<'a> {
    pub layers: &'a [WideLayer],
    pub records: &'a DeviceBuffer,
    pub cache: &'a DeviceBuffer,
    /// A stream that waits for the default one and is waited for by it.
    pub stream: &'a Stream,
}

/// Consecutive rows of a seat in a pass.
pub(super) struct WideRun<'a> {
    pub seat: usize,
    /// The position of its first row.
    pub first: usize,
    pub tokens: Vec<u32>,
    /// The slot of the state in front of the rows, and the one that takes the state behind them.
    pub from: usize,
    pub to: usize,
    /// The rows whose readouts stay, by their number in the run.
    pub left: Vec<(usize, &'a Readout)>,
    /// How many of the rows, at least one, lie before a state that is kept, and the slot that takes it.
    pub keeps: Option<(usize, usize)>,
}

/// Where a pass has its parts in the room of a card: the lists of its experts, what they are made from, what a lane of `rows` rows
/// of all cards has for itself, the picks and the coded latent rows of all lanes, a row behind another, and what the experts leave.
/// The lists stand in front, because a tile names its rows from its list on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Places {
    /// Bytes from one list to the next.
    list: usize,
    marks: usize,
    starts: usize,
    lanes: usize,
    /// What the heads read of every row, or the cache rows of a sparse layer, counted from the start of a lane as what follows.
    packets: usize,
    answers: usize,
    sums: usize,
    runs: usize,
    /// Bytes of a lane.
    lane: usize,
    heads: usize,
    codes: usize,
    activations: usize,
    lines: usize,
    bytes: usize,
}

impl Places {
    fn of(rows: usize, share: &NanoPassShare, lists: NanoLists) -> Self {
        let mut end = 0_usize;
        let mut take = |bytes: usize| {
            let at = end;
            end = (at + bytes).next_multiple_of(256);
            at
        };
        let heads = share.heads.len();
        let packets = take(rows * PLANES.max(heads * PACKET as usize));
        let answers = take(rows * heads * ANSWER as usize);
        let sums = take(rows * share.units.len() * LINE);
        // the runs up to the states that are kept, and those behind them
        let runs = take(2 * MOST_RUNS * RUN);
        let lane = end;
        end = 0;
        let mut take = |bytes: usize| {
            let at = end;
            end = (at + bytes).next_multiple_of(256);
            at
        };
        let all = LANES * rows;
        let jobs = all * PICKED;
        let list = lists.bytes(all);
        take((share.units.len() + 1) * list);
        Self {
            list,
            marks: take(LIST_MARKS),
            starts: take(LIST_STARTS),
            lanes: take(LANES * lane),
            packets,
            answers,
            sums,
            runs,
            lane,
            heads: take(all * NANO_PACKET_HEAD),
            codes: take(all * CODED),
            activations: take(jobs * int8_row_bytes(widest(share))),
            lines: take(jobs * LINE),
            bytes: end,
        }
    }

    /// Where a part of a lane lies that is `place` bytes behind its start.
    const fn at(&self, lane: usize, place: usize) -> usize {
        self.lanes + lane * self.lane + place
    }
}

fn widest(share: &NanoPassShare) -> usize {
    share.units.iter().map(Range::len).max().unwrap_or(0)
}

struct Programs {
    recurrence: Arc<LoadedKernel>,
    history: Arc<LoadedKernel>,
    up: (Arc<LoadedKernel>, Int8Matrix),
    down: (Arc<LoadedKernel>, Int8Matrix),
    sum: Arc<LoadedKernel>,
    lists: [Arc<LoadedKernel>; 3],
}

impl Programs {
    /// The products of a card, whose tiles its lists have.
    fn matrix(target: Target) -> Int8Matrix {
        Int8Matrix {
            weights: Int8Weights::Mxfp4Tiles,
            form: Int8Form::Routed {
                tiles: Int8Weights::Mxfp4Tiles.picked(target),
            },
            codes: Int8Codes::Eight,
        }
    }

    fn load(
        card: &Arc<Card>,
        (units, lists): (usize, NanoLists),
        modules: &ModuleMap,
    ) -> Result<Self, EngineError> {
        let target = target_of(card)?;
        let load = |kernel: Result<PtxKernel, EmitError>| {
            let kernel = kernel.map_err(|e| EngineError(format!("{e:?}")))?;
            let loaded = modules.load(card, &kernel.descriptor, &kernel.image);
            loaded.map_err(error)
        };
        let matrix = Self::matrix(target);
        let list = |step: ListStep| load(lists.program(target, step));
        let product = |columns: usize, out| load(int8_product(target, matrix, columns as u32, out));
        Ok(Self {
            recurrence: load(nano_recurrence_heads(target))?,
            history: load(nano_history_heads(target))?,
            up: (product(LATENT, Int8Out::Activated)?, matrix),
            down: (product(units, Int8Out::Plain)?, matrix),
            sum: load(nano_latent_share(target))?,
            lists: [
                list(ListStep::Marks)?,
                list(ListStep::Order)?,
                list(ListStep::Tiles)?,
            ],
        })
    }
}

/// What ends on a card for a lane: its own rows' picks and fronts, its shares of everybody's rows, and by the card that gets them
/// what it has handed out of the picks (`named`), of the fronts (`arrived`) and of the shares (`returned`).
struct Marks {
    picked: Event,
    front: Event,
    recurred: Event,
    summed: Event,
    named: Vec<Event>,
    arrived: Vec<Event>,
    returned: Vec<Event>,
}

impl Marks {
    fn new(card: &Arc<Card>, ranks: usize) -> Result<Self, EngineError> {
        let each = || {
            (0..ranks)
                .map(|_| card.create_event())
                .collect::<Result<Vec<_>, _>>()
        };
        Ok(Self {
            picked: card.create_event()?,
            front: card.create_event()?,
            recurred: card.create_event()?,
            summed: card.create_event()?,
            named: each()?,
            arrived: each()?,
            returned: each()?,
        })
    }
}

/// A card's part of the pass.
struct WideRank {
    /// The stream of each lane that hands to every card what the card has for it, so that no lane waits for what the other one
    /// still computes, and that of its recurrence: a lane waits for the one ahead of it in the same layer, and goes on into the next layer while that one
    /// is behind. The default stream waits for none by itself.
    copies: Vec<Stream>,
    side: Vec<Stream>,
    owner: NanoOwner,
    share: NanoPassShare,
    programs: Programs,
    lists: NanoLists,
    at: Places,
    room: DeviceBuffer,
    /// The embeddings of the card's own rows of each lane.
    embedded: Vec<PinnedBuffer>,
    /// The end of what the host has written for a pass, which the streams of the recurrence do not wait for by themselves.
    placed: Event,
    marks: Vec<Marks>,
    /// Where the card stood in front of the last layers that the host has queued and behind them, in front of a layer in the place
    /// of its number among [`ENDS`].
    ends: Vec<Event>,
}

/// The wide pass of a group.
pub(super) struct Wide {
    ranks: Vec<WideRank>,
    shares: NanoPassShares,
    /// The most rows that a card owns in a lane.
    own: usize,
    /// A pass that stopped in front of a layer, with everything of the layers behind it done.
    stands: Option<(Cut, usize)>,
    /// What each layer took in the last passes.
    times: BlockTimes,
    /// What followed the last layer of the last pass that ended, for one that left no readout and one that did ([`scored`]).
    closing: [Duration; 2],
    /// A pass stopped where nobody can go on.
    lost: bool,
    /// When the host began each layer of the last pass, and when the pass had ended, for a look at what the cards did.
    #[cfg(test)]
    pub turns: Vec<std::time::SystemTime>,
    /// Of every layer of the last pass that ended: what the times of the passes before foretold, and what it took. Behind them, as
    /// if it were one more layer, what comes behind the last one.
    #[cfg(test)]
    pub foretold: Vec<(usize, Option<Duration>, Duration)>,
    /// The layer that the next pass that comes to it fails in front of, with the layers before it queued.
    #[cfg(test)]
    pub fails: Option<usize>,
    /// What the next pass leaves of every row, where a test asks for it.
    #[cfg(test)]
    pub seen: Option<Seen>,
    /// The layer that a test has the next pass fail in, behind what the cards were handed of it.
    #[cfg(test)]
    pub refused: Option<usize>,
    /// Which of the four numbers that an owner adds each part of the experts' sums is, where a test asks what another order of
    /// the same parts leaves.
    #[cfg(test)]
    pub order: [usize; tenta_tensor_parallel::nemochonk::group::SUM_PARTS],
}

/// The picks of a pass's rows and the sums of their experts by routed layer, and the readouts behind the last one.
#[cfg(test)]
#[derive(Default)]
pub(super) struct Seen {
    pub picks: std::collections::BTreeMap<usize, Vec<[usize; PICKED]>>,
    pub sums: std::collections::BTreeMap<usize, Vec<f32>>,
    pub readouts: Vec<f32>,
}

#[cfg(test)]
fn numbers(from: &DeviceBuffer) -> Result<Vec<f32>, EngineError> {
    let mut bytes = vec![0; from.len()];
    from.read(&mut bytes)?;
    let numbers = bytes.as_chunks().0.iter();
    Ok(numbers.map(|&bytes| f32::from_le_bytes(bytes)).collect())
}

#[cfg(test)]
impl Wide {
    /// Note the picks of a lane's rows and the sums that came back to the owners of a lane's rows, whose parts an owner adds in their order.
    fn see_sums(&mut self, id: usize, lane: usize) -> Result<(), EngineError> {
        let Some(seen) = &mut self.seen else {
            return Ok(());
        };
        for rank in &self.ranks {
            rank.copies[lane].synchronize()?;
        }
        for rank in &self.ranks {
            if rank.owner.own(lane) == 0 {
                continue;
            }
            let from = rank.owner.picks(lane)?;
            let mut heads = vec![0; from.len()];
            from.read(&mut heads)?;
            let picks = heads.as_chunks::<NANO_PACKET_HEAD>().0.iter().map(|head| {
                let names = head.as_chunks::<4>().0;
                std::array::from_fn(|pick| u32::from_le_bytes(names[PICKED + pick]) as usize)
            });
            seen.picks.entry(id).or_default().extend(picks);
            let mut all = numbers(&rank.owner.sums(lane, 0)?)?;
            for part in 1..self.shares.parts() {
                let own = numbers(&rank.owner.sums(lane, part)?)?;
                all.iter_mut().zip(own).for_each(|(sum, own)| *sum += own);
            }
            seen.sums.entry(id).or_default().extend(all);
        }
        Ok(())
    }
}

/// The lanes of a pass with the rows of every card, as numbers in the pass, and what lies in them.
struct Cut {
    lanes: Vec<Vec<Range<usize>>>,
    /// The runs of the pass that have rows in each lane.
    runs: Vec<usize>,
}

impl Cut {
    /// The rows of a card among those of its lane.
    fn own(&self, lane: usize, rank: usize) -> Range<usize> {
        let first = self.lanes[lane][0].start;
        let own = &self.lanes[lane][rank];
        own.start - first..own.end - first
    }

    fn rows(&self, lane: usize) -> usize {
        self.lanes[lane].iter().map(Range::len).sum()
    }

    /// The rows of the lanes in front of a lane.
    fn first(&self, lane: usize) -> usize {
        (0..lane).map(|lane| self.rows(lane)).sum()
    }
}

/// How many of these rows of a run lie before the state that it keeps, where the last of those is one of them, and the slot.
fn kept_in(run: &WideRun<'_>, rows: &Range<usize>) -> Option<(usize, usize)> {
    let (before, slot) = run.keeps?;
    rows.contains(&(before - 1))
        .then(|| (before - rows.start, slot))
}

/// The rows of a lane.
fn whole(lane: &[Range<usize>]) -> Range<usize> {
    let [first, last] = [lane.first(), lane.last()].map(|own| own.map_or(0..0, Range::clone));
    first.start..last.end
}

/// The parts of `runs` inside a range of the pass's rows: the run, its rows there and where they begin in the range.
fn inside(runs: &[usize], rows: &Range<usize>) -> Vec<(usize, Range<usize>, usize)> {
    let mut first = 0;
    let mut parts = Vec::new();
    for (index, &count) in runs.iter().enumerate() {
        let start = rows.start.max(first);
        let end = rows.end.min(first + count);
        if start < end {
            parts.push((index, start - first..end - first, start - rows.start));
        }
        first += count;
    }
    parts
}

impl Drop for Wide {
    /// A card's copies write to the rooms of the others, which are freed one after another. Every pass waits for them before it
    /// returns, so only one that a panic left has any here.
    fn drop(&mut self) {
        // a card that does not answer has nothing on its way that the others could wait for
        let _ = self.rest();
    }
}

impl Wide {
    /// What the pass takes of a card beside the matrices, and what page-locked host memory. `layout` is that of what every card
    /// holds whole.
    pub fn price(
        layout: &NanoRankLayout,
        tensors: &[ManifestTensorDescriptor],
        shares: &NanoPassShares,
        seats: &NanoSeatPlaces,
        target: Target,
    ) -> Result<[Vec<u64>; 2], EngineError> {
        let ranks = shares.ranks().len();
        let own = NanoOwner::rows(ranks);
        let [mut card, mut pinned] = NanoOwner::price(layout, tensors, shares, seats)?;
        let rooms = shares.ranks().iter().map(|share| {
            let lists = NanoLists {
                parts: share.units.len() as u32,
                tokens: Programs::matrix(target).tokens(),
            };
            Places::of(own * ranks, share, lists).bytes as u64
        });
        card.extend(rooms.max());
        pinned.extend([(own * 4 * WIDTH) as u64; LANES]);
        Ok([card, pinned])
    }

    /// Bind the pass over cards that hold a model by `shares`.
    pub fn bind(
        cards: &[Arc<Card>],
        shares: NanoPassShares,
        load: RowsLoad,
        tensors: &[ManifestTensorDescriptor],
        seats: &NanoSeatPlaces,
    ) -> Result<Self, EngineError> {
        if shares.ranks().len() != cards.len() || load.buffers.len() != cards.len() {
            return Err(invalid());
        }
        let own = NanoOwner::rows(cards.len());
        let modules = ModuleMap::new();
        let mut made = Vec::with_capacity(cards.len());
        for (rank, (card, buffer)) in cards.iter().zip(load.buffers).enumerate() {
            let share = shares.ranks()[rank].clone();
            let units = widest(&share);
            if share.units.iter().any(|part| part.len() != units) {
                return Err(invalid());
            }
            let owner = NanoOwner::bind(
                (&load.layout, &load.address),
                buffer,
                tensors,
                (&shares, rank),
                seats,
            )?;
            let lists = NanoLists {
                parts: share.units.len() as u32,
                tokens: Programs::matrix(target_of(card)?).tokens(),
            };
            let at = Places::of(own * cards.len(), &share, lists);
            let pinned = |bytes: usize| {
                let made = (0..LANES).map(|_| Ok(card.alloc_pinned(bytes)?));
                made.collect::<Result<Vec<_>, EngineError>>()
            };
            let streams = || {
                let made = (0..LANES).map(|_| Ok(card.create_stream(StreamKind::non_blocking())?));
                made.collect::<Result<Vec<_>, EngineError>>()
            };
            made.push(WideRank {
                owner,
                programs: Programs::load(card, (units, lists), &modules)?,
                lists,
                at,
                room: card.alloc(at.bytes)?,
                embedded: pinned(own * 4 * WIDTH)?,
                placed: card.create_event()?,
                copies: streams()?,
                side: streams()?,
                marks: (0..LANES)
                    .map(|_| Marks::new(card, cards.len()))
                    .collect::<Result<_, _>>()?,
                ends: (0..ENDS)
                    .map(|_| card.create_event())
                    .collect::<Result<_, _>>()?,
                share,
            });
        }
        Ok(Self {
            ranks: made,
            shares,
            own,
            stands: None,
            times: BlockTimes::over(PASS_ROWS),
            closing: [Duration::ZERO; 2],
            lost: false,
            #[cfg(test)]
            turns: Vec::new(),
            #[cfg(test)]
            foretold: Vec::new(),
            #[cfg(test)]
            fails: None,
            #[cfg(test)]
            seen: None,
            #[cfg(test)]
            refused: None,
            #[cfg(test)]
            order: std::array::from_fn(|part| part),
        })
    }

    /// The most rows of a pass.
    pub fn most(&self) -> usize {
        LANES * self.own * self.ranks.len()
    }

    /// Run again behind a failure that a test made.
    #[cfg(test)]
    pub fn mend(&mut self) {
        self.stands = None;
        self.ranks.iter_mut().for_each(|rank| rank.owner.forget());
        self.lost = false;
    }

    /// Give up the pass that stopped. The slots behind its runs have no state then.
    pub fn forget(&mut self) {
        if self.stands.take().is_some() {
            self.ranks.iter_mut().for_each(|rank| rank.owner.forget());
        }
    }

    pub fn place_seat(&mut self, seat: usize, blocks: &[u32]) -> Result<(), EngineError> {
        let mut ranks = self.ranks.iter_mut();
        ranks.try_for_each(|rank| rank.owner.place_seat(seat, blocks))
    }

    /// Run the rows of `runs` as one pass, or go on with it, and say whether it came to its end. The state behind each run lies in
    /// its slot then, and a seat with a row that met no number has a state of none. A pass that would last past `until` stops in
    /// front of a layer, at least one layer on, and leaves the cards at rest. The next call names the same runs or follows
    /// [`Self::forget`].
    pub fn pass(
        &mut self,
        (cards, embeddings, head): (&[WideCard<'_>], &Embeddings, Option<&GroupHead>),
        runs: &[WideRun<'_>],
        blocks: usize,
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let lengths: Vec<_> = runs.iter().map(|run| run.tokens.len()).collect();
        let rows = lengths.iter().sum::<usize>();
        let all = 1..=self.most();
        if self.lost
            || !all.contains(&rows)
            || !(1..=MOST_RUNS).contains(&runs.len())
            || lengths.contains(&0)
        {
            return Err(invalid());
        }
        let (cut, from) = self.stands.take().unwrap_or_else(|| {
            let lanes = self.shares.lanes(rows, self.own);
            let whole = |lane: &Vec<Range<usize>>| inside(&lengths, &whole(lane)).len();
            let runs = lanes.iter().map(whole).collect();
            (Cut { runs, lanes }, 0)
        });
        if cut.lanes.iter().flatten().map(Range::len).sum::<usize>() != rows {
            return Err(invalid());
        }
        let ran = self.walk(
            (cards, embeddings, head),
            (runs, &lengths, blocks),
            &cut,
            (from, until),
        );
        // whatever was queued ends before anybody else uses the cards or their rooms
        let ended = self.rest();
        self.lost = true;
        let ran = ran?;
        ended?;
        self.lost = false;
        let closes = match ran {
            Walked::Stopped(layer) => {
                self.stands = Some((cut, layer));
                return Ok(false);
            }
            Walked::Ended(closes) => closes,
        };
        #[cfg(test)]
        self.turns.push(std::time::SystemTime::now());
        self.poison(cards, (runs, &lengths), &cut)?;
        let (closing, took) = (scored(head, runs), closes.elapsed());
        #[cfg(test)]
        self.foretold.push((
            cards.first().map_or(0, |card| card.layers.len()),
            Some(self.closing[closing]).filter(|told| !told.is_zero()),
            took,
        ));
        self.closing[closing] = took;
        Ok(true)
    }

    /// Wait for everything that a pass has queued on any card, also behind one that fails.
    fn rest(&self) -> Result<(), DriverError> {
        let mut ended = Ok(());
        for rank in &self.ranks {
            // the card's own wait leaves out the streams that its default stream does not wait for
            for stream in rank.copies.iter().chain(&rank.side) {
                ended = ended.and(stream.synchronize());
            }
            ended = ended.and(rank.owner.card().synchronize());
        }
        ended
    }

    /// The least time a new pass of so many rows takes before it can stop: its runs placed, their embeddings and the first layer.
    pub fn first(&self, rows: usize) -> Duration {
        let rows = WalkRows {
            count: rows.min(self.most()),
            depth: None,
        };
        self.times.expected(0, rows).unwrap_or_default()
    }

    /// Wait until every card stands in front of layer `mark`, and answer what the layer before it took the slowest.
    fn waited(&self, mark: usize) -> Result<Duration, EngineError> {
        let mut most = 0.0_f32;
        for rank in &self.ranks {
            let end = &rank.ends[mark % ENDS];
            end.synchronize()?;
            most = most.max(end.elapsed_ms_since(&rank.ends[(mark - 1) % ENDS])?);
        }
        Ok(Duration::from_secs_f32(most / 1e3))
    }

    /// Mark where every card stands in front of `layer`.
    fn mark(&self, layer: usize) -> Result<(), DriverError> {
        let mut ranks = self.ranks.iter();
        ranks.try_for_each(|rank| rank.ends[layer % ENDS].record(None))
    }

    /// Queue the layers from `from` on. Where the pass stops every card stops in front of the same, because each hands the
    /// others what they go on with. Behind the last layer the readouts leave, which the clock keeps time for ([`Self::closing`]).
    fn walk(
        &mut self,
        (cards, embeddings, head): (&[WideCard<'_>], &Embeddings, Option<&GroupHead>),
        (runs, lengths, blocks): (&[WideRun<'_>], &[usize], usize),
        cut: &Cut,
        (from, until): (usize, Option<Instant>),
    ) -> Result<Walked, EngineError> {
        let begins = Instant::now();
        // in front of what opens a pass: whoever waits for the first layer waits for that too
        self.mark(from)?;
        if from == 0 {
            self.open(cards, (runs, lengths, blocks), cut)?;
        }
        let layers = cards.first().map_or(0, |card| card.layers.len());
        let lanes = 0..cut.lanes.len();
        #[cfg(test)]
        if from == 0 {
            self.turns.clear();
            self.foretold.clear();
        }
        // A copy, because a layer takes the whole pass.
        let mut times = self.times;
        let rows = WalkRows::of(runs.iter().map(|run| (run.first, run.tokens.len())));
        let mut clock = Clock::begins(until, rows, &mut times, begins);
        let mut stopped = None;
        for id in from..layers {
            while let Some(mark) = clock.awaited(id) {
                let took = self.waited(mark)?;
                #[cfg(test)]
                self.foretold
                    .push((mark - 1, self.times.expected(mark - 1, rows), took));
                clock.ends(Instant::now(), Some(took));
            }
            if id + 1 == layers {
                clock.closes_in(self.closing[scored(head, runs)]);
            }
            if !clock.holds(id, id == from) {
                stopped = Some(id);
                break;
            }
            #[cfg(test)]
            {
                self.turns.push(std::time::SystemTime::now());
                if self.fails.take_if(|layer| *layer == id).is_some() {
                    return Err("a layer that fails".into());
                }
            }
            for lane in lanes.clone() {
                if id == 0 {
                    self.embed(cards, embeddings, (runs, lengths), (lane, &cut.lanes[lane]))?;
                }
                for index in 0..self.ranks.len() {
                    if self.ranks[index].owner.own(lane) == 0 {
                        continue;
                    }
                    if id > 0 {
                        self.hold(index, |marks| &marks[lane].returned)?;
                    }
                    let rank = &mut self.ranks[index];
                    if unread(id) {
                        // the next front lies where the planes lie that the others are handed
                        let card = rank.owner.card();
                        for arrived in &rank.marks[lane].arrived {
                            arrived.hold_default_of(card)?;
                        }
                    }
                    if id == 0 {
                        rank.owner.begin(lane)?;
                    } else {
                        rank.owner.back(lane, id - 1)?;
                    }
                    if matches!(nemochonk_branches(id), Some((_, 2))) {
                        rank.owner.route(lane, id)?;
                        rank.marks[lane].picked.record(None)?;
                    }
                    rank.owner.front(lane, id)?;
                    rank.marks[lane].front.record(None)?;
                }
                #[cfg(test)]
                if self.refused.take_if(|at| *at == id).is_some() {
                    return Err("a launch that a test refused".into());
                }
                self.bring(id, lane, cut)?;
                self.recur(cards, (runs, lengths), id, (lane, cut))?;
            }
            self.experts(cards, id, cut)?;
            self.mark(id + 1)?;
            clock.runs(id, id + 1);
            #[cfg(test)]
            if matches!(nemochonk_branches(id), Some((_, 2))) {
                for lane in lanes.clone() {
                    self.see_sums(id, lane)?;
                }
            }
        }
        // (the readouts of an ended pass are queued before anybody waits for its last layer)
        let lanes = if stopped.is_some() { 0..0 } else { lanes };
        for lane in lanes {
            for index in 0..self.ranks.len() {
                if self.ranks[index].owner.own(lane) == 0 {
                    continue;
                }
                self.hold(index, |marks| &marks[lane].returned)?;
                let rank = &mut self.ranks[index];
                rank.owner.back(lane, layers - 1)?;
                rank.owner.end()?;
                #[cfg(test)]
                if let Some(seen) = &mut self.seen {
                    rank.owner.card().synchronize()?;
                    for row in 0..rank.owner.own(lane) {
                        seen.readouts
                            .extend(numbers(&rank.owner.readouts(lane, row..row + 1)?)?);
                    }
                }
                let Some(head) = head else { continue };
                let mut left = Vec::new();
                for (run, own, first) in inside(lengths, &cut.lanes[lane][index]) {
                    for (row, place) in &runs[run].left {
                        if own.contains(row) {
                            left.push((first + row - own.start, place.at()));
                        }
                    }
                }
                self.hand_out_readouts(head, (index, lane), &stretches(left))?;
            }
        }
        while let Some(mark) = clock.oldest() {
            let took = self.waited(mark)?;
            #[cfg(test)]
            self.foretold
                .push((mark - 1, self.times.expected(mark - 1, rows), took));
            clock.ends(Instant::now(), Some(took));
        }
        self.times = times;
        Ok(stopped.map_or_else(|| Walked::Ended(Instant::now()), Walked::Stopped))
    }

    /// Queue the copies of a card's readouts of a lane to their places on every card, each stretch as one. The other lane's rows
    /// come where these lie, so the default stream waits for the copies.
    fn hand_out_readouts(
        &self,
        head: &GroupHead,
        (index, lane): (usize, usize),
        stretches: &[(Range<usize>, u64)],
    ) -> Result<(), EngineError> {
        if stretches.is_empty() {
            return Ok(());
        }
        let rank = &self.ranks[index];
        let (copies, marks) = (&rank.copies[lane], &rank.marks[lane]);
        marks.front.record(None)?;
        copies.wait_event(&marks.front)?;
        for to in self.around(index) {
            for (rows, place) in stretches {
                let from = rank.owner.readouts(lane, rows.clone())?;
                let to = head.places(to, *place, rows.len())?;
                to.copy_from_async(&from, from.len(), copies)?;
            }
        }
        marks.arrived[index].record(Some(copies))?;
        Ok(marks.arrived[index].hold_default_of(rank.owner.card())?)
    }

    /// Place the runs of the pass: what the attention of every owner reads of them, their states and the lists of their rows.
    fn open(
        &mut self,
        cards: &[WideCard<'_>],
        (runs, lengths, blocks): (&[WideRun<'_>], &[usize], usize),
        cut: &Cut,
    ) -> Result<(), EngineError> {
        let seats = |rows: &Range<usize>| {
            let own = inside(lengths, rows).into_iter();
            own.map(|(run, rows, _)| SeatRun {
                seat: runs[run].seat,
                first: runs[run].first + rows.start,
                rows: rows.len(),
            })
            .collect::<Vec<_>>()
        };
        let lanes: Vec<Vec<_>> = cut
            .lanes
            .iter()
            .map(|lane| lane.iter().map(seats).collect())
            .collect();
        for (rank, card) in self.ranks.iter_mut().zip(cards) {
            let bytes = record_bytes(rank.share.heads.len());
            rank.owner.open(&lanes, blocks)?;
            for run in runs.iter().filter(|run| run.from != run.to) {
                let slot = |slot: usize| card.records.view(slot * bytes, bytes);
                slot(run.from)?.copy_to_async(&slot(run.to)?, &rank.side[0])?;
            }
            // the first layer of every lane is behind the states' copies
            for marks in &rank.marks {
                marks.recurred.record(Some(&rank.side[0]))?;
            }
            for (lane, own) in cut.lanes.iter().enumerate() {
                let own = inside(lengths, &whole(own));
                let table = [false, true].into_iter().flat_map(|behind| {
                    own.iter().flat_map(move |(run, rows, at)| {
                        let record = card.records.address() + (runs[*run].to * bytes) as u64;
                        let split = kept_in(&runs[*run], rows).map(|(before, _)| before);
                        let [first, count] = match (split, behind) {
                            (None, false) => [*at, rows.len()],
                            (None, true) => [*at, 0],
                            (Some(before), false) => [*at, before],
                            (Some(before), true) => [at + before, rows.len() - before],
                        };
                        nano_run(record, [first, count].map(|n| n as u32))
                    })
                });
                let table: Vec<u8> = table.collect();
                let place = rank.at.at(lane, rank.at.runs);
                rank.room.view(place, table.len())?.write(&table)?;
            }
            // a card without rows of its own has nothing else behind which its recurrence finds the tables written
            rank.placed.record(None)?;
            for side in &rank.side {
                side.wait_event(&rank.placed)?;
            }
        }
        Ok(())
    }

    /// Bring the embeddings of a lane's rows to their owners.
    fn embed(
        &mut self,
        cards: &[WideCard<'_>],
        embeddings: &Embeddings,
        (runs, lengths): (&[WideRun<'_>], &[usize]),
        (lane, rows): (usize, &[Range<usize>]),
    ) -> Result<(), EngineError> {
        // the cards wait for these rows, so several threads read a card's
        std::thread::scope(|scope| {
            let mut work = Vec::with_capacity(self.ranks.len() * EMBEDDERS);
            for (rank, rows) in self.ranks.iter_mut().zip(rows) {
                let own = inside(lengths, rows).into_iter();
                let tokens = own.flat_map(|(run, own, _)| runs[run].tokens[own].iter().copied());
                let tokens: Vec<_> = tokens.collect();
                let part = tokens.len().div_ceil(EMBEDDERS).max(1);
                let to = rank.embedded[lane].as_mut_slice();
                let mut left = &mut to[..tokens.len() * 4 * WIDTH];
                for tokens in tokens.chunks(part) {
                    let (own, rest) = left.split_at_mut(tokens.len() * 4 * WIDTH);
                    left = rest;
                    let tokens = tokens.to_vec();
                    work.push(scope.spawn(move || embeddings.rows(&tokens, own)));
                }
            }
            work.into_iter().try_for_each(|own| {
                own.join()
                    .unwrap_or_else(|_| Err("a lost Nano embedding".into()))
            })
        })?;
        for (rank, card) in self.ranks.iter().zip(cards) {
            if rank.owner.own(lane) > 0 {
                let to = rank.owner.embedded(lane)?;
                to.write_async(&rank.embedded[lane], 0, card.stream)?;
            }
        }
        Ok(())
    }

    /// Queue on every card's copies what the shares of all cards need of its own rows of the lane, first what the experts read
    /// where the layer has any. A card hands its rows out as soon as it has them, to one card after another: a card serves one
    /// copy at a time, so cards that fetch their rows wait for one another in a chain where one of them is late.
    fn bring(&self, id: usize, lane: usize, cut: &Cut) -> Result<(), EngineError> {
        let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
        let lane_first = cut.first(lane);
        for (index, owner) in self.ranks.iter().enumerate() {
            let own = cut.own(lane, index);
            if own.is_empty() {
                continue;
            }
            let (copies, marks) = (&owner.copies[lane], &owner.marks[lane]);
            if branch == 2 {
                copies.wait_event(&marks.picked)?;
                let (codes, heads) = (owner.owner.codes(lane)?, owner.owner.picks(lane)?);
                let first = lane_first + own.start;
                for to in self.around(index) {
                    let rank = &self.ranks[to];
                    rank.take(rank.at.codes + first * CODED, &codes, copies)?;
                    rank.take(rank.at.heads + first * NANO_PACKET_HEAD, &heads, copies)?;
                    marks.named[to].record(Some(copies))?;
                }
            }
            copies.wait_event(&marks.front)?;
            for to in self.around(index) {
                let rank = &self.ranks[to];
                if unread(id) {
                    copies.wait_peer_event(&rank.marks[lane].summed)?;
                }
                let (source, row) = if sparse {
                    (owner.owner.planes(lane)?, PLANES)
                } else {
                    let row = rank.share.heads.len() * PACKET as usize;
                    (owner.owner.packets(lane, to)?, row)
                };
                let at = rank.at.at(lane, rank.at.packets) + own.start * row;
                rank.take(at, &source, copies)?;
                marks.arrived[to].record(Some(copies))?;
            }
        }
        Ok(())
    }

    /// Make the default stream of a card wait for what every card hands it.
    fn hold<'a>(
        &'a self,
        index: usize,
        marks: impl Fn(&'a [Marks]) -> &'a [Event],
    ) -> Result<(), EngineError> {
        let card = self.ranks[index].owner.card();
        for from in &self.ranks {
            marks(&from.marks)[index].hold_default_of(card)?;
        }
        Ok(())
    }

    /// The cards in the order in which `rank` hands them their rows, so that no two hand to one at once.
    fn around(&self, rank: usize) -> impl Iterator<Item = usize> + use<> {
        let count = self.ranks.len();
        (0..count).map(move |step| (rank + step) % count)
    }

    /// Queue the recurrence of every card's heads over the rows of a lane, beside what the default stream runs. A state that is
    /// kept is copied where its last row ends, and the rows behind it follow as a launch of their own.
    fn recur(
        &self,
        cards: &[WideCard<'_>],
        (runs, lengths): (&[WideRun<'_>], &[usize]),
        id: usize,
        (lane, cut): (usize, &Cut),
    ) -> Result<(), EngineError> {
        let rows = cut.rows(lane);
        let own = inside(lengths, &whole(&cut.lanes[lane]));
        let own = own.into_iter().filter_map(|(run, rows, _)| {
            kept_in(&runs[run], &rows).map(|(_, slot)| (runs[run].to, slot))
        });
        let kept: Vec<_> = own.collect();
        for (index, (rank, card)) in self.ranks.iter().zip(cards).enumerate() {
            let layer = card.layers.get(id).ok_or_else(invalid)?;
            let WideMixer::Heads { constants, record } = layer.mixer else {
                continue;
            };
            let heads = rank.share.heads.len();
            let at = |place: usize| rank.at.at(lane, place);
            let packets = rows * heads * PACKET as usize;
            let packets = rank.room.view(at(rank.at.packets), packets)?;
            let answers = rows * heads * ANSWER as usize;
            let answers = rank.room.view(at(rank.at.answers), answers)?;
            let table = cut.runs[lane] * RUN;
            let side = &rank.side[lane];
            for from in &self.ranks {
                side.wait_peer_event(&from.marks[lane].arrived[index])?;
            }
            // the first lane follows the last one of nobody but the states' copies, which its own mark still names
            let ahead = &rank.marks[lane.saturating_sub(1)];
            side.wait_event(&ahead.recurred)?;
            let state = record as u64;
            let history = Arg::U64(state + u64::from(PAST));
            for behind in 0..if kept.is_empty() { 1 } else { 2 } {
                let runs = rank.room.view(at(rank.at.runs) + behind * table, table)?;
                let bytes = [
                    packets.len(),
                    heads * CONSTANTS as usize,
                    runs.len(),
                    answers.len(),
                ];
                let grid = nano_recurrence_heads_grid(rows, heads, bytes).ok_or_else(invalid)?;
                let args = [
                    Arg::View(&packets),
                    Arg::U64(constants),
                    Arg::View(&runs),
                    Arg::View(&answers),
                    Arg::U32(rows as u32),
                    Arg::U64(state),
                    history,
                ];
                let program = &rank.programs.recurrence;
                program.launch(&grid, &args, Some(side)).map_err(error)?;
                let bytes = [packets.len(), runs.len()];
                let grid = nano_history_heads_grid(rows, heads, bytes).ok_or_else(invalid)?;
                let args = [Arg::View(&packets), Arg::View(&runs), history];
                let program = &rank.programs.history;
                program.launch(&grid, &args, Some(side)).map_err(error)?;
                for &(from, to) in kept.iter().filter(|_| behind == 0) {
                    let part = |slot: usize| {
                        let at = slot * record_bytes(heads) + record;
                        card.records.view(at, heads * RECORD as usize)
                    };
                    part(from)?.copy_to_async(&part(to)?, side)?;
                }
            }
            rank.marks[lane].recurred.record(Some(side))?;
        }
        Ok(())
    }

    /// Queue the rest of a layer: a sparse layer's cache rows and attention, the experts of all lanes, and what the owners take
    /// back.
    fn experts(&mut self, cards: &[WideCard<'_>], id: usize, cut: &Cut) -> Result<(), EngineError> {
        let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
        let lanes = 0..cut.lanes.len();
        for lane in lanes.clone() {
            for (index, card) in cards.iter().enumerate() {
                if sparse {
                    self.hold(index, |marks| &marks[lane].arrived)?;
                }
                let rank = &mut self.ranks[index];
                if sparse {
                    let layer = card.layers.get(id).ok_or_else(invalid)?;
                    let WideMixer::Sparse { number } = layer.mixer else {
                        return Err(invalid());
                    };
                    let cache = CachePlanes::of(card.cache, [number, SPARSE])?;
                    let planes = rank.at.at(lane, rank.at.packets);
                    let planes = rank.room.view(planes, cut.rows(lane) * PLANES)?;
                    rank.owner.attend(lane, &planes, &cache)?;
                }
                if branch != 2 {
                    rank.marks[lane].summed.record(None)?;
                }
            }
        }
        if branch == 2 {
            for (index, (rank, card)) in self.ranks.iter().zip(cards).enumerate() {
                let layer = card.layers.get(id).ok_or_else(invalid)?;
                let experts = layer.experts.as_ref().ok_or_else(invalid)?;
                for lane in lanes.clone() {
                    self.hold(index, |marks| &marks[lane].named)?;
                }
                rank.share_experts(experts, cut, lanes.clone())?;
            }
        }
        lanes
            .into_iter()
            .try_for_each(|lane| self.give_back(id, lane, cut))
    }

    /// Queue on every card's copies what its shares have for the rows of every owner.
    fn give_back(&self, id: usize, lane: usize, cut: &Cut) -> Result<(), EngineError> {
        let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
        // the attention's answers are the owner's own work
        if sparse && branch != 2 {
            return Ok(());
        }
        for (index, peer) in self.ranks.iter().enumerate() {
            let (copies, marks) = (&peer.copies[lane], &peer.marks[lane]);
            let at = |place: usize| peer.at.at(lane, place);
            if !sparse {
                copies.wait_event(&marks.recurred)?;
            }
            if branch == 2 {
                copies.wait_event(&marks.summed)?;
            }
            for to in self.around(index) {
                let own = cut.own(lane, to);
                if own.is_empty() {
                    continue;
                }
                let owner = &self.ranks[to].owner;
                if !sparse {
                    let row = peer.share.heads.len() * ANSWER as usize;
                    let to = owner.answers(lane, index)?;
                    let from = at(peer.at.answers) + own.start * row;
                    let from = peer.room.alias(from, to.len())?;
                    to.copy_from_async(&from, to.len(), copies)?;
                }
                for part in 0..if branch == 2 {
                    peer.share.units.len()
                } else {
                    0
                } {
                    let place = peer.share.first_part + part;
                    #[cfg(test)]
                    let place = self.order[place];
                    let to = owner.sums(lane, place)?;
                    let from = part * cut.rows(lane) + own.start;
                    let from = peer.room.alias(at(peer.at.sums) + from * LINE, to.len())?;
                    to.copy_from_async(&from, to.len(), copies)?;
                }
                marks.returned[to].record(Some(copies))?;
            }
        }
        Ok(())
    }

    /// Give the seats of the rows that met no number a state of none, so that no later row of theirs has a word.
    fn poison(
        &mut self,
        cards: &[WideCard<'_>],
        (runs, lengths): (&[WideRun<'_>], &[usize]),
        cut: &Cut,
    ) -> Result<(), EngineError> {
        let bytes = self
            .ranks
            .iter()
            .map(|rank| record_bytes(rank.share.heads.len()));
        let bytes: Vec<_> = bytes.collect();
        for (index, rank) in self.ranks.iter_mut().enumerate() {
            for (lane, rows) in cut.lanes.iter().enumerate() {
                let raised = rank.owner.faults(lane)?;
                for (run, own, first) in inside(lengths, &rows[index]) {
                    if !raised[first..first + own.len()].contains(&true) {
                        continue;
                    }
                    let kept = runs[run].keeps.map(|(_, slot)| slot);
                    for (card, &bytes) in cards.iter().zip(&bytes) {
                        for slot in kept.into_iter().chain([runs[run].to]) {
                            card.records.view(slot * bytes, bytes)?.fill(0xff)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

impl WideRank {
    /// Queue on `copies`, a stream of the card that has `source`, its copy to a place of this card's room.
    fn take(&self, at: usize, source: &DeviceBuffer, copies: &Stream) -> Result<(), EngineError> {
        let to = self.room.alias(at, source.len())?;
        Ok(to.copy_from_async(source, source.len(), copies)?)
    }

    /// Queue the lists of the pass's picks, the products of the card's hidden units of every one, and the sum of each row's picks
    /// by part.
    fn share_experts(
        &self,
        experts: &WideExperts,
        cut: &Cut,
        lanes: Range<usize>,
    ) -> Result<(), EngineError> {
        let base = cut.first(lanes.start);
        let (at, lists, units) = (&self.at, self.lists, widest(&self.share));
        let rows = lanes.clone().map(|lane| cut.rows(lane)).sum::<usize>();
        let count = rows * PICKED;
        let parts = self.share.units.len();
        let view = |from: usize, bytes: usize| self.room.view(from, bytes);
        let to_end = |from: usize, end: usize| self.room.view(from, end - from);
        let heads = view(at.heads + base * NANO_PACKET_HEAD, rows * NANO_PACKET_HEAD)?;
        let marks = view(at.marks, LIST_MARKS)?;
        let starts = view(at.starts, LIST_STARTS)?;
        let all_lists = view(0, (parts + 1) * at.list)?;
        let activated = int8_row_bytes(units);
        let activations = view(at.activations, count * activated)?;
        let lines = view(at.lines, count * LINE)?;

        let [(up, up_matrix), (down, down_matrix)] = [&self.programs.up, &self.programs.down];
        let shapes = [[LATENT, units], [units, LATENT]].map(|shape| shape.map(|n| n as u32));
        let bytes = |matrix: &Int8Matrix, [columns, rows]: [u32; 2]| {
            let stride = matrix.weights.stride(columns).ok_or_else(invalid)?;
            Ok::<_, EngineError>(Arg::U32(stride * rows))
        };
        let words = |words: &[usize]| {
            let words = words.iter().map(|&n| Arg::U32(n as u32));
            words.collect::<Vec<_>>()
        };
        let (chunks, most) = (NanoLists::chunks(rows), lists.most(rows));
        let mut tiles = vec![
            Arg::View(&heads),
            Arg::View(&marks),
            Arg::View(&starts),
            Arg::View(&all_lists),
        ];
        tiles.extend(words(&[at.list, chunks]));
        tiles.push(bytes(up_matrix, shapes[0])?);
        tiles.push(bytes(down_matrix, shapes[1])?);
        tiles.extend(words(&[
            at.codes + base * CODED,
            at.activations,
            CODED,
            activated,
        ]));
        let mut first = vec![Arg::View(&heads), Arg::View(&marks)];
        first.extend(words(&[rows]));
        let mut order = vec![Arg::View(&marks), Arg::View(&starts), Arg::View(&all_lists)];
        order.extend(words(&[at.list, chunks, most]));
        for ((step, program), args) in ListStep::ALL
            .into_iter()
            .zip(&self.programs.lists)
            .zip([first, order, tiles])
        {
            let grid = NanoLists::grid(step, rows).ok_or_else(invalid)?;
            program.launch(&grid, &args, None).map_err(error)?;
        }

        let grid = |matrix: &Int8Matrix, shape, out| {
            int8_picks_grid(*matrix, shape, out, most).ok_or_else(invalid)
        };
        let grids = [
            grid(up_matrix, shapes[0], Int8Out::Activated)?,
            grid(down_matrix, shapes[1], Int8Out::Plain)?,
        ];
        for part in 0..parts {
            let input = to_end(part * at.list, at.codes + (base + rows) * CODED)?;
            let args = [
                Arg::U64(experts.units),
                Arg::View(&input),
                Arg::View(&activations),
                Arg::U32(units as u32),
            ];
            up.launch(&grids[0], &args, None).map_err(error)?;
            let input = to_end(parts * at.list, at.activations + activations.len())?;
            let answers = *experts.answers.get(part).ok_or_else(invalid)?;
            let args = [
                Arg::U64(answers),
                Arg::View(&input),
                Arg::View(&lines),
                Arg::U32(LATENT as u32),
            ];
            down.launch(&grids[1], &args, None).map_err(error)?;
            for lane in lanes.clone() {
                let (first, rows) = (cut.first(lane), cut.rows(lane));
                let heads = at.heads + first * NANO_PACKET_HEAD;
                let heads = view(heads, rows * NANO_PACKET_HEAD)?;
                let sums = at.at(lane, at.sums) + part * rows * LINE;
                let sums = view(sums, rows * LINE)?;
                let views = [&heads, &lines, &sums];
                let grid = nano_latent_share_grid(views.map(|view| view.len()));
                let program = &self.programs.sum;
                let grid = grid.ok_or_else(invalid)?;
                let queued = program.launch(&grid, &views.map(Arg::View), None);
                queued.map_err(error)?;
                if part + 1 == parts {
                    self.marks[lane].summed.record(None)?;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emitter::kernels::nemochonk::lists::LISTED_ROWS;

    /// The parts of a lane lie one behind another, and what the lanes share behind them all.
    #[test]
    fn a_cards_room_has_every_part() {
        for ranks in 1..=4 {
            let shares = NanoPassShares::equal(ranks).unwrap();
            for share in shares.ranks() {
                let rows = NanoOwner::rows(ranks) * ranks;
                let lists = NanoLists {
                    parts: share.units.len() as u32,
                    tokens: 64,
                };
                assert!(LANES * rows <= LISTED_ROWS);
                let at = Places::of(rows, share, lists);
                let starts = [at.packets, at.answers, at.sums, at.runs, at.lane];
                assert!(starts.windows(2).all(|two| two[0] < two[1]));
                let starts = [
                    at.list * share.units.len(),
                    at.marks,
                    at.starts,
                    at.lanes,
                    at.at(LANES, 0),
                    at.codes,
                    at.activations,
                    at.lines,
                ];
                assert!(starts.windows(2).all(|two| two[0] < two[1]));
                assert!(at.at(LANES, 0) <= at.heads);
                assert_eq!(at.lines + LANES * rows * PICKED * LINE, at.bytes);
                // a descriptor names its rows in 32 bits
                assert!(u32::try_from(at.bytes).is_ok(), "{ranks}: {}", at.bytes);
            }
        }
    }

    /// Rows and places that both go on are one stretch, and a gap in either begins another.
    #[test]
    fn neighbouring_readouts_leave_together() {
        let left = [(3, 1), (4, 2), (5, 3), (6, 7), (8, 8), (9, 9), (10, 1)];
        let left = left.map(|(row, place)| (row, place * READOUT));
        let expected = [(3..6, 1), (6..7, 7), (8..10, 8), (10..11, 1)];
        let expected = expected.map(|(rows, place)| (rows, place * READOUT));
        assert_eq!(stretches(left), expected);
        assert!(stretches([]).is_empty());
    }

    /// The parts of the runs inside consecutive ranges are all of their rows once.
    #[test]
    fn a_range_has_its_part_of_every_run() {
        let runs = [5, 1, 300, 7];
        let mut seen = vec![Vec::new(); runs.len()];
        for rows in [0..3, 3..6, 6..200, 200..200, 200..313] {
            let mut end = 0;
            for (run, own, first) in inside(&runs, &rows) {
                assert_eq!(first, end);
                end += own.len();
                seen[run].extend(own);
            }
            assert_eq!(end, rows.len());
        }
        for (own, rows) in seen.into_iter().zip(runs) {
            assert!(own.into_iter().eq(0..rows));
        }
    }
}
