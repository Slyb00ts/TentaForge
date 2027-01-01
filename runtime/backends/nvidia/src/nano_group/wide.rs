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
//! **A layer of a lane** goes: the owners' picks and fronts, the first exchange (the picks with the coded latent rows, then the
//! coded rows and the rates that the heads read, or the cache rows of a sparse layer), the shares, the second exchange (what the
//! heads answer, and a line a part of the hidden units), and the owners' backs, which are queued with the fronts of the next layer. The experts take the rows of
//! all lanes in one launch, whose tiles are fuller so, and every card lists them for itself from the picks. So no number comes back
//! to the host before a pass ends: it queues a pass a few layers ahead of the cards. Picks by the owner, lists on every card and one
//! launch for both lanes are QEngine's ideas as well. The recurrence of a card's few heads waits for its
//! own results and leaves the card nearly idle, so it runs on a stream beside the experts. A card pulls what it needs from one
//! peer after another, on a stream of its own.
//!
//! **A sparse layer's rows read the whole cache of their seats**, of which a card keeps its own positions alone, so the cards fill a
//! room with that layer while the layers in front of it run ([`super::gather`]).
//!
//! **Every card has a thread that queues its part** ([`QueueCrew`]), and all of them read the pass ([`Pass`]) and what a card shows
//! the others ([`Desk`]). They meet in front of every layer, so an event is never recorded anew while somebody's wait for its last
//! record is still to be queued; inside a layer a thread waits until the others have queued what they hand it.
//!
//! **Bits.** The sums cross in FP32 and an owner adds them in the order of the hidden units, so a row has the same bits in any
//! lane, on any owner and beside any other rows, and on one, two and four cards.

use super::crew::{QueueCrew, Steps};
use super::error;
use super::gather::{self, Gather, LayerRoom, PassSeat, Prefix, Rooms};
use super::head::GroupHead;
use super::load::Embeddings;
use super::places::{LATENT, Layer, Matrix, Mixer, WIDTH, record_bytes};
use crate::driver::{
    Arg, Card, DeviceBuffer, DriverError, Event, LoadedKernel, ModuleMap, PinnedBuffer, Stream,
    StreamKind,
};
use crate::emitter::kernels::nano_chain::TileKind;
use crate::emitter::kernels::nemochonk::block::heads::{
    ANSWER, CONSTANTS, PAST, PLANE_ROW, RATES, RECORD, nano_history_heads, nano_history_heads_grid,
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
use crate::nano_arena::{
    HEAD_INPUTS, LANES, NanoHeadPlanes, NanoOwner, NanoRooms, PLANES, READOUT,
};
use crate::nano_attention::SeatRun;
use crate::nano_seats::NanoSeatPlaces;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tenta_core_types::ContentHash;
use tenta_execution_artifact::{ManifestTensorDescriptor, nemochonk_branches};
use tenta_schedule::nemochonk::{BlockTimes, Clock, WalkRows};
use tenta_tensor_parallel::nemochonk::NanoRankLayout;
use tenta_tensor_parallel::nemochonk::pass::{NanoPassShare, NanoPassShares};

/// The threads that read the embeddings of one card's rows, and the rows that are not worth another thread.
const EMBEDDERS: usize = 4;
const EMBEDDED: usize = 64;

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

/// What a thread says in a layer: that it stands in front of it, by the first one that the pass goes on or stops there, and that it
/// has queued what a lane's rows need of it.
#[derive(Clone, Copy)]
enum Said {
    Ready,
    Decided,
    Brought(usize),
}

impl Said {
    /// The number of a layer's step, the first of which is one.
    const fn of(self, id: usize) -> usize {
        let step = match self {
            Self::Ready => 1,
            Self::Decided => 2,
            Self::Brought(lane) => 3 + lane,
        };
        id * (2 + LANES) + step
    }
}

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

/// What a card's thread leaves of a call: the layer that the pass stopped in front of, or none behind its end, and from the
/// first thread the times of the layers and when the last one was done.
struct Walked {
    stopped: Option<usize>,
    timed: Option<(BlockTimes, Instant)>,
}

/// One where the pass leaves readouts for the head, which takes longer behind the last layer, and zero where it leaves none.
fn scored(head: Option<&GroupHead>, runs: &[WideRun]) -> usize {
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
    /// The card's rows of the queries, keys and values, the constants of its heads and their place in a seat's record.
    Heads {
        inputs: [u64; 3],
        constants: u64,
        record: usize,
    },
    /// The layer's number among the sparse ones.
    Sparse { number: usize },
}

impl WideMixer {
    /// The number of a sparse layer.
    const fn number(&self) -> Option<usize> {
        match self {
            Self::Heads { .. } => None,
            Self::Sparse { number } => Some(*number),
        }
    }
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
        let of_fp4 = |own: &Matrix| own.kind == TileKind::Fp4;
        let experts = match layer.feed.as_ref().and_then(|feed| feed.routed.as_ref()) {
            None => None,
            Some(own) if [&own.units].into_iter().chain(&own.answers).all(of_fp4) => {
                Some(WideExperts {
                    units: own.units.at,
                    answers: own.answers.iter().map(|part| part.at).collect(),
                })
            }
            Some(_) => return None,
        };
        let mixer = match layer.mixer {
            Mixer::Heads {
                ref inputs,
                constants,
                record,
                ..
            } => WideMixer::Heads {
                inputs: std::array::from_fn(|i| inputs[i].at),
                constants,
                record,
            },
            Mixer::Sparse { number, .. } => WideMixer::Sparse { number },
        };
        Some(Self { mixer, experts })
    }
}

/// What a card holds in parts, and where its seats lie.
pub(super) struct WideCard {
    pub layers: Arc<[WideLayer]>,
    pub records: DeviceBuffer,
    /// The bytes from one slot of the records to the next.
    pub slot: usize,
    pub cache: DeviceBuffer,
}

/// Consecutive rows of a seat in a pass.
pub(super) struct WideRun {
    pub seat: usize,
    /// The position of its first row.
    pub first: usize,
    pub tokens: Vec<u32>,
    /// The blocks of the seat, those of its last row among them.
    pub blocks: Vec<u32>,
    /// The slot of the state in front of the rows, and the one that takes the state behind them.
    pub from: usize,
    pub to: usize,
    /// The rows whose readouts stay, by their number in the run, and the places of those.
    pub left: Vec<(usize, u64)>,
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
    /// The codes that the heads' planes are made of, or the cache rows of a sparse layer, counted from the start of a lane as what
    /// follows: the rates of all heads, and the planes of the card's own.
    read: usize,
    rates: usize,
    planes: usize,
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
        let read = take(NanoHeadPlanes::codes(rows).max(rows * PLANES));
        let rates = take(rows * RATES);
        let planes = take(rows * heads * PLANE_ROW);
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
            read,
            rates,
            planes,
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
    planes: NanoHeadPlanes,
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
            planes: NanoHeadPlanes::load(card, modules)?,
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
/// what it has handed out of the picks (`named`), of the fronts (`arrived`) and of the shares (`returned`). Every card gets its part
/// of an exchange last from one of the others, so one mark behind all parts holds nobody up.
struct Marks {
    picked: Event,
    front: Event,
    recurred: Event,
    summed: Event,
    named: Event,
    arrived: Event,
    returned: Event,
}

impl Marks {
    fn new(card: &Arc<Card>) -> Result<Self, EngineError> {
        Ok(Self {
            picked: card.create_event()?,
            front: card.create_event()?,
            recurred: card.create_event()?,
            summed: card.create_event()?,
            named: card.create_event()?,
            arrived: card.create_event()?,
            returned: card.create_event()?,
        })
    }
}

/// What the threads of the other cards read of a card: where they put what they hand it, and what they wait for.
struct Desk {
    share: NanoPassShare,
    at: Places,
    room: DeviceBuffer,
    /// The places of its own rows, and the room of the sparse layer that is read next.
    own: Arc<NanoRooms>,
    layer: Arc<LayerRoom>,
    marks: Vec<Marks>,
    /// Where the card stood in front of the last layers that the host has queued and behind them, in front of a layer in the place
    /// of its number among [`ENDS`]. The first thread waits for them.
    ends: Vec<Event>,
}

impl Desk {
    /// Mark where the card stands in front of `layer`.
    fn mark(&self, layer: usize) -> Result<(), DriverError> {
        self.ends[layer % ENDS].record(None)
    }

    /// Queue on `copies`, a stream of the card that has `source`, its copy to a place of this card's room.
    fn take(&self, at: usize, source: &DeviceBuffer, copies: &Stream) -> Result<(), EngineError> {
        let to = self.room.alias(at, source.len())?;
        Ok(to.copy_from_async(source, source.len(), copies)?)
    }
}

/// A card's part of the pass, which its thread has while a pass runs.
struct WideRank {
    /// The stream of each lane that hands to every card what the card has for it, so that no lane waits for what the other one
    /// still computes, and that of its recurrence: a lane waits for the one ahead of it in the same layer, and goes on into the next layer while that one
    /// is behind. The default stream waits for none by itself.
    copies: Vec<Stream>,
    side: Vec<Stream>,
    owner: NanoOwner,
    gather: Gather,
    programs: Programs,
    lists: NanoLists,
    desk: Arc<Desk>,
    /// The embeddings of the card's own rows of each lane.
    embedded: Vec<PinnedBuffer>,
    /// The end of what the host has written for a pass, which the streams of the recurrence do not wait for by themselves.
    placed: Event,
    /// The cut of the pass that it was recorded for.
    opened: Option<Arc<Cut>>,
}

/// The wide pass of a group.
pub(super) struct Wide {
    ranks: Vec<WideRank>,
    desks: Arc<[Arc<Desk>]>,
    crew: QueueCrew<WideRank, Walked>,
    shares: NanoPassShares,
    /// The most rows that a card owns in a lane.
    own: usize,
    /// The memory where the cards gather the caches of a pass's seats.
    rooms: Rooms,
    /// A pass that stopped in front of a layer, with everything of the layers behind it done.
    stands: Option<(Arc<Cut>, usize)>,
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
    pub foretold: Vec<Told>,
    /// The layer that the next pass that comes to it fails in front of, with the layers before it queued.
    #[cfg(test)]
    pub fails: Option<usize>,
    /// What the next pass leaves of every row, where a test asks for it.
    #[cfg(test)]
    pub seen: Option<Seen>,
    /// The card and the layer of the launch that a test has the next pass fail in.
    #[cfg(test)]
    pub refused: Option<[usize; 2]>,
    /// Which of the four numbers that an owner adds each part of the experts' sums is, where a test asks what another order of
    /// the same parts leaves.
    #[cfg(test)]
    pub order: [usize; tenta_tensor_parallel::nemochonk::group::SUM_PARTS],
}

/// A layer, what was foretold of it and what it took.
#[cfg(test)]
pub(super) type Told = (usize, Option<Duration>, Duration);

/// Neighbouring rows of a card whose readouts stay, with their places on every card.
type Kept = (Range<usize>, Vec<DeviceBuffer>);

/// A pass as the threads of all cards read it.
struct Pass {
    cut: Arc<Cut>,
    runs: Vec<WideRun>,
    lengths: Vec<usize>,
    /// The pieces of the runs' seats, a seat a run.
    prefix: Prefix,
    cards: Vec<WideCard>,
    desks: Arc<[Arc<Desk>]>,
    embeddings: Arc<Embeddings>,
    /// The readouts that stay, by lane and card.
    kept: Vec<Vec<Vec<Kept>>>,
    /// The first layer that runs, and one behind the last.
    layers: Range<usize>,
    until: Option<Instant>,
    /// What the layers took in the passes before, and what comes behind the last one of a pass like this.
    times: BlockTimes,
    closing: Duration,
    /// Whether the pass stops in front of the layer that the first thread decided on last.
    stops: AtomicBool,
    #[cfg(test)]
    looks: Looks,
}

impl Pass {
    /// Wait until every card stands in front of layer `mark`, and answer what the layer before it took the slowest.
    fn waited(&self, mark: usize) -> Result<Duration, EngineError> {
        let mut most = 0.0_f32;
        for desk in self.desks.iter() {
            let end = &desk.ends[mark % ENDS];
            end.synchronize()?;
            most = most.max(end.elapsed_ms_since(&desk.ends[(mark - 1) % ENDS])?);
        }
        Ok(Duration::from_secs_f32(most / 1e3))
    }

    /// Wait until every card stands in front of layer `mark`, and tell the clock what the oldest layer that ran took.
    fn ended(&self, mark: usize, clock: &mut Clock) -> Result<(), EngineError> {
        let took = self.waited(mark)?;
        #[cfg(test)]
        {
            let rows = WalkRows::of(self.runs.iter().map(|run| (run.first, run.tokens.len())));
            let told = (mark - 1, self.times.expected(mark - 1, rows), took);
            self.looks.foretold.lock().unwrap().push(told);
        }
        clock.ends(Instant::now(), Some(took));
        Ok(())
    }
}

/// What a test asks of a pass, and what the threads left for it.
#[cfg(test)]
struct Looks {
    order: [usize; tenta_tensor_parallel::nemochonk::group::SUM_PARTS],
    asked: bool,
    refused: Option<[usize; 2]>,
    fails: std::sync::Mutex<Option<usize>>,
    turns: std::sync::Mutex<Vec<std::time::SystemTime>>,
    foretold: std::sync::Mutex<Vec<Told>>,
    seen: std::sync::Mutex<Seen>,
    /// The readouts by lane and card.
    readouts: std::sync::Mutex<std::collections::BTreeMap<[usize; 2], Vec<f32>>>,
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
impl Pass {
    /// Note the picks of a layer's rows and the sums that came back to their owners, whose parts an owner adds in their order. Every
    /// thread has queued the layer, and none goes on before this one does.
    fn see_sums(&self, id: usize) -> Result<(), EngineError> {
        if !self.looks.asked || !matches!(nemochonk_branches(id), Some((_, 2))) {
            return Ok(());
        }
        let mut seen = self.looks.seen.lock().unwrap();
        for (lane, rows) in self.cut.lanes.iter().enumerate() {
            for from in self.desks.iter() {
                from.marks[lane].returned.synchronize()?;
            }
            for (desk, rows) in self
                .desks
                .iter()
                .zip(rows)
                .filter(|(_, own)| !own.is_empty())
            {
                let own = (lane, rows.len());
                let from = desk.own.picks(own)?;
                let mut heads = vec![0; from.len()];
                from.read(&mut heads)?;
                let picks = heads.as_chunks::<NANO_PACKET_HEAD>().0.iter().map(|head| {
                    let names = head.as_chunks::<4>().0;
                    std::array::from_fn(|pick| u32::from_le_bytes(names[PICKED + pick]) as usize)
                });
                seen.picks.entry(id).or_default().extend(picks);
                let mut all = numbers(&desk.own.sums(own, 0)?)?;
                for part in 1..self.desks.iter().map(|desk| desk.share.units.len()).sum() {
                    let own = numbers(&desk.own.sums(own, part)?)?;
                    all.iter_mut().zip(own).for_each(|(sum, own)| *sum += own);
                }
                seen.sums.entry(id).or_default().extend(all);
            }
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
fn kept_in(run: &WideRun, rows: &Range<usize>) -> Option<(usize, usize)> {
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

/// The prompt's copies and side products are ordered explicitly, independently of the legacy stream.
pub(super) fn exchange_stream(card: &Arc<Card>) -> Result<Stream, DriverError> {
    card.create_stream(StreamKind::non_blocking())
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
        let [mut card, mut pinned] = NanoOwner::price(layout, tensors, shares)?;
        let rooms = shares.ranks().iter().map(|share| {
            let lists = NanoLists {
                parts: share.units.len() as u32,
                tokens: Programs::matrix(target).tokens(),
            };
            Places::of(own * ranks, share, lists).bytes as u64
        });
        card.extend(rooms.max());
        card.push(gather::pairs_bytes(seats.window) as u64);
        pinned.extend([(own * 4 * WIDTH) as u64; LANES]);
        Ok([card, pinned])
    }

    /// What the attention of a card works in, [`NanoOwner::work`]: the group's passes of decode rows share the second part.
    pub fn work(ranks: usize, seats: &NanoSeatPlaces) -> [usize; 2] {
        NanoOwner::work(ranks, seats)
    }

    /// Bind the pass over cards that hold a model by `shares`. `works`: where the attention of each card works, [`Self::work`].
    pub fn bind(
        cards: &[Arc<Card>],
        works: Vec<DeviceBuffer>,
        shares: NanoPassShares,
        load: RowsLoad,
        tensors: &[ManifestTensorDescriptor],
        seats: &NanoSeatPlaces,
    ) -> Result<Self, EngineError> {
        let given = [shares.ranks().len(), load.buffers.len(), works.len()];
        if given != [cards.len(); 3] {
            return Err(invalid());
        }
        let own = NanoOwner::rows(cards.len());
        let modules = ModuleMap::new();
        let gathered = Rooms::open(cards, seats.window, !seats.grows)?;
        let mut made = Vec::with_capacity(cards.len());
        let buffers = load.buffers.into_iter().zip(works);
        for (rank, (card, (buffer, work))) in cards.iter().zip(buffers).enumerate() {
            let share = shares.ranks()[rank].clone();
            let units = widest(&share);
            if share.units.iter().any(|part| part.len() != units) {
                return Err(invalid());
            }
            let owner = NanoOwner::bind(
                (&load.layout, &load.address),
                [buffer, work],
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
            let stream = || exchange_stream(card);
            let streams = || (0..LANES).map(|_| stream()).collect::<Result<Vec<_>, _>>();
            let gather = Gather::new(card, (&gathered, rank), stream()?, &modules)?;
            let programs = Programs::load(card, (units, lists), &modules)?;
            let desk = Desk {
                share,
                at,
                room: card.alloc(at.bytes)?,
                own: Arc::clone(owner.rooms()),
                layer: Arc::clone(gather.room()),
                marks: (0..LANES)
                    .map(|_| Marks::new(card))
                    .collect::<Result<_, _>>()?,
                ends: (0..ENDS)
                    .map(|_| card.create_event())
                    .collect::<Result<_, _>>()?,
            };
            made.push(WideRank {
                owner,
                gather,
                programs,
                lists,
                desk: Arc::new(desk),
                embedded: pinned(own * 4 * WIDTH)?,
                placed: card.create_event()?,
                opened: None,
                copies: streams()?,
                side: streams()?,
            });
        }
        Ok(Self {
            desks: made.iter().map(|rank| Arc::clone(&rank.desk)).collect(),
            crew: QueueCrew::new(made.len())?,
            ranks: made,
            shares,
            own,
            rooms: gathered,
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

    /// The room where the cards gather the caches of a pass's seats.
    pub const fn rooms(&self) -> &Rooms {
        &self.rooms
    }

    pub const fn rooms_mut(&mut self) -> &mut Rooms {
        &mut self.rooms
    }

    /// Give the room so many `bytes` of memory on every card, or take what is past them back, which no pass that stopped may
    /// use. `false`: a card has no place for them.
    pub fn size_room(&mut self, bytes: usize) -> Result<bool, EngineError> {
        if bytes >= self.rooms.mapped() {
            return self.rooms.grow(bytes);
        }
        self.rest()?;
        self.rooms.shrink(bytes)?;
        Ok(true)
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

    /// Run the rows of `runs` as one pass, or go on with it, and say whether it came to its end. The state behind each run lies in
    /// its slot then, and a seat with a row that met no number has a state of none. A pass that would last past `until` stops in
    /// front of a layer, at least one layer on, and leaves the cards at rest. The next call names the same runs or follows
    /// [`Self::forget`].
    pub fn pass(
        &mut self,
        (cards, embeddings, head): (Vec<WideCard>, &Arc<Embeddings>, Option<&GroupHead>),
        runs: Vec<WideRun>,
        until: Option<Instant>,
    ) -> Result<bool, EngineError> {
        let lengths: Vec<_> = runs.iter().map(|run| run.tokens.len()).collect();
        let rows = lengths.iter().sum::<usize>();
        let all = 1..=self.most();
        if self.lost
            || cards.len() != self.desks.len()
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
            (Arc::new(Cut { runs, lanes }), 0)
        });
        if cut.lanes.iter().flatten().map(Range::len).sum::<usize>() != rows {
            return Err(invalid());
        }
        let seats = runs.iter().map(|run| PassSeat {
            blocks: &run.blocks,
            rows: run.first..run.first + run.tokens.len(),
        });
        let prefix = Prefix::of(&seats.collect::<Vec<_>>(), cards.len(), self.rooms.blocks())?;
        let layers = cards.first().map_or(0, |card| card.layers.len());
        let closing = scored(head, &runs);
        let pass = Arc::new(Pass {
            kept: match head {
                Some(head) => kept_places(head, (&runs, &lengths), &cut)?,
                None => Vec::new(),
            },
            cut: Arc::clone(&cut),
            runs,
            lengths,
            prefix,
            cards,
            desks: Arc::clone(&self.desks),
            embeddings: Arc::clone(embeddings),
            layers: from..layers,
            until,
            times: self.times,
            closing: self.closing[closing],
            stops: AtomicBool::new(false),
            #[cfg(test)]
            looks: Looks {
                order: self.order,
                asked: self.seen.is_some(),
                refused: self.refused.take(),
                fails: std::sync::Mutex::new(self.fails.take()),
                turns: Default::default(),
                foretold: Default::default(),
                seen: std::sync::Mutex::new(self.seen.take().unwrap_or_default()),
                readouts: Default::default(),
            },
        });
        self.lost = true;
        let ranks = std::mem::take(&mut self.ranks);
        let own = Arc::clone(&pass);
        let walk =
            move |rank: usize, card: &mut WideRank, steps: &Steps| card.walk(rank, &own, steps);
        let (ranks, ran) = self.crew.run(ranks, walk);
        self.ranks = ranks;
        // whatever was queued ends before anybody else uses the cards or their rooms
        let ended = self.rest();
        #[cfg(test)]
        {
            self.fails = pass.looks.fails.lock().unwrap().take();
        }
        let mut ran = ran?;
        ended?;
        self.lost = self.ranks.len() != self.desks.len();
        #[cfg(test)]
        self.looked(&pass);
        let first = ran.first_mut().ok_or_else(invalid)?;
        let (times, closes) = first.timed.take().ok_or_else(invalid)?;
        self.times = times;
        if let Some(layer) = first.stopped {
            self.stands = Some((cut, layer));
            return Ok(false);
        }
        self.poison(&pass)?;
        let took = closes.elapsed();
        #[cfg(test)]
        self.foretold.push((
            layers,
            Some(self.closing[closing]).filter(|told| !told.is_zero()),
            took,
        ));
        self.closing[closing] = took;
        Ok(true)
    }

    /// Take what the threads left for a test.
    #[cfg(test)]
    fn looked(&mut self, pass: &Pass) {
        if pass.layers.start == 0 {
            self.turns.clear();
            self.foretold.clear();
        }
        self.foretold
            .append(&mut pass.looks.foretold.lock().unwrap());
        self.turns.append(&mut pass.looks.turns.lock().unwrap());
        if !pass.stops.load(Ordering::Relaxed) {
            self.turns.push(std::time::SystemTime::now());
        }
        if pass.looks.asked {
            let mut seen = std::mem::take(&mut *pass.looks.seen.lock().unwrap());
            let readouts = std::mem::take(&mut *pass.looks.readouts.lock().unwrap());
            seen.readouts.extend(readouts.into_values().flatten());
            self.seen = Some(seen);
        }
    }

    /// Wait for everything that a pass has queued on any card, also behind one that fails.
    fn rest(&self) -> Result<(), DriverError> {
        let mut ended = Ok(());
        for rank in &self.ranks {
            // the card's own wait leaves out the streams that its default stream does not wait for
            for stream in rank.copies.iter().chain(&rank.side) {
                ended = ended.and(stream.synchronize());
            }
            ended = ended.and(rank.gather.synchronize());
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

    /// Give the seats of the rows that met no number a state of none, so that no later row of theirs has a word.
    fn poison(&mut self, pass: &Pass) -> Result<(), EngineError> {
        let bytes = self.desks.iter();
        let bytes: Vec<_> = bytes
            .map(|desk| record_bytes(desk.share.heads.len()))
            .collect();
        for (index, rank) in self.ranks.iter_mut().enumerate() {
            for (lane, rows) in pass.cut.lanes.iter().enumerate() {
                let raised = rank.owner.faults(lane)?;
                for (run, own, first) in inside(&pass.lengths, &rows[index]) {
                    if !raised[first..first + own.len()].contains(&true) {
                        continue;
                    }
                    let run = &pass.runs[run];
                    let kept = run.keeps.map(|(_, slot)| slot);
                    for (card, &bytes) in pass.cards.iter().zip(&bytes) {
                        for slot in kept.into_iter().chain([run.to]) {
                            card.records.view(slot * card.slot, bytes)?.fill(0xff)?;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// The readouts of a pass that stay, by lane and card, and their places on every card, each stretch as one.
fn kept_places(
    head: &GroupHead,
    (runs, lengths): (&[WideRun], &[usize]),
    cut: &Cut,
) -> Result<Vec<Vec<Vec<Kept>>>, EngineError> {
    let own = |rows: &Range<usize>| {
        let mut left = Vec::new();
        for (run, own, first) in inside(lengths, rows) {
            let kept = runs[run].left.iter();
            let kept = kept.filter(|(row, _)| own.contains(row));
            left.extend(kept.map(|&(row, place)| (first + row - own.start, place)));
        }
        let stretches = stretches(left).into_iter().map(|(rows, place)| {
            let cards = 0..cut.lanes[0].len();
            let places = cards.map(|card| head.places(card, place, rows.len()));
            Ok((rows.clone(), places.collect::<Result<Vec<_>, _>>()?))
        });
        stretches.collect::<Result<Vec<_>, EngineError>>()
    };
    let lanes = cut.lanes.iter();
    lanes.map(|lane| lane.iter().map(own).collect()).collect()
}

/// The `count` cards in the order in which `rank` hands them their rows, so that no two hand to one at once.
fn around(rank: usize, count: usize) -> impl Iterator<Item = usize> {
    (0..count).map(move |step| (rank + step) % count)
}

impl WideRank {
    /// Queue the card's part of a pass, the card `own` of the group. Where the pass stops every card stops in front of the same
    /// layer, because each hands the others what they go on with. The first card's thread keeps the clock for all of them. Behind
    /// the last layer the readouts leave, which it keeps time for ([`Wide::closing`]).
    fn walk(&mut self, own: usize, pass: &Pass, steps: &Steps) -> Result<Walked, EngineError> {
        let begins = Instant::now();
        // A copy, because every thread reads the pass.
        let mut times = pass.times;
        let rows = WalkRows::of(pass.runs.iter().map(|run| (run.first, run.tokens.len())));
        let mut clock = (own == 0).then(|| Clock::begins(pass.until, rows, &mut times, begins));
        let from = pass.layers.start;
        // in front of what opens a pass: whoever waits for the first layer waits for that too
        self.desk.mark(from)?;
        if from == 0 {
            self.open(own, pass)?;
        }
        let lanes = 0..pass.cut.lanes.len();
        let mut stopped = None;
        for id in pass.layers.clone() {
            if Self::meet(own, pass, id, clock.as_mut(), steps)? {
                stopped = Some(id);
                break;
            }
            self.gather(own, pass, id)?;
            let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
            for lane in lanes.clone() {
                if id == 0 {
                    self.embed(own, pass, lane)?;
                }
                #[cfg(test)]
                if pass.looks.refused == Some([own, id]) {
                    return Err("a launch that a test refused".into());
                }
                if self.owner.own(lane) > 0 {
                    self.turn(pass, id, lane)?;
                    self.bring(own, pass, id, lane)?;
                }
                steps.end(own, Said::Brought(lane).of(id));
                if !sparse {
                    steps.all(Said::Brought(lane).of(id))?;
                    self.recur(own, pass, id, lane)?;
                }
            }
            if sparse || branch == 2 {
                steps.all(Said::Brought(lanes.end - 1).of(id))?;
            }
            self.experts(own, pass, id)?;
            self.desk.mark(id + 1)?;
        }
        // the others have queued what they hand back of the last layer
        let lanes = if stopped.is_some() {
            0..0
        } else {
            Self::meet(own, pass, pass.layers.end, None, steps)?;
            lanes
        };
        // (the readouts of an ended pass are queued before anybody waits for its last layer)
        for lane in lanes.filter(|&lane| !pass.cut.lanes[lane][own].is_empty()) {
            self.hold(pass, |marks| &marks[lane].returned)?;
            self.owner.back(lane, pass.layers.end - 1)?;
            self.owner.end()?;
            #[cfg(test)]
            if pass.looks.asked {
                self.owner.card().synchronize()?;
                let own_rows = self.owner.readouts(lane, 0..self.owner.own(lane))?;
                let mut readouts = pass.looks.readouts.lock().unwrap();
                readouts.insert([lane, own], numbers(&own_rows)?);
            }
            if let Some(kept) = pass.kept.get(lane) {
                self.hand_out_readouts(own, lane, &kept[own])?;
            }
        }
        if let Some(clock) = &mut clock {
            while let Some(mark) = clock.oldest() {
                pass.ended(mark, clock)?;
            }
        }
        let timed = clock.is_some().then(Instant::now);
        Ok(Walked {
            stopped,
            timed: timed.map(|done| (times, done)),
        })
    }

    /// Meet the threads of the other cards in front of a layer, which have then queued everything of the one ahead. The first one
    /// says for all of them whether the pass stops there. It has a `clock` in front of every layer, and none behind the last one.
    fn meet(
        own: usize,
        pass: &Pass,
        id: usize,
        clock: Option<&mut Clock>,
        steps: &Steps,
    ) -> Result<bool, EngineError> {
        steps.end(own, Said::Ready.of(id));
        if own > 0 {
            steps.wait(0, Said::Decided.of(id))?;
            return Ok(pass.stops.load(Ordering::Relaxed));
        }
        steps.all(Said::Ready.of(id))?;
        #[cfg(test)]
        if id > pass.layers.start {
            pass.see_sums(id - 1)?;
        }
        let mut stops = false;
        if let Some(clock) = clock {
            while let Some(mark) = clock.awaited(id) {
                pass.ended(mark, clock)?;
            }
            if id + 1 == pass.layers.end {
                clock.closes_in(pass.closing);
            }
            stops = !clock.holds(id, id == pass.layers.start);
            if !stops {
                #[cfg(test)]
                {
                    let mut turns = pass.looks.turns.lock().unwrap();
                    turns.push(std::time::SystemTime::now());
                    let mut fails = pass.looks.fails.lock().unwrap();
                    if fails.take_if(|layer| *layer == id).is_some() {
                        return Err("a layer that fails".into());
                    }
                }
                clock.runs(id, id + 1);
            }
        }
        pass.stops.store(stops, Ordering::Relaxed);
        steps.end(own, Said::Decided.of(id));
        Ok(stops)
    }

    /// Place the runs of the pass: what the attention reads of them, their states and the lists of their rows.
    fn open(&mut self, own: usize, pass: &Pass) -> Result<(), EngineError> {
        let (runs, lengths, cut) = (&pass.runs, &pass.lengths, &pass.cut);
        let WideCard {
            records,
            slot: stride,
            ..
        } = &pass.cards[own];
        let seats = |rows: &Range<usize>| {
            let own = inside(lengths, rows).into_iter();
            own.map(|(run, rows, _)| SeatRun {
                seat: runs[run].seat,
                first: runs[run].first + rows.start,
                rows: rows.len(),
            })
            .collect::<Vec<_>>()
        };
        let lanes = cut.lanes.iter();
        let lanes: Vec<Vec<_>> = lanes.map(|lane| lane.iter().map(seats).collect()).collect();
        let desk = &self.desk;
        let bytes = record_bytes(desk.share.heads.len());
        self.opened = None;
        let seats = runs.iter().map(|run| run.seat).zip(&pass.prefix.names);
        let blocks = pass.prefix.blocks(pass.cards.len());
        self.owner.open(&lanes, seats, blocks)?;
        self.gather.open(&pass.prefix)?;
        for run in runs.iter().filter(|run| run.from != run.to) {
            let slot = |slot: usize| records.view(slot * stride, bytes);
            slot(run.from)?.copy_to_async(&slot(run.to)?, &self.side[0])?;
        }
        for (lane, own) in cut.lanes.iter().enumerate() {
            let own = inside(lengths, &whole(own));
            let table = [false, true].into_iter().flat_map(|behind| {
                own.iter().flat_map(move |(run, rows, at)| {
                    let record = records.address() + (runs[*run].to * stride) as u64;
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
            let place = desk.at.at(lane, desk.at.runs);
            desk.room.view(place, table.len())?.write(&table)?;
        }
        // a card without rows of its own has nothing else behind which its recurrence finds the tables written
        self.placed.record(None)?;
        for side in &self.side {
            side.wait_event(&self.placed)?;
        }
        self.opened = Some(Arc::clone(cut));
        Ok(())
    }

    /// Queue what the others read of the card's cache in the next sparse layer, once the last one is done with the rooms: in front of the
    /// first layer of a pass and of the one behind each sparse layer. A pass that goes on finds the rooms as it left them.
    fn gather(&self, own: usize, pass: &Pass, id: usize) -> Result<(), EngineError> {
        let sparse = |id: usize| matches!(nemochonk_branches(id), Some((true, _)));
        let card = &pass.cards[own];
        let mut behind = card.layers.iter().skip(id);
        if id > 0 && !sparse(id - 1) {
            return Ok(());
        }
        let Some(number) = behind.find_map(|layer| layer.mixer.number()) else {
            return Ok(());
        };
        let rooms = around(own, pass.desks.len()).map(|to| &*pass.desks[to].layer);
        self.gather
            .bring(own, &pass.prefix, (&card.cache, number), rooms)
    }

    /// Bring the embeddings of the card's rows of a lane.
    fn embed(&mut self, own: usize, pass: &Pass, lane: usize) -> Result<(), EngineError> {
        let rows = inside(&pass.lengths, &pass.cut.lanes[lane][own]).into_iter();
        let tokens = rows.flat_map(|(run, rows, _)| pass.runs[run].tokens[rows].iter().copied());
        let tokens: Vec<_> = tokens.collect();
        if tokens.is_empty() {
            return Ok(());
        }
        let bytes = tokens.len() * 4 * WIDTH;
        let to = &mut self.embedded[lane].as_mut_slice()[..bytes];
        let part = tokens.len().div_ceil(EMBEDDERS).max(EMBEDDED);
        let embeddings = &pass.embeddings;
        // the card waits for these rows, so several threads read many of them
        std::thread::scope(|scope| {
            let mut parts = tokens.chunks(part).zip(to.chunks_mut(part * 4 * WIDTH));
            let first = parts.next();
            let work = parts.map(|(tokens, to)| scope.spawn(|| embeddings.rows(tokens, to)));
            let work: Vec<_> = work.collect();
            let first = first.map_or(Ok(()), |(tokens, to)| embeddings.rows(tokens, to));
            work.into_iter().fold(first, |ended, own| {
                let own = own.join();
                ended.and(own.unwrap_or_else(|_| Err("a lost Nano embedding".into())))
            })
        })?;
        // they lie where the lane ahead has its rows until its front is done
        let (copies, marks) = (&self.copies[lane], &self.desk.marks[lane]);
        marks.front.record(None)?;
        copies.wait_event(&marks.front)?;
        let to = self.owner.embedded(lane)?;
        to.write_async(&self.embedded[lane], 0, copies)?;
        marks.arrived.record(Some(copies))?;
        Ok(marks.arrived.hold_default_of(self.owner.card())?)
    }

    /// Queue the back of the layer ahead and the front of this one for the card's rows of a lane.
    fn turn(&mut self, pass: &Pass, id: usize, lane: usize) -> Result<(), EngineError> {
        if id > 0 {
            self.hold(pass, |marks| &marks[lane].returned)?;
        }
        let marks = &self.desk.marks[lane];
        if unread(id) {
            // the next front lies where the planes lie that the others are handed
            marks.arrived.hold_default_of(self.owner.card())?;
        }
        if id == 0 {
            self.owner.begin(lane)?;
        } else {
            self.owner.back(lane, id - 1)?;
        }
        if matches!(nemochonk_branches(id), Some((_, 2))) {
            self.owner.route(lane, id)?;
            marks.picked.record(None)?;
        }
        self.owner.front(lane, id)?;
        Ok(marks.front.record(None)?)
    }

    /// Queue what the shares of all cards need of the card's own rows of a lane, first what the experts read where the layer has
    /// any. A card hands its rows out as soon as it has them, to one card after another: a card serves one copy at a time, so cards
    /// that fetch their rows wait for one another in a chain where one of them is late.
    fn bring(&self, own: usize, pass: &Pass, id: usize, lane: usize) -> Result<(), EngineError> {
        let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
        let rows = pass.cut.own(lane, own);
        let (copies, marks) = (&self.copies[lane], &self.desk.marks[lane]);
        let cards = pass.desks.len();
        if branch == 2 {
            copies.wait_event(&marks.picked)?;
            let (codes, heads) = (self.owner.codes(lane)?, self.owner.picks(lane)?);
            let first = pass.cut.first(lane) + rows.start;
            for to in around(own, cards) {
                let desk = &pass.desks[to];
                desk.take(desk.at.codes + first * CODED, &codes, copies)?;
                desk.take(desk.at.heads + first * NANO_PACKET_HEAD, &heads, copies)?;
            }
            marks.named.record(Some(copies))?;
        }
        copies.wait_event(&marks.front)?;
        for to in around(own, cards) {
            let desk = &pass.desks[to];
            if unread(id) {
                copies.wait_peer_event(&desk.marks[lane].summed)?;
            }
            let at = |place: usize, row: usize| desk.at.at(lane, place) + rows.start * row;
            if sparse {
                desk.take(at(desk.at.read, PLANES), &self.owner.planes(lane)?, copies)?;
            } else {
                let [codes, rates] = self.owner.inputs(lane)?;
                desk.take(at(desk.at.read, HEAD_INPUTS[0]), &codes, copies)?;
                desk.take(at(desk.at.rates, HEAD_INPUTS[1]), &rates, copies)?;
            }
        }
        Ok(marks.arrived.record(Some(copies))?)
    }

    /// Make the default stream of the card wait for what every card hands it.
    fn hold(&self, pass: &Pass, mark: impl Fn(&[Marks]) -> &Event) -> Result<(), EngineError> {
        for from in pass.desks.iter() {
            mark(&from.marks).hold_default_of(self.owner.card())?;
        }
        Ok(())
    }

    /// Queue the planes and the recurrence of the card's heads over the rows of a lane, beside what the default stream runs. A state that is kept
    /// is copied where its last row ends, and the rows behind it follow as a launch of their own.
    fn recur(&self, own: usize, pass: &Pass, id: usize, lane: usize) -> Result<(), EngineError> {
        let (card, cut, desk) = (&pass.cards[own], &pass.cut, &self.desk);
        // on every card, with rows or without, the streams wait for what this very pass has written
        if !self
            .opened
            .as_ref()
            .is_some_and(|own| Arc::ptr_eq(own, cut))
        {
            return Err(invalid());
        }
        let layer = card.layers.get(id).ok_or_else(invalid)?;
        let WideMixer::Heads {
            inputs,
            constants,
            record,
        } = layer.mixer
        else {
            return Err(invalid());
        };
        let rows = cut.rows(lane);
        let kept = inside(&pass.lengths, &whole(&cut.lanes[lane])).into_iter();
        let kept = kept.filter_map(|(run, rows, _)| {
            let run = &pass.runs[run];
            kept_in(run, &rows).map(|(_, slot)| (run.to, slot))
        });
        let kept: Vec<_> = kept.collect();
        let heads = desk.share.heads.len();
        let at = |place: usize| desk.at.at(lane, place);
        let codes = desk
            .room
            .view(at(desk.at.read), NanoHeadPlanes::codes(rows))?;
        // the rates of the heads in front of the card's are not its own
        let ahead = 4 * desk.share.heads.start;
        let rates = desk
            .room
            .view(at(desk.at.rates) + ahead, rows * RATES - ahead)?;
        let planes_at = at(desk.at.planes);
        let planes = desk.room.view(planes_at, rows * heads * PLANE_ROW)?;
        let answers = rows * heads * ANSWER as usize;
        let answers = desk.room.view(at(desk.at.answers), answers)?;
        let table = cut.runs[lane] * RUN;
        let side = &self.side[lane];
        for from in pass.desks.iter() {
            side.wait_peer_event(&from.marks[lane].arrived)?;
        }
        // the planes wait for no other lane
        let mut end = planes_at;
        for (weights, width) in inputs.into_iter().zip([128, 3 * 128, 3 * 64]) {
            let bytes = 2 * width * heads * rows;
            let to = desk.room.view(end, bytes)?;
            let own = [width * heads, rows];
            let products = &self.programs.planes;
            products.queue(weights, [&codes, &to], own, side)?;
            end += bytes;
        }
        // the first lane follows its own stream, where the states' copies are
        if let Some(ahead) = lane.checked_sub(1) {
            side.wait_event(&desk.marks[ahead].recurred)?;
        }
        let state = record as u64;
        let history = Arg::U64(state + u64::from(PAST));
        for behind in 0..if kept.is_empty() { 1 } else { 2 } {
            let runs = desk.room.view(at(desk.at.runs) + behind * table, table)?;
            let bytes = [
                planes.len(),
                heads * CONSTANTS as usize,
                runs.len(),
                rates.len(),
                answers.len(),
            ];
            let grid = nano_recurrence_heads_grid(rows, heads, bytes).ok_or_else(invalid)?;
            let args = [
                Arg::View(&planes),
                Arg::U64(constants),
                Arg::View(&runs),
                Arg::View(&rates),
                Arg::View(&answers),
                Arg::U32(rows as u32),
                Arg::U64(state),
                history,
            ];
            let program = &self.programs.recurrence;
            program.launch(&grid, &args, Some(side)).map_err(error)?;
            let bytes = [planes.len(), runs.len()];
            let grid = nano_history_heads_grid(rows, heads, bytes).ok_or_else(invalid)?;
            let args = [
                Arg::View(&planes),
                Arg::View(&runs),
                Arg::U32(rows as u32),
                history,
            ];
            let program = &self.programs.history;
            program.launch(&grid, &args, Some(side)).map_err(error)?;
            for &(from, to) in kept.iter().filter(|_| behind == 0) {
                let part = |slot: usize| {
                    let at = slot * card.slot + record;
                    card.records.view(at, heads * RECORD as usize)
                };
                part(from)?.copy_to_async(&part(to)?, side)?;
            }
        }
        Ok(desk.marks[lane].recurred.record(Some(side))?)
    }

    /// Queue the rest of a layer: a sparse layer's cache rows and attention, the experts of all lanes, and what the owners take
    /// back.
    fn experts(&mut self, own: usize, pass: &Pass, id: usize) -> Result<(), EngineError> {
        let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
        let (card, cut) = (&pass.cards[own], &pass.cut);
        let layer = card.layers.get(id).ok_or_else(invalid)?;
        let lanes = 0..cut.lanes.len();
        if sparse {
            let rooms = pass.desks.iter().map(|desk| &*desk.layer);
            self.gather.hold(self.owner.card(), rooms)?;
        }
        for lane in lanes.clone() {
            if sparse {
                self.hold(pass, |marks| &marks[lane].arrived)?;
                let desk = &self.desk;
                let planes = desk.at.at(lane, desk.at.read);
                let planes = desk.room.view(planes, cut.rows(lane) * PLANES)?;
                self.owner.attend(lane, &planes, &self.gather.planes()?)?;
            }
            if branch != 2 {
                self.desk.marks[lane].summed.record(None)?;
            }
        }
        if sparse {
            let number = layer.mixer.number().ok_or_else(invalid)?;
            self.gather.keep(own, &pass.prefix, (&card.cache, number))?;
        }
        if branch == 2 {
            let experts = layer.experts.as_ref().ok_or_else(invalid)?;
            for lane in lanes.clone() {
                self.hold(pass, |marks| &marks[lane].named)?;
            }
            self.share_experts(experts, cut, lanes.clone())?;
        }
        let mut lanes = lanes;
        lanes.try_for_each(|lane| self.give_back(own, pass, id, lane))
    }

    /// Queue what the card's shares have for the rows of every owner.
    fn give_back(
        &self,
        own: usize,
        pass: &Pass,
        id: usize,
        lane: usize,
    ) -> Result<(), EngineError> {
        let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
        // the attention's answers are the owner's own work
        if sparse && branch != 2 {
            return Ok(());
        }
        let desk = &self.desk;
        let (copies, marks) = (&self.copies[lane], &desk.marks[lane]);
        let at = |place: usize| desk.at.at(lane, place);
        if !sparse {
            copies.wait_event(&marks.recurred)?;
        }
        if branch == 2 {
            copies.wait_event(&marks.summed)?;
        }
        for to in around(own, pass.desks.len()) {
            let rows = pass.cut.own(lane, to);
            if rows.is_empty() {
                continue;
            }
            let owner = &pass.desks[to].own;
            let their = (lane, rows.len());
            if !sparse {
                let row = desk.share.heads.len() * ANSWER as usize;
                let to = owner.answers(their, own)?;
                let from = at(desk.at.answers) + rows.start * row;
                let from = desk.room.alias(from, to.len())?;
                to.copy_from_async(&from, to.len(), copies)?;
            }
            let parts = if branch == 2 {
                desk.share.units.len()
            } else {
                0
            };
            for part in 0..parts {
                let place = desk.share.first_part + part;
                #[cfg(test)]
                let place = pass.looks.order[place];
                let to = owner.sums(their, place)?;
                let from = part * pass.cut.rows(lane) + rows.start;
                let from = desk.room.alias(at(desk.at.sums) + from * LINE, to.len())?;
                to.copy_from_async(&from, to.len(), copies)?;
            }
        }
        Ok(marks.returned.record(Some(copies))?)
    }

    /// Queue the copies of the card's readouts of a lane to their places on every card. The other lane's rows come where these lie,
    /// so the default stream waits for the copies.
    fn hand_out_readouts(&self, own: usize, lane: usize, kept: &[Kept]) -> Result<(), EngineError> {
        if kept.is_empty() {
            return Ok(());
        }
        let (copies, marks) = (&self.copies[lane], &self.desk.marks[lane]);
        marks.front.record(None)?;
        copies.wait_event(&marks.front)?;
        for (rows, places) in kept {
            let from = self.owner.readouts(lane, rows.clone())?;
            for to in around(own, places.len()) {
                places[to].copy_from_async(&from, from.len(), copies)?;
            }
        }
        marks.arrived.record(Some(copies))?;
        Ok(marks.arrived.hold_default_of(self.owner.card())?)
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
        let (desk, lists) = (&self.desk, self.lists);
        let (at, room, units) = (&desk.at, &desk.room, widest(&desk.share));
        let rows = lanes.clone().map(|lane| cut.rows(lane)).sum::<usize>();
        let count = rows * PICKED;
        let parts = desk.share.units.len();
        let view = |from: usize, bytes: usize| room.view(from, bytes);
        let to_end = |from: usize, end: usize| room.view(from, end - from);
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
                    desk.marks[lane].summed.record(None)?;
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
                let starts = [
                    at.read, at.rates, at.planes, at.answers, at.sums, at.runs, at.lane,
                ];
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
