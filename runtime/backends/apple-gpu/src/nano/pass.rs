// =============================================================================
// File: nano/pass.rs
// Description: One NemoChonk Nano pass: up to 256 rows of a seat through the forty blocks on one Metal batch, with the
//              host's turns for the routes and for the binary64 sparse attention.
// Example: let seconds = pass::run(device, &parts, arena, &mut room, held, Asked { base, rows, head }, &crew)?;
// =============================================================================

use std::cell::Cell;
use std::rc::Rc;

use tenta_schedule::nemochonk::{Alone, Crew, expert_route, hand_out};

use crate::device::{
    BatchSet, MetalBatch, MetalBuffer, MetalDevice, MetalDispatch, MetalView, MetalViewMut,
};
use crate::error::MetalError;
use crate::kernels::NanoDelta;
use crate::nano_price::{
    BLOCKS, EXPERTS, INDEX, INDEX_SIDES, LIMIT, MODEL_WIDTH, RECURRENT_HEADS, ROUTE_PICKS,
    SIDE_WIDTH, SIDES, STREAMS, VOCABULARY, slot,
};
use crate::refusal::AppleRefusal;

use super::floats;
use super::plan::{
    NanoAttention, NanoBranch, NanoPlace, NanoPlan, Recurrent, RoutedFeed, Sparse, StreamsRead,
    StreamsWrite,
};
use super::products::{Inputs, NanoTiles, Run, pack};
use super::rows::NanoRows;
use super::sparse::{Codes, PAIRS, Past};

/// What [`slot::STATUS`] holds while every number of the pass is finite.
pub(super) const CLEAN: u32 = u32::MAX;

/// The operations of a block that watch for a number that is not finite, in execution order.
const OPERATIONS: [&str; 5] = [
    "attention read",
    "expert read",
    "attention write",
    "feed-forward read",
    "feed-forward write",
];
pub(super) const ATTENTION_READ: usize = 0;
pub(super) const EXPERT_READ: usize = 1;
pub(super) const ATTENTION_WRITE: usize = 2;
pub(super) const FEED_READ: usize = 3;
pub(super) const FEED_WRITE: usize = 4;

/// Fewer rows than this would leave host threads idle, so each one's pairs of heads are attended for apart.
const FEW: usize = 8;

/// The prediction head's place among the blocks a site names, behind the output head's.
pub(super) const DRAFTING: usize = BLOCKS + 1;

pub(super) const fn site(block: usize, operation: usize) -> u32 {
    (block * 8 + operation) as u32
}

/// The operation a site stands for.
pub(super) fn named(site: u32) -> String {
    match (site as usize / 8, site as usize % 8) {
        (BLOCKS, 0) => "the head's read".to_owned(),
        (block, operation) => match OPERATIONS.get(operation) {
            Some(name) if block < BLOCKS => format!("block {block}'s {name}"),
            Some(name) if block == DRAFTING => format!("the prediction head's {name}"),
            _ => format!("site {site}"),
        },
    }
}

/// Why a pass ended before its last row had an answer.
#[derive(Debug)]
pub(super) enum Stop {
    /// The device or the pass's own bounds refused.
    Refused(AppleRefusal),
    /// A value of the model is not finite here: the rows have no number to answer.
    NoNumber(String),
}

impl From<MetalError> for Stop {
    fn from(error: MetalError) -> Self {
        Self::Refused(error.into())
    }
}

/// The compiled kernels and the host's tables of one load.
pub(super) struct Parts {
    pub(super) tiles: NanoTiles,
    pub(super) rows: NanoRows,
    pub(super) delta: NanoDelta,
    pub(super) codes: Codes,
    pub(super) plan: NanoPlan,
}

/// What a pass reads and writes of its seat: a matrix and a convolution history for every recurrent block, and its
/// positions' extents.
pub(super) struct NanoHeld<'a> {
    pub(super) state: &'a mut Vec<[MetalBuffer; 2]>,
    pub(super) extents: &'a mut Vec<MetalBuffer>,
}

/// The rows of one pass: `rows` of them behind `base` positions, and whether the last one's logits are asked for.
#[derive(Clone, Copy, Debug)]
pub(super) struct Asked {
    pub(super) base: usize,
    pub(super) rows: usize,
    pub(super) head: bool,
}

type Step = Result<(), MetalError>;

/// The batch's set on loan to one builder. It notes the slots it hands out.
struct Loan<'c, 's: 'c> {
    set: BatchSet<'c, 's>,
    noted: Rc<Cell<u64>>,
}

impl<'c> Loan<'c, '_> {
    fn slots<const R: usize, const W: usize>(
        self,
        reads: [usize; R],
        writes: [usize; W],
    ) -> Result<([&'c MetalBuffer; R], [&'c mut MetalBuffer; W]), MetalError> {
        let every = reads.iter().chain(&writes);
        self.noted
            .set(every.fold(0, |mask, &slot| mask | (1u64 << slot)));
        self.set.slots(reads, writes)
    }
}

/// The refusal by which a host turn leaves `encode` with nothing encoded.
const HOST_TURN: &str = "a host turn";

/// **A pass in flight.** Its command buffers run in the order they are committed, and Metal orders what one writes and
/// a later one reads. Inside a buffer a dispatch waits for those before it unless it is placed beside them.
struct Pass<'s> {
    parts: &'s Parts,
    arena: &'s MetalBuffer,
    batch: MetalBatch<'s>,
    rows: usize,
    /// Leading command buffers known to have completed.
    settled: usize,
    /// For each slot, how many command buffers must complete before the host may touch it.
    touched: [usize; slot::COUNT],
}

impl<'s> Pass<'s> {
    /// Encodes one dispatch, with no barrier before one that is `beside`: one that touches nothing the group before it
    /// writes.
    fn place<F>(&mut self, beside: bool, build: F) -> Step
    where
        F: for<'c> FnOnce(Loan<'c, 's>) -> Result<MetalDispatch<'c>, MetalError> + 's,
    {
        let noted = Rc::new(Cell::new(0));
        let note = Rc::clone(&noted);
        self.batch
            .encode_beside(beside, move |set| build(Loan { set, noted: note }))?;
        let after = self.batch.committed() + 1;
        for (slot, touched) in self.touched.iter_mut().enumerate() {
            if (noted.get() >> slot) & 1 == 1 {
                *touched = after;
            }
        }
        Ok(())
    }

    /// Commits what is encoded without waiting and answers its index.
    fn commit(&mut self) -> Result<usize, MetalError> {
        self.batch.flush()?;
        Ok(self.batch.committed() - 1)
    }

    /// Waits for command buffer `last` and every one before it. One that failed ends the pass here.
    fn wait(&mut self, last: usize) -> Step {
        while self.settled <= last {
            self.batch.wait_committed(self.settled)?;
            self.settled += 1;
        }
        Ok(())
    }

    /// **Lends one slot to the host between two dispatches.** A builder holds the set's buffers for its call, and one
    /// that refuses encodes nothing and leaves the batch usable. A slot an unfinished command buffer may touch is
    /// refused before it is lent.
    fn host<T: 's>(
        &mut self,
        slot: usize,
        touch: impl FnOnce(&mut MetalBuffer) -> T + 's,
    ) -> Result<T, MetalError> {
        if self.touched[slot] > self.settled {
            return Err(MetalError::InvalidShape {
                kernel: HOST_TURN,
                reason: format!("slot {slot} is still in flight"),
            });
        }
        let kept = Rc::new(Cell::new(None));
        let given = Rc::clone(&kept);
        let refused = self.batch.encode(move |set| {
            let ([], [buffer]) = set.slots([], [slot])?;
            given.set(Some(touch(buffer)));
            Err(MetalError::InvalidShape {
                kernel: HOST_TURN,
                reason: "encodes nothing".to_owned(),
            })
        });
        match (kept.take(), refused) {
            (Some(answer), _) => Ok(answer),
            (None, Err(error)) => Err(error),
            (None, Ok(())) => Err(MetalError::InvalidShape {
                kernel: HOST_TURN,
                reason: format!("slot {slot} was not lent"),
            }),
        }
    }

    /// The first `width` floats of every row its last writer left in `slot`.
    fn rows_of(&mut self, slot: usize, width: usize) -> Result<Vec<f32>, MetalError> {
        let bytes = self.rows * width * 4;
        self.host(slot, move |buffer| floats(&buffer.as_bytes()[..bytes]))
    }

    /// Writes `words` from the start of `slot` on.
    fn put(&mut self, slot: usize, words: impl Iterator<Item = u32> + 's) -> Step {
        self.host(slot, move |buffer| {
            let own = buffer.as_bytes_mut().as_chunks_mut::<4>().0;
            for (own, word) in own.iter_mut().zip(words) {
                *own = word.to_le_bytes();
            }
        })
    }

    /// The whole matrix times every row of `input`.
    fn product(
        &mut self,
        beside: bool,
        part: NanoPlace,
        [input, output]: [usize; 2],
        square: bool,
    ) -> Step {
        let (parts, arena, rows) = (self.parts, self.arena, self.rows);
        self.place(beside, move |loan| {
            let ([x], [y]) = loan.slots([input], [output])?;
            let sides = whole(x, y)?;
            parts
                .tiles
                .product(part, arena, sides, Inputs::Rows(rows), square)
        })
    }

    /// The runs of the pass's expert tiles, beside one another.
    fn jobs(
        &mut self,
        part: NanoPlace,
        [input, output]: [usize; 2],
        picks: usize,
        runs: &[Run],
        square: bool,
    ) -> Step {
        let (parts, arena, slots) = (self.parts, self.arena, self.rows * ROUTE_PICKS);
        for (at, &run) in runs.iter().enumerate() {
            self.place(at > 0, move |loan| {
                let ([x, list], [y]) = loan.slots([input, slot::TILES], [output])?;
                let jobs = Inputs::Jobs {
                    list,
                    run,
                    picks,
                    slots,
                    grid: None,
                };
                parts.tiles.product(part, arena, whole(x, y)?, jobs, square)
            })?;
        }
        Ok(())
    }

    fn read(&mut self, beside: bool, reading: StreamsRead, out: usize, site: u32) -> Step {
        let (parts, rows) = (self.parts, self.rows);
        let gain = reading.gain.view(self.arena)?;
        self.place(beside, move |loan| {
            let ([streams], out) = loan.slots([slot::STREAMS], [out, slot::STATUS])?;
            parts.rows.read(rows, streams, reading.mix, gain, site, out)
        })
    }

    fn write<const N: usize>(
        &mut self,
        residual: StreamsWrite,
        updates: [usize; N],
        site: u32,
    ) -> Step {
        let (parts, rows) = (self.parts, self.rows);
        self.place(false, move |loan| {
            let (updates, [streams, status]) =
                loan.slots(updates, [slot::STREAMS, slot::STATUS])?;
            parts
                .rows
                .write(rows, streams, &updates, residual, site, status)
        })
    }

    /// From INPUT to UPDATE. The seat's matrix and history advance by every row, each behind the one before it.
    fn recurrent(&mut self, own: &Recurrent, state: &'s mut [MetalBuffer; 2]) -> Step {
        let (parts, rows) = (self.parts, self.rows);
        let out = [
            slot::QUERY,
            slot::KEY,
            slot::VALUE,
            slot::BETA,
            slot::ALPHA,
            slot::GATE,
        ];
        for (at, (&part, out)) in own.project.iter().zip(out).enumerate() {
            self.product(at > 0, part, [slot::INPUT, out], false)?;
        }
        let (weights, norm) = (
            own.convolution.view(self.arena)?,
            own.norm.view(self.arena)?,
        );
        let sides = [own.bias.view(self.arena)?, own.decay.view(self.arena)?];
        let [matrix, history] = state;
        self.place(false, move |loan| {
            let (inputs, [mixed]) =
                loan.slots([slot::QUERY, slot::KEY, slot::VALUE], [slot::MIXED])?;
            parts
                .rows
                .convolution(0..rows, inputs, weights, history, (mixed, 0), None)
        })?;
        self.place(true, move |loan| {
            let (inputs, [rates]) = loan.slots([slot::ALPHA, slot::BETA], [slot::RATES])?;
            parts.rows.rates(rows, inputs, sides, rates)
        })?;
        self.place(false, move |loan| {
            let ([mixed, rates], [out]) =
                loan.slots([slot::MIXED, slot::RATES], [slot::CORRECTED])?;
            parts.delta.nano_delta_f32(
                rows as u32,
                RECURRENT_HEADS as u32,
                mixed,
                rates,
                matrix,
                out,
            )
        })?;
        self.place(false, move |loan| {
            let (inputs, [out]) = loan.slots([slot::CORRECTED, slot::GATE], [slot::GATED])?;
            parts.rows.gate(rows, inputs, norm, out, None)
        })?;
        self.product(false, own.output, [slot::GATED, slot::UPDATE], false)
    }

    /// The four projections of a sparse block's input, beside what was encoded before them.
    fn project(&mut self, own: &Sparse) -> Step {
        let out = [slot::QUERY, slot::KEY, slot::VALUE, slot::INDEX];
        for (&part, out) in own.project.iter().zip(out) {
            self.product(true, part, [slot::INPUT, out], false)?;
        }
        Ok(())
    }

    /// Past [`LIMIT`] positions the index is asked with a query of every row, which the device projects from the host's
    /// normalization. Answers the command buffer that holds it.
    fn ask(&mut self, own: &Sparse, crew: &impl Crew) -> Result<usize, Stop> {
        let mut rows = self.rows_of(slot::INPUT, MODEL_WIDTH)?;
        // a row that is not finite stays so and is refused where its scores are read
        hand_out(
            crew,
            rows.as_chunks_mut::<MODEL_WIDTH>().0.iter_mut(),
            |_, row| {
                let normed = super::sparse::normed(row, &own.query_norm);
                row.copy_from_slice(&normed);
                Some(())
            },
        )
        .ok_or(Stop::Refused(AppleRefusal::OutOfRange))?;
        self.put(slot::NORMED, rows.into_iter().map(f32::to_bits))?;
        self.product(false, own.ask, [slot::NORMED, slot::INDEX_QUERY], false)?;
        Ok(self.commit()?)
    }

    /// **The host's sparse attention** of every row over its own past, in binary64: the rows' codes join the seat's
    /// extents behind `base` positions, then each row attends to the positions up to itself.
    #[allow(clippy::too_many_arguments)]
    fn attend_on_the_host(
        &mut self,
        block: usize,
        own: usize,
        sparse: &Sparse,
        extents: &mut [MetalBuffer],
        base: usize,
        crew: &impl Crew,
    ) -> Result<(), Stop> {
        const WIDTH: usize = SIDES * SIDE_WIDTH;
        const ASKED: usize = INDEX_SIDES * INDEX;
        let rows = self.rows;
        let query = self.rows_of(slot::QUERY, WIDTH)?;
        let sides = [
            self.rows_of(slot::KEY, SIDE_WIDTH)?,
            self.rows_of(slot::VALUE, SIDE_WIDTH)?,
            self.rows_of(slot::INDEX, INDEX)?,
        ];
        let asked = if base + rows > LIMIT {
            Some((
                self.rows_of(slot::INDEX_QUERY, ASKED)?,
                self.rows_of(slot::INDEX_GATE, INDEX_SIDES)?,
            ))
        } else {
            None
        };
        let broken = || Stop::NoNumber(format!("block {block}'s sparse attention"));
        let sides = [&sides[0][..], &sides[1][..], &sides[2][..]];
        super::sparse::store(extents, own, base, sides, &sparse.key_norm, crew)
            .ok_or_else(broken)?;
        let past = Past::new(extents, own);
        let codes = &self.parts.codes;
        let asked = |row: usize| {
            asked.as_ref().map(|(queries, weights)| {
                (
                    &queries[row * ASKED..][..ASKED],
                    &weights[row * INDEX_SIDES..][..INDEX_SIDES],
                )
            })
        };
        let query = query.as_chunks::<WIDTH>().0;
        let mut attended = vec![0f32; rows * WIDTH];
        let answers = attended.as_chunks_mut::<WIDTH>().0.iter_mut();
        if rows < FEW {
            for (row, out) in answers.enumerate() {
                let positions = codes.positions(&past, base + row + 1, asked(row), crew);
                let positions = positions.ok_or_else(broken)?;
                let pairs = query[row].as_chunks::<{ 2 * SIDE_WIDTH }>().0.iter();
                let pairs = pairs.zip(out.as_chunks_mut::<{ 2 * SIDE_WIDTH }>().0);
                hand_out(crew, pairs, |_, (query, out)| {
                    codes.attend::<1, 16>(&past, query, &positions, out)
                })
                .ok_or_else(broken)?;
            }
        } else {
            // the last rows see the most positions, so they go first
            hand_out(crew, answers.rev(), |task, out| {
                let row = rows - 1 - task;
                let positions = codes.positions(&past, base + row + 1, asked(row), &Alone)?;
                codes.attend::<PAIRS, 2>(&past, &query[row], &positions, out)
            })
            .ok_or_else(broken)?;
        }
        self.put(slot::ATTENDED, attended.into_iter().map(f32::to_bits))?;
        Ok(())
    }

    /// **The routed experts, from LATENT_ROW to EXPANDED**: the host waits for the scores in command buffer `last`,
    /// routes every row, and lays the rows' jobs out by expert.
    fn experts(
        &mut self,
        block: usize,
        last: usize,
        routed: &RoutedFeed,
        crew: &impl Crew,
    ) -> Result<(), Stop> {
        self.wait(last)?;
        let scores = self.rows_of(slot::SCORES, EXPERTS)?;
        let mut routes = vec![([0usize; ROUTE_PICKS], [0f32; ROUTE_PICKS]); self.rows];
        let rows = routes
            .iter_mut()
            .zip(scores.as_chunks::<EXPERTS>().0.iter());
        hand_out(crew, rows, |_, (route, scores)| {
            *route = expert_route(scores, &routed.bias)?;
            let weights = &route.1;
            weights
                .iter()
                .all(|weight| weight.is_finite() && *weight >= 0.)
                .then_some(())
        })
        .ok_or_else(|| Stop::NoNumber(format!("block {block}'s router")))?;
        let (orders, weights): (Vec<_>, Vec<_>) = routes.into_iter().unzip();
        let (list, runs) = pack(&orders)?;
        self.put(slot::TILES, list.into_iter())?;
        let weights = weights.into_iter().flatten();
        self.put(slot::WEIGHTS, weights.map(f32::to_bits))?;
        let [up, down] = routed.experts;
        self.jobs(
            up,
            [slot::LATENT_ROW, slot::EXPERT_UP],
            ROUTE_PICKS,
            &runs,
            true,
        )?;
        self.jobs(down, [slot::EXPERT_UP, slot::EXPERT_DOWN], 1, &runs, false)?;
        let (parts, count) = (self.parts, self.rows);
        let gain = routed.gain.view(self.arena)?;
        self.place(false, move |loan| {
            let (inputs, [merged]) =
                loan.slots([slot::EXPERT_DOWN, slot::WEIGHTS], [slot::MERGED])?;
            parts.rows.latent(count, inputs, gain, merged)
        })?;
        self.product(false, routed.expand, [slot::MERGED, slot::EXPANDED], false)?;
        Ok(())
    }
}

/// Both slots of a product, whole.
fn whole<'a>(
    x: &'a MetalBuffer,
    y: &'a mut MetalBuffer,
) -> Result<(MetalView<'a>, MetalViewMut<'a>), MetalError> {
    let bytes = y.byte_len();
    Ok((
        MetalView::new(x, 0, x.byte_len())?,
        MetalViewMut::new(y, 0, bytes)?,
    ))
}

/// **Runs one pass** whose rows' streams lie in `room` already. The seat's state and extents advance by the rows; the
/// last row's logits lie in [`slot::LOGITS`] where they are asked for. Answers the device's seconds.
///
/// # Errors
///
/// [`Stop::NoNumber`] with the first place that is not finite, or the refusal of the device. Either leaves the seat
/// holding part of the rows, so the caller answers nothing from it until it starts again. No command buffer is running
/// when this returns.
pub(super) fn run(
    device: &MetalDevice,
    parts: &Parts,
    arena: &MetalBuffer,
    room: &mut [MetalBuffer],
    held: NanoHeld<'_>,
    asked: Asked,
    crew: &impl Crew,
) -> Result<f64, Stop> {
    let end = asked.base + asked.rows;
    if asked.rows == 0
        || room.len() != slot::COUNT
        || room[slot::STREAMS].byte_len() < asked.rows * STREAMS * MODEL_WIDTH * 4
        || held.extents.len() < crate::nano_price::extents(end)
    {
        return Err(Stop::Refused(AppleRefusal::OutOfRange));
    }
    let (ended, sites) = watched(room, slot::STATUS, |room| {
        walk(device, parts, arena, room, held, asked, crew)
    });
    match (ended, sites.into_iter().flatten().min()) {
        (Err(Stop::Refused(refusal)), _) => Err(Stop::Refused(refusal)),
        (_, Some(first)) => Err(Stop::NoNumber(named(first))),
        (ended, None) => ended,
    }
}

/// **Runs `pass` with the words at slot `status` clean**, and reads in each the first site that was not finite there.
pub(super) fn watched<T>(
    room: &mut [MetalBuffer],
    status: usize,
    pass: impl FnOnce(&mut [MetalBuffer]) -> T,
) -> (T, Vec<Option<u32>>) {
    room[status].as_bytes_mut().fill(CLEAN as u8);
    let ended = pass(room);
    let sites = sites(room[status].as_bytes());
    (ended, sites)
}

/// The site each word of `reports` names, or none for a row whose numbers are finite.
pub(super) fn sites(reports: &[u8]) -> Vec<Option<u32>> {
    let words = reports.as_chunks::<4>().0.iter();
    let sites = words.map(|&word| Some(u32::from_le_bytes(word)).filter(|&site| site != CLEAN));
    sites.collect()
}

/// The pass itself. Every buffer a command buffer names is borrowed for the whole of it, and an early return drops the
/// batch, which commits and waits.
fn walk(
    device: &MetalDevice,
    parts: &Parts,
    arena: &MetalBuffer,
    room: &mut [MetalBuffer],
    NanoHeld { state, extents }: NanoHeld<'_>,
    Asked { base, rows, head }: Asked,
    crew: &impl Crew,
) -> Result<f64, Stop> {
    let long = base + rows > LIMIT;
    let mut pass = Pass {
        parts,
        arena,
        batch: device.batch_with(room, true)?,
        rows,
        settled: 0,
        touched: [0; slot::COUNT],
    };
    let mut states = state.iter_mut();
    let mut sparse_seen = 0;
    for (block, own) in parts.plan.blocks.iter().enumerate() {
        pass.read(false, own.read, slot::INPUT, site(block, ATTENTION_READ))?;
        let routed = own.routed();
        if let Some(routed) = routed {
            // the experts' shortcut leaves the streams before the attention's update reaches them
            let site = site(block, EXPERT_READ);
            pass.read(true, routed.read, slot::SHORTCUT, site)?;
            pass.product(false, routed.router, [slot::SHORTCUT, slot::SCORES], false)?;
            let reduced = [slot::SHORTCUT, slot::LATENT_ROW];
            pass.product(true, routed.reduce, reduced, false)?;
        }
        // the command buffer that holds the scores of a route the host has not taken yet
        let mut scores = None;
        match &own.attention {
            NanoAttention::Recurrent(recurrent) => {
                if routed.is_some() {
                    scores = Some(pass.commit()?);
                }
                let state = states
                    .next()
                    .ok_or(Stop::Refused(AppleRefusal::OutOfRange))?;
                pass.recurrent(recurrent, state)?;
            }
            NanoAttention::Sparse(sparse) => {
                let at = sparse_seen;
                sparse_seen += 1;
                // the plan holds every sparse block to a route
                let routed = routed.ok_or(Stop::Refused(AppleRefusal::OutOfRange))?;
                pass.project(sparse)?;
                if long {
                    pass.product(true, sparse.gate, [slot::INPUT, slot::INDEX_GATE], false)?;
                }
                let last = pass.commit()?;
                pass.wait(last)?;
                let index = if long {
                    Some(pass.ask(sparse, crew)?)
                } else {
                    None
                };
                // the device runs the experts while the host attends
                pass.experts(block, last, routed, crew)?;
                pass.commit()?;
                if let Some(index) = index {
                    pass.wait(index)?;
                }
                pass.attend_on_the_host(block, at, sparse, extents, base, crew)?;
                pass.product(false, sparse.output, [slot::ATTENDED, slot::UPDATE], false)?;
            }
        }
        pass.write(own.write, [slot::UPDATE], site(block, ATTENTION_WRITE))?;
        if let Some(feed) = &own.feed {
            pass.read(false, feed.read, slot::FEED, site(block, FEED_READ))?;
            let site = site(block, FEED_WRITE);
            match &feed.branch {
                NanoBranch::Dense([up, down]) => {
                    pass.product(false, *up, [slot::FEED, slot::EXPERT_UP], true)?;
                    pass.product(false, *down, [slot::EXPERT_UP, slot::SHARED], false)?;
                    pass.write(feed.write, [slot::SHARED], site)?;
                }
                NanoBranch::Routed(routed) => {
                    let [up, down] = routed.shared;
                    pass.product(false, up, [slot::FEED, slot::SHARED_UP], true)?;
                    pass.product(false, down, [slot::SHARED_UP, slot::SHARED], false)?;
                    if let Some(scores) = scores {
                        // the device has this block's attention and shared branch to run while the host routes
                        pass.commit()?;
                        pass.experts(block, scores, routed, crew)?;
                        if rows == 1 {
                            // Metal orders whole encoders by what they touch: in a command buffer of their own a
                            // lone row's experts share no slot with the one that is running
                            pass.commit()?;
                        }
                    }
                    pass.write(feed.write, [slot::SHARED, slot::EXPANDED], site)?;
                }
            }
        }
        // the device starts while the host encodes the blocks before the first turn
        if block == 0 {
            pass.commit()?;
        }
    }
    pass.read(false, parts.plan.head, slot::HEAD, site(BLOCKS, 0))?;
    if head {
        let output = parts.plan.output;
        pass.place(false, move |loan| {
            let ([hidden], [logits]) = loan.slots([slot::HEAD], [slot::LOGITS])?;
            let sides = (
                MetalView::new(hidden, (rows - 1) * MODEL_WIDTH * 4, MODEL_WIDTH * 4)?,
                MetalViewMut::new(logits, 0, VOCABULARY * 4)?,
            );
            parts
                .tiles
                .product(output, arena, sides, Inputs::Rows(1), false)
        })?;
    }
    let (_, spans) = pass.batch.finish_spans()?;
    Ok(spans.iter().sum())
}

const _: () = {
    // a site has three bits of an operation
    assert!(OPERATIONS.len() <= 8 && FEED_WRITE < OPERATIONS.len());
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_site_names_its_block_and_operation_and_grows_in_execution_order() {
        assert_eq!(named(site(0, ATTENTION_READ)), "block 0's attention read");
        assert_eq!(named(site(39, FEED_WRITE)), "block 39's feed-forward write");
        assert_eq!(named(site(BLOCKS, 0)), "the head's read");
        assert_eq!(named(site(BLOCKS, 1)), "site 321");
        assert!(site(3, FEED_WRITE) < site(4, ATTENTION_READ));
        assert!(site(BLOCKS, 0) < CLEAN);
    }
}
