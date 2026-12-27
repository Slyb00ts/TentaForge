// =============================================================================
// File: nano/on_device/drafts.rs
// Description: A draft of NemoChonk Nano's own prediction head for several seats in one command buffer: each row's embedding
//              joined with the readout before it, through the head's one block, to a token and the next row of it.
// Example: let ran = passes.run_head(device, (&parts, arena), &mut head, &mut seats)?;
// =============================================================================

//! The head is one more block of the target (`tenta_schedule::nemochonk::mtp_hidden`), and its steps are a decode pass's over
//! its own matrices. **It draws nothing of the text**: what it proposes is verified by the target, so its rows need not be
//! the bits of any other backend's.
//!
//! A row joins the cache of its seat, [`LIMIT`] rows of FP8 codes that begin again from the first once they are full. The
//! head's attention has no positions, so a full ring holds the last rows, in whatever order; the picks of an index are not
//! asked.

use std::sync::Arc;

use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::HeadTokens;
use tenta_pool_runtime::weights::StreamArena;

use crate::device::{MetalBatch, MetalBuffer, MetalDevice};
use crate::error::MetalError;
use crate::nano_price::{DRAFT_PASSES, LIMIT, MODEL_WIDTH, STEP_ROWS, STREAMS, wide};
use crate::platform::PlatformBuffer;
use crate::refusal::{AppleRefusal, AppleResult};

use super::super::pass::{
    ATTENTION_READ, ATTENTION_WRITE, DRAFTING, EXPERT_READ, FEED_READ, FEED_WRITE, Parts, site,
    watched,
};
use super::super::plan::{NanoAttention, NanoHeadPlan, StreamsWrite};
use super::super::products::NanoTiles;
use super::super::turns::{PassSpan, RowKind};
use super::super::units::UnitAnswer;
use super::ahead::{self, one_row};
use super::picks::{HeadTarget, NanoPicks, PickSlots, Proposed, drafted};
use super::{Asking, Build, Kernels, Lane, NanoCoded, NanoOnDevice, Pass, Wrote};
use super::{build, encode, ready, slot_of, stated};

/// The slot of the joined rows, `f32`: a prompt's expert inputs lie in it, and a decode pass has none there.
pub(super) const JOINED: usize = wide::JOBS_HALF;
/// Where a row of the head that is not finite in its own sums reports.
pub(super) const READ_SITE: u32 = site(DRAFTING, ATTENTION_READ);

/// **The model's prediction head**, sealed: its image stays in its own arena, and is read there.
pub(in crate::nano) struct NanoHead {
    plan: NanoHeadPlan,
    tiles: NanoTiles,
    /// The products over 16-bit codes, where the target's decode rows take them.
    coded: Option<NanoCoded>,
    arena: Arc<StreamArena<PlatformBuffer>>,
    pub(super) picks: NanoPicks,
    /// The buffers of [`PickSlots`], which lie behind a draft's others while it runs.
    pub(super) room: Vec<MetalBuffer>,
}

/// **A seat's rows of a pass**, one behind another.
pub(in crate::nano) struct HeadRows<'a> {
    /// The buffer of its cache.
    pub(in crate::nano) ring: &'a mut Vec<MetalBuffer>,
    /// The rows it has taken before.
    pub(in crate::nano) taken: usize,
    pub(in crate::nano) rows: usize,
    /// The tokens asked for behind the last one, a pass of the head each.
    pub(in crate::nano) wants: usize,
}

/// A seat of a pass: its ring in the pass's set, where its rows join it, and the row that asks.
pub(super) struct SeatSpans {
    ring: usize,
    pub(super) joins: Vec<PassSpan>,
    pub(super) asks: Option<PassSpan>,
    /// The rows it has written once the first pass ends, and the tokens it wants.
    taken: usize,
    wants: usize,
    /// Behind a verify the slot the device lays its words in, and the draft's pass. Its rows join one a span there, at a place
    /// the span does not know, and the row that asks sees no more than its span says.
    laid: Option<(usize, usize)>,
}

impl NanoHead {
    /// **Reads the head's plan and compiles its products** over an image that begins at `base` in `arena`.
    ///
    /// # Errors
    ///
    /// A tensor by its name, or a device that compiles no such product.
    pub(in crate::nano) fn compile(
        device: &MetalDevice,
        head: &NanoMtpHead,
        (arena, base): (&Arc<StreamArena<PlatformBuffer>>, usize),
        target: &HeadTarget<'_>,
        coded: bool,
    ) -> AppleResult<Self> {
        let plan = NanoHeadPlan::read(head, arena.resident().metal(), base)?;
        let tiles = NanoTiles::compile(device, &plan.matrices())?;
        let coded = if coded {
            let (parts, banks) = plan.coded();
            Some(NanoCoded::compile(device, parts, banks, &tiles)?)
        } else {
            None
        };
        let picks = NanoPicks::compile(device, target, &plan.gains)?;
        Ok(Self {
            plan,
            tiles,
            coded,
            arena: Arc::clone(arena),
            picks,
            room: NanoPicks::room(device)?,
        })
    }

    /// Tests: a draft ends where the next token's chance is under `least`. Answers the least chance before.
    #[cfg(test)]
    pub(in crate::nano) fn ends_under(&mut self, least: f32) -> f32 {
        std::mem::replace(&mut self.picks.least, least)
    }

    /// Tests: the first `most` tokens of row `row` of the last draft, however unsure the head was.
    #[cfg(test)]
    pub(in crate::nano) fn last_draft(&self, row: usize, most: usize) -> Vec<u32> {
        let chosen = self.room[PickSlots::CHOSEN].as_bytes();
        let every = (0..most).map_while(|pass| super::picks::token(chosen, pass * STEP_ROWS + row));
        every.collect()
    }

    /// The arena its image lies in.
    pub(in crate::nano) fn arena(&self) -> &MetalBuffer {
        self.arena.resident().metal()
    }
}

/// **Where each row of `seats` lies in a pass**, by its rows and the tokens it wants: the last rows of those that want some
/// first, the most tokens foremost, and the others behind them. So the seats of a draft's later passes are the first ones, each
/// where it was.
pub(in crate::nano) fn placed(seats: &[(usize, usize)]) -> Vec<Vec<usize>> {
    let mut asks = (0..seats.len())
        .filter(|&at| seats[at].1 > 0)
        .collect::<Vec<_>>();
    asks.sort_by_key(|&at| std::cmp::Reverse(seats[at].1));
    let mut others = asks.len();
    let seats = seats.iter().enumerate().map(|(seat, &(rows, wants))| {
        let before = rows - usize::from(wants > 0);
        let first = others;
        others += before;
        let last = asks.iter().position(|&own| own == seat);
        (first..first + before).chain(last).collect()
    });
    seats.collect()
}

impl SeatSpans {
    fn of(ring: usize, own: &HeadRows<'_>, at: &[usize]) -> Self {
        let span = |first: usize, base: usize, rows: usize| PassSpan {
            kind: RowKind::Decode,
            first,
            base,
            rows,
        };
        let mut joins = Vec::with_capacity(3);
        let before = at.len() - usize::from(own.wants > 0);
        // the rows before the last lie behind one another, and begin again at the ring's end
        let mut done = 0;
        while done < before {
            let base = (own.taken + done) % LIMIT;
            let rows = (before - done).min(LIMIT - base);
            joins.push(span(at[done], base, rows));
            done += rows;
        }
        let asks = (own.wants > 0).then(|| {
            let row = at[before];
            joins.push(span(row, (own.taken + before) % LIMIT, 1));
            // it attends to all the ring holds, itself among them
            span(row, (own.taken + before).min(LIMIT - 1), 1)
        });
        Self {
            ring,
            joins,
            asks,
            taken: own.taken + at.len(),
            wants: own.wants,
            laid: None,
        }
    }

    /// The seat of a draft behind a verify of `rows` rows, `taken` of its ring before them: as if the target kept them all.
    pub(super) fn behind(
        (ring, laid): (usize, usize),
        taken: usize,
        rows: usize,
        wants: usize,
    ) -> Self {
        let taken = taken + rows;
        Self {
            ring,
            joins: (0..rows).map(|row| one_row(row, 0)).collect(),
            asks: Some(one_row(0, (taken - 1).min(LIMIT - 1))),
            taken,
            wants,
            laid: Some((laid, 0)),
        }
    }

    /// Its one row of pass `step` of the draft, behind those of the passes before it, where it wants one.
    pub(super) fn later(&self, step: usize) -> Option<Self> {
        let row = self.asks.filter(|_| self.wants > step)?.first;
        let taken = self.taken + step - 1;
        Some(Self {
            joins: vec![one_row(row, taken % LIMIT)],
            asks: Some(one_row(row, taken.min(LIMIT - 1))),
            laid: self.laid.map(|(slot, _)| (slot, step)),
            ..*self
        })
    }
}

impl<'s> Pass<'s> {
    /// **The head's block**: every row joins its seat's ring, and the first `asked` of them go on to what the output matrix
    /// multiplies.
    fn head(
        self,
        plan: &'s NanoHeadPlan,
        seats: &[SeatSpans],
        asked: usize,
    ) -> ([Lane<'s>; 2], Vec<Build<'s>>) {
        let (mut lane, mut beside) = (Lane::new(), Lane::new());
        let (all, own) = (self.rows(), &plan.block);
        let (NanoAttention::Sparse(sparse), Some(feed), Some(routed)) =
            (&own.attention, &own.feed, own.routed())
        else {
            unreachable!("the plan reads one sparse, routed block");
        };
        let wrote = |residual, slots, operation| Wrote {
            residual,
            slots,
            first: 0,
            site: site(DRAFTING, operation),
        };
        ready(&mut lane, self.codes(JOINED, plan.join, all));
        let slots = [JOINED, wide::UPDATE];
        lane.push_back(self.through(plan.join, slots, UnitAnswer::Sums, all));
        // nothing of what the streams held before their first write stays
        let begins = StreamsWrite {
            mix: [0.; STREAMS * STREAMS],
            ..own.write
        };
        let joined = wrote(begins, vec![wide::UPDATE], ATTENTION_READ);
        let reads = self.asks(own, DRAFTING);
        lane.push_back(vec![self.advance(all, Some(joined), reads, self.kind)]);
        let begins = lane.len();
        let [q, k, v, _] = sparse.project;
        let mut project = Vec::new();
        for (part, out) in [(q, wide::QUERY_ROWS), (k, wide::KEY), (v, wide::VALUE)] {
            // no row that only joins a ring asks it
            if out != wide::QUERY_ROWS || asked > 0 {
                let slots = [wide::INPUT_HALF, out];
                let laid = (all, self.laid);
                project.extend(self.among(part, slots, UnitAnswer::Sums, laid));
            }
        }
        lane.push_back(project);
        let joins = seats.iter().flat_map(|own| {
            let (ring, laid) = (own.ring, own.laid);
            let joins = own.joins.iter().enumerate();
            joins.map(move |(at, &span)| {
                let laid = laid.map(|(slot, step)| (slot, ahead::place(step, at)));
                (ring, span, laid)
            })
        });
        let joins = joins.map(|(ring, span, laid)| {
            build(move |set| {
                let words = slot_of(laid, wide::KEY);
                let ([keys, values, words], [ring, status]) =
                    set.slots([wide::KEY, wide::VALUE, words], [ring, wide::STATUS])?;
                let words = (stated(laid, words), READ_SITE);
                let turns = &self.own.turns;
                turns.cache_unlisted(span, [keys, values], ring, status, words)
            })
        });
        lane.push_back(joins.collect());
        if asked == 0 {
            return ([lane, beside], Vec::new());
        }
        let own = Self {
            count: asked,
            ..self
        };
        // the experts read what the streams' first write leaves, beside the attention
        beside.extend((0..begins).map(|_| Vec::new()));
        own.experts(&mut beside, routed, site(DRAFTING, EXPERT_READ));
        let asks = seats
            .iter()
            .filter_map(|own| Some((own.ring, own.asks?, own.laid)));
        let steps = asks.map(|(ring, span, laid)| {
            let laid = laid.map(|(slot, step)| (slot, ahead::asks(step)));
            self.in_turns(span, vec![ring], (0, false), (laid, READ_SITE))
        });
        let mut turns = [const { Vec::new() }; 3];
        for steps in steps {
            for (turn, step) in turns.iter_mut().zip(steps) {
                turn.push(step);
            }
        }
        lane.extend(turns);
        let slots = [wide::ATTENDED_HALF, wide::UPDATE];
        ready(&mut lane, own.codes(slots[0], sparse.output, own.rows()));
        lane.push_back(own.through(sparse.output, slots, UnitAnswer::Sums, own.rows()));
        let read = |reading, slot, at, codes| Asking {
            reading,
            slot,
            at: 0,
            site: at,
            codes,
        };
        let attended = wrote(plan.block.write, vec![wide::UPDATE], ATTENTION_WRITE);
        let codes = own.left([feed.up()], asked);
        let reading = read(feed.read, wide::FEED_HALF, site(DRAFTING, FEED_READ), codes);
        let rows = own.rows();
        lane.push_back(vec![own.advance(
            rows,
            Some(attended),
            vec![reading],
            own.kind,
        )]);
        let slots = own.feed(&mut lane, feed, asked);
        let fed = wrote(feed.write, slots, FEED_WRITE);
        let reading = read(
            plan.readout,
            wide::INPUT_HALF,
            site(DRAFTING, FEED_WRITE),
            None,
        );
        let last = own.advance(rows, Some(fed), vec![reading], own.kind);
        ([lane, beside], vec![last])
    }
}

impl NanoOnDevice {
    /// **Lays the rows a pass of `head` reads**, each in its place ([`placed`]): a token, and the readout of the position before it,
    /// zeros where there is none. The device joins the two.
    ///
    /// # Errors
    ///
    /// A place past a pass, a token the embedding has no row of, or a readout of another width.
    pub(in crate::nano) fn tell<'a>(
        &mut self,
        head: &mut NanoHead,
        rows: impl Iterator<Item = (usize, u32, Option<&'a [f32]>)>,
    ) -> AppleResult<()> {
        const ROW: usize = MODEL_WIDTH * 4;
        let readouts = self.room[wide::INPUT_HALF].as_bytes_mut();
        let readouts = readouts.as_chunks_mut::<ROW>().0;
        let told = &mut head.room[PickSlots::AHEAD].as_bytes_mut()[ahead::TOLD..];
        let told = &mut told.as_chunks_mut::<8>().0[..STEP_ROWS];
        for (at, token, before) in rows {
            let whole = before.is_none_or(|own| own.len() == MODEL_WIDTH);
            let (Some(word), Some(slot)) = (told.get_mut(at), readouts.get_mut(at)) else {
                return Err(AppleRefusal::OutOfRange);
            };
            if !whole || !head.picks.names(token) {
                return Err(AppleRefusal::OutOfRange);
            }
            *word = u64::from(!token).to_le_bytes();
            match before {
                None => slot.fill(0),
                Some(own) => {
                    for (bytes, value) in slot.as_chunks_mut::<4>().0.iter_mut().zip(own) {
                        *bytes = value.to_le_bytes();
                    }
                }
            }
        }
        Ok(())
    }

    /// **Runs the head over the rows of `seats`, and over the tokens it proposes behind them**, a pass a token, in one command
    /// buffer. The rows are those last told ([`Self::tell`]). Answers the device's seconds, and for each seat the tokens it
    /// wanted, fewer where the head was unsure or a row has no number.
    ///
    /// # Errors
    ///
    /// Rows a pass does not hold, with nothing run; or a refusal of the device, which leaves the rings holding part of the rows.
    pub(in crate::nano) fn run_head(
        &mut self,
        device: &MetalDevice,
        (parts, arena): (&Parts, &MetalBuffer),
        head: &mut NanoHead,
        seats: &mut [HeadRows<'_>],
    ) -> AppleResult<(f64, Vec<HeadTokens>)> {
        const STREAMED: usize = STREAMS * MODEL_WIDTH * 4;
        let count = seats.iter().map(|own| own.rows).sum::<usize>();
        let whole =
            |own: &HeadRows<'_>| own.rows > 0 && own.ring.len() == 1 && own.wants <= DRAFT_PASSES;
        if count == 0 || count > STEP_ROWS || !seats.iter().all(whole) {
            return Err(AppleRefusal::OutOfRange);
        }
        let rows = seats.iter().map(|own| (own.rows, own.wants));
        let at = placed(&rows.collect::<Vec<_>>());
        let Self { kernels, room, .. } = self;
        let first = room.len();
        let spans = seats.iter().zip(&at).enumerate();
        let spans = spans.map(|(seat, (own, at))| SeatSpans::of(first + seat, own, at));
        let spans = spans.collect::<Vec<_>>();
        for own in seats.iter_mut() {
            room.append(own.ring);
        }
        let slots = PickSlots::behind(room.len());
        PickSlots::clear(&mut head.room);
        room.append(&mut head.room);
        room[wide::STEP_STREAMS].as_bytes_mut()[..count * STREAMED].fill(0);
        let (ended, sites) = watched(room, wide::STATUS, |room| {
            walk(
                device,
                (kernels, parts, arena),
                head,
                (room, slots),
                &spans,
                count,
            )
        });
        head.room = room.split_off(first + seats.len());
        for own in seats.iter_mut().rev() {
            own.ring.extend(room.pop());
        }
        let seconds = ended?;
        let answers = seats.iter().zip(&at).map(|(own, rows)| {
            let mut words = rows.iter().filter_map(|&row| sites.get(row));
            let numbers = words.all(Option::is_none);
            let last = rows.last().filter(|_| numbers);
            last.map_or_else(without_number, |&last| drafted(&head.room, last, own.wants))
        });
        Ok((seconds, answers.collect()))
    }
}

/// The answer of a seat one of whose rows has no number.
pub(super) const fn without_number() -> HeadTokens {
    HeadTokens {
        tokens: Vec::new(),
        no_number: true,
    }
}

/// The passes of a draft, and the device's seconds. An early return drops the batch, which commits and waits.
fn walk(
    device: &MetalDevice,
    target: (&Kernels, &Parts, &MetalBuffer),
    head: &NanoHead,
    (room, slots): (&mut [MetalBuffer], PickSlots),
    seats: &[SeatSpans],
    count: usize,
) -> Result<f64, MetalError> {
    let mut batch = device.batch_with(room, true)?;
    let from = (&target.1.tiles, target.2);
    let rows = (Proposed::Told, count);
    encode(&mut batch, head.picks.next(from, slots, rows, JOINED))?;
    draft(&mut batch, target, head, slots, (seats, count))?;
    let (_, spans) = batch.finish_spans()?;
    Ok(spans.iter().sum())
}

/// Encodes the passes of a draft, the first over the `count` rows of `seats` in the slot [`JOINED`]. **A later pass runs only where
/// the one before it left a seat that goes on** ([`NanoPicks::ends`]).
pub(super) fn draft<'s>(
    batch: &mut MetalBatch<'s>,
    (own, parts, arena): (&'s Kernels, &'s Parts, &'s MetalBuffer),
    head: &'s NanoHead,
    slots: PickSlots,
    (seats, count): (&[SeatSpans], usize),
) -> Result<(), MetalError> {
    let passes = seats.iter().map(|own| own.wants).max().unwrap_or(0);
    let later = (1..passes).map(|step| seats.iter().filter_map(|own| own.later(step)).collect());
    let later = later.collect::<Vec<Vec<_>>>();
    let target = (&parts.tiles, arena);
    let every =
        std::iter::once((seats, count)).chain(later.iter().map(|own| (&own[..], own.len())));
    for (step, (seats, count)) in every.enumerate() {
        let mut gate = (step > 0).then(|| slots.gate(step));
        let mut lay = |batch: &mut MetalBatch<'s>, step: Vec<Build<'s>>| match &mut gate {
            Some(gate) => gate.encode(batch, step),
            None => encode(batch, step),
        };
        if step > 0 {
            let from = (Proposed::Pass(step - 1), count);
            lay(batch, head.picks.next(target, slots, from, JOINED))?;
        }
        let pass = Pass {
            own,
            parts,
            tiles: &head.tiles,
            coded: head.coded.as_ref(),
            arena: head.arena(),
            seats: &[],
            count,
            laid: count,
            kind: RowKind::Decode,
            heads: &[],
        };
        let asked = seats.iter().filter(|own| own.asks.is_some()).count();
        let ([mut lane, mut beside], last) = pass.head(&head.plan, seats, asked);
        while !lane.is_empty() || !beside.is_empty() {
            let mut step = lane.pop_front().unwrap_or_default();
            step.extend(beside.pop_front().unwrap_or_default());
            lay(batch, step)?;
        }
        if asked > 0 {
            lay(batch, last)?;
            let mut tokens = head.picks.tokens(target, slots, (step, asked)).into_iter();
            tokens.try_for_each(|step| lay(batch, step))?;
            let next = later.get(step).map_or(0, Vec::len);
            encode(batch, head.picks.ends(slots, (step, passes), (asked, next)))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_that_ask_come_first_and_a_ring_begins_again_at_its_end() {
        let at = placed(&[(3, 1), (2, 0), (1, 3)]);
        assert_eq!(at, [vec![2, 3, 1], vec![4, 5], vec![0]]);
        let mut ring = Vec::new();
        let mut own = HeadRows {
            ring: &mut ring,
            taken: 2 * LIMIT - 1,
            rows: 3,
            wants: 2,
        };
        let spans = |own: &PassSpan| (own.first, own.base, own.rows);
        let seat = SeatSpans::of(7, &own, &at[0]);
        let joins = seat.joins.iter().map(spans).collect::<Vec<_>>();
        assert_eq!(joins, [(2, LIMIT - 1, 1), (3, 0, 1), (1, 1, 1)]);
        assert_eq!(seat.asks.as_ref().map(spans), Some((1, LIMIT - 1, 1)));
        // the row of the draft's second pass, and no third one
        let later = seat.later(1).expect("a second token");
        assert_eq!(
            later.joins.iter().map(spans).collect::<Vec<_>>(),
            [(1, 2, 1)]
        );
        assert_eq!(later.asks.as_ref().map(spans), Some((1, LIMIT - 1, 1)));
        assert!(seat.later(2).is_none());
        own.taken = 4;
        let seat = SeatSpans::of(7, &own, &at[0]);
        assert_eq!(seat.asks.as_ref().map(spans), Some((1, 6, 1)));
        let later = seat.later(1).expect("a second token");
        assert_eq!(later.asks.as_ref().map(spans), Some((1, 7, 1)));
    }
}
