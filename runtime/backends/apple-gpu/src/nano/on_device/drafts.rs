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
//! **The head's cache is one more sparse block of its seat's extents** ([`HEAD_BLOCK`]): the row that reads the token at position `p`
//! lies at `p`, sees the positions up to its own, and past [`LIMIT`] of them those its index picks, as the target's rows do. So a
//! draft the target refuses is written over by the seat's own rows, and nobody has seen it.
//!
//! **A prompt's rows join it as the target runs them** ([`HeadStores`]): behind the last block each row's token beside the readout
//! of the row before it goes through the head's first projection and its keys, values and index on the matrix units.

use std::sync::Arc;

use tenta_execution_artifact::NanoMtpHead;
use tenta_pool_runtime::head_drafts::HeadTokens;
use tenta_pool_runtime::weights::StreamArena;

use crate::device::{MetalBatch, MetalBuffer, MetalDevice};
use crate::error::MetalError;
use crate::nano_price::{
    DRAFT_PASSES, HEAD_BESIDE, HEAD_BLOCK, LIMIT, MODEL_WIDTH, PROMPT_TOLD_AT, STEP_ROWS, STREAMS,
    extents, wide,
};
use crate::platform::PlatformBuffer;
use crate::refusal::{AppleRefusal, AppleResult};

use super::super::pass::{
    ATTENTION_READ, ATTENTION_WRITE, DRAFTING, EXPERT_READ, FEED_READ, FEED_WRITE, Parts, site,
    watched,
};
use super::super::plan::{NanoAttention, NanoHeadPlan, StreamsWrite};
use super::super::products::NanoTiles;
use super::super::turns::{PassSpan, RowKind};
use super::super::units::{NanoUnits, UnitAnswer};
use super::ahead::{self, one_row};
use super::picks::{HeadTarget, NanoPicks, PickSlots, Proposed, drafted};
use super::{Asking, Build, Kernels, Lane, NanoCoded, NanoOnDevice, Pass, Rows, Wrote};
use super::{build, encode, ready};

/// The slot of the joined rows, `f32`: a prompt's expert inputs lie in it, and a decode pass has none there.
pub(super) const JOINED: usize = wide::JOBS_HALF;
/// The slots of a prompt's readouts and of the head's input rows, `f16` both: nothing reads what the last block left there.
pub(super) const READOUTS: usize = wide::SHORTCUT_HALF;
const STORED: usize = wide::FEED_HALF;
/// Where a row of the head that is not finite in its own sums reports.
pub(super) const READ_SITE: u32 = site(DRAFTING, ATTENTION_READ);

/// **The model's prediction head**, sealed: its image stays in its own arena, and is read there.
pub(in crate::nano) struct NanoHead {
    plan: NanoHeadPlan,
    tiles: NanoTiles,
    /// The products over 16-bit codes, where the target's decode rows take them.
    coded: Option<NanoCoded>,
    /// The products of a prompt's rows, over FP16 ones.
    units: NanoUnits,
    /// The gain, then the bias, of its index's query norm.
    norms: MetalBuffer,
    /// What the host tells of a prompt's rows, unless a pass has it.
    told: Vec<MetalBuffer>,
    arena: Arc<StreamArena<PlatformBuffer>>,
    pub(super) picks: NanoPicks,
    /// The buffers of [`PickSlots`], which lie behind a draft's others while it runs.
    pub(super) room: Vec<MetalBuffer>,
}

/// **A seat's rows of a pass**, one behind another.
pub(in crate::nano) struct HeadRows {
    /// The position of the first.
    pub(in crate::nano) first: usize,
    pub(in crate::nano) rows: usize,
    /// The tokens asked for behind the last one, a pass of the head each.
    pub(in crate::nano) wants: usize,
    /// Where its extents lie among those the pass borrows.
    pub(in crate::nano) extents: Vec<usize>,
}

/// A seat of a pass: its extents in the pass's set, where its rows join them, and the row that asks.
#[derive(Clone)]
pub(super) struct SeatSpans {
    extents: Vec<usize>,
    pub(super) joins: Vec<PassSpan>,
    pub(super) asks: Option<PassSpan>,
    /// The position behind its rows once the first pass ends, and the tokens it wants.
    end: usize,
    wants: usize,
    /// Behind a verify the slot the device lays its words in, and the draft's pass. Its rows join one a span there, at a place
    /// the span does not know, and the row that asks stands no further than its span says.
    laid: Option<(usize, usize)>,
}

/// **The prompts of a pass whose rows the head stores**, each by the seat's number in the pass.
pub(in crate::nano) struct HeadStores<'a> {
    pub(in crate::nano) head: &'a mut NanoHead,
    pub(in crate::nano) seats: Vec<StoredRows<'a>>,
}

/// The tokens of a seat's rows, and the target's readout of the position before the first, none where nobody knows it.
pub(in crate::nano) struct StoredRows<'a> {
    pub(in crate::nano) at: usize,
    pub(in crate::nano) tokens: &'a [u32],
    pub(in crate::nano) before: Option<&'a [f32]>,
}

/// The word of a row before which the head knows no readout, and the bit of one whose readout the host kept.
const NO_READOUT: u32 = u32::MAX;
const HOST_READOUT: u32 = 1 << 31;

impl HeadStores<'_> {
    /// Whether these are rows of a pass whose seats hold as many.
    pub(super) fn fit(&self, held: &[super::SeatPass<'_>]) -> bool {
        let every = self.seats.iter().enumerate();
        every.into_iter().all(|(slot, own)| {
            let rows = held.get(own.at).map(|own| own.span.rows);
            slot < STEP_ROWS
                && rows == Some(own.tokens.len())
                && own.tokens.iter().all(|&token| self.head.picks.names(token))
                && own.before.is_none_or(|own| own.len() == MODEL_WIDTH)
        })
    }

    /// **Tells the rows of the seats, which lie at `spans`**, and moves their buffer behind the pass's others. Answers its slot. A row
    /// of any other seat is a row of nothing, which no extent keeps.
    pub(super) fn lend(&mut self, room: &mut Vec<MetalBuffer>, spans: &[PassSpan]) -> usize {
        if let Some(told) = self.head.told.first_mut() {
            let (kept, words) = told.as_bytes_mut().split_at_mut(PROMPT_TOLD_AT);
            let words = words.as_chunks_mut::<8>().0;
            let mut lay = |row: usize, token: u32, before: u32| {
                words[row] = (u64::from(before) << 32 | u64::from(token)).to_le_bytes();
            };
            for row in spans.iter().flat_map(|own| own.placed()) {
                lay(row, 0, NO_READOUT);
            }
            for (slot, own) in self.seats.iter().enumerate() {
                let first = spans[own.at].first;
                let mut before = NO_READOUT;
                if let Some(values) = own.before {
                    let kept = kept.as_chunks_mut::<4>().0[slot * MODEL_WIDTH..].iter_mut();
                    for (bytes, value) in kept.zip(values) {
                        *bytes = value.to_le_bytes();
                    }
                    before = HOST_READOUT | slot as u32;
                }
                for (row, &token) in own.tokens.iter().enumerate() {
                    lay(first + row, token, before);
                    before = (first + row) as u32;
                }
            }
        }
        room.append(&mut self.head.told);
        room.len() - 1
    }

    /// **Takes the buffer back.** A row that has no number in the head alone is none the target lost: a draft that reads it proposes
    /// nothing.
    pub(super) fn take_back(&mut self, room: &mut Vec<MetalBuffer>, sites: &mut [Option<u32>]) {
        self.head.told.extend(room.pop());
        for own in sites {
            *own = own.filter(|&own| own < site(DRAFTING, 0));
        }
    }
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
        if coded && head.release_source().is_some() {
            return Err(AppleRefusal::NotComputed(
                "the original Nano prediction head requires native decode".to_owned(),
            ));
        }
        let plan = NanoHeadPlan::read(head, arena.resident().metal(), base)?;
        let tiles = NanoTiles::compile(device, &plan.matrices())?;
        let coded = if coded {
            let (parts, banks) = plan.coded();
            Some(NanoCoded::compile(device, parts, banks, &tiles)?)
        } else {
            None
        };
        let embedded = head.release_source().is_some();
        let picks = NanoPicks::compile(device, target, &plan.gains, embedded)?;
        let NanoAttention::Sparse(sparse) = &plan.block.attention else {
            return Err(AppleRefusal::NotComputed(
                "a prediction head whose block is no sparse one".to_owned(),
            ));
        };
        let [_, k, v, index] = sparse.project;
        let parts = [plan.join, k, v, index].map(|part| (part, false));
        let units = NanoUnits::compile(device, parts, &[UnitAnswer::Sums], &tiles, &[])?;
        let [.., told, norm] = HEAD_BESIDE;
        let mut norms = device.allocate(norm)?;
        let values = sparse.query_norm.iter().flatten();
        let values = values.map(|&value| (value as f32).to_bits());
        norms.write(&super::super::words(values))?;
        let told = vec![device.allocate(told)?];
        Ok(Self {
            plan,
            tiles,
            coded,
            units,
            norms,
            told,
            arena: Arc::clone(arena),
            picks,
            room: NanoPicks::room(device, embedded)?,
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
    /// The rows of `own` in the places `at` of a pass, whose extents begin in slot `lent`.
    fn of(own: &HeadRows, at: &[usize], lent: usize) -> Self {
        let span = |first: usize, base: usize, rows: usize| PassSpan {
            kind: RowKind::Decode,
            first,
            base,
            rows,
        };
        let mut joins = Vec::with_capacity(3);
        let before = at.len() - usize::from(own.wants > 0);
        // the rows before the last lie behind one another, and go on in the next extent
        let mut done = 0;
        while done < before {
            let base = own.first + done;
            let rows = (before - done).min(LIMIT - base % LIMIT);
            joins.push(span(at[done], base, rows));
            done += rows;
        }
        let asks = (own.wants > 0).then(|| span(at[before], own.first + before, 1));
        joins.extend(asks);
        Self {
            extents: own.extents.iter().map(|at| lent + at).collect(),
            joins,
            asks,
            end: own.first + at.len(),
            wants: own.wants,
            laid: None,
        }
    }

    /// The seat of a draft behind a verify of `rows` rows, the first of the head's at position `first`: as if the target kept them
    /// all.
    pub(super) fn behind(
        (extents, laid): (&[usize], usize),
        first: usize,
        rows: usize,
        wants: usize,
    ) -> Self {
        Self {
            extents: extents.to_vec(),
            joins: (0..rows).map(|row| one_row(row, first + row)).collect(),
            asks: Some(one_row(0, first + rows - 1)),
            end: first + rows,
            wants,
            laid: Some((laid, 0)),
        }
    }

    /// Its one row of pass `step` of the draft, behind those of the passes before it, where it wants one.
    pub(super) fn later(&self, step: usize) -> Option<Self> {
        let row = self.asks.filter(|_| self.wants > step)?.first;
        let own = one_row(row, self.end + step - 1);
        Some(Self {
            joins: vec![own],
            asks: Some(own),
            laid: self.laid.map(|(slot, _)| (slot, step)),
            ..self.clone()
        })
    }

    /// Whether the index picks what its asking row attends to.
    fn listed(&self) -> bool {
        self.asks.is_some_and(|own| own.base >= LIMIT)
    }
}

/// How the head's first write lays its one residual: nothing of what the streams held before stays.
fn begins(plan: &NanoHeadPlan) -> StreamsWrite {
    StreamsWrite {
        mix: [0.; STREAMS * STREAMS],
        ..plan.block.write
    }
}

fn wrote(residual: StreamsWrite, slots: Vec<usize>, operation: usize) -> Wrote {
    Wrote {
        residual,
        slots,
        first: 0,
        site: site(DRAFTING, operation),
    }
}

impl<'s> Pass<'s> {
    /// **The rows of the prompts it ran join the head's cache**, in steps: `told` is the slot of what the host tells of them.
    pub(super) fn stored(
        self,
        head: &'s NanoHead,
        stores: &HeadStores<'_>,
        told: usize,
    ) -> Vec<Vec<Build<'s>>> {
        let own = Self {
            tiles: &head.tiles,
            coded: None,
            arena: head.arena(),
            ..self
        };
        let NanoAttention::Sparse(sparse) = &head.plan.block.attention else {
            unreachable!("the head compiled with a sparse block");
        };
        let rows = self.rows();
        let join = head.plan.join;
        let from = (&self.parts.tiles, self.arena);
        let joined = wrote(begins(&head.plan), vec![wide::UPDATE], ATTENTION_READ);
        let reading = Asking {
            reading: head.plan.block.read,
            slot: STORED,
            at: 0,
            site: READ_SITE,
            codes: None,
        };
        let [_, k, v, index] = sparse.project;
        let project = [(k, wide::KEY), (v, wide::VALUE), (index, wide::INDEX)];
        let project = project.into_iter().flat_map(|(part, out)| {
            own.tiled(&head.units, part, [STORED, out], UnitAnswer::Sums, rows)
        });
        let joins = stores.seats.iter().map(|stored| {
            let seat = self.seats[stored.at];
            let extent = (seat.extent(seat.span.base / LIMIT), HEAD_BLOCK);
            own.joins(seat.span, extent, &sparse.key_norm, (None, READ_SITE))
        });
        let slots = [JOINED, wide::UPDATE];
        vec![
            head.picks
                .stores(from, [told, READOUTS, JOINED], rows.count),
            own.tiled(&head.units, join, slots, UnitAnswer::Sums, rows),
            vec![own.advance(rows, Some(joined), vec![reading], self.kind)],
            project.collect(),
            joins.collect(),
        ]
    }

    /// **The head's block**: every row joins its seat's extents, and the first `asked` of them go on to what the output matrix
    /// multiplies.
    fn head(
        self,
        head: &'s NanoHead,
        seats: &[SeatSpans],
        asked: usize,
    ) -> ([Lane<'s>; 2], Vec<Build<'s>>) {
        let plan = &head.plan;
        let (mut lane, mut beside) = (Lane::new(), Lane::new());
        let (all, own) = (self.rows(), &plan.block);
        let (NanoAttention::Sparse(sparse), Some(feed), Some(routed)) =
            (&own.attention, &own.feed, own.routed())
        else {
            unreachable!("the plan reads one sparse, routed block");
        };
        ready(&mut lane, self.codes(JOINED, plan.join, all));
        let slots = [JOINED, wide::UPDATE];
        lane.push_back(self.through(plan.join, slots, UnitAnswer::Sums, all));
        let joined = wrote(begins(plan), vec![wide::UPDATE], ATTENTION_READ);
        let reads = self.asks(own, DRAFTING);
        lane.push_back(vec![self.advance(all, Some(joined), reads, self.kind)]);
        let begins = lane.len();
        let [q, k, v, index] = sparse.project;
        let listed = seats.iter().any(SeatSpans::listed);
        let mut project = Vec::new();
        for (part, out) in [(q, wide::QUERY_ROWS), (k, wide::KEY), (v, wide::VALUE)] {
            // no row that only joins its extent asks it
            if out != wide::QUERY_ROWS || asked > 0 {
                let slots = [wide::INPUT_HALF, out];
                let laid = (all, self.laid);
                project.extend(self.among(part, slots, UnitAnswer::Sums, laid));
            }
        }
        // the index keeps its exact products, as the target's does
        let asking = Rows {
            first: 0,
            count: asked,
        };
        let sides = [wide::INPUT_HALF, wide::INDEX];
        project.extend(self.matrix(index, sides, UnitAnswer::Sums));
        if listed {
            let sides = [wide::INPUT_HALF, wide::INDEX_GATE];
            project.extend(self.matrix_of(sparse.gate, sides, UnitAnswer::Sums, asking));
            project.push(build(move |set| {
                let ([input], [normed]) = set.slots([wide::INPUT_HALF], [wide::NORMED])?;
                let (turns, norms) = (&self.own.turns, (&head.norms, 0));
                turns.norm(asked, input, norms, normed, self.kind)
            }));
        }
        lane.push_back(project);
        let joins = seats.iter().flat_map(|own| {
            own.joins.iter().enumerate().map(move |(at, &span)| {
                let laid = own.laid.map(|(slot, step)| (slot, ahead::place(step, at)));
                let extent = (own.extents[span.base / LIMIT], HEAD_BLOCK);
                self.joins(span, extent, &sparse.key_norm, (laid, READ_SITE))
            })
        });
        let mut joins = joins.collect::<Vec<_>>();
        if listed {
            let sides = [wide::NORMED, wide::INDEX_QUERY];
            joins.extend(self.matrix_of(sparse.ask, sides, UnitAnswer::Sums, asking));
        }
        lane.push_back(joins);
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
        let asks = seats.iter().filter_map(|own| Some((own, own.asks?)));
        let asks = asks.map(|(own, span)| {
            let laid = own.laid.map(|(slot, step)| {
                [ahead::asks(step), ahead::picks(step)].map(|at| Some((slot, at)))
            });
            let places = own.extents[..extents(span.end())].to_vec();
            self.looks(span, places, HEAD_BLOCK, (laid, READ_SITE))
        });
        Self::beside_one_another(&mut lane, asks.collect());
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
    /// Rows a pass does not hold, with nothing run; or a refusal of the device, which leaves the extents holding part of the rows.
    pub(in crate::nano) fn run_head(
        &mut self,
        device: &MetalDevice,
        (parts, arena): (&Parts, &MetalBuffer),
        head: &mut NanoHead,
        (seats, lent): (&[HeadRows], &mut Vec<MetalBuffer>),
    ) -> AppleResult<(f64, Vec<HeadTokens>)> {
        const STREAMED: usize = STREAMS * MODEL_WIDTH * 4;
        let count = seats.iter().map(|own| own.rows).sum::<usize>();
        let whole = |own: &HeadRows| {
            let end = own.first + own.rows + own.wants.saturating_sub(1);
            own.rows > 0 && own.wants <= DRAFT_PASSES && extents(end) <= own.extents.len()
        };
        if count == 0 || count > STEP_ROWS || !seats.iter().all(whole) {
            return Err(AppleRefusal::OutOfRange);
        }
        let rows = seats.iter().map(|own| (own.rows, own.wants));
        let at = placed(&rows.collect::<Vec<_>>());
        let Self { kernels, room, .. } = self;
        let first = room.len();
        let spans = seats.iter().zip(&at);
        let spans = spans.map(|(own, at)| SeatSpans::of(own, at, first));
        let spans = spans.collect::<Vec<_>>();
        room.append(lent);
        let behind = room.len();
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
        head.room = room.split_off(behind);
        *lent = room.split_off(first);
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
            stores: false,
            mixer: None,
        };
        let asked = seats.iter().filter(|own| own.asks.is_some()).count();
        let ([mut lane, mut beside], last) = pass.head(head, seats, asked);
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
    fn the_rows_that_ask_come_first_and_go_on_in_the_next_extent() {
        let at = placed(&[(3, 1), (2, 0), (1, 3)]);
        assert_eq!(at, [vec![2, 3, 1], vec![4, 5], vec![0]]);
        let mut own = HeadRows {
            first: 2 * LIMIT - 1,
            rows: 3,
            wants: 2,
            extents: vec![0, 3, 4],
        };
        let spans = |own: &PassSpan| (own.first, own.base, own.rows);
        let seat = SeatSpans::of(&own, &at[0], 7);
        assert_eq!(seat.extents, [7, 10, 11]);
        let joins = seat.joins.iter().map(spans).collect::<Vec<_>>();
        let last = (1, 2 * LIMIT + 1, 1);
        assert_eq!(joins, [(2, 2 * LIMIT - 1, 1), (3, 2 * LIMIT, 1), last]);
        assert_eq!(seat.asks.as_ref().map(spans), Some(last));
        assert!(seat.listed());
        // the row of the draft's second pass, and no third one
        let later = seat.later(1).expect("a second token");
        assert_eq!(
            later.joins.iter().map(spans).collect::<Vec<_>>(),
            [(1, 2 * LIMIT + 2, 1)]
        );
        assert_eq!(later.asks.as_ref().map(spans), Some((1, 2 * LIMIT + 2, 1)));
        assert!(seat.later(2).is_none());
        own.first = 4;
        let seat = SeatSpans::of(&own, &at[0], 7);
        assert_eq!(
            seat.joins.iter().map(spans).collect::<Vec<_>>(),
            [(2, 4, 2), (1, 6, 1)]
        );
        assert_eq!(seat.asks.as_ref().map(spans), Some((1, 6, 1)));
        assert!(!seat.listed());
    }
}
