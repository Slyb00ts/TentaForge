// =============================================================================
// File: nano/on_device/joined.rs
// Description: Up to four blocks of one long prompt walked side by side, a layer at a time: each layer's experts are read once
//              for the rows of all of them. Every row keeps the bits of its block's own pass.
// Example: let ran = passes.run_joined(device, (&parts, arena), held, stretch)?;
// =============================================================================

//! A pass reads nearly every expert of a layer whatever its rows, so blocks that share the reading take less of the memory's
//! time. The attention and the recurrence of a block go on from what the block before it left in the same layer, so they run
//! one block behind another, beside the experts of all.
//!
//! **What a launch leaves another across blocks has a buffer a block** ([`CROSSING`]), and the jobs of all blocks lie behind one
//! another in one ([`TOGETHER`]): both are a loan of the pool ([`joined_buffers`]). The rest is the ordinary pass's own. The last
//! layer is no part of this: it answers logits, drafts and snapshots by the pass's own road, a block at a time.

use super::{
    BLOCKS, BatchSet, Build, Clock, Instant, Lane, Lost, MetalBuffer, MetalDevice, NanoAttention,
    NanoOnDevice, Parts, Pass, PassSpan, PlannedBlock, RoutedFeed, RowKind, SeatRows, Stretch,
    WalkRows, build, encode, wide,
};
use crate::nano::pass::{CLEAN, EXPERT_READ, site, sites};
use crate::nano_price::{CROSSING, JOINED, PROMPT_ROWS, RECURRENT_BLOCKS, TOGETHER, extents};
use crate::refusal::{AppleRefusal, AppleResult};

/// Where a dispatch of one block finds each slot in the pass's set.
pub(super) type SlotMap = [usize; wide::COUNT];

/// The slots of block `own` where the loan begins at `at` of the set.
fn slots_of(own: usize, at: usize) -> SlotMap {
    let crossing = CROSSING.iter().enumerate();
    let crossing = crossing.map(|(place, slot)| (*slot, at + own * CROSSING.len() + place));
    let together = TOGETHER.iter().enumerate();
    let together = together.map(|(place, slot)| (*slot, at + JOINED * CROSSING.len() + place));
    let mut map = std::array::from_fn(|slot| slot);
    for (slot, place) in crossing.chain(together) {
        map[slot] = place;
    }
    map
}

/// The buffer of a loan that holds the streams of block `own`.
pub(in crate::nano) const fn streams_of(own: usize) -> usize {
    // the first of the crossing slots
    own * CROSSING.len()
}

/// **The rows of a run and what they are written to**: the blocks in order, each in one window of positions.
pub(in crate::nano) struct JoinedRows<'a> {
    pub(in crate::nano) spans: &'a [PassSpan],
    /// The copy of the seat's state that the blocks advance.
    pub(in crate::nano) state: &'a mut Vec<[MetalBuffer; 2]>,
    /// The buffers of [`crate::nano_price::joined_buffers`] behind that copy.
    pub(in crate::nano) loan: &'a mut Vec<MetalBuffer>,
    /// Last blocks that supply the draft. None if the loan has no mixer banks.
    pub(in crate::nano) readouts: Option<usize>,
    /// The seat's extents, and where each stands among them.
    pub(in crate::nano) extents: (&'a [usize], &'a mut Vec<MetalBuffer>),
    /// The block that keeps the state behind some of its rows, how many, and the page.
    pub(in crate::nano) keeps: Option<(usize, usize, &'a mut Vec<MetalBuffer>)>,
}

pub(in crate::nano) struct JoinedRan {
    pub(in crate::nano) seconds: f64,
    /// The layer the run goes on from.
    pub(in crate::nano) next: usize,
    /// Whether a row left the finite numbers. The blocks behind it read what it left, so the run answers nothing.
    pub(in crate::nano) lost: bool,
}

/// One block of the run: its pass, and where its slots stand.
#[derive(Clone, Copy)]
struct Side<'s> {
    pass: Pass<'s>,
    map: &'s SlotMap,
}

impl<'s> Side<'s> {
    fn step(self, step: Vec<Build<'s>>) -> Vec<Build<'s>> {
        let map = self.map;
        let own = move |dispatch: Build<'s>| -> Build<'s> {
            build(move |set: BatchSet<'_, 's>| dispatch(set.mapped(map)))
        };
        step.into_iter().map(own).collect()
    }

    fn lane(self, lane: Lane<'s>) -> Lane<'s> {
        lane.into_iter().map(|step| self.step(step)).collect()
    }
}

/// **The routed experts of a layer for the rows of every side**: each routes its own, one launch counts the jobs of all, and
/// each expert is read once.
fn experts<'s>(sides: &[Side<'s>], own: &'s RoutedFeed, site: u32) -> Lane<'s> {
    let mut lane = Lane::new();
    let routed = sides.iter().map(|side| {
        let mut lane = Lane::new();
        side.pass.routes(&mut lane, own, site);
        side.lane(lane)
    });
    Pass::beside_one_another(&mut lane, routed.collect());
    let Some(first) = sides.first() else {
        return lane;
    };
    let count = sides.iter().map(|side| side.pass.count).sum();
    let all = Side {
        pass: Pass {
            count,
            ..first.pass
        },
        ..*first
    };
    lane.push_back(all.step(vec![all.pass.starts(own)]));
    let laid = sides
        .iter()
        .map(|side| side.step(vec![side.pass.lays(own, site)]));
    lane.push_back(laid.flatten().collect());
    for down in [false, true] {
        lane.push_back(all.step(all.pass.jobs(own.experts, down)));
    }
    let merged = sides.iter().map(|side| {
        let mut lane = Lane::new();
        side.pass.merges(&mut lane, own, site);
        side.lane(lane)
    });
    Pass::beside_one_another(&mut lane, merged.collect());
    lane
}

/// The layers of `sides` from `from` on, up to the last one, and the device's seconds.
fn walk<'s>(
    device: &'s MetalDevice,
    sides: &[Side<'s>],
    room: &'s mut [MetalBuffer],
    from: usize,
    mut clock: Option<Clock<'_>>,
) -> AppleResult<(f64, usize)> {
    let Some(plan) = sides.first().map(|side| &side.pass.parts.plan) else {
        return Err(AppleRefusal::OutOfRange);
    };
    let mut batch = device.batch_with(room, true)?;
    let reads = sides.iter().flat_map(|side| {
        let asks = side.pass.asks(&plan.blocks[from], from).into_iter();
        let pass = side.pass;
        side.step(
            asks.map(|own| pass.advance(pass.rows(), None, vec![own], pass.kind))
                .collect(),
        )
    });
    encode(&mut batch, reads)?;
    let is_recurrent = |own: &PlannedBlock| matches!(own.attention, NanoAttention::Recurrent(_));
    let before = &plan.blocks[..from];
    let mut recurrent = before.iter().filter(|own| is_recurrent(own)).count();
    let mut sparse = from - recurrent;
    let mut next = LAST;
    for block in from..LAST {
        if let Some(clock) = &mut clock {
            while let Some(buffer) = clock.awaited(block) {
                batch.wait_committed(buffer)?;
                clock.ends(Instant::now(), None);
            }
            if !clock.holds(block, block == from) {
                next = block;
                break;
            }
        }
        let own = &plan.blocks[block];
        for side in sides {
            if let Some(read) = side.pass.mixer_read(plan, block) {
                encode(&mut batch, side.step(vec![read]))?;
            }
        }
        let (mut lane, mut last) = (Lane::new(), Vec::new());
        for side in sides {
            let (steps, behind) = side.pass.trunk(plan, block, (recurrent, sparse));
            lane.extend(side.lane(steps));
            last.extend(side.step(behind));
        }
        let mut beside = own.routed().map_or_else(Lane::new, |own| {
            experts(sides, own, site(block, EXPERT_READ))
        });
        if is_recurrent(own) {
            recurrent += 1;
        } else {
            sparse += 1;
        }
        while !lane.is_empty() || !beside.is_empty() {
            let mut step = lane.pop_front().unwrap_or_default();
            step.extend(beside.pop_front().unwrap_or_default());
            encode(&mut batch, step)?;
        }
        encode(&mut batch, last)?;
        if let Some(clock) = &mut clock {
            clock.runs(block, batch.committed());
        }
        batch.flush()?;
    }
    if let Some(clock) = &mut clock {
        while let Some(buffer) = clock.oldest() {
            batch.wait_committed(buffer)?;
            clock.ends(Instant::now(), None);
        }
    }
    let (_, spans) = batch.finish_spans()?;
    Ok((spans.iter().sum(), next))
}

impl NanoOnDevice {
    /// The streams of an ordinary prompt pass change places with `other`.
    pub(in crate::nano) fn swap_streams(&mut self, other: &mut MetalBuffer) {
        std::mem::swap(&mut self.room[wide::STREAMS], other);
    }

    /// **Runs a stretch of a run's blocks side by side**, up to the last layer, which each block takes by
    /// [`Self::run`]. The streams of each lie in the loan as the layer before left them, or as the rows began.
    ///
    /// # Errors
    ///
    /// Rows a pass does not hold, with nothing run, or a refusal of the device. No command buffer is running when this returns.
    pub(in crate::nano) fn run_joined(
        &mut self,
        device: &MetalDevice,
        (parts, arena): (&Parts, &MetalBuffer),
        held: JoinedRows<'_>,
        stretch: Stretch,
    ) -> Result<JoinedRan, AppleRefusal> {
        let JoinedRows {
            spans,
            state,
            loan,
            readouts,
            extents: (places, borrowed),
            mut keeps,
        } = held;
        let banks = readouts.map_or(0, |_| crate::nano::mixer::JOINED_READOUTS.len());
        let live = readouts.unwrap_or(0);
        let fits = |own: &PassSpan| {
            own.kind == RowKind::Prompt
                && own.first == 0
                && (1..=PROMPT_ROWS).contains(&own.rows)
                && own.base / PROMPT_ROWS == (own.end() - 1) / PROMPT_ROWS
                && places.len() >= extents(own.end())
        };
        let follow = spans.windows(2).all(|own| own[0].end() == own[1].base);
        if !(2..=JOINED).contains(&spans.len())
            || !spans.iter().all(fits)
            || !follow
            || stretch.from >= LAST
            || state.len() != RECURRENT_BLOCKS
            || live > banks.min(spans.len())
            || loan.len() != JOINED * CROSSING.len() + TOGETHER.len() + banks
            || { keeps.as_ref() }.is_some_and(|own| {
                own.2.len() != 1
                    || spans
                        .get(own.0)
                        .is_none_or(|span| !(1..=span.rows).contains(&own.1))
            })
        {
            return Err(AppleRefusal::OutOfRange);
        }
        let Self {
            kernels,
            room,
            joined: times,
            ..
        } = self;
        let rows = WalkRows::of(spans.iter().map(|own| (own.base, own.rows)));
        let clock = stretch
            .until
            .map(|until| Clock::begins(Some(until), rows, times, Instant::now()));
        // the set: the pass's slots, the extents, the state, the page, the loan
        let shared = room.len();
        room.append(borrowed);
        let places = places.iter().map(|at| shared + at).collect::<Vec<_>>();
        let set = room.len();
        room.extend(state.drain(..).flatten());
        let page = room.len();
        if let Some((.., own)) = &mut keeps {
            room.append(own);
        }
        let lent = room.len();
        room.append(loan);
        let maps = (0..spans.len())
            .map(|own| slots_of(own, lent))
            .collect::<Vec<_>>();
        let kept = keeps.as_ref().map(|own| (own.0, own.1));
        let seats = spans.iter().enumerate().map(|(own, &span)| {
            [SeatRows {
                span,
                set,
                extents: &places,
                waits: None,
                keeps: kept
                    .filter(|keeps| keeps.0 == own)
                    .map(|keeps| (keeps.1, page)),
                mixed: 0,
            }]
        });
        let seats = seats.collect::<Vec<_>>();
        let sides = seats
            .iter()
            .zip(&maps)
            .enumerate()
            .map(|(i, (seat, map))| Side {
                pass: Pass {
                    own: &*kernels,
                    parts,
                    tiles: &parts.tiles,
                    coded: None,
                    arena,
                    seats: seat,
                    count: seat[0].span.rows,
                    laid: seat[0].span.rows,
                    kind: RowKind::Prompt,
                    heads: &[],
                    stores: false,
                    mixer: i
                        .checked_sub(spans.len() - live)
                        .map(|at| room.len() - live + at),
                },
                map,
            });
        let sides = sides.collect::<Vec<_>>();
        room[wide::COUNTS].as_bytes_mut().fill(0);
        for map in &maps {
            room[map[wide::STATUS]].as_bytes_mut().fill(CLEAN as u8);
        }
        let ended = walk(device, &sides, room, stretch.from, clock);
        crate::device::profile_report(&format!(
            "NemoChonk Nano's joined pass of {} rows",
            rows.count
        ));
        let lost = maps.iter().any(|map| {
            let words = sites(room[map[wide::STATUS]].as_bytes());
            Lost::of(&words).is_some()
        });
        loan.extend(room.drain(lent..));
        if let Some((.., own)) = &mut keeps {
            own.extend(room.pop());
        }
        let mut own = room.drain(set..);
        while let (Some(matrix), Some(history)) = (own.next(), own.next()) {
            state.push([matrix, history]);
        }
        drop(own);
        borrowed.extend(room.drain(shared..));
        let (seconds, next) = ended?;
        Ok(JoinedRan {
            seconds,
            next,
            lost,
        })
    }
}

/// The layer that is no part of a run's own walk: the last.
pub(in crate::nano) const LAST: usize = BLOCKS - 1;

const _: () = assert!(CROSSING[0] == wide::STREAMS && JOINED > 1);
