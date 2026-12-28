// =============================================================================
// File: script.rs
// Description: One card's packets for a whole NemoChonk block or step with the turns between them, the signals the cards and the host lower for one another, and the buffers both cards reach.
// Example: script.stage([packet]); script.post(signals.address(slot))?; let ticket = submitted(&mut card, &script.whole())?;
// =============================================================================

//! A step ([`super::decode`]) reaches a card as one submission, and so does a block of rows ([`super::block`]) or those of
//! its layers for which there is time. Inside it
//! the card waits for the other card and for the host by signals. A signal stands at one until what it speaks of is
//! there, and whoever wrote that lowers it.

use super::plan::{HIDDEN_WORDS, HeadPlanes, RecordPoint};
use super::refused;
use super::rows::READ_BEHIND;
use super::sparse::{Choice, Sought};
use crate::kernels::group::{SIGNAL_KIND_USER, SIGNAL_STRIDE};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{DispatchRunner, SubmittedPlan};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use std::io;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

/// The longest a card may be on its way to one event. A whole block takes a part of a second.
const PATIENCE: Duration = Duration::from_secs(20);

/// The waves a card holds at once: 64 compute units of two SIMDs of sixteen places.
const CARD_WAVES: usize = 2048;
/// The last places of a full card at which a launch must not end.
const LAST_PLACES: usize = 32;

/// The waves to launch in the place of `waves`, those behind them having nothing to do: as many, or the first count past a
/// full card. A launch whose last wave takes one of the last [`LAST_PLACES`] of a full card ends about 22 us later than one of
/// a few waves more; the rule and the figure are Radiance's, for the R9700.
pub(super) const fn clear_waves(waves: usize) -> usize {
    let full = waves.next_multiple_of(CARD_WAVES);
    if waves == 0 || full - waves >= LAST_PLACES {
        waves
    } else {
        full + 1
    }
}

/// Places in one buffer, one behind the other. A walk may read behind the last row of a plane.
pub(super) struct Shelf(pub(super) u64);

impl Shelf {
    pub(super) fn take(&mut self, bytes: usize) -> u64 {
        let at = self.0;
        self.0 = (at + (bytes + READ_BEHIND) as u64).next_multiple_of(4096);
        at
    }
}

/// What the planes of a card take of the buffer that keeps them, and of the scratch.
///
/// The scratch holds nothing between two layers of a block or between two steps. So the blocks on the matrix units, those the
/// host leads and the steps all lie in it, each over what the others left. A prompt that stopped behind a layer finds the rest
/// of its block in its own buffer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Room {
    pub(super) kept: u64,
    pub(super) scratch: u64,
}

/// The planes of a block the host leads in a card's scratch.
#[derive(Clone, Copy, Debug)]
pub(super) struct LedPlaces {
    /// The [`HeadPlanes`] of the heads the card steps.
    pub(super) heads: u64,
    /// The rows between two products.
    pub(super) hidden: u64,
    pub(super) bytes: u64,
}

impl LedPlaces {
    pub(super) fn over(scratch: u64, heads: &Range<usize>) -> Self {
        let mut shelf = Shelf(scratch);
        Self {
            heads: shelf.take(HeadPlanes::of(heads).words() * 4),
            hidden: shelf.take(HIDDEN_WORDS * 4),
            bytes: shelf.0 - scratch,
        }
    }
}

/// What a card test lays over memory that planes share in turn, at the places of a script where nothing in it is alive.
#[cfg(test)]
pub(super) mod spoiled {
    use super::super::plan::copied_quads;
    use super::{Dispatch, Range, io};
    use std::cell::RefCell;

    thread_local! {
        static SOURCES: RefCell<Vec<Range<u64>>> = const { RefCell::new(Vec::new()) };
        static ROWS: RefCell<usize> = const { RefCell::new(usize::MAX) };
    }

    /// From here on scripts are built with copies of a card's own `sources`, and choose for no more than `rows` rows at once.
    pub(in super::super) fn from(sources: Vec<Range<u64>>, rows: usize) {
        SOURCES.set(sources);
        ROWS.set(rows);
    }

    /// The rows a script may choose for at once.
    pub(in super::super) fn rows() -> usize {
        ROWS.with_borrow(|rows| *rows)
    }

    /// The copies over a range of a card, or none where no test asked for them.
    pub(in super::super) fn over(rank: usize, range: Range<u64>) -> io::Result<Vec<Dispatch>> {
        SOURCES.with_borrow(|sources| {
            let Some(source) = sources.get(rank) else {
                return Ok(Vec::new());
            };
            let bytes = (source.end - source.start) as usize;
            let places = range.clone().step_by(bytes);
            places
                .map(|to| {
                    let bytes = bytes.min((range.end - to) as usize);
                    copied_quads(to, source.start, bytes / 16)
                })
                .collect()
        })
    }
}

/// The packets of one card, with the turns between them.
#[derive(Default)]
pub(super) struct Script {
    pub(super) plan: Vec<Dispatch>,
    /// What the first packet waits for.
    pub(super) gate: Option<u64>,
    /// Behind a packet: the signal it lowers, and the one the next packet waits for. Zero is none.
    pub(super) turns: Vec<(usize, u64, u64)>,
    /// The packets that lower a signal themselves.
    lowering: Vec<(usize, u64)>,
    /// The packets that score positions, the rows each scores them for, and what it is asked with. Their workgroups follow
    /// how many positions the last of those rows sees.
    scored: Vec<(usize, Range<usize>, Sought)>,
    /// The packets that name places in records, by argument.
    placed: Vec<(usize, usize, RecordPoint)>,
    /// How many packets there are up to the end of each layer.
    ends: Vec<usize>,
    /// The packet that takes the row mask for the local vocabulary scan, if any.
    peak: Option<usize>,
    /// How many there are without those of [`Self::ask`].
    own: Option<(usize, usize)>,
}

/// Packets of a script that lie behind each other, for one submission.
pub(super) struct ScriptPart<'a> {
    pub(super) plan: &'a [Dispatch],
    gate: Option<u64>,
    turns: Vec<(usize, u64, u64)>,
    lowering: Vec<(usize, u64)>,
}

impl Script {
    /// Ends a layer, behind which the card may stop. A submission cannot end with a turn, so there is no turn behind the
    /// last packet.
    pub(super) fn end_layer(&mut self) -> io::Result<()> {
        let end = self.plan.len();
        if end == 0
            || self
                .turns
                .last()
                .is_some_and(|(after, ..)| after + 1 == end)
        {
            return Err(refused("a layer that ends with a turn"));
        }
        self.ends.push(end);
        Ok(())
    }
    /// The packets of some layers, with what lies in front of the first one and behind the last one.
    pub(super) fn part(&self, layers: Range<usize>) -> io::Result<ScriptPart<'_>> {
        let last = self.ends.len();
        if layers.is_empty() || layers.end > last {
            return Err(refused("a part of no or too many layers"));
        }
        let start = layers
            .start
            .checked_sub(1)
            .map_or(0, |layer| self.ends[layer]);
        let end = if layers.end == last {
            self.plan.len()
        } else {
            self.ends[layers.end - 1]
        };
        Ok(self.cut(start..end))
    }
    pub(super) fn whole(&self) -> ScriptPart<'_> {
        self.cut(0..self.plan.len())
    }
    fn cut(&self, packets: Range<usize>) -> ScriptPart<'_> {
        let Range { start, end } = packets;
        // What the packet in front of the part holds back is its first one.
        let held = self.turns.iter().rev();
        let held = { held }.find(|(after, _, wait)| after + 1 == start && *wait != 0);
        let turns = self
            .turns
            .iter()
            .filter(|(after, ..)| (start..end).contains(after));
        let turns = turns.map(|&(after, post, wait)| {
            (after - start, post, if after + 1 == end { 0 } else { wait })
        });
        ScriptPart {
            gate: if start == 0 {
                self.gate
            } else {
                held.map(|turn| turn.2)
            },
            turns: turns
                .filter(|&(_, post, wait)| (post, wait) != (0, 0))
                .collect(),
            lowering: { self.lowering.iter() }
                .filter(|(packet, _)| packets.contains(packet))
                .map(|&(packet, signal)| (packet - start, signal))
                .collect(),
            plan: &self.plan[packets],
        }
    }

    /// Both readouts take their row mask anew at every submission, like the visible positions.
    pub(super) fn peak(&mut self, packet: Dispatch) {
        self.peak = Some(self.plan.len());
        self.stage([packet]);
    }

    pub(super) fn select(&mut self, rows: super::pick::PickRows) {
        if let Some(at) = self.peak {
            rows.set(&mut self.plan[at]);
        }
    }

    /// Sets the packets to rows of which each sees `visible` positions.
    pub(super) fn set(&mut self, visible: impl Fn(usize) -> usize) -> io::Result<()> {
        for (packet, rows, sought) in &self.scored {
            let groups = sought.groups(rows.len(), visible(rows.end - 1));
            self.plan[*packet].workgroups = u32::try_from(groups).map_err(super::other)?;
        }
        Ok(())
    }
    /// Packets that may run beside each other, behind all before them.
    pub(super) fn stage(&mut self, stage: impl IntoIterator<Item = Dispatch>) {
        for (i, mut packet) in stage.into_iter().enumerate() {
            packet.barrier = i == 0;
            // The words of other programs may have the bit a place is known by.
            if packet.program == Program::CopyFlat {
                let words = packet.arguments.iter().enumerate();
                let places =
                    words.filter_map(|(at, (_, word))| Some((at, RecordPoint::of(*word)?)));
                let own = self.plan.len();
                self.placed
                    .extend(places.map(|(at, place)| (own, at, place)));
            }
            self.plan.push(packet);
        }
    }
    /// Names the records of the runs, as their addresses: the one a run's programs step, or the one that is kept of it.
    pub(super) fn keep(&mut self, record: impl Fn(usize, bool) -> Option<u64>) -> io::Result<()> {
        for &(packet, at, place) in &self.placed {
            let record = record(place.run, place.kept);
            let record = record.ok_or_else(|| refused("a kept state without its record"))?;
            self.plan[packet].arguments[at].1 = record + place.offset as u64;
        }
        Ok(())
    }
    /// Puts what one submission asks behind the script's own packets, in the place of what the last one asked.
    pub(super) fn ask(&mut self, stages: impl IntoIterator<Item = Vec<Dispatch>>) {
        let (own, turns) = *self.own.get_or_insert((self.plan.len(), self.turns.len()));
        self.turns.truncate(turns);
        self.plan.truncate(own);
        self.lowering.retain(|(packet, _)| *packet < own);
        stages.into_iter().for_each(|stage| self.stage(stage));
    }
    /// Puts a packet behind what [`Self::ask`] asked that lowers `signal` once it and all before it are where the other card
    /// reads them. `last` runs behind it: a submission's last packet has the submission's own signal.
    pub(super) fn tell(&mut self, packet: Dispatch, signal: u64, last: Dispatch) {
        self.stage_lowering(vec![packet], [], signal);
        self.stage([last]);
    }
    /// The choice of positions for the rows from `first` on: the scores, then the lists.
    pub(super) fn choose(&mut self, choice: &Choice, first: usize) -> io::Result<()> {
        let (scores, lists) = choice.packets(choice.stride)?;
        let each = choice.rows / scores.len();
        let packets = (self.plan.len()..).take(scores.len());
        let rows = (first..).step_by(each).map(|row| row..row + each);
        let scored = packets.zip(rows);
        self.scored
            .extend(scored.map(|(packet, rows)| (packet, rows, choice.sought)));
        self.stage(scores);
        self.stage([lists]);
        Ok(())
    }
    /// The host memory of the packets and the turns.
    pub(super) fn bytes(&self) -> u64 {
        let arguments = self.plan.iter().map(|packet| packet.arguments.capacity());
        let bytes = self.plan.capacity() * size_of::<Dispatch>()
            + arguments.sum::<usize>() * size_of::<(usize, u64)>()
            + self.turns.capacity() * size_of::<(usize, u64, u64)>()
            + self.lowering.capacity() * size_of::<(usize, u64)>()
            + self.scored.capacity() * size_of::<(usize, Range<usize>, Sought)>()
            + self.placed.capacity() * size_of::<(usize, usize, RecordPoint)>()
            + self.ends.capacity() * size_of::<usize>();
        bytes as u64
    }
    /// Lowers a signal once all packets so far have retired.
    pub(super) fn post(&mut self, signal: u64) -> io::Result<()> {
        let after = self.plan.len().checked_sub(1);
        let after = after.ok_or_else(|| refused("a card that has nothing to tell yet"))?;
        self.turns.push((after, signal, 0));
        Ok(())
    }
    /// A step can give the signal to the dispatch itself when it is alone in the last stage. Its barrier
    /// waits for everything ahead of it and its completion releases at system scope. A stage of several
    /// packets, or a turn already behind the packet, still needs a barrier to speak for them all.
    pub(super) fn step_post(&mut self, signal: u64) -> io::Result<()> {
        let Some((at, packet)) = self.plan.iter().enumerate().next_back() else {
            return Err(refused("a card that has nothing to tell yet"));
        };
        if packet.barrier
            && self.turns.last().is_none_or(|turn| turn.0 < at)
            && self.lowering.last().is_none_or(|named| named.0 < at)
        {
            self.lowering.push((at, signal));
            Ok(())
        } else {
            self.post(signal)
        }
    }

    /// The order seen by the host test's queue walk, including the signals of single dispatches.
    #[cfg(test)]
    pub(super) fn step_turns(&self) -> Vec<(usize, u64, u64)> {
        let mut turns = self.turns.clone();
        let mut next = 0;
        for &(packet, signal) in &self.lowering {
            assert!(next <= packet && packet + 1 < self.plan.len());
            assert!(self.plan[packet].barrier && self.plan[packet + 1].barrier);
            next = packet + 1;
            let position = turns.partition_point(|turn| turn.0 < packet);
            if let Some((_, post, _)) = turns.get_mut(position).filter(|turn| turn.0 == packet) {
                assert_eq!(*post, 0);
                *post = signal;
            } else {
                turns.insert(position, (packet, signal, 0));
            }
        }
        turns
    }

    /// Packets that may run beside each other, as [`Self::stage`]. Each of `outward` lowers `signal` by itself once what it
    /// wrote is where the other card reads it, and nothing beside or behind it waits for that. So the signal stands at their
    /// number first ([`Self::lowered_often`]).
    pub(super) fn stage_lowering(
        &mut self,
        outward: Vec<Dispatch>,
        beside: impl IntoIterator<Item = Dispatch>,
        signal: u64,
    ) {
        let packets = self.plan.len()..self.plan.len() + outward.len();
        self.lowering.extend(packets.map(|packet| (packet, signal)));
        self.stage(outward.into_iter().chain(beside));
    }
    /// Signals the queue owes, whether posted by a barrier or on dispatch completion.
    pub(super) fn posts(&self) -> impl Iterator<Item = u64> + '_ {
        let barriers = self
            .turns
            .iter()
            .map(|turn| turn.1)
            .filter(|post| *post != 0);
        barriers.chain(self.lowering.iter().map(|named| named.1))
    }

    /// The signals that several packets lower, and how many do.
    pub(super) fn lowered_often(&self) -> Vec<(u64, u64)> {
        let runs = self.lowering.chunk_by(|one, next| one.1 == next.1);
        runs.map(|run| (run[0].1, run.len() as u64))
            .filter(|run| run.1 > 1)
            .collect()
    }
    /// Holds the packets behind this one until a signal is lowered.
    pub(super) fn wait(&mut self, signal: u64) -> io::Result<()> {
        let Some(after) = self.plan.len().checked_sub(1) else {
            return match self.gate.replace(signal) {
                None => Ok(()),
                Some(_) => Err(refused("a card that waits twice before it starts")),
            };
        };
        match self.turns.last_mut() {
            Some((last, _, wait)) if *last == after && *wait == 0 => *wait = signal,
            _ => self.turns.push((after, 0, signal)),
        }
        Ok(())
    }
}

/// Submits packets without waiting for them: behind everything the card was given, or on one of its lanes behind what the other
/// one still runs. The caller waits with [`finished`] for the same lane.
pub(super) fn submitted(
    runner: &mut DispatchRunner,
    part: &ScriptPart<'_>,
    lane: Option<usize>,
) -> io::Result<SubmittedPlan> {
    if let Some(gate) = part.gate {
        runner.gate_next(gate);
    }
    let turns = part.turns.iter();
    let submitted = turns
        .copied()
        .try_for_each(|(after, posted, done)| runner.turn_to_host_after(after, posted, done))
        .and_then(|()| {
            let mut lowering = part.lowering.iter();
            lowering.try_for_each(|&(packet, signal)| runner.lower_with(packet, signal))
        })
        .and_then(|()| match lane {
            Some(lane) => runner.submit_chained(part.plan, lane),
            None => runner.submit_deferred(part.plan),
        });
    if submitted.is_err() {
        runner.unlink();
    }
    submitted
}

/// Waits for a plan, on the lane it was submitted to if it has one. The prompts and the steps share a queue, so this looks for
/// the end of both by itself first: a prompt does not sleep on an event that a step before it left. The wait behind that still
/// checks that the plan has retired, handles a fault and drains the queue on every way out, also behind a failed look.
pub(super) fn finished(
    runner: &mut DispatchRunner,
    ticket: &SubmittedPlan,
    plan: &[Dispatch],
    lane: Option<usize>,
) -> io::Result<()> {
    let start = Instant::now();
    let observed = loop {
        match ran(runner, ticket, lane) {
            Ok(true) => break Ok(()),
            Err(error) => break Err(error),
            Ok(false) if start.elapsed() >= Duration::from_millis(50) => break Ok(()),
            Ok(false) => std::hint::spin_loop(),
        }
    };
    let waited = match lane {
        Some(lane) => runner.wait_chained(ticket, plan, lane).map(|_| ()),
        None => runner.wait_deferred(ticket, plan).map(|_| ()),
    };
    waited.and(observed)
}

/// Whether a plan has run, without waiting for it.
pub(super) fn ran(
    runner: &DispatchRunner,
    ticket: &SubmittedPlan,
    lane: Option<usize>,
) -> io::Result<bool> {
    match lane {
        Some(lane) => runner.chained_done(ticket, lane),
        None => runner.deferred_done(ticket),
    }
}

/// A buffer the first card's peer reaches too, where there is one. It is given back only once the peer has let it go.
pub(super) struct Joint {
    pub(super) buffer: ManuallyDrop<MemoryBuffer>,
    peer: Option<NativeContext>,
}

impl Joint {
    pub(super) fn of(buffer: MemoryBuffer, peer: Option<&NativeContext>) -> io::Result<Self> {
        // A mapping that fails half way leaves the buffer with the process, which the wrapper sees to.
        let buffer = ManuallyDrop::new(buffer);
        if let Some(peer) = peer {
            buffer.map_into_peer(peer)?;
        }
        Ok(Self {
            buffer,
            peer: peer.cloned(),
        })
    }
    /// Lets a peer reach a buffer nobody shares yet.
    pub(super) fn share(&mut self, peer: &NativeContext) -> io::Result<()> {
        if self.peer.is_none() {
            // Noted first: behind a mapping that fails half way the buffer stays with the process.
            self.peer = Some(peer.clone());
            self.buffer.map_into_peer(peer)?;
        }
        Ok(())
    }
    /// Where an address of the buffer lies in it.
    pub(super) fn offset(&self, address: u64) -> io::Result<usize> {
        address
            .checked_sub(self.buffer.va())
            .and_then(|offset| usize::try_from(offset).ok())
            .ok_or_else(|| refused("a write in front of the planes of a card"))
    }
}

impl Drop for Joint {
    fn drop(&mut self) {
        let free = match &self.peer {
            Some(peer) => self.buffer.unmap_from_peer(peer).is_ok(),
            None => true,
        };
        if free {
            // SAFETY: dropped once, here, and never used behind it.
            unsafe { ManuallyDrop::drop(&mut self.buffer) };
        }
    }
}

/// The signals of a block or a step, in host memory.
pub(super) struct Signals {
    joint: Joint,
    count: usize,
}

impl Signals {
    pub(super) const fn bytes(count: usize) -> u64 {
        (count * SIGNAL_STRIDE) as u64
    }
    /// `count` signals the first card and its peer reach.
    pub(super) fn open(
        first: &NativeContext,
        peer: Option<&NativeContext>,
        count: usize,
    ) -> io::Result<Self> {
        let mut buffer = MemoryBuffer::allocate(first, Self::bytes(count), MemoryKind::HostData)?;
        buffer.zero()?;
        for slot in 0..count {
            buffer.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
        }
        Ok(Self {
            joint: Joint::of(buffer, peer)?,
            count,
        })
    }
    /// The address of the first signal. The next one lies [`SIGNAL_STRIDE`] behind it.
    pub(super) fn va(&self) -> u64 {
        self.joint.buffer.va()
    }
    /// Raises every signal. What was written for the cards goes first: their memory is reached through write-combining
    /// buffers.
    pub(super) fn raise(&mut self) -> io::Result<()> {
        for slot in 0..self.count {
            self.joint
                .buffer
                .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)?;
        }
        fence(Ordering::SeqCst);
        Ok(())
    }
    /// Raises the signal at an address to the number of packets that lower it, while no card looks at it.
    pub(super) fn raise_to(&mut self, signal: u64, count: u64) -> io::Result<()> {
        let at = self.joint.offset(signal)? + 8;
        self.joint.buffer.write_u64_volatile(at, count)?;
        fence(Ordering::SeqCst);
        Ok(())
    }
    /// Lowers a signal behind everything written so far.
    pub(super) fn lower(&mut self, slot: usize) -> io::Result<()> {
        fence(Ordering::SeqCst);
        self.joint
            .buffer
            .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 0)
    }
    /// Release only the signals of a queue that cannot deliver its answers.
    pub(super) fn release_posts(&mut self, script: &Script) -> io::Result<()> {
        for signal in script.posts() {
            let at = self.joint.offset(signal)?;
            if !at.is_multiple_of(SIGNAL_STRIDE) || at / SIGNAL_STRIDE >= self.count {
                return Err(refused("a post outside the round's signal bank"));
            }
            self.lower(at / SIGNAL_STRIDE)?;
        }
        Ok(())
    }

    /// Waits until the card `rank` has lowered a signal. `what` names it in the refusal of a card that does not come.
    pub(super) fn await_lowered(
        &self,
        slot: usize,
        rank: usize,
        what: impl Fn() -> String,
    ) -> io::Result<()> {
        let at = slot * SIGNAL_STRIDE + 8;
        let start = Instant::now();
        while self.joint.buffer.read_u64_volatile(at)? != 0 {
            if start.elapsed() > PATIENCE {
                let text = format!("NemoChonk: card {rank} did not reach {}", what());
                return Err(io::Error::new(io::ErrorKind::TimedOut, text));
            }
            std::hint::spin_loop();
        }
        fence(Ordering::Acquire);
        Ok(())
    }
}

/// The address of a signal of a run that starts at `first`.
pub(super) const fn signal_at(first: u64, slot: usize) -> u64 {
    first + (slot * SIGNAL_STRIDE) as u64
}
