// =============================================================================
// File: nano_cache.rs
// Description: Bounded expert slots on one card and the placement of a cached arena.
// Example: let turns = slots.plan_block(layer, experts).ok_or("no slot")?; slots.commit();
// =============================================================================

// This file knows no driver, so its tests run on every host.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::Mutex;

use tenta_execution_artifact::NEMOCHONK_EXPERTS as EXPERTS;

/// Slots needed to hold one complete route.
pub(crate) const MIN_SLOTS: usize = 10;

/// The card's allocation granule. Tensors keep the alignment of the logical
/// arena, and a page-locked bank takes whole host pages.
pub(crate) const GRANULE: u64 = 2 << 20;
const ALIGN: u64 = 256;
const PINNED_PAGE: u64 = 4096;

/// Admit a process that sees exactly one card. A page-locked bank is mapped
/// into every CUDA context of its process, and each card pays page tables for
/// it. The price covers one card, so no context may exist on another, now or
/// later. Free memory on another card proves nothing: its workspaces may
/// already have promised those bytes. The driver fixes the number of visible
/// cards when it starts, so the answer holds for the life of the process.
pub(crate) fn sole_card(visible: u32) -> Result<(), &'static str> {
    if visible == 1 {
        Ok(())
    } else {
        Err("a cached Nano target needs a process that sees exactly one card")
    }
}

/// One expert to copy from the host before the pass that selected it launches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SlotFill {
    pub(crate) expert: usize,
    pub(crate) slot: usize,
}

/// Jobs that read the slots together, by their place in the pass and in gate order, and their share of the copies.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Turn {
    /// The following copies use disjoint slots, so they may overlap these reads.
    overlap: bool,
    jobs: Vec<usize>,
    fills: Range<usize>,
}

/// The slot of every job in gate order, and the missing experts, turn by turn. Turns run one after the other, each
/// behind its own copies, and a slot may hold another expert in a later turn.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Plan {
    slots: Vec<usize>,
    fills: Vec<SlotFill>,
    turns: Vec<Turn>,
    /// The slots of the experts that the last turn leaves behind, once for every use in gate order.
    uses: Vec<usize>,
}

impl Plan {
    /// Within a turn every fill has a different destination, and hits are
    /// held throughout. Start the hits with the first group of misses.
    /// Keep a barrier before a later turn can evict any of these experts.
    fn pipeline(&mut self) {
        const GROUP: usize = 16;
        if self.turns.iter().all(|t| t.fills.len() <= GROUP) {
            return;
        }
        for turn in std::mem::take(&mut self.turns) {
            if turn.fills.len() <= GROUP {
                self.turns.push(turn);
                continue;
            }
            let mut group = [0; EXPERTS];
            let base = self.turns.len();
            for (i, fill) in self.fills[turn.fills.clone()].iter().enumerate() {
                group[fill.slot] = i / GROUP;
            }
            let end = turn.fills.end;
            for start in turn.fills.step_by(GROUP) {
                let until = end.min(start + GROUP);
                self.turns.push(Turn {
                    overlap: until < end,
                    jobs: Vec::new(),
                    fills: start..until,
                });
            }
            for job in turn.jobs {
                self.turns[base + group[self.slots[job]]].jobs.push(job);
            }
        }
    }
}

/// The experts that one routed layer holds. Its up and down banks are always
/// read together, so one directory serves both. The least recently used
/// expert leaves first. Only `Unbound::bind` makes one outside of the tests.
#[derive(Debug)]
struct Directory {
    slot_of: Vec<Option<usize>>,
    expert_in: Vec<Option<usize>>,
    used: Vec<u64>,
    clock: u64,
}

impl Directory {
    fn new(slots: usize) -> Self {
        Self {
            slot_of: vec![None; EXPERTS],
            expert_in: vec![None; slots],
            used: vec![0; slots],
            clock: 0,
        }
    }

    /// Host bytes of a directory of this many slots.
    fn bytes(slots: usize) -> u64 {
        let place = size_of::<Option<usize>>();
        (EXPERTS * place + slots * (place + size_of::<u64>())) as u64
    }

    /// Choose slots for one route without changing anything. Refuse one that is empty, repeats an expert, names
    /// more than there are or does not fit.
    fn plan(&self, route: &[usize]) -> Option<Plan> {
        if route.is_empty() || route.len() > self.used.len() {
            return None;
        }
        // Decode has one distinct route. Reserve all hits before selecting any victim,
        // including hits that come after a miss in gate order.
        let mut named = [false; EXPERTS];
        let mut slots = Vec::with_capacity(route.len());
        let mut missing = 0;
        for &expert in route {
            if std::mem::replace(named.get_mut(expert)?, true) {
                return None;
            }
            let slot = self.slot_of[expert];
            missing += usize::from(slot.is_none());
            slots.push(slot.unwrap_or(usize::MAX));
        }
        let mut fills = Vec::with_capacity(missing);
        if missing != 0 {
            let mut free = [0; EXPERTS];
            let mut count = 0;
            for (slot, &expert) in self.expert_in.iter().enumerate() {
                if expert.is_none_or(|id| !named[id]) {
                    *free.get_mut(count)? = slot;
                    count += 1;
                }
            }
            let victims = self.victims(&mut free[..count], missing);
            for (slot, &expert) in slots.iter_mut().zip(route) {
                if *slot == usize::MAX {
                    *slot = *victims.get(fills.len())?;
                    fills.push(SlotFill {
                        expert,
                        slot: *slot,
                    });
                }
            }
        }
        Some(Plan {
            turns: vec![Turn {
                overlap: false,
                jobs: (0..route.len()).collect(),
                fills: 0..fills.len(),
            }],
            uses: slots.clone(),
            slots,
            fills,
        })
    }

    /// Take only the required victims, breaking ties between empty slots by index.
    fn victims<'a>(&self, free: &'a mut [usize], needed: usize) -> &'a mut [usize] {
        let order = |&slot: &usize| (self.used[slot], slot);
        let chosen = if needed < free.len() {
            free.select_nth_unstable_by_key(needed, order).0
        } else {
            free
        };
        chosen.sort_unstable_by_key(order);
        chosen
    }

    /// Choose slots for the jobs of a block without changing anything. An expert has all of its jobs in one turn,
    /// so it is copied at most once. Every hit runs in the first turn and is held before the first victim is
    /// chosen, and a victim is held once chosen. A later turn starts when all slots have been read, and takes them
    /// from the experts whose last job came first. No turn can therefore lose an expert that it still reads.
    ///
    /// A block whose experts fit is one turn. Any other takes the fewest turns that hold its experts.
    fn plan_block(&self, jobs: &[usize]) -> Option<Plan> {
        let slots = self.used.len();
        if jobs.is_empty() || slots == 0 {
            return None;
        }
        // The last job of every expert, and its slot and turn.
        let mut last = [None; EXPERTS];
        let mut seat = [(usize::MAX, 0); EXPERTS];
        let mut named = 0;
        let mut missing = Vec::new();
        for (job, &expert) in jobs.iter().enumerate() {
            if last.get_mut(expert)?.replace(job).is_none() {
                named += 1;
                match self.slot_of[expert] {
                    Some(slot) => seat[expert].0 = slot,
                    None => missing.push(expert),
                }
            }
        }
        let mut expert_in = self.expert_in.clone();
        if named > slots {
            // The experts that the next block is likeliest to want come last and stay.
            missing.sort_by_key(|&expert| last[expert]);
        }
        // A vacant slot was never used, so its zero sorts first.
        let mut free: Vec<_> = (0..slots)
            .filter(|&slot| expert_in[slot].is_none_or(|expert| last[expert].is_none()))
            .collect();
        let available = self.victims(&mut free, missing.len()).len();
        free.truncate(available);
        let mut turns = Vec::new();
        let mut fills = Vec::with_capacity(missing.len());
        let mut rest = missing.as_slice();
        loop {
            let (now, later) = rest.split_at(rest.len().min(free.len()));
            let start = fills.len();
            for (&expert, &slot) in now.iter().zip(&free) {
                expert_in[slot] = Some(expert);
                seat[expert] = (slot, turns.len());
                fills.push(SlotFill { expert, slot });
            }
            turns.push(Turn {
                overlap: false,
                jobs: Vec::new(),
                fills: start..fills.len(),
            });
            rest = later;
            if rest.is_empty() {
                break;
            }
            // Every slot holds an expert of this block now, and its turn has read it.
            free = (0..slots).collect();
            free.sort_by_key(|&slot| expert_in[slot].and_then(|expert| last[expert]));
        }
        let mut placed = Vec::with_capacity(jobs.len());
        let mut uses = Vec::with_capacity(jobs.len());
        for (job, &expert) in jobs.iter().enumerate() {
            let (slot, turn) = seat[expert];
            placed.push(slot);
            turns[turn].jobs.push(job);
            if expert_in[slot] == Some(expert) {
                uses.push(slot);
            }
        }
        Some(Plan {
            slots: placed,
            fills,
            turns,
            uses,
        })
    }

    /// Record a plan of this very state once its pass has succeeded. A pass
    /// that failed may have overwritten the slots it chose, so its owner must
    /// not plan again.
    fn commit(&mut self, plan: &Plan) {
        for fill in &plan.fills {
            if let Some(old) = self.expert_in[fill.slot].replace(fill.expert) {
                self.slot_of[old] = None;
            }
            self.slot_of[fill.expert] = Some(fill.slot);
        }
        for &slot in &plan.uses {
            self.clock += 1;
            self.used[slot] = self.clock;
        }
    }
}

/// The slot memory of a loaded target, before anything may write to it. The
/// memory leaves only through `bind`, together with the directories that
/// describe it, so two directories can never describe the same slots.
pub(crate) struct Unbound<M> {
    memory: Mutex<Option<M>>,
    slots: usize,
}

impl<M> Unbound<M> {
    pub(crate) fn new(memory: M, slots: usize) -> Self {
        Self {
            memory: Mutex::new(Some(memory)),
            slots,
        }
    }

    /// Give the memory to its sole owner, with one empty directory for each
    /// layer. Every later call is refused, also after that owner is gone.
    pub(crate) fn bind(&self, layers: impl IntoIterator<Item = usize>) -> Option<Bound<M>> {
        let memory = self.memory.lock().ok()?.take()?;
        Some(Bound {
            memory,
            layers: layers
                .into_iter()
                .map(|layer| (layer, Directory::new(self.slots)))
                .collect(),
            pending: None,
        })
    }
}

/// Slot memory, the only directories that describe it, and the pass that is
/// about to change both.
pub(crate) struct Bound<M> {
    memory: M,
    layers: BTreeMap<usize, Directory>,
    pending: Option<(usize, Plan)>,
}

impl<M> Bound<M> {
    pub(crate) fn memory(&self) -> &M {
        &self.memory
    }

    /// Choose the slot of every selected expert. No directory changes before
    /// `commit`, and no slot changes before the fills are queued.
    pub(crate) fn plan(&mut self, layer: usize, route: &[usize]) -> Option<Vec<usize>> {
        let mut plan = self.layers.get(&layer)?.plan(route)?;
        let slots = std::mem::take(&mut plan.slots);
        self.pending = Some((layer, plan));
        Some(slots)
    }

    /// Map every job of a block and cut the block into turns that the slots hold. A turn lists its jobs in gate
    /// order, each as its place in the block and its slot. The turns must run in order, each behind its own
    /// `fills`. Every expert is copied at most once, and its slot counts each use in row order.
    pub(crate) fn plan_block(
        &mut self,
        layer: usize,
        experts: impl Iterator<Item = usize>,
    ) -> Option<Vec<Vec<(usize, usize)>>> {
        let experts: Vec<_> = experts.collect();
        let mut plan = self.layers.get(&layer)?.plan_block(&experts)?;
        plan.pipeline();
        let turns = plan.turns.iter().map(|turn| {
            let jobs = turn.jobs.iter();
            jobs.map(|&job| (job, plan.slots[job])).collect()
        });
        let turns = turns.collect();
        self.pending = Some((layer, plan));
        Some(turns)
    }

    pub(crate) fn overlap(&self, turn: usize) -> Option<bool> {
        self.pending.as_ref()?.1.turns.get(turn).map(|t| t.overlap)
    }

    /// The experts that a turn of the pending pass misses. A pass of one route is one turn.
    pub(crate) fn fills(&self, turn: usize) -> Option<&[SlotFill]> {
        let (_, plan) = self.pending.as_ref()?;
        plan.fills.get(plan.turns.get(turn)?.fills.clone())
    }

    /// Record the pending pass after it has succeeded. A failed pass leaves
    /// its executor failed, so its half-filled slots are never planned again.
    pub(crate) fn commit(&mut self) {
        if let Some((layer, plan)) = self.pending.take()
            && let Some(directory) = self.layers.get_mut(&layer)
        {
            directory.commit(&plan);
        }
    }
}

/// One tensor or section of the logical arena.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Interval {
    pub(crate) start: u64,
    pub(crate) length: u64,
    pub(crate) experts: bool,
}

/// An expert bank: its logical interval, the bytes of one expert and the
/// first byte of its slots on the card.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Bank {
    pub(crate) start: u64,
    pub(crate) length: u64,
    pub(crate) stride: u64,
    pub(crate) base: u64,
}

/// Where a logical range stands: at a byte of the card's resident arena, or
/// at a byte of one bank's host copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Home {
    Card(u64),
    Bank(usize, u64),
}

#[derive(Debug)]
struct Part {
    start: u64,
    end: u64,
    home: Home,
}

/// The physical form of one logical arena. Expert banks are whole on the host
/// and have `slots` experts each on the card. Everything else is resident.
/// The logical arena itself keeps its offsets.
#[derive(Debug)]
pub(crate) struct CachedArenaLayout {
    parts: Vec<Part>,
    pub(crate) banks: Vec<Bank>,
    pub(crate) slots: usize,
    pub(crate) resident: u64,
    pub(crate) cache: u64,
}

/// Append an aligned run to an arena and return its first byte.
fn append(end: &mut u64, length: u64) -> Option<u64> {
    let start = end.checked_next_multiple_of(ALIGN)?;
    *end = start.checked_add(length)?;
    Some(start)
}

impl CachedArenaLayout {
    /// Place every interval of an arena of `total` bytes. Nothing may overlap,
    /// and only alignment may lie between two intervals, so no byte that an
    /// upload can write is left without a home.
    pub(crate) fn new(
        total: u64,
        mut intervals: Vec<Interval>,
        slots: usize,
    ) -> Result<Self, &'static str> {
        const BAD: &str = "invalid cached Nano interval";
        if !(MIN_SLOTS..=EXPERTS).contains(&slots) {
            return Err("a cached Nano bank takes 10 to 512 slots");
        }
        intervals.sort_unstable_by_key(|part| part.start);
        let mut placed = Self {
            parts: Vec::with_capacity(intervals.len()),
            banks: Vec::new(),
            slots,
            resident: 0,
            cache: 0,
        };
        let mut end = 0u64;
        for part in intervals {
            if part.length == 0 || end.checked_next_multiple_of(ALIGN) != Some(part.start) {
                return Err(BAD);
            }
            end = part.start.checked_add(part.length).ok_or(BAD)?;
            let home = if part.experts {
                if !part.length.is_multiple_of(EXPERTS as u64) {
                    return Err(BAD);
                }
                let stride = part.length / EXPERTS as u64;
                let base = append(&mut placed.cache, stride * slots as u64).ok_or(BAD)?;
                placed.banks.push(Bank {
                    start: part.start,
                    length: part.length,
                    stride,
                    base,
                });
                Home::Bank(placed.banks.len() - 1, 0)
            } else {
                Home::Card(append(&mut placed.resident, part.length).ok_or(BAD)?)
            };
            placed.parts.push(Part {
                start: part.start,
                end,
                home,
            });
        }
        if end != total || placed.resident == 0 || placed.banks.is_empty() {
            return Err("incomplete cached Nano arena");
        }
        Ok(placed)
    }

    /// Take the whole arena from both allowances. The card pays for resident
    /// bytes, slots and its page `tables`. The host pays for every page-locked
    /// bank and one directory for each pair of banks.
    pub(crate) fn debit(
        &self,
        device: u64,
        host: u64,
        tables: u64,
    ) -> Result<(u64, u64), &'static str> {
        let device = [(self.resident, GRANULE), (self.cache, GRANULE), (tables, 1)]
            .into_iter()
            .try_fold(device, |left, (bytes, unit)| {
                left.checked_sub(bytes.checked_next_multiple_of(unit)?)
            })
            .ok_or("cached Nano target exceeds its card allowance")?;
        let directories = Directory::bytes(self.slots) * self.banks.len().div_ceil(2) as u64;
        let host = self
            .banks
            .iter()
            .try_fold(host, |left, bank| {
                left.checked_sub(bank.length.checked_next_multiple_of(PINNED_PAGE)?)
            })
            .and_then(|left| left.checked_sub(directories))
            .ok_or("cached Nano target exceeds its host allowance")?;
        Ok((device, host))
    }

    /// The bank of exactly this logical interval.
    pub(crate) fn bank(&self, start: u64, length: u64) -> Option<usize> {
        self.banks
            .iter()
            .position(|bank| (bank.start, bank.length) == (start, length))
    }

    /// Translate a logical range. One that leaves its interval has no home.
    pub(crate) fn home(&self, at: u64, length: u64) -> Option<Home> {
        let end = at.checked_add(length).filter(|&end| end > at)?;
        let index = self
            .parts
            .partition_point(|part| part.start <= at)
            .checked_sub(1)?;
        let part = &self.parts[index];
        let inside = at - part.start;
        (end <= part.end).then(|| match part.home {
            Home::Card(first) => Home::Card(first + inside),
            Home::Bank(bank, _) => Home::Bank(bank, inside),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Noise(u64);
    impl Noise {
        fn below(&mut self, n: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as usize % n
        }

        /// Half the picks come from a small moving group.
        fn route(&mut self, step: usize) -> Vec<usize> {
            let mut route = Vec::new();
            while route.len() < MIN_SLOTS {
                let id = if self.below(2) == 0 {
                    (step / 7 * 13 + self.below(24)) % EXPERTS
                } else {
                    self.below(EXPERTS)
                };
                if !route.contains(&id) {
                    route.push(id);
                }
            }
            route
        }
    }

    /// The simulated card copies what a plan fills and then reads its slots.
    #[test]
    fn slots_follow_a_recency_list_and_always_hold_the_selected_experts() {
        for slots in [10, 11, 37, 182, 512] {
            let mut seats = Directory::new(slots);
            let mut card = vec![None; slots];
            // Oldest first. This is the definition the directory must match.
            let mut recent: Vec<usize> = Vec::new();
            let mut noise = Noise(slots as u64);
            for step in 0..600 {
                let route = noise.route(step);
                let plan = seats.plan(&route).unwrap();
                assert_eq!(plan, seats.plan(&route).unwrap());
                assert_eq!(plan, seats.plan_block(&route).unwrap());
                let missing: Vec<_> = route.iter().filter(|id| !recent.contains(id)).collect();
                assert!(plan.fills.iter().map(|fill| &fill.expert).eq(missing));
                for fill in &plan.fills {
                    card[fill.slot] = Some(fill.expert);
                }
                let read = plan.slots.iter().map(|&slot| card[slot]);
                assert!(read.eq(route.iter().map(|&id| Some(id))));
                seats.commit(&plan);
                recent.retain(|id| !route.contains(id));
                recent.drain(..recent.len().saturating_sub(slots - MIN_SLOTS));
                recent.extend(&route);
                let mut held: Vec<_> = card.iter().flatten().copied().collect();
                let mut list = recent.clone();
                held.sort_unstable();
                list.sort_unstable();
                assert_eq!(held, list, "slots {slots} step {step}");
                assert_eq!(seats.expert_in, card);
            }
        }
    }

    #[test]
    fn the_tightest_cache_replaces_only_the_expert_that_left() {
        let mut seats = Directory::new(MIN_SLOTS);
        let first: Vec<_> = (0..MIN_SLOTS).collect();
        let plan = seats.plan(&first).unwrap();
        assert_eq!(plan.fills.len(), MIN_SLOTS);
        seats.commit(&plan);
        // Expert 4 leaves. The new one comes first in gate order.
        let route = [511, 9, 8, 7, 6, 5, 3, 2, 1, 0];
        let plan = seats.plan(&route).unwrap();
        assert_eq!(
            plan.fills,
            [SlotFill {
                expert: 511,
                slot: 4
            }]
        );
        assert_eq!(plan.slots, [4, 9, 8, 7, 6, 5, 3, 2, 1, 0]);
        seats.commit(&plan);
        assert!(seats.plan(&route).unwrap().fills.is_empty());
        assert_eq!(seats.plan(&[4]).unwrap().fills[0].slot, 4);
    }

    #[test]
    fn a_route_without_ten_distinct_slots_is_refused() {
        let seats = Directory::new(MIN_SLOTS);
        let eleven: Vec<_> = (0..=MIN_SLOTS).collect();
        for route in [&[][..], &[1, 2, 1], &[EXPERTS], &[usize::MAX], &eleven[..]] {
            assert!(seats.plan(route).is_none(), "{route:?}");
        }
    }

    #[test]
    fn only_disjoint_groups_can_overlap_before_reusing_slots() {
        let pool = Unbound::new((), 33);
        let mut bound = pool.bind([1]).unwrap();
        let jobs = bound.plan_block(1, 0..51).unwrap();
        assert_eq!(
            jobs.iter().map(Vec::len).collect::<Vec<_>>(),
            [16, 16, 1, 16, 2]
        );
        for (i, overlap) in [true, true, false, true, false].into_iter().enumerate() {
            assert_eq!(bound.overlap(i), Some(overlap));
        }
        assert_eq!(bound.overlap(jobs.len()), None);
        bound.commit();
        assert_eq!(bound.overlap(0), None);
        assert_eq!(bound.plan_block(1, 18..51).unwrap().len(), 1);
        assert!(bound.fills(0).unwrap().is_empty());
        assert_eq!(bound.overlap(0), Some(false));
    }

    /// The binding that every cached target uses, over any slot memory.
    #[test]
    fn block_slots_follow_job_order_and_keep_repeated_experts() {
        let pool = Unbound::new((), MIN_SLOTS);
        let mut bound = pool.bind([1]).unwrap();
        let first = bound.plan_block(1, 0..MIN_SLOTS).unwrap();
        bound.commit();
        assert_eq!(first, [(0..MIN_SLOTS).map(|i| (i, i)).collect::<Vec<_>>()]);
        assert!(bound.plan_block(1, [EXPERTS].into_iter()).is_none());
        assert!(bound.plan_block(1, [].into_iter()).is_none());
        assert!(bound.plan_block(2, [0].into_iter()).is_none());
        assert!(bound.fills(0).is_none());
        let again = bound
            .plan_block(1, [MIN_SLOTS, 0, MIN_SLOTS, 0, 2].into_iter())
            .unwrap();
        assert_eq!(again, [[(0, 1), (1, 0), (2, 1), (3, 0), (4, 2)]]);
        let fill = SlotFill {
            expert: MIN_SLOTS,
            slot: 1,
        };
        assert_eq!(bound.fills(0).unwrap(), [fill]);
        assert!(bound.fills(1).is_none());
    }

    #[test]
    fn later_reuse_protects_the_first_expert_from_eviction() {
        let mut bound = Unbound::new((), MIN_SLOTS).bind([1]).unwrap();
        let mut jobs = (0..MIN_SLOTS).collect::<Vec<_>>();
        jobs.push(0);
        let placed = bound.plan_block(1, jobs.into_iter()).unwrap();
        bound.commit();
        assert_eq!(bound.plan(1, &[MIN_SLOTS]).unwrap(), [placed[0][1].1]);
    }

    /// One expert more than the slots hold. The hits run first, then the miss of the latest job takes the slot
    /// whose last job came first.
    #[test]
    fn a_block_past_the_slots_runs_its_hits_first_and_keeps_its_latest_experts() {
        let mut bound = Unbound::new((), MIN_SLOTS).bind([1]).unwrap();
        bound.plan(1, &[3, 5]).unwrap();
        bound.commit();
        // Expert 5 has its last job at the very end, and expert 9 is named before expert 3.
        let jobs = [5, 9, 3, 10, 11, 12, 13, 14, 15, 16, 17, 5];
        let turns = bound.plan_block(1, jobs.into_iter()).unwrap();
        let place = |turn: &[(usize, usize)]| turn.iter().map(|job| job.0).collect::<Vec<_>>();
        assert_eq!(turns.len(), 2);
        assert_eq!(place(&turns[0]), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11]);
        assert_eq!(place(&turns[1]), [10]);
        let taken = turns[1][0].1;
        assert_eq!((9, taken), (jobs[1], turns[0][1].1));
        assert_eq!(bound.fills(0).unwrap().len(), 8);
        let last = SlotFill {
            expert: 17,
            slot: taken,
        };
        assert_eq!(bound.fills(1).unwrap(), [last]);
        assert!(bound.fills(2).is_none());
        bound.commit();
        // Expert 9 left. Expert 3 is now the oldest, and the last job kept expert 5 the newest.
        let kept = [3, 10, 11, 12, 13, 14, 15, 16, 17, 5];
        bound.plan(1, &kept).unwrap();
        assert!(bound.fills(0).unwrap().is_empty());
        let three = turns[0][2].1;
        assert_eq!(bound.plan(1, &[9]).unwrap(), [three]);
    }

    /// The simulated card runs the turns in order: a turn's copies, then its reads. A block that fits must have the
    /// plan of one long route, so the turns change nothing for it.
    #[test]
    fn turns_copy_an_expert_once_and_read_only_what_they_hold() {
        let mut cut = 0;
        for slots in [10, 11, 37, 182, 511, 512] {
            let mut seats = Directory::new(slots);
            let mut card = vec![None; slots];
            let mut noise = Noise(slots as u64 + 439);
            for step in 0..150 {
                let rows = [1, 2, 16, 39, 64][noise.below(5)];
                let jobs = (0..rows).flat_map(|_| noise.route(step));
                let jobs = jobs.collect::<Vec<_>>();
                let mut named = Vec::new();
                for &expert in &jobs {
                    if !named.contains(&expert) {
                        named.push(expert);
                    }
                }
                let hits = named.iter().filter(|&&id| seats.slot_of[id].is_some());
                let copies = named.len() - hits.count();
                let plan = seats.plan_block(&jobs).unwrap();
                assert_eq!(plan, seats.plan_block(&jobs).unwrap());
                assert_eq!(plan.fills.len(), copies, "an expert was copied twice");
                assert_eq!(plan.turns.len(), named.len().div_ceil(slots));
                if let Some(route) = seats.plan(&named) {
                    assert_eq!((&plan.fills, plan.turns.len()), (&route.fills, 1));
                } else {
                    cut += 1;
                }
                let mut plan = plan;
                plan.pipeline();
                let mut busy = vec![false; slots];
                let mut read = vec![false; jobs.len()];
                let mut end = 0;
                for turn in &plan.turns {
                    assert_eq!(turn.fills.start, end);
                    end = turn.fills.end;
                    for fill in &plan.fills[turn.fills.clone()] {
                        assert!(!busy[fill.slot], "overwriting an active expert");
                        card[fill.slot] = Some(fill.expert);
                    }
                    assert!(turn.jobs.is_sorted() && !turn.jobs.is_empty());
                    for &job in &turn.jobs {
                        assert!(!std::mem::replace(&mut read[job], true));
                        assert_eq!(card[plan.slots[job]], Some(jobs[job]));
                        busy[plan.slots[job]] = true;
                    }
                    assert!(turn.fills.len() <= 16);
                    if !turn.overlap {
                        busy.fill(false);
                    }
                }
                assert!(!busy.contains(&true));
                assert!(end == copies && read.iter().all(|&read| read));
                seats.commit(&plan);
                assert_eq!(seats.expert_in, card);
                for (expert, slot) in seats.slot_of.iter().enumerate() {
                    assert!(slot.is_none_or(|slot| card[slot] == Some(expert)));
                }
                let held = seats.slot_of.iter().flatten().count();
                assert_eq!(held, card.iter().flatten().count());
            }
        }
        assert!(cut > 100, "only {cut} blocks took turns");
    }

    #[test]
    fn slot_memory_has_one_directory_set_for_its_whole_life() {
        let target = Unbound::new(vec![0u8; MIN_SLOTS], MIN_SLOTS);
        let first = target.bind([2, 5]).unwrap();
        assert_eq!(first.memory().len(), MIN_SLOTS);
        assert!(target.bind([2, 5]).is_none());
        assert!(target.bind([]).is_none());
        // Fills of the first owner may have reached the slots, so its end
        // does not free them for another one.
        drop(first);
        assert!(target.bind([2, 5]).is_none());
        // Exactly one of several simultaneous owners succeeds.
        let target = Unbound::new((), MIN_SLOTS);
        let bound: usize = std::thread::scope(|scope| {
            let tries: Vec<_> = (0..8)
                .map(|_| scope.spawn(|| usize::from(target.bind([0]).is_some())))
                .collect();
            tries.into_iter().map(|one| one.join().unwrap()).sum()
        });
        assert_eq!(bound, 1);
    }

    #[test]
    fn only_a_committed_pass_changes_the_directory_of_its_own_layer() {
        let mut slots = Unbound::new((), 12).bind([2, 5]).unwrap();
        let route: Vec<_> = (100..100 + MIN_SLOTS).collect();
        assert!(slots.fills(0).is_none());
        assert!(slots.plan(3, &route).is_none());
        assert!(slots.plan(2, &[7, 7]).is_none());
        assert!(slots.fills(0).is_none());
        // Without a commit the same experts are missing again.
        for _ in 0..2 {
            assert_eq!(slots.plan(2, &route).unwrap().len(), MIN_SLOTS);
            assert_eq!(slots.fills(0).unwrap().len(), MIN_SLOTS);
        }
        slots.commit();
        assert!(slots.fills(0).is_none());
        slots.plan(2, &route).unwrap();
        assert!(slots.fills(0).unwrap().is_empty());
        slots.plan(5, &route).unwrap();
        assert_eq!(slots.fills(0).unwrap().len(), MIN_SLOTS);
    }

    #[test]
    fn a_process_that_sees_another_card_is_refused() {
        assert!(sole_card(1).is_ok());
        for visible in [0, 2, 4, u32::MAX] {
            assert!(sole_card(visible).is_err(), "{visible} cards");
        }
    }

    fn part(start: u64, length: u64, experts: bool) -> Interval {
        Interval {
            start,
            length,
            experts,
        }
    }

    /// Two banks among three resident parts, none of them a whole alignment.
    fn mixed() -> Vec<Interval> {
        vec![
            part(51_968, 5, false),
            part(0, 300, false),
            part(512, 512 * 33, true),
            part(17_408, 700, false),
            part(18_176, 512 * 66, true),
        ]
    }
    const TOTAL: u64 = 51_973;

    #[test]
    fn every_logical_byte_has_one_home_and_no_range_crosses_two() {
        let placed = CachedArenaLayout::new(TOTAL, mixed(), 10).unwrap();
        assert_eq!((placed.resident, placed.cache), (1285, 1172));
        let bank = |start, stride, base| Bank {
            start,
            length: 512 * stride,
            stride,
            base,
        };
        assert_eq!(placed.banks, [bank(512, 33, 0), bank(18_176, 66, 512)]);
        let mut resident = std::collections::BTreeSet::new();
        for part in mixed() {
            for at in part.start..part.start + part.length {
                let home = placed.home(at, 1).unwrap();
                match home {
                    Home::Card(at) => assert!(at < placed.resident && resident.insert(at)),
                    Home::Bank(index, inside) => {
                        let bank = &placed.banks[index];
                        assert_eq!((bank.start, bank.start + inside), (part.start, at));
                    }
                }
                assert_eq!(part.experts, matches!(home, Home::Bank(..)));
            }
            let end = part.start + part.length;
            assert!(placed.home(part.start, part.length).is_some());
            assert!(placed.home(part.start, part.length + 1).is_none());
            assert!(placed.home(end - 1, 2).is_none());
            assert_eq!(placed.bank(part.start, part.length).is_some(), part.experts);
        }
        assert_eq!(resident.len(), 1005);
        // Alignment padding, an empty range and ranges past the arena.
        for (at, length) in [
            (300, 1),
            (511, 1),
            (18_108, 1),
            (18_175, 2),
            (0, 0),
            (TOTAL, 1),
            (u64::MAX, 1),
            (1, u64::MAX),
        ] {
            assert!(placed.home(at, length).is_none());
        }
        assert!(placed.bank(512, 33).is_none());
    }

    #[test]
    fn a_gap_an_overlap_or_a_broken_bank_is_refused() {
        type Change = fn(&mut Vec<Interval>);
        let changes: [Change; 9] = [
            |parts| parts.clear(),
            |parts| parts.retain(|part| part.start != 0),
            |parts| parts.retain(|part| part.start != 17_408),
            |parts| parts.push(part(0, 300, false)),
            |parts| parts[1].length = 600,
            |parts| parts[1].length = 0,
            |parts| parts[2].length -= 1,
            |parts| parts[0].length = u64::MAX,
            |parts| parts.iter_mut().for_each(|part| part.experts = false),
        ];
        for (i, change) in changes.iter().enumerate() {
            let mut parts = mixed();
            change(&mut parts);
            assert!(
                CachedArenaLayout::new(TOTAL, parts, 10).is_err(),
                "change {i}"
            );
        }
        for total in [0, TOTAL - 1, TOTAL + 1] {
            assert!(CachedArenaLayout::new(total, mixed(), 10).is_err());
        }
        for slots in [0, MIN_SLOTS - 1, EXPERTS + 1, usize::MAX] {
            assert!(CachedArenaLayout::new(TOTAL, mixed(), slots).is_err());
        }
    }

    /// The retained Q3 target: its bank strides, resident bytes and metadata.
    fn q3(slots: usize) -> CachedArenaLayout {
        const UP: u64 = 1_671_168;
        let (a, b, c) = (1_351_680, 1_671_168, 1_204_224);
        let down = [
            vec![a; 5],
            vec![b; 13],
            vec![a; 3],
            vec![b, a, c, c, c, b, c],
        ]
        .concat();
        let mut at = 4_399_715_584;
        let mut parts = vec![part(0, at, false)];
        for stride in down.into_iter().flat_map(|stride| [stride, UP]) {
            parts.push(part(at, 512 * stride, true));
            at += 512 * stride;
        }
        parts.push(part(at, 294_159, false));
        CachedArenaLayout::new(at + 294_159, parts, slots).unwrap()
    }

    #[test]
    fn a_charge_is_accepted_to_the_byte_and_refused_one_short() {
        const TABLES: u64 = 90_177_536;
        const HOST: u64 = 45_487_226_880 + 28 * (512 * 16 + 182 * 24);
        const DEVICE: u64 = 4_401_922_048 + 16_171_139_072 + TABLES;
        let placed = q3(182);
        assert_eq!(placed.banks.len(), 56);
        assert_eq!(placed.resident, 4_400_009_743);
        assert_eq!(placed.debit(DEVICE, HOST, TABLES), Ok((0, 0)));
        assert_eq!(placed.debit(DEVICE + 7, HOST + 9, TABLES), Ok((7, 9)));
        assert!(placed.debit(DEVICE - 1, HOST, TABLES).is_err());
        assert!(placed.debit(DEVICE, HOST - 1, TABLES).is_err());
        assert!(placed.debit(DEVICE, HOST, TABLES + 1).is_err());
        assert!(q3(183).debit(DEVICE, u64::MAX, TABLES).is_err());
        // Every expert in a slot is still a cached target with a host copy.
        assert_eq!(q3(512).cache, 45_487_226_880);
    }
}
