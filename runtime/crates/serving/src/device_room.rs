// =============================================================================
// File: device_room.rs
// Description: The room road across the models of one device under one byte budget (the memory plan's A12, point 2): one
//              use clock for every model's idle contexts, the models that are short of room, and which model gives back
//              next, oldest first by the owner's plain LRU. No ABI change: a model gives back through its own room road.
// Example: let room = DeviceRoom::new(); let seat = room.join(); seat.offer(Some(stamp)); if seat.should_give() { .. }
// =============================================================================
//! **The models of one device give their idle room back to each other, oldest first.**
//!
//! Several models on one card share one byte budget `P` (the device's ledger), so a block one model's idle seat or
//! cached prefix keeps is a block another model's request may be short of. Each model's runtime joins its device's
//! [`DeviceRoom`] and takes its use stamps from the room's one clock, so stamps compare across models. At every
//! committed safe point a model offers the stamp of its oldest idle context ([`RoomSeat::offer`]); a model whose
//! request was refused for room says so ([`RoomSeat::want`]); and the model whose offer is the oldest of the models that
//! are not short gives one context back through its own room road ([`RoomSeat::should_give`]), so the device evicts in
//! one LRU order whichever model holds the context. The short model asks again at its next admission; what a release
//! returns to the ledger is the backend's (a pool gives its tail back at the boundary).

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// **How long a model's want stands without being said again**: a request waiting for room is asked again at its model's
/// admissions, which say it again; a want nobody repeats (the client gone, the request seated elsewhere) stops taking the
/// other models' contexts after this.
pub const WANT_STANDS: Duration = Duration::from_secs(2);

/// **How long a model's want may be silent and still be the same episode**: a waiting request says its want again at
/// every refused attempt (10 ms to a second apart), so a want said within this of the model's last one is the same
/// request still waiting; one said after a longer silence is another wait (the first was seated or left). What a
/// giver bounds an irreversible give by: one dropped idle seat a want-episode ([`RoomSeat::others_want_episode`]), the
/// next only once the last had a move's patience to cure it.
pub const WANT_EPISODE_GAP: Duration = Duration::from_secs(5);

#[derive(Debug, Default)]
struct State {
    /// The one use clock: every stamp a joined model hands out.
    clock: u64,
    next_owner: u64,
    /// Each joined model's oldest idle context, `None` for a model with none.
    offers: BTreeMap<u64, Option<u64>>,
    /// The models a request was refused for room, with when it was last said, the bytes it is short of, where known, and
    /// whether a model gave for it since it was said.
    wanting: BTreeMap<u64, Want>,
    /// The models with a seated request that still has prompt to write ([`RoomSeat::writing`]).
    writing: std::collections::BTreeSet<u64>,
    /// The models an import just landed for, each until when it counts as a prompt about to be written
    /// ([`RoomSeat::landing`]).
    landing: BTreeMap<u64, Instant>,
    /// The flows each model has open ([`RoomSeat::live`]).
    live: BTreeMap<u64, usize>,
    /// How many wants were said on this device, of any model and any amount.
    wants_said: u64,
    /// The episodes begun on this device ([`WANT_EPISODE_GAP`]): the next one's number.
    episodes: u64,
    /// **The give on its way for each model's want** ([`RoomSeat::note_give`], the review of 71f5e223e: the stamp is the
    /// give itself): when another model gave room for it, sized for it from the same reading that sized the give.
    /// Consumed when the room lands where the give was for ([`RoomSeat::give_landed`]: the short seat's reservation
    /// succeeds, or the held seat's chunk fits; another seat of the model is not the landing), and spent once
    /// [`RoomSeat::give_on_its_way`]'s patience passes.
    given: BTreeMap<u64, Given>,
    /// What each model is called ([`RoomSeat::called`]).
    names: BTreeMap<u64, String>,
    /// How often each model committed a step or a chunk ([`RoomSeat::progressed`]).
    progress: BTreeMap<u64, u64>,
    /// **How many times a model of this device gave room the others can take** ([`RoomSeat::note_give`]): a model
    /// whose request waits for room reads it to ask again as soon as a give lands ([`RoomSeat::gives`]).
    gives: u64,
    /// Until when no model of the device moves an answer out for another ([`RoomSeat::turn_taken`]).
    turns_rest: Option<Instant>,
}

/// **One model's want of room**: when it was last said, the bytes it is short of where known, and whether a model gave
/// for it since (a want is given for once until it is said again: AMD's rerun of 2026-11-17, a giver at every decode
/// boundary spilled about thirty times for one want said once a second).
#[derive(Clone, Copy, Debug)]
struct Want {
    /// The episode this want belongs to ([`WANT_EPISODE_GAP`]).
    episode: u64,
    said: Instant,
    bytes: Option<u64>,
    served: bool,
}

impl State {
    /// The episode a want `owner` says at `now` belongs to: its last want's where that was said within
    /// [`WANT_EPISODE_GAP`], else a new one.
    fn episode_of(&mut self, owner: u64, now: Instant) -> u64 {
        match self.wanting.get(&owner) {
            Some(last) if now.saturating_duration_since(last.said) < WANT_EPISODE_GAP => {
                last.episode
            }
            _ => {
                self.episodes = self.episodes.saturating_add(1);
                self.episodes
            }
        }
    }

    /// The models whose want still stands at `now`.
    fn standing(&self, now: Instant) -> impl Iterator<Item = u64> + '_ {
        self.wanting
            .iter()
            .filter(move |(_, want)| now.saturating_duration_since(want.said) < WANT_STANDS)
            .map(|(owner, _)| *owner)
    }

    /// The models whose want still stands at `now` and nobody gave for since it was said.
    fn unserved(&self, now: Instant) -> impl Iterator<Item = u64> + '_ {
        self.wanting
            .iter()
            .filter(move |(_, want)| {
                !want.served && now.saturating_duration_since(want.said) < WANT_STANDS
            })
            .map(|(owner, _)| *owner)
    }
}

/// **A give on its way for one model's want** ([`RoomSeat::note_give`]): when it was first made, by which model, the bytes
/// on their way (`None` where the giver could not size them) and the bytes the want was short of when it was given for
/// (`None` for a want of no stated amount).
#[derive(Clone, Copy, Debug)]
struct Given {
    at: Instant,
    giver: u64,
    on_its_way: Option<u64>,
    needed: Option<u64>,
}

impl Given {
    /// **Whether the room on its way covers the want's gap** (the coordinator's fix of 2026-11-21, after AMD's two cold
    /// 32K prompts beside an idle 0.8B: four holds ran their whole patience for gives of a cached prompt, an idle seat and
    /// a 20 MB record against a gap of about 1 GB, +5.8 s to the first prompt's TTFT, and the chunk met the backend's
    /// spill anyway): only then is the give worth waiting for. A give of unknown size against a known gap is not; a want
    /// of no stated amount holds as before, bounded by the patience.
    const fn covers(self) -> bool {
        match (self.needed, self.on_its_way) {
            (Some(needed), Some(on_its_way)) => on_its_way >= needed,
            (Some(_), None) => false,
            (None, _) => true,
        }
    }
}

/// **The model a give was sized for** ([`RoomSeat::sized_want`]), handed to [`RoomSeat::note_give`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GiveTarget(u64);

/// **One device's room road across its models**: cloned handles share it.
#[derive(Clone, Debug, Default)]
pub struct DeviceRoom {
    state: Arc<Mutex<State>>,
}

fn lock(state: &Mutex<State>) -> MutexGuard<'_, State> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl DeviceRoom {
    /// A room no model has joined.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// **The device's one use clock**, for what a model stamps beside its seats (its cached prefixes): every stamp it hands
    /// out is one [`RoomSeat::tick`] would have.
    #[must_use]
    pub(crate) fn clock(&self) -> RoomClock {
        RoomClock { room: self.clone() }
    }

    /// **Joins a model**: its seat in the room, offering nothing and wanting nothing.
    #[must_use]
    pub fn join(&self) -> RoomSeat {
        let mut state = lock(&self.state);
        let owner = state.next_owner;
        state.next_owner += 1;
        state.offers.insert(owner, None);
        drop(state);
        RoomSeat {
            room: self.clone(),
            owner,
        }
    }
}

/// **A handle on a device's one use clock** ([`DeviceRoom::clock`]).
#[derive(Clone, Debug)]
pub(crate) struct RoomClock {
    room: DeviceRoom,
}

impl RoomClock {
    /// The next use stamp of the device's one clock, as [`RoomSeat::tick`].
    pub fn tick(&self) -> u64 {
        let mut state = lock(&self.room.state);
        state.clock = state.clock.saturating_add(1);
        state.clock
    }
}

/// **One model's seat in its device's room.**
#[derive(Debug)]
pub struct RoomSeat {
    room: DeviceRoom,
    owner: u64,
}

impl RoomSeat {
    /// The next use stamp of the device's one clock: strictly larger than every one any model of the device was handed.
    pub fn tick(&self) -> u64 {
        let mut state = lock(&self.room.state);
        state.clock = state.clock.saturating_add(1);
        state.clock
    }

    /// **Whether a seated request of this model still has prompt to write**, said for the other models of the device:
    /// their demotions nothing waits for start none beside its prompt passes ([`Self::others_writing`]).
    pub fn writing(&self, writing: bool) {
        let mut state = lock(&self.room.state);
        if writing {
            state.writing.insert(self.owner);
        } else {
            state.writing.remove(&self.owner);
        }
    }

    /// **The flows this model has open**, said for the other models of the device: under one byte budget a request of
    /// any model that ends frees room for all ([`Self::others_live`]).
    pub fn live(&self, flows: usize) {
        let mut state = lock(&self.room.state);
        if flows == 0 {
            state.live.remove(&self.owner);
        } else {
            state.live.insert(self.owner, flows);
        }
    }

    /// **This model committed a step or a chunk**: a request of another model that waits for its room waits on.
    pub fn progressed(&self) {
        let mut state = lock(&self.room.state);
        let count = state.progress.entry(self.owner).or_default();
        *count = count.wrapping_add(1);
    }

    /// **This model moved an answer out for another one of its own, and the device's next such move is not before `until`**: the
    /// copies stop the answers of every model of the card, so all of them share one time between two (ADR-0055, amendment of
    /// 2026-12-28).
    pub(crate) fn turn_taken(&self, until: Instant) {
        let mut state = lock(&self.room.state);
        state.turns_rest = state.turns_rest.max(Some(until));
    }

    /// Whether the device's last turn, of any model, is too recent for another `now`.
    #[must_use]
    pub(crate) fn turns_rest(&self, now: Instant) -> bool {
        lock(&self.room.state)
            .turns_rest
            .is_some_and(|until| now < until)
    }

    /// **What this model is called** in the line of a request that waited for it.
    pub fn called(&self, name: &str) {
        let mut state = lock(&self.room.state);
        state.names.insert(self.owner, name.to_owned());
    }

    /// The other models that offer something or have a flow open, each with what: `large(an-idle-context)`.
    #[must_use]
    pub fn others_offering(&self) -> String {
        let state = lock(&self.room.state);
        let others = state
            .offers
            .iter()
            .filter(|(owner, _)| **owner != self.owner);
        let words = others.filter_map(|(owner, offer)| {
            let what = match offer {
                Some(u64::MAX) => "a-live-seat-to-spill",
                Some(_) => "an-idle-context",
                None if state.live.contains_key(owner) => "a-request-in-flight",
                None => return None,
            };
            let name = state.names.get(owner);
            Some(format!(
                "{}({what})",
                name.map_or("unnamed", String::as_str)
            ))
        });
        words.collect::<Vec<_>>().join(",")
    }

    /// How often the other models of the device committed something so far.
    #[must_use]
    pub fn others_progress(&self) -> u64 {
        let state = lock(&self.room.state);
        let others = state
            .progress
            .iter()
            .filter(|(owner, _)| **owner != self.owner);
        others.fold(0, |sum, (_, count)| sum.wrapping_add(*count))
    }

    /// Whether another model of the device has a flow open.
    #[must_use]
    pub fn others_live(&self) -> bool {
        lock(&self.room.state)
            .live
            .keys()
            .any(|owner| *owner != self.owner)
    }

    /// **An import landed for a request of this model, which counts as a prompt about to be written until `until`**
    /// (`None` once its request is seated or none is awaited): said for the other models of the device as
    /// [`Self::writing`] is.
    pub fn landing(&self, until: Option<Instant>) {
        let mut state = lock(&self.room.state);
        match until {
            Some(until) => state.landing.insert(self.owner, until),
            None => state.landing.remove(&self.owner),
        };
    }

    /// Whether another model of the device has a prompt being written, or an import landed for one about to be.
    #[must_use]
    pub fn others_writing(&self) -> bool {
        let now = Instant::now();
        let state = lock(&self.room.state);
        state.writing.iter().any(|owner| *owner != self.owner)
            || state
                .landing
                .iter()
                .any(|(owner, until)| *owner != self.owner && *until > now)
    }

    /// The stamp of this model's oldest idle context, `None` for none.
    pub fn offer(&self, oldest: Option<u64>) {
        lock(&self.room.state).offers.insert(self.owner, oldest);
    }

    /// Whether a request of this model is waiting for room (said again at each refusal; it stands [`WANT_STANDS`]).
    pub fn want(&self, wanting: bool) {
        self.want_at(wanting, Instant::now());
    }

    /// **A request of this model is short of `bytes` of the device's room** (AMD's card check of 2026-11-17: an encode
    /// short of 504 blocks was given a whole 120K seat), so the model that gives gives that much and no more; `None` for a
    /// shortfall not known.
    pub fn want_bytes(&self, bytes: Option<u64>) {
        let mut state = lock(&self.room.state);
        state.wants_said = state.wants_said.saturating_add(1);
        let now = Instant::now();
        let episode = state.episode_of(self.owner, now);
        state.wanting.insert(
            self.owner,
            Want {
                episode,
                said: now,
                bytes,
                served: false,
            },
        );
    }

    fn want_at(&self, wanting: bool, now: Instant) {
        let mut state = lock(&self.room.state);
        if wanting {
            state.wants_said = state.wants_said.saturating_add(1);
            let episode = state.episode_of(self.owner, now);
            state.wanting.insert(
                self.owner,
                Want {
                    episode,
                    said: now,
                    bytes: None,
                    served: false,
                },
            );
        } else {
            state.wanting.remove(&self.owner);
        }
    }

    /// How many wants were said on this device so far, for a test of a want said once.
    #[cfg(test)]
    pub(crate) fn wants_said(&self) -> u64 {
        lock(&self.room.state).wants_said
    }

    /// **The most bytes another model of the device is short of now**, `None` while any standing want of another model
    /// does not say (a giver then gives one context) or none stands.
    #[must_use]
    pub fn others_wanted_bytes(&self) -> Option<u64> {
        let state = lock(&self.room.state);
        let now = Instant::now();
        let mut most = None;
        for (owner, want) in &state.wanting {
            if *owner == self.owner
                || want.served
                || now.saturating_duration_since(want.said) >= WANT_STANDS
            {
                continue;
            }
            most = Some(most.unwrap_or(0).max(want.bytes?));
        }
        most
    }

    /// **This model gave for every other model's standing want**: none is given for again until it is said again.
    pub fn served(&self) {
        let mut state = lock(&self.room.state);
        let owner = self.owner;
        for (wanting, want) in &mut state.wanting {
            if *wanting != owner {
                want.served = true;
            }
        }
    }

    /// **The episode of another model's want standing now** (the latest begun, where several stand), `None` where none
    /// stands: what a giver notes beside an irreversible give, so it makes one such give a wait, however often the
    /// waiting request says its want again and whatever the device's free memory does meanwhile.
    #[must_use]
    pub fn others_want_episode(&self) -> Option<u64> {
        let state = lock(&self.room.state);
        let now = Instant::now();
        state
            .wanting
            .iter()
            .filter(|(owner, want)| {
                **owner != self.owner && now.saturating_duration_since(want.said) < WANT_STANDS
            })
            .map(|(_, want)| want.episode)
            .max()
    }

    /// Moves every want's last saying `by` into the past, for a test of a wait that ended and another that began.
    #[cfg(test)]
    pub(crate) fn age_wants_for_test(&self, by: Duration) {
        let mut state = lock(&self.room.state);
        for want in state.wanting.values_mut() {
            want.said = want.said.checked_sub(by).unwrap_or(want.said);
        }
    }

    /// **Counts a give that gave room another model can take** (room on its way by a move, a spill that answered
    /// blocks, a cut that freed them, a dropped seat whose record the device shows back). Apart from [`Self::served`]
    /// (the review of 8b1bf21ec: an answer that gave nothing, every export put off or a seat dropped for no room,
    /// counted as a give and woke the waiting request at once, which was refused again and asked for the next seat).
    ///
    /// `bytes` is the room the give put on its way, `None` where the giver could not size it. A give for a want with one
    /// already on its way adds its bytes to it (the first give's time stands, so the patience is the first's); **one whose
    /// patience ([`crate::execute::ROOM_MOVE_PATIENCE`]) has passed is replaced** by the next give, its time new and its
    /// bytes from zero (the review of 01eb84714, its Medium: an expired entry took later gives' bytes and never held, so the
    /// asker gave its own live context where a later, covering give was on its way).
    pub(crate) fn note_give(&self, target: Option<GiveTarget>, bytes: Option<u64>) {
        let mut state = lock(&self.room.state);
        state.gives = state.gives.saturating_add(1);
        // **the give is named for the want it was sized for** ([`Self::sized_want`], read before the give and before
        // [`Self::served`]: the review of 71f5e223e, its M1)
        if let Some(GiveTarget(target)) = target {
            let needed = state.wanting.get(&target).and_then(|want| want.bytes);
            let owner = self.owner;
            let now = Instant::now();
            if state.given.get(&target).is_some_and(|given| {
                now.saturating_duration_since(given.at) >= crate::execute::ROOM_MOVE_PATIENCE
            }) {
                state.given.remove(&target);
            }
            let given = state.given.entry(target).or_insert(Given {
                at: now,
                giver: owner,
                on_its_way: Some(0),
                needed,
            });
            given.on_its_way = given
                .on_its_way
                .zip(bytes)
                .map(|(was, more)| was.saturating_add(more));
            given.needed = needed.or(given.needed);
            given.giver = owner;
        }
    }

    /// **The want a give of this model is sized for now** ([`Self::others_wanted_bytes`]'s reading: the other models'
    /// standing wants nobody gave for since they were said): the largest in bytes, or, where a standing want says no
    /// amount, the one of those said first; `None` where none stands. Read before the give, and handed to
    /// [`Self::note_give`] once it gave.
    #[must_use]
    pub(crate) fn sized_want(&self) -> Option<GiveTarget> {
        let state = lock(&self.room.state);
        let now = Instant::now();
        let owner = self.owner;
        let standing: Vec<(u64, Want)> = state
            .wanting
            .iter()
            .filter(|(wanting, want)| {
                **wanting != owner
                    && !want.served
                    && now.saturating_duration_since(want.said) < WANT_STANDS
            })
            .map(|(wanting, want)| (*wanting, *want))
            .collect();
        let sized = if standing.iter().all(|(_, want)| want.bytes.is_some()) {
            standing
                .iter()
                .max_by_key(|(_, want)| (want.bytes, std::cmp::Reverse(want.said)))
        } else {
            standing
                .iter()
                .filter(|(_, want)| want.bytes.is_none())
                .min_by_key(|(_, want)| want.said)
        };
        sized.map(|(target, _)| GiveTarget(*target))
    }

    /// **This model's gives that are on their way are withdrawn** (the review of e7fe3ec14, its L4): a move counted as a
    /// give (an export enqueued) failed, so the room will not come; the models it was named for give their own live
    /// context at once rather than wait out the patience.
    pub fn withdraw_gives(&self) {
        let owner = self.owner;
        lock(&self.room.state)
            .given
            .retain(|_, given| given.giver != owner);
    }

    /// **The room a give on its way for this model was for has landed** (its chunk fits the card now): the give is
    /// consumed, and nothing holds for it any more.
    pub fn give_landed(&self) {
        lock(&self.room.state).given.remove(&self.owner);
    }

    /// **Whether another model gave room for this model's want and the room is still on its way** (the idle-before-live
    /// order, the coordinator's conditions of 2026-11-21: no hold unless a named give is on its way): a give sized for
    /// this model's want ([`Self::note_give`]) was made less than `patience` ago and has not landed (its room reserved or
    /// its chunk fitting, which consume it). A want no model gave for answers `false`, and so does one whose give landed:
    /// the asker then gives its own live context at once, as before. The driver bounds each hold by its own start as well.
    /// One want a model (the review of e7fe3ec14, its L2): two seats short at once share it, and the first to land
    /// consumes it, so the other gives its own live context as before — the safe side. **And only a give that covers the
    /// want's gap holds** ([`Given::covers`]): a smaller one shrinks what the asker's own road gives, and is not waited
    /// for.
    #[must_use]
    pub fn give_on_its_way(&self, patience: Duration) -> bool {
        let state = lock(&self.room.state);
        let now = Instant::now();
        state.given.get(&self.owner).is_some_and(|given| {
            now.saturating_duration_since(given.at) < patience && given.covers()
        })
    }

    /// **How many gives of room this device has seen** (any model's, [`Self::note_give`]): a waiting request is asked
    /// again when it moves, instead of at its next timed retry (AMD's two-model cell of 2026-11-20: the room another
    /// model gave was read only at the waiting model's once-a-second retry).
    #[must_use]
    pub fn gives(&self) -> u64 {
        lock(&self.room.state).gives
    }

    /// **Whether this model gives one idle context back now**: another model is short of room, this model is not, and
    /// its offer is the oldest among the models that are not short (ties to the earlier joined).
    #[must_use]
    pub fn should_give(&self) -> bool {
        self.should_give_at(Instant::now())
    }

    fn should_give_at(&self, now: Instant) -> bool {
        let state = lock(&self.room.state);
        let standing: Vec<u64> = state.standing(now).collect();
        if standing.contains(&self.owner) || !state.unserved(now).any(|owner| owner != self.owner) {
            return false;
        }
        let oldest = state
            .offers
            .iter()
            .filter(|(owner, _)| !standing.contains(*owner))
            .filter_map(|(owner, stamp)| stamp.map(|stamp| (stamp, *owner)))
            .min();
        oldest.is_some_and(|(_, owner)| owner == self.owner)
    }

    /// **Whether another model of the device holds an idle context it could give back**: a request of this model refused
    /// for room may wait for it instead of being answered `429`.
    #[must_use]
    pub fn others_offer(&self) -> bool {
        lock(&self.room.state)
            .offers
            .iter()
            .any(|(owner, stamp)| *owner != self.owner && stamp.is_some())
    }

    /// **Whether another model of the device holds an idle context**: a seat between requests or a cached prefix no
    /// request holds, never a live seat it could spill (which a model that spills seats offers last of all, the newest
    /// stamp there is). What a want of no stated amount can be given: such a want spills no live seat.
    #[must_use]
    pub fn others_offer_idle(&self) -> bool {
        lock(&self.room.state).offers.iter().any(|(owner, stamp)| {
            *owner != self.owner && stamp.is_some_and(|stamp| stamp != u64::MAX)
        })
    }

    /// Whether any other model of the device is short of room now.
    #[must_use]
    pub fn others_want(&self) -> bool {
        let state = lock(&self.room.state);
        state
            .standing(Instant::now())
            .any(|owner| owner != self.owner)
    }
}

impl Drop for RoomSeat {
    fn drop(&mut self) {
        let mut state = lock(&self.room.state);
        state.offers.remove(&self.owner);
        state.wanting.remove(&self.owner);
        state.given.remove(&self.owner);
        state.writing.remove(&self.owner);
        state.landing.remove(&self.owner);
        state.live.remove(&self.owner);
        state.names.remove(&self.owner);
        state.progress.remove(&self.owner);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A give is named for the want it was sized for, and a landed give holds nothing** (the reviews of 686098155, its
    /// M1, and of 71f5e223e, its M1 and M2): A says 100 bytes, G gives sized for A, A is stamped; another seat of A
    /// reserving takes A's want back and leaves the give on its way; the short seat's landing consumes it; B then says 10 bytes, A's want is said again but served,
    /// G gives sized for B: B is stamped and A is not; once B's chunk fits (`give_landed`) B's stamp is gone too. With
    /// wants of no amount, the first said is the one sized for.
    ///
    /// **Mutations (run).** Size the give from every standing want (served ones included): A is stamped by B's give.
    /// Keep the stamp past the landing: A still reads a give on its way.
    #[test]
    fn a_give_is_named_for_the_want_it_was_sized_for_and_a_landed_give_holds_nothing() {
        let room = DeviceRoom::new();
        let a = room.join();
        let b = room.join();
        let giver = room.join();
        let patience = Duration::from_secs(60);
        a.want_bytes(Some(100));
        let target = giver.sized_want();
        giver.served();
        giver.note_give(target, Some(100));
        assert!(a.give_on_its_way(patience), "the sized want was not named");
        // another seat of A reserved: the want is taken back, the give still on its way; A's short seat then reserves
        a.want(false);
        assert!(
            a.give_on_its_way(patience),
            "another seat's reservation took the give"
        );
        a.give_landed();
        assert!(!a.give_on_its_way(patience), "a landed give still holds");
        // A says its want again (served by then), B says its own: the give is sized for B alone
        a.want_bytes(Some(100));
        giver.served();
        b.want_bytes(Some(10));
        let target = giver.sized_want();
        giver.served();
        giver.note_give(target, Some(10));
        assert!(
            b.give_on_its_way(patience),
            "the want the give was sized for was not named"
        );
        assert!(
            !a.give_on_its_way(patience),
            "a served want was stamped by another's give"
        );
        b.give_landed();
        assert!(
            !b.give_on_its_way(patience),
            "a landed chunk's give still holds"
        );
        // wants of no amount: the one said first is sized for
        let room = DeviceRoom::new();
        let first = room.join();
        let second = room.join();
        let giver = room.join();
        first.want_bytes(None);
        second.want_bytes(None);
        let target = giver.sized_want();
        giver.note_give(target, None);
        assert!(first.give_on_its_way(patience));
        assert!(!second.give_on_its_way(patience));
    }

    /// **A hold is taken only where the gives on their way cover the want's gap** (the coordinator's fix of 2026-11-21,
    /// AMD's two cold 32K prompts beside an idle 0.8B, P about 2.5 GB): a want of about 1 GB given 20 MB holds nothing,
    /// so the asker's own road (the backend's spill) runs at once as it does alone; gives that add up to the gap hold;
    /// a give the giver could not size holds nothing against a known gap; a want of no stated amount holds as before.
    ///
    /// **Mutation (run).** Hold for any give on its way, its bytes unread: the 20 MB give holds and this fails.
    #[test]
    fn a_hold_is_taken_only_where_the_gives_cover_the_gap() {
        let patience = Duration::from_secs(2);
        let gap = 1_000_000_000_u64;
        let room = DeviceRoom::new();
        let asker = room.join();
        let giver = room.join();
        asker.want_bytes(Some(gap));
        let target = giver.sized_want();
        giver.served();
        giver.note_give(target, Some(20 << 20));
        assert!(
            !asker.give_on_its_way(patience),
            "a 20 MB give held a 1 GB want"
        );
        // more given for the same want, now covering it
        asker.want_bytes(Some(gap));
        let target = giver.sized_want();
        giver.served();
        giver.note_give(target, Some(gap));
        assert!(
            asker.give_on_its_way(patience),
            "gives covering the gap did not hold"
        );
        // a give of no known size against a known gap
        let room = DeviceRoom::new();
        let asker = room.join();
        let giver = room.join();
        asker.want_bytes(Some(gap));
        let target = giver.sized_want();
        giver.note_give(target, None);
        assert!(!asker.give_on_its_way(patience), "an unsized give held");
        // a want of no stated amount
        let room = DeviceRoom::new();
        let asker = room.join();
        let giver = room.join();
        asker.want_bytes(None);
        let target = giver.sized_want();
        giver.note_give(target, Some(1));
        assert!(
            asker.give_on_its_way(patience),
            "an unsized want no longer holds"
        );
    }

    /// **A give past its patience is replaced by the next one** (the review of 01eb84714, its Medium): a first give that
    /// did not cover the gap expires; a second, covering give for the same want holds, its time its own.
    ///
    /// **Mutation (run).** Keep the expired entry and add to it: the second give never holds and this fails.
    #[test]
    fn a_give_past_its_patience_is_replaced_by_the_next() {
        let patience = crate::execute::ROOM_MOVE_PATIENCE;
        let gap = 1_000_000_000_u64;
        let room = DeviceRoom::new();
        let asker = room.join();
        let giver = room.join();
        asker.want_bytes(Some(gap));
        let target = giver.sized_want();
        giver.served();
        giver.note_give(target, Some(20 << 20));
        // the first give's patience passes
        {
            let mut state = lock(&room.state);
            for given in state.given.values_mut() {
                given.at = given.at.checked_sub(patience * 2).unwrap_or(given.at);
            }
        }
        asker.want_bytes(Some(gap));
        let target = giver.sized_want();
        giver.served();
        giver.note_give(target, Some(gap));
        assert!(
            asker.give_on_its_way(patience),
            "a covering give after an expired one did not hold"
        );
    }

    /// **A model's prompt being written is the other models' to see, and goes with its word or its seat**: one model
    /// saying it makes it true for the other and not for itself; taking it back, or the model leaving the device, clears
    /// it.
    ///
    /// **Mutation.** Leave the owner in `writing` at the seat's drop: the last assertion fails.
    #[test]
    fn a_prompt_being_written_is_the_other_models_to_see_and_goes_with_its_seat() {
        let room = DeviceRoom::new();
        let (first, second) = (room.join(), room.join());
        assert!(!first.others_writing() && !second.others_writing());
        first.writing(true);
        assert!(second.others_writing(), "the other model does not see it");
        assert!(
            !first.others_writing(),
            "a model sees its own word as another's"
        );
        first.writing(false);
        assert!(!second.others_writing(), "the word taken back still stands");
        first.writing(true);
        drop(first);
        assert!(
            !second.others_writing(),
            "a model gone from the device still writes"
        );
        // a model's open flows are the others' to see, and go with its word or its seat
        let fourth = room.join();
        assert!(!second.others_live());
        fourth.live(2);
        assert!(
            second.others_live(),
            "the other model's open flows are not seen"
        );
        assert!(
            !fourth.others_live(),
            "a model sees its own flows as another's"
        );
        fourth.live(0);
        assert!(!second.others_live());
        fourth.live(1);
        drop(fourth);
        assert!(
            !second.others_live(),
            "a model gone from the device is still live"
        );
        // an import landed for a model counts for the others until its time, and goes with its word
        let third = room.join();
        third.landing(Some(Instant::now() + std::time::Duration::from_secs(60)));
        assert!(
            second.others_writing(),
            "the other model does not see the landing"
        );
        assert!(
            !third.others_writing(),
            "a model sees its own landing as another's"
        );
        third.landing(Some(Instant::now()));
        assert!(
            !second.others_writing(),
            "a landing past its time still counts"
        );
        third.landing(Some(Instant::now() + std::time::Duration::from_secs(60)));
        third.landing(None);
        assert!(
            !second.others_writing(),
            "a landing taken back still counts"
        );
    }

    /// The device evicts in one LRU order: of the models that are not short, the one holding the oldest idle context gives
    /// back, never the short model itself, and nobody gives while no model is short.
    ///
    /// **Mutation.** Let the short model give, pick the newest offer, or give while nobody wants: this fails.
    #[test]
    fn the_oldest_idle_context_on_the_device_goes_first_whichever_model_holds_it() {
        let room = DeviceRoom::new();
        let (a, b, c) = (room.join(), room.join(), room.join());
        let old = b.tick();
        let newer = c.tick();
        let newest = a.tick();
        assert!(old < newer && newer < newest, "one clock for the device");
        a.offer(Some(newest));
        b.offer(Some(old));
        c.offer(Some(newer));
        assert!(!a.should_give() && !b.should_give() && !c.should_give());
        a.want(true);
        assert!(b.should_give(), "b holds the oldest context");
        assert!(a.others_offer());
        assert!(!c.should_give() && !a.should_give());
        assert!(b.others_want() && !a.others_want());
        // b has nothing left: c's is now the oldest
        b.offer(None);
        assert!(c.should_give());
        // the short model's own context is never taken by this road, even when it is the oldest
        c.offer(None);
        a.offer(Some(1));
        assert!(!a.should_give() && !b.should_give() && !c.should_give());
        a.want(false);
        assert!(!b.should_give());
        drop(b);
        c.offer(Some(5));
        a.want(true);
        assert!(c.should_give());
    }

    /// **A want says how much it is short**, the largest of the other models' wants; one that does not say makes the
    /// shortfall unknown.
    ///
    /// **Mutation.** Answer the giver's own want, or the smallest: this fails.
    #[test]
    fn a_want_says_how_much_room_it_is_short_of() {
        let room = DeviceRoom::new();
        let (a, b, giver) = (room.join(), room.join(), room.join());
        assert_eq!(giver.others_wanted_bytes(), None);
        a.want_bytes(Some(4096));
        b.want_bytes(Some(1 << 20));
        giver.want_bytes(Some(1 << 30));
        assert_eq!(giver.others_wanted_bytes(), Some(1 << 20));
        b.want(true);
        assert_eq!(
            giver.others_wanted_bytes(),
            None,
            "a want that does not say"
        );
    }

    /// A want nobody says again stops taking the other models' contexts after [`WANT_STANDS`]; said again, it stands.
    ///
    /// **Mutation.** Let a want stand for ever: this fails.
    #[test]
    fn a_want_not_said_again_lapses() {
        let room = DeviceRoom::new();
        let (short, idle) = (room.join(), room.join());
        idle.offer(Some(idle.tick()));
        let then = Instant::now();
        short.want_at(true, then);
        assert!(idle.should_give_at(then));
        let later = then + WANT_STANDS;
        assert!(!idle.should_give_at(later), "the want lapsed");
        short.want_at(true, later);
        assert!(idle.should_give_at(later));
    }
}
