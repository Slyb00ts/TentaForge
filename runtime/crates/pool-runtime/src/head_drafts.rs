// =============================================================================
// File: head_drafts.rs
// Description: The host half of drafting with a model's own prediction head (NemoChonk Nano's), which every backend shares: what
//              the head has not read of a seat yet, a verify's rows until their commit, the seats drafted for beside the one that
//              asks, each to its own depth, and the drafts kept until their seat asks. A backend supplies the head's pass and the
//              place a readout lies in.
// Example: let (mut draft, mut parts) = HeadDraft::begin(&mut seats, asks)?; while !parts.is_empty() { parts = draft.next(&mut seats, pass(&parts)?); }
// =============================================================================

//! **The head reads a row for every position of a seat: its token beside the target's readout of the position before.** The
//! target's passes leave the readouts of a drafting seat's rows, and the rows wait here ([`HeadSeat`]) until the seat is asked
//! for a draft. So a prompt pays for the readouts of its last [`READ_ROWS`] rows alone, and a seat nobody asks for drafts pays
//! for no pass of the head.
//!
//! **A readout is whatever the backend names it by** (`R`): a row copied to the host, or a place on the device.
//!
//! **A draft is as long as its seat asked for, or shorter, never longer**: the host verifies what it asked for and has no room
//! for more. Seats drafted for in the same passes each leave behind the last token of their own ([`HeadDraft`]), and a kept
//! draft is cut to what its seat asks for when it does.
//!
//! **A draft ends where the head is unsure**, by [`crate::head_chance`], on a backend whose head says how sure it is
//! ([`HeadToken::share`]). It may end up empty, and that is what its seat is answered: no pass runs again for it.
//!
//! **A draft may be made behind a check that nobody has read** ([`rides_behind`]): the device chooses the rows the head goes on
//! from by its own picks, while the host commits and sends what the check answered. What the host commits may be another text, so
//! such a draft answers a seat only where the rows it read are the ones the seat now owes ([`HeadDraft::answered_behind`]), and
//! is dropped otherwise. Nothing is taken back: the ring's rows behind the seat's own are written over by the next draft, as
//! those of a refused draft are.
//!
//! **A ring is a request's, from its first rows until it ends or the gate lets it go** ([`HeadRings`]). There are fewer rings than
//! seats: a crowd that is larger writes faster without drafts, and a ring for each of its seats would take the memory of their
//! caches.

use crate::head_chance::DraftChance;
use std::collections::{BTreeMap, VecDeque};
use std::ops::Range;

/// **The rows of a seat the head has read before its first draft**, at most: its prompt's last ones, as many as its ring holds.
/// Over twelve prompts of 1K to 29K tokens the target keeps 2.01 tokens a round of two drafts, where a head that had read 256
/// rows had 1.88 (`evidence/TF-P02-142/amd-head-reads-2048-rows-20261225.md`).
pub const READ_ROWS: usize = 2048;
/// **The places of a ring after a row's own that the row does not see**, round the ring. A draft reads each token it guesses as a
/// row, and those the target refuses stay in the ring until the seat's own rows come over them. Once the ring has gone round they
/// lie where a full ring has its oldest rows, right behind the newest one, and a head that sees them drafts behind words nobody
/// wrote. A draft may read this many rows ahead, so it has at most one token more.
pub const AHEAD_ROWS: usize = 8;
/// The first row of its seat that the row at `place` sees, both counted from the seat's first in the ring: none that a draft may
/// have written over. It depends on nothing but the place, so a draft has the same bits whatever was refused before it.
#[must_use]
pub const fn first_seen(place: usize) -> usize {
    (place + 1).saturating_sub(READ_ROWS - AHEAD_ROWS)
}
/// The readout places a backend sets aside for each seat, which all seats share: few of them wait for the head at once, and a
/// prompt that finds fewer free leaves the readouts of its last rows alone.
pub const SEAT_READOUTS: usize = 256 + 8;
/// The rows that a seat nobody drafts for keeps where another seat's rows find no place ([`make_room`]): the head keeps 1.88
/// tokens a round behind so many, 2.01 behind [`READ_ROWS`].
pub const KEPT_ROWS: usize = 256;
/// The rounds without an ask after which nobody drafts for a seat.
const UNASKED_ROUNDS: u32 = 8;
/// **What the head still reads of new prompts before the target's next pass**: one ring's worth, whoever asks. Fifteen seats of
/// NemoChonk Nano on two R9700s that drafted for the first time in one round had it wait 108 ms for the head, and all 32 took
/// 194 ms from the clients (`evidence/TF-P02-142/amd-many-clients-20261226.md`). A seat that is left behind drafts nothing and is
/// read on in the next round.
#[derive(Clone, Copy, Debug, Default)]
pub struct CatchingUp {
    read: usize,
}

impl CatchingUp {
    /// Whether another pass of at most `rows` rows is read in this round.
    #[must_use]
    pub const fn takes(&self, rows: usize) -> bool {
        self.read + rows <= READ_ROWS
    }

    /// A pass read so many.
    pub const fn took(&mut self, rows: usize) {
        self.read += rows;
    }
}

/// How many drafts made for a seat beside others it may leave before none is made any more.
const QUIET_DRAFTS: u32 = 4;

/// **The rings that hold what the head has read**, and the seats that have them.
#[derive(Debug, Default)]
pub struct HeadRings {
    taken: BTreeMap<usize, usize>,
    spare: Vec<usize>,
}

impl HeadRings {
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self {
            taken: BTreeMap::new(),
            spare: (0..count).rev().collect(),
        }
    }

    /// **Whether the seat's next rows are the head's to read**: not where the gate let its request go or every ring is another
    /// request's. A request that finds a ring late begins there with nothing read, so no row of the ring's last holder is
    /// read for it.
    pub fn joins<R: Clone>(&mut self, seat: usize, own: &mut HeadSeat<R>) -> bool {
        if own.is_let_go() {
            return false;
        }
        if self.of(seat).is_none() {
            if !self.take(seat) {
                return false;
            }
            own.clear();
        }
        true
    }

    /// Gives the seat a ring, where it has none. `false` where other seats have them all.
    pub fn take(&mut self, seat: usize) -> bool {
        if !self.taken.contains_key(&seat) {
            let Some(ring) = self.spare.pop() else {
                return false;
            };
            self.taken.insert(seat, ring);
        }
        true
    }

    /// The ring of the seat goes to the next one that asks. Its rows are nobody's.
    pub fn give(&mut self, seat: usize) {
        self.spare.extend(self.taken.remove(&seat));
    }

    #[must_use]
    pub fn of(&self, seat: usize) -> Option<usize> {
        self.taken.get(&seat).copied()
    }
}

/// A row the head reads: the position of its seat, the token there, and the target's readout of the position before it, none
/// before the first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadRow<R> {
    pub position: usize,
    pub token: u32,
    pub before: Option<R>,
}

/// A row of a verify nobody has committed: its token, its readout and what the target picked behind it.
struct Unsure<R> {
    token: u32,
    readout: R,
    pick: Option<u32>,
}

/// Tokens proposed behind `token`, which stands at `position`.
struct Kept {
    position: usize,
    token: u32,
    drafts: Vec<u32>,
}

/// **What the host keeps of a seat for the prediction head.**
pub struct HeadSeat<R> {
    /// The rows of the seat's own positions the head has read, and those a draft that runs has put behind them. The next rows
    /// are written over a draft's.
    read: usize,
    drafted: usize,
    /// Its rows the head has not read, the last [`READ_ROWS`] of them.
    owed: VecDeque<HeadRow<R>>,
    /// The last position the seat holds, and its readout.
    last: Option<(usize, R)>,
    unsure: Vec<Unsure<R>>,
    /// The position and the token of the row the last draft began with: behind `read`, and the seat's own once a pass brings it.
    begun: Option<(usize, u32)>,
    /// What the target picked behind the last position.
    picked: Option<u32>,
    kept: Option<Kept>,
    /// The draft the device made behind the seat's last check, until the seat asks or its rows move on.
    behind: Option<DraftedBehind>,
    /// Whether the host asks it for drafts, how many it last asked for and at which position, and the drafts made for it
    /// since.
    asked: bool,
    wants: usize,
    answered: Option<usize>,
    quiet: u32,
    /// The rounds that ended since the seat last asked or ran a row of its prompt.
    unasked: u32,
    let_go: bool,
    /// Where the prompt its next prompt rows belong to ends.
    prompt_end: Option<usize>,
}

impl<R> Default for HeadSeat<R> {
    fn default() -> Self {
        Self {
            read: 0,
            drafted: 0,
            owed: VecDeque::new(),
            last: None,
            unsure: Vec::new(),
            begun: None,
            picked: None,
            kept: None,
            behind: None,
            asked: false,
            wants: 0,
            answered: None,
            quiet: 0,
            unasked: 0,
            let_go: false,
            prompt_end: None,
        }
    }
}

/// A backend's seat, which holds a [`HeadSeat`].
pub trait DraftsWithHead<R> {
    fn head_seat(&mut self) -> &mut HeadSeat<R>;
}

impl<R> DraftsWithHead<R> for HeadSeat<R> {
    fn head_seat(&mut self) -> &mut Self {
        self
    }
}

impl<R: Clone> HeadSeat<R> {
    /// A request begins: nothing is read, and the seat may draft again.
    pub fn begin(&mut self) {
        self.clear();
        self.let_go = false;
    }

    /// The head has read nothing of the seat.
    pub fn clear(&mut self) {
        *self = Self {
            let_go: self.let_go,
            prompt_end: self.prompt_end,
            ..Self::default()
        };
    }

    /// The host's gate let the request go: the head reads nothing more of it until the next begins.
    pub fn let_go(&mut self) {
        self.clear();
        self.let_go = true;
    }

    #[must_use]
    pub const fn is_let_go(&self) -> bool {
        self.let_go
    }

    /// Where the prompt of the seat's next prompt rows ends.
    pub const fn note_prompt_end(&mut self, prompt_end: Option<usize>) {
        self.prompt_end = prompt_end;
    }

    /// A round of the model has ended, whether the seat was in it or not: a request that is over runs no more rows, and what it
    /// left for the head is still there.
    pub const fn round_ended(&mut self) {
        self.unasked = self.unasked.saturating_add(1);
    }

    /// Rows of the seat's prompt run: its first ask is still to come.
    pub const fn runs_prompt(&mut self) {
        self.unasked = 0;
    }

    /// The head's rows of the seat, those of a draft that runs among them: where its next row is written.
    #[must_use]
    pub const fn written(&self) -> usize {
        self.read + self.drafted
    }

    /// **How many of the last rows of `positions` a pass leaves the readouts of**: every decode row, and of a prompt its last
    /// [`READ_ROWS`], at most `share` in one pass.
    #[must_use]
    pub fn reads(&self, prompt: bool, positions: &Range<usize>, share: usize) -> usize {
        if self.let_go {
            return 0;
        }
        if !prompt {
            return positions.len();
        }
        let end = self.prompt_end.unwrap_or(positions.end);
        let from = end.saturating_sub(READ_ROWS).max(positions.start);
        positions.end.saturating_sub(from).min(share)
    }

    /// The seat's `position` holds `token`; the target left `readout` of it and picked `pick` behind it.
    pub fn saw(&mut self, position: usize, token: u32, readout: R, pick: Option<u32>) {
        self.kept = None;
        self.picked = pick;
        let before = self.last.replace((position, readout));
        if self.begun.take() == Some((position, token)) {
            self.read += 1;
            return;
        }
        let before = match before {
            Some((at, own)) if at + 1 == position => Some(own),
            None if position == 0 => None,
            // the rows before are not known: the head reads on from the next
            _ => return,
        };
        self.owed.push_back(HeadRow {
            position,
            token,
            before,
        });
        if self.owed.len() > READ_ROWS {
            self.owed.pop_front();
        }
    }

    /// The seat's `position` holds a row of an image: the head reads tokens alone.
    pub fn saw_image(&mut self, position: usize, readout: R) {
        self.last = Some((position, readout));
    }

    /// **The head has read the rows of a prompt as the target ran it**, all up to the position `end`, and the target left
    /// `readout` of the last one, none where there was no place for it. A backend whose head keeps a row for every position of a
    /// seat says so in place of [`Self::saw`].
    pub fn stored(&mut self, end: usize, readout: Option<R>) {
        self.clear();
        self.last = end.checked_sub(1).zip(readout);
    }

    /// The readout of the position in front of `position`, where the seat's last row is that one.
    #[must_use]
    pub fn readout_before(&self, position: usize) -> Option<&R> {
        let (at, own) = self.last.as_ref()?;
        (at + 1 == position).then_some(own)
    }

    /// The next row of a verify, which is the seat's once [`Self::commit`] says so.
    pub fn verified(&mut self, token: u32, readout: R, pick: Option<u32>) {
        self.unsure.push(Unsure {
            token,
            readout,
            pick,
        });
    }

    /// **What was drawn behind row `row` of the seat's last pass** stands for the target's own pick, `None` where its row has no
    /// number: the next token of a sampled seat is the draw. A verify whose rows were kept before it was drawn from has one row.
    pub fn drew(&mut self, row: usize, pick: Option<u32>) {
        match self.unsure.get_mut(row) {
            Some(own) => own.pick = pick,
            None => self.picked = pick,
        }
    }

    /// The first `kept` rows of the verify that began at `first` are the seat's.
    pub fn commit(&mut self, first: usize, kept: usize) {
        self.kept = None;
        let rows = std::mem::take(&mut self.unsure).into_iter().take(kept);
        for (own, position) in rows.zip(first..) {
            self.saw(position, own.token, own.readout, own.pick);
        }
    }

    /// Whether the head can draft behind the last of the `held` positions of the seat.
    #[must_use]
    pub fn can_draft(&self, held: usize) -> bool {
        !self.let_go && self.last.as_ref().map(|own| own.0 + 1) == Some(held)
    }

    /// **Where the head goes on behind a verify that has not run**, whose rows begin with `token` at `first`: how many rows it
    /// will have read once that one is the seat's, and how many tokens the seat last asked for. None where a row before it is
    /// owed or nobody asks. The backend that drafts so compares the rows it read with those the verify's commit leaves.
    #[must_use]
    pub fn goes_on_behind(&self, first: usize, token: u32) -> Option<(usize, usize)> {
        let read = self.begun == Some((first, token)) && self.owed.is_empty();
        (read && self.asked && self.wants > 0 && !self.let_go)
            .then_some((self.read + 1, self.wants))
    }

    /// **What the device drafted behind the seat's last check**, told once the host has read it. The next pass over the seat's
    /// rows drops what nobody asked for.
    pub fn drafted_behind(&mut self, drafted: DraftedBehind) {
        self.behind = Some(drafted);
    }

    /// Another pass runs over rows of the seat, so what was drafted behind the last one is none.
    pub fn forget_behind(&mut self) {
        self.behind = None;
    }

    /// **The seat asks for `depth` tokens behind `token` at `position`**: those kept for it, no more than it asks for, or `None`
    /// where a draft has to run. A kept draft may be empty: the head was unsure of its first token.
    pub fn asks(&mut self, position: usize, token: u32, depth: usize) -> Option<Vec<u32>> {
        (self.asked, self.quiet, self.wants) = (true, 0, depth);
        self.unasked = 0;
        self.answered = Some(position);
        let mut kept = self.kept.take()?;
        if (kept.position, kept.token) != (position, token) {
            return None;
        }
        kept.drafts.truncate(depth);
        Some(kept.drafts)
    }

    /// **The first rows the seat owes the head**, at most `most` of them for one pass, while it owes more than the `beside` a
    /// draft's first pass reads beside its own. The pass that read them is told by [`Self::has_read`].
    pub fn owes(&mut self, beside: usize, most: usize) -> Option<Vec<HeadRow<R>>> {
        let rows = self.owed.len().min(most);
        self.is_behind(beside)
            .then(|| self.owed.drain(..rows).collect())
    }

    /// Whether the head has to read rows of the seat in a pass of their own before it can draft: [`Self::owes`] has some.
    #[must_use]
    pub fn is_behind(&self, beside: usize) -> bool {
        self.owed.len() > beside
    }

    /// The head has read `rows` more of the seat's rows.
    pub const fn has_read(&mut self, rows: usize) {
        self.read += rows;
    }
}

/// A draft of a seat: up to `depth` tokens behind `token`, which stands at `position`, the seat's first free one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadAsk {
    pub seat: usize,
    pub position: usize,
    pub token: u32,
    pub depth: usize,
}

/// **Takes readouts back from a seat that nobody drafts for**, the one that owes the head the most rows: its last
/// [`KEPT_ROWS`] stay, and the head goes on from there once the seat is asked again. `false` where no seat has more. A backend
/// calls it only where rows of a pass find no place, whose seat would lose everything the head knows of it.
pub fn make_room<R: Clone>(seats: &mut [impl DraftsWithHead<R>]) -> bool {
    let owing = seats.iter_mut().map(DraftsWithHead::head_seat);
    let owing = owing.filter(|own| own.unasked >= UNASKED_ROUNDS && own.owed.len() > KEPT_ROWS);
    let Some(most) = owing.max_by_key(|own| own.owed.len()) else {
        return false;
    };
    let gone = most.owed.len() - KEPT_ROWS;
    most.owed.drain(..gone);
    true
}

/// **The other seats drafted for beside `seat`**, as many as a pass of `pass_rows` holds the rows of: those that have been
/// asking, were not answered at the position they stand at, and whose next token their last pass chose. `held` are the
/// positions of each seat, none for one that cannot be drafted for now.
///
/// Beside a seat whose draft was made behind its check only the others that have one too: no pass runs for the first, and one for
/// the others alone may be for seats that nobody asks for.
pub fn drafted_beside<R: Clone>(
    seats: &mut [impl DraftsWithHead<R>],
    seat: usize,
    held: &[Option<usize>],
    pass_rows: usize,
) -> Vec<HeadAsk> {
    let rows = |own: &HeadSeat<R>| own.owed.len() + 1;
    let mine = seats.get_mut(seat).map_or(0, |own| rows(own.head_seat()));
    let mut left = pass_rows.saturating_sub(mine);
    let rides = seats
        .get_mut(seat)
        .is_some_and(|own| own.head_seat().behind.is_some());
    let mut asks = Vec::new();
    for (other, (own, held)) in seats.iter_mut().zip(held).enumerate() {
        let own = own.head_seat();
        let Some(position) = held.filter(|&held| {
            other != seat && own.asked && own.can_draft(held) && (own.behind.is_some() || !rides)
        }) else {
            continue;
        };
        let Some(token) = own.picked.filter(|_| own.answered != Some(position)) else {
            continue;
        };
        let known = own.kept.as_ref();
        let known = known.is_some_and(|own| (own.position, own.token) == (position, token));
        if !known && rows(own) <= left {
            own.quiet += 1;
            if own.quiet > QUIET_DRAFTS {
                own.asked = false;
                continue;
            }
            left -= rows(own);
            asks.push(HeadAsk {
                seat: other,
                position,
                token,
                depth: own.wants,
            });
        }
    }
    asks
}

/// **What a pass of the head reads of a seat**: its rows, behind [`HeadSeat::written`] others, and how many tokens the seat
/// still wants behind the last of them. A backend that runs a pass a call answers the first of them; one that chooses its tokens
/// on the device answers them all from one call. A part that wants none is read alone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadPart<R> {
    pub seat: usize,
    pub rows: Vec<HeadRow<R>>,
    pub wants: usize,
}

/// **What a call that runs a whole draft answers for a part**: the tokens behind its last row that go to the verify, and why
/// there may be fewer than it wanted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadTokens {
    pub tokens: Vec<u32>,
    /// One of the part's rows has no number. A draft that ended by [`crate::head_chance`] is short without it.
    pub no_number: bool,
}

impl HeadTokens {
    /// The answer of a head that drafts to the length it is asked for (`wants`): it is short only where a row has no number.
    #[must_use]
    pub fn to_the_length(tokens: Vec<u32>, wants: usize) -> Self {
        let no_number = tokens.len() < wants;
        Self { tokens, no_number }
    }
}

/// **A draft to make behind a run of a check, before the check has answered**: the seat, how many rows of its the head will have
/// read once the run's first one is the seat's, how many rows the run has, and how many tokens the seat wants next. The head reads
/// a row for every row of the run that the target keeps: the token picked behind it beside its readout. The last of them asks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RideBehind {
    pub seat: usize,
    pub taken: usize,
    pub rows: usize,
    pub wants: usize,
}

/// **What such a draft came to**: the tokens of the rows the head read behind `taken` others, which are those of the run the
/// target kept but for the first and then its own last pick, and of the `wants` tokens asked for those proposed behind them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftedBehind {
    pub taken: usize,
    pub rows: Vec<u32>,
    pub wants: usize,
    pub tokens: HeadTokens,
}

impl DraftedBehind {
    /// What the draft answers for `part`, the seat's rows behind `written` others: nothing where the head read other rows or
    /// was asked for less than the part wants and did not end by itself.
    fn answers<R>(self, written: usize, part: &HeadPart<R>) -> Option<HeadTokens> {
        let mut told = self.tokens;
        let same = self.taken == written && part.rows.iter().map(|row| row.token).eq(self.rows);
        let whole = part.wants <= self.wants || told.tokens.len() < self.wants;
        if !same || !whole || told.no_number {
            return None;
        }
        told.tokens.truncate(part.wants);
        Some(told)
    }
}

/// **The drafts to make behind the runs of a check** (`seat`, its first position, its tokens), as many as a pass of `pass_rows`
/// holds the rows of: those of the seats that ask for drafts and whose rows before the run the head has read. A seat that asks for
/// more than `most` tokens has none made, for a shorter draft would not answer it ([`HeadDraft::answered_behind`]). A seat that
/// leaves [`QUIET_DRAFTS`] of them has none made any more until it asks again.
///
/// Beside the drafts it names it only forgets the last ones and counts these as unused, so it is called once the check is admitted.
///
/// A run has at most [`AHEAD_ROWS`] rows here: what the target refuses of it may lie in the ring behind the seat's own rows.
pub fn rides_behind<R: Clone>(
    seats: &mut [impl DraftsWithHead<R>],
    runs: &[(usize, usize, &[u32])],
    pass_rows: usize,
    most: usize,
) -> Vec<RideBehind> {
    let mut left = pass_rows;
    let mut rides = Vec::with_capacity(runs.len());
    for &(seat, first, tokens) in runs {
        let Some(own) = seats.get_mut(seat).map(DraftsWithHead::head_seat) else {
            continue;
        };
        own.behind = None;
        let rows = tokens.len();
        let goes_on = tokens
            .first()
            .and_then(|&token| own.goes_on_behind(first, token));
        let Some((taken, wants)) =
            goes_on.filter(|&(_, wants)| rows <= left && rows <= AHEAD_ROWS && wants <= most)
        else {
            continue;
        };
        own.quiet += 1;
        if own.quiet > QUIET_DRAFTS {
            own.asked = false;
            continue;
        }
        left -= rows;
        rides.push(RideBehind {
            seat,
            taken,
            rows,
            wants,
        });
    }
    rides
}

/// **What a pass answers behind the last row of a part**: the head's best token, the row's own readout and the token's share of the
/// head's softmax over its candidates, none from a head that drafts to the length it is asked for.
#[derive(Clone, Debug, PartialEq)]
pub struct HeadToken<R> {
    pub token: u32,
    pub readout: R,
    pub share: Option<f32>,
}

/// **A draft that runs**: a pass of the head for every token, over the seats that ask for one more.
pub struct HeadDraft {
    asks: Vec<HeadAsk>,
    drafts: Vec<Vec<u32>>,
    /// How likely each draft is to hold so far.
    chances: Vec<DraftChance>,
    /// The asks the pass that runs answers, and the rows it reads that are a seat's own.
    on: Vec<usize>,
    owed: Vec<usize>,
    step: usize,
}

impl HeadDraft {
    /// Begins the drafts of `asks`, the first of them the seat that asked, and says what the first pass reads. None where the
    /// readout of a seat's last position is not known ([`HeadSeat::can_draft`]).
    pub fn begin<R: Clone>(
        seats: &mut [impl DraftsWithHead<R>],
        asks: Vec<HeadAsk>,
    ) -> Option<(Self, Vec<HeadPart<R>>)> {
        let mut parts = Vec::with_capacity(asks.len());
        for ask in &asks {
            let own = seats.get_mut(ask.seat)?.head_seat();
            let before = Some(own.last.as_ref()?.1.clone());
            let mut rows = own.owed.drain(..).collect::<Vec<_>>();
            rows.push(HeadRow {
                position: ask.position,
                token: ask.token,
                before,
            });
            parts.push(HeadPart {
                seat: ask.seat,
                rows,
                wants: ask.depth,
            });
        }
        let own = Self {
            drafts: vec![Vec::new(); asks.len()],
            chances: vec![DraftChance::default(); asks.len()],
            on: (0..asks.len()).collect(),
            owed: parts.iter().map(|own| own.rows.len() - 1).collect(),
            step: 0,
            asks,
        };
        Some((own, parts))
    }

    /// **The parts of the first pass that a draft made behind their seat's check answers are answered by it**: what is left is what
    /// the pass still has to read. Nothing left is a draft that waited for nobody.
    pub fn answered_behind<R: Clone>(
        &mut self,
        seats: &mut [impl DraftsWithHead<R>],
        parts: Vec<HeadPart<R>>,
    ) -> Vec<HeadPart<R>> {
        let first = std::mem::take(&mut self.on).into_iter();
        let mut left = Vec::with_capacity(parts.len());
        for ((at, owed), part) in first.zip(std::mem::take(&mut self.owed)).zip(parts) {
            let own = seats.get_mut(part.seat).map(DraftsWithHead::head_seat);
            match own.and_then(|own| own.behind.take()?.answers(own.written(), &part)) {
                Some(answer) => self.tell(seats, (at, owed), answer),
                None => {
                    self.on.push(at);
                    self.owed.push(owed);
                    left.push(part);
                }
            }
        }
        left
    }

    /// The pass over the last parts answered, a token for each, none where its row has no number: what the next pass reads, nothing
    /// once every seat has its draft. A seat whose head is unsure has it before the others.
    pub fn next<R: Clone>(
        &mut self,
        seats: &mut [impl DraftsWithHead<R>],
        answers: Vec<Option<HeadToken<R>>>,
    ) -> Vec<HeadPart<R>> {
        let mut parts = Vec::new();
        let on = std::mem::take(&mut self.on);
        let owed = std::mem::take(&mut self.owed);
        for (at, answer) in on.iter().copied().zip(answers) {
            let (Some(ask), Some(drafts), Some(chance)) = (
                self.asks.get(at),
                self.drafts.get_mut(at),
                self.chances.get_mut(at),
            ) else {
                continue;
            };
            let Some(own) = seats.get_mut(ask.seat).map(DraftsWithHead::head_seat) else {
                continue;
            };
            if self.step == 0 {
                own.read += owed.get(at).copied().unwrap_or(0);
                own.begun = Some((ask.position, ask.token));
            }
            own.drafted = self.step + 1;
            let Some(HeadToken {
                token,
                readout,
                share,
            }) = answer
            else {
                own.clear();
                continue;
            };
            let step = share.map(|share| chance.takes(share));
            if step.is_none_or(|own| own.verified) {
                drafts.push(token);
            }
            if drafts.len() < ask.depth && step.is_none_or(|own| own.goes_on) {
                parts.push(HeadPart {
                    seat: ask.seat,
                    rows: vec![HeadRow {
                        position: ask.position + drafts.len(),
                        token,
                        before: Some(readout),
                    }],
                    wants: ask.depth - drafts.len(),
                });
                self.on.push(at);
            }
        }
        self.step += 1;
        parts
    }

    /// **One call answered the whole draft**, for each of the first parts. A seat whose draft is short because the head was unsure
    /// keeps what the head holds of it; one with a row that has no number begins again.
    pub fn told<R: Clone>(
        &mut self,
        seats: &mut [impl DraftsWithHead<R>],
        answers: Vec<HeadTokens>,
    ) {
        let (on, owed) = (std::mem::take(&mut self.on), std::mem::take(&mut self.owed));
        for (of, answer) in on.into_iter().zip(owed).zip(answers) {
            self.tell(seats, of, answer);
        }
    }

    /// The whole draft of the ask at `at`, whose first pass read `owed` rows of the seat's own before the one that asks.
    fn tell<R: Clone>(
        &mut self,
        seats: &mut [impl DraftsWithHead<R>],
        (at, owed): (usize, usize),
        answer: HeadTokens,
    ) {
        let (Some(ask), Some(drafts)) = (self.asks.get(at), self.drafts.get_mut(at)) else {
            return;
        };
        let Some(own) = seats.get_mut(ask.seat).map(DraftsWithHead::head_seat) else {
            return;
        };
        own.read += owed;
        own.begun = Some((ask.position, ask.token));
        own.drafted = ask.depth;
        if answer.no_number {
            own.clear();
        }
        *drafts = answer.tokens;
        drafts.truncate(ask.depth);
    }

    /// The drafts are made: the first seat's are answered, the others' kept until their seat asks.
    pub fn end<R: Clone>(self, seats: &mut [impl DraftsWithHead<R>]) -> Vec<u32> {
        let mut mine = Vec::new();
        for (at, (ask, drafts)) in self.asks.into_iter().zip(self.drafts).enumerate() {
            let Some(own) = seats.get_mut(ask.seat).map(DraftsWithHead::head_seat) else {
                continue;
            };
            own.drafted = 0;
            if at == 0 {
                mine = drafts;
            } else {
                own.kept = Some(Kept {
                    position: ask.position,
                    token: ask.token,
                    drafts,
                });
            }
        }
        mine
    }

    /// A pass of the draft failed: the head has read nothing of its seats.
    pub fn failed<R: Clone>(self, seats: &mut [impl DraftsWithHead<R>]) {
        for ask in self.asks {
            if let Some(own) = seats.get_mut(ask.seat) {
                own.head_seat().clear();
            }
        }
    }
}

#[cfg(test)]
#[path = "head_drafts_tests.rs"]
mod tests;
