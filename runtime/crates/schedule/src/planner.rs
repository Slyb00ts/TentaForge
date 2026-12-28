// =============================================================================
// File: planner.rs
// Description: The pass planner of ADR-0069 step 6: how long the device is held between two decode rounds, what
//              the passes run so far say a prompt costs, and the words one call carries (a packed prefill call, a
//              mixed round's first call, a batched step, a verify round's calls) over the work the host hands it
//              ready, and whether the next prompt fits the hold by the backend's stated pass cost or, where it states
//              none, by what ran. Moved out of the serving driver slice by slice (S6-0, S6-1a, S6-1b, S6-1c, S6-1d),
//              behaviour-neutral, so every backend's host reads the same rules.
// Example: let word = plan_prompt_call(&ready, &rules, Road::Packed, 64)?;
// =============================================================================

//! **What rides a pass, and for how long the device is held** (ADR-0069 step 6, the design note
//! `evidence/TF-P02-104/adr0069-step6-pass-planner-design-20261121.md`). Slice S6-0 moves the host's decisions here one
//! group at a time with no change of behaviour (the serving driver's pinned word sequence holds every step): this
//! first part is the hold (row 1 of the host inventory) and the observed cost the slice prices its next prompt by
//! (row 3). Slice S6-1b composes the words themselves: the host hands a [`Ready`] (the step-ready seats, the prompt-ready
//! chunks in its own order, the seats it holds out) and [`plan_prompt_call`] and [`plan_steps`] answer one call's
//! [`Word`]; the order, the promises, the room re-choice, the claims, the clocks and BUSY stay the host's. Slice S6-1c
//! composes the verify round: the lanes ([`plan_verify_lanes`]) and the gate's inputs ([`verify_gate_inputs`]) over the
//! draft-ready seats ([`DraftReady`]), each request's width ([`verify_width`]), and the runs cut into calls
//! ([`plan_verify`], a [`Word::Verify`]); the acceptance statistics, the prices, the verify state, the drafts and the
//! commit stay the executor's. Slice S6-1d gives [`BackendRules`] the backend's stated pass cost
//! ([`BackendRules::pass_cost`]), which [`prompt_fits`] prices the next prompt by where a row is stated and
//! [`ObservedCost`] where none is (every backend today, so nothing moves).

use crate::layer_prices::ByDepth;
use std::time::{Duration, Instant};

use tenta_execution_artifact::pass_cost::{PassCost, PassCostRow};

/// **The prefill budget of one round: the longest a prefill slice runs before the seats already
/// decoding get a turn.**
///
/// Prompts are written in the plan's own chunks, and only by the driver: seating writes none of a
/// prompt (TF-P02-026, dynamic pool phase 2). At a round boundary the serving driver's `ConcurrentServing::advance`
/// takes one slice, never while a pass has unclaimed rows, and the slice is shared by the seats
/// still prefilling: the shortest prompt first (with `PREFILL_STARVATION_SLICES`'s guard), and a
/// prompt written with budget left hands the rest to the next whose whole remaining prompt fits it
/// (`ConcurrentServing::prefill_turn`). After each chunk the slice stops once this much wall time
/// has passed, and at least one chunk runs per slice (so one chunk longer than the slice is the
/// real bound). Which chunks run is all a slice chooses; where a prompt is cut is its own.
/// Prompts with as many tokens left go in the order they were seated, which is the order they
/// arrived, and **every prompt a slice wrote commits its first token before the next slice** (in
/// the round that follows it, TF-P02-116), so equal prompts answer their first tokens in arrival
/// order, a slice's worth at a time, instead of together once every prompt is written.
///
/// So a decoding client's gap between two commits holds one slice and its round of prefill and
/// decode, however many requests are seated meanwhile, **plus the seating work of the requests
/// that arrive during it**: the server seats every waiting request in one pass, and seating still
/// tokenises and templates the prompt, reserves (and may evict for) its blocks and, with prefix
/// tiers on, parks, restores or grafts a warm prefix. That part is batched into one pass now and
/// is not measured with tiers on (`evidence/TF-P02-026/phase2-chunked-prefill-20261024/`). Until phase 2 seating ran an admission slice, and a decode
/// round whose `k` seats claim their rows over `k` turns met up to `min(k, S - k)` of them while a
/// burst was seated (measured 2.5 s while seven 2k prompts were seated at once on the pair).
/// **A backend that answers no batched pass** forms no rounds, so every turn is a boundary and a
/// client waits for one slice before each of the other seats' turns. A short newcomer waits about
/// one slice for its prefill to start rather than for the whole of a long prompt in front of it.
///
/// **Why half a second.** Every decode round taken between slices is a round at the width of the
/// seats already decoding, so the shorter the slice, the more of a burst of prompts is spent
/// decoding a few seats at a time. Measured on the real pair (Qwen 3.8 27B MXFP4 + DFlash 2,
/// exact; one 256-token chunk is about 110 ms): eight simultaneous 2k clients gave 568.6 tok/s
/// aggregate decode with 150 ms slices, 604.6 with 500 ms and 608.4 with 1 s, against 602.1 for
/// the whole prefill inside admission; a short request behind a 64k prompt waited 0.4 s, 1.2 s and
/// 1.5 s for its first token, against 29 s. See `evidence/TF-P02-026/prefill-scheduling-20261023/`.
/// The budget is wall time, not a token count: the same 500 ms is about four 256-token exact
/// chunks on the pair and one 2,048-token FP8 chunk on one card, and a token count fixed for one
/// would be wrong for the other by that factor.
pub const HOLD: Duration = Duration::from_millis(HOLD_MS);
const HOLD_MS: u64 = 500;

/// **One prefill slice's hold**: the hold it was given and when it began (row 2 of the host inventory, S6-0's second
/// move). **A slice is whole chunks**: it is asked whether it is spent only after a chunk or a call, so it never runs
/// less than one, and one chunk longer than the hold is the real bound (the gap G10 answers, ADR-0069 step 6's
/// segmented prompt pass).
#[derive(Clone, Copy, Debug)]
pub struct Slice {
    hold: Duration,
    started: Instant,
}

impl Slice {
    /// A slice of `hold` that began at `started`.
    #[must_use]
    pub const fn open(hold: Duration, started: Instant) -> Self {
        Self { hold, started }
    }

    /// **Whether the slice is spent at `now`**: its hold has passed since it began; asked after a chunk or a call.
    #[must_use]
    pub fn spent(&self, now: Instant) -> bool {
        now.saturating_duration_since(self.started) >= self.hold
    }

    /// **What is left of the hold at `now`**, which [`ObservedCost::fits`] prices the next prompt against.
    #[must_use]
    pub fn left(&self, now: Instant) -> Duration {
        self.hold
            .saturating_sub(now.saturating_duration_since(self.started))
    }

    /// **The prompt time the slice has run at `now`**: what its written prompts cost, which [`hand_on_hold`] bounds the
    /// next prompt by.
    #[must_use]
    pub fn elapsed(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.started)
    }

    /// **The slice goes on after a decode round of `paused`** ([`decode_round_due`]): the hold counts prompt time only,
    /// so its start moves by the pause.
    pub fn resume(&mut self, paused: Duration) {
        self.started = self.started.checked_add(paused).unwrap_or(self.started);
    }
}

/// **How many times the prompt time since the last decode round must pass that round's cost before a slice pauses for
/// the next one** (ADR-0062 amendment of 2026-12-05): with decoders waiting, a slice never spends more than a third of
/// the device on decode rounds, whatever the gap asks.
pub const PROMPT_SHARE: u32 = 2;

/// **Whether a slice pauses for a decode round before its next call** (ADR-0062 amendment of 2026-12-05): the next call
/// (`next_call`, priced as the call just run) would end past `gap` since the last decode round's offer began
/// (`since_offer`), and the prompt has had [`PROMPT_SHARE`] times the round's cost (`round_cost`, the driver's own
/// figure; zero before one was seen) since that round (`prompt_since_round`). Asked only after a call, so a slice
/// segment always runs one call, and only where decoders wait: a slice with none never pauses.
#[must_use]
pub fn decode_round_due(
    gap: Duration,
    since_offer: Duration,
    next_call: Duration,
    prompt_since_round: Duration,
    round_cost: Duration,
) -> bool {
    since_offer.saturating_add(next_call) > gap
        && prompt_since_round >= round_cost.saturating_mul(PROMPT_SHARE)
}

/// **The share of the last decode round's cost a cut prompt pass runs before the next round, in percent** (ABI 80,
/// ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers): with decoders waiting, a pass whose call alone
/// would hold them past the gap runs at most this much of a round's time between two rounds, so a decoder beside a
/// long prompt keeps more than half its unloaded rate (vLLM's decode-first order holds every decoder a row of each
/// step, and its token budget a step; a pass of ours is never cut by rows, which would move its bits, only by layers).
/// Below the even share because a cut costs its own wait and submission: at 80 % the Gemma 4 31B decoders beside
/// 64K prompts kept 50.1 % (`evidence/TF-P02-104/amd-gemma4-prompt-pass-cut-20261210.md`).
pub const CUT_SHARE_PERCENT: u32 = 60;

/// **The least and the most a cut segment runs** (ABI 80): a round cost not yet seen (or a fast round) asks no
/// segment shorter than the floor, where a cut's own submission and wait would weigh; none longer than the gap. 24 ms
/// (the coordinator, 2026-12-10; 8 ms before): at 8 ms the Apple GPU's Qwen4-35B-A3B cut every 512-row pass into
/// single layers of 6.7 ms, 2.8 ms of each the segment's own cost, and the decoders beside four and eight 8.3K prompts
/// decoded one row a round; 24 ms runs four to five layers a segment and took those walls from 25.9 and 62.9 s to
/// 22.6 and 45.8 s (round trace on). A decoder beside a 64K prompt (a 30 ms round) still keeps more than half its rate
/// (`evidence/TF-P02-140/apple-qwen4-8k-concurrency-20261210.md`).
pub const CUT_FLOOR: Duration = Duration::from_millis(24);

/// **The budget of a held cut's chunk offered with no decoder waiting** (ABI 80), in milliseconds: the word's most, so
/// the pass goes on from the layer its cut left to its end. With no budget the backend would run it again from its first
/// layer (`evidence/TF-P02-140/apple-qwen4-8k-concurrency-20261210.md`).
pub const HELD_CUT_BUDGET_MS: u16 = u16::MAX;

/// **The budget a picture's window carries with no decoder waiting** (ABI 91): long enough that a stop costs under a
/// hundredth of it, and a request that arrives while a large picture is read is seated within it, where it waited out the
/// whole window (3.2 s for NemoChonk Nano's largest on an M5 Max).
pub const LONE_WINDOW_BUDGET_MS: u16 = 500;

/// **The longest prompt whose passes are never cut for the decoders beside it** (ABI 80), in tokens: such a prompt is
/// written in a few seconds and its passes run whole under the decode gap as before. Cutting it too moved the decoders'
/// rounds between its segments, many rounds of a few rows each: Gemma 4 31B, eight 2K prompts at once on one R9700,
/// 76 against 101 tokens a second in aggregate and 28 against 21 s of wall in three of four runs
/// (`evidence/TF-P02-104/amd-gemma4-prompt-pass-cut-20261210.md`). vLLM's `long_prefill_token_threshold` is the same
/// kind of line, drawn there to cap a chunk.
pub const CUT_PROMPT_PAST: usize = 8192;

/// **Whether a prompt of `tokens` has its passes cut while decoders wait** (ABI 80): a backend that cuts
/// ([`BackendRules::prompt_cut`]) and a prompt longer than its line ([`CUT_PROMPT_PAST`] on every backend that cuts).
#[must_use]
pub const fn prompt_is_cut(rules: &BackendRules, tokens: usize) -> bool {
    match rules.prompt_cut {
        Some(past) => tokens > past,
        None => false,
    }
}

/// **What a cut prompt pass runs between two decode rounds at the least**: `percent` of the last round's cost
/// (`round_cost`), at least [`CUT_FLOOR`] and at most `gap`.
#[must_use]
pub fn cut_share(gap: Duration, round_cost: Duration, percent: u32) -> Duration {
    (round_cost.saturating_mul(percent) / 100)
        .max(CUT_FLOOR)
        .min(gap.max(CUT_FLOOR))
}

/// A budget in the word's unit, whole milliseconds.
fn budget_ms(budget: Duration) -> u16 {
    u16::try_from(budget.as_millis().max(1)).unwrap_or(u16::MAX)
}

/// **The cut budget the driver offers a prompt call while decoders wait** (ABI 80): [`cut_share`] of
/// [`CUT_SHARE_PERCENT`]. A backend may run the pass whole; where it cuts, the call is offered again after the round.
#[must_use]
pub fn cut_budget(gap: Duration, round_cost: Duration) -> u16 {
    budget_ms(cut_share(gap, round_cost, CUT_SHARE_PERCENT))
}

/// **What a decode round costs by its rows**, as a driver saw it. Prompts that end beside decoding clients give the next
/// round more rows than the last one had, and it takes longer: 65 ms for 17 rows behind one of 13 that took 49, NemoChonk
/// Nano on one GB10 (TF-P02-142).
#[derive(Clone, Debug, Default)]
pub struct RowPrices(Vec<(usize, Duration)>);

impl RowPrices {
    /// A round of `rows` took `spent`. The price of that many rows moves by a quarter of the difference.
    pub fn told(&mut self, rows: usize, spent: Duration) {
        let at = self.0.partition_point(|(seen, _)| *seen < rows);
        match self.0.get_mut(at) {
            Some((seen, price)) if *seen == rows => *price = (*price * 3 + spent) / 4,
            _ => self.0.insert(at, (rows, spent)),
        }
    }

    /// **What a round of `rows` costs**: its own price, or that of the nearest larger round. Past every round seen the price
    /// goes on along the line through the smallest and the largest one, as long as a row costs no more than it does in the
    /// largest. One size alone tells no slope, and a larger round is taken to cost up to twice as much until one was seen.
    /// `None` before that.
    #[must_use]
    pub fn of(&self, rows: usize) -> Option<Duration> {
        let larger = self.0.partition_point(|(seen, _)| *seen < rows);
        if let Some((_, price)) = self.0.get(larger) {
            return Some(*price);
        }
        let ((few, low), (many, high)) = (*self.0.first()?, *self.0.last()?);
        let past = (rows - many) as f64;
        let most = high.as_secs_f64() * past / many.max(1) as f64;
        let line = if few == many {
            high.as_secs_f64()
        } else {
            high.saturating_sub(low).as_secs_f64() * past / (many - few) as f64
        };
        Some(high + Duration::from_secs_f64(line.min(most)))
    }

    /// **What a round of `rows` takes longer than the last one**, of `last` rows. A client's wait runs from text to text and
    /// the gap from offer to offer, so it is this much longer than the gap, and the prompts before the round leave it room.
    #[must_use]
    pub fn growth(&self, last: usize, rows: usize) -> Duration {
        if rows <= last {
            return Duration::ZERO;
        }
        let (next, last) = (self.of(rows), self.of(last));
        next.unwrap_or_default()
            .saturating_sub(last.unwrap_or_default())
    }

    /// **How much sooner than its rows cost a round of `rows` ended that was over when it was asked for**: one that took
    /// `spent`, under a quarter of their price or of the nearest smaller round's, which is no higher. It ran on the device
    /// behind a prompt's call. `None` for every other round (one without drafts takes about half of one with them).
    #[must_use]
    pub fn over_before(&self, rows: usize, spent: Duration) -> Option<Duration> {
        let seen = self.0.partition_point(|(seen, _)| *seen <= rows);
        let (_, price) = self.0.get(seen.checked_sub(1)?)?;
        (spent < *price / 4).then(|| *price - spent)
    }
}

/// **What a mixed round takes past its decode rows' own round, by the tiles its pass fills** ([`Piece::tile`]), as a driver
/// saw it. The decode rows are part of the pass, and a pass one row past a tile costs the next one whole, so no price of a
/// row can say what fits a gap: Gemma 4 31B on an M5 Max takes about 120 ms up to 64 rows and 203 ms up to 128
/// (`evidence/TF-P02-104/nvidia-hybrid-prompt-cut-20261225.md`).
///
/// **A price belongs to a depth**, by the rule of [`crate::layer_prices`]: 120 prompt rows beside 8 decode rows took that model
/// 232 ms near the start of a context and 281 at position 17,400, twice in a row on a gap of 250, for the first was the only
/// price known (`evidence/TF-P02-142/apple-mixed-rounds-20261225.md`).
#[derive(Clone, Debug, Default)]
pub struct PieceCost(ByDepth<Vec<TilePrice>>);

/// What passes of `tiles` tiles took past the decode round: the last one, and the one before it.
#[derive(Clone, Copy, Debug)]
struct TilePrice {
    tiles: usize,
    last: Duration,
    before: Option<Duration>,
    /// What they take where nothing disturbs the card: the least seen, a slower pass moving it an eighth of the way.
    quiet: Duration,
    /// [`Self::price`] as the last pass left it, which no round fades.
    told: Duration,
}

impl TilePrice {
    /// A pass of these tiles took `past` past the decode round.
    fn took(&mut self, past: Duration) {
        (self.before, self.last) = (Some(self.last), past);
        self.quiet = if past < self.quiet {
            past
        } else {
            self.quiet + (past - self.quiet) / 8
        };
        self.told = self.price();
    }

    /// **What a round forgets of a price it did not renew**: a sixteenth of what a disturbed pass took more than a quiet
    /// one, so a size that a disturbance ruled out runs again within some rounds; and a small part of the quiet price, so
    /// a card that was slow for long tries a larger pass after some hundreds.
    fn fade(&mut self) {
        self.quiet -= self.quiet / Self::FADES;
        self.last = self.calmed(self.last);
        self.before = self.before.map(|before| self.calmed(before));
    }

    fn calmed(&self, price: Duration) -> Duration {
        price - price.saturating_sub(self.quiet) / Self::CALMS
    }

    const FADES: u32 = 1_024;
    const CALMS: u32 = 16;

    /// **What a pass of these tiles is taken to cost: the lower of its last two.** One slow pass, a stall of the host or a
    /// kernel's first launch, rules no size out; two do.
    fn price(&self) -> Duration {
        self.before
            .map_or(self.last, |before| before.min(self.last))
    }

    /// **What it says of a size never seen: the higher of its last two.** One cheap pass, of short prompts at the start of
    /// their contexts, would let a larger size through that no gap holds.
    fn at_most(&self) -> Duration {
        self.before
            .map_or(self.last, |before| before.max(self.last))
    }
}

impl PieceCost {
    /// A mixed round of `rows` rows, the decode rows among them, whose deepest prompt chunk ended at position `end`, took `past`
    /// longer than their round alone. A pass that leaves a quarter of its last tile or more empty says nothing of a full one.
    pub fn told(&mut self, piece: Piece, (rows, end): (usize, usize), past: Duration) {
        let tile = piece.whole_tile();
        let tiles = rows.div_ceil(tile);
        if tiles == 0 || tiles * tile - rows >= piece.group().max(tile / 4) {
            return;
        }
        self.0.told(end, |sizes| {
            let at = sizes.partition_point(|seen| seen.tiles < tiles);
            match sizes.get_mut(at) {
                Some(seen) if seen.tiles == tiles => seen.took(past),
                _ => sizes.insert(
                    at,
                    TilePrice {
                        tiles,
                        last: past,
                        before: None,
                        quiet: past,
                        told: past,
                    },
                ),
            }
            sizes.iter_mut().skip(at + 1).for_each(TilePrice::fade);
        });
    }

    /// The gap held no piece ([`Self::piece`] was `None`), so the round ran without one and no price was renewed.
    pub fn passed_over(&mut self) {
        self.0.every().flatten().for_each(TilePrice::fade);
    }

    /// What a pass of `tiles` tiles takes past a decode round of `round` by the `sizes` of one depth: its own price, else by
    /// the nearest smaller size seen, else by the smallest.
    fn price(sizes: &[TilePrice], tiles: usize, round: Duration) -> Option<Duration> {
        match sizes.iter().find(|seen| seen.tiles == tiles) {
            Some(own) => Some(own.price()),
            None => Self::by_smaller(sizes, tiles, round).or_else(|| {
                let least = sizes.first()?;
                Some(least.at_most().mul_f64(tiles as f64 / least.tiles as f64))
            }),
        }
    }

    /// **What is surely enough for `tiles` tiles by the nearest smaller size seen**: as much a tile, the decode round's own
    /// part counted in. That part is no fixed one: beside a drafter it is a verify's, 75 ms, where the row that rides costs 37,
    /// and three tiles priced past it at 171 ms took 223 (Gemma 4 31B on an M5 Max).
    fn by_smaller(sizes: &[TilePrice], tiles: usize, round: Duration) -> Option<Duration> {
        let smaller = sizes.iter().take_while(|seen| seen.tiles < tiles).last()?;
        let whole = smaller.at_most() + round;
        Some(whole.mul_f64(tiles as f64 / smaller.tiles as f64) - round)
    }

    /// Whether a pass of `tiles` tiles for a prompt that then stands at `end` leaves `room` past a decode round of `round`.
    ///
    /// **A size too slow when it last ran runs again** once its price has faded, or at once where it ran only once, for a stall
    /// may have held it; but only where no smaller size says that it is too slow still. Three tiles that took 257 ms beside
    /// one decode row came back beside four, seven seconds on, and took 292. A size never seen at its depth costs no less than at
    /// a lesser one.
    fn fits(&self, tiles: usize, end: usize, (room, round): (Duration, Duration)) -> bool {
        let price = |sizes: &Vec<TilePrice>| Self::price(sizes, tiles, round);
        let own = |sizes: &Vec<TilePrice>| sizes.iter().find(|seen| seen.tiles == tiles).copied();
        let past = match self.0.seen(end) {
            Some(sizes) => match own(sizes) {
                Some(seen) if seen.told >= room => {
                    let again = seen.before.is_none() && !room.is_zero() || seen.price() < room;
                    let smaller = Self::by_smaller(sizes, tiles, round);
                    again.then(|| smaller.unwrap_or_default())
                }
                Some(seen) => Some(seen.price()),
                None => {
                    let lesser = self.0.lesser(end).filter_map(own);
                    price(sizes)
                        .map(|past| lesser.map(|seen| seen.price()).fold(past, Duration::max))
                }
            },
            None => self.0.bound(end, price),
        };
        past.is_some_and(|past| past < room)
    }

    /// **The prompt rows a round of `riders` decode rows carries** ([`MixedRounds::piece`]) for a prompt that stands at position
    /// `at`: the most tiles of a pass of
    /// `pass_rows` that end within `gap` beside a round of `round_cost`, less the decode rows. Where that is under the
    /// backend's least, the least ([`Piece::beside`]) or `None`, as [`Piece::floor`] says. The least too before a round was
    /// seen or where no gap is kept.
    #[must_use]
    pub fn piece(
        &self,
        piece: Piece,
        pass_rows: usize,
        (riders, at): (usize, usize),
        gap: Option<Duration>,
        round_cost: Duration,
    ) -> Option<usize> {
        let Some(gap) = gap.filter(|_| !self.0.is_empty()) else {
            return Some(piece.beside(riders));
        };
        let room = gap.saturating_sub(round_cost);
        let filled = (1..=pass_rows / piece.whole_tile())
            .rev()
            .find(|tiles| self.fits(*tiles, at + tiles * piece.whole_tile(), (room, round_cost)))
            .map_or(0, |tiles| piece.grouped(tiles * piece.whole_tile(), riders));
        if piece.floor {
            Some(piece.beside(riders).max(filled))
        } else {
            (filled >= piece.least).then_some(filled)
        }
    }
}

/// **The most rows of a decode run** (`tenta_pool_runtime::RING_CHAIN`). No piece of a prompt is as short, nor leaves as little
/// of its chunk: the served cells of the pieces were measured so. The rule came from pools of rings, which read a run by its
/// rows and gave a half-written prompt's room away behind one that short; a run says what it writes now
/// (`tenta_pool_runtime::RunKind`), so no pool needs the rule any more.
pub const DECODE_RUN_ROWS: usize = 16;

/// **How a backend takes a chunk that a mixed round cuts** ([`MixedRounds::piece`]), measured on the architecture.
///
/// A pass costs by its tiles, not by its rows: on one RTX 3090 a round of 65 to 128 rows of Qwen3.8 27B takes 120 ms and one
/// of 129 to 191 takes 190 (`evidence/TF-P02-104/nvidia-hybrid-prompt-cut-20261225.md`). A piece therefore ends where the
/// round's rows, the decode rows among them, end a tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    /// The least prompt rows a round carries.
    pub least: usize,
    /// The rows a pass costs the same for.
    pub tile: usize,
    /// The rows a piece is cut at: a recurrence's group ([`crate::DELTA_GROUP_TOKENS`]), or one where a row's bits hold
    /// however its chunk is cut.
    pub group: usize,
    /// **What a round does where the decode gap holds less than the least.** `true`: it carries the least all the same,
    /// where a call of its own would cost the prompt more. `false`: it carries nothing, and the prompt's call runs on its
    /// own, stopped at a layer ([`BackendRules::packed_cut`]).
    pub floor: bool,
}

impl Piece {
    const fn group(self) -> usize {
        if self.group == 0 { 1 } else { self.group }
    }

    /// The tile, never under the group a piece is cut at.
    const fn whole_tile(self) -> usize {
        if self.tile < self.group() {
            self.group()
        } else {
            self.tile
        }
    }

    /// The prompt rows of a round of `rows` rows with `riders` decode rows among them, in whole groups.
    const fn grouped(self, rows: usize, riders: usize) -> usize {
        let left = rows.saturating_sub(riders);
        left - left % self.group()
    }

    /// **The rows a round takes of a chunk of `tokens` rows with room for `left` of them**, whole groups. Neither they nor
    /// what they leave of the chunk are as short as a decode run ([`DECODE_RUN_ROWS`]); zero where no such cut is.
    const fn of_chunk(self, left: usize, tokens: usize) -> usize {
        let most = tokens.saturating_sub(DECODE_RUN_ROWS + 1);
        let rows = self.grouped(if left < most { left } else { most }, 0);
        if rows > DECODE_RUN_ROWS { rows } else { 0 }
    }

    /// The least piece beside `riders` decode rows, up to the end of its tile.
    #[must_use]
    pub fn beside(self, riders: usize) -> usize {
        let rows = riders.saturating_add(self.least);
        self.grouped(rows.next_multiple_of(self.whole_tile()), riders)
            .max(self.least)
    }
}

/// **What prompts get of one decode gap** where the backend cuts packed calls (ABI 82, the ADR-0013 amendment of 2026-12-11
/// on a packed call's cut): what the gap leaves, and at least a share of the last round. **The gap runs from offer to
/// offer** (ADR-0062, as in [`decode_round_due`]), so it holds one round (ADR-0013 amendment of 2026-12-23), **and it holds
/// one share, whichever calls run it** (the amendment of 2026-12-24).
///
/// A burst of short prompts is written in a few such segments, the decoders served once a gap: the share alone cut
/// Qwen4-35B-A3B's packed 2,048-row passes into a layer each, a round between every two, and eight 1K prompts' last first
/// token came at 7.3 s where whole passes took 3.6 s. Where rounds are so long that the gap leaves nothing, the share is
/// what a long prompt's chunk gets beside them: 24 ms there would starve the prompt and hardly help the decoders
/// (the coordinator, 2026-12-23).
#[derive(Clone, Copy, Debug)]
pub struct GapShare {
    pub gap: Duration,
    /// What the last round cost.
    pub round_cost: Duration,
    /// The share, in percent of a round ([`BackendRules::cut_share_percent`]).
    pub percent: u32,
    /// What prompts have run since that round.
    pub written: Duration,
    /// What the gap before left of its share ([`Self::owes`]).
    pub owed: Duration,
}

impl GapShare {
    fn left(&self, since_offer: Duration, start: Duration) -> Duration {
        let share = cut_share(self.gap, self.round_cost, self.percent) + self.owed;
        let gap = self.gap.saturating_sub(since_offer);
        gap.saturating_sub(start)
            .max(share.saturating_sub(self.written))
    }

    /// **The budget of the next call**, `since_offer` behind the decoders' last offer: what the gap leaves less, for a
    /// call's first segment, `start` (what a first segment last ran past its budget, which no layer count prices: the first
    /// segment of a 2,048-row packed pass of Qwen4-35B-A3B ran 295 to 308 ms on a 220 to 230 ms budget), or the rest of the
    /// share if that is more. A call that goes although the share is spent (no round was ready) is offered the floor.
    #[must_use]
    pub fn budget(&self, since_offer: Duration, start: Duration) -> u16 {
        budget_ms(self.left(since_offer, start).max(CUT_FLOOR))
    }

    /// **Whether a call behind another waits for the decoders' round**: where less than [`CUT_FLOOR`] is left to it. The first
    /// call of a gap never does, so every gap moves a prompt.
    ///
    /// A pass that ended in a gap had the next one start behind it on a share of its own. On the GB10 24 and 32 clients of
    /// NemoChonk Nano then waited 184 and 246 ms where a round and a share are 153 and 186 (TF-P02-142).
    #[must_use]
    pub fn is_spent(&self, since_offer: Duration, start: Duration) -> bool {
        !self.written.is_zero() && self.left(since_offer, start) < CUT_FLOOR
    }

    /// **What the prompts of the next gap are owed**: the part of this share that they did not run, at most [`CUT_FLOOR`], and
    /// nothing where none ran. A segment ends with a layer, and a layer that would end past the budget waits for the next
    /// segment. On the GB10 a layer of 2,048 rows takes about 30 ms, so a share of 60 % wrote 41 to 48 % of a round
    /// (TF-P02-142).
    #[must_use]
    pub fn owes(&self) -> Duration {
        if self.written.is_zero() {
            return Duration::ZERO;
        }
        self.left(self.gap, Duration::ZERO).min(CUT_FLOOR)
    }
}

/// **What the chunks a slice has run so far say a prompt costs** (moved from the serving driver's `SlicePrice`, ADR-0069
/// step 6's slice S6-0, unchanged; the cost a backend states replaces it as the planner's first answer in S6-1 and it
/// stays beside that as the check, the coordinator's D4): the longest chunk, and the
/// fastest rate in time a prompt token.
///
/// Both, because neither alone prices the next prompt from short chunks: a short prompt's one
/// chunk is short, so `chunks × longest` underprices a long prompt's full chunks (review L1),
/// while a token of a short chunk carries the chunk's fixed cost, so the fastest rate seen is the
/// one closest to a full chunk's.
#[derive(Clone, Copy, Debug, Default)]
pub struct ObservedCost {
    longest: Duration,
    /// The fastest rate seen, as `(tokens, time)` of the chunk that ran it; `None` before one ran.
    fastest: Option<(usize, Duration)>,
}

impl ObservedCost {
    /// **Whether a chunk has been observed** (a slice's first call has none).
    #[must_use]
    pub const fn observed_any(&self) -> bool {
        self.fastest.is_some()
    }

    /// **The longest chunk observed**, zero before one ran: what a slice prices one more chunk at.
    #[must_use]
    pub const fn longest(&self) -> Duration {
        self.longest
    }

    /// One chunk of `tokens` prompt tokens took `took`.
    pub fn observe(&mut self, tokens: usize, took: Duration) {
        self.longest = self.longest.max(took);
        if tokens == 0 {
            return;
        }
        let faster = self.fastest.is_none_or(|(seen, time)| {
            // took / tokens < time / seen, without dividing
            took.as_nanos().saturating_mul(seen as u128)
                < time.as_nanos().saturating_mul(tokens as u128)
        });
        if faster {
            self.fastest = Some((tokens, took));
        }
    }

    /// **The prompt tokens the fastest rate seen writes within `budget`**, `None` before a chunk was observed.
    #[must_use]
    pub fn tokens_within(&self, budget: Duration) -> Option<usize> {
        self.fastest.map(|(seen, time)| {
            let tokens = budget.as_nanos().saturating_mul(seen as u128) / time.as_nanos().max(1);
            usize::try_from(tokens).unwrap_or(usize::MAX)
        })
    }

    /// **Whether a prompt with `chunks` chunks and `tokens` tokens left is written in the same
    /// slice** as the one just finished: when the larger of `chunks × longest` and `tokens` at the
    /// fastest rate seen fits the `left` of the budget. A prompt that would only be started is not,
    /// so the seats already written are not held from their first token by chunks that finish
    /// nothing; it takes the next slice. A zero `left` admits nothing, so a zero slice still runs
    /// exactly one chunk.
    pub fn fits(&self, chunks: usize, tokens: usize, left: Duration) -> bool {
        if left.is_zero() || chunks == 0 {
            return false;
        }
        let by_chunk = u32::try_from(chunks)
            .ok()
            .and_then(|chunks| self.longest.checked_mul(chunks))
            .map(|cost| cost.as_nanos());
        let by_token = self.fastest.map_or(Some(0), |(seen, time)| {
            time.as_nanos()
                .checked_mul(tokens as u128)
                .map(|cost| cost / seen as u128)
        });
        matches!((by_chunk, by_token), (Some(a), Some(b)) if a.max(b) <= left.as_nanos())
    }
}

/// **Whether a call that stands between two of its segments is worth cutting anew** at a point inside one of its runs that
/// another request waits for: where the time spent on it (`spent`, lost) is less than what `gain` prompt tokens take at the
/// speed of the last such call (`last`, its rows and its time). Before one ended the point is taken, as a call that is not
/// begun ends there. One request's gain, whoever else waits: of those asked again behind a point written past the first
/// computes the beginning and the others wait for it.
#[must_use]
pub fn cutting_anew_pays(spent: Duration, gain: usize, last: Option<(usize, Duration)>) -> bool {
    gain > 0
        && last.is_none_or(|(rows, took)| {
            spent.as_nanos().saturating_mul(rows as u128)
                < took.as_nanos().saturating_mul(gain as u128)
        })
}

/// **The rows one packed prompt call may carry while decoders wait** (ABI 30 group 31, the coordinator's rule of
/// 2026-12-10, and ABI 82's of 2026-12-11): where the backend cuts a packed call's pass at its layers' ends
/// ([`BackendRules::packed_cut`]), [`BackendRules::prefill_call_rows`]: the call carries one chunk of every waiting seat
/// the cut pass takes ([`pack_cut_prompts`]) and is offered the cut budget whatever its prompts' lengths, so it holds the
/// decoders no longer than a cut pass does. Otherwise as many rows as the backend's observed cost writes within the cut
/// budget the host would offer ([`cut_budget`] of `gap` and `round_cost`), never more than `rules`' own call rows; zero
/// before a chunk was observed: such a call runs whole, so it holds the waiting decoders no longer than a cut pass would.
/// The call's first chunk always goes ([`pack_prompts`] takes it whatever the rows), so a prompt is never starved. With
/// no decoder waiting the call carries [`BackendRules::prefill_call_rows`].
///
/// Where a cut call packs runs, a call that carries a long prompt has at most what [`PackedRuns::rounds`] parts of it write,
/// each as long as a round leaves the prompts, at the speed of the `last` such call (its rows and its time): this is that
/// figure, and [`kept_beside_a_long_prompt`] holds the call to it.
#[must_use]
pub fn packed_rows_while_decoders_wait(
    rules: &BackendRules,
    cost: &ObservedCost,
    (gap, round_cost): (Duration, Duration),
    last: Option<(usize, Duration)>,
) -> usize {
    if rules.packed_cut.is_some() {
        let rounds = rules.packed_runs.map_or(0, |runs| runs.rounds);
        let Some((rows, took)) = last.filter(|_| rounds > 0) else {
            return rules.prefill_call_rows;
        };
        let part = gap
            .saturating_sub(round_cost)
            .max(cut_share(gap, round_cost, rules.cut_share_percent))
            .max(CUT_FLOOR);
        let time = part.saturating_mul(rounds).as_nanos();
        let most = time.saturating_mul(rows as u128) / took.as_nanos().max(1);
        return usize::try_from(most).map_or(rules.prefill_call_rows, |most| {
            most.min(rules.prefill_call_rows)
        });
    }
    let budget = Duration::from_millis(u64::from(cut_budget(gap, round_cost)));
    cost.tokens_within(budget)
        .unwrap_or(0)
        .min(rules.prefill_call_rows)
}

/// **What is left of one prompt, as the hold prices it** (S6-1d): its pinned chunks and tokens still to write, its
/// chunk grid (the plan's chunk, every remaining chunk that wide but the last) and the position one past its last token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptLeft {
    pub chunks: usize,
    pub tokens: usize,
    pub grid: usize,
    pub end: u64,
}

impl PromptLeft {
    /// **The chunks still to write, each its rows and the position one past its last row**, in order: the remainder
    /// starts at `end - tokens` and is cut at `grid` (zero: the tokens shared evenly), the last chunk taking the rest.
    pub fn chunks(&self) -> impl Iterator<Item = (usize, u64)> + '_ {
        let grid = if self.grid == 0 {
            self.tokens.div_ceil(self.chunks.max(1))
        } else {
            self.grid
        };
        let start = self.end.saturating_sub(self.tokens as u64);
        let mut written = 0_usize;
        (0..self.chunks).map(move |index| {
            let rest = self.tokens.saturating_sub(written);
            let width = if index + 1 == self.chunks {
                rest
            } else {
                grid.min(rest)
            };
            written += width;
            (width, start.saturating_add(written as u64))
        })
    }
}

/// **What the backend's stated row says the rest of a prompt costs** (S6-1d): every remaining chunk a prompt call of
/// its own ([`PassCostRow::prompt_call`]: the lone road's call a chunk, and on the packed road the most a chunk can cost,
/// riding with others sharing a fixed part), summed. `None` where the row prices nothing.
#[must_use]
pub fn stated_prompt_cost(row: &PassCostRow, left: PromptLeft) -> Option<Duration> {
    left.chunks().try_fold(Duration::ZERO, |sum, chunk| {
        row.prompt_call([chunk])
            .map(|cost| sum.saturating_add(cost))
    })
}

/// **What a slice that has just written a prompt may spend on the next one** (the GB10 burst of 2026-12-13): a written
/// prompt's first token is answered when the slice's turn ends, so a slice handing on to a long prompt holds it back by
/// that whole prompt (a 185-token prompt's first token 0.21 -> 1.11 s behind a 1,533-token one). Where the backend
/// rides decode rows in its prompt calls (`riders`, [`BackendRules::mixed`]) the slice hands on only to a prompt that
/// costs no more than the slice has run so far (`elapsed`), so a written prompt's first token waits at most twice what
/// the slice spent to reach it; a longer prompt starts in the next turn's call with the written seats riding it, and no
/// prompt time is lost. Elsewhere the hold's `left` stands, as before.
#[must_use]
pub fn hand_on_hold(riders: bool, left: Duration, elapsed: Duration) -> Duration {
    if riders { left.min(elapsed) } else { left }
}

/// **Whether a prompt with `left` to write is written in the same slice** (row 3; S6-1d): by the backend's stated row
/// where it prices prompts ([`PassCostRow::prices_prompts`]: its prompt part and its call both stated;
/// [`stated_prompt_cost`] at most `hold_left`), else by what the slice's chunks so far cost ([`ObservedCost::fits`],
/// exactly as before S6-1d; a row stating only its verify part is that case). A zero `hold_left` or a written prompt
/// admits nothing either way.
#[must_use]
pub fn prompt_fits(
    stated: Option<&PassCostRow>,
    observed: &ObservedCost,
    left: PromptLeft,
    hold_left: Duration,
) -> bool {
    match stated.filter(|row| row.prices_prompts()) {
        None => observed.fits(left.chunks, left.tokens, hold_left),
        Some(row) => {
            !hold_left.is_zero()
                && left.chunks > 0
                && stated_prompt_cost(row, left).is_some_and(|cost| cost <= hold_left)
        }
    }
}

/// **The rows one packed prefill pass holds, and the width a chunk of `tokens` takes in it** (ADR-0058; moved from the
/// serving executor's `packed_prefill_width`, S6-0's third move, row 7): a chunk as wide as `pass` or wider takes the
/// whole pass, a narrower one the power of two of sixteen-row tiles that covers it, the width its own prefill pass is
/// cut at. A call is filled up to one `pass` with this, so the backend packs it into one dispatch.
#[must_use]
pub fn packed_width(tokens: usize, pass: usize) -> usize {
    if tokens >= pass {
        pass
    } else {
        tokens.max(16).next_power_of_two().min(pass)
    }
}

/// **One prompt chunk ready to ride a call**: its tokens and its prompt's pinned chunk grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkReady {
    pub tokens: usize,
    pub grid: usize,
    /// **Whether it is the chunk behind the one before it in the list, of the same prompt**
    /// ([`BackendRules::packed_runs`]): it rides only where that one does, and takes no seat of its own.
    pub follows: bool,
}

/// **How far one prompt's chunks go in a packed call** ([`BackendRules::packed_runs`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedRuns {
    /// The most rows of one entry of the word, whatever the call holds: a longer one is refused at admission. The rest of
    /// the call is the next prompts'.
    pub entry: usize,
    /// **The positions at whose multiples the backend cuts its passes**, zero for a backend that runs an entry as one pass.
    /// A budget stops one pass, so a run that crosses such a position beside decoders would run whole.
    pub pass_ends: usize,
    /// **The decode rounds beside which a call with a long prompt may stand, by its price**, zero for no limit
    /// ([`kept_beside_a_long_prompt`]). A call that is held runs a part a round, and whoever arrives waits for its end. A long
    /// call reads cheaper and a short one lets the newcomer in sooner.
    /// Priced in rounds a call has fewer rows where they are dear: deep in a prompt a layer that attends takes four times as
    /// long (`evidence/TF-P02-142/order-in-a-packed-call-20261228.md`).
    pub rounds: u32,
}

impl PackedRuns {
    /// Whether the chunk that ends at position `through` rides in the run that begins at `from`; `budgeted` says that the
    /// call may be stopped at its layers' ends.
    #[must_use]
    pub const fn holds(self, from: usize, through: usize, budgeted: bool) -> bool {
        through.saturating_sub(from) <= self.entry
            && (!budgeted
                || self.pass_ends == 0
                || through <= (from - from % self.pass_ends).saturating_add(self.pass_ends))
    }
}

/// **The order of the prompts of a backend that packs runs** ([`BackendRules::packed_runs`]), behind the starved ones: by
/// the size of the whole prompt in powers of two, and within a size the caller's order, the oldest first. The fewest tokens
/// left would let every new prompt of the same length pass one that waits; the oldest alone would let one prompt of 200K
/// hold every short one behind it (`evidence/TF-P02-142/order-in-a-packed-call-20261228.md`).
#[must_use]
pub fn prompt_size_class(prompt_tokens: usize) -> u32 {
    usize::BITS - prompt_tokens.leading_zeros()
}

/// **The chunks one packed prefill call carries** (rows 6 and 7, S6-0's third move, the serving driver's `packed_call`
/// unchanged): over `ready`, the seats in the host's order (`None` a seat whose next chunk cannot be named), the first
/// chunk heads the call and sets its pass (its grid) and its limit (the larger of the pass and `call_rows`, the backend's
/// call rows); every later chunk of the same grid whose width ([`packed_width`]) still fits beside the ones taken rides, a
/// chunk that follows another of its prompt ([`ChunkReady::follows`]) only where that one rides;
/// the call stops once it is full or holds `most` chunks (ABI 30's bound). Answers the positions in `ready` it took, in
/// order; `ready` is read no further than the call needs.
pub fn pack_prompts(
    ready: impl IntoIterator<Item = Option<ChunkReady>>,
    call_rows: usize,
    most: usize,
) -> Vec<usize> {
    let mut call = Vec::new();
    let (mut used, mut pass, mut limit) = (0usize, 0usize, 0usize);
    for (at, chunk) in ready.into_iter().enumerate() {
        let Some(chunk) = chunk else {
            continue;
        };
        if call.is_empty() {
            pass = chunk.grid.max(1);
            limit = pass.max(call_rows);
        }
        let width = packed_width(chunk.tokens, pass);
        if !call.is_empty() && (used + width > limit || chunk.grid != pass)
            || chunk.follows && !rides_behind(&call, at)
        {
            continue;
        }
        used += width;
        call.push(at);
        if used >= limit || call.len() >= most {
            break;
        }
    }
    call
}

/// **The rows a call that packs runs has left while the host names its prompts' chunks** ([`BackendRules::packed_runs`]),
/// charged as [`pack_prompts`] and [`pack_cut_prompts`] charge them: only for a chunk that rides. So the host names no more
/// chunks than the call can carry, and the call is the one it would be if every chunk of every prompt were named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallRoom {
    left: usize,
    pass: usize,
    least: usize,
}

impl CallRoom {
    /// A call of `call_rows`, in which a later prompt rides from `least` rows on ([`PackedCut::least`], zero for a call that
    /// is not cut).
    #[must_use]
    pub const fn of(call_rows: usize, least: usize) -> Self {
        Self {
            left: call_rows,
            pass: 0,
            least,
        }
    }

    /// The most chunks of a prompt cut at `grid` worth naming, one at least.
    #[must_use]
    pub fn chunks(self, grid: usize) -> usize {
        let grid = grid.max(1);
        if self.pass != 0 && self.pass != grid {
            return 1;
        }
        self.left.div_ceil(grid).max(1)
    }

    /// Whether `chunk`, the next one named, rides, and takes its rows if it does. Behind a chunk that does not ride none of
    /// its prompt's does.
    pub fn take(&mut self, chunk: ChunkReady) -> bool {
        let grid = chunk.grid.max(1);
        let short = chunk.tokens < self.least;
        let width = packed_width(chunk.tokens, grid);
        if self.pass == 0 {
            self.pass = grid;
            // (a short head goes alone)
            self.left = if short {
                0
            } else {
                grid.max(self.left).saturating_sub(width)
            };
            return true;
        }
        let rides = grid == self.pass && width <= self.left && (chunk.follows || !short);
        if rides {
            self.left -= width;
        }
        rides
    }
}

/// **How a call that packs runs is held to `rows` where it carries a long prompt** ([`PackedRuns::rounds`]): `chunks` in the
/// call's order, each its tokens, whether its prompt is longer than a whole call, and whether it follows the one before it. Answers
/// which of them stay: the first always, a long prompt's while the call with it has at most `rows`, and behind one of those no chunk that
/// passes them; behind one that goes, none of its prompt's stays.
///
/// A call of short prompts alone is not held: each of them has its first text at its end, and a smaller call reads slower. On
/// four RTX 3090s with 32 prompts of 5K every call was held to 3,300 rows, read 13 % fewer rows a second and cost the cell 15 to 19 %
/// of its rate (measured, 2026-12-28).
#[must_use]
pub fn kept_beside_a_long_prompt(chunks: &[(usize, bool, bool)], rows: usize) -> Vec<bool> {
    let (mut used, mut beside_long, mut stays) = (0_usize, false, true);
    chunks
        .iter()
        .enumerate()
        .map(|(at, &(tokens, long, follows))| {
            let with = used.saturating_add(tokens);
            stays = (stays || !follows) && (at == 0 || with <= rows || !(long || beside_long));
            if stays {
                used = with;
                beside_long |= long;
            }
            stays
        })
        .collect()
}

/// Whether the chunk before `at` in the list was the last one taken into `call`.
fn rides_behind(call: &[usize], at: usize) -> bool {
    at.checked_sub(1)
        .is_some_and(|before| call.last() == Some(&before))
}

/// **The packed calls a backend cuts at its layers' ends** (ABI 82, [`BackendRules::packed_cut`]): at most `runs` chunks
/// (the records its cut pass walks, one a run) and none shorter than `least` rows (a shorter chunk takes a pass of its
/// own on the backend, so a call carrying it would run as several passes, none cut). The host packs a call beside
/// decoders within these ([`pack_cut_prompts`]), so it never offers rows the backend runs whole.
///
/// **And at most `seats` seats** (the backend's measured row): a pass of a few seats' chunks costs a chunk what a pass
/// of all of them does where the backend's packing gains nothing past a few, so the host's order carries its first seats
/// to their first tokens in calls of `seats` chunks before the later ones start, where a call of every waiting seat
/// would answer them all together at the last one's time; `seats` equal to `runs` packs every waiting seat.
///
/// **And how long a burst's shortest prompt may be to be written ahead of it** (`burst_lead`, the backend's row, tokens
/// left; zero leads none; [`burst_lead`]): eight requests seated at once, none started, fill every call to the call rows,
/// so each prompt's chunks ride passes of every seat's rows and all eight answer together near the last; where the
/// order's head (the fewest tokens left) is no longer than the row, it is written first, alone, and the rest are packed
/// after it as before. The Apple GPU's row is its call's rows; AMD's reaches any head (a lone prompt's pass there is
/// no slower a token than a packed call's).
///
/// **And how many prompt tokens a led burst's seats may have left for its calls to run whole beside the lead**
/// (`led_whole`, the backend's row; [`led_burst_rides_whole`]): the burst's calls run whole and the lead decodes one
/// row between them, so the lead waits a whole call a token for as long as the burst writes. The Apple GPU's row reaches
/// any burst; AMD's holds a burst of eight 2K prompts whole (seven members, 14,336 tokens) and keeps the decode gap
/// beside members with more left (four 64K members rode 255 whole calls of 1,024 rows, 180 to 217 ms each, and the lead
/// decoded at 3.7 t/s for 69 s, `evidence/TF-P02-140/amd-decode-beside-a-led-burst-20261215.md`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedCut {
    pub runs: usize,
    pub least: usize,
    pub seats: usize,
    pub burst_lead: usize,
    pub led_whole: usize,
}

/// **Whether a led burst's calls still run whole beside its lead** ([`PackedCut::led_whole`]): where the backend's row
/// holds the prompt tokens the burst's seats have left (`rest`). Past the row the driver keeps its decode gap for the
/// burst's calls as for any other, so they are cut at their layers' ends beside the lead; once the burst's rest comes
/// within the row they run whole again.
#[must_use]
pub fn led_burst_rides_whole(cut: Option<PackedCut>, rest: usize) -> bool {
    cut.is_some_and(|cut| rest <= cut.led_whole)
}

/// **Whether a packed call carries the head's prompt alone, ahead of a burst** ([`PackedCut::burst_lead`]; the Apple
/// GPU's eight simultaneous 1K clients of 2026-12-14): where the backend's row says so (`cut`, its row whether or not
/// decoders wait), at least two prompts wait for the call (`waiting`), no seat seated other than the head has written a
/// chunk (`started` false: a burst is led once, at its start, never seat by seat, and never beside seats already served;
/// the head's own chunks, written alone before the burst seated beside it, start nothing, 2026-12-15), and the
/// head's prompt (`head_rest` tokens, the first in the host's order: the fewest left) is no longer than the row (`cut`'s
/// `burst_lead`). The head is then written in passes of its own rows (one run where
/// the backend runs one and no decoder waits) and answers its first token about one call ahead of the burst, where it
/// waited for passes as wide as every seat's chunks; the others then pack exactly as without the lead, at the cost of
/// one pass of the head's rows, which their own calls no longer carry. **The serving driver answers the head's first
/// token as its call ends** (the lead's slice hands on to nothing), **and keeps no decode gap while the call it would make
/// next carries a seat of the led burst** (a member held for room, or a call of later arrivals only, keeps the gap; the
/// review of ead4ee887, its M2): the burst's packed calls run whole and the head decodes between them, where a cut budget split each
/// call into segments of 75 to 220 ms beside it (a 3,499-row call 0.62 s in four pieces against about 0.45 s whole,
/// `evidence/TF-P02-140/raw/apple-qwen4-series-end-20261214/run-lead/`). A burst whose head is longer than the row, a
/// lone prompt, a burst beside started or decoding seats, and every backend whose row leaves it off pack as before.
/// **A seat the lead's call refused and abandoned still passes over the seats seated before it** in the driver's
/// starvation guard (the review of ead4ee887, its H1), so a stream of refused short leaders never holds a longer prompt
/// back for good.
///
/// **A lead goes on until its head's prompt is written, and only while no other seat writes or decodes** (the reviews
/// of ead4ee887, its M1, and of 7438bef29, its H): a run the planner stopped short (its unpriced 2,048 tokens of a
/// 3,072-token head) or a room or snapshot cut leaves the head started, and since the head's own chunks start nothing
/// it is still written alone, from where it stands, within each run's own bounds; a seat seated since that writes a
/// chunk or decodes (a short newcomer packed beside it) ends the lead for good, so no remembered leader ever shuts a
/// burst's progressed seat out beside a decoder.
#[must_use]
pub fn burst_lead(cut: Option<PackedCut>, waiting: usize, started: bool, head_rest: usize) -> bool {
    cut.is_some_and(|cut| head_rest <= cut.burst_lead) && waiting >= 2 && !started && head_rest > 0
}

/// **The chunks one packed call the backend cuts carries** (ABI 82): [`pack_prompts`] within `cut` ([`PackedCut`]): a
/// head chunk shorter than `cut.least` goes alone (a lone chunk, cut or whole as a lone chunk is); every later chunk
/// rides only where it is at least `cut.least` rows; the call stops at `cut.runs` chunks, and at `cut.seats`. A chunk that
/// follows another of its prompt ([`ChunkReady::follows`]) lengthens that one's run: it counts for neither, and may be
/// short.
pub fn pack_cut_prompts(
    ready: impl IntoIterator<Item = Option<ChunkReady>>,
    call_rows: usize,
    most: usize,
    cut: PackedCut,
) -> Vec<usize> {
    let mut call = Vec::new();
    let (mut used, mut pass, mut limit, mut seats) = (0usize, 0usize, 0usize, 0usize);
    let most_seats = most.min(cut.runs.max(1)).min(cut.seats.max(1));
    for (at, chunk) in ready.into_iter().enumerate() {
        let Some(chunk) = chunk else {
            continue;
        };
        if call.is_empty() {
            if chunk.follows {
                continue;
            }
            pass = chunk.grid.max(1);
            limit = pass.max(call_rows);
            used += packed_width(chunk.tokens, pass);
            seats = 1;
            call.push(at);
            if chunk.tokens < cut.least {
                break;
            }
        } else {
            let width = packed_width(chunk.tokens, pass);
            let rides = if chunk.follows {
                rides_behind(&call, at)
            } else {
                // the last seat is taken: only its own run may still grow
                if seats >= most_seats {
                    break;
                }
                chunk.tokens >= cut.least
            };
            if !rides || used + width > limit || chunk.grid != pass {
                continue;
            }
            used += width;
            seats += usize::from(!chunk.follows);
            call.push(at);
        }
        if used >= limit || call.len() >= most {
            break;
        }
    }
    call
}

/// **The chunks a mixed round's call carries beside its riding rows** (row 8, S6-0's third move, the serving driver's
/// `mixed_call` unchanged): over `ready` in the host's order, the first chunk heads the call (none at all, `Some` of no
/// chunk, where it alone passes `room`, the pass's rows the riders leave) and sets its grid; every later chunk of that
/// grid whose tokens still fit `room` rides; the call stops once it fills `room` or holds `most` chunks. Rows are counted
/// in tokens, as the pass holds them. `None` where no seat's next chunk can be named. Each chunk taken is its place in
/// `ready` and its rows.
///
/// **Under `piece` ([`MixedRounds::piece`]) the call carries at most that many prompt rows**, and the chunk that
/// passes what is left rides as its first rows, whole groups ([`Piece::group`]), and ends the call.
pub fn pack_mixed(
    ready: impl IntoIterator<Item = Option<ChunkReady>>,
    room: usize,
    piece: Option<Piece>,
    most: usize,
) -> Option<Vec<(usize, usize)>> {
    let room = piece.map_or(room, |piece| room.min(piece.least));
    let mut call = Vec::new();
    let (mut used, mut pass) = (0usize, 0usize);
    for (at, chunk) in ready.into_iter().enumerate() {
        let Some(chunk) = chunk else {
            continue;
        };
        let left = room - used;
        if !call.is_empty() && chunk.grid != pass {
            continue;
        }
        if chunk.tokens > left {
            let rows = piece.map_or(0, |piece| piece.of_chunk(left, chunk.tokens));
            if rows > 0 {
                call.push((at, rows));
                break;
            }
            if call.is_empty() {
                return Some(Vec::new());
            }
            continue;
        }
        if call.is_empty() {
            pass = chunk.grid.max(1);
        }
        used += chunk.tokens;
        call.push((at, chunk.tokens));
        if used >= room || call.len() >= most {
            break;
        }
    }
    (!call.is_empty()).then_some(call)
}

/// **The fewest rows a batched step carries** (row 9, S6-0's fourth move): one ready seat steps alone, through its own
/// word; two or more are offered as one batch.
pub const BATCH_LEAST_ROWS: usize = 2;

/// **Whether a refused batched offer still stands against the one gathered now** (row 9, the serving driver's offer
/// backoff unchanged): its retry time has not come and every seat it refused is offered again, so this one cannot fit
/// either; an offer a refused seat has left is another offer and is sent at once.
#[must_use]
pub fn offer_stands<T: PartialEq>(
    now: Instant,
    retry_at: Instant,
    refused: &[T],
    offered: &[T],
) -> bool {
    now < retry_at && refused.iter().all(|slot| offered.contains(slot))
}

/// **What the chain's eligibility reads of a round** (row 15, ABI 44; the adapter's `chain_ready` unchanged).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainAsk {
    /// The composition chains greedy steps at all.
    pub chained: bool,
    /// The round reads picks: a batch always does, a lone step only where its pick was asked for (row 16).
    pub reads_picks: bool,
    /// The seats rewind, or every seat of the round is one whose request does not draft (a seat that cannot rewind
    /// keeps the chained step and its pick, so a verify run would start where the kept step already folded).
    pub rewinds_or_plain: bool,
    /// The backend has not refused the chained words, nor the greedy words.
    pub chain_offered: bool,
    pub greedy_offered: bool,
    /// No async-ticket road is in the way.
    pub async_steps: bool,
    /// The model is bound.
    pub bound: bool,
    /// Every seat of the round picks on the device: marked for the argmax, or drawing on the device where the chained
    /// sampled picks ride (ABI 70).
    pub all_picked: bool,
    /// **The call after the round** ([`NextCall`], ADR-0062 amendments of 2026-12-06), as the driver states it.
    pub next_call: NextCall,
    /// **A chained step is kept beside a prompt's chunk**: the executor adopts it there (a seat that cannot rewind, or one
    /// that rewinds under a plan that orders no lone decode row), where a plan that orders a lone decode row (role 23)
    /// cuts every step back, so the device ran it for nothing.
    pub kept_beside_a_prompt: bool,
}

/// **What the call after a decode round is, for that round's seats** (ADR-0062 amendments of 2026-12-06), stated by the
/// driver before every round it gathers: what a chained step run ahead of it would become.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NextCall {
    /// No prompt waits: the next call is the seats' next decode round, which the chain's step is.
    #[default]
    Decode,
    /// **The seats' next steps ride a prompt's call** (a driver that mixes decode rows into prompt calls, a prompt
    /// waiting, and the planner composing the call): a chain would run those steps ahead, and the call would find them
    /// held and be declined at every boundary. No step is chained.
    Rides,
    /// **A prompt's call the seats' next steps do not ride comes first** (a driver that does not mix, or a mixed call the
    /// planner declines): a chained step runs ahead of the prompt's chunk, and is worth it only where it is kept beside
    /// it ([`ChainAsk::kept_beside_a_prompt`]).
    Prompt,
    /// **A seat's promise of room grows before its next step** (ADR-0055): a reservation, which no device takes beside a
    /// step of that seat in flight. A chained step would be settled for it, and on seats that rewind that threw the whole
    /// round away, every client's step (2026-12-25: a round for each client in every 128 tokens it writes). Stated as well where an
    /// answer goes out next for one that waits outside, whose copy no device makes beside a step in flight either.
    Grows,
}

/// **What a round does with the chain** ([`chain_rides`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChainRide {
    /// The round runs the ordinary road.
    Off,
    /// The round takes the step in flight that answers it and starts none behind it: what comes next would settle that one.
    Lands,
    /// The round starts the one after it before it answers.
    Ahead,
}

/// **Whether every step of a round rides the chain** (row 15): every part of [`ChainAsk`] says yes, no async ticket
/// is in the way, and the call after the round says whether a step chained behind it has something to do ([`NextCall`]).
/// Where it has none the round still takes what is in flight for it, so no pass the device ran is thrown away.
#[must_use]
pub const fn chain_rides(ask: ChainAsk) -> ChainRide {
    let ahead = match ask.next_call {
        NextCall::Decode => true,
        NextCall::Rides | NextCall::Grows => false,
        NextCall::Prompt => ask.kept_beside_a_prompt,
    };
    let rides = ask.chained
        && ask.reads_picks
        && ask.rewinds_or_plain
        && ask.chain_offered
        && ask.greedy_offered
        && !ask.async_steps
        && ask.bound
        && ask.all_picked;
    match (rides, ahead) {
        (false, _) => ChainRide::Off,
        (true, false) => ChainRide::Lands,
        (true, true) => ChainRide::Ahead,
    }
}

/// **Whether a round of `width` steps reads its picks on the device** (row 16): a batch always does; a lone step where
/// its pick was asked for (`pick_wanted`, the one-seat device pick).
#[must_use]
pub const fn reads_picks(width: usize, pick_wanted: bool) -> bool {
    width > 1 || pick_wanted
}

/// **The seats of a round that may draft when the backend holds `lanes` verify lanes**
/// (ADR-0050 amendment of 2026-10-28; moved from the serving executor, S6-0's fifth move, row 12), or `None` when the round's `seats` do not outnumber them.
///
/// A seat that drafts makes a run of more than one token, which holds a lane until its commit;
/// at most `lanes` of them per round. They are the seats whose drafts are worth most by the
/// TF-P02-130 policy's own measure: a seat's `j`-th draft token is worth `aʲ` committed tokens
/// (`a = rates[i]`, its expected acceptance) for one verify row, the same row price for every
/// seat, so the seats of highest acceptance hold every best set of drafts the round gate can
/// choose with at most `lanes` seats drafting. Among equal rates the seat measured least comes
/// first (`trials[i]`, its own decayed verify count): an unmeasured seat is assumed to accept as
/// every request is before its first verify, so seats whose drafts were rejected never keep the
/// lanes from seats never tried (measured: twenty seats where the first eight's drafts were
/// rejected and the pooled rate fell to zero verified once, then never again). Then the round's
/// order. The others take their ordinary one-token step this round.
#[must_use]
pub fn lane_holders<T: Copy>(
    seats: &[T],
    rates: &[f64],
    trials: &[f64],
    lanes: usize,
) -> Option<Vec<T>> {
    if seats.len() <= lanes {
        return None;
    }
    let finite = |value: Option<&f64>| value.copied().filter(|value| value.is_finite());
    let mut ranked: Vec<(usize, f64, f64)> = (0..seats.len())
        .map(|index| {
            (
                index,
                finite(rates.get(index)).map_or(0.0, |rate| rate.clamp(0.0, 1.0)),
                finite(trials.get(index)).map_or(0.0, |trials| trials.max(0.0)),
            )
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.2.total_cmp(&b.2)));
    Some(
        ranked
            .iter()
            .take(lanes)
            .filter_map(|(index, _, _)| seats.get(*index).copied())
            .collect(),
    )
}

/// **The verify rows a drafting request carries** (the shared rule, TF-P02-104, owner decision of
/// 2026-11-12; moved from the serving executor, S6-0's fifth move, row 13): the width `w` in `2..=most` that maximises the expected tokens a round keeps over
/// its cost, `(1 + a + a² + … + a^(w-1)) / (1 + base_per_k · k + w · (row + row_per_k · k))` at the
/// request's own per-token acceptance `a` (the serving executor's `acceptance_rate` of its decayed walk
/// trials: each verify adds its accepted tokens to the successes and one
/// failure where it rejected one; 1.0 before its first verify) and `k = position / 1000`; the
/// narrowest on a tie. The drafter still proposes its block; only the verified prefix is chosen, and
/// every verified row is the ordinary step's, so a T=0 text does not change.
#[must_use]
pub fn adaptive_verify_rows(
    most: usize,
    acceptance: f64,
    position: u64,
    cost: tenta_execution_artifact::pass_cost::PassCost,
) -> usize {
    let most = most.max(2);
    let k = position as f64 / 1000.0;
    let fixed = 1.0 + cost.base_per_k.max(0.0) * k;
    let row = (cost.row + cost.row_per_k * k).max(0.0);
    let rate = acceptance.clamp(0.0, 1.0);
    let (mut best, mut chosen) = (f64::MIN, 2_usize);
    let (mut expected, mut chance) = (1.0_f64, 1.0_f64);
    for width in 2..=most {
        chance *= rate;
        expected += chance;
        let value = expected / (fixed + width as f64 * row);
        if value > best {
            best = value;
            chosen = width;
        }
    }
    chosen
}

/// **The runs of more than one token among runs of `lengths`** (row 12, S6-0's fifth move): each needs a verify lane until
/// its commit (ADR-0050 amendment of 2026-10-28); a run of one token is a plain step and needs none.
pub fn multi_token_runs(lengths: impl IntoIterator<Item = usize>) -> usize {
    lengths.into_iter().filter(|length| *length > 1).count()
}

/// **A round of `lengths` cut to at most `lanes` runs of more than one token** (row 12): every run stays, the first
/// `lanes` drafted runs in run order whole and every later one cut to its first token, a plain step. A run cut so needs
/// no lane and no record, so the round keeps every seat in one pass: a prefix of the round left each seat past it to
/// step alone (one R9700, Qwen 3.8 27B at 32 clients, 2026-12-09: a cut to eight drafted runs walked 24 seats alone,
/// 34 ms each).
pub fn lane_cut(lengths: impl IntoIterator<Item = usize>, lanes: usize) -> Vec<usize> {
    let mut multi = 0;
    lengths
        .into_iter()
        .map(|length| {
            if length <= 1 {
                length
            } else if multi < lanes {
                multi += 1;
                length
            } else {
                1
            }
        })
        .collect()
}

/// **Runs of `lengths` cut, in order, into verify calls of at most `widest` rows each** (row 14, S6-0's fifth move): the
/// half-open run ranges of each call. One call when they fit one; a run is never cut across two calls.
pub fn verify_calls(
    lengths: impl IntoIterator<Item = usize>,
    widest: usize,
) -> Vec<std::ops::Range<usize>> {
    let mut calls = Vec::new();
    let (mut start, mut rows, mut count) = (0, 0, 0);
    for (index, length) in lengths.into_iter().enumerate() {
        if rows > 0 && rows + length > widest {
            calls.push(start..index);
            start = index;
            rows = 0;
        }
        rows += length;
        count = index + 1;
    }
    if start < count {
        calls.push(start..count);
    }
    calls
}

/// **What a round over some seats is measured to cost, in seconds** (TF-P02-130): the plain
/// batched step, and a verify round by the number of verify calls it makes, each as the decayed
/// mean of its rows beyond one a seat and its seconds, with the slope of its seconds over those
/// rows once their widths vary. Every figure is a round's whole time, from one dispatch to the
/// next (the executor's `record_cost`): the drafter pass, the commits and the host's walk included.
///
/// The default — no plain price, no verify round — prices nothing: [`round_draft_lengths`] then
/// answers a plain step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RoundPrices {
    /// Seconds of a plain batched step over the seats.
    pub plain: f64,
    /// Verify rounds, one entry per number of passes measured.
    pub verify: Vec<VerifyRoundPrice>,
    /// **The rows one pass of a verify holds** ([`BackendRules::verify_pass_rows`]), zero for
    /// [`SPECULATION_PASS_DEFAULT_ROWS`]: a round's passes are counted by it ([`verify_round_calls_of`]).
    pub pass_rows: usize,
}

/// One kind of verify round in [`RoundPrices`]: those of `calls` passes.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VerifyRoundPrice {
    /// The passes the round ran.
    pub calls: usize,
    /// The mean drafted rows of such a round: its rows less one a seat.
    pub extra_rows: f64,
    /// The mean seconds of such a round.
    pub seconds: f64,
    /// What one more drafted row adds, in seconds, once the rounds' widths varied.
    pub slope: Option<f64>,
}

impl RoundPrices {
    /// **These prices for seats whose next step their chain ran ahead**: leaving the chain throws that step away, so the first
    /// round off it costs `turn` seconds more, one plain step for a seat alone.
    #[must_use]
    pub fn off_the_chain(mut self, turn: f64) -> Self {
        for round in &mut self.verify {
            round.seconds += turn;
        }
        self
    }

    /// **What a verify round of `extra` drafted rows making `calls` calls is expected to cost**:
    /// the rounds measured with as many calls, along their slope (flat before one is measured,
    /// which overprices a round narrower than those measured and so never drafts on a guess);
    /// otherwise the nearest number of calls measured, with a plain step's seconds for each call
    /// more or less — a call is a pass over the weights, which is what a plain step is. Never
    /// below a plain step. `None` before any verify round was measured.
    #[must_use]
    pub fn verify_seconds(&self, extra: usize, calls: usize) -> Option<f64> {
        let nearest = self
            .verify
            .iter()
            .min_by_key(|price| (price.calls.abs_diff(calls), price.calls))?;
        // The slope is held to the measured rounds' premium a drafted row: a line fitted over a
        // few rows' difference in width is noise (measured on the pair at sixteen seats, 1.6-19 ms
        // a row against about 0.36), and no row costs more than the whole premium spread over all.
        let premium = if nearest.extra_rows > 0.0 {
            ((nearest.seconds - self.plain) / nearest.extra_rows).max(0.0)
        } else {
            0.0
        };
        // A measured round no dearer than a plain step leaves no premium: a wider one is then
        // charged its whole seconds a row it adds (the review's L2), never nothing.
        let most = if premium > 0.0 {
            premium
        } else {
            nearest.seconds / nearest.extra_rows.max(1.0)
        };
        // Without a slope a round narrower than those measured is priced as they
        // are and a wider one at the whole premium a row: both dearer than they are, never
        // cheaper.
        let slope = match nearest.slope {
            Some(slope) => slope.clamp(0.0, most),
            None if extra as f64 > nearest.extra_rows => most,
            None => 0.0,
        };
        let along = nearest.seconds + slope * (extra as f64 - nearest.extra_rows);
        let calls_apart = calls as f64 - nearest.calls as f64;
        Some((along + calls_apart * self.plain).max(self.plain))
    }

    /// **How many of `more` rows a verify round of `seats` that drafts `drafted` may add and still end within `gap` seconds**, what
    /// a running client may wait (`BackendRules::decode_gap`): of a round of many requests most get one token or two, and each
    /// waits for all its rows. All of them where no gap is stated and where the plain step alone is longer.
    #[must_use]
    pub fn rows_within(
        &self,
        gap: Option<f64>,
        (seats, drafted): (usize, usize),
        more: usize,
    ) -> usize {
        let Some(gap) = gap.filter(|gap| self.plain <= *gap) else {
            return more;
        };
        let fits = |added: &usize| {
            let drafted = drafted + added;
            let calls = verify_round_calls_of(seats + drafted, self.pass_rows);
            self.verify_seconds(drafted, calls)
                .is_none_or(|seconds| seconds <= gap)
        };
        (1..=more).take_while(fits).count()
    }
}

/// **The rows a round of `rows` rows has left** up to `most`: those of the pass its last row lies in and of `more` passes behind it.
/// Up to `most` alone where a round is one pass (`pass_rows` zero).
#[must_use]
pub const fn room_in_passes(rows: usize, most: usize, pass_rows: usize, more: usize) -> usize {
    let end = if pass_rows == 0 {
        most
    } else {
        rows.div_ceil(pass_rows)
            .saturating_add(more)
            .saturating_mul(pass_rows)
    };
    if end < most { end } else { most }.saturating_sub(rows)
}

/// The verify calls a round of `rows` rows is counted as making: one per `call_rows` rows, the
/// model's verify-call rows (ABI 84; zero for [`SPECULATION_PASS_DEFAULT_ROWS`]) (TF-P02-130). The
/// executor keys its measured verify rounds by it and the round gate predicts with it, so the two
/// always mean the same thing.
#[must_use]
pub const fn verify_round_calls_of(rows: usize, call_rows: usize) -> usize {
    let call = if call_rows == 0 {
        SPECULATION_PASS_DEFAULT_ROWS
    } else {
        call_rows
    };
    let calls = rows.div_ceil(call);
    if calls == 0 { 1 } else { calls }
}

/// **How much better a verify round must be expected to serve before a gate that stands on plain
/// steps drafts again** (TF-P02-130): 5%. A gate that drafts goes back to plain steps as soon as
/// they are expected to serve more, so it never knowingly loses; the margin keeps a round near the
/// crossover from changing side on every new estimate.
pub const ROUND_GATE_MARGIN: f64 = 0.05;

/// **How much better a round of copies must be expected to serve than the plain steps of several seats**: three twentieths. What a
/// copy will keep is a guess of a few matches, and the steps it takes the place of were measured, so one that only just wins
/// loses on average. Of 91 runs of such rounds at two to eight seats (2026-12-26, Qwen4-35B-A3B on one RTX 3090) the 12 expected to
/// commit less than 1.35 times a plain step's tokens lost 74 ms together, those over twice as much won 21 s
/// (`evidence/TF-P02-140/a-gate-that-locked-20261226.md`).
pub const CROWD_COPY_MARGIN: f64 = 0.15;

/// **Each seat's draft length for one round, or none at all: a plain batched step** (TF-P02-130; the round gate, row 11
/// of the host inventory, moved from the serving executor unchanged in S6-0's sixth move).
///
/// The round's choice is made by what it serves: a plain step commits one token a seat in
/// `prices.plain` seconds; a verify round in which seat `i` drafts `kᵢ` tokens commits
/// `Σ (1 + aᵢ + aᵢ² + … + aᵢ^kᵢ)` (`aᵢ = rates[i]`, the walk stopping at the first rejected token)
/// in [`RoundPrices::verify_seconds`] of its drafted rows. The `j`-th draft token of seat `i` is
/// worth `aᵢʲ` tokens and costs one row, so the best round of `n` drafted rows drafts the `n`
/// tokens worth most; the round takes the `n` (up to `limit` a seat, and no more rows than
/// `most_rows`) that serves most tokens a second and drafts only if that beats the plain step —
/// by [`ROUND_GATE_MARGIN`] when the last decision (`drafting`) was a plain step, the verify
/// round's expected rate first scaled by `calibration`: what the verify rounds the gate chose
/// served against what it expected of them (the serving executor's speculation tally). A seat whose
/// drafts are never accepted therefore adds no rows, and a round where only some seats' drafts
/// pay drafts for those seats alone.
///
/// It decides only what is **proposed**: the verify still decides what is committed, every row
/// the ordinary step's, so no answer depends on it.
///
/// **Requests that wait for the round** (`waiting`: seated and still prefilling, TF-P02-104,
/// 2026-11-14): a verify round lasts longer than the plain step it replaces, and each request still
/// writing its prompt waits that much longer for its next slice. The extra time `v - p` of a verify
/// round of `v` seconds over the plain step's `p` is charged once for each of them: a round drafts
/// only where the tokens it serves over the plain step's pay for it, `E p - seats v > waiting (v - p)`,
/// which is `(E + waiting) / v > (seats + waiting) / p`: each waiting request counts as one more seat
/// that takes one token either way. The round chosen is the one of the most `(E + waiting) / v`, the
/// margin is the plain side's, and with nothing waiting the rule is the one above, bit for bit. It
/// moves only whether and how much a round drafts; every row is the ordinary step's.
#[must_use]
pub fn round_draft_lengths(
    rates: &[f64],
    limit: usize,
    most_rows: usize,
    prices: &RoundPrices,
    (drafting, waiting): (bool, usize),
    calibration: f64,
) -> Vec<usize> {
    round_draft_choice(
        (rates, &[]),
        limit,
        most_rows,
        prices,
        (drafting, waiting),
        calibration,
    )
    .0
}

/// [`round_draft_lengths`] (row 11, S6-0's sixth move, moved from the serving executor unchanged) with the tokens a second it expects of the best verify round and of
/// the plain step, for the diagnostic trace, **and each seat's proposal yield** (`yields[i]`, one where the slice is
/// shorter: the serving executor's `SpeculationTally::yield_of`): seat `i` proposes a draft with probability `yᵢ`, so its `j`-th draft
/// token is worth `yᵢ aᵢʲ` and a seat that proposes nothing adds no row the round is expected to gain by. With every
/// yield at one the choice is the rule above, bit for bit.
pub fn round_draft_choice(
    (rates, yields): (&[f64], &[f64]),
    limit: usize,
    most_rows: usize,
    prices: &RoundPrices,
    (drafting, waiting): (bool, usize),
    calibration: f64,
) -> (Vec<usize>, f64, f64) {
    let seats = rates.len();
    let lengths = vec![0; seats];
    if seats == 0
        || limit == 0
        || prices.plain.is_nan()
        || prices.plain <= 0.0
        || prices.verify.is_empty()
    {
        return (lengths, 0.0, 0.0);
    }
    let mut lengths = lengths;
    let mut tokens: Vec<(f64, usize)> = Vec::with_capacity(seats * limit);
    for (seat, rate) in rates.iter().enumerate() {
        let rate = if rate.is_finite() {
            rate.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mut worth = match yields.get(seat) {
            Some(share) if share.is_finite() => share.clamp(0.0, 1.0),
            Some(_) => 0.0,
            None => 1.0,
        };
        for _ in 0..limit {
            worth *= rate;
            if worth <= 0.0 {
                break;
            }
            tokens.push((worth, seat));
        }
    }
    // The most valuable first; a seat's own tokens stay in order (each worth less than the one
    // before it, ties kept in place by the stable sort).
    tokens.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut expected = seats as f64;
    // Each waiting request counts as one more seat that takes one token either way: the round that
    // serves most is the one of the most `(E + waiting) / v`, which is the plain rule with none.
    let waiting = waiting as f64;
    let mut best = (0.0_f64, 0_usize);
    let mut best_rate = 0.0_f64;
    let mut best_seconds = 0.0_f64;
    for (index, (worth, _)) in tokens.iter().enumerate() {
        let drafted = index + 1;
        let rows = seats + drafted;
        if rows > most_rows {
            break;
        }
        expected += worth;
        let Some(seconds) =
            prices.verify_seconds(drafted, verify_round_calls_of(rows, prices.pass_rows))
        else {
            return (lengths, 0.0, 0.0);
        };
        let rate = expected / seconds;
        let served = rate + waiting / seconds;
        if served > best.0 {
            best = (served, drafted);
            best_rate = rate;
            best_seconds = seconds;
        }
    }
    // What verify rounds really served against what was expected of them scales the best one's own
    // tokens; the waiting requests' share is what the round's length makes it.
    let calibration = if calibration.is_finite() && calibration > 0.0 {
        calibration
    } else {
        1.0
    };
    if best.1 > 0 {
        best.0 = best_rate * calibration + waiting / best_seconds;
    }
    let plain = seats as f64 / prices.plain + waiting / prices.plain;
    let needed = if drafting {
        plain
    } else {
        plain * (1.0 + ROUND_GATE_MARGIN)
    };
    if best.1 == 0 || best.0 <= needed {
        return (lengths, best.0, plain);
    }
    for (_, seat) in tokens.iter().take(best.1) {
        if let Some(length) = lengths.get_mut(*seat) {
            *length += 1;
        }
    }
    (lengths, best.0, plain)
}

/// **What a verify round that only checks copies of the text costs before one was measured**, against the plain step: the round,
/// and each copied row for a seat alone and, beside others, at most a third of a seat's share of the step, or `seat`, what one
/// more seat adds to the measured plain steps, where that is more: on one GB10 32 seats step in 101 ms and eight in 46, and a
/// round of 32 seats with 23 copied rows took 186 where the share said 138 (2026-12-26). The first such round replaces it.
#[must_use]
pub fn copy_round_unmeasured(plain: f64, seats: usize, seat: f64) -> VerifyRoundPrice {
    VerifyRoundPrice {
        calls: 1,
        extra_rows: 0.0,
        seconds: plain * 1.15,
        slope: Some(
            (plain * (0.35 / seats.max(7) as f64)).max(seat.min(plain / seats.max(1) as f64)),
        ),
    }
}

/// **How many tokens each seat copies from its own text in a round whose other rows are plain steps** (ADR-0062 amendment of
/// 2026-12-25 on the text before the drafter). `holds[i][j]` is how likely the first `j + 1` tokens of seat `i`'s copy are all
/// kept, empty for a seat with none. As [`round_draft_lengths`] does, the round takes the tokens worth most while they serve more
/// a second, and none where that is not [`ROUND_GATE_MARGIN`] over the plain step of a lone seat, [`CROWD_COPY_MARGIN`] over that
/// of several, and over `beside`, the tokens a second the seats' drafter serves them at now. `prices` are those of rounds that check copies: no pass of a drafter is in them.
///
/// **A seat that copies nothing waits for one token**, so a round with such a seat takes no longer than `gap` seconds, what a
/// running client may wait (`BackendRules::decode_gap`). A seat that copies gets its tokens for the wait.
#[must_use]
pub fn round_copy_lengths(
    holds: &[Vec<f64>],
    most_rows: usize,
    prices: &RoundPrices,
    waiting: usize,
    beside: f64,
    gap: Option<f64>,
) -> Vec<usize> {
    let seats = holds.len();
    let mut lengths = vec![0; seats];
    if seats == 0 || prices.plain.is_nan() || prices.plain <= 0.0 {
        return lengths;
    }
    let mut tokens: Vec<(f64, usize)> = holds
        .iter()
        .enumerate()
        .flat_map(|(seat, holds)| holds.iter().map(move |held| (*held, seat)))
        .filter(|(held, _)| *held > 0.0)
        .collect();
    // (a seat's own tokens stay in order: none is likelier than the one before it, and the sort is stable)
    tokens.sort_by(|a, b| b.0.total_cmp(&a.0));
    let waiting = waiting as f64;
    let plain = (seats as f64 + waiting) / prices.plain;
    let mut expected = seats as f64;
    let margin = if seats > 1 {
        CROWD_COPY_MARGIN
    } else {
        ROUND_GATE_MARGIN
    };
    let mut best = (plain.max(beside) * (1.0 + margin), 0);
    let mut copies = vec![false; seats];
    for (index, (held, seat)) in tokens.iter().enumerate() {
        let copied = index + 1;
        if seats + copied > most_rows {
            break;
        }
        expected += held;
        if let Some(copies) = copies.get_mut(*seat) {
            *copies = true;
        }
        let calls = verify_round_calls_of(seats + copied, prices.pass_rows);
        let Some(seconds) = prices.verify_seconds(copied, calls) else {
            break;
        };
        if gap.is_some_and(|gap| seconds > gap) && copies.contains(&false) {
            continue;
        }
        let served = (expected + waiting) / seconds;
        if served > best.0 {
            best = (served, copied);
        }
    }
    for (_, seat) in tokens.iter().take(best.1) {
        if let Some(length) = lengths.get_mut(*seat) {
            *length += 1;
        }
    }
    lengths
}

/// **How many tokens a seat copies in a round that verifies drafts anyway**, or none where its drafter's draft is worth more:
/// a row costs `row` tokens of the round's own rate, so each source is worth the tokens it is expected to keep over what its
/// rows cost, and the copy takes the rows that are worth more than that. `drafts[j]` is how likely the first `j + 1` tokens of
/// the drafter's draft are all kept.
#[must_use]
pub fn copy_beside_drafts(holds: &[f64], drafts: &[f64], row: f64) -> usize {
    let copied = holds.iter().take_while(|held| **held > row).count();
    let worth = |held: &[f64], tokens: usize| -> f64 {
        held.iter().take(tokens).map(|held| held - row).sum()
    };
    if copied > 0 && worth(holds, copied) > worth(drafts, drafts.len()).max(0.0) {
        copied
    } else {
        0
    }
}

/// **The rows of a verify call where the model answers no wider** (ABI 84's default,
/// `SPECULATIVE_VERIFY_DEFAULT_ROWS`): what the AMD engines cut a verify pass's buffers for
/// (`VERIFY_PASS_ROWS`, `DENSE_VERIFY_ROWS`, both 64).
pub const SPECULATION_PASS_DEFAULT_ROWS: usize = 64;

/// **The widest verify call serving shapes** (ABI 84's ceiling, `SPECULATIVE_VERIFY_MOST_ROWS`):
/// taken only by a model whose device answers it in `verify_call_rows` (NVIDIA's dense Gemma 4).
pub const SPECULATION_PASS_MOST_ROWS: usize = 128;

/// **Mixed rounds: every ready decode row rides the round's prefill call** (TF-P02-128, ADR-0062
/// slice S2, option C1, no ABI change; moved here from the serving driver with [`BackendRules`], ADR-0069 step 6's
/// slice S6-1a, unchanged).
///
/// On a backend declared for it, a round boundary with prompts still to write and seats decoding
/// is a prefill slice whose **first** `prefill_rows` call carries the decode rows of every ready
/// seat as one-token deciding chunks (each its seat's next step, whose row the step then takes)
/// beside as many of the round's prompt chunks as fit one pass of the backend, and whose later
/// calls carry prompt chunks alone, as an ordinary slice's do, until the slice's time is spent
/// (TF-P02-128b). The decode seats advance in the prefill pass instead of in a round of their own;
/// the round that follows claims the rows and dispatches nothing.
///
/// **Valid only where a one-token chunk of `prefill_rows` answers bit for bit what the ordinary
/// decode step answers for that row, through the same head.** Nothing in the ABI says so; the
/// composition root declares it per backend and per model (`tenta`'s `backend::pass_rules`), off
/// for every backend until one proves the bits, and never under a plan that is not exact in every
/// part. Without a declaration, or when a round cannot mix, the round is today's: one prefill
/// slice, then the decode round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixedRounds {
    /// **The rows one pass of the backend holds**: the decode rows and the prompt tokens of the
    /// first call together must fit it, or the backend splits the call into passes of their own
    /// (the NVIDIA plugin falls back to one pass a chunk length, and the decode rows then cost a
    /// pass of their own: measured on the GB10, 220 ms against 132 ms). A round whose decode rows
    /// leave the head of the order no room in one pass does not mix (counted `declined_narrow`).
    pub pass_rows: usize,
    /// **How a round's call cuts a chunk**; `None` where a chunk is never cut and the pass's rows are the only bound. The
    /// call carries what the decode gap holds, [`Piece::least`] at the least, and fills its last tile ([`PieceCost::piece`]):
    /// a small model fills its pass, a large one keeps its decoders waiting for one pass of the least piece. A chunk past
    /// that rides as its first rows, a whole number of [`Piece::group`], and the seat's next chunk goes on to the pinned end the piece stopped short of, so
    /// every chunk end, handle and snapshot of the prompt stands where it stood. Such a round is its one call: the decode
    /// rows' next step waits no longer than a pass of the piece. Declared only where a chunk's rows answer the same bits
    /// however the chunk is cut at those groups (`plugin::hybrid_cut_card_tests` on NVIDIA's hybrid engine).
    pub piece: Option<Piece>,
}

impl MixedRounds {
    /// Rounds that carry whole chunks within passes of `pass_rows`.
    #[must_use]
    pub const fn whole(pass_rows: usize) -> Self {
        Self {
            pass_rows,
            piece: None,
        }
    }
}

/// **Where an attached drafter's drafts stop paying, by live seats** (2026-12-10, vLLM 0.34's batch-size schedule of
/// speculative tokens, `num_speculative_tokens_per_batch_size`, whose entry for a batch size is a draft length and zero
/// drafts nothing): a measured row of a backend, a drafter and a group of cards. Each point is `(seats, acceptance)`:
/// at `seats` live seats a draft pays only where the seats' measured per-token acceptance is at least `acceptance`,
/// and an acceptance past one is never met. Between and past the points the acceptance follows the straight line
/// through the two nearest (a draft of one token pays where `a > fixed + row × live`, the gate's own price, a line in
/// the live seats); a row of one point asks its acceptance at every load past it. The first point's seats are the
/// break-even: at that many live seats or fewer the row says nothing and the gate decides as it always did.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftBreakEven {
    /// The points, ascending in seats.
    pub points: &'static [(usize, f64)],
    /// **The most tokens a request drafts from so many live ones on**, ascending in them, empty where the gate chooses alone: where a
    /// round of short drafts is queued behind the one before it and one of longer drafts is not, the longer ones cost what the
    /// price of a row does not say.
    pub most_drafts: &'static [(usize, usize)],
}

impl DraftBreakEven {
    /// **The most tokens a request drafts beside `live` ones**, any number where the row states none.
    #[must_use]
    pub fn most_drafts_beside(&self, live: usize) -> usize {
        let from = self.most_drafts.iter().rev().find(|row| row.0 <= live);
        from.map_or(usize::MAX, |row| row.1)
    }

    /// **The acceptance a draft needs beside `live` seats**, `None` at or below the break-even (the first point's
    /// seats) and for a row of no point.
    #[must_use]
    pub fn acceptance_beside(&self, live: usize) -> Option<f64> {
        let (&(first, alone), _) = self.points.split_first()?;
        if live <= first {
            return None;
        }
        // the pair whose span holds `live`, else the last pair
        let Some(&[(from, low), (to, high)]) = self
            .points
            .windows(2)
            .find(|pair| pair.get(1).is_some_and(|point| live <= point.0))
            .or_else(|| self.points.windows(2).last())
        else {
            return Some(alone);
        };
        let span = to.saturating_sub(from).max(1) as f64;
        Some(low + (high - low) * (live as f64 - from as f64) / span)
    }
}

/// **The most drafts whose round has a price of its own** ([`BackendRules::draft_rounds`]).
pub const PRICED_DRAFTS: usize = 5;

/// **A backend's row of pass-composition facts for one served model and plan** (ADR-0069 step 6, the design note's
/// `BackendRules`, slice S6-1a, behaviour-neutral): what the host states per backend and no ABI word carries, built in
/// one place (`tenta`'s `backend::pass_rules`) and read by the serving driver (`ConcurrentServing::set_rules`) and the
/// executor (`ModelStepExecutor::set_pass_rules`).
///
/// **What it does not carry, and why** (evidence `evidence/TF-P02-104/adr0069-step6-s6-1a-backend-rules-20261122.md`):
/// the ABI's own bounds, the same on every backend (the most chunks a batched prefill call carries, ABI 30's 64; the
/// verify word's 64 rows a call), stay the ABI's constants; and what a backend answers over the ABI once a model is
/// sealed (its verify lanes and its widest verify pass in the effective plan, ABI 22; whether it chains greedy rounds,
/// group 41's predicate; the prompt chunk, the plan's `prompt-pass` role) stays read from that answer, since a constant
/// row beside it would be a second copy that can disagree.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BackendRules {
    /// **The rows of the engine's prompt pass** (a chunk's 256 on every backend but NVIDIA, whose plugin states its own
    /// rule, `plugin::packed_pass_rows`): what the mixed declaration's pass holds.
    pub pass_rows: usize,
    /// **The rows one batched prefill call may carry** (ABI 30 group 31, ADR-0058), or zero for one chunk's width (the
    /// narrower chunks of other seats ride beside it).
    pub prefill_call_rows: usize,
    /// **Mixed rounds, where the backend declares them for this model and plan** ([`MixedRounds`]); `None` keeps
    /// today's round exactly.
    pub mixed: Option<MixedRounds>,
    /// **Whether the backend's mixed pass extends an attached drafter's context** (the NVIDIA hybrid engine's
    /// `step_runs` follows its runs), so a round with a drafter may still mix; read only where [`Self::mixed`] is
    /// `Some`.
    pub mixed_feeds_drafter: bool,
    /// **The verify rows an attached drafter's run carries, by live requests** (entry `n - 1` for `n` live requests:
    /// AMD's DSpine and DFlash 2 tables, the Apple GPU's DSpine table), `None` where the card measured none.
    pub drafter_verify_rows: Option<[usize; DRAFTER_VERIFY_TABLE]>,
    /// **What each kind of pass costs on the card, as the backend states it** (the design note's §2, slice S6-1d;
    /// [`PassCostRow`]), `None` where the card states no part. Each part is read alone: where the row prices prompts
    /// ([`PassCostRow::prices_prompts`], no card today) [`prompt_fits`] reads it first and the observed cost stays
    /// computed beside it as the check (the coordinator's D4), else the hold prices the next prompt by what ran
    /// ([`ObservedCost`]), exactly as before; its [`PassCostRow::verify`] part is what a verify round of the attached
    /// drafter costs by width and context (the adaptive width, [`adaptive_verify_rows`]; AMD's pair and the Apple GPU,
    /// beside a DSpine drafter), the one figure (its twin, a `drafter_verify_cost` field
    /// of this row, is deleted).
    pub pass_cost: Option<PassCostRow>,
    /// **Whether one seat's consecutive prompt chunks may cross as one word** (ABI 72, group 48 `PromptChunkRun`):
    /// set by the composition root only where the plugin declares `prompt-chunk-run` and the model's seats rewind
    /// ([`plan_chunk_run`]).
    pub chunk_run: bool,
    /// **The rows a lone prompt's chunk run is** ([`plan_chunk_run`]): the engine's wide word where it runs a joined run
    /// in passes of it (the Apple GPU's Stream program, the word it took, 4,096 rows for Qwen4-35B-A3B), so a run is one
    /// whole pass, never cut short of it and never past it; clamped to [`CHUNK_RUN_MOST_TOKENS`]; zero elsewhere, where
    /// the hold alone sets the run.
    pub run_word: usize,
    /// **The longest a decode round waits behind prompt calls while decoders wait** (ADR-0062 amendment of
    /// 2026-12-05, [`decode_round_due`]): a slice pauses for a round before a call that would end past it, and goes on
    /// after the round with what is left of its hold. `None` runs every slice whole, as before.
    pub decode_gap: Option<Duration>,
    /// **The longest prompt whose passes are never cut, where the driver offers a prompt call's pass a cut budget while
    /// decoders wait** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its layers, [`cut_budget`],
    /// [`prompt_is_cut`]): [`CUT_PROMPT_PAST`], set by the composition root for a backend whose engines cut a pass at a
    /// layer's end; `None` elsewhere, where every pass runs whole, as before.
    pub prompt_cut: Option<usize>,
    /// **Which packed prompt calls the backend cuts at its layers' ends too** (ABI 82, ADR-0013 amendment of 2026-12-11
    /// on a packed call's cut; [`PackedCut`]): set by the composition root beside [`Self::prompt_cut`] for a backend whose
    /// engines cut a pass of several seats' chunks, so while decoders wait a packed call carries one chunk of every
    /// waiting seat the cut pass takes ([`pack_cut_prompts`]) with the cut budget ([`packed_rows_while_decoders_wait`]);
    /// `None` elsewhere, where such a call runs whole and is capped at what the budget writes.
    pub packed_cut: Option<PackedCut>,
    /// **Whether a packed call carries as many whole chunks of a prompt as fit, not one a prompt**, prompt after prompt in the
    /// order of [`prompt_size_class`]. The chunks of one prompt cross as one longer entry, so the backend's pass must take an
    /// entry of several pinned chunks and answer their bits. With one chunk a prompt, 15 waiting prompts of 5K advanced
    /// together on four RTX 3090s and every client read its first word at the very end (2026-12-28). `None` packs one chunk a
    /// prompt, the fewest tokens left first.
    pub packed_runs: Option<PackedRuns>,
    /// **How long a segment of a lone prompt's run is while nobody decodes** (ABI 93, ADR-0013 amendment of 2026-12-25 on a
    /// run held between its layers), on a backend that stops a run and lets other seats' words run between two of its
    /// segments: a prompt that arrives behind the run waits for one segment, and goes ahead of the next. `None` elsewhere,
    /// where a run is written whole.
    pub run_segment: Option<Duration>,
    /// **What a packed call that is cut gets of a round at the least**, in percent ([`GapShare`]): [`CUT_SHARE_PERCENT`],
    /// and what the owner chose for a target.
    pub cut_share_percent: u32,
    /// **Whether calls that are cut go on in a gap whose share lasts, though the slice's hold is spent** (ADR-0013 amendment of
    /// 2026-12-24). It fills the gap, so a prompt ends sooner and fewer rounds fit beside it. A measured value of the backend;
    /// `false` ends the slice with its hold.
    pub share_outlasts_hold: bool,
    /// **Whether the prompts of a gap leave the next decode round the time that its new rows cost** ([`RowPrices::growth`]).
    /// A client waits from text to text and the gap runs from offer to offer, so a round that grows ends past the gap.
    pub leaves_room_for_rows: bool,
    /// **Where the attached drafter's drafts stop paying** ([`DraftBreakEven`]): past its break-even a seat that has
    /// not drafted starts undrafted and drafts once the measured acceptance pays at the live seats. `None` where no row
    /// is measured: the gate decides as before.
    pub draft_break_even: Option<DraftBreakEven>,
    /// **The plain rounds over several seats the coordinated probe waits before any verify round beside other requests
    /// was measured**, where a row is measured: the gate has no price until a probe measures one, so the first probe
    /// comes after this many plain rounds instead of the ordinary wait (the executor's `ROUND_PROBE_PLAIN_ROUNDS`). A
    /// probe that verified nothing backs off as every probe does. `None` where no row is measured: the probe waits as
    /// before.
    pub first_probe_after: Option<usize>,
    /// **The most rows a verify of one seat holds**, its last token's and its drafts', where the engine keeps them apart from
    /// a state it cannot take back and has room for fewer than the ABI's thirty-two: no request drafts more, whoever proposes.
    /// `None` elsewhere.
    pub verify_run_rows: Option<usize>,
    /// **The rows one pass of a verify holds**, where a verify call of more runs a second pass: a round is priced by its passes.
    /// One GB10 checks 40 rows of NemoChonk Nano in two passes of 32 and takes 152 ms where a line through its rounds of one
    /// said 121 (2026-12-27). Zero where a call is one pass.
    pub verify_pass_rows: usize,
    /// **Up to how many requests a round has whose drafts end at the decode gap** ([`RoundPrices::rows_within`]), read where
    /// [`Self::draft_pass_a_token`] is set. A measured row of the backend: one GB10 won with 8 requests and lost with 12 and
    /// more, for a cause not found. Zero ends no draft there.
    pub drafts_end_at_gap: usize,
    /// **Whether the first tokens of prompts just written go out before the round beside them is gathered**, and the seats that
    /// read check their drafts in that round where a check still ends within the gap. A measured row of the backend; `false`
    /// claims those tokens inside the round and steps every seat plain until the first text is out.
    pub first_texts_lead: bool,
    /// **Whether two rounds in a row that were over when they were asked for are a late driver, not rounds that cost less**, where
    /// about a round's time lies between their ends and no prompt's call ran there. A measured row of the backend; `false`
    /// takes any two such rounds for a price that fell.
    pub late_rounds_keep_price: bool,
    /// **Whether the backend gives a live seat's verify records to a request that waits for room** (ABI 92's
    /// `hold_drafting`). `false` for one that answers every such word with zero: it is never asked. The word's zero alone does
    /// not say so, since a backend that gives answers it too for a seat whose verify waits for its commit.
    pub drafts_give_room: bool,
    /// **Whether each token of a draft costs the attached drafter a pass of its own**, as a prediction head's does, which reads
    /// the token before it: a request then asks it for the tokens its round verifies and no more. `false` for a drafter that
    /// proposes a block in one pass: that is asked for every request's share, so a pass that drafts for others drafts what they
    /// ask too.
    pub draft_pass_a_token: bool,
    /// **Whether the attached drafter ends a draft by itself where it is unsure** (`tenta_pool_runtime::head_chance`), before its
    /// first token too: an answer with no token is then its word on that position, so the round steps plain there, and prompt
    /// lookup does not draft in its place. `false` elsewhere: a drafter that answers nothing holds no context of the seat.
    pub drafter_ends_drafts: bool,
    /// **What the verify of a drafted token costs beside other seats, as a multiple of the drafter's pass for it**, read
    /// where [`Self::draft_pass_a_token`] is set. Rounds whose drafts are all as long do not show what a row more would
    /// cost, and priced by the drafter's pass alone the longest draft always looks best. A lone seat's rows are not
    /// charged. Zero where no row is measured.
    pub draft_verify_share: f64,
    /// **What a lone seat's verify round takes with one draft, with two, up to [`PRICED_DRAFTS`]**, the drafter's passes and
    /// the host's part in it, read where [`Self::draft_pass_a_token`] is set. In ms on the machine that the row was measured
    /// on. The server's own rounds go on from the ratios and set the level, the first of them at half again the row's at most.
    /// `None` where no row is measured: every draft then has one mean price.
    pub draft_rounds: Option<[f64; PRICED_DRAFTS]>,
    /// **Whether a lone request held plain probes again late** (`tenta_serving`'s `lone_gate::LONE_LATE_WAITS`,
    /// 2026-12-15): set only where the backend's drafter keeps a held seat's rows behind its context past its idle
    /// passes and catches them up before a draft (AMD's mixed engine for a routed-stream model,
    /// `tenta_pool_runtime::draft_contexts::ParkedLane`). `false` elsewhere: a drafter that lets a held seat's context go
    /// at its idle passes answers a late probe empty, and the probe asked again at every position spends nothing.
    pub late_probes: bool,
    /// **Whether a request without an attached drafter drafts by prompt lookup**, on a backend that verifies: everywhere but
    /// where the served rates say that it loses.
    pub drafts_by_lookup: bool,
    /// **Whether a sampled request's draft is drawn and judged by rejection sampling** (ABI 46) where the backend offers it:
    /// only where a draft drawn from the drafter's scores is kept more often than the walk by equality keeps its first
    /// choice. `false` keeps that walk.
    pub draws_drafts: bool,
    /// **How a lone prompt's short last chunk is balanced against the chunk before it** ([`TailBalance`],
    /// [`balanced_tail_cut`]; ADR-0055 amendment of 2026-12-15): set by the composition root only for an engine whose
    /// prompt pass below [`TailBalance::floor_rows`] rows was measured bound by the weights' read and whose rows were held
    /// to the same bits under any cut on [`TailBalance::grid`] by a permanent card test; `None` elsewhere, where a prompt
    /// is cut on the pinned grid alone, as before.
    pub tail_balance: Option<TailBalance>,
}

/// **An engine's row for balancing a prompt's tail** (ADR-0055 amendment of 2026-12-15): a prompt pass of fewer than
/// `floor_rows` rows costs about what one of `floor_rows` does (it reads every weight once, and its rows are too few
/// to hide it), so a prompt whose last chunk is that short runs its last two chunks as two passes of about half their
/// rows each, cut on `grid` ([`balanced_tail_cut`]). Same number of passes, none past the chunk, none under the floor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailBalance {
    /// The rows under which a prompt pass costs what a pass of this many does.
    pub floor_rows: usize,
    /// The positions the cut is a multiple of: the grid on which the engine's rows answer the same bits however a
    /// prompt is cut, and on which a recurrent seat is snapshotted inside a pass.
    pub grid: usize,
}

/// **Where a prompt of `total` tokens cut in chunks of `chunk` is cut once more under `rule`**, or `None`: where its
/// last chunk is short (`0 < total % chunk < floor_rows`, and the prompt is longer than one chunk), the last two chunks
/// `[total - total % chunk - chunk, total)` are cut at their middle rounded down to the grid, kept only where both halves
/// hold at least `floor_rows` rows and the second no more than one chunk. A function of the prompt's length and the row
/// alone, so every run of one prompt cuts it alike. The grid point between the two chunks stops being a cut; the cut
/// lies on the grid and off the chunk grid.
#[must_use]
pub fn balanced_tail_cut(total: usize, chunk: usize, rule: TailBalance) -> Option<usize> {
    let TailBalance { floor_rows, grid } = rule;
    if chunk == 0 || grid == 0 || !chunk.is_multiple_of(grid) || total <= chunk {
        return None;
    }
    let short = total % chunk;
    if short == 0 || short >= floor_rows {
        return None;
    }
    let from = total - short - chunk;
    let cut = from + (chunk + short) / 2 / grid * grid;
    (cut > from && cut - from >= floor_rows && total - cut >= floor_rows && total - cut <= chunk)
        .then_some(cut)
}

/// **The most chunks one prompt chunk run carries** (ABI 72; group 31's chunk bound).
pub const CHUNK_RUN_MOST_CHUNKS: usize = 64;

/// **The most tokens one prompt chunk run carries** (ABI 72; group 31's token bound).
pub const CHUNK_RUN_MOST_TOKENS: usize = 1 << 17;

/// **The most tokens a run carries before anything prices it** (ABI 72, the review of eda176125): no stated cost row
/// and no chunk observed yet. The measured case, a 2K prompt (four Gemma 4 chunks of 512 on the Apple GPU); past it the
/// slice's observed cost against its hold sets the run, so a request that arrives during a run waits about one hold.
pub const CHUNK_RUN_UNPRICED_TOKENS: usize = 2_048;

/// **How many of a seat's next prompt chunks one word carries** (ABI 72, group 48; the ADR-0013 amendment of 2026-12-04
/// on the prompt chunk run, its section 4). One, the ordinary word, unless every one of these holds:
/// - the backend's rules allow a run ([`BackendRules::chunk_run`]);
/// - the packed call carries the head's chunk alone (`alone`: no other prompt's chunk rides it, and the round does not
///   mix);
/// - nothing else is live beside the prompt (`beside` false: no other seat is seated and no request is queued), so no
///   decode step waits behind the run and the decode gap never grows;
/// - the prompt has two chunks or more left.
///
/// Then the run is the longest prefix of the chunks left, at most [`CHUNK_RUN_MOST_CHUNKS`] and
/// [`CHUNK_RUN_MOST_TOKENS`], whose cost [`prompt_fits`] admits in `hold_left`. Where nothing prices it (no stated row
/// that prices prompts, no chunk observed), it is at most [`CHUNK_RUN_UNPRICED_TOKENS`]. **Where the engine runs a joined
/// run in passes of a wide word** ([`BackendRules::run_word`], clamped to [`CHUNK_RUN_MOST_TOKENS`]), the run is the
/// word, whatever the hold and the unpriced cap say, and never more: a run cut short of the word would run its rows as a
/// narrower pass, each routed expert's tile half filled (the Apple GPU's Stream program on Qwen4-35B-A3B: an 8K prompt in
/// runs of 2,048 against runs of 4,096; series 1 of 2026-12-14), and a run past it would hold an arrival behind a
/// second pass. A request or a decoder arriving meanwhile waits for that one wide pass at most (about 0.69 s at 8K on the
/// M5 Max, more deeper in a long prompt): a run is planned only with nothing beside it, so it is offered no cut by layers
/// (ABI 80), whose budget exists only while decoders wait. **Where what the prompt has left
/// past that run is one chunk, the run takes it too** (the coordinator's rule of 2026-12-04, from the Mac's 2,049-token
/// prompt: its last token crossed as a word of one row, 6.4 ms of a 77 ms first token), within the word's own bounds
/// (a worded engine's: the run with its rider stays one wide word);
/// it is one chunk more at most, so a request arriving meanwhile still waits about one hold. What a chunk computes never
/// changes: each is its prompt's own pinned chunk.
#[must_use]
pub fn plan_chunk_run(
    rules: &BackendRules,
    left: PromptLeft,
    (alone, beside): (bool, bool),
    stated: Option<&PassCostRow>,
    observed: &ObservedCost,
    hold_left: Duration,
) -> usize {
    if !rules.chunk_run || !alone || beside || left.chunks < 2 {
        return 1;
    }
    let start = left.end.saturating_sub(left.tokens as u64);
    let priced = observed.observed_any() || stated.is_some_and(|row| row.prices_prompts());
    // the engine's wide word, within the ABI's run bound: a run of a worded engine is one wide pass at most
    let word = rules.run_word.min(CHUNK_RUN_MOST_TOKENS);
    let most_tokens = if word > 0 {
        word
    } else if priced {
        CHUNK_RUN_MOST_TOKENS
    } else {
        CHUNK_RUN_UNPRICED_TOKENS
    };
    let mut taken = 1_usize;
    let mut taken_tokens = 0_usize;
    let mut tokens = 0_usize;
    for (index, (width, end)) in left.chunks().enumerate().take(CHUNK_RUN_MOST_CHUNKS) {
        tokens = tokens.saturating_add(width);
        if tokens > most_tokens {
            break;
        }
        debug_assert_eq!(end, start.saturating_add(tokens as u64));
        let prefix = PromptLeft {
            chunks: index + 1,
            tokens,
            grid: left.grid,
            end,
        };
        if index > 0 && word == 0 && !prompt_fits(stated, observed, prefix, hold_left) {
            break;
        }
        taken = index + 1;
        taken_tokens = tokens;
    }
    // a run that stops for others leaves no lone chunk behind, which would go as a pass that nothing stops: two do
    if rules.run_segment.is_some() && left.chunks == taken + 1 && taken > 2 {
        return taken - 1;
    }
    // the one chunk the run would leave behind rides it, within the word's bounds (a worded engine's one wide pass)
    if left.chunks == taken + 1
        && taken < CHUNK_RUN_MOST_CHUNKS
        && left.tokens
            <= if word > 0 {
                word
            } else {
                CHUNK_RUN_MOST_TOKENS
            }
        && left.tokens > taken_tokens
    {
        taken += 1;
    }
    taken
}

/// **Whether a lone prompt's slice ends after a chunk run instead of running one chunk alone** (ABI 72, the NVIDIA 3090
/// session's measure of 2026-12-12): after a run, with nothing live beside the prompt (`beside` false), where what is left
/// of the hold (`hold_left`) would plan no run of two chunks ([`plan_chunk_run`] answers one) and the prompt still has two
/// chunks or more, the next call would be one chunk crossing as a word of its own: a pass of one chunk where the run's
/// next pass would carry it beside the chunks after it (Qwen4-35B-A3B on NVIDIA's `Stream` engine: 110 ms alone against
/// 56 ms inside a 2,048-row pass, sixteen of them in a 32K prompt). The slice ends instead, and the next slice's run
/// starts with that chunk. Only the word boundaries move, never what a chunk computes; a slice that ends early holds
/// nobody longer, and where a decoder waits or a request is queued no run is planned, so the hold is today's.
#[must_use]
pub fn run_ends_the_slice(
    rules: &BackendRules,
    left: PromptLeft,
    beside: bool,
    stated: Option<&PassCostRow>,
    observed: &ObservedCost,
    hold_left: Duration,
) -> bool {
    rules.chunk_run
        && !beside
        && left.chunks >= 2
        && plan_chunk_run(rules, left, (true, false), stated, observed, hold_left) < 2
}

/// The entries of a drafter's verify width table: one a live request, one to eight
/// ([`tenta_execution_artifact::DSPINE_VERIFY_SEATS`]).
pub const DRAFTER_VERIFY_TABLE: usize = tenta_execution_artifact::DSPINE_VERIFY_SEATS;

impl BackendRules {
    /// **No batched prefill, no mixed rounds, no drafter table**: the row of a backend that states nothing, and of a
    /// test composition over a scripted executor.
    pub const UNBATCHED: Self = Self {
        pass_rows: PROMPT_PASS_ROWS,
        prefill_call_rows: 0,
        mixed: None,
        mixed_feeds_drafter: false,
        drafter_verify_rows: None,
        pass_cost: None,
        chunk_run: false,
        run_word: 0,
        decode_gap: None,
        prompt_cut: None,
        packed_cut: None,
        packed_runs: None,
        run_segment: None,
        cut_share_percent: CUT_SHARE_PERCENT,
        share_outlasts_hold: true,
        leaves_room_for_rows: false,
        draft_break_even: None,
        first_probe_after: None,
        verify_run_rows: None,
        draft_pass_a_token: false,
        verify_pass_rows: 0,
        drafts_end_at_gap: 0,
        first_texts_lead: false,
        late_rounds_keep_price: false,
        drafts_give_room: false,
        draft_verify_share: 0.0,
        draft_rounds: None,
        drafter_ends_drafts: false,
        late_probes: false,
        drafts_by_lookup: true,
        draws_drafts: true,
        tail_balance: None,
    };
}

/// **The rows of a prompt pass where the backend states no rule of its own**: one exact chunk's 256.
pub const PROMPT_PASS_ROWS: usize = 256;

/// **One seat whose next token one plain step decides** (the design note's `StepReady`, S6-1b): its seat, the token
/// the step reads and the position it writes, and whether its request drafts this round (a round in which any seat
/// drafts keeps the verify road, so it does not mix).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepReady<S> {
    pub seat: S,
    pub token: u32,
    pub position: u64,
    pub drafts: bool,
}

/// **One seat still writing its prompt, in the host's order** (S6-1b): its next chunk, `None` where the seat's flow
/// cannot name one (such a seat is never in a call; the host's lone road answers for it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptReady<S> {
    pub seat: S,
    pub chunk: Option<ChunkReady>,
}

/// **The work that is ready at a round boundary, as the host hands it** (the design note's `Ready`, S6-1b): the
/// step-ready seats and the prompt-ready seats, each in the host's own order (the fairness order of
/// `prefill_order` and its starvation guard stay the host's), and the seats the host holds out (a chunk the card's
/// room holds, road B), which are never in a word wherever they stand in the lists.
#[derive(Clone, Copy, Debug)]
pub struct Ready<'a, S> {
    pub steps: &'a [StepReady<S>],
    pub prompts: &'a [PromptReady<S>],
    pub held: &'a [S],
}

impl<S: Copy + PartialEq> Ready<'_, S> {
    fn holds(&self, seat: S) -> bool {
        self.held.contains(&seat)
    }

    /// The prompts' chunks as the packers read them: a held seat's is `None`, as a seat with no chunk to name is.
    fn chunks(&self) -> impl Iterator<Item = Option<ChunkReady>> + '_ {
        self.prompts
            .iter()
            .map(|prompt| prompt.chunk.filter(|_| !self.holds(prompt.seat)))
    }

    /// The step-ready seats not held out, in the host's order.
    pub fn stepping(&self) -> impl Iterator<Item = &StepReady<S>> + '_ {
        self.steps.iter().filter(|step| !self.holds(step.seat))
    }

    fn chunks_at(&self, taken: impl IntoIterator<Item = (usize, usize)>) -> Vec<Chunk<S>> {
        taken
            .into_iter()
            .filter_map(|(at, rows)| {
                self.prompts.get(at).map(|prompt| Chunk {
                    seat: prompt.seat,
                    at,
                    rows,
                })
            })
            .collect()
    }

    /// The chunks at `taken`, whole.
    fn whole_chunks_at(&self, taken: &[usize]) -> Vec<Chunk<S>> {
        let rows = |at: usize| self.prompts.get(at).and_then(|prompt| prompt.chunk);
        self.chunks_at(
            taken
                .iter()
                .filter_map(|&at| rows(at).map(|chunk| (at, chunk.tokens))),
        )
    }
}

/// **One prompt chunk a word carries**: its seat and its place in [`Ready::prompts`]. The chunk is the seat's own next
/// pinned chunk, which the host takes from the seat's flow: whole, or its first `rows` where a mixed round carries prompt
/// rows a piece at a time ([`MixedRounds::piece`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Chunk<S> {
    pub seat: S,
    pub at: usize,
    pub rows: usize,
}

/// **One decode row a mixed word carries** (ABI 65): the step's seat, token and position, and the mark the call
/// crosses with. `decode_row` is set by the planner, never by the executor's convention: a one-token deciding chunk
/// unmarked is its prompt's last token (a recurrent layer computes it by the prompt's group form), a marked one is a
/// decode step's row. Every step a [`Word::Mixed`] carries is such a row, so every one is marked.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RidingRow<S> {
    pub seat: S,
    pub token: u32,
    pub position: u64,
    pub decode_row: bool,
}

/// **One device word the planner composes** (the design note's `Word`, the parts S6-1b and S6-1c compose): the segment
/// word comes with its slice.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Word<S> {
    /// A batched step (`step_rows`/`step_greedy`/`step_sampled`, the host choosing the form): these seats, one row each.
    Steps { seats: Vec<S> },
    /// A batched prefill call (`prefill_rows`/`prefill_greedy`): these chunks packed into one pass (rows 6 and 7).
    Prompts { chunks: Vec<Chunk<S>> },
    /// A mixed round's first call (row 8): these chunks, then every step riding as a marked one-token deciding chunk.
    Mixed {
        chunks: Vec<Chunk<S>>,
        steps: Vec<RidingRow<S>>,
    },
    /// A verify round (`verify_rows`/`verify_greedy`/`verify_sampled`/`verify_speculative`, the host choosing the form,
    /// rows 12 and 14): its runs in order, cut into calls, each call one word.
    Verify { calls: Vec<Vec<VerifyCallRun<S>>> },
}

/// **Which prompt call the host asks for**: a packed prefill call, or a mixed round's first call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Road {
    Packed,
    Mixed,
}

/// **Why a mixed round does not mix** (the driver's `MixedRoundCounts` count each): a seat drafts (the verify road
/// keeps the round), the decode rows leave the call no chunk under the ABI's bound, the head of the order does not
/// fit the pass beside the decode rows, or the decode gap holds less than the least piece ([`Piece::floor`], said by the
/// driver that keeps the prices).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Declined {
    Drafts,
    Rows,
    Narrow,
    Gap,
}

/// **One prompt call's word** (S6-1b: the packed and the mixed roads' composition, the serving driver's `packed_call`
/// and `mixed_call` unchanged), over `ready` in the host's order, under `rules` and the ABI's bound `most_chunks` (ABI
/// 30's 64 chunks a call, which no backend's row states).
///
/// - [`Road::Packed`]: [`pack_prompts`] over the prompts at the row's `prefill_call_rows`; `Ok(None)` where no chunk is
///   taken.
/// - [`Road::Mixed`]: only where the row declares mixed rounds and a step is ready; every ready step rides, each marked
///   a decode row, beside [`pack_mixed`]'s chunks in the pass's rows the steps leave. `Ok(None)` where the row declares
///   none, no step is ready or no chunk can be named; [`Declined`] where the round does not mix for a counted reason.
///
/// A held seat is in no word. Every chunk is its seat's next pinned chunk, whole but for a mixed round's piece, which stops
/// short of the pinned end and leaves it where it was, so a call never cuts a prompt off its grid; a later chunk rides
/// only on the head's grid.
///
/// # Errors
///
/// [`Declined`], on the mixed road only.
pub fn plan_prompt_call<S: Copy + PartialEq>(
    ready: &Ready<'_, S>,
    rules: &BackendRules,
    road: Road,
    most_chunks: usize,
) -> Result<Option<Word<S>>, Declined> {
    match road {
        Road::Packed => {
            let taken = match rules.packed_cut {
                Some(cut) => {
                    pack_cut_prompts(ready.chunks(), rules.prefill_call_rows, most_chunks, cut)
                }
                None => pack_prompts(ready.chunks(), rules.prefill_call_rows, most_chunks),
            };
            Ok((!taken.is_empty()).then(|| Word::Prompts {
                chunks: ready.whole_chunks_at(&taken),
            }))
        }
        Road::Mixed => {
            let Some(mixed) = rules.mixed else {
                return Ok(None);
            };
            let steps: Vec<RidingRow<S>> = ready
                .stepping()
                .map(|step| RidingRow {
                    seat: step.seat,
                    token: step.token,
                    position: step.position,
                    // every riding step is one token, deciding, its seat's next decode step
                    decode_row: true,
                })
                .collect();
            if steps.is_empty() {
                return Ok(None);
            }
            if ready.stepping().any(|step| step.drafts) {
                return Err(Declined::Drafts);
            }
            let most = most_chunks.saturating_sub(steps.len());
            if most == 0 {
                return Err(Declined::Rows);
            }
            let room = mixed.pass_rows.saturating_sub(steps.len());
            match pack_mixed(
                ready.chunks(),
                room,
                mixed.piece.map(|piece| Piece {
                    least: piece.beside(steps.len()),
                    ..piece
                }),
                most.min(most_chunks),
            ) {
                None => Ok(None),
                Some(taken) if taken.is_empty() => Err(Declined::Narrow),
                Some(taken) => Ok(Some(Word::Mixed {
                    chunks: ready.chunks_at(taken),
                    steps,
                })),
            }
        }
    }
}

/// **A batched step's refused offer the next one is held against** (row 9's backoff): when it may be sent again and
/// the seats it carried.
#[derive(Clone, Copy, Debug)]
pub struct RefusedOffer<'a, S> {
    pub retry_at: Instant,
    pub seats: &'a [S],
}

/// **The decode round's batch** (row 9, S6-1b, the serving driver's `offer_batched_decode` unchanged, as far as it is a
/// pure rule): the step-ready seats not held out, in the host's order, as one [`Word::Steps`]; `None` where fewer than
/// [`BATCH_LEAST_ROWS`] step (each seat steps through its own word) or a refused offer still stands against this one
/// ([`offer_stands`] at `now`). The verify road, the gather and the device's answer stay the host's.
#[must_use]
pub fn plan_steps<S: Copy + PartialEq>(
    ready: &Ready<'_, S>,
    refused: Option<RefusedOffer<'_, S>>,
    now: Instant,
) -> Option<Word<S>> {
    let seats: Vec<S> = ready.stepping().map(|step| step.seat).collect();
    if seats.len() < BATCH_LEAST_ROWS {
        return None;
    }
    if refused.is_some_and(|offer| offer_stands(now, offer.retry_at, offer.seats, &seats)) {
        return None;
    }
    Some(Word::Steps { seats })
}

/// **Whether a step that writes `position` begins no block** of a table whose blocks hold `block` positions: its seat
/// already holds the block it writes in. No answer where the block is not known (zero).
#[must_use]
pub const fn step_begins_no_block(position: u64, block: u64) -> bool {
    block != 0 && !position.is_multiple_of(block)
}

/// **One seat of a round whose request may draft, as the verify road reads it** (S6-1c, the design note's
/// `DraftReady`): its seat; whether its request speculates at all (a constrained answer does not, and holds no lane);
/// its expected per-token acceptance (the executor's blend of its own decayed counts and the pooled ones); how many
/// verifies its own counts weigh, decayed; and how often it proposes a draft when allowed one (its yield, one where
/// none was measured). The statistics are the executor's; the planner only reads them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftReady<S> {
    pub seat: S,
    pub speculates: bool,
    pub rate: f64,
    pub trials: f64,
    pub proposes: f64,
}

/// **The seats of a round that hold a verify lane** (row 12, S6-1c, the executor's `gate_round` unchanged): where the
/// backend answered `lanes` and more than `lanes` of the round's speculating seats compete, the [`lane_holders`] among
/// them by `rate` and `trials`; `None` (every seat may draft) where it answered none, zero, or the seats do not
/// outnumber it. A seat whose request does not speculate never competes.
#[must_use]
pub fn plan_verify_lanes<S: Copy>(ready: &[DraftReady<S>], lanes: Option<usize>) -> Option<Vec<S>> {
    let lanes = lanes.filter(|lanes| *lanes > 0)?;
    let competing: Vec<&DraftReady<S>> = ready.iter().filter(|seat| seat.speculates).collect();
    let seats: Vec<S> = competing.iter().map(|seat| seat.seat).collect();
    let rates: Vec<f64> = competing.iter().map(|seat| seat.rate).collect();
    let trials: Vec<f64> = competing.iter().map(|seat| seat.trials).collect();
    lane_holders(&seats, &rates, &trials, lanes)
}

/// **What the round gate prices each seat by** (row 11's inputs, S6-1c, the executor's `round_gate` unchanged): its
/// expected acceptance where it holds a lane this round (every seat holds one where `holders` is `None`), zero where it
/// holds none (it drafts nothing in the round), and its yield. The two slices [`round_draft_choice`] reads, in the
/// round's order.
#[must_use]
pub fn verify_gate_inputs<S: Copy + PartialEq>(
    ready: &[DraftReady<S>],
    holders: Option<&[S]>,
) -> (Vec<f64>, Vec<f64>) {
    let rates = ready
        .iter()
        .map(|seat| {
            if holders.is_none_or(|holders| holders.contains(&seat.seat)) {
                seat.rate
            } else {
                0.0
            }
        })
        .collect();
    let yields = ready.iter().map(|seat| seat.proposes).collect();
    (rates, yields)
}

/// **An attached drafter's verify width table and its cost on the card** ([`BackendRules::drafter_verify_rows`] and
/// the verify part of [`BackendRules::pass_cost`] as the executor answers them while a drafter is attached; empty and
/// `None` otherwise).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VerifyTable<'a> {
    pub rows: &'a [usize],
    pub cost: Option<PassCost>,
}

impl VerifyTable<'_> {
    /// **The verify rows the table gives a run beside `live` requests** (entry `live - 1`, a lone request's entry for
    /// none), or `None` past the table, with none, or for an entry under two rows.
    #[must_use]
    pub fn rows_beside(&self, live: usize) -> Option<usize> {
        self.rows
            .get(live.max(1) - 1)
            .copied()
            .filter(|rows| *rows >= 2)
    }
}

/// **The verify rows one drafting request's run carries** (row 13, S6-1c, the executor's `request_draft_length` without
/// its sweep instrument, unchanged): where the card states a cost, the prefix [`adaptive_verify_rows`] prices best for
/// the request's own per-token `acceptance` at its whole `context` (prompt and generation), at most the table's entry
/// beside `live` requests; else the table's entry; `None` where the table gives none. The request proposes one token
/// fewer than its rows (the first row is its next token).
#[must_use]
pub fn verify_width(
    table: &VerifyTable<'_>,
    live: usize,
    context: u64,
    acceptance: f64,
) -> Option<usize> {
    let most = table.rows_beside(live)?;
    Some(match table.cost {
        Some(cost) => adaptive_verify_rows(most, acceptance, context, cost),
        None => most,
    })
}

/// **One run whose draft is in hand** (S6-1c): its seat and its rows (its next token and its drafted tokens), in the
/// round's run order. The drafts themselves stay the executor's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftedRun<S> {
    pub seat: S,
    pub rows: usize,
}

/// **One run a verify call carries**: its seat, its place in the round's runs, and its rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyCallRun<S> {
    pub seat: S,
    pub at: usize,
    pub rows: usize,
}

/// **The bounds a verify round is composed under**: the verify word's rows a call (`most_rows`, ABI 20's 64, or a
/// narrower pass a composition shapes), the calls one round may make, the runs one commit call carries (ABI 20's
/// `SPECULATIVE_VERIFY_DEFAULT_ROWS`), and the verify lanes the backend answered (`None` limits nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VerifyBounds {
    pub most_rows: usize,
    pub most_calls: usize,
    pub most_runs: usize,
    pub lanes: Option<usize>,
}

/// **Why a verify round is not composed**: it needs more calls than a round makes or more runs than a commit carries
/// (`rows` the round's rows, `calls` the calls it would need: the round is offered nothing and each step verifies
/// alone), or it holds more runs of more than one token than the backend has `lanes` (handed back before any seat
/// moved, to be offered again with fewer runs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VerifyDeclined {
    Wide { rows: usize, calls: usize },
    Lanes { lanes: usize },
}

/// **A verify round's word** (rows 12 and 14, S6-1c, the adapter executor's `prepare_verify_batch` composition
/// unchanged): the runs in their order cut into calls of at most `most_rows` rows ([`verify_calls`], a run never across
/// two calls), as one [`Word::Verify`].
///
/// # Errors
///
/// [`VerifyDeclined::Wide`] first, where the cut needs more than `most_calls` calls or the round has more than
/// `most_runs` runs; then [`VerifyDeclined::Lanes`], where more of its runs hold more than one token
/// ([`multi_token_runs`]) than the backend's lanes.
pub fn plan_verify<S: Copy>(
    runs: &[DraftedRun<S>],
    bounds: VerifyBounds,
) -> Result<Word<S>, VerifyDeclined> {
    let cut = verify_calls(runs.iter().map(|run| run.rows), bounds.most_rows);
    if cut.len() > bounds.most_calls || runs.len() > bounds.most_runs {
        return Err(VerifyDeclined::Wide {
            rows: runs.iter().map(|run| run.rows).sum(),
            calls: cut.len(),
        });
    }
    if let Some(lanes) = bounds.lanes
        && multi_token_runs(runs.iter().map(|run| run.rows)) > lanes
    {
        return Err(VerifyDeclined::Lanes { lanes });
    }
    let calls = cut
        .into_iter()
        .map(|call| {
            call.filter_map(|at| {
                runs.get(at).map(|run| VerifyCallRun {
                    seat: run.seat,
                    at,
                    rows: run.rows,
                })
            })
            .collect()
        })
        .collect();
    Ok(Word::Verify { calls })
}

#[cfg(test)]
mod copy_tests {
    use super::{RoundPrices, copy_beside_drafts, copy_round_unmeasured, round_copy_lengths};

    /// The prices of a round of copies over `seats` seats before one was measured, a plain step of 10 ms.
    fn copy_prices(seats: usize) -> RoundPrices {
        RoundPrices {
            plain: 0.01,
            verify: vec![copy_round_unmeasured(0.01, seats, 0.0)],
            pass_rows: 0,
        }
    }

    /// **The rows left are those of the pass the last row lies in**, of the passes behind it, and never past the round's most.
    #[test]
    fn a_round_has_the_rows_of_its_last_pass_left() {
        use super::room_in_passes;
        assert_eq!(room_in_passes(20, 64, 32, 0), 12);
        assert_eq!(room_in_passes(32, 64, 32, 0), 0);
        assert_eq!(room_in_passes(33, 128, 32, 0), 31);
        assert_eq!(room_in_passes(32, 128, 32, 1), 32);
        assert_eq!(room_in_passes(60, 64, 32, 4), 4);
        assert_eq!(room_in_passes(70, 64, 32, 1), 0);
        assert_eq!(room_in_passes(20, 64, 0, 0), 44);
    }

    /// **A lone seat copies a likely run whole, stops where its tokens no longer pay, and copies nothing on a poor chance.**
    /// A drafter that serves the seat faster than the copy keeps the round.
    ///
    /// **Mutations caught.** The plain step left out of the bar; `beside` left out; the longest copy taken whatever it holds.
    #[test]
    fn a_lone_seat_copies_while_it_pays() {
        let prices = copy_prices(1);
        let copy =
            |holds: Vec<f64>, beside| round_copy_lengths(&[holds], 64, &prices, 0, beside, None);
        assert_eq!(copy(vec![0.9; 8], 0.0), [8]);
        assert_eq!(copy(vec![0.9, 0.9, 0.9, 0.01, 0.01], 0.0), [3]);
        assert_eq!(copy(vec![0.2, 0.05], 0.0), [0]);
        assert_eq!(copy(Vec::new(), 0.0), [0]);
        // eight copied tokens serve (1 + 7.2) / 15.5 ms = 529 a second
        assert_eq!(copy(vec![0.9; 8], 400.0), [8]);
        assert_eq!(copy(vec![0.9; 8], 520.0), [0]);
    }

    /// **Beside other seats a copy pays for the round of them all**: one seat's two tokens do not carry the seven that step
    /// plain, one seat's long copy and four seats' short ones do, and no round passes its rows.
    ///
    /// Four seats' single tokens would serve a tenth more on the guess, which is too little to act on.
    ///
    /// **Mutations caught.** The round's fixed part charged to the copying seat's own step alone; the margin of a lone seat.
    #[test]
    fn a_copy_beside_others_pays_for_their_round() {
        let prices = copy_prices(8);
        let round = |held: &[usize], rows| {
            let holds: Vec<Vec<f64>> = (0..8)
                .map(|seat| vec![0.95; held.get(seat).copied().unwrap_or(0)])
                .collect();
            round_copy_lengths(&holds, rows, &prices, 0, 0.0, None)
        };
        assert_eq!(round(&[2], 64), [0; 8]);
        assert_eq!(round(&[1; 4], 64), [0; 8]);
        assert_eq!(round(&[16], 64), [16, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(round(&[3; 4], 64), [3, 3, 3, 3, 0, 0, 0, 0]);
        assert!(round(&[31; 8], 32).iter().sum::<usize>() <= 24);
        // a round measured at three plain steps carries none of them
        let mut dear = prices.clone();
        dear.verify[0].seconds = 0.03;
        dear.verify[0].slope = Some(0.0);
        assert_eq!(
            round_copy_lengths(&vec![vec![0.95; 2]; 8], 64, &dear, 0, 0.0, None),
            [0; 8]
        );
    }

    /// **No round of copies keeps a seat without one waiting past the gap**: 32 seats at a plain step of 98.7 ms and seven of them
    /// with four likely tokens, the round of one GB10 that took 186 to 247 ms (2026-12-26). The share of a seat puts it at 144; by
    /// what a seat adds to the measured plain steps it is worth nothing. Where every seat copies nobody waits for one token.
    ///
    /// **Mutations caught.** The gap not asked; asked of a round in which every seat copies; what a seat adds left out of the guess.
    #[test]
    fn a_round_of_copies_keeps_the_gap_of_those_that_copy_nothing() {
        let prices = |seat: f64| RoundPrices {
            plain: 0.098_7,
            verify: vec![copy_round_unmeasured(0.098_7, 32, seat)],
            pass_rows: 0,
        };
        let copied = |(copying, tokens): (usize, usize), seat: f64, gap: Option<f64>| {
            let holds: Vec<Vec<f64>> = (0..32)
                .map(|slot| vec![0.98; if slot < copying { tokens } else { 0 }])
                .collect();
            round_copy_lengths(&holds, 256, &prices(seat), 0, 0.0, gap)
                .iter()
                .sum::<usize>()
        };
        assert_eq!(copied((7, 4), 0.0, None), 28);
        assert_eq!(copied((7, 4), 0.0, Some(0.125)), 0);
        assert_eq!(copied((7, 4), 0.0, Some(0.25)), 28);
        assert_eq!(copied((7, 4), 0.002_3, None), 0);
        assert_eq!(copied((32, 1), 0.0, Some(0.125)), 32);
    }

    /// **In a round of drafts the source that is worth more over its rows is verified**, and a copy ends at the token that is
    /// not worth its row.
    ///
    /// **Mutation caught.** The copy taken whenever there is one: a short match replaces a draft that holds.
    #[test]
    fn a_seat_takes_the_better_of_its_two_sources() {
        assert_eq!(copy_beside_drafts(&[0.9; 8], &[0.8, 0.6, 0.4], 0.1), 8);
        assert_eq!(copy_beside_drafts(&[0.5], &[0.8, 0.6, 0.4], 0.1), 0);
        assert_eq!(copy_beside_drafts(&[0.9, 0.5, 0.05], &[], 0.1), 2);
        assert_eq!(copy_beside_drafts(&[0.05], &[], 0.1), 0);
        // drafts that lose do not lower the bar under nothing
        assert_eq!(copy_beside_drafts(&[0.05], &[0.0; 3], 0.1), 0);
    }
}

#[cfg(test)]
mod tests {
    /// A gap whose prompts have run nothing yet, on the share of every target without its own.
    fn fresh(gap: Duration, round_cost: Duration) -> super::GapShare {
        super::GapShare {
            gap,
            round_cost,
            percent: super::CUT_SHARE_PERCENT,
            written: Duration::ZERO,
            owed: Duration::ZERO,
        }
    }

    /// **A round's rows end where a running client's wait does**: by the price of its passes, and nowhere without a gap or where
    /// the plain step is past it.
    ///
    /// **Mutation.** Count the passes by the drafted rows alone: the second pass is priced as the first.
    #[test]
    fn a_rounds_rows_end_at_the_gap() {
        let price = |calls, extra_rows, seconds, slope| super::VerifyRoundPrice {
            calls,
            extra_rows,
            seconds,
            slope: Some(slope),
        };
        let prices = super::RoundPrices {
            plain: 0.060,
            verify: vec![price(1, 16.0, 0.102, 0.002), price(2, 24.0, 0.155, 0.001)],
            pass_rows: 32,
        };
        assert_eq!(prices.rows_within(Some(0.125), (16, 0), 48), 16);
        assert_eq!(prices.rows_within(Some(0.125), (16, 10), 38), 6);
        assert_eq!(prices.rows_within(Some(0.0905), (16, 0), 48), 10);
        assert_eq!(prices.rows_within(Some(0.1505), (16, 0), 48), 19);
        assert_eq!(prices.rows_within(Some(0.061), (16, 0), 48), 0);
        assert_eq!(prices.rows_within(Some(0.050), (16, 0), 48), 48);
        assert_eq!(prices.rows_within(None, (16, 0), 48), 48);
    }

    /// **A short last chunk is balanced against the one before it, on the grid, and nothing else is** (ADR-0055
    /// amendment of 2026-12-15): over the chunk of 1,024, the grid of 256 and the floor of 240, every prompt length
    /// whose last chunk is 1 to 239 rows (and is longer than one chunk) is cut once in its last two chunks, on the grid,
    /// off the chunk grid, both halves at the floor or more and the second one chunk at most; every other length is not.
    ///
    /// **Mutations.** Round the middle up: a half past the chunk. Skip the floor's check of the halves: a half under it.
    #[test]
    fn a_short_tail_is_cut_once_at_its_middle_on_the_grid() {
        use super::{TailBalance, balanced_tail_cut};
        let rule = TailBalance {
            floor_rows: 240,
            grid: 256,
        };
        let chunk = 1024;
        assert_eq!(balanced_tail_cut(2086, chunk, rule), Some(1536));
        assert_eq!(balanced_tail_cut(2048, chunk, rule), None);
        assert_eq!(balanced_tail_cut(2300, chunk, rule), None);
        assert_eq!(balanced_tail_cut(1000, chunk, rule), None);
        for total in 1..(6 * chunk) {
            let short = total % chunk;
            match balanced_tail_cut(total, chunk, rule) {
                Some(cut) => {
                    let from = total - short - chunk;
                    assert!(short > 0 && short < 240 && total > chunk, "{total}");
                    assert!(cut > from && cut < total - short, "{total}: {cut}");
                    assert!(cut.is_multiple_of(256) && !cut.is_multiple_of(chunk));
                    assert!(cut - from >= 240 && total - cut >= 240 && total - cut <= chunk);
                }
                None => assert!(short == 0 || short >= 240 || total <= chunk, "{total}"),
            }
        }
    }

    use super::{
        BackendRules, CHUNK_RUN_MOST_CHUNKS, ChainAsk, ChainRide, Chunk, ChunkReady, Declined,
        DraftReady, DraftedRun, HOLD, MixedRounds, NextCall, ObservedCost, PROMPT_PASS_ROWS,
        PassCost, PassCostRow, Piece, PieceCost, PromptLeft, PromptReady, Ready, RefusedOffer,
        RidingRow, Road, Slice, StepReady, VerifyBounds, VerifyCallRun, VerifyDeclined,
        VerifyTable, Word, chain_rides, decode_round_due, hand_on_hold, lane_cut, multi_token_runs,
        offer_stands, pack_mixed, pack_prompts, packed_width, plan_chunk_run, plan_prompt_call,
        plan_steps, plan_verify, plan_verify_lanes, prompt_fits, reads_picks, run_ends_the_slice,
        stated_prompt_cost, verify_calls, verify_gate_inputs, verify_width,
    };

    /// [`hand_on_hold`]: where decode rows ride, a written prompt's slice hands on only within what it has run (a short
    /// prompt's first token never waits past twice its slice behind a long one); elsewhere the hold's rest stands.
    #[test]
    fn a_slice_hands_on_within_what_it_ran_where_decode_rows_ride() {
        let ms = Duration::from_millis;
        assert_eq!(hand_on_hold(true, ms(2_000), ms(215)), ms(215));
        assert_eq!(hand_on_hold(true, ms(100), ms(215)), ms(100));
        assert_eq!(hand_on_hold(false, ms(2_000), ms(215)), ms(2_000));
        // a 1,533-token prompt priced at a 185-token prompt's 215 ms does not fit what the slice ran
        let mut observed = ObservedCost::default();
        observed.observe(185, ms(215));
        assert!(!observed.fits(2, 1_533, hand_on_hold(true, ms(2_000), ms(215))));
        assert!(observed.fits(2, 1_533, hand_on_hold(false, ms(2_000), ms(215))));
    }
    use super::{CUT_FLOOR, pack_cut_prompts, packed_rows_while_decoders_wait};
    use std::time::{Duration, Instant};

    /// **The row of a backend that states nothing is today's driver with nothing set** (S6-1a): a chunk's 256-row
    /// pass, one chunk a call, no mixed rounds, no mixed pass feeding a drafter, no drafter table or cost.
    #[test]
    fn the_unbatched_row_states_nothing() {
        let rules = BackendRules::UNBATCHED;
        assert_eq!(rules.pass_rows, PROMPT_PASS_ROWS);
        assert_eq!(PROMPT_PASS_ROWS, 256);
        assert_eq!(rules.prefill_call_rows, 0);
        assert_eq!(rules.mixed, None);
        assert!(!rules.mixed_feeds_drafter);
        assert_eq!(rules.drafter_verify_rows, None);
        assert_eq!(rules.pass_cost, None);
        assert_eq!(super::DRAFTER_VERIFY_TABLE, 8);
    }

    /// **A drafter's break-even asks nothing at or below its first point and follows the line through its points past
    /// it** ([`super::DraftBreakEven::acceptance_beside`]): between two points, and past the last along the last pair's
    /// line; a row of one point asks its acceptance everywhere past it, a row of none asks nothing.
    ///
    /// **Mutations.** Ask at the break-even; hold the last point's acceptance past it.
    #[test]
    fn a_break_even_follows_the_line_through_its_points() {
        let row = super::DraftBreakEven {
            points: &[(8, 0.70), (12, 0.95)],
            most_drafts: &[],
        };
        assert_eq!(row.acceptance_beside(1), None);
        assert_eq!(row.acceptance_beside(8), None);
        let near = |live: usize, want: f64| {
            let got = row
                .acceptance_beside(live)
                .expect("asked past the break-even");
            assert!((got - want).abs() < 1e-9, "{live}: {got} against {want}");
        };
        near(9, 0.7625);
        near(12, 0.95);
        near(16, 1.20);
        let one = super::DraftBreakEven {
            points: &[(4, 0.5)],
            most_drafts: &[],
        };
        assert_eq!(one.acceptance_beside(4), None);
        assert_eq!(one.acceptance_beside(32), Some(0.5));
        assert_eq!(
            super::DraftBreakEven {
                points: &[],
                most_drafts: &[],
            }
            .acceptance_beside(32),
            None
        );
        assert_eq!(BackendRules::UNBATCHED.draft_break_even, None);
    }

    /// **A prompt's remainder is its own chunks** (S6-1d): cut at its grid from where it stands, the last chunk the
    /// rest, each ending one past its last row; an unknown grid shares the tokens evenly.
    #[test]
    fn a_prompts_remainder_is_cut_at_its_grid() {
        let left = PromptLeft {
            chunks: 3,
            tokens: 5_000,
            grid: 2_048,
            end: 10_000,
        };
        assert_eq!(
            left.chunks().collect::<Vec<_>>(),
            [(2_048, 7_048), (2_048, 9_096), (904, 10_000)]
        );
        let even = PromptLeft { grid: 0, ..left };
        assert_eq!(
            even.chunks().collect::<Vec<_>>(),
            [(1_667, 6_667), (1_667, 8_334), (1_666, 10_000)]
        );
        let written = PromptLeft {
            chunks: 0,
            tokens: 0,
            ..left
        };
        assert_eq!(written.chunks().count(), 0);
    }

    /// **With no stated row the observed cost decides exactly as before S6-1d** (every backend today): over 20,000
    /// random slices (chunks observed of 0 to 4,096 tokens in 0 to 3 s, remainders of 0 to 40 chunks, holds of 0 to
    /// 1.5 s) [`prompt_fits`] with `None` answers [`ObservedCost::fits`], and both answers occur.
    ///
    /// **Mutation (run).** Price a `None` row's prompt by its tokens alone (`observed.fits(1, ..)`): this fails.
    #[test]
    fn with_no_stated_row_the_observed_cost_decides_as_before() {
        let mut draw = Draw(0x5d1d_0c05_7000_0001);
        let (mut fit, mut unfit) = (0, 0);
        for _ in 0..20_000 {
            let mut observed = ObservedCost::default();
            for _ in 0..draw.below(4) {
                observed.observe(
                    draw.below(4_097) as usize,
                    Duration::from_micros(draw.below(3_000_000)),
                );
            }
            let chunks = draw.below(41) as usize;
            let grid = [0, 256, 512, 2_048][draw.below(4) as usize];
            let tokens = if chunks == 0 {
                0
            } else {
                (chunks - 1) * grid.max(1) + 1 + draw.below(grid.max(1) as u64) as usize
            };
            let left = PromptLeft {
                chunks,
                tokens,
                grid,
                end: tokens as u64 + draw.below(200_000),
            };
            let hold = Duration::from_micros(draw.below(1_500_001));
            let answer = prompt_fits(None, &observed, left, hold);
            assert_eq!(
                answer,
                observed.fits(chunks, tokens, hold),
                "{left:?} {hold:?}"
            );
            if answer {
                fit += 1;
            } else {
                unfit += 1;
            }
        }
        assert!(fit > 1_000 && unfit > 1_000, "{fit} fit, {unfit} did not");
    }

    /// **A row that does not price prompts leaves the hold on the observed cost** (the coordinator's ruling after
    /// S6-1d: an absent part claims nothing): over 20,000 random slices a row stating only its verify part (AMD's pair,
    /// the Apple GPU), a row with a prompt part and no `call`, and a row with a `call` and no prompt part each answer
    /// [`ObservedCost::fits`], and both answers occur.
    ///
    /// **Mutation (run).** Drop the `prices_prompts` filter in [`prompt_fits`]: a verify-only row prices no prompt and
    /// refuses every one, and this fails.
    #[test]
    fn a_row_without_a_prompt_part_leaves_the_observed_cost_deciding() {
        let cost = PassCost {
            base_per_k: 0.0011,
            row: 0.0,
            row_per_k: 0.0002,
        };
        let rows = [
            PassCostRow {
                verify: Some(cost),
                ..PassCostRow::NOTHING
            },
            PassCostRow {
                prompt: Some(cost),
                verify: Some(cost),
                ..PassCostRow::NOTHING
            },
            PassCostRow {
                step: Some(cost),
                verify: Some(cost),
                call: Some(21.04),
                ..PassCostRow::NOTHING
            },
        ];
        let mut draw = Draw(0x5d1d_0c05_7000_0002);
        let (mut fit, mut unfit) = (0, 0);
        for _ in 0..20_000 {
            let mut observed = ObservedCost::default();
            for _ in 0..draw.below(4) {
                observed.observe(
                    draw.below(4_097) as usize,
                    Duration::from_micros(draw.below(3_000_000)),
                );
            }
            let chunks = draw.below(41) as usize;
            let grid = [0, 256, 512, 2_048][draw.below(4) as usize];
            let tokens = if chunks == 0 {
                0
            } else {
                (chunks - 1) * grid.max(1) + 1 + draw.below(grid.max(1) as u64) as usize
            };
            let left = PromptLeft {
                chunks,
                tokens,
                grid,
                end: tokens as u64 + draw.below(200_000),
            };
            let hold = Duration::from_micros(draw.below(1_500_001));
            let expected = observed.fits(chunks, tokens, hold);
            for row in &rows {
                assert_eq!(
                    prompt_fits(Some(row), &observed, left, hold),
                    expected,
                    "{row:?} {left:?} {hold:?}"
                );
            }
            if expected {
                fit += 1;
            } else {
                unfit += 1;
            }
        }
        assert!(fit > 1_000 && unfit > 1_000, "{fit} fit, {unfit} did not");
    }

    /// **A stated row decides where it is present** (S6-1d), whatever the observed cost says: a prompt the slice's
    /// chunks say fits is refused when the stated row prices it past the hold, one they say does not fit is taken when
    /// the row prices it within, and the row's own figure is the bound to the nanosecond (at it: taken; under it:
    /// refused). A zero hold or a written prompt admits nothing.
    ///
    /// **Mutation (run).** Ignore the stated row (`match None`): the first two cases fail.
    #[test]
    fn a_stated_row_decides_the_hold_where_present() {
        let flat = PassCost {
            base_per_k: 0.0,
            row: 0.0,
            row_per_k: 0.0,
        };
        // a chunk of `w` rows at `k` thousand positions costs 10 ms · (1 + 0.01 w + 0.0001 w k)
        let row = PassCostRow {
            prompt: Some(PassCost {
                base_per_k: 0.0,
                row: 0.01,
                row_per_k: 0.0001,
            }),
            step: Some(flat),
            verify: Some(flat),
            call: Some(10.0),
        };
        let left = PromptLeft {
            chunks: 2,
            tokens: 512,
            grid: 256,
            end: 2_256,
        };
        // 10 · (1 + 2.56 + 0.0256 · 2) + 10 · (1 + 2.56 + 0.0256 · 2.256) = 36.112 + 36.17536 ms
        let stated = stated_prompt_cost(&row, left).expect("priced");
        let expected = 10.0 * (1.0 + 2.56 + 0.0256 * 2.0) + 10.0 * (1.0 + 2.56 + 0.0256 * 2.256);
        assert!(
            (stated.as_secs_f64() * 1000.0 - expected).abs() < 1e-6,
            "{stated:?}"
        );
        // the slice saw a 256-token chunk in 1 ms: by it the prompt fits 50 ms, by the row it does not
        let mut fast = ObservedCost::default();
        fast.observe(256, Duration::from_millis(1));
        let hold = Duration::from_millis(50);
        assert!(prompt_fits(None, &fast, left, hold));
        assert!(!prompt_fits(Some(&row), &fast, left, hold));
        // the slice saw a 256-token chunk in 1 s: by it the prompt does not fit 200 ms, by the row it does
        let mut slow = ObservedCost::default();
        slow.observe(256, Duration::from_secs(1));
        let hold = Duration::from_millis(200);
        assert!(!prompt_fits(None, &slow, left, hold));
        assert!(prompt_fits(Some(&row), &slow, left, hold));
        // the row's figure is the bound
        assert!(prompt_fits(Some(&row), &slow, left, stated));
        assert!(!prompt_fits(
            Some(&row),
            &slow,
            left,
            stated - Duration::from_nanos(1)
        ));
        assert!(!prompt_fits(Some(&row), &slow, left, Duration::ZERO));
        let written = PromptLeft {
            chunks: 0,
            tokens: 0,
            ..left
        };
        assert!(!prompt_fits(Some(&row), &slow, written, hold));
    }

    /// **A slice is spent once its hold has passed, and prices the next prompt against what is left** (S6-0's second
    /// move): at the start nothing is spent and the whole hold is left; at the hold it is spent and nothing is left; a
    /// clock behind the start reads as the start.
    ///
    /// **Mutation (run).** Spend a slice only past its hold (`>`): the slice at exactly its hold still runs and this fails.
    #[test]
    fn a_slice_is_spent_at_its_hold_and_prices_what_is_left() {
        let started = Instant::now();
        let slice = Slice::open(HOLD, started);
        assert!(!slice.spent(started));
        assert_eq!(slice.left(started), HOLD);
        assert!(slice.spent(started + HOLD));
        assert_eq!(slice.left(started + HOLD), Duration::ZERO);
        assert_eq!(slice.left(started + HOLD / 4), HOLD - HOLD / 4);
        let earlier = started
            .checked_sub(Duration::from_millis(1))
            .unwrap_or(started);
        assert_eq!(
            slice.left(earlier),
            HOLD,
            "a clock behind the start reads as the start"
        );
    }

    /// **A slice resumed after a pause holds what it had left** (ADR-0062 amendment of 2026-12-05): its hold counts
    /// prompt time only.
    ///
    /// **Mutation (run).** Resume without moving the start: the paused slice is spent and this fails.
    #[test]
    fn a_resumed_slice_holds_what_it_had_left() {
        let started = Instant::now();
        let mut slice = Slice::open(HOLD, started);
        // a quarter of the hold written, then a pause of three seconds
        let pause = Duration::from_secs(3);
        slice.resume(pause);
        let back = started + HOLD / 4 + pause;
        assert_eq!(slice.left(back), HOLD - HOLD / 4);
        assert!(!slice.spent(back));
        assert!(slice.spent(started + pause + HOLD));
    }

    /// **A decode round is due before a call that would end past the gap, once the prompt has had twice the round's
    /// cost** (ADR-0062 amendment of 2026-12-05): at the gap's edge it is not due, one nanosecond past it it is; a
    /// prompt that has had less than [`PROMPT_SHARE`] rounds' cost since the round is never paused, whatever the gap.
    ///
    /// **Mutation (run).** Compare with `>=` (a call ending exactly at the gap pauses), or drop the floor: this fails.
    #[test]
    fn a_decode_round_is_due_past_the_gap_and_the_floor() {
        let ms = Duration::from_millis;
        let gap = ms(125);
        // since the offer 100, the next call 25: ends at the gap
        assert!(!decode_round_due(gap, ms(100), ms(25), ms(90), ms(5)));
        assert!(decode_round_due(
            gap,
            ms(100),
            ms(25) + Duration::from_nanos(1),
            ms(90),
            ms(5)
        ));
        // the floor: a round of 50 asks 100 of prompt since it
        assert!(!decode_round_due(gap, ms(200), ms(25), ms(99), ms(50)));
        assert!(decode_round_due(gap, ms(200), ms(25), ms(100), ms(50)));
        // no round seen: no floor
        assert!(decode_round_due(
            gap,
            ms(200),
            ms(25),
            Duration::ZERO,
            Duration::ZERO
        ));
    }

    /// **A packed call takes the head's grid and widths that fit, and a mixed call the tokens that fit its room** (S6-0's
    /// third move): a 256-row pass of a 256-token chunk then a 100 (128 wide) and a 64 (64 wide) under call rows of 512;
    /// a chunk of another grid is passed over; the call stops at its bound; a mixed call's head past its room takes none.
    ///
    /// **Mutation (run).** Let a chunk of another grid ride: the 300-grid seat is taken and this fails.
    #[test]
    fn a_packed_call_rides_its_heads_grid_and_widths() {
        let chunk = |tokens, grid| {
            Some(ChunkReady {
                tokens,
                grid,
                follows: false,
            })
        };
        assert_eq!(packed_width(100, 256), 128);
        assert_eq!(packed_width(400, 256), 256);
        assert_eq!(packed_width(3, 256), 16);
        let ready = [
            chunk(256, 256),
            chunk(100, 256),
            None,
            chunk(50, 300),
            chunk(64, 256),
        ];
        assert_eq!(pack_prompts(ready, 512, 64), vec![0, 1, 4]);
        assert_eq!(pack_prompts(ready, 512, 2), vec![0, 1], "the call's bound");
        assert_eq!(pack_prompts([None, None], 512, 64), Vec::<usize>::new());
        assert_eq!(
            pack_mixed(ready, 400, None, 64),
            Some(vec![(0, 256), (1, 100)])
        );
        assert_eq!(
            pack_mixed([chunk(600, 256)], 400, None, 64),
            Some(vec![]),
            "a head past its room"
        );
        assert_eq!(pack_mixed([None], 400, None, 64), None);
    }

    /// **A call that packs runs holds a prompt's chunks behind one another as far as they fit, then the next prompt's**: a
    /// chunk behind one that does not ride stays out, a run counts as one seat, and its short end rides with it.
    ///
    /// **Mutations caught:** a run's chunks counted as seats; a chunk taken over the gap that the one before it left.
    #[test]
    fn a_call_that_packs_runs_holds_prompt_after_prompt() {
        use super::{PackedCut, prompt_size_class};
        let chunk = |tokens, follows| {
            Some(ChunkReady {
                tokens,
                grid: 1_024,
                follows,
            })
        };
        // two prompts of 5,000 tokens and one of 700
        let long = [1_024, 1_024, 1_024, 1_024, 904];
        let prompt = |(nth, tokens): (usize, &usize)| chunk(*tokens, nth > 0);
        let ready: Vec<_> = (long.iter().enumerate().map(prompt))
            .chain(long.iter().enumerate().map(prompt))
            .chain([chunk(700, false)])
            .collect();
        let cut = |seats| PackedCut {
            runs: seats,
            least: 1_000,
            seats,
            burst_lead: 0,
            led_whole: 0,
        };
        let whole = pack_cut_prompts(ready.clone(), 16_384, 64, cut(16));
        assert_eq!(
            whole,
            (0..10).collect::<Vec<_>>(),
            "700 rows are under the least"
        );
        assert_eq!(
            pack_prompts(ready.clone(), 16_384, 64),
            (0..11).collect::<Vec<_>>()
        );
        let one = pack_cut_prompts(ready.clone(), 16_384, 64, cut(1));
        assert_eq!(one, [0, 1, 2, 3, 4], "one seat, its whole run");
        let eight = pack_cut_prompts(ready.clone(), 8_192, 64, cut(16));
        assert_eq!(eight, (0..8).collect::<Vec<_>>());
        // a held seat's chunks are none: the next prompt's run rides, never a chunk whose own first stayed out
        let mut held = ready;
        held[0] = None;
        assert_eq!(pack_cut_prompts(held.clone(), 2_048, 64, cut(16)), [5, 6]);
        assert_eq!(pack_prompts(held, 2_048, 64), [5, 6]);
        let sizes = [900, 1_300, 5_000, 5_300, 200_000].map(prompt_size_class);
        assert!(
            sizes[2] == sizes[3]
                && sizes[1] < sizes[2]
                && sizes[0] < sizes[1]
                && sizes[3] < sizes[4]
        );
    }

    /// **A prompt's run ends at the longest entry of the word, and beside decoders where the backend cuts its pass.** On
    /// several RTX 3090s, chunks of 1,024 in a call of 16,384 rows: eight of one prompt, the other half the next prompt's. On
    /// the Apple GPU a prompt that goes on at position 1,792 in chunks of 256 rides to 2,048 and no further beside a decoder,
    /// then eight chunks to 4,096; with nobody decoding it rides as far as the call holds.
    #[test]
    fn a_run_ends_at_the_words_longest_entry_and_at_the_passs_end() {
        use super::PackedRuns;
        let run = |runs: PackedRuns, from: usize, grid: usize, budgeted| {
            let holds = |nth: &usize| runs.holds(from, from + nth * grid, budgeted);
            (1..=16).take_while(holds).count()
        };
        let nvidia = PackedRuns {
            entry: 8_192,
            pass_ends: 0,
            rounds: 4,
        };
        assert_eq!(run(nvidia, 0, 1_024, true), 8);
        assert_eq!(run(nvidia, 3_072, 1_024, false), 8);
        let apple = PackedRuns {
            entry: 8_192,
            pass_ends: 2_048,
            rounds: 0,
        };
        assert_eq!(run(apple, 1_792, 256, true), 1);
        assert_eq!(run(apple, 2_048, 256, true), 8);
        assert_eq!(run(apple, 1_792, 256, false), 16);
    }

    /// **The rows of a call that ends beside so many rounds as the row names**, by the last such call's speed. On four RTX
    /// 3090s with a gap of 105 ms and rounds of 37: at 500 ms for 8,192 rows a call of four rounds has 4,456, and at 900 ms,
    /// deep in a prompt of 200K, 2,475. Without a speed, without the row and on a backend that packs no runs it is full.
    ///
    /// **Mutation caught:** the speed left out: every call has 8,192 rows.
    #[test]
    fn a_call_of_runs_ends_within_the_rounds_a_newcomer_waits() {
        let ms = Duration::from_millis;
        let rules = |rounds| BackendRules {
            prefill_call_rows: 8_192,
            packed_cut: Some(super::PackedCut {
                runs: 16,
                least: 32,
                seats: 16,
                burst_lead: 0,
                led_whole: 0,
            }),
            packed_runs: Some(super::PackedRuns {
                entry: 8_192,
                pass_ends: 0,
                rounds,
            }),
            ..BackendRules::UNBATCHED
        };
        let rows = |rules: &BackendRules, last| {
            let cost = ObservedCost::default();
            super::packed_rows_while_decoders_wait(rules, &cost, (ms(105), ms(37)), last)
        };
        let four = rules(4);
        assert_eq!(rows(&four, Some((8_192, ms(500)))), 4_456);
        assert_eq!(rows(&four, Some((8_192, ms(900)))), 2_475);
        assert_eq!(rows(&four, Some((1_024, ms(20)))), 8_192);
        assert_eq!(rows(&four, None), 8_192);
        assert_eq!(rows(&rules(0), Some((8_192, ms(900)))), 8_192);
        let none = BackendRules {
            packed_runs: None,
            ..four
        };
        assert_eq!(rows(&none, Some((8_192, ms(900)))), 8_192);
    }

    /// **Only a call with a long prompt is held to the rounds.** Two prompts of 5K fill a call whatever its limit. One of 200K alone
    /// has the chunks that fit, its first one always; behind a prompt of 1K it has the rest of the limit. A short prompt behind a long one
    /// rides where the limit has room, and none of a prompt's chunks rides behind one of its own that stayed out.
    ///
    /// **Mutations caught:** every call held; no call held; a chunk taken behind one of its prompt's that stayed out.
    #[test]
    fn only_a_call_with_a_long_prompt_is_held() {
        let (long, short) = (
            |follows| (1_024, true, follows),
            |follows| (1_024, false, follows),
        );
        let kept = |chunks: &[(usize, bool, bool)], rows| {
            let stays = super::kept_beside_a_long_prompt(chunks, rows);
            stays.iter().filter(|stays| **stays).count()
        };
        let mut fives = [short(true); 8];
        (fives[0].2, fives[5].2) = (false, false);
        assert_eq!(kept(&fives, 2_475), 8);
        let mut deep = [long(true); 8];
        deep[0].2 = false;
        assert_eq!(kept(&deep, 4_456), 4);
        assert_eq!(kept(&deep, 0), 1);
        deep[0] = short(false);
        deep[1].2 = false;
        assert_eq!(kept(&deep, 4_456), 4);
        let behind = [long(false), long(true), short(false), (100, false, true)];
        let stays = |rows| super::kept_beside_a_long_prompt(&behind, rows);
        assert_eq!(stays(3_200), [true; 4]);
        assert_eq!(stays(2_500), [true, true, false, false]);
    }

    /// **No time a caller names makes the rows of a packed call overflow**: the rule is off or has no speed, and the call is full
    /// whatever the times are; it is on, and the call has what fits, at most all of it.
    ///
    /// **Mutation caught:** the part multiplied by the rounds as it is: `Duration` overflows and panics.
    #[test]
    fn a_packed_calls_rows_hold_every_time() {
        const FULL: usize = 8_192;
        let (ms, most) = (Duration::from_millis, Duration::MAX);
        let rules = |rounds| BackendRules {
            prefill_call_rows: FULL,
            packed_cut: Some(super::PackedCut {
                runs: 16,
                least: 32,
                seats: 16,
                burst_lead: 0,
                led_whole: 0,
            }),
            packed_runs: Some(super::PackedRuns {
                entry: FULL,
                pass_ends: 0,
                rounds,
            }),
            ..BackendRules::UNBATCHED
        };
        let times = [(most, ms(37)), (ms(105), most), (most, most)];
        let lasts = [None, Some((FULL, ms(500))), Some((usize::MAX, most))];
        for wait in times {
            for last in lasts {
                let rows = |rounds| {
                    let cost = ObservedCost::default();
                    super::packed_rows_while_decoders_wait(&rules(rounds), &cost, wait, last)
                };
                assert_eq!(rows(0), FULL, "{wait:?} {last:?}");
                assert!(rows(4) <= FULL, "{wait:?} {last:?}");
                if last.is_none() || wait.0 == most {
                    assert_eq!(rows(4), FULL, "{wait:?} {last:?}");
                }
            }
        }
        // a call that took for ever leaves no rows, and the first chunk goes all the same
        let cost = ObservedCost::default();
        let slow = Some((FULL, most));
        let rows =
            super::packed_rows_while_decoders_wait(&rules(4), &cost, (ms(105), ms(37)), slow);
        assert_eq!(rows, 0);
        assert!(super::cut_share(most, most, u32::MAX) >= CUT_FLOOR);
    }

    /// **A round's piece is what the gap holds, never under the least.** The price is the whole pass's by its tiles, the
    /// decode rows in it: Gemma 4 31B on an M5 Max, 120 ms up to 64 rows, 203 ms up to 128 and 2.4 ms a decode row, holds
    /// two tiles within 250 ms beside up to 19 decode rows and one beside more. There a floor carries the least, and a
    /// condition of 96 rows leaves the prompt a call of its own.
    ///
    /// **Mutation caught:** every size priced at the smallest one's rate although it was seen (two tiles beside 20 decode
    /// rows, a round of 251 ms).
    #[test]
    fn a_piece_fills_the_gap_and_never_falls_under_the_least() {
        let ms = |ms: f64| Duration::from_secs_f64(ms / 1_000.0);
        let floor = Piece {
            least: 32,
            tile: 64,
            group: 1,
            floor: true,
        };
        let condition = Piece {
            least: 96,
            floor: false,
            ..floor
        };
        let gap = Some(ms(250.0));
        let round = |riders: usize| ms(40.0 + 2.4 * riders as f64);
        let past = |tiles: usize| ms([0.0, 120.0, 203.0, 290.0][tiles] - 40.0);
        let mut cost = PieceCost::default();
        assert_eq!(
            cost.piece(floor, 512, (8, 700), gap, round(8)),
            Some(56),
            "none seen"
        );
        assert_eq!(
            cost.piece(condition, 512, (8, 700), gap, round(8)),
            Some(120)
        );
        cost.told(floor, (64, 900), past(1));
        // two tiles at the first one's rate, the decode rows counted, would take 278 ms; the passes then say what they take
        assert_eq!(cost.piece(floor, 512, (8, 700), gap, round(8)), Some(56));
        let longer = Some(ms(280.0));
        assert_eq!(
            cost.piece(floor, 512, (8, 700), longer, round(8)),
            Some(120)
        );
        cost.told(floor, (128, 900), past(2));
        cost.told(floor, (128, 900), past(2));
        for riders in 1..=60 {
            let two = 128 - riders;
            assert_eq!(
                cost.piece(floor, 512, (riders, 700), gap, round(riders)),
                Some(if riders <= 19 {
                    two
                } else {
                    floor.beside(riders)
                }),
                "{riders} decode rows"
            );
            assert_eq!(
                cost.piece(condition, 512, (riders, 700), gap, round(riders)),
                (riders <= 19).then_some(two),
                "{riders} decode rows"
            );
        }
        assert_eq!(
            cost.piece(floor, 512, (8, 700), None, round(8)),
            Some(56),
            "no gap"
        );
        assert_eq!(cost.piece(floor, 512, (8, 700), gap, ms(251.0)), Some(56));
        assert_eq!(
            cost.piece(condition, 512, (8, 700), gap, ms(251.0)),
            None,
            "the round alone passes the gap"
        );
        // a small model fills its pass
        let mut cheap = PieceCost::default();
        cheap.told(floor, (64, 900), ms(5.0));
        assert_eq!(cheap.piece(floor, 512, (8, 700), gap, ms(9.0)), Some(504));
    }

    /// **One slow pass rules no size out, two do, and not for good; a pass that is not full is not counted.**
    ///
    /// **Mutation caught:** a price that never fades (two tiles never run again), one that fades in no round without a
    /// piece, and the last pass alone taken for the price (a single stall sends the round back to the least).
    #[test]
    fn a_slow_pass_is_forgotten_and_a_short_one_not_counted() {
        let ms = Duration::from_millis;
        let floor = Piece {
            least: 16,
            tile: 64,
            group: 16,
            floor: true,
        };
        let condition = Piece {
            least: 96,
            floor: false,
            ..floor
        };
        let of = |cost: &PieceCost, piece| cost.piece(piece, 128, (8, 700), Some(ms(125)), ms(20));
        let mut cost = PieceCost::default();
        cost.told(floor, (24, 900), ms(1));
        assert_eq!(of(&cost, floor), Some(48), "a prompt's tail: nothing seen");
        cost.told(floor, (64, 900), ms(40));
        cost.told(floor, (128, 900), ms(400));
        assert_eq!(
            of(&cost, floor),
            Some(112),
            "a size seen once runs once more"
        );
        cost.told(floor, (128, 900), ms(80));
        assert_eq!(of(&cost, floor), Some(112));
        cost.told(floor, (128, 900), ms(400));
        assert_eq!(of(&cost, floor), Some(112), "a stall of the host");
        cost.told(floor, (128, 900), ms(400));
        let (mut declined, mut rounds) = (cost.clone(), 0);
        assert_eq!(of(&cost, floor), Some(48));
        assert_eq!(of(&cost, condition), None);
        while of(&cost, floor) == Some(48) && rounds < 5_000 {
            cost.told(floor, (64, 900), ms(40));
            rounds += 1;
        }
        assert!((300..600).contains(&rounds), "{rounds}");
        while rounds > 0 && of(&declined, condition).is_none() {
            declined.passed_over();
            rounds -= 1;
        }
        let forgot = (rounds, of(&declined, condition).is_some());
        assert_eq!(forgot, (0, true), "a round without a piece forgets as much");
    }

    /// **A size that a disturbance ruled out runs again within some rounds, also while decode rows join; one that is too
    /// slow by its quiet price does not.** The figures are Gemma 4 31B's on an M5 Max: 215 ms for two tiles beside a round
    /// of 41 ms, a disturbance of two rounds of 249 ms, one more decode row every nine rounds
    /// (`evidence/TF-P02-142/apple-mixed-rounds-20261225.md`).
    ///
    /// **Mutation caught:** every price fading by [`TilePrice::FADES`] alone (the room shrinks faster than the price, and
    /// the size never comes back), and a price fading to nothing (a size too slow for its rows is tried every few rounds).
    #[test]
    fn a_disturbed_size_comes_back_and_a_slow_one_does_not() {
        let ms = Duration::from_millis;
        let piece = Piece {
            least: 96,
            tile: 64,
            group: 1,
            floor: false,
        };
        let round = |riders: u64| ms(38 + 3 * riders);
        let of = |cost: &PieceCost, riders: u64| {
            cost.piece(
                piece,
                512,
                (riders as usize, 700),
                Some(ms(250)),
                round(riders),
            )
        };
        let mut cost = PieceCost::default();
        cost.told(piece, (128, 900), ms(174));
        cost.told(piece, (128, 900), ms(174));
        assert_eq!(of(&cost, 2), Some(126));
        cost.told(piece, (128, 900), ms(208));
        cost.told(piece, (128, 900), ms(208));
        assert_eq!(of(&cost, 2), None, "two slow rounds rule the size out");
        let back = (0..100u64).find(|declined| {
            cost.passed_over();
            of(&cost, 2 + declined / 9).is_some()
        });
        assert!(back.is_some_and(|rounds| rounds < 20), "{back:?}");
        for riders in 20..=32 {
            for _ in 0..9 {
                cost.passed_over();
            }
            assert_eq!(of(&cost, riders.max(28)), None, "{riders} decode rows");
        }
    }

    /// **A size that fits near the start of a context is not tried deep in it**, and a prompt that goes on from a depth known takes
    /// its pieces along, until they pass the gap. The figures are Gemma 4 31B's on an M5 Max beside 8 decode rows: 232 ms at the
    /// start, 2.8 more for every 1,000 positions, rounds of 66 (`evidence/TF-P02-142/apple-mixed-rounds-20261225.md`).
    ///
    /// **Mutation caught:** one price for every depth (two tries at position 17,400, 281 ms each), and a depth never seen priced
    /// by its class (no piece past position 1,024).
    #[test]
    fn a_piece_is_not_tried_deep_on_a_price_from_the_start() {
        let ms = Duration::from_secs_f64;
        let piece = Piece {
            least: 96,
            tile: 64,
            group: 1,
            floor: false,
        };
        let took = |end: usize| 0.232 + 0.0028 * end as f64 / 1_000.0;
        let of = |cost: &PieceCost, at| cost.piece(piece, 512, (8, at), Some(ms(0.250)), ms(0.066));
        let mut cost = PieceCost::default();
        cost.told(piece, (128, 512), ms(took(512) - 0.066));
        for _ in 0..200 {
            assert_eq!(of(&cost, 17_400), None);
            cost.passed_over();
        }
        let (mut at, mut last) = (512, 0);
        while at < 29_000 {
            match of(&cost, at) {
                Some(rows) => {
                    at += rows;
                    cost.told(piece, (rows + 8, at), ms(took(at) - 0.066));
                    last = at;
                }
                None => {
                    at += 113;
                    cost.passed_over();
                }
            }
        }
        assert!(
            (6_000..8_400).contains(&last),
            "the last piece ended at {last}"
        );
    }

    /// **A larger piece is tried where it surely fits, and one that ran late does not come back beside more decode rows**: Gemma 4
    /// 31B on an M5 Max, a gap of 250 ms (`evidence/TF-P02-142/apple-mixed-rounds-20261225.md`).
    ///
    /// **Mutation caught:** the lower of two prices for a size never seen (five short prompts at their contexts' start took two
    /// tiles in 172 ms: three were tried beside 8 decode rows and took 318), the decode round's part taken as fixed (beside
    /// a drafter: 298), once more for every size seen once (338), or a faded price believed alone (292).
    #[test]
    fn a_larger_piece_is_tried_where_it_surely_fits() {
        let ms = Duration::from_millis;
        let piece = Piece {
            least: 96,
            tile: 64,
            group: 1,
            floor: false,
        };
        let of = |cost: &PieceCost, riders, round| {
            cost.piece(piece, 512, (riders, 400), Some(ms(250)), ms(round))
        };
        let mut cost = PieceCost::default();
        cost.told(piece, (128, 1_000), ms(175));
        cost.told(piece, (128, 48), ms(104));
        assert_eq!(of(&cost, 8, 57), Some(120));
        cost.told(piece, (192, 184), ms(261));
        assert_eq!(of(&cost, 8, 57), Some(120));
        // beside a drafter the round before was a verify
        let mut cost = PieceCost::default();
        cost.told(piece, (128, 254), ms(186 - 75));
        cost.told(piece, (128, 381), ms(190 - 75));
        assert_eq!(of(&cost, 1, 75), Some(127));
        // three tiles beside one decode row, then two beside three, the round's price standing still meanwhile
        let mut cost = PieceCost::default();
        cost.told(piece, (128, 127), ms(171 - 37));
        cost.told(piece, (192, 318), ms(254 - 37));
        cost.told(piece, (192, 509), ms(257 - 37));
        for _ in 0..60 {
            cost.told(piece, (128, 900), ms(218 - 37));
        }
        assert_eq!(of(&cost, 4, 37), Some(124));
        // a small model's passes go to the widest one, and the least size, with nothing below it, gets its second try
        let mut cost = PieceCost::default();
        cost.told(piece, (128, 500), ms(20));
        assert_eq!(of(&cost, 8, 12), Some(504));
        let mut cost = PieceCost::default();
        cost.told(piece, (128, 1_000), ms(261));
        assert_eq!(of(&cost, 8, 57), Some(120));
        cost.told(piece, (128, 1_000), ms(261));
        assert_eq!(of(&cost, 8, 57), None);
    }

    /// **A piece ends where its round's rows end a tile**, the decode rows counted among them: the least goes up to that end,
    /// and filling a filled piece changes nothing.
    ///
    /// **Mutation caught:** the decode rows left out of the tile's count (beside 8 of them the least stays 64, a round of 72
    /// rows that pays for its second tile nearly empty).
    #[test]
    fn a_piece_fills_the_tile_its_round_ends_in() {
        let of = |least, tile, group| Piece {
            least,
            tile,
            group,
            floor: true,
        };
        assert_eq!(of(64, 64, 16).beside(8), 112, "a round of 120 rows");
        assert_eq!(of(64, 64, 16).beside(32), 96);
        assert_eq!(of(64, 64, 16).beside(64), 64, "the tile ends there");
        assert_eq!(
            of(64, 64, 16).beside(65),
            112,
            "one more row, one more tile"
        );
        assert_eq!(of(224, 256, 16).beside(1), 240);
        assert_eq!(of(224, 256, 16).beside(32), 224);
        assert_eq!(
            of(48, 16, 16).beside(8),
            48,
            "a pass that costs by the group"
        );
        assert_eq!(of(96, 64, 1).beside(19), 109, "cut at any row");
        for (riders, group) in (1..200).flat_map(|riders| [(riders, 1), (riders, 16)]) {
            let once = of(64, 64, group).beside(riders);
            let empty = (riders + once).next_multiple_of(64) - riders - once;
            assert!(once >= 64 && empty < group, "{riders} {group}");
            assert_eq!(of(once, 64, group).beside(riders), once);
        }
    }

    /// **A mixed round's piece** ([`MixedRounds::piece`]): the call carries at most the piece's prompt rows, the chunk
    /// that passes what is left rides as whole groups of 16 rows and ends the call, a chunk that fits rides whole whatever
    /// its length, one of another grid is passed over, and a room under a group takes nothing.
    ///
    /// **Mutation caught:** a piece cut at the rows left instead of whole groups (68 rows), and one cut with no regard to what
    /// it leaves (16 rows of 144).
    #[test]
    fn a_mixed_rounds_piece_is_whole_groups_of_the_next_chunk() {
        let chunk = |tokens, grid| {
            Some(ChunkReady {
                tokens,
                grid,
                follows: false,
            })
        };
        let piece = |ready: &[Option<ChunkReady>], room, piece| {
            let piece = Piece {
                least: piece,
                tile: 64,
                group: 16,
                floor: true,
            };
            pack_mixed(ready.iter().copied(), room, Some(piece), 64)
        };
        let long = chunk(1_024, 1_024);
        assert_eq!(piece(&[long, long], 1_000, 128), Some(vec![(0, 128)]));
        assert_eq!(
            piece(&[chunk(100, 1_024), long], 1_000, 128),
            Some(vec![(0, 100)]),
            "a tail whole: a piece of the 28 rows left would be as short as a decode run"
        );
        assert_eq!(
            piece(&[chunk(60, 1_024), long], 1_000, 128),
            Some(vec![(0, 60), (1, 64)]),
            "a tail whole and a piece of the 68 rows left"
        );
        for (tokens, rows) in [(129, 112), (144, 112), (145, 128), (160, 128)] {
            let cut = piece(&[chunk(tokens, 1_024)], 1_000, 128);
            assert_eq!(
                cut,
                Some(vec![(0, rows)]),
                "{tokens} rows, {} left",
                tokens - rows
            );
        }
        assert_eq!(
            piece(&[chunk(120, 1_024), long, chunk(8, 1_024)], 1_000, 128),
            Some(vec![(0, 120), (2, 8)]),
            "eight rows left hold no group, and a tail that fits"
        );
        assert_eq!(
            piece(&[chunk(64, 1_024), chunk(200, 256)], 1_000, 128),
            Some(vec![(0, 64)]),
            "a chunk of another grid"
        );
        assert_eq!(piece(&[long], 40, 128), Some(vec![(0, 32)]), "the room's");
        assert_eq!(piece(&[long], 15, 128), Some(vec![]), "no group fits");
    }

    /// **The step round's rules** (S6-0's fourth move): an offer refused for seats all offered again stands until its
    /// retry; one a refused seat left does not; the chain rides only where every part says yes; a lone step reads its
    /// pick only where it was asked.
    ///
    /// **Mutation (run).** Let an offer stand once its retry has come: the second assertion fails.
    #[test]
    fn the_step_rounds_rules() {
        let now = Instant::now();
        let later = now + Duration::from_millis(10);
        assert!(offer_stands(now, later, &[1, 2], &[1, 2, 3]));
        assert!(!offer_stands(later, later, &[1, 2], &[1, 2, 3]));
        assert!(!offer_stands(now, later, &[1, 4], &[1, 2, 3]));
        let yes = ChainAsk {
            chained: true,
            reads_picks: true,
            rewinds_or_plain: true,
            chain_offered: true,
            greedy_offered: true,
            async_steps: false,
            bound: true,
            all_picked: true,
            next_call: NextCall::Decode,
            kept_beside_a_prompt: false,
        };
        let ride = |ask: ChainAsk| chain_rides(ask);
        assert_eq!(ride(yes), ChainRide::Ahead);
        for off in [
            ChainAsk {
                async_steps: true,
                ..yes
            },
            ChainAsk {
                all_picked: false,
                ..yes
            },
            ChainAsk {
                all_picked: false,
                next_call: NextCall::Grows,
                ..yes
            },
        ] {
            assert_eq!(ride(off), ChainRide::Off, "{off:?}");
        }
        // the next steps ride a prompt's call, or a promise grows first: nothing starts behind the round, whatever a
        // prompt's chunk keeps
        for next_call in [NextCall::Rides, NextCall::Grows] {
            for kept_beside_a_prompt in [false, true] {
                let ask = ChainAsk {
                    next_call,
                    kept_beside_a_prompt,
                    ..yes
                };
                assert_eq!(ride(ask), ChainRide::Lands, "{ask:?}");
            }
        }
        // a prompt's call first: a step starts behind the round only where it is kept beside the chunk
        for (kept_beside_a_prompt, want) in [(false, ChainRide::Lands), (true, ChainRide::Ahead)] {
            let ask = ChainAsk {
                next_call: NextCall::Prompt,
                kept_beside_a_prompt,
                ..yes
            };
            assert_eq!(ride(ask), want, "{ask:?}");
        }
        assert!(reads_picks(2, false) && reads_picks(1, true) && !reads_picks(1, false));
    }

    /// **The lanes and the cut over run lengths** (S6-0's fifth move): a cut holds no more drafted runs than lanes and keeps every run; calls
    /// cut in run order never split a run.
    ///
    /// **Mutation (run).** Cut a call already at `widest` (`>=` for `>`): the 64-row call splits and this fails.
    #[test]
    fn the_lanes_and_the_calls_over_run_lengths() {
        let runs = [1, 3, 1, 4, 2, 1];
        assert_eq!(multi_token_runs(runs), 3);
        assert_eq!(lane_cut(runs, 3), vec![1, 3, 1, 4, 2, 1]);
        assert_eq!(lane_cut(runs, 2), vec![1, 3, 1, 4, 1, 1]);
        assert_eq!(lane_cut(runs, 0), vec![1; 6]);
        assert_eq!(verify_calls([1; 64], 64), vec![0..64]);
        assert_eq!(verify_calls([4, 4, 60, 2], 64), vec![0..2, 2..4]);
        assert_eq!(
            verify_calls(std::iter::empty(), 64),
            Vec::<std::ops::Range<usize>>::new()
        );
    }

    /// A small deterministic generator for the random ready sets below (no dependency).
    struct Draw(u64);

    impl Draw {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, bound: u64) -> u64 {
            self.next() % bound.max(1)
        }
    }

    /// **A begun call is cut anew only where a waiting request gains more than is lost** ([`super::cutting_anew_pays`]).
    ///
    /// **Mutations caught.** Cut wherever somebody waits; never cut.
    #[test]
    fn a_begun_call_is_cut_only_where_a_waiting_request_gains_more() {
        let ms = std::time::Duration::from_millis;
        // 8,192 rows in 500 ms: 4,096 tokens are worth 250 of them
        let last = Some((8_192, ms(500)));
        assert!(super::cutting_anew_pays(ms(249), 4_096, last));
        assert!(!super::cutting_anew_pays(ms(250), 4_096, last));
        assert!(!super::cutting_anew_pays(ms(0), 0, last), "nobody waits");
        // no call ended yet: its price is not known
        assert!(super::cutting_anew_pays(ms(900), 1, None));
        assert!(!super::cutting_anew_pays(ms(900), 0, None));
    }

    /// **A call whose prompts' chunks the host names by the planner's account is the call over all their chunks**
    /// ([`super::CallRoom`]): 2,000 drawn sets of prompts of three grids, cut at the layers or not. The host names no more
    /// than the call's rows ask for and a chunk a prompt.
    ///
    /// **Mutation caught.** A chunk of another grid, or one shorter than the cut's least, charged to the call. (A short chunk
    /// charged its tokens and not its width is not one: the host names a chunk too many and the call is the same.)
    #[test]
    fn the_chunks_named_by_the_calls_room_give_the_call_of_all_chunks() {
        let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
        let mut runs = 0;
        for _ in 0..2_000 {
            let rows = [256, 512, 1_000, 2_048, 8_192][draw.below(5) as usize];
            let least = [0, 32, 200][draw.below(3) as usize];
            let prompts: Vec<(usize, usize)> = (0..=draw.below(9))
                .map(|_| {
                    let grid = [128, 128, 256, 512][draw.below(4) as usize];
                    (grid, 1 + draw.below(6 * grid as u64) as usize)
                })
                .collect();
            let cut = super::PackedCut {
                runs: 8,
                least,
                seats: 8,
                burst_lead: 0,
                led_whole: 0,
            };
            let mut room = super::CallRoom::of(rows, least);
            // each chunk as (prompt, how many of its chunks lie before it)
            let (mut all, mut named) = (Vec::new(), Vec::new());
            for (prompt, (grid, tokens)) in prompts.iter().copied().enumerate() {
                let worth = room.chunks(grid);
                let mut stops = false;
                for nth in 0..tokens.div_ceil(grid) {
                    let chunk = super::ChunkReady {
                        tokens: grid.min(tokens - nth * grid),
                        grid,
                        follows: nth > 0,
                    };
                    all.push(((prompt, nth), chunk));
                    if nth < worth && !stops {
                        named.push(((prompt, nth), chunk));
                        stops = !room.take(chunk);
                    }
                }
            }
            let call = |chunks: &[((usize, usize), super::ChunkReady)]| -> Vec<(usize, usize)> {
                let ready = chunks.iter().map(|(_, chunk)| Some(*chunk));
                let taken = if least == 0 {
                    super::pack_prompts(ready, rows, 128)
                } else {
                    super::pack_cut_prompts(ready, rows, 128, cut)
                };
                taken.iter().map(|at| chunks[*at].0).collect()
            };
            let taken = call(&all);
            assert_eq!(call(&named), taken, "{prompts:?} in {rows} from {least}");
            assert!(named.len() <= taken.len() + prompts.len(), "{prompts:?}");
            runs += taken.iter().filter(|(_, nth)| *nth > 0).count();
        }
        assert!(runs > 1_000, "the drawn calls carry runs: {runs}");
    }

    /// One random round boundary: up to 12 prompts (some with no chunk to name, grids of 128 or 256 and one odd 300,
    /// chunks of 1 to the grid), up to 70 steps (some drafting), some of both held, and a row that mixes or not.
    struct World {
        steps: Vec<StepReady<u32>>,
        prompts: Vec<PromptReady<u32>>,
        held: Vec<u32>,
        rules: BackendRules,
    }

    fn world(draw: &mut Draw) -> World {
        let grids = [128, 256, 256, 300];
        let prompts = (0..draw.below(13))
            .map(|seat| {
                let grid = grids[draw.below(4) as usize];
                let chunk = (draw.below(8) != 0).then(|| ChunkReady {
                    tokens: 1 + draw.below(grid as u64) as usize,
                    grid,
                    follows: false,
                });
                PromptReady {
                    seat: seat as u32,
                    chunk,
                }
            })
            .collect::<Vec<_>>();
        let drafting = draw.below(5) == 0;
        let steps = (0..draw.below(71))
            .map(|seat| StepReady {
                seat: 100 + seat as u32,
                token: draw.below(1000) as u32,
                position: draw.below(10_000),
                drafts: drafting && draw.below(3) == 0,
            })
            .collect::<Vec<_>>();
        let held = prompts
            .iter()
            .map(|prompt| prompt.seat)
            .chain(steps.iter().map(|step| step.seat))
            .filter(|_| draw.below(6) == 0)
            .collect();
        let mixed = (draw.below(4) != 0)
            .then(|| MixedRounds::whole([256, 512, 1024][draw.below(3) as usize]));
        let rules = BackendRules {
            prefill_call_rows: [0, 256, 512, 1024][draw.below(4) as usize],
            mixed,
            ..BackendRules::UNBATCHED
        };
        World {
            steps,
            prompts,
            held,
            rules,
        }
    }

    impl World {
        fn ready(&self) -> Ready<'_, u32> {
            Ready {
                steps: &self.steps,
                prompts: &self.prompts,
                held: &self.held,
            }
        }
    }

    /// **The serving driver's composition before S6-1b, transcribed** (`packed_call` and `mixed_turn`/`mixed_call` at
    /// 11eb000bb): its order left out the seats the card's room held (`prefill_order` filtered `room_wait`), and the mixed
    /// round's steps were the ready seats (which leave out a held seat); then the same packers and the same checks, in
    /// the same order. Answers the seats of the word, or the decline.
    fn old_packed(world: &World, most: usize) -> Vec<u32> {
        let order: Vec<&PromptReady<u32>> = world
            .prompts
            .iter()
            .filter(|prompt| !world.held.contains(&prompt.seat))
            .collect();
        pack_prompts(
            order.iter().map(|prompt| prompt.chunk),
            world.rules.prefill_call_rows,
            most,
        )
        .iter()
        .map(|at| order[*at].seat)
        .collect()
    }

    /// A mixed word's seats: its chunks', then its steps'.
    type MixedSeats = (Vec<u32>, Vec<u32>);

    fn old_mixed(world: &World, most_chunks: usize) -> Result<Option<MixedSeats>, Declined> {
        let Some(mixed) = world.rules.mixed else {
            return Ok(None);
        };
        let steps: Vec<&StepReady<u32>> = world
            .steps
            .iter()
            .filter(|step| !world.held.contains(&step.seat))
            .collect();
        if steps.is_empty() {
            return Ok(None);
        }
        if steps.iter().any(|step| step.drafts) {
            return Err(Declined::Drafts);
        }
        let most = most_chunks.saturating_sub(steps.len());
        if most == 0 {
            return Err(Declined::Rows);
        }
        let room = mixed.pass_rows.saturating_sub(steps.len());
        let order: Vec<&PromptReady<u32>> = world
            .prompts
            .iter()
            .filter(|prompt| !world.held.contains(&prompt.seat))
            .collect();
        let Some(taken) = pack_mixed(
            order.iter().map(|prompt| prompt.chunk),
            room,
            None,
            most.min(most_chunks),
        ) else {
            return Ok(None);
        };
        if taken.is_empty() {
            return Err(Declined::Narrow);
        }
        Ok(Some((
            taken.iter().map(|(at, _)| order[*at].seat).collect(),
            steps.iter().map(|step| step.seat).collect(),
        )))
    }

    /// **The planner's words are the old inline composition's** (S6-1b's proof beside the driver's pinned digests): over
    /// 20,000 random ready sets, the packed road takes the same seats in the same order, and the mixed road the same
    /// chunks and steps, or the same decline; a word's chunks name their seats' places in `prompts`.
    ///
    /// **Mutation (run).** Let a held seat ride (drop the `held` filter in `Ready::chunks`): the words differ and this fails.
    #[test]
    fn planner_words_equal_the_old_inline_composition() {
        let mut draw = Draw(0x9e37_79b9_7f4a_7c15);
        let (mut packed, mut mixed, mut declined) = (0, 0, 0);
        for _ in 0..20_000 {
            let world = world(&mut draw);
            let ready = world.ready();
            let most = [64, 64, 3][draw.below(3) as usize];
            let word = plan_prompt_call(&ready, &world.rules, Road::Packed, most);
            let seats: Vec<u32> = match word {
                Ok(Some(Word::Prompts { ref chunks })) => {
                    packed += 1;
                    for chunk in chunks {
                        assert_eq!(world.prompts[chunk.at].seat, chunk.seat);
                    }
                    chunks.iter().map(|chunk| chunk.seat).collect()
                }
                Ok(None) => Vec::new(),
                other => panic!("the packed road answered {other:?}"),
            };
            assert_eq!(seats, old_packed(&world, most));
            let word = plan_prompt_call(&ready, &world.rules, Road::Mixed, most);
            let answer = match word {
                Ok(Some(Word::Mixed { chunks, steps })) => {
                    mixed += 1;
                    Ok(Some((
                        chunks.iter().map(|chunk| chunk.seat).collect(),
                        steps.iter().map(|step| step.seat).collect(),
                    )))
                }
                Ok(None) => Ok(None),
                Err(reason) => {
                    declined += 1;
                    Err(reason)
                }
                Ok(Some(other)) => panic!("the mixed road answered {other:?}"),
            };
            assert_eq!(answer, old_mixed(&world, most));
        }
        assert!(
            packed > 1_000 && mixed > 1_000 && declined > 1_000,
            "{packed} {mixed} {declined}"
        );
    }

    /// **The planner never cuts a chunk off its grid** (the design note's first bits rule): a word names whole chunks of
    /// `prompts` (each a place holding a chunk, at most once), every one on the head's grid; a packed call's widths fit
    /// its limit and a mixed call's tokens and steps fit its pass.
    ///
    /// **Mutation (run).** Let a chunk of another grid ride in `pack_prompts`: a call holds two grids and this fails.
    #[test]
    fn the_planner_never_cuts_a_chunk_off_its_grid() {
        let mut draw = Draw(0x2545_f491_4f6c_dd1d);
        for _ in 0..20_000 {
            let world = world(&mut draw);
            let ready = world.ready();
            for road in [Road::Packed, Road::Mixed] {
                let (chunks, steps) = match plan_prompt_call(&ready, &world.rules, road, 64) {
                    Ok(Some(Word::Prompts { chunks })) => (chunks, 0),
                    Ok(Some(Word::Mixed { chunks, steps })) => (chunks, steps.len()),
                    _ => continue,
                };
                let whole: Vec<ChunkReady> = chunks
                    .iter()
                    .map(|chunk| world.prompts[chunk.at].chunk.expect("a named chunk"))
                    .collect();
                let mut places: Vec<usize> = chunks.iter().map(|chunk| chunk.at).collect();
                places.dedup();
                assert_eq!(places.len(), chunks.len(), "a chunk taken twice");
                let head = whole[0].grid;
                assert!(
                    whole.iter().all(|chunk| chunk.grid == head),
                    "a call off its head's grid"
                );
                if road == Road::Packed {
                    let limit = head.max(world.rules.prefill_call_rows);
                    let widths: usize = whole
                        .iter()
                        .map(|chunk| packed_width(chunk.tokens, head))
                        .sum();
                    assert!(chunks.len() == 1 || widths <= limit);
                } else {
                    let pass = world.rules.mixed.expect("a mixed row").pass_rows;
                    let tokens: usize = whole.iter().map(|chunk| chunk.tokens).sum();
                    assert!(tokens + steps <= pass, "{tokens} + {steps} past {pass}");
                }
            }
        }
    }

    /// **The planner never mixes where the rules refuse** (the design note's second bits rule): a row that declares no
    /// mixed rounds answers no mixed word whatever is ready, and a drafting seat keeps the round off the mixed road.
    ///
    /// **Mutation (run).** Mix whatever the row says (drop the `rules.mixed` test): a word comes back and this fails.
    #[test]
    fn the_planner_never_mixes_where_the_rules_refuse() {
        let mut draw = Draw(0x1234_5678_9abc_def1);
        for _ in 0..5_000 {
            let mut world = world(&mut draw);
            world.rules.mixed = None;
            assert_eq!(
                plan_prompt_call(&world.ready(), &world.rules, Road::Mixed, 64),
                Ok(None)
            );
        }
        let prompts = [PromptReady {
            seat: 0,
            chunk: Some(ChunkReady {
                tokens: 64,
                grid: 256,
                follows: false,
            }),
        }];
        let mut steps = [StepReady {
            seat: 1,
            token: 7,
            position: 9,
            drafts: true,
        }];
        let rules = BackendRules {
            mixed: Some(MixedRounds::whole(512)),
            ..BackendRules::UNBATCHED
        };
        let ready = Ready {
            steps: &steps,
            prompts: &prompts,
            held: &[],
        };
        assert_eq!(
            plan_prompt_call(&ready, &rules, Road::Mixed, 64),
            Err(Declined::Drafts)
        );
        steps[0].drafts = false;
        let ready = Ready {
            steps: &steps,
            prompts: &prompts,
            held: &[1],
        };
        assert_eq!(
            plan_prompt_call(&ready, &rules, Road::Mixed, 64),
            Ok(None),
            "a held step is no rider"
        );
    }

    /// **The decode-row mark is on the one-token deciding step rows of a mixed word, and nowhere else** (ABI 65): a
    /// mixed word marks every step it carries, each a single token at its seat's position; its chunks, a prompt's
    /// one-token last chunk among them, cross unmarked (they are no [`RidingRow`]); a packed word carries no step.
    ///
    /// **Mutation (run).** Mark no riding step (`decode_row: false`): the first assertion fails.
    #[test]
    fn the_decode_row_mark_is_only_on_a_mixed_words_step_rows() {
        let prompts = [
            PromptReady {
                seat: 0,
                chunk: Some(ChunkReady {
                    tokens: 1,
                    grid: 256,
                    follows: false,
                }),
            },
            PromptReady {
                seat: 2,
                chunk: Some(ChunkReady {
                    tokens: 100,
                    grid: 256,
                    follows: false,
                }),
            },
        ];
        let steps = [
            StepReady {
                seat: 1,
                token: 7,
                position: 9,
                drafts: false,
            },
            StepReady {
                seat: 3,
                token: 8,
                position: 40,
                drafts: false,
            },
        ];
        let rules = BackendRules {
            prefill_call_rows: 512,
            mixed: Some(MixedRounds::whole(512)),
            ..BackendRules::UNBATCHED
        };
        let ready = Ready {
            steps: &steps,
            prompts: &prompts,
            held: &[],
        };
        let Ok(Some(Word::Mixed {
            chunks,
            steps: rows,
        })) = plan_prompt_call(&ready, &rules, Road::Mixed, 64)
        else {
            panic!("a mixed word");
        };
        assert_eq!(
            rows,
            vec![
                RidingRow {
                    seat: 1,
                    token: 7,
                    position: 9,
                    decode_row: true
                },
                RidingRow {
                    seat: 3,
                    token: 8,
                    position: 40,
                    decode_row: true
                },
            ]
        );
        assert_eq!(
            chunks,
            vec![
                Chunk {
                    seat: 0,
                    at: 0,
                    rows: 1
                },
                Chunk {
                    seat: 2,
                    at: 1,
                    rows: 100
                }
            ],
            "the prompt's one-token last chunk rides as a chunk, unmarked"
        );
        assert!(matches!(
            plan_prompt_call(&ready, &rules, Road::Packed, 64),
            Ok(Some(Word::Prompts { .. }))
        ));
    }

    /// **The decode round's batch is the old offer's** (row 9): fewer than two steps is no batch; a refused offer still
    /// standing holds the batch back, one a refused seat left does not; a held seat is in no batch.
    ///
    /// **Mutation (run).** Drop the offer's test: the standing offer batches and the second assertion fails.
    #[test]
    fn the_decode_rounds_batch_is_the_old_offer() {
        let now = Instant::now();
        let later = now + Duration::from_millis(5);
        let step = |seat| StepReady {
            seat,
            token: 1,
            position: 2,
            drafts: false,
        };
        let steps = [step(1), step(2), step(3)];
        let ready = Ready {
            steps: &steps,
            prompts: &[],
            held: &[],
        };
        assert_eq!(
            plan_steps(&ready, None, now),
            Some(Word::Steps {
                seats: vec![1, 2, 3]
            })
        );
        let refused = |seats| {
            Some(RefusedOffer {
                retry_at: later,
                seats,
            })
        };
        assert_eq!(plan_steps(&ready, refused(&[1, 2]), now), None);
        assert!(plan_steps(&ready, refused(&[1, 4]), now).is_some());
        assert!(plan_steps(&ready, refused(&[1, 2]), later).is_some());
        let one = Ready {
            steps: &steps[..1],
            prompts: &[],
            held: &[],
        };
        assert_eq!(plan_steps(&one, None, now), None);
        let held = Ready {
            steps: &steps,
            prompts: &[],
            held: &[2],
        };
        assert_eq!(
            plan_steps(&held, None, now),
            Some(Word::Steps { seats: vec![1, 3] })
        );
    }

    /// The adapter executor's verify composition before S6-1c, transcribed as the oracle: the runs cut in order into
    /// calls of at most `most_rows` rows (a run never across two), refused wide past the calls a round makes or the runs
    /// a commit carries, then handed back where more runs of several tokens than the lanes ask.
    fn old_verify_cut(
        lengths: &[usize],
        bounds: VerifyBounds,
    ) -> Result<Vec<std::ops::Range<usize>>, VerifyDeclined> {
        let mut calls = Vec::new();
        let (mut start, mut rows) = (0, 0);
        for (index, length) in lengths.iter().enumerate() {
            if rows > 0 && rows + length > bounds.most_rows {
                calls.push(start..index);
                start = index;
                rows = 0;
            }
            rows += length;
        }
        if start < lengths.len() {
            calls.push(start..lengths.len());
        }
        if calls.len() > bounds.most_calls || lengths.len() > bounds.most_runs {
            return Err(VerifyDeclined::Wide {
                rows: lengths.iter().sum(),
                calls: calls.len(),
            });
        }
        if let Some(lanes) = bounds.lanes
            && lengths.iter().filter(|length| **length > 1).count() > lanes
        {
            return Err(VerifyDeclined::Lanes { lanes });
        }
        Ok(calls)
    }

    /// One random verify round: up to 80 runs of 1 to 17 rows (a few of 70, past a call), calls of 64 or 32 rows, one
    /// to three calls a round, a commit's 63 or 64 runs, and lanes of none, zero or up to 20.
    fn verify_round(draw: &mut Draw) -> (Vec<DraftedRun<u32>>, VerifyBounds) {
        let runs = (0..draw.below(81))
            .map(|seat| DraftedRun {
                seat: seat as u32 * 7 + 1,
                rows: match draw.below(40) {
                    0 => 70,
                    1..=15 => 1,
                    _ => 1 + draw.below(17) as usize,
                },
            })
            .collect();
        let bounds = VerifyBounds {
            most_rows: [64, 32][draw.below(2) as usize],
            most_calls: 1 + draw.below(3) as usize,
            most_runs: 63 + draw.below(2) as usize,
            lanes: match draw.below(4) {
                0 => None,
                1 => Some(0),
                _ => Some(draw.below(21) as usize),
            },
        };
        (runs, bounds)
    }

    /// **The verify word is the old composition** (S6-1c): over 20,000 random rounds, [`plan_verify`] answers the old
    /// adapter executor's calls run for run (each run its seat, its place and its rows), or the same refusal.
    ///
    /// **Mutation (run).** Check the lanes before the wide refusal in `plan_verify`: a round both too wide and past its
    /// lanes answers `Lanes` and this fails.
    #[test]
    fn the_verify_word_is_the_old_composition() {
        let mut draw = Draw(0x5eed_1c0d_e5ca_1e01);
        let mut composed = 0;
        for _ in 0..20_000 {
            let (runs, bounds) = verify_round(&mut draw);
            let lengths: Vec<usize> = runs.iter().map(|run| run.rows).collect();
            let old = old_verify_cut(&lengths, bounds);
            match plan_verify(&runs, bounds) {
                Ok(Word::Verify { calls }) => {
                    composed += 1;
                    let ranges =
                        old.expect("the old composition refused a round the planner composed");
                    assert_eq!(calls.len(), ranges.len());
                    for (call, range) in calls.iter().zip(&ranges) {
                        let want: Vec<VerifyCallRun<u32>> = range
                            .clone()
                            .map(|at| VerifyCallRun {
                                seat: runs[at].seat,
                                at,
                                rows: runs[at].rows,
                            })
                            .collect();
                        assert_eq!(*call, want);
                    }
                }
                Ok(other) => panic!("a verify round answered {other:?}"),
                Err(declined) => assert_eq!(old, Err(declined)),
            }
        }
        assert!(
            composed > 1_000,
            "the rounds composed only {composed} words"
        );
    }

    /// **A verify call never passes its rows** (S6-1c): every call of a composed round holds at most `most_rows` rows,
    /// or one run alone wider than a call (never cut); every run is in exactly one call, in order.
    ///
    /// **Mutation (run).** Cut a call only past `most_rows + 1` rows in `verify_calls`: a call of 65 rows is composed
    /// and this fails.
    #[test]
    fn a_verify_call_never_passes_its_rows() {
        let mut draw = Draw(0x00c0_ffee_0bad_f00d);
        for _ in 0..20_000 {
            let (runs, mut bounds) = verify_round(&mut draw);
            bounds.most_calls = usize::MAX;
            bounds.most_runs = usize::MAX;
            bounds.lanes = None;
            let Ok(Word::Verify { calls }) = plan_verify(&runs, bounds) else {
                panic!("an unbounded round was refused");
            };
            let mut next = 0;
            for call in &calls {
                assert!(!call.is_empty(), "an empty call");
                let rows: usize = call.iter().map(|run| run.rows).sum();
                assert!(
                    rows <= bounds.most_rows || call.len() == 1,
                    "a call of {rows} rows over {} runs passes {}",
                    call.len(),
                    bounds.most_rows
                );
                for run in call {
                    assert_eq!(run.at, next, "a run out of order or taken twice");
                    next += 1;
                }
            }
            assert_eq!(next, runs.len(), "a run left out of every call");
        }
        let full = [
            DraftedRun {
                seat: 1_u32,
                rows: 64,
            },
            DraftedRun { seat: 2, rows: 1 },
        ];
        let bounds = VerifyBounds {
            most_rows: 64,
            most_calls: 2,
            most_runs: 64,
            lanes: None,
        };
        let Ok(Word::Verify { calls }) = plan_verify(&full, bounds) else {
            panic!("two calls were refused");
        };
        assert_eq!(calls.len(), 2, "64 rows and one more are two calls");
    }

    /// The executor's `gate_round` and `round_gate` before S6-1c, transcribed as the oracle: the speculating seats
    /// compete for the lanes ([`lane_holders`]), and the gate prices a seat holding none at zero.
    fn old_lanes_and_gate(
        ready: &[DraftReady<u32>],
        lanes: Option<usize>,
    ) -> (Option<Vec<u32>>, Vec<f64>, Vec<f64>) {
        let holders = lanes.filter(|lanes| *lanes > 0).and_then(|lanes| {
            let candidates: Vec<u32> = ready
                .iter()
                .filter(|seat| seat.speculates)
                .map(|seat| seat.seat)
                .collect();
            let rate_of = |slot: u32| {
                ready
                    .iter()
                    .find(|seat| seat.seat == slot)
                    .map_or(0.0, |seat| seat.rate)
            };
            let trials_of = |slot: u32| {
                ready
                    .iter()
                    .find(|seat| seat.seat == slot)
                    .map_or(0.0, |seat| seat.trials)
            };
            let rates: Vec<f64> = candidates.iter().map(|slot| rate_of(*slot)).collect();
            let trials: Vec<f64> = candidates.iter().map(|slot| trials_of(*slot)).collect();
            super::lane_holders(&candidates, &rates, &trials, lanes)
        });
        let holds = |slot: u32| {
            holders
                .as_ref()
                .is_none_or(|holders| holders.contains(&slot))
        };
        let rates = ready
            .iter()
            .map(|seat| if holds(seat.seat) { seat.rate } else { 0.0 })
            .collect();
        let yields = ready.iter().map(|seat| seat.proposes).collect();
        (holders, rates, yields)
    }

    /// **A lane-held seat's runs are as before** (S6-1c): over 20,000 random rounds the lane holders
    /// ([`plan_verify_lanes`]) and the gate's rates and yields ([`verify_gate_inputs`]) are the old executor's; a seat
    /// that does not speculate never holds a lane, and one holding none is priced at zero; no lanes, zero lanes or no
    /// more seats than lanes limit nothing.
    ///
    /// **Mutation (run).** Let every seat compete in `plan_verify_lanes` (drop the `speculates` filter): a seat that
    /// does not speculate takes a lane and this fails.
    #[test]
    fn a_lane_held_seats_runs_are_as_before() {
        let mut draw = Draw(0x1a9e_5ea7_0000_0001);
        let mut limited = 0;
        for _ in 0..20_000 {
            let ready: Vec<DraftReady<u32>> = (0..draw.below(40))
                .map(|seat| DraftReady {
                    seat: seat as u32 + 100,
                    speculates: draw.below(5) > 0,
                    rate: draw.below(11) as f64 / 10.0,
                    trials: draw.below(4) as f64,
                    proposes: draw.below(101) as f64 / 100.0,
                })
                .collect();
            let lanes = match draw.below(4) {
                0 => None,
                1 => Some(0),
                _ => Some(draw.below(24) as usize),
            };
            let (old_holders, old_rates, old_yields) = old_lanes_and_gate(&ready, lanes);
            let holders = plan_verify_lanes(&ready, lanes);
            assert_eq!(holders, old_holders);
            let (rates, yields) = verify_gate_inputs(&ready, holders.as_deref());
            assert_eq!(rates, old_rates);
            assert_eq!(yields, old_yields);
            if let Some(holders) = &holders {
                limited += 1;
                assert_eq!(Some(holders.len()), lanes);
                for slot in holders {
                    let seat = ready
                        .iter()
                        .find(|seat| seat.seat == *slot)
                        .expect("a holder of the round");
                    assert!(
                        seat.speculates,
                        "a seat that does not speculate holds a lane"
                    );
                }
            }
        }
        assert!(limited > 1_000, "the lanes limited only {limited} rounds");
        let two = [
            DraftReady {
                seat: 1_u32,
                speculates: true,
                rate: 0.9,
                trials: 1.0,
                proposes: 1.0,
            },
            DraftReady {
                seat: 2,
                speculates: true,
                rate: 0.2,
                trials: 1.0,
                proposes: 0.5,
            },
        ];
        assert_eq!(plan_verify_lanes(&two, Some(1)), Some(vec![1]));
        assert_eq!(plan_verify_lanes(&two, Some(2)), None);
        assert_eq!(plan_verify_lanes(&two, Some(0)), None);
        assert_eq!(
            verify_gate_inputs(&two, Some(&[1])),
            (vec![0.9, 0.0], vec![1.0, 0.5])
        );
    }

    /// The executor's `request_draft_length` before S6-1c (its sweep instrument aside), transcribed as the oracle: the
    /// table's entry beside `live` requests, cut by the card's cost to the prefix the request's acceptance prices best.
    fn old_draft_length(
        table: &[usize],
        cost: Option<PassCost>,
        live: usize,
        context: u64,
        acceptance: f64,
    ) -> Option<usize> {
        let most = table
            .get(live.max(1) - 1)
            .copied()
            .filter(|rows| *rows >= 2)?;
        Some(match cost {
            Some(cost) => super::adaptive_verify_rows(most, acceptance, context, cost) - 1,
            None => most - 1,
        })
    }

    /// **Each seat's adaptive width is as before** (S6-1c): over 20,000 random requests (tables of up to eight entries,
    /// some under two rows, a cost or none, contexts to 160K, acceptance 0 to 1, live 0 to 10) [`verify_width`] less its
    /// first row is the old draft length; and on the sweep's fitted cost (the executor's
    /// `the_adaptive_verify_width_follows_the_requests_acceptance_and_length`) a 0.49 request at 32,647 positions
    /// verifies 4 of 12 rows, a 0.8 one at 8,192 all 12.
    ///
    /// **Mutation (run).** Price the width at the generation position instead of the whole context (pass `0` for
    /// `context` in `verify_width`): the 0.49 request at 32K verifies wider and this fails.
    #[test]
    fn each_seats_adaptive_width_is_as_before() {
        let mut draw = Draw(0x00ad_a971_7e00_0002);
        for _ in 0..20_000 {
            let rows: Vec<usize> = (0..draw.below(9))
                .map(|_| draw.below(17) as usize)
                .collect();
            let cost = (draw.below(3) > 0).then(|| PassCost {
                base_per_k: draw.below(30) as f64 / 10_000.0,
                row: draw.below(3) as f64 / 100.0,
                row_per_k: draw.below(10) as f64 / 10_000.0,
            });
            let live = draw.below(11) as usize;
            let context = draw.below(160_001);
            let acceptance = draw.below(1_001) as f64 / 1_000.0;
            let table = VerifyTable { rows: &rows, cost };
            assert_eq!(
                verify_width(&table, live, context, acceptance).map(|rows| rows - 1),
                old_draft_length(&rows, cost, live, context, acceptance)
            );
        }
        let pair = PassCost {
            base_per_k: 0.0013,
            row: 0.0066,
            row_per_k: 0.00139,
        };
        let table = VerifyTable {
            rows: &[12; 8],
            cost: Some(pair),
        };
        assert_eq!(verify_width(&table, 1, 32_647, 0.49), Some(4));
        assert_eq!(verify_width(&table, 1, 8_192, 0.8), Some(12));
        assert_eq!(
            verify_width(
                &VerifyTable {
                    rows: &[],
                    cost: Some(pair)
                },
                1,
                0,
                1.0
            ),
            None
        );
    }

    /// **A lone Gemma-shaped prompt is one word, and beside a decoding seat it stays one chunk a word** (ABI 72, the
    /// coordinator's test of 2026-12-04): a 2,048-token prompt cut at 512 crosses as one run of four chunks when nothing
    /// else is live, and as one chunk a word when a seat decodes or another prompt waits, so the decode gap never grows.
    ///
    /// **Mutation.** Dropping the `beside` clause, or the `alone` one: this fails.
    #[test]
    fn a_lone_gemma_prompt_is_one_word_and_beside_a_decode_one_chunk() {
        let rules = BackendRules {
            chunk_run: true,
            ..BackendRules::UNBATCHED
        };
        let prompt = PromptLeft {
            chunks: 4,
            tokens: 2_048,
            grid: 512,
            end: 2_048,
        };
        let fresh = ObservedCost::default();
        let hold = Duration::from_millis(50);
        assert_eq!(
            plan_chunk_run(&rules, prompt, (true, false), None, &fresh, hold),
            4
        );
        // beside a decoding seat, or another prompt waiting
        assert_eq!(
            plan_chunk_run(&rules, prompt, (true, true), None, &fresh, hold),
            1
        );
        // another prompt's chunk rides the call, or the round mixes
        assert_eq!(
            plan_chunk_run(&rules, prompt, (false, false), None, &fresh, hold),
            1
        );
        // a backend that declares no run
        assert_eq!(
            plan_chunk_run(
                &BackendRules::UNBATCHED,
                prompt,
                (true, false),
                None,
                &fresh,
                hold
            ),
            1
        );
        // one chunk left
        let last = PromptLeft {
            chunks: 1,
            tokens: 300,
            grid: 512,
            end: 2_348,
        };
        assert_eq!(
            plan_chunk_run(&rules, last, (true, false), None, &fresh, hold),
            1
        );
    }

    /// **A lone 32K prompt's slice ends after its run where the hold left plans no second run** (ABI 72, the NVIDIA 3090
    /// session's measure of 2026-12-12): 256-token chunks priced at 56 ms each, a run of eight leaves 52 ms of a 500 ms
    /// hold, which runs no two chunks, so the slice ends rather than run the ninth chunk alone; with 120 ms left a run of
    /// two still plans and the slice goes on; beside a decoder or a queued request, or with one chunk left, or with no
    /// run rule, nothing changes.
    ///
    /// **Mutation.** `run_ends_the_slice` answering `false`, or dropping its `beside` clause: this fails.
    #[test]
    fn a_lone_32k_prompts_slice_ends_after_its_run_rather_than_run_one_chunk() {
        let rules = BackendRules {
            chunk_run: true,
            ..BackendRules::UNBATCHED
        };
        let mut observed = ObservedCost::default();
        for _ in 0..8 {
            observed.observe(256, Duration::from_millis(56));
        }
        let left = PromptLeft {
            chunks: 120,
            tokens: 120 * 256,
            grid: 256,
            end: 32_768,
        };
        let short = Duration::from_millis(52);
        assert_eq!(
            plan_chunk_run(&rules, left, (true, false), None, &observed, short),
            1,
            "today's lone chunk"
        );
        assert!(run_ends_the_slice(
            &rules, left, false, None, &observed, short
        ));
        assert!(!run_ends_the_slice(
            &rules,
            left,
            false,
            None,
            &observed,
            Duration::from_millis(120)
        ));
        assert!(!run_ends_the_slice(
            &rules, left, true, None, &observed, short
        ));
        assert!(!run_ends_the_slice(
            &BackendRules::UNBATCHED,
            left,
            false,
            None,
            &observed,
            short
        ));
        let last = PromptLeft {
            chunks: 1,
            tokens: 256,
            grid: 256,
            end: 32_768,
        };
        assert!(!run_ends_the_slice(
            &rules, last, false, None, &observed, short
        ));
    }

    /// **A lone 32K prompt with nothing priced runs at most 2,048 tokens first** (ABI 72, the review of eda176125): no
    /// stated row and no chunk observed, a 32,768-token prompt cut at 512 plans a first run of four chunks; once a chunk is
    /// observed, the hold sets the run.
    ///
    /// **Mutation.** Drop [`CHUNK_RUN_UNPRICED_TOKENS`]'s cap: the first run is 64 chunks and this fails.
    #[test]
    fn a_lone_32k_prompt_with_nothing_priced_runs_at_most_2k_first() {
        let rules = BackendRules {
            chunk_run: true,
            ..BackendRules::UNBATCHED
        };
        let prompt = PromptLeft {
            chunks: 64,
            tokens: 32_768,
            grid: 512,
            end: 32_768,
        };
        let first = plan_chunk_run(
            &rules,
            prompt,
            (true, false),
            None,
            &ObservedCost::default(),
            Duration::from_millis(50),
        );
        assert!(first * 512 <= 2_048, "{first} chunks");
        assert_eq!(first, 4);
        // a chunk of 512 observed at 10 ms against a hold of 50 ms: five chunks
        let mut observed = ObservedCost::default();
        observed.observe(512, Duration::from_millis(10));
        assert_eq!(
            plan_chunk_run(
                &rules,
                prompt,
                (true, false),
                None,
                &observed,
                Duration::from_millis(50)
            ),
            5
        );
    }

    /// **A run fills the engine's wide word whatever the hold** ([`BackendRules::run_word`], series 1 of 2026-12-14): with
    /// a 4,096-row word, a lone 8,005-token prompt cut at 512 runs eight chunks first, unpriced or priced past the hold, and
    /// the rest (eight chunks of which the last is short) as the next run; past the word the hold sets the run again, and a
    /// row of no word is today's.
    ///
    /// **Mutation.** Drop the word from the hold's check: the priced first run is one chunk and this fails; drop it from
    /// the unpriced cap: the first run is four chunks and this fails.
    #[test]
    fn a_run_fills_the_engines_wide_word_whatever_the_hold() {
        let rules = BackendRules {
            chunk_run: true,
            run_word: 4_096,
            ..BackendRules::UNBATCHED
        };
        let prompt = PromptLeft {
            chunks: 16,
            tokens: 8_005,
            grid: 512,
            end: 8_005,
        };
        let hold = Duration::from_millis(50);
        assert_eq!(
            plan_chunk_run(
                &rules,
                prompt,
                (true, false),
                None,
                &ObservedCost::default(),
                hold
            ),
            8
        );
        // a chunk of 512 observed at 40 ms: the hold of 50 ms holds one, the word eight
        let mut observed = ObservedCost::default();
        observed.observe(512, Duration::from_millis(40));
        assert_eq!(
            plan_chunk_run(&rules, prompt, (true, false), None, &observed, hold),
            8
        );
        let rest = PromptLeft {
            chunks: 8,
            tokens: 8_005 - 4_096,
            grid: 512,
            end: 8_005,
        };
        assert_eq!(
            plan_chunk_run(&rules, rest, (true, false), None, &observed, hold),
            8
        );
        // a run is one wide pass at most, however quick a chunk and long the hold: a word of 1,024 takes two chunks
        let mut quick = ObservedCost::default();
        quick.observe(512, Duration::from_millis(1));
        let narrow = BackendRules {
            run_word: 1_024,
            ..rules
        };
        assert_eq!(
            plan_chunk_run(
                &narrow,
                prompt,
                (true, false),
                None,
                &quick,
                Duration::from_secs(60)
            ),
            2
        );
        // a 4,608-token prompt (nine chunks) runs one word, never a wide pass and its rider: the last chunk is the next run
        let nine = PromptLeft {
            chunks: 9,
            tokens: 4_608,
            grid: 512,
            end: 4_608,
        };
        assert_eq!(
            plan_chunk_run(&rules, nine, (true, false), None, &quick, hold),
            8
        );
        // a word of 4,096 rides its one chunk left inside the word (a 4,000-token prompt of eight chunks, the last short)
        let short_rider = PromptLeft {
            chunks: 8,
            tokens: 4_000,
            grid: 512,
            end: 4_000,
        };
        assert_eq!(
            plan_chunk_run(&rules, short_rider, (true, false), None, &quick, hold),
            8
        );
        // no word: the hold alone, as before
        let unworded = BackendRules {
            run_word: 0,
            ..rules
        };
        assert_eq!(
            plan_chunk_run(&unworded, prompt, (true, false), None, &observed, hold),
            1
        );
        // a word past the ABI's run bound is clamped to it: chunks of 4,096, an unbounded word, 32 chunks of 131,072 tokens
        let unbounded = BackendRules {
            run_word: usize::MAX,
            ..rules
        };
        let long = PromptLeft {
            chunks: 64,
            tokens: 64 * 4_096,
            grid: 4_096,
            end: 64 * 4_096,
        };
        assert_eq!(
            plan_chunk_run(
                &unbounded,
                long,
                (true, false),
                None,
                &ObservedCost::default(),
                hold
            ),
            super::CHUNK_RUN_MOST_TOKENS / 4_096
        );
        // nothing beside or not alone: no run, word or not
        assert_eq!(
            plan_chunk_run(&rules, prompt, (true, true), None, &observed, hold),
            1
        );
    }

    /// **The one chunk a run would leave behind rides it** (the coordinator's rule of 2026-12-04, from the Mac's 2,049-token
    /// prompt, whose last token crossed as a word of one row): with nothing priced, a lone 2,049-token prompt cut at 512 is
    /// one run of five chunks, and a 2,600-token one runs four chunks and leaves the rest (two chunks) for the next word;
    /// a priced run cut by the hold takes the one chunk past it the same way.
    ///
    /// **Mutation.** Drop the rule: the 2,049-token prompt runs four chunks and this fails.
    #[test]
    fn the_one_chunk_a_run_would_leave_behind_rides_it() {
        let rules = BackendRules {
            chunk_run: true,
            ..BackendRules::UNBATCHED
        };
        let lone = |tokens: usize| PromptLeft {
            chunks: tokens.div_ceil(512),
            tokens,
            grid: 512,
            end: tokens as u64,
        };
        let fresh = ObservedCost::default();
        let hold = Duration::from_millis(50);
        assert_eq!(
            plan_chunk_run(&rules, lone(2_049), (true, false), None, &fresh, hold),
            5
        );
        assert_eq!(
            plan_chunk_run(&rules, lone(2_600), (true, false), None, &fresh, hold),
            4
        );
        // priced: a chunk of 512 at 10 ms against a hold of 50 ms runs five; a sixth and last chunk rides it
        let mut observed = ObservedCost::default();
        observed.observe(512, Duration::from_millis(10));
        assert_eq!(
            plan_chunk_run(&rules, lone(6 * 512), (true, false), None, &observed, hold),
            6
        );
        assert_eq!(
            plan_chunk_run(&rules, lone(7 * 512), (true, false), None, &observed, hold),
            5
        );
    }

    /// **A run is held to the word's bounds and to the slice's hold** (ABI 72): 65 chunks left run 64; 17 chunks of
    /// 8,192 tokens run 16 (2^17 tokens); and once the slice has observed a chunk's cost, the run is the prefix whose
    /// cost fits what the hold has left, at least one chunk.
    #[test]
    fn a_chunk_run_is_held_to_its_bounds_and_the_hold() {
        let rules = BackendRules {
            chunk_run: true,
            ..BackendRules::UNBATCHED
        };
        // a chunk observed so cheap that the hold admits every prefix: only the word's bounds cut the run
        let mut fresh = ObservedCost::default();
        fresh.observe(512, Duration::from_nanos(1));
        let hold = Duration::from_secs(10);
        let many = PromptLeft {
            chunks: 65,
            tokens: 65 * 512,
            grid: 512,
            end: 65 * 512,
        };
        assert_eq!(
            plan_chunk_run(&rules, many, (true, false), None, &fresh, hold),
            CHUNK_RUN_MOST_CHUNKS
        );
        let wide = PromptLeft {
            chunks: 17,
            tokens: 17 * 8_192,
            grid: 8_192,
            end: 17 * 8_192,
        };
        assert_eq!(
            plan_chunk_run(&rules, wide, (true, false), None, &fresh, hold),
            16
        );
        // a chunk of 512 observed at 10 ms: a hold of 25 ms left takes two chunks, one of 5 ms still one
        let mut observed = ObservedCost::default();
        observed.observe(512, Duration::from_millis(10));
        let prompt = PromptLeft {
            chunks: 8,
            tokens: 8 * 512,
            grid: 512,
            end: 8 * 512,
        };
        assert_eq!(
            plan_chunk_run(
                &rules,
                prompt,
                (true, false),
                None,
                &observed,
                Duration::from_millis(25)
            ),
            2
        );
        assert_eq!(
            plan_chunk_run(
                &rules,
                prompt,
                (true, false),
                None,
                &observed,
                Duration::from_millis(5)
            ),
            1
        );
    }

    /// **While decoders wait a packed call carries what the cut budget writes** (the coordinator's rule of 2026-12-10):
    /// a 15 ms round offers the 24 ms floor, which at 0.3 ms a token writes 80 rows; a 100 ms round offers 60 ms, 200
    /// rows; never past the backend's own call rows, and nothing before a chunk was observed (the call's first chunk
    /// goes whatever the rows).
    ///
    /// **Mutation caught.** Answering the call rows while decoders wait, or pricing at the longest chunk instead of the
    /// fastest rate, moves a figure.
    #[test]
    fn a_packed_call_beside_decoders_carries_what_the_cut_budget_writes() {
        let rules = BackendRules {
            prefill_call_rows: 2_048,
            ..BackendRules::UNBATCHED
        };
        let gap = Duration::from_millis(250);
        let mut cost = ObservedCost::default();
        assert_eq!(
            packed_rows_while_decoders_wait(&rules, &cost, (gap, Duration::from_millis(15)), None),
            0
        );
        cost.observe(512, Duration::from_micros(153_600));
        cost.observe(100, Duration::from_millis(60));
        assert_eq!(CUT_FLOOR, Duration::from_millis(24));
        assert_eq!(
            packed_rows_while_decoders_wait(&rules, &cost, (gap, Duration::from_millis(15)), None),
            80
        );
        assert_eq!(
            packed_rows_while_decoders_wait(&rules, &cost, (gap, Duration::from_millis(100)), None),
            200
        );
        let narrow = BackendRules {
            prefill_call_rows: 64,
            ..rules
        };
        assert_eq!(
            packed_rows_while_decoders_wait(
                &narrow,
                &cost,
                (gap, Duration::from_millis(100)),
                None
            ),
            64
        );
        // the call's first chunk goes whatever the rows: a 512-row chunk under 80 rows is still a call
        let ready = [Some(ChunkReady {
            tokens: 512,
            grid: 512,
            follows: false,
        })];
        assert_eq!(pack_prompts(ready, 80, 8), vec![0]);
    }

    /// **A packed call the backend cuts carries one chunk of every waiting seat the cut pass takes** (ABI 82,
    /// ADR-0013 amendment of 2026-12-11 on a packed call's cut): where the backend states it cuts packed calls, a call
    /// beside decoders carries the backend's call rows whatever the budget writes and whatever its prompts' lengths (four
    /// 512-row chunks of a 2,048-row call), at most the cut's runs, none shorter than its least rows; a head shorter than
    /// that goes alone. A backend that cuts lone chunks only keeps the cap of what the budget writes (80 rows at 0.3 ms a
    /// token beside a 15 ms round).
    ///
    /// **Mutation caught.** Ignoring `packed_cut` caps the cut call at 80 rows; packing past the cut's runs, or a chunk
    /// under its least rows beside others, offers a call the backend would run whole; ignoring its seats packs six.
    /// **A packed call the backend cuts is offered what the decode gap leaves** (ABI 82): 250 ms less the time since
    /// the decoders' offer and a first segment's start, never under the floor while rounds are short.
    ///
    /// **Mutation caught.** The round-share budget (`cut_budget`) answers 24 ms here, a layer a segment.
    #[test]
    fn a_packed_cut_is_offered_what_the_decode_gap_leaves() {
        let ms = Duration::from_millis;
        assert_eq!(fresh(ms(250), ms(18)).budget(ms(0), ms(0)), 250);
        assert_eq!(fresh(ms(250), ms(18)).budget(ms(100), ms(0)), 150);
        assert_eq!(fresh(ms(250), ms(18)).budget(ms(0), ms(80)), 170);
        assert_eq!(
            fresh(ms(250), ms(18)).budget(ms(240), ms(0)),
            u16::try_from(CUT_FLOOR.as_millis()).expect("a floor in ms")
        );
    }

    /// **Right after a round a packed call gets the gap less that one round, and beside long rounds no less than a long
    /// prompt's chunk** ([`super::cut_share`]): a round of 78 ms beside a gap of 125 ms leaves the gap's rest, one of 90 ms
    /// leaves less than its share and gets the share, and one past the gap gets its share up to the gap.
    ///
    /// **Mutation caught.** Taking the round off again answers 214 in the first line; the floor of 24 ms in place of the
    /// share answers 35 at a round of 90 ms and 24 in the last two lines; a share without its cap answers 150 in the last.
    #[test]
    fn a_packed_cut_beside_long_rounds_is_offered_a_rounds_share() {
        let ms = Duration::from_millis;
        let after = |gap, round| {
            let budget = fresh(ms(gap), ms(round)).budget(ms(round), ms(0));
            assert!(budget >= super::cut_budget(ms(gap), ms(round)));
            budget
        };
        assert_eq!(after(250, 18), 232);
        assert_eq!(after(250, 80), 170);
        assert_eq!(after(250, 100), 150);
        assert_eq!(after(125, 40), 85);
        assert_eq!(after(125, 68), 57);
        assert_eq!(after(125, 78), 47);
        assert_eq!(after(125, 90), 54);
        assert_eq!(after(125, 205), 123);
        assert_eq!(after(125, 250), 125);
    }

    /// **Two calls of one gap share one round's share** (TF-P02-142): beside rounds of 90 ms the gap of 125 ms leaves
    /// less than the share of 54, so a call behind one of 20 ms gets 34, and behind one of 40 ms the decoders go first.
    /// Beside short rounds the gap itself is longer than the share, and the time since the offer holds the first call.
    /// What a gap leaves of its share is the next one's, up to the floor.
    ///
    /// **Mutation caught.** Offering the share whole again answers 54 behind both calls; making the first call of a gap
    /// wait too writes no prompt beside a round past the gap; owing without a bound owes 34 behind 20 ms; reading
    /// [`CUT_SHARE_PERCENT`] for the target's own percent answers 60 for 85.
    #[test]
    fn a_gap_holds_one_share() {
        let ms = Duration::from_millis;
        let share = |round, written, owed| super::GapShare {
            written: ms(written),
            owed: ms(owed),
            ..fresh(ms(125), ms(round))
        };
        let after = |round, written, owed| {
            let (own, since) = (share(round, written, owed), ms(round + written));
            (own.budget(since, ms(0)), own.is_spent(since, ms(0)))
        };
        assert_eq!(after(90, 0, 0), (54, false));
        assert_eq!(after(90, 20, 0), (34, false));
        assert_eq!(after(90, 30, 0), (24, false));
        assert!(after(90, 31, 0).1 && after(90, 40, 0).1 && after(90, 60, 0).1);
        assert_eq!(after(90, 60, 0).0, 24, "no round was ready");
        assert_eq!(after(90, 0, 14), (68, false));
        assert_eq!(after(90, 40, 14), (28, false));
        assert_eq!(after(30, 40, 0), (55, false));
        assert!(after(30, 72, 0).1);
        assert_eq!(share(90, 40, 0).owes(), ms(14));
        assert_eq!(share(90, 60, 14).owes(), ms(8));
        assert_eq!(share(90, 20, 0).owes(), CUT_FLOOR);
        assert_eq!(share(90, 0, 14).owes(), ms(0), "no prompt ran");
        assert_eq!(share(30, 70, 0).owes(), ms(0), "the gap gave more");
        let most = super::GapShare {
            percent: 85,
            ..share(100, 0, 0)
        };
        assert_eq!(most.budget(ms(100), ms(0)), 85);
        for round in [1, 30, 78, 125, 400] {
            assert!(!after(round, 0, 0).1, "a round of {round} ms");
            assert!(after(round, 0, 0).0 >= 24);
        }
    }

    /// [`super::burst_lead`]: only where two prompts or more wait, none has started (or the head is the lead's own, going
    /// on), and the head's prompt is no longer than the row (zero none); a lone prompt, a started burst, a head past the
    /// row or no row packs as before. A row past the call's rows (AMD's) leads a head no call holds.
    ///
    /// **Mutation caught.** Dropping any of the five conditions, or bounding the head by the call rows, fails one line.
    #[test]
    fn a_bursts_head_leads_only_where_its_prompt_is_within_the_row() {
        let on = Some(super::PackedCut {
            runs: 8,
            least: 32,
            seats: 8,
            burst_lead: 4_096,
            led_whole: usize::MAX,
        });
        let off = on.map(|cut| super::PackedCut {
            burst_lead: 0,
            ..cut
        });
        let any = on.map(|cut| super::PackedCut {
            burst_lead: usize::MAX,
            ..cut
        });
        assert!(super::burst_lead(on, 8, false, 905));
        assert!(super::burst_lead(on, 2, false, 4_096));
        assert!(!super::burst_lead(on, 1, false, 905));
        assert!(!super::burst_lead(on, 8, true, 905));
        assert!(!super::burst_lead(on, 8, false, 4_097));
        assert!(!super::burst_lead(on, 8, false, 0));
        assert!(!super::burst_lead(off, 8, false, 905));
        assert!(!super::burst_lead(None, 8, false, 905));
        // a row past any call: a 64K head leads, a lone prompt still does not
        assert!(super::burst_lead(any, 8, false, 65_536));
        assert!(!super::burst_lead(any, 1, false, 65_536));
        // a head part-written alone still leads (its own chunks start nothing); another seat's chunk or decode ends it
        assert!(super::burst_lead(on, 8, false, 1_024));
        assert!(!super::burst_lead(on, 8, true, 1_024));
    }

    /// **A led burst rides whole up to its row and not a token past it** ([`super::led_burst_rides_whole`], AMD's
    /// 16,384): a rest at the row rides, one token past it keeps the gap; no packed cut rides nothing, and a row of
    /// `usize::MAX` (the Apple GPU's) holds any rest.
    ///
    /// **Mutation caught.** `<` for `<=` fails the exact row; `>=` or a dropped bound fails the token past it.
    #[test]
    fn a_led_burst_rides_whole_to_its_row_and_not_a_token_past() {
        let amd = Some(super::PackedCut {
            runs: 8,
            least: 32,
            seats: 8,
            burst_lead: usize::MAX,
            led_whole: 16_384,
        });
        assert!(super::led_burst_rides_whole(amd, 0));
        assert!(super::led_burst_rides_whole(amd, 16_384));
        assert!(!super::led_burst_rides_whole(amd, 16_385));
        assert!(!super::led_burst_rides_whole(None, 0));
        let apple = amd.map(|cut| super::PackedCut {
            led_whole: usize::MAX,
            ..cut
        });
        assert!(super::led_burst_rides_whole(apple, usize::MAX));
    }

    #[test]
    fn a_packed_call_the_backend_cuts_carries_its_call_rows_beside_decoders() {
        let cut = super::PackedCut {
            runs: 4,
            least: 32,
            seats: 4,
            burst_lead: 0,
            led_whole: usize::MAX,
        };
        let rules = BackendRules {
            prefill_call_rows: 2_048,
            prompt_cut: Some(super::CUT_PROMPT_PAST),
            packed_cut: Some(cut),
            ..BackendRules::UNBATCHED
        };
        let wait = (Duration::from_millis(250), Duration::from_millis(15));
        let mut cost = ObservedCost::default();
        cost.observe(512, Duration::from_micros(153_600));
        assert_eq!(
            packed_rows_while_decoders_wait(&rules, &cost, wait, None),
            2_048
        );
        // before any chunk was observed too: the call is cut, not priced
        assert_eq!(
            packed_rows_while_decoders_wait(&rules, &ObservedCost::default(), wait, None),
            2_048
        );
        // a backend that cuts lone chunks only: capped as before
        let lone_only = BackendRules {
            packed_cut: None,
            ..rules
        };
        assert_eq!(
            packed_rows_while_decoders_wait(&lone_only, &cost, wait, None),
            80
        );
        let chunk = |tokens: usize| {
            Some(ChunkReady {
                tokens,
                grid: 512,
                follows: false,
            })
        };
        // four 512-row chunks of six seats fill the call
        assert_eq!(
            pack_cut_prompts([chunk(512); 6], 2_048, 64, cut),
            vec![0, 1, 2, 3]
        );
        // short last chunks: at most the cut's four runs, never one under its least rows (where `pack_prompts` takes six)
        let tails = [
            chunk(512),
            chunk(20),
            chunk(300),
            chunk(100),
            chunk(64),
            chunk(40),
        ];
        assert_eq!(pack_prompts(tails, 2_048, 64).len(), 6);
        assert_eq!(pack_cut_prompts(tails, 2_048, 64, cut), vec![0, 2, 3, 4]);
        // a head under the least rows goes alone
        assert_eq!(
            pack_cut_prompts([chunk(20), chunk(512), chunk(512)], 2_048, 64, cut),
            vec![0]
        );
        // a row of two seats: the order's first two seats' chunks, whatever room the call leaves
        let two = super::PackedCut { seats: 2, ..cut };
        assert_eq!(
            pack_cut_prompts([chunk(512); 6], 2_048, 64, two),
            vec![0, 1]
        );
        assert_eq!(pack_cut_prompts(tails, 2_048, 64, two), vec![0, 2]);
        // the planner's packed road packs so where the rules state the cut
        let ready: Vec<PromptReady<u32>> = tails
            .iter()
            .enumerate()
            .map(|(seat, chunk)| PromptReady {
                seat: seat as u32,
                chunk: *chunk,
            })
            .collect();
        let held: [u32; 0] = [];
        let word = plan_prompt_call(
            &Ready {
                steps: &[],
                prompts: &ready,
                held: &held,
            },
            &rules,
            Road::Packed,
            64,
        );
        assert!(
            matches!(word, Ok(Some(Word::Prompts { ref chunks })) if chunks.len() == 4),
            "{word:?}"
        );
    }

    /// **A round is priced by its rows** (TF-P02-142): by its own price, by the nearest larger one, and past every round seen
    /// by the line through the smallest and the largest. Fewer rows cost less again at once.
    ///
    /// **Mutation caught.** Taking the nearest smaller price answers 19 for 9 rows; a line without its bound answers 159 for
    /// 32 rows behind 1 and 2.
    #[test]
    fn a_round_is_priced_by_its_rows() {
        let ms = Duration::from_millis;
        let mut prices = super::RowPrices::default();
        assert_eq!((prices.of(1), prices.growth(1, 17)), (None, ms(0)));
        prices.told(1, ms(19));
        assert_eq!(
            [1, 2, 17].map(|rows| prices.of(rows)),
            [19, 38, 38].map(|at| Some(ms(at)))
        );
        prices.told(17, ms(35));
        assert_eq!(
            [1, 9, 17].map(|rows| prices.of(rows)),
            [19, 35, 35].map(|at| Some(ms(at)))
        );
        assert_eq!(prices.of(33), Some(ms(51)));
        assert_eq!(
            (prices.growth(1, 17), prices.growth(17, 1)),
            (ms(16), ms(0))
        );
        prices.told(17, ms(43));
        assert_eq!(prices.of(17), Some(ms(37)));
        let mut close = super::RowPrices::default();
        close.told(1, ms(9));
        close.told(2, ms(14));
        assert_eq!(close.of(32), Some(ms(14 + 5 * 30)));
        close.told(2, ms(34));
        assert_eq!(close.of(2), Some(ms(19)));
        assert_eq!(close.of(4), Some(ms(38)), "a row costs no more than it did");
        // 1 row costs 9 and 2 rows 19: 3 rows cost no less than 2
        let over = |rows, spent| close.over_before(rows, ms(spent));
        assert_eq!([over(1, 2), over(3, 2)], [Some(ms(7)), Some(ms(17))]);
        assert_eq!([over(1, 3), over(2, 5), over(0, 0)], [None; 3]);
    }
}
