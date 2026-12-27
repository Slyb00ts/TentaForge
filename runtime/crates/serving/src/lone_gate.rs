//! **A lone request's draft judged by time** (2026-12-09): the round gate prices a round of several seats from measured
//! plain and verify rounds at their seat count, and a lone request decided its draft from the card's stated cost model
//! alone, which knows the request's length only through a fixed row. A 112K request on Gemma 4 31B (R9700) drafted at 2.01
//! tokens a round where one verify round cost 2.16 plain steps, and decoded 7 % slower than without its drafter.
//!
//! This gate reads what the request's own rounds measured, at its own length: its verify rounds' seconds over the tokens
//! they committed (a ratio of decayed sums, never a mean of each round's ratio: a round that commits one token reads 1.5
//! plain steps a token and one that commits ten reads a sixth, and the mean of the two is no price of either; the GB10's
//! Gemma 4 31B opened a code answer at 1, 1, 3, 1, 1, 2, 2, 5 tokens a round of 134 ms, a mean of 89 ms a token against a
//! plain step's 88 that held it plain from its 35th position at 12 tokens a second, where the sums read 61 ms and the
//! request decodes at 40), against a plain step's seconds. A request alone drafts as before for [`LONE_FIRST_VERIFY_ROUNDS`] warm
//! verify rounds, then keeps drafting only while a committed token of a verify round costs less than a plain step: one
//! measured at its length (within [`LONE_PLAIN_REACH`]'s eighth), or any measured at a shorter length (a plain step costs
//! no less at a longer one), else [`LONE_PLAIN_ROUNDS`] plain steps taken to measure one. A request judged plain probes
//! again after [`LONE_REPROBE_PLAIN`] plain steps until its rounds say for sure that it loses ([`LONE_LET_GO_SURE`]), each probe judged afresh on its own
//! rounds: before a seat that asks no draft may chain its greedy steps (`tenta_pool_runtime::draft_contexts::DRAFT_BLOCK`
//! passes without an ask; a chained block drafts nothing until it ends, and the block that starts there would end only at
//! the drafter's idle passes, `DRAFTER_IDLE_PASSES`, where its context is let go), so the probe drafts from a context that
//! holds every position. Past its last probe it stays plain to its end, its steps chained. A later request is judged afresh; the drafter's side keeps the length where a lone
//! request stopped drafting (`tenta_pool_runtime::draft_contexts::LongVerdict`) and builds no context for a prompt past
//! it, but one in `tenta_pool_runtime::draft_contexts::LONG_PROBE_REQUESTS`, which is how long content that drafts
//! well wins it back.
//!
//! How the others decide: vLLM's dynamic speculative decoding reads a static table of concurrency ranges to draft
//! lengths; SGLang's `--speculative-adaptive` follows an average of accepted lengths per batch-size range (steps about
//! one past it, in tiers 1, 3 and 7); llama.cpp stops a draft where the drafter's top token falls under `--draft-p-min`.
//! None of them reads time or the request's length: a draft that is accepted as often at 112K as at 2K is kept by all
//! three, though its verify costs more there.

/// **A round a request ran alone, as the executor measured it** (`ModelStepExecutor::last_lone_round`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LoneRoundSample {
    /// The dispatch that opened the round: each is read once.
    pub(crate) dispatch: u64,
    /// Whether it verified a draft.
    pub(crate) verify: bool,
    /// Whether a verify round was warm (its draft made a pass ahead, as drafting rounds after the first are).
    pub(crate) warm: bool,
    /// Tokens its commits kept (a plain step's one).
    pub(crate) committed: u64,
    /// Its seconds, as recorded in the cost fits.
    pub(crate) seconds: f64,
    /// What the same round costs behind another verify round, where it was not and that was measured
    /// (`VerifyRoundSample::followed`).
    pub(crate) followed: Option<f64>,
    /// **Whether a plain step rode the road a request let go takes** (2026-12-15): the chained greedy step where seats
    /// cannot rewind, any plain step where they rewind. A measure prices the request's plain step by such steps; an
    /// unchained step (the step leaving the chain, 14.7 ms on the R9700 pair against 7.4) only where none came.
    pub(crate) chained: bool,
    /// **Whether the step may have fed the drafter** (the executor's record, `LonePlainSample::fed`; the review of
    /// b4578eb5f, its High 1): a request let go stops feeding, so only a step that fed nothing sets the plain price kept
    /// across requests ([`LoneGate`]'s floor).
    pub(crate) fed: bool,
    /// The request's length when the sample was read (one round after it ran).
    pub(crate) length: u64,
}

/// Warm verify rounds measured before the first plain step is taken to judge them.
pub(crate) const LONE_FIRST_VERIFY_ROUNDS: u32 = 3;
/// Plain steps a measure of the plain price takes.
pub(crate) const LONE_PLAIN_ROUNDS: u32 = 2;
/// **Plain steps a measure takes before it reads one, on a model whose seats cannot rewind** (2026-12-11): there the
/// first plain step after a verify round carries that round's commit (a recurrent seat's commit replays its kept rows on
/// the device), and the first steps of a chain (a measure's steps ride it where the seat's executor chains,
/// [`LoneGate::plain_run`]) start it. Qwen4-35B-A3B on one R9700 read 11.1 ms for that step and 9.5 for the next, so a
/// measure of two read 10.3 ms where a plain step of the request chained costs 8.6, and its prose answer drafted at 109
/// t/s against 116 with speculation off.
///
/// **A model whose seats rewind passes over none** (the 3090's bisect, 2026-12-11): its commit replays nothing and its
/// steps do not chain, so the step after a verify is an ordinary plain step, and the extra step a measure took, with
/// the lower price it read, re-measured a Gemma 4 31B code answer on a pair of sm_86 cards every eighth of its length:
/// 31 to 33 plain steps over 512 tokens where it took 7, 139.7 t/s against 148.2.
pub(crate) const LONE_PLAIN_SKIP: u32 = 1;
/// **A plain price holds while the request is within an eighth of the length it was measured at** (a plain step's
/// cost grows with the length its attention reads).
pub(crate) const LONE_PLAIN_REACH: u64 = 8;
/// **The least reach of a plain price, in positions** (2026-12-17): a measure reads every step it asked for, one round
/// late, so it ends some positions past the length it was asked at; an eighth of a short request is fewer, and the price
/// would be stale as it is read.
pub(crate) const LONE_PLAIN_REACH_LEAST: u64 = 16;
/// **Warm verify rounds a loss under [`LONE_CLEAR_LOSS`] is judged on**: a draft's acceptance comes in runs and settles only after
/// the answer's opening. A 2K request of Gemma 4 31B whose verify rounds cost 22 ms a token against a plain step of 34 ms
/// read 37 ms over four rounds of a decay of 0.75, and was held plain to its end (31.8 against 43.5 tokens a second);
/// the same model's code answer accepted 1 of 15, then 0, 0, 2, 0 drafted tokens over its first five verify rounds on
/// one 3090 and climbed from its tenth position, and a loss judged at once on three rounds held it plain from its 35th
/// (2026-12-10, both on the GB10 and sm_86).
pub(crate) const LONE_JUDGE_ROUNDS: u32 = 8;
/// **A loss judged on the first warm verify rounds** ([`LONE_FIRST_VERIFY_ROUNDS`], 2026-12-17): where a committed
/// token of them costs this much over a plain step, the request is held at once and its probes take it back if its
/// acceptance turns. Gemma 4 12B's 2K and 9K summaries on one sm_86 card drafted 1.62 and 1.38 tokens a round, 17 and
/// 22 ms a token against plain steps of 12.6 and 14.0, and lost 18 and 25 % over [`LONE_JUDGE_ROUNDS`] rounds; the 31B's
/// 2K request held at 37 ms against 34 (a tenth over) and the GB10's slow start, which pays by its sums from its third
/// warm round, stay under it.
pub(crate) const LONE_CLEAR_LOSS: f64 = 1.25;
/// The weight of the older samples against one new: nearly the mean of the run.
const LONE_DECAY: f64 = 0.98;
/// **Plain steps a request judged plain takes before it probes again**: with the step that judged it, a plain price's
/// measure before that and the one pass a chain runs ahead, under the passes after which a seat that asks nothing may
/// chain its greedy steps ([`tenta_pool_runtime::draft_contexts::DRAFT_BLOCK`]): a probe inside a chained block would
/// draft only after it, past the drafter's idle passes, from no context (the review of `366c14f56`).
pub(crate) const LONE_REPROBE_PLAIN: u32 = 8;
/// **Probes a request judged plain takes at most**: a loss judged again on its own rounds is the content's, and the
/// request stays plain to its end.
pub(crate) const LONE_REPROBES: u32 = 2;
/// **The late probes of a long request** (2026-12-15): past its [`LONE_REPROBES`] early probes, a request at least
/// [`LONE_LATE_LEAST`] positions long probes again this many plain steps after its
/// last draft, once at each wait. A long answer's acceptance turns late (Qwen4-35B-A3B's 32K answer on the R9700 pair,
/// drafted to its end, accepted 9 and 16 drafts in its first 64 positions and 20 to 29 in each 32 after them,
/// `evidence/TF-P02-140/amd-qwen4-lone-gate-20261215.md`), past the drafter's idle passes; the drafter keeps such a seat's
/// rows behind its context (`tenta_pool_runtime::draft_contexts::ParkedLane`, [`PARKED_ROWS`] of them) and catches up
/// before the probe drafts, so the probe drafts from the context a seat fed throughout would hold. Until its late probes
/// are spent such a request is not let go (it is held plain, its steps chained).
///
/// [`PARKED_ROWS`]: tenta_pool_runtime::draft_contexts::PARKED_ROWS
pub(crate) const LONE_LATE_WAITS: [u32; 2] = [64, 128];
const _: () = assert!(
    LONE_LATE_WAITS[1] as usize
        <= tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize
            + tenta_pool_runtime::draft_contexts::PARKED_ROWS
);
/// **A late acceptance probe is a burst of two probes [`LONE_REPROBE_PLAIN`] positions apart, each judged on its first
/// round; the time gate's late probe is one** (the coordinator's decision of 2026-12-15): a long answer's acceptance
/// turns in a run whose first round may still be poor. On the R9700 pair the 32K answer's late probe lost and the
/// acceptance probe 8 positions after it caught the answer's turn, from which it drafted to its end (`1184782df`); with
/// one probe a late wait it stayed plain, 121.0 to 123.8 t/s against 160.1 to 160.2. A burst on the time gate's late
/// probes too lost 2.4 % on a 6K prose answer and 1.9 % at 128K against one probe there
/// (`evidence/TF-P02-140/amd-qwen4-late-probes-first-20261215.md`). The bound counts bursts and time probes alike:
/// [`LONE_LATE_WAITS`]' two a request, of either kind.
pub(crate) const LONE_LATE_BURST: u32 = 2;

/// **What the probes of a request held plain may cost it, as a share of its plain steps**, where each token of a draft costs
/// the drafter a pass and a held seat's rows are kept for it ([`LoneGate::set_paid_probes`]): a probe that lost is paid back
/// by the plain steps behind it before the next one runs, however long the request is, so a request probes to its end and
/// no kind of text loses more than this. Its text turns more than once: a code answer of 1,193 tokens on NemoChonk Nano stood
/// plain over its last 701 behind two early probes, where the rounds before them had cost 11.5 ms a token against a plain
/// step's 14.7 (`evidence/TF-P02-142/several-seats-20261223.md`).
pub(crate) const LONE_PROBE_SHARE: f64 = 0.01;
/// **The most plain steps a lost probe is paid back over**: a round a neighbour of the process held up reads as a loss no
/// probe has.
pub(crate) const LONE_PROBE_WAIT_MOST: u32 = 256;

/// **The least length that takes the late probes** ([`LONE_LATE_WAITS`], the coordinator's decision of 2026-12-15): on
/// the R9700 pair the 32K answer (a 32,594-token prompt, under the 32,768 first tried) gains 7.6 to 7.9 % over drafter
/// off and an 8K answer 5.1 %, texts byte-equal (`evidence/TF-P02-140/amd-qwen4-parked-drafter-20261215.md`); a 1K
/// prompt is below it.
pub(crate) const LONE_LATE_LEAST: u64 = 4_096;
/// **Whether a request `length` positions long takes the late probes** ([`LONE_LATE_WAITS`], [`LONE_LATE_LEAST`]).
pub(crate) const fn lone_long(length: u64) -> bool {
    length >= LONE_LATE_LEAST
}
const _: () = assert!(
    ((1 + LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS + LONE_REPROBE_PLAIN + 1) as usize)
        < tenta_pool_runtime::draft_contexts::DRAFT_BLOCK
);
/// **Plain steps a measure may take past the ones it asked for, while a sample it waits for is not yet read**
/// (2026-12-15): a round's sample is read only once the next round opens, so a measure that let the seat draft again at
/// its last asked step read the step that left the chain (the drafter fed again, 14.7 ms on the R9700 pair) as its plain
/// price: 8.6 and 8.7 ms measured became 11.7, kept as the floor, and a prose answer whose verify token cost 8.45 ms
/// drafted to its end at 118 t/s against 136 without. A measure keeps the seat plain (and chained) until its samples are
/// read, and where no chained step comes within these steps it reads the unchained steps it has, as before. A gate that
/// has never read a chained step takes no extra step (a backend that never chains a seat with a drafter attached: the
/// Apple GPU's hybrid engine, NVIDIA's Stream engine for 16 steps after an ask), so its measure is today's.
pub(crate) const LONE_MEASURE_EXTRA: u32 = 3;
/// **How sure a loss must be before the request is let go for good** (2026-12-27): its rounds' mean loss against plain steps,
/// in standard errors of that mean. At 1.25 a request that breaks even is taken for one that loses about once in ten looks.
/// Below it the request stays held and probes every [`LONE_REPROBE_PLAIN`] plain steps, however many probes that takes: each is
/// one more round of evidence, so a text that loses is soon let go and one near its break-even costs little either way.
///
/// It replaces a count (two probes, or one where a fed step cost more): Qwen4-35B-A3B on one M5 Max let go 8 of 17 answers,
/// 6 of them with rounds that had paid so far, one after 67 rounds of 2.75 tokens against a break-even of 2.18
/// (`evidence/TF-P02-142/a-lone-request-let-go-too-soon-20261227.md`, with the rule's replay over 167 recorded answers).
pub(crate) const LONE_LET_GO_SURE: f64 = 1.25;
/// **The least spread a round's gain is taken to have**, in plain steps squared: a few rounds that kept the same tokens
/// say little about the next.
const LONE_LEAST_SPREAD: f64 = 0.05;
/// Chained plain steps a run remembers, and how many of a kind their middle needs before it is a price
/// ([`PlainSteps`]).
const LONE_STEPS_KEPT: usize = 32;
const LONE_STEPS_LEAST: usize = 3;
/// **How much dearer than a plain step that fed nothing a fed one may be, for the fed price kept across requests**
/// ([`LoneGate`]'s `fed_floor`, 2026-12-15): a verify token pays without a measure where it costs less than the fed
/// price over this. A step that feeds the drafter costs the drafter's feed beside the plain step: 8.3 % on the R9700
/// pair at 32K (Qwen4-35B-A3B), about 10 % on the GB10 (Gemma 4 31B NVFP4, a 15 ms draft pass beside a 143 ms step).
pub(crate) const LONE_FED_FLOOR_OVER: f64 = 1.25;
/// **Lone requests a fed price kept across requests holds for** after the one that set or lowered it, before a request
/// measures again (2026-12-15): the price is the least a measure read, so a card whose plain step slowed is read afresh
/// within this many requests. A request counts once, at its run's first ask ([`LoneGate::open_run`]), however many
/// resets came before it; a measure that reads no lower price does not refresh it (the review of 83a1f0225, its
/// Medium 1).
pub(crate) const LONE_FED_FLOOR_RUNS: u32 = 32;

/// **The time gate of one request alone** (the module's doc). Reset whenever the live requests change, but for the last
/// sample read, the plain price that fed nothing at the length it was read at (a plain step costs no less at a longer
/// length, so a verify that pays against it pays without a plain step taken to measure), whether a chained step was ever
/// read, and the fed-over-unfed ratio.
#[derive(Clone, Debug, Default)]
pub(crate) struct LoneGate {
    /// The last sample read (kept by a reset: a new run never reads the old run's last round).
    seen: Option<u64>,
    /// **A new run's first ask is still to mark where it starts** ([`Self::open_run`]): set by a reset.
    run_unopened: bool,
    /// **The plain price kept across requests** and the length it was read at: only a chained step that fed nothing sets
    /// or lowers it (the review of b4578eb5f, its High 1).
    floor: Option<(u64, f64)>,
    /// **The plain price kept across requests from steps that fed the drafter** and the length it was read at, with the
    /// requests since it was set or lowered (kept by a reset, dropped past [`LONE_FED_FLOOR_RUNS`]; 2026-12-15). It
    /// stands only while no unfed price is known: a chained step that fed nothing drops it and no measure sets it again
    /// (the review of 83a1f0225, its High: a fed 15 ms kept beside a later unfed 8 ms let a 10 ms verify token draft
    /// at a loss for a whole request). On a
    /// backend whose measured steps all feed (NVIDIA's dense engine), no unfed floor is ever read, and every lone request
    /// measured its plain price afresh: two plain steps of 141 ms in a maths answer on the GB10 whose verify token cost
    /// 44 ms, 5 % of its decode. A verify token pays against it only under [`LONE_FED_FLOOR_OVER`]'s share, so a fed step
    /// never prices the let-go road as the unfed floor does (the review of b4578eb5f, its High 1).
    fed_floor: Option<(u64, f64)>,
    fed_floor_runs: u32,
    /// **This request's own plain price at the length its last measure read it**, fed or not (dropped by a reset): a
    /// floor within the request alone, so a request that drafts measures once and not at every eighth of its length
    /// (code on the R9700 pair fell from 336 to 305 t/s without it); never kept for the next request, whose steps may
    /// feed less.
    run_floor: Option<(u64, f64)>,
    /// **Whether a chained plain step was ever read** (kept by a reset): only then does a measure wait for one
    /// ([`LONE_MEASURE_EXTRA`]).
    chained_seen: bool,
    /// A plain step's seconds in the measure under way or last taken (decayed mean, its weight).
    plain: (f64, f64),
    /// The length the measure was asked at.
    plain_at: u64,
    /// Warm verify rounds' seconds and the tokens they committed (decayed sums: their ratio is a committed token's price).
    verify: (f64, f64),
    /// Warm verify rounds read in this run.
    verify_rounds: u32,
    /// Plain samples read since the last measure was asked, those it still waits for, and those it passes over first.
    plain_fresh: u32,
    measuring: u32,
    skipping: u32,
    /// Plain steps still to take for a measure.
    plain_wanted: u32,
    /// Plain steps the measure under way took past the ones it asked for ([`LONE_MEASURE_EXTRA`]).
    measure_extra: u32,
    /// The least unchained plain step the measure under way read, and how many it read: its price only where no
    /// chained step came ([`LONE_MEASURE_EXTRA`]); never the floor.
    measure_unchained: (f64, u32),
    /// This run's chained plain steps, and what its verify rounds say of the next one.
    steps: PlainSteps,
    evidence: RoundEvidence,
    /// **A chained step that fed the drafter over one that fed nothing, measured at comparable lengths** (kept by a
    /// reset): what a probe's held steps cost against the let-go road ([`Self::loses_for_sure`]).
    fed_ratio: Option<f64>,
    /// **The drafter answered a time probe with nothing** ([`Self::asked_in_vain`]): it holds no context of the request, and
    /// no early probe would teach the gate more.
    in_vain: bool,
    /// The length last asked of.
    length: u64,
    /// The length the last decision was made at, and what it was (a round is asked of more than once).
    decided: Option<(u64, bool)>,
    /// The request was judged: a committed token of its verify rounds costs more than a plain step.
    held_plain: bool,
    /// Plain steps taken since it was judged, and the probes it took.
    held_steps: u32,
    reprobes: u32,
    /// **Late bursts taken, of either kind** ([`LONE_LATE_WAITS`], [`LONE_LATE_BURST`]: the time gate's and the acceptance
    /// hold's, one bound of two a request; the review of 1184782df, its Medium 2), and whether the run was read at a long
    /// length.
    late_reprobes: u32,
    /// **The probe the late burst under way still holds** ([`LONE_LATE_BURST`]): set as a late burst's first probe
    /// opens, spent by its second, cleared where a probe pays.
    burst_left: bool,
    long: bool,
    /// **Whether the backend's drafter parks a held seat's rows** (`BackendRules::late_probes`, kept by a reset): the late
    /// probes are taken only there.
    late_on: bool,
    /// **Whether a held request probes to its end, each lost probe paid back first** ([`LONE_PROBE_SHARE`], kept by a reset),
    /// and the plain steps that pay for the last one.
    paid_probes: bool,
    probe_wait: u32,
    /// **What this run's drafting still owes, in seconds** (2026-12-26): what each round behind plain steps cost over one behind
    /// another round ([`LoneRoundSample::followed`]), and what the rounds since lost or gained against plain steps.
    owed: f64,
    /// The position of the last draft a seat proposed in this run (a seat its acceptance holds plain waits from it).
    last_proposed: Option<u64>,
    /// Acceptance probes proposed since the seat's own price last drafted (the early ones, then the late ones).
    acceptance_probes: u32,
    /// The position last asked of [`Self::acceptance_probe`] and its answer (a position is asked more than once).
    asked_probe: Option<(u64, bool)>,
    /// **The executor's dispatch count at the last ask** ([`Self::open_run`]).
    dispatched: u64,
    /// **The probe whose first round is still to be judged** ([`Self::judge_probe`]).
    probe_open: Option<OpenProbe>,
    /// The round that has just ended, as far as it is known before the next one publishes it ([`Self::judge_in_hand`]).
    in_hand: Option<LoneRoundSample>,
    /// **An acceptance probe whose first round lost by time**, and the seats and prompts its own price read then: the
    /// seat is held as its acceptance holds it until its next probe, or until those change ([`Self::probe_holds`]).
    probe_lost: Option<(usize, usize)>,
    /// The seats and prompts the last ask of [`Self::probe_holds`] read.
    asked_seats: (usize, usize),
    /// What the gate did since the start (kept by a reset; the start line's `lone_gate`).
    counts: LoneCounts,
}

/// **A probe under way** ([`LoneGate::judge_probe`]): whether the time gate took it (else the acceptance hold), the
/// executor's dispatch count when its draft was proposed (`None` before), and the seats and prompts its own price read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OpenProbe {
    time: bool,
    proposed_at: Option<u64>,
    seats: (usize, usize),
}

/// **The chained plain steps of a run** (2026-12-27): each one's length, seconds, and whether it fed the drafter. A price is
/// the middle of those near a length, never their least or their mean: the step that starts a chain reads a tenth short, and
/// one whose sample came late reads two steps as one (7.4 and 16 ms beside 8.1 on one M5 Max). The mean of the fed steps over
/// the least unfed one said that feeding costs 9 %, where the middles say it costs nothing, and the plain price divided by
/// it held answers plain whose drafts paid.
#[derive(Clone, Copy, Debug, Default)]
struct PlainSteps {
    kept: [(u64, f64, bool); LONE_STEPS_KEPT],
    read: usize,
}

impl PlainSteps {
    fn push(&mut self, length: u64, seconds: f64, fed: bool) {
        if let Some(oldest) = self.kept.get_mut(self.read % LONE_STEPS_KEPT) {
            *oldest = (length, seconds, fed);
        }
        self.read += 1;
    }

    /// The lower middle of `price`'s answers over the steps near `length`, its standard error, and how many there are.
    fn middle(
        &self,
        length: u64,
        price: impl Fn(f64, bool) -> Option<f64>,
    ) -> Option<(f64, f64, usize)> {
        let near = (self.kept.iter())
            .take(self.read)
            .filter(|&&(at, ..)| {
                at.abs_diff(length) <= (length / LONE_PLAIN_REACH).max(LONE_PLAIN_REACH_LEAST)
            })
            .filter_map(|&(_, seconds, fed)| price(seconds, fed));
        let lower_middle = |values: &mut Vec<f64>| {
            values.sort_by(f64::total_cmp);
            values.get(values.len().saturating_sub(1) / 2).copied()
        };
        let mut steps = near.collect::<Vec<_>>();
        let middle = lower_middle(&mut steps)?;
        let count = steps.len();
        let mut apart = steps
            .iter()
            .map(|step| (step - middle).abs())
            .collect::<Vec<_>>();
        // (a middle's standard error from the middle distance to it, for steps spread normally)
        let error = 1.858 * lower_middle(&mut apart)? / (count as f64).sqrt();
        Some((middle, error, count))
    }

    /// **A fed step over an unfed one near `length`**: the middles' ratio, one where the two are within their noise,
    /// `None` before three of each.
    fn fed_ratio(&self, length: u64) -> Option<f64> {
        let of = |kind: bool| {
            self.middle(length, |seconds, fed| (fed == kind).then_some(seconds))
                .filter(|&(.., count)| count >= LONE_STEPS_LEAST)
        };
        let ((fed, fed_error, _), (unfed, unfed_error, _)) = (of(true)?, of(false)?);
        Some(if fed - unfed <= 2.0 * fed_error.hypot(unfed_error) {
            1.0
        } else {
            fed / unfed
        })
    }

    /// **A plain step that feeds nothing near `length`**: the unfed steps' middle, before three of them that of every step,
    /// a fed one over `ratio`; `None` before `least` steps.
    fn price(&self, length: u64, ratio: Option<f64>, least: usize) -> Option<f64> {
        self.middle(length, |seconds, fed| (!fed).then_some(seconds))
            .filter(|&(.., count)| count >= LONE_STEPS_LEAST)
            .or_else(|| {
                self.middle(length, |seconds, fed| {
                    Some(if fed {
                        seconds / ratio.unwrap_or(1.0).max(1.0)
                    } else {
                        seconds
                    })
                })
            })
            .filter(|&(.., count)| count >= least)
            .map(|(middle, ..)| middle)
    }
}

/// **What a request's verify rounds say of the next one** (2026-12-27): decayed sums of their tokens and seconds, kept over
/// its probes, so a let-go is judged on every round it ran and not on the last probe's.
#[derive(Clone, Copy, Debug, Default)]
struct RoundEvidence {
    rounds: f64,
    tokens: f64,
    seconds: f64,
    tokens_squared: f64,
    seconds_squared: f64,
    tokens_seconds: f64,
}

impl RoundEvidence {
    fn read(&mut self, tokens: f64, seconds: f64) {
        for (sum, value) in [
            (&mut self.rounds, 1.0),
            (&mut self.tokens, tokens),
            (&mut self.seconds, seconds),
            (&mut self.tokens_squared, tokens * tokens),
            (&mut self.seconds_squared, seconds * seconds),
            (&mut self.tokens_seconds, tokens * seconds),
        ] {
            *sum = *sum * LONE_DECAY + value;
        }
    }

    /// **Whether drafting loses for sure at a plain step of `plain`** ([`LONE_LET_GO_SURE`]), a probe costing `feed` seconds
    /// beside its round.
    fn loses(&self, plain: f64, feed: f64) -> bool {
        if self.rounds < 1.0 || plain <= 0.0 {
            return false;
        }
        let gain = (plain * self.tokens - self.seconds) / self.rounds;
        let squared = (plain * plain * self.tokens_squared - 2.0 * plain * self.tokens_seconds
            + self.seconds_squared)
            / self.rounds;
        let spread = (squared - gain * gain).max(0.0) + LONE_LEAST_SPREAD * plain * plain;
        gain - feed < -LONE_LET_GO_SURE * (spread / self.rounds).sqrt()
    }
}

/// **What the lone gate did since the start** (`tenta serve`'s `lone_gate` line): plain steps it held a judged request
/// to, measures of the plain price it took and the plain steps they took, and probes of a judged request.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LoneCounts {
    pub(crate) held_steps: u64,
    pub(crate) measures: u64,
    pub(crate) measure_steps: u64,
    pub(crate) reprobes: u64,
}

impl LoneGate {
    /// A new lone run (a request joined or left): nothing of it measured.
    pub(crate) fn reset(&mut self) {
        *self = Self {
            seen: self.seen,
            run_unopened: true,
            floor: self.floor,
            fed_floor: self.fed_floor,
            fed_floor_runs: self.fed_floor_runs,
            chained_seen: self.chained_seen,
            fed_ratio: self.fed_ratio,
            late_on: self.late_on,
            paid_probes: self.paid_probes,
            counts: self.counts,
            ..Self::default()
        };
    }

    /// **Whether this backend's drafter parks a held seat's rows, so a long request probes late** (`BackendRules::
    /// late_probes`; the review of 1f6c40054, its Medium 4): elsewhere a held seat's context goes at its idle passes, the
    /// late probe would draft from none, and its ask, spending nothing, would repeat at every position.
    pub(crate) fn set_late_probes(&mut self, on: bool) {
        self.late_on = on;
    }

    /// **Whether each token of a draft costs the drafter a pass, and a held seat's rows are kept for it**
    /// (`BackendRules::draft_pass_a_token` beside `late_probes`): its held request then probes to its end, whatever its
    /// length, each lost probe paid back first ([`LONE_PROBE_SHARE`]).
    pub(crate) fn set_paid_probes(&mut self, on: bool) {
        self.paid_probes = on;
    }

    /// **The wait before late probe `late`** ([`LONE_LATE_WAITS`]), `None` past them, for a request short of
    /// [`LONE_LATE_LEAST`], or where the backend parks nothing.
    ///
    /// **The late probes take no cost guard** (the coordinator's decision of 2026-12-15), unlike the early ones
    /// ([`LoneGate::loses_for_sure`]): their cost is bounded. A request takes at most [`LONE_LATE_WAITS`]' two, and each feeds
    /// its drafter for at most [`tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES`] (32) steps after its draft
    /// before it parks: about 21 ms a probe on the R9700 pair at 32K, where a fed step costs 8.3 % over an unfed one. The
    /// early probes' bar, priced over the wait, took no late probe at that ratio and left the 32K answer at 123 t/s
    /// against 136 with the probes (the review of 1f6c40054, its Medium 3, and the cells that withdrew it).
    fn late_wait(&self, late: usize, long: bool) -> Option<u32> {
        if self.paid_probes {
            return Some(self.probe_wait.max(LONE_REPROBE_PLAIN));
        }
        if !(long && self.late_on) {
            return None;
        }
        LONE_LATE_WAITS.get(late).copied()
    }

    /// **A run's first ask marks where it starts**: `dispatches` the executor's count then, so a round dispatched before
    /// (the requests before it, its last round still unread) is never read by this run (the review of b4578eb5f, its
    /// Medium b). Every ask marks the count it was asked at ([`Self::probe_awaits`]).
    pub(crate) fn open_run(&mut self, dispatches: u64) {
        self.dispatched = dispatches;
        if std::mem::take(&mut self.run_unopened) {
            self.seen = Some(self.seen.map_or(dispatches, |seen| seen.max(dispatches)));
            // a request counts once against the fed price's age ([`LONE_FED_FLOOR_RUNS`])
            if self.fed_floor.is_some() {
                self.fed_floor_runs = self.fed_floor_runs.saturating_add(1);
                if self.fed_floor_runs > LONE_FED_FLOOR_RUNS {
                    self.fed_floor = None;
                }
            }
        }
    }

    /// **A chained step at `length` that fed nothing**: the floor kept across requests, read where it was read, lowered
    /// by a lower reading at the same length or longer (a step there costs no less), and taken over by a lower reading
    /// at a shorter length (a price that holds for more lengths).
    fn lower_floor(&mut self, length: u64, seconds: f64) {
        self.floor = match self.floor {
            None => Some((length, seconds)),
            Some((at, floor)) if length >= at => Some((at, floor.min(seconds))),
            Some((_, floor)) if seconds <= floor => Some((length, seconds)),
            kept => kept,
        };
    }

    /// **A measured step at `length` that fed the drafter**: the fed price kept across requests, by
    /// [`Self::lower_floor`]'s rule, its age from zero only where it was set or moved. Never where an unfed price is
    /// known ([`Self::floor`]): that one prices the plain road.
    fn lower_fed_floor(&mut self, length: u64, seconds: f64) {
        if self.floor.is_some() {
            self.fed_floor = None;
            return;
        }
        let lowered = match self.fed_floor {
            None => Some((length, seconds)),
            Some((at, floor)) if length >= at => Some((at, floor.min(seconds))),
            Some((_, floor)) if seconds <= floor => Some((length, seconds)),
            kept => kept,
        };
        if lowered != self.fed_floor {
            self.fed_floor = lowered;
            self.fed_floor_runs = 0;
        }
    }

    /// **A chained step of this run, fed or not**: kept among the run's steps, and the ratio of the two kinds read afresh
    /// where both stand at comparable lengths (the review of b4578eb5f, its High 3: a long request's fed steps never price
    /// a short one's). A step a measure passes over is no plain step's price.
    fn note_chained(&mut self, sample: LoneRoundSample) {
        if self.skipping == 0 {
            self.steps.push(sample.length, sample.seconds, sample.fed);
        }
        if !sample.fed {
            self.lower_floor(sample.length, sample.seconds);
            // an unfed price prices the plain road from now on: the fed one, dearer by the drafter's feed, goes
            self.fed_floor = None;
        }
        if let Some(ratio) = self.steps.fed_ratio(sample.length) {
            self.fed_ratio = Some(ratio);
        }
    }

    /// **Whether the request's drafts lose for sure** ([`RoundEvidence::loses`]), a probe charged with the steps before it
    /// that feed the drafter.
    fn loses_for_sure(&self) -> bool {
        let plain = self
            .steps
            .price(self.length, self.fed_ratio, LONE_STEPS_LEAST)
            .unwrap_or(self.plain.0);
        let feed = self.fed_ratio.map_or(0.0, |ratio| (ratio - 1.0).max(0.0));
        self.evidence
            .loses(plain, feed * plain * f64::from(LONE_REPROBE_PLAIN))
    }

    /// **Whether a lone seat probes its acceptance at `position`** (answered once a position): where its own price
    /// steps it plain (`own_plain`), a probe is due [`LONE_REPROBE_PLAIN`] positions after the last draft it proposed
    /// (or after it was first held, where it proposed none), [`LONE_REPROBES`] times at most, so the probe comes on
    /// the time gate's schedule, before the seat's greedy steps may chain (the const assertion beside
    /// [`LONE_REPROBE_PLAIN`]). The answer spends nothing: a probe is counted only where its draft is proposed
    /// ([`Self::proposed`]). A seat its own price lets draft takes its probes back.
    ///
    /// Before this, a lone seat held by its acceptance probed on the per-request schedule (8, 24, 56, 120 positions,
    /// then every 64), whose waits outlast a chained block: a held story on the GB10's Qwen4 35B-A3B drafted again
    /// only once its chain ended.
    ///
    /// **A long seat (`long`, [`lone_long`]) probes late too** ([`LONE_LATE_WAITS`]): past its early probes, once at
    /// each late wait from its last draft.
    pub(crate) fn acceptance_probe(&mut self, position: u64, own_plain: bool, long: bool) -> bool {
        if let Some((at, due)) = self.asked_probe
            && at == position
        {
            return due;
        }
        let due = if own_plain {
            let since = *self.last_proposed.get_or_insert(position);
            self.acceptance_wait(long)
                .is_some_and(|wait| position >= since + wait)
        } else {
            // (not before its drafting paid for the switch: [`Self::owed`])
            if self.owed <= 0.0 {
                self.acceptance_probes = 0;
                self.burst_left = false;
            }
            false
        };
        self.asked_probe = Some((position, due));
        due
    }

    /// **A lone seat proposed a draft at `position`**: the wait for its next acceptance probe starts here, and a draft
    /// [`Self::acceptance_probe`] asked for at this position spends one probe.
    ///
    /// **A probe is one probe, of one kind** (the review of 1184782df, its Medium 2): the first draft after the time gate
    /// opened a probe is that probe's, and spends no acceptance probe though the acceptance hold asked for it there; a
    /// late acceptance probe counts in the one late bound ([`Self::late_reprobes`]).
    pub(crate) fn proposed(&mut self, position: u64) {
        if self.last_proposed != Some(position) {
            if let Some(probe) = self.probe_open.as_mut()
                && probe.time
                && probe.proposed_at.is_none()
            {
                probe.proposed_at = Some(self.dispatched);
            } else if self.asked_probe == Some((position, true)) {
                if self.acceptance_probes >= LONE_REPROBES && !self.paid_probes {
                    self.open_late();
                }
                self.acceptance_probes = self.acceptance_probes.saturating_add(1);
                self.probe_lost = None;
                self.probe_open = Some(OpenProbe {
                    time: false,
                    proposed_at: Some(self.dispatched),
                    seats: self.asked_seats,
                });
            }
        }
        self.last_proposed = Some(position);
    }

    /// **The drafter answered the probe asked at `position` with nothing**: it holds no context of the seat any more, so the
    /// probe is spent, of whichever kind it was. Left open it was asked again at every position, 530 times over four answers of
    /// Qwen4-35B-A3B on one RTX 3090, and each ask took the seat off its chain: 104 to 118 tokens a second against 125 with
    /// speculation off.
    pub(crate) fn asked_in_vain(&mut self, position: u64) {
        if self.last_proposed == Some(position) {
            return;
        }
        if self.try_waits() {
            self.probe_open = None;
            self.last_proposed = Some(position);
            self.in_vain = true;
            self.hold();
        } else if self.asked_probe == Some((position, true)) {
            if self.acceptance_probes >= LONE_REPROBES && !self.paid_probes {
                self.open_late();
            }
            self.acceptance_probes = self.acceptance_probes.saturating_add(1);
            self.last_proposed = Some(position);
        }
    }

    /// **Whether the request steps plain to its end** (2026-12-11): judged plain by time past its last probe. Such a
    /// request is the gate's to let go (`SpeculationTally`'s `let_go_alone`), so on a model whose seats cannot rewind its
    /// plain steps ride the chained greedy step as a request that never drafted does: held plain but unchained,
    /// Qwen4-35B-A3B's prose answer on one R9700 decoded at 106 t/s against 113 with speculation off.
    ///
    /// **A seat its acceptance holds past its last acceptance probe is not settled** (the review of 84f72eccb, its M2):
    /// its own price reads conditions that pass (the prompts waiting beside it, the live seats), so it rides the chain
    /// (`lone_chain`) and drafts again where its price turns back ([`Self::acceptance_probe`] gives its probes back).
    ///
    /// **A long request is not settled while a late probe remains** ([`LONE_LATE_WAITS`]): it stays held, its steps
    /// chained, and its drafter keeps its rows behind its context for the probe.
    pub(crate) fn settled_plain(&self) -> bool {
        self.held_plain && self.time_wait().is_none()
    }

    /// **Whether the request steps plain past the step it is asked of**, so its executor may chain its plain steps as a
    /// request that does not draft (2026-12-11, `SpeculationTally`'s `lone_chained`): a measure of the plain price under way
    /// (it then measures the plain step the request would take if let go, chained where the seat chains), or a request
    /// judged plain until its next probe.
    pub(crate) const fn plain_run(&self) -> bool {
        self.plain_wanted > 0 || self.measure_waits() || self.held_plain
    }

    /// **Whether a measure takes one more plain step for a chained sample still unread** ([`LONE_MEASURE_EXTRA`]): only
    /// on a gate that has read a chained step, and while any step the measure asked for is unread (2026-12-17): a
    /// measure that ended at its first sample read the step after the verify rounds alone, which carries their commit
    /// into the drafter's context. Gemma 4 12B on one sm_86 card read 19.02 ms there and 12.61 ms for the next step, so a
    /// 2K summary whose verify token cost 14.1 ms drafted to its end at 1.81 tokens a round, 61 against 82 t/s with the
    /// drafter off.
    const fn measure_waits(&self) -> bool {
        self.measuring > 0 && self.chained_seen && self.measure_extra < LONE_MEASURE_EXTRA
    }

    /// **Whether a seat its acceptance holds plain would probe at `position`**, asking nothing (a seat whose plain steps
    /// chain is told it drafts again before the probe's position is gathered, [`Self::acceptance_probe`]).
    pub(crate) fn acceptance_probe_ahead(&self, position: u64, long: bool) -> bool {
        self.last_proposed.is_some_and(|since| {
            self.acceptance_wait(long)
                .is_some_and(|wait| position >= since + wait)
        })
    }

    /// **The positions a seat its acceptance holds waits from its last draft for its next probe**: [`LONE_REPROBE_PLAIN`]
    /// for each early probe, then a long seat's late waits ([`LONE_LATE_WAITS`]); `None` past them.
    fn acceptance_wait(&self, long: bool) -> Option<u64> {
        if self.acceptance_probes < LONE_REPROBES || self.burst_left {
            return Some(u64::from(LONE_REPROBE_PLAIN));
        }
        self.late_wait(self.late_reprobes as usize, long)
            .map(u64::from)
    }

    /// **The plain steps a request judged plain waits for its next probe**: [`LONE_REPROBE_PLAIN`] for each early probe,
    /// then a long request's late waits ([`LONE_LATE_WAITS`]); `None` past them.
    fn time_wait(&self) -> Option<u32> {
        if self.probes_early() {
            return Some(LONE_REPROBE_PLAIN);
        }
        self.late_wait(self.late_reprobes as usize, self.long)
    }

    /// **Whether the next probe is an early one**: a request takes one at least (2026-12-26: a judgement reads a few rounds,
    /// and what it costs to be wrong is the rest of the answer), then as many as it takes to be sure ([`LONE_LET_GO_SURE`]).
    /// Where each lost probe is paid back and the request probes to its end ([`Self::set_paid_probes`]) it takes
    /// [`LONE_REPROBES`]; a long request whose drafter parks takes none ([`Self::skips_early_probes`]).
    fn probes_early(&self) -> bool {
        if self.paid_probes {
            self.reprobes < LONE_REPROBES
        } else {
            !self.skips_early_probes()
                && !self.in_vain
                && (self.reprobes == 0 || !self.loses_for_sure())
        }
    }

    /// What the gate did since the start.
    pub(crate) const fn counts(&self) -> LoneCounts {
        self.counts
    }

    /// **Whether a try this gate opened still waits for its draft** ([`Self::proposed`]): the table road lets it through.
    pub(crate) fn try_waits(&self) -> bool {
        self.probe_open
            .is_some_and(|probe| probe.time && probe.proposed_at.is_none())
    }

    #[cfg(test)]
    pub(crate) fn with_open_try() -> Self {
        Self {
            probe_open: Some(OpenProbe {
                time: true,
                proposed_at: None,
                seats: Default::default(),
            }),
            ..Self::default()
        }
    }

    /// Whether the run was judged plain.
    #[cfg(test)]
    pub(crate) const fn held_plain(&self) -> bool {
        self.held_plain
    }

    /// The late probes' state, for the trace: the backend's switch, the fed-over-unfed ratio, the early and late probes
    /// the time gate took, and the acceptance probes proposed.
    pub(crate) const fn late_trace(&self) -> (bool, Option<f64>, u32, u32, u32) {
        (
            self.late_on,
            self.fed_ratio,
            self.reprobes,
            self.late_reprobes,
            self.acceptance_probes,
        )
    }

    /// What the gate read, for the trace: a verify round's seconds a token, a plain step's, the floor, held.
    pub(crate) fn trace(&self) -> (f64, f64, Option<(u64, f64)>, bool) {
        (
            self.verify_price(),
            self.plain.0,
            self.floor,
            self.held_plain,
        )
    }

    /// **A committed token's seconds over the warm verify rounds** (zero before any).
    fn verify_price(&self) -> f64 {
        if self.verify.1 > 0.0 {
            self.verify.0 / self.verify.1
        } else {
            0.0
        }
    }

    /// **The price's sums with `sample` read in**, `None` where it prices nothing. **A round behind plain steps counts with what
    /// it kept, at the seconds of a round behind another** (2026-12-26): its own hold the switch, which [`Self::owe`] charges.
    /// Left out whole, a probe of Gemma 4 12B on one RTX 3090 that kept eight tokens told the gate nothing; the four rounds
    /// behind it kept 2, 3, 1 and 1, and the request was let go for good at a turn that drafts at 9 ms a token against 13
    /// (`evidence/TF-P02-140/a-gate-that-locked-20261226.md`).
    fn verify_with(&self, sample: LoneRoundSample) -> Option<(f64, f64)> {
        let seconds = if sample.warm {
            Some(sample.seconds)
        } else {
            sample.followed
        };
        { seconds.filter(|_| sample.verify && sample.committed > 0) }.map(|seconds| {
            (
                self.verify.0 * LONE_DECAY + seconds,
                self.verify.1 * LONE_DECAY + sample.committed as f64,
            )
        })
    }

    /// Whether the round that has just ended, which no sample tells yet, still makes the drafts pay at a plain step of `plain`.
    fn pays_with_the_round_in_hand(&self, plain: f64) -> bool {
        self.in_hand
            .filter(|hand| self.seen.is_none_or(|seen| hand.dispatch > seen))
            .and_then(|hand| self.verify_with(hand))
            .is_some_and(|(seconds, tokens)| seconds < plain * tokens)
    }

    /// **Reads one measured round** (each dispatch once).
    pub(crate) fn note(&mut self, sample: LoneRoundSample) {
        if self.seen.is_some_and(|seen| seen >= sample.dispatch) {
            return;
        }
        self.seen = Some(sample.dispatch);
        if !(sample.seconds.is_finite() && sample.seconds > 0.0) {
            return;
        }
        self.judge_probe(sample);
        if sample.verify {
            self.owe(sample);
            // (at its own seconds, the switch in a round behind plain steps with it: a request that goes to and fro pays it)
            self.evidence.read(sample.committed as f64, sample.seconds);
            if let Some(verify) = self.verify_with(sample) {
                self.verify = verify;
                self.verify_rounds = self.verify_rounds.saturating_add(1);
            }
        } else if !sample.chained {
            // **an unchained step prices only a measure that reads no chained one** (2026-12-15): the step leaving the
            // chain fed the drafter again and read 14.7 ms where a chained step reads 7.4 (the R9700 pair)
            if self.measuring > 0 {
                let (least, count) = self.measure_unchained;
                self.measure_unchained = if count == 0 {
                    (sample.seconds, 1)
                } else {
                    (least.min(sample.seconds), count + 1)
                };
            }
        } else {
            self.chained_seen = true;
            self.note_chained(sample);
            if self.skipping > 0 {
                // (the measure's first steps, passed over: [`LONE_PLAIN_SKIP`])
                self.skipping -= 1;
            } else if self.measuring > 0 {
                // (the run's steps near this length, a fed one at what it would cost unfed where the ratio is measured: the
                // review of b4578eb5f, its High 1, a verify token of 8.45 ms against a fed step of 8.6 and an unfed one of
                // 7.4 drafts while it loses)
                let seconds = self
                    .steps
                    .price(sample.length, self.fed_ratio, 1)
                    .unwrap_or(sample.seconds);
                self.measuring -= 1;
                self.plain = (seconds, self.plain.1 + 1.0);
                self.plain_fresh = self.plain_fresh.saturating_add(1);
                self.run_floor = Some((self.plain_at, self.plain.0));
                if sample.fed {
                    self.lower_fed_floor(self.plain_at, seconds);
                }
            }
        }
    }

    /// **Whether a request the time gate holds skips its early probes for its late ones** (2026-12-15): a long request
    /// ([`lone_long`]) on a backend that parks (`late_on`). Its acceptance turns late, past the early probes' reach: on
    /// the R9700 pair the 32K answer's turn came 113 positions in, and the late probe that caught it drafted to its end.
    /// The early probes hand the seat to its acceptance hold, whose late probe drafts one round and stays held: that 32K
    /// answer served 122.4 to 122.9 t/s against 157.7 to 169.7 when the probes went late at once, and 126.0 to 126.4 with
    /// the drafter off (`evidence/TF-P02-140/amd-qwen4-late-probes-first-20261215.md`).
    pub(crate) const fn skips_early_probes(&self) -> bool {
        self.long && self.late_on && !self.paid_probes
    }

    /// **The plain price a probe's first round is judged against** at `length`: the most of the prices measured at no
    /// longer a length (a plain step costs no less at a longer one), where the run has no step near it: the floor kept across requests, this request's own,
    /// and the measure last read; `None` before any.
    fn known_plain(&self, length: u64) -> Option<f64> {
        if let Some(plain) = self.steps.price(length, self.fed_ratio, LONE_STEPS_LEAST) {
            return Some(plain);
        }
        let measured =
            (self.plain_fresh > 0 && self.plain.1 > 0.0).then_some((self.plain_at, self.plain.0));
        [self.floor, self.run_floor, measured]
            .into_iter()
            .flatten()
            .filter(|&(at, seconds)| at <= length.max(1) && seconds > 0.0)
            .map(|(_, seconds)| seconds)
            .reduce(f64::max)
    }

    /// **A probe drafts past its first round only where that round paid by time** (2026-12-15, the opening lever): the
    /// first verify round read after a probe began is judged once, its seconds against its committed tokens at the plain
    /// price ([`Self::known_plain`]). Where it lost, a time probe holds the request plain again (the probe spent, its next
    /// on the schedule) and an acceptance probe holds the seat as its acceptance holds it until its next probe
    /// ([`Self::probe_holds`]). Where no plain price is known, or it paid, the probe drafts on as before. On the R9700 pair
    /// a 6K prose answer's acceptance probes drafted on for 6 and 10 rounds (13 tokens at 8.3 ms a token, 16 at 11.2,
    /// against a plain step's 8.05) while the card's stated cost model read them paying; the 10 rounds' first committed 2
    /// tokens in 17.6 ms (`evidence/TF-P02-140/amd-qwen4-late-probes-first-20261215.md`). A backend whose acceptance
    /// probes are one round each (the Apple GPU's hybrid engine) changes nothing.
    ///
    /// **The first round is judged before a second can run** (the review of 1184782df, its Medium 1): a round's seconds
    /// are read only once the next round opens, so from the probe's proposal until its round is judged every round steps
    /// plain ([`Self::probe_awaits`]): one plain step a probe, where a losing probe's second verify round ran before.
    ///
    /// **It is judged at what the rounds behind it cost** (2026-12-26, [`LoneRoundSample::followed`]): a probe's draft is not
    /// made a pass ahead, which no round behind it pays again. Judged at its own seconds a probe of Gemma 4 12B on one RTX 3090
    /// had to commit four tokens where its rounds pay from three. What a lost one is paid back for is its own seconds.
    ///
    /// **A time probe that lost is held again through [`Self::hold`]** (its Medium 4), the time gate's own hold: a
    /// request that crossed [`LONE_LATE_LEAST`] during the probe goes to its late probes, and the fed-step guard is read
    /// again.
    fn judge_probe(&mut self, sample: LoneRoundSample) {
        let Some(OpenProbe {
            time,
            proposed_at: Some(proposed_at),
            seats,
        }) = self.probe_open
        else {
            return;
        };
        if sample.dispatch <= proposed_at {
            return;
        }
        // (the first round after the proposal: a plain one never verified the draft, and nothing is judged)
        self.probe_open = None;
        if !sample.verify {
            return;
        }
        let Some(plain) = self.known_plain(sample.length) else {
            return;
        };
        let kept = sample.committed as f64 * plain;
        let lost = sample.seconds - kept;
        // (what the rounds behind it would cost: the probe's own draft was not made a pass ahead, and theirs are)
        if lost <= 0.0 || sample.followed.is_some_and(|seconds| seconds <= kept) {
            self.burst_left = false;
            self.probe_wait = 0;
            return;
        }
        self.probe_wait =
            ((lost / (LONE_PROBE_SHARE * plain)).ceil() as u32).min(LONE_PROBE_WAIT_MOST);
        if time {
            self.long |= lone_long(sample.length);
            self.hold();
        } else {
            self.probe_lost = Some(seats);
        }
    }

    /// **A probe's first round judged in hand** (`ModelStepExecutor::lone_round_in_hand`): the round of one seat whose
    /// commit is in, read before the next round is dispatched, so a losing probe runs no second round and a paying one
    /// takes no plain step for its judgement (the review of 1184782df, its Medium 1). Answers whether it judged one; the
    /// sample published later judges nothing more. A judgement of the request reads the round too
    /// ([`Self::pays_with_the_round_in_hand`]).
    pub(crate) fn judge_in_hand(&mut self, sample: LoneRoundSample) -> bool {
        let open = self
            .probe_open
            .is_some_and(|probe| probe.proposed_at.is_some_and(|at| sample.dispatch > at));
        if open {
            self.judge_probe(sample);
        }
        self.in_hand = Some(sample);
        open
    }

    /// **A late acceptance burst opens** ([`LONE_LATE_BURST`]): its first probe counts one in the bound of
    /// [`LONE_LATE_WAITS`], and holds a second; the second spends it and counts nothing.
    fn open_late(&mut self) {
        if std::mem::take(&mut self.burst_left) {
            return;
        }
        self.late_reprobes = self.late_reprobes.saturating_add(1);
        self.burst_left = LONE_LATE_BURST > 1;
    }

    /// **Whether a probe's draft was proposed and its round is not yet judged**: an ask at a later dispatch than the
    /// proposal ([`Self::judge_probe`]).
    fn probe_awaits(&self) -> bool {
        self.probe_open
            .is_some_and(|probe| probe.proposed_at.is_some_and(|at| self.dispatched > at))
    }

    /// **Whether a lone seat its own price would let draft is held**, its own price read over `seats` (the live seats and
    /// the prompts waiting): a probe's round awaits its judgement ([`Self::probe_awaits`]), or an acceptance probe's first
    /// round lost by time ([`Self::judge_probe`]), until its next probe. **A lost probe holds only while its seats and
    /// prompts are the ones its own price read** (the review of 1184782df, its Medium 3): a probe that lost while prompts
    /// waited, with no probe left after it, would otherwise hold the seat to its end once they are gone; then the seat's
    /// own price decides again, as before.
    pub(crate) fn probe_holds(&mut self, seats: (usize, usize)) -> bool {
        self.asked_seats = seats;
        if self.probe_lost.is_some_and(|lost| lost != seats) {
            self.probe_lost = None;
        }
        self.probe_awaits() || self.probe_lost.is_some()
    }

    /// **The time gate holds the request plain**: its judgement, or a time probe whose first round lost. Its early probes
    /// are skipped where a long request's drafter parks ([`Self::skips_early_probes`]).
    fn hold(&mut self) {
        self.held_plain = true;
        self.held_steps = 0;
        if self.skips_early_probes() {
            self.reprobes = LONE_REPROBES;
        }
    }

    /// **Rounds that paid over a whole judgement, and for their own opening, give the early probes back**: a later hold of the
    /// request is a new one, at a new price, and has its own. Without the opening a request whose rounds gain less than a
    /// switch costs would go to and fro and pay it each time.
    fn paid(&mut self) {
        if self.verify_rounds >= LONE_JUDGE_ROUNDS && self.owed <= 0.0 {
            self.reprobes = 0;
            self.in_vain = false;
        }
    }

    /// **A verify round enters what the drafting owes** ([`Self::owed`]): its seconds less what its tokens take in plain steps,
    /// the switch in them; before a plain step is measured the switch alone. What was gained before is no credit for a switch.
    fn owe(&mut self, sample: LoneRoundSample) {
        let lost = match (self.known_plain(sample.length), sample.followed) {
            (Some(plain), _) => sample.seconds - sample.committed as f64 * plain,
            (None, Some(behind)) => (sample.seconds - behind).max(0.0),
            (None, None) => 0.0,
        };
        self.owed = (self.owed + lost).max(0.0);
    }

    /// **Whether the round of a request `length` positions long steps plain** (asked once a round, by the request
    /// alone): a measure of the plain price under way, or a request judged plain. `rewinds`: the model's seats rewind, so
    /// a measure passes over no step ([`LONE_PLAIN_SKIP`]).
    pub(crate) fn plain_now(&mut self, length: u64, rewinds: bool) -> bool {
        if let Some((at, plain)) = self.decided
            && at == length
        {
            return plain;
        }
        let plain = self.decide(length, rewinds);
        self.decided = Some((length, plain));
        plain
    }

    fn decide(&mut self, length: u64, rewinds: bool) -> bool {
        self.long |= lone_long(length);
        self.length = length;
        // (a probe's round not yet judged: no second round before it is, [`Self::judge_probe`])
        if self.probe_awaits() {
            return true;
        }
        if self.held_plain {
            if self.time_wait().is_none_or(|wait| self.held_steps < wait) {
                self.held_steps = self.held_steps.saturating_add(1);
                self.counts.held_steps = self.counts.held_steps.saturating_add(1);
                return true;
            }
            // **a probe**: judged afresh on its own rounds, against the plain price measured (an early one, then a long
            // request's late ones)
            let early = self.probes_early();
            self.held_plain = false;
            self.held_steps = 0;
            if early {
                self.reprobes = self.reprobes.saturating_add(1);
            } else {
                // (the time gate's late probe is one probe: no burst, [`LONE_LATE_BURST`])
                self.burst_left = false;
                self.late_reprobes = self.late_reprobes.saturating_add(1);
            }
            self.counts.reprobes = self.counts.reprobes.saturating_add(1);
            self.verify = (0.0, 0.0);
            self.verify_rounds = 0;
            self.probe_open = Some(OpenProbe {
                time: true,
                proposed_at: None,
                seats: self.asked_seats,
            });
            return false;
        }
        if self.plain_wanted > 0 {
            self.plain_wanted -= 1;
            self.counts.measure_steps = self.counts.measure_steps.saturating_add(1);
            return true;
        }
        // **a measure stays plain until its samples are read** ([`LONE_MEASURE_EXTRA`]): a round's sample comes a round
        // late, so the step that would leave the chain is never read as the plain price
        if self.measure_waits() {
            self.measure_extra += 1;
            self.counts.measure_steps = self.counts.measure_steps.saturating_add(1);
            return true;
        }
        // (no chained step came: the measure reads the unchained steps it took, as every plain step was read before; a
        // chained step it read stands. On a gate that never read a chained step, a backend that never chains a seat
        // with a drafter attached, that price is the floor too, as it always was; elsewhere only an unfed chained step
        // sets the floor)
        if self.measuring > 0 {
            let (least, count) = self.measure_unchained;
            if self.plain_fresh == 0 && count > 0 {
                self.plain = (least, f64::from(count));
                self.plain_fresh = 1;
                if !self.chained_seen {
                    self.floor = Some((self.plain_at, least));
                }
            }
            self.measuring = 0;
            self.skipping = 0;
        }
        let verify = self.verify_price();
        if self.verify.1 <= 0.0 || self.verify_rounds < LONE_FIRST_VERIFY_ROUNDS {
            return false;
        }
        let fresh = self.plain_fresh > 0
            && length
                < self.plain_at + (self.plain_at / LONE_PLAIN_REACH).max(LONE_PLAIN_REACH_LEAST);
        if fresh {
            // **a committed token of a verify round costs more than a plain step**: the request steps plain to its end
            let plain = self
                .steps
                .price(length, self.fed_ratio, LONE_STEPS_LEAST)
                .unwrap_or(self.plain.0);
            let judged =
                self.verify_rounds >= LONE_JUDGE_ROUNDS || verify >= plain * LONE_CLEAR_LOSS;
            if verify >= plain && judged && !self.pays_with_the_round_in_hand(plain) {
                self.hold();
                self.counts.held_steps = self.counts.held_steps.saturating_add(1);
                return true;
            }
            if verify < plain {
                self.paid();
            }
            return false;
        }
        // a verify that pays against a plain step measured at a shorter length pays here: the floor kept across
        // requests, or this request's own
        // (and the fed price kept across requests, under its share: [`LONE_FED_FLOOR_OVER`])
        let fed = self
            .fed_floor
            .filter(|_| self.floor.is_none())
            .map(|(at, seconds)| (at, seconds / LONE_FED_FLOOR_OVER));
        if [self.floor, self.run_floor, fed]
            .into_iter()
            .flatten()
            .any(|(at, seconds)| at <= length && verify < seconds)
        {
            self.paid();
            return false;
        }
        let skip = if rewinds { 0 } else { LONE_PLAIN_SKIP };
        self.plain_wanted = skip + LONE_PLAIN_ROUNDS - 1;
        self.skipping = skip;
        self.counts.measures = self.counts.measures.saturating_add(1);
        self.counts.measure_steps = self.counts.measure_steps.saturating_add(1);
        self.measuring = LONE_PLAIN_ROUNDS;
        self.measure_extra = 0;
        self.measure_unchained = (0.0, 0);
        self.plain_fresh = 0;
        self.plain = (0.0, 0.0);
        self.plain_at = length.max(1);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A measure's plain steps where a round's sample is read a round late** (the [`Executor`]'s rounds, a model whose
    /// seats cannot rewind): the step passed over, the steps asked, and one more while the last asked step's sample is
    /// unread ([`LoneGate::measure_waits`]).
    const LAGGED_MEASURE: u32 = LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS + 1;

    fn sample(dispatch: u64, verify: bool, committed: u64, seconds: f64) -> LoneRoundSample {
        LoneRoundSample {
            dispatch,
            verify,
            warm: true,
            committed,
            seconds,
            followed: None,
            chained: true,
            fed: false,
            length: 0,
        }
    }

    /// A sample read at `length`.
    fn at(length: u64, sample: LoneRoundSample) -> LoneRoundSample {
        LoneRoundSample { length, ..sample }
    }

    /// Runs the gate over `rounds` rounds of a request `start` positions long whose plain step costs `plain` seconds and
    /// whose verify round costs `verify` seconds for `tokens` committed; answers the rounds that stepped plain.
    fn run(
        gate: &mut LoneGate,
        start: u64,
        (plain, verify, tokens): (f64, f64, u64),
        rounds: u64,
    ) -> u64 {
        let mut plain_rounds = 0;
        let mut length = start;
        let mut rounds_run = Executor::after(gate);
        for _ in 0..rounds {
            rounds_run.ask(gate);
            let stepped_plain = gate.plain_now(length, false);
            // asked again at the same length: the same answer, nothing spent
            assert_eq!(gate.plain_now(length, false), stepped_plain);
            if stepped_plain {
                plain_rounds += 1;
                rounds_run.dispatch(at(length, sample(0, false, 1, plain)));
                length += 1;
            } else {
                gate.proposed(length);
                rounds_run.dispatch(at(length, sample(0, true, tokens, verify)));
                length += tokens;
            }
        }
        plain_rounds
    }

    /// **The executor's rounds as the gate reads them**: a round's sample is published only once the next round opens,
    /// so the ask before round `d` reads round `d - 2` (the review of 1184782df, its Medium 1); every ask marks the
    /// dispatch count it was asked at ([`LoneGate::open_run`]).
    struct Executor {
        dispatched: u64,
        published: std::collections::VecDeque<LoneRoundSample>,
    }

    impl Executor {
        /// An executor whose rounds continue after those `gate` read.
        fn after(gate: &LoneGate) -> Self {
            Self {
                dispatched: gate.seen.map_or(0, |seen| seen + 1),
                published: std::collections::VecDeque::new(),
            }
        }

        /// The ask before the next round: the round two before it read, if any.
        fn ask(&mut self, gate: &mut LoneGate) {
            gate.open_run(self.dispatched);
            while self.published.len() > 1 {
                let read = self.published.pop_front().expect("a published round");
                if self.published.len() == 1 {
                    gate.note(read);
                }
            }
        }

        /// The round dispatched, `sample` its measure (its dispatch is the count after it).
        fn dispatch(&mut self, sample: LoneRoundSample) {
            self.dispatched += 1;
            self.published.push_back(LoneRoundSample {
                dispatch: self.dispatched,
                ..sample
            });
        }
    }

    /// **A long request whose verify round costs more than its committed tokens steps plain to its end; one whose tokens
    /// pay keeps drafting, its plain price measured once and read as a floor by every longer request after it.**
    ///
    /// The figures are the 112K request's on Gemma 4 31B (R9700): a plain step of 40.8 ms, a verify round of 88 ms
    /// committing two tokens (44 ms a token).
    ///
    /// **Mutation caught:** tokens a round read as the judge (two tokens a round drafts), the verify's seconds not
    /// divided by its tokens, a loss judged on a short slump, a plain price never measured, a judged request drafting again, a decision spent twice at
    /// one length, a reset that reads the old run's last round, or a floor read at a shorter length than its own.
    #[test]
    fn a_lone_request_drafts_only_while_its_verify_rounds_pay_by_time() {
        let mut gate = LoneGate::default();
        let plain = run(&mut gate, 112_274, (0.0408, 0.088, 2), 256);
        assert!(gate.held_plain());
        // the verify rounds a loss within a quarter is judged on, then its one probe's first round, which loses by time and is sure
        // ([`LoneGate::judge_probe`]), then plain to the end (a backend whose drafter parks nothing: no late probe)
        assert_eq!(plain, 256 - (OPENING_ROUNDS as u64 + 1));
        // a clear loss ([`LONE_CLEAR_LOSS`], 60 ms a token against 40.8) is judged on the first warm rounds
        let mut clear = LoneGate::default();
        let plain = run(&mut clear, 112_274, (0.0408, 0.120, 2), 256);
        assert!(clear.held_plain());
        assert_eq!(plain, 256 - (CLEAR_OPENING_ROUNDS as u64 + 1));
        // a short request whose two tokens a round cost 30 ms against a plain step of 22 ms: one measure, then drafts
        gate.reset();
        assert!(!gate.held_plain());
        let plain = run(&mut gate, 2_000, (0.022, 0.030, 2), 256);
        assert!(!gate.held_plain());
        assert_eq!(plain, u64::from(LAGGED_MEASURE));
        // the next request at that length or longer drafts without a measure: a plain step costs no less there
        gate.reset();
        assert_eq!(run(&mut gate, 3_000, (0.022, 0.030, 2), 256), 0);
        // a shorter one measures its own
        gate.reset();
        assert_eq!(
            run(&mut gate, 1_000, (0.020, 0.030, 2), 256),
            u64::from(LAGGED_MEASURE)
        );
        // a long one whose verify a token costs more than the floor measures, and loses
        gate.reset();
        run(&mut gate, 112_274, (0.0408, 0.088, 2), 16);
        assert!(gate.held_plain());
        // a short slump of a paying request (a quarter over a plain step, under its judged rounds) holds nothing
        let mut slump = LoneGate::default();
        run(&mut slump, 2_000, (0.034, 0.044, 1), 4);
        assert!(!slump.held_plain());
        // a cold verify round (the first after plain steps) is no sample: it never judges
        let mut gate = LoneGate::default();
        for dispatch in 0..10 {
            assert!(!gate.plain_now(dispatch, false));
            gate.note(LoneRoundSample {
                warm: false,
                ..sample(dispatch, true, 1, 1.0)
            });
        }
    }

    /// **On a model whose seats rewind a measure passes over no step** (the 3090's bisect of 2026-12-11): the step after
    /// a verify there is an ordinary plain step, so a measure takes [`LONE_PLAIN_ROUNDS`] steps and reads them all, and a
    /// paying request measures once; on a model whose seats cannot rewind it passes over [`LONE_PLAIN_SKIP`] first. The
    /// counts the start line prints say so.
    ///
    /// **Mutation caught:** the skip taken on a rewinding model, or a measure or its steps not counted.
    #[test]
    fn a_rewinding_models_measure_passes_over_no_step() {
        for (rewinds, steps) in [
            (true, LONE_PLAIN_ROUNDS),
            (false, LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS),
        ] {
            let mut gate = LoneGate::default();
            let mut length = 2_000;
            let mut plain = 0;
            for dispatch in 0..256 {
                if gate.plain_now(length, rewinds) {
                    plain += 1;
                    gate.note(at(length, sample(dispatch, false, 1, 0.022)));
                    length += 1;
                } else {
                    gate.note(sample(dispatch, true, 2, 0.030));
                    length += 2;
                }
            }
            assert_eq!(plain, u64::from(steps), "rewinds={rewinds}");
            let counts = gate.counts();
            assert_eq!(counts.measures, 1);
            assert_eq!(counts.measure_steps, u64::from(steps));
            assert_eq!((counts.held_steps, counts.reprobes), (0, 0));
            // a reset keeps them: they count since the start
            gate.reset();
            assert_eq!(gate.counts(), counts);
        }
    }

    /// Runs the gate over verify rounds of `seconds` committing `tokens[i]` (in order, then plain steps of `plain` where
    /// it steps plain) until the tokens run out or 512 rounds ran; answers the rounds that stepped plain and the most
    /// plain steps in a row that a verify round ended (a probe's wait; the run after the last probe is the request's end).
    fn run_trace(
        gate: &mut LoneGate,
        start: u64,
        plain: f64,
        seconds: f64,
        tokens: &[u64],
    ) -> (u64, u32) {
        let (mut plain_rounds, mut row, mut most) = (0, 0, 0);
        let mut length = start;
        let mut next = tokens.iter();
        let mut rounds = Executor::after(gate);
        for _ in 0..512 {
            rounds.ask(gate);
            if gate.plain_now(length, false) {
                plain_rounds += 1;
                row += 1;
                rounds.dispatch(at(length, sample(0, false, 1, plain)));
                length += 1;
            } else {
                let Some(&committed) = next.next() else {
                    return (plain_rounds, most);
                };
                most = most.max(row);
                row = 0;
                gate.proposed(length);
                rounds.dispatch(at(length, sample(0, true, committed, seconds)));
                length += committed;
            }
        }
        (plain_rounds, most)
    }

    /// **A measure reads every step it asked for** (Gemma 4 12B on one sm_86 card, a 2K summary, 2026-12-17): the first
    /// plain step after verify rounds carries their commit into the drafter's context, 19.02 ms against 12.61 for the
    /// next, and verify rounds of 28 ms commit two tokens (14 ms a token). Read at its first step the measure priced a
    /// plain step at 19.02 ms and the request drafted to its end at a loss; read at the least of its steps it is held.
    ///
    /// **Mutation caught:** a measure that ends at its first sample read (the request never held).
    #[test]
    fn a_measure_reads_every_step_it_asked_for() {
        let mut gate = LoneGate::default();
        let mut rounds = Executor::after(&gate);
        let (mut length, mut since_verify) = (2_200, 0);
        for _ in 0..64 {
            rounds.ask(&mut gate);
            if gate.plain_now(length, true) {
                let seconds = if since_verify == 0 {
                    0.019_02
                } else {
                    0.012_61
                };
                since_verify += 1;
                rounds.dispatch(at(length, sample(0, false, 1, seconds)));
                length += 1;
            } else {
                since_verify = 0;
                gate.proposed(length);
                rounds.dispatch(at(length, sample(0, true, 2, 0.028)));
                length += 2;
            }
        }
        assert!(gate.held_plain());
        let (_, plain, ..) = gate.trace();
        assert!((plain - 0.012_61).abs() < 1e-9, "the plain price {plain}");
    }

    /// **The GB10's slow start** (Gemma 4 31B Q4_0, one client, a code request of 2026-12-10): verify rounds of 134 ms
    /// committing 1, 1, 3, 1, 1, 2, 2, 5 tokens before the answer's runs, a plain step of 88 ms. Read as a ratio of sums
    /// the opening pays (61 ms a token over its first ten rounds) and the request drafts to its end, its plain price
    /// measured and read again where a run of one-token rounds lifts the price past its floor, never held.
    ///
    /// **Mutation caught:** a mean of each round's seconds a token (about 92 ms against 88 at its eighth warm round:
    /// held plain, as `22ae95569` held it from its 35th position at 12 tokens a second), or a loss judged before
    /// [`LONE_JUDGE_ROUNDS`] warm rounds (the 3090's opening is held).
    #[test]
    fn a_slow_start_that_pays_by_its_sums_drafts_to_its_end() {
        let tokens = [
            1, 1, 3, 1, 1, 2, 2, 5, 5, 1, 4, 6, 5, 7, 10, 3, 7, 6, 6, 14, 9, 7, 5, 4, 3, 4, 3, 2,
            2, 4, 2, 8, 4, 16, 16, 8, 15, 14, 6, 1, 1, 1, 2, 2, 7, 13, 12, 4, 1, 2, 4, 4, 1, 1, 3,
            1, 3, 3, 6, 3,
        ];
        let mut gate = LoneGate::default();
        let (plain, most) = run_trace(&mut gate, 26, 0.088, 0.134, &tokens);
        assert!(!gate.held_plain());
        assert_eq!(gate.reprobes, 0, "never judged plain");
        assert!(
            most <= LAGGED_MEASURE,
            "only measures: {most} plain in a row"
        );
        assert!(
            plain <= 4 * u64::from(LAGGED_MEASURE),
            "{plain} plain steps"
        );
        // the 3090's opening of the same answer: 1 of 15, then 0, 0, 2, 0 drafted tokens accepted, climbing from its
        // tenth position (at the GB10's prices: no loss is judged on the opening)
        let mut weak = LoneGate::default();
        run_trace(
            &mut weak,
            26,
            0.088,
            0.134,
            &[2, 1, 1, 3, 1, 4, 5, 6, 6, 7, 5, 8, 6, 9],
        );
        assert!(!weak.held_plain());
        assert_eq!(weak.reprobes, 0);
    }

    /// **A request judged plain probes again after [`LONE_REPROBE_PLAIN`] plain steps, until it loses for sure**:
    /// one whose content still loses (the 112K request's two tokens a round at 88 ms against 40.8) is judged again on each
    /// probe's own rounds and stays plain to its end; one whose content turned (a slow start, then six tokens a round)
    /// drafts again from its first probe; the gate's plain answers between two probes are the wait and at most a measure
    /// of the plain price. That this wait comes before a chain can start is the const assertion beside
    /// [`LONE_REPROBE_PLAIN`]: the gate does not see the drafter's passes.
    ///
    /// **Mutation caught:** a probe judged on the rounds before it (the second request never drafts again), probes
    /// without a bound (the first never stays plain), or a longer wait between probes.
    #[test]
    fn a_request_judged_plain_probes_again_a_bounded_number_of_times() {
        // (short of the late probes' length, [`lone_long`]: the next test runs it at 112K)
        let mut losing = LoneGate::default();
        let (plain, most) = run_trace(&mut losing, 2_000, 0.0408, 0.088, &[2; 64]);
        assert!(losing.held_plain());
        assert_eq!(losing.reprobes, 1);
        // past its last probe the request is the gate's to let go (its plain steps chain)
        assert!(losing.settled_plain());
        assert!(
            most <= LONE_REPROBE_PLAIN + 1 + LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS,
            "{most} plain in a row"
        );
        // judged, probed once (judged on its own round), then plain: the drafts it ran are its rounds and probes'
        assert!(plain > 0);
        // (its opening judged on one-token rounds, a clear loss, its first probe's first round six tokens: a probe drafts
        // on only where its first round pays, [`LoneGate::judge_probe`])
        let mut turned = LoneGate::default();
        let mut tokens = vec![1; CLEAR_OPENING_ROUNDS];
        tokens.extend([6; 56]);
        run_trace(&mut turned, 2_000, 0.088, 0.134, &tokens);
        assert!(!turned.held_plain());
        assert_eq!(turned.counts().reprobes, 1, "one probe, then drafting");
        assert_eq!(turned.reprobes, 0, "its rounds paid: its probes are back");
        assert!(!turned.settled_plain());
    }

    /// **A long request judged plain probes late, and drafts again where its acceptance turned** ([`LONE_LATE_WAITS`]):
    /// past its early probes a request of [`lone_long`]'s length is not settled (not let go: its drafter keeps its rows)
    /// and probes again [`LONE_LATE_WAITS`]' plain steps after its last probe, judged on that probe's own rounds; one
    /// whose content still loses settles after its second late probe, and one whose content turned (two tokens a round
    /// through its opening, then six) drafts again from its first late probe. A long request held by time on a backend
    /// that parks takes no early probe ([`LoneGate::skips_early_probes`]). A request short of the length settles after
    /// its early probes, as before.
    ///
    /// **Mutation caught:** late probes at any length, a long request settled before its late probes, a late probe judged
    /// on the rounds before it, late waits shorter than [`LONE_LATE_WAITS`], or late probes without a bound.
    #[test]
    fn a_long_request_probes_late_and_drafts_again_where_its_acceptance_turns() {
        let losing = (0.0408, 0.088);
        let mut short = LoneGate::default();
        short.set_late_probes(true);
        run_trace(&mut short, 2_000, losing.0, losing.1, &[2; 64]);
        assert_eq!((short.reprobes, short.late_reprobes), (1, 0));
        assert!(short.settled_plain());
        // the opening's rounds spent: held by time on a backend that parks, the next verify asked is the first late
        // probe, with no early probe before it, never a settled request
        let mut early = LoneGate::default();
        early.set_late_probes(true);
        run_trace(
            &mut early,
            112_274,
            losing.0,
            losing.1,
            &[2; OPENING_ROUNDS],
        );
        assert_eq!((early.reprobes, early.late_reprobes), (LONE_REPROBES, 1));
        assert!(!early.held_plain() && !early.settled_plain());
        // losing to its end: both late probes, then settled
        let mut long = LoneGate::default();
        long.set_late_probes(true);
        let (_, most) = run_trace(&mut long, 112_274, losing.0, losing.1, &[2; 64]);
        assert_eq!((long.reprobes, long.late_reprobes), (LONE_REPROBES, 2));
        assert!(long.settled_plain());
        assert!(
            most >= LONE_LATE_WAITS[1]
                && most <= LONE_LATE_WAITS[1] + 1 + LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS,
            "{most} plain in a row"
        );
        // its acceptance turned late: drafting again from the first late probe
        let mut turned = LoneGate::default();
        turned.set_late_probes(true);
        let mut tokens = vec![2; OPENING_ROUNDS];
        tokens.extend([6; 40]);
        run_trace(&mut turned, 112_274, losing.0, losing.1, &tokens);
        assert!(!turned.held_plain() && !turned.settled_plain());
        assert_eq!((turned.reprobes, turned.late_reprobes), (0, 1));
    }

    /// **No request runs more than [`LONE_LATE_WAITS`]' two late probes, and none on a backend whose drafter parks
    /// nothing** (the bound that lets the late probes take no cost guard): a long losing request on a parking backend
    /// probes twice late and settles, however dear its fed steps (a fed step measured 10 % over an unfed one changes
    /// nothing), and a long seat its acceptance holds proposes two late probes and then none over 4,096 positions; with
    /// `BackendRules::late_probes` off both settle after their early probes.
    ///
    /// **Mutation caught:** a third late probe, late probes on a backend that parks nothing, or a cost guard that takes
    /// none (the 32K answer's 123 t/s against 136).
    #[test]
    fn no_request_runs_more_than_two_late_probes_and_none_where_nothing_parks() {
        let losing = (0.0408, 0.088);
        for (late_on, ratio) in [(true, None), (true, Some(1.10)), (false, None)] {
            let mut gate = LoneGate::default();
            gate.set_late_probes(late_on);
            gate.fed_ratio = ratio;
            run_trace(&mut gate, 112_274, losing.0, losing.1, &[2; 128]);
            let late = if late_on {
                LONE_LATE_WAITS.len() as u32
            } else {
                0
            };
            assert_eq!(
                (gate.reprobes, gate.late_reprobes),
                (if late_on { LONE_REPROBES } else { 1 }, late),
                "{late_on} {ratio:?}"
            );
            assert!(gate.settled_plain(), "{late_on} {ratio:?}");
        }
        for late_on in [true, false] {
            let mut held = LoneGate::default();
            held.set_late_probes(late_on);
            held.acceptance_probe(1, false, true);
            held.proposed(1);
            let mut proposed = 0;
            for position in 2..4_096 {
                if held.acceptance_probe(position, true, true) {
                    held.proposed(position);
                    proposed += 1;
                }
            }
            let late = if late_on {
                LONE_LATE_WAITS.len() * LONE_LATE_BURST as usize
            } else {
                0
            };
            assert_eq!(proposed, LONE_REPROBES as usize + late, "{late_on}");
            assert_eq!(
                held.late_reprobes,
                if late_on {
                    LONE_LATE_WAITS.len() as u32
                } else {
                    0
                },
                "{late_on}"
            );
        }
        // a reset keeps the backend's switch; a short request takes none
        let mut gate = LoneGate::default();
        gate.set_late_probes(true);
        gate.reset();
        assert!(gate.late_on);
        assert_eq!(gate.late_wait(0, false), None);
        assert!(!lone_long(LONE_LATE_LEAST - 1) && lone_long(LONE_LATE_LEAST));
    }

    /// **A long request the time gate holds on a backend that parks goes to its late probes at once; anywhere else the
    /// early probes stand** ([`LoneGate::skips_early_probes`]): a 32K request losing by time takes no early probe and
    /// probes first [`LONE_LATE_WAITS`]`[0]` plain steps after its hold, with no fed-step ratio measured; the same request
    /// on a backend that parks nothing, and a short request on one that parks, probe after [`LONE_REPROBE_PLAIN`] as
    /// before.
    ///
    /// **Mutation caught:** early probes kept for a long request on a parking backend (the 32K answer's 122.4 t/s against
    /// 157.7 to 169.7), or skipped for a short one or on a backend that parks nothing.
    #[test]
    fn a_long_request_held_where_the_drafter_parks_goes_to_its_late_probes() {
        let losing = (0.0408, 0.088);
        let opening = [2; OPENING_ROUNDS];
        for (late_on, start, first_wait, early) in [
            (true, 32_594, LONE_LATE_WAITS[0], 0),
            (false, 32_594, LONE_REPROBE_PLAIN, 1),
            (true, 2_000, LONE_REPROBE_PLAIN, 1),
        ] {
            let mut gate = LoneGate::default();
            gate.set_late_probes(late_on);
            assert_eq!(gate.fed_ratio, None);
            // (the run ends where the first probe asks its round: its plain steps are the opening's measure and the wait)
            let (plain, _) = run_trace(&mut gate, start, losing.0, losing.1, &opening);
            assert_eq!(
                gate.skips_early_probes(),
                late_on && start >= LONE_LATE_LEAST
            );
            assert_eq!(
                (gate.reprobes, gate.late_reprobes),
                (
                    if early == 0 { LONE_REPROBES } else { early },
                    u32::from(early == 0)
                ),
                "{late_on} {start}"
            );
            let wait = u64::from(first_wait);
            let measure = u64::from(1 + LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS + LONE_MEASURE_EXTRA);
            assert!(
                plain >= wait && plain <= wait + measure,
                "{late_on} {start}: {plain} plain before the first probe"
            );
        }
    }

    /// **The verify rounds a losing opening runs before it is held**: the [`LONE_JUDGE_ROUNDS`] it is judged on, and the
    /// one dispatched before the last of them is read (the executor publishes a round as the next one opens, [`Executor`]).
    const OPENING_ROUNDS: usize = LONE_JUDGE_ROUNDS as usize + 1;
    /// **The verify rounds a clearly losing opening runs before it is held** ([`LONE_CLEAR_LOSS`]): the
    /// [`LONE_FIRST_VERIFY_ROUNDS`] it is judged on, and the one whose sample is read a round late.
    const CLEAR_OPENING_ROUNDS: usize = LONE_FIRST_VERIFY_ROUNDS as usize + 1;

    /// The seats and prompts a lone seat's own price reads: itself, no prompt waiting.
    const ALONE: (usize, usize) = (1, 0);

    /// **One ask and round of a lone seat under both holds**, as the executor runs it: the time gate's answer first, then
    /// the acceptance hold (`own_plain`, its own price) with [`LoneGate::probe_holds`] over `seats`; a draft proposed is a
    /// verify round committing `committed` in `seconds`, any other round a plain step of `plain` seconds. Answers whether
    /// the round verified.
    #[allow(clippy::too_many_arguments)]
    fn both_round(
        gate: &mut LoneGate,
        rounds: &mut Executor,
        position: u64,
        own_plain: bool,
        seats: (usize, usize),
        long: bool,
        plain: f64,
        (committed, seconds): (u64, f64),
    ) -> bool {
        rounds.ask(gate);
        if gate.plain_now(position, false) {
            rounds.dispatch(at(position, sample(0, false, 1, plain)));
            return false;
        }
        let own_plain = gate.probe_holds(seats) || own_plain;
        let due = gate.acceptance_probe(position, own_plain, long);
        if own_plain && !due {
            rounds.dispatch(at(position, sample(0, false, 1, plain)));
            return false;
        }
        gate.proposed(position);
        rounds.dispatch(at(position, sample(0, true, committed, seconds)));
        true
    }

    /// **A probe drafts on only where its first round paid, and no second round runs before it is judged**
    /// ([`LoneGate::judge_probe`], the opening lever; the review of 1184782df, its Medium 1): an acceptance probe whose
    /// first round commits two tokens in 17.6 ms against a plain step of 8.05 ms (the R9700 pair's 6K prose answer) is
    /// followed by plain steps while its measure is unpublished (the executor publishes a round when the next one opens),
    /// then held until its next probe; that probe pays (three tokens in 18 ms) and gives the seat back once judged. With
    /// no plain price known a probe drafts on.
    ///
    /// **Mutation caught:** a second verify round dispatched before the first is judged (the reviewer's scenario: the
    /// round after the probe verifies), a lost probe left drafting, a hold that outlives the next probe, or a probe held
    /// with no plain price known.
    #[test]
    fn a_probe_drafts_on_only_where_its_first_round_paid() {
        let plain = 0.00805;
        let mut gate = LoneGate {
            floor: Some((50, plain)),
            ..LoneGate::default()
        };
        let mut rounds = Executor::after(&gate);
        let wait = u64::from(LONE_REPROBE_PLAIN);
        let mut verified = Vec::new();
        // the seat's own price holds it from position 100 and would draft again from 120; its probe at 108 loses, at 116
        // pays (each position one round here)
        for position in 100..140 {
            let tokens = if position < 116 {
                (2, 0.01764)
            } else {
                (3, 0.018)
            };
            if both_round(
                &mut gate,
                &mut rounds,
                position,
                position < 120,
                ALONE,
                false,
                plain,
                tokens,
            ) {
                verified.push(position);
            }
            if position == 109 {
                assert!(
                    gate.probe_holds(ALONE),
                    "the probe's round unjudged: no second round"
                );
            }
        }
        assert_eq!(verified[..2], [100 + wait, 100 + 2 * wait], "{verified:?}");
        assert!(
            !verified.contains(&109) && !verified.contains(&117),
            "{verified:?}"
        );
        assert!(
            verified.contains(&120),
            "the paying probe gave the seat back: {verified:?}"
        );
        assert!(!gate.probe_holds(ALONE));
        // the losing probe held the seat between its judgement and the next probe
        let mut lost = LoneGate {
            floor: Some((50, plain)),
            ..LoneGate::default()
        };
        let mut rounds = Executor::after(&lost);
        for position in 100..112 {
            both_round(
                &mut lost,
                &mut rounds,
                position,
                true,
                ALONE,
                false,
                plain,
                (2, 0.01764),
            );
        }
        assert_eq!(
            lost.probe_lost,
            Some(ALONE),
            "two tokens in 17.6 ms against 8.05 a plain step"
        );
        // no plain price known: the probe drafts on, judged nothing
        let mut unknown = LoneGate::default();
        let mut rounds = Executor::after(&unknown);
        let mut verified = 0;
        for position in 100..120 {
            verified += u32::from(both_round(
                &mut unknown,
                &mut rounds,
                position,
                position < 102,
                ALONE,
                false,
                plain,
                (1, 0.018),
            ));
        }
        assert!(unknown.probe_lost.is_none());
        assert!(verified > 2, "{verified}");
    }

    /// **A late probe is one probe of one kind, and a request takes two late bursts at most of either kind** (the review
    /// of 1184782df, its Medium 2; the 6K prose trace, `pair-on-0.log:509`; [`LONE_LATE_BURST`]): the time gate's late
    /// probe drafts where the acceptance hold asks for a probe too and spends no acceptance probe. A long request on a
    /// parking backend whose own price holds it after its opening and whose rounds all lose verifies two late probes of
    /// the time gate after its opening, one round each (no burst: the burst is the acceptance hold's), at least the first
    /// late wait apart, and nothing else.
    ///
    /// **Mutation caught:** the acceptance hold relabelling the time probe's round, or two late counters (more than two
    /// bursts).
    #[test]
    fn a_late_probe_is_one_probe_of_one_kind_under_one_bound() {
        let (plain, losing) = (0.0408, (2, 0.088));
        let mut gate = LoneGate::default();
        gate.set_late_probes(true);
        let mut rounds = Executor::after(&gate);
        let mut verified = Vec::new();
        let start = 32_594;
        let mut position = start;
        while position < start + 512 {
            if both_round(
                &mut gate,
                &mut rounds,
                position,
                position > start + 40,
                ALONE,
                true,
                plain,
                losing,
            ) {
                verified.push(position);
                position += 2;
            } else {
                position += 1;
            }
        }
        let late: Vec<_> = verified
            .iter()
            .copied()
            .filter(|&at| at > start + 60)
            .collect();
        assert_eq!(
            gate.late_reprobes,
            LONE_LATE_WAITS.len() as u32,
            "{verified:?}"
        );
        // the time gate's late probes, one round each (no burst), the first late wait apart at least
        assert_eq!(late.len(), LONE_LATE_WAITS.len(), "{verified:?}");
        assert!(
            late.windows(2)
                .all(|pair| pair[1] - pair[0] >= u64::from(LONE_LATE_WAITS[0])),
            "{late:?}"
        );
    }

    /// **A late acceptance probe is a burst of two, each judged on its first round** ([`LONE_LATE_BURST`]): a 32K seat
    /// whose opening paid by time (three tokens in 60 ms against a plain step of 40.8 ms) and whose own price holds it
    /// from then on, its probe rounds losing (two tokens in 88 ms), probes late in two bursts of two probes
    /// [`LONE_REPROBE_PLAIN`] apart and no more; where a burst's first probe pays, its second is not spent and the next
    /// probe comes at the next late wait.
    ///
    /// **Mutation caught:** one probe a burst, a burst's second probe counted as a burst of its own (one burst only), or
    /// a burst left open after a paying probe (a probe 8 positions after it).
    #[test]
    fn a_late_acceptance_burst_spends_its_second_probe_only_where_the_first_lost() {
        let plain = 0.0408;
        let start = 32_594;
        let trace = |pays: &dyn Fn(u64) -> bool| {
            let mut gate = LoneGate::default();
            gate.set_late_probes(true);
            let mut rounds = Executor::after(&gate);
            let mut verified = Vec::new();
            let mut position = start;
            while position < start + 768 {
                let round = if position < start + 40 || pays(position) {
                    (3, 0.060)
                } else {
                    (2, 0.088)
                };
                if both_round(
                    &mut gate,
                    &mut rounds,
                    position,
                    position >= start + 40,
                    ALONE,
                    true,
                    plain,
                    round,
                ) {
                    verified.push(position);
                    position += round.0;
                } else {
                    position += 1;
                }
            }
            (gate, verified)
        };
        let (losing, verified) = trace(&|_| false);
        assert!(!losing.held_plain(), "{verified:?}");
        let probes: Vec<_> = verified
            .iter()
            .copied()
            .filter(|&at| at >= start + 40)
            .collect();
        let late = &probes[LONE_REPROBES as usize..];
        assert_eq!(
            (losing.late_reprobes, late.len()),
            (
                LONE_LATE_WAITS.len() as u32,
                LONE_LATE_WAITS.len() * LONE_LATE_BURST as usize
            ),
            "{verified:?}"
        );
        assert!(
            late.chunks(2)
                .all(|burst| burst[1] - burst[0] == u64::from(LONE_REPROBE_PLAIN)),
            "{late:?}"
        );
        assert!(!losing.burst_left);
        // the first burst's first probe pays: its second is not spent, the next probe is the next late wait's
        let first = late[0];
        let (paid, verified) = trace(&|at| at == first);
        let after: Vec<_> = verified.iter().copied().filter(|&at| at >= first).collect();
        assert_eq!(after.len(), 1 + LONE_LATE_BURST as usize, "{verified:?}");
        assert!(
            after[1] - after[0] > u64::from(LONE_LATE_WAITS[0]),
            "{after:?}"
        );
        assert_eq!(paid.late_reprobes, LONE_LATE_WAITS.len() as u32);
    }

    /// **A probe lost while prompts waited holds the seat only while they wait** (the review of 1184782df, its Medium 3):
    /// on a backend that parks nothing, a seat whose last acceptance probe loses beside a waiting prompt is held while
    /// that prompt waits, and once it is gone its own price decides again (it drafts), though no probe is left.
    ///
    /// **Mutation caught:** a lost probe's hold kept to the seat's end once the prompts it was read beside are gone.
    #[test]
    fn a_probe_lost_beside_waiting_prompts_holds_only_while_they_wait() {
        let plain = 0.00805;
        let mut gate = LoneGate {
            floor: Some((50, plain)),
            ..LoneGate::default()
        };
        let mut rounds = Executor::after(&gate);
        let beside = (1, 1);
        // held by its own price beside a prompt: two probes, both losing
        for position in 100..140 {
            both_round(
                &mut gate,
                &mut rounds,
                position,
                true,
                beside,
                false,
                plain,
                (1, 0.018),
            );
        }
        assert_eq!(gate.acceptance_probes, LONE_REPROBES);
        assert!(
            gate.probe_holds(beside),
            "the last probe lost, no probe left"
        );
        // the prompt is gone: its own price drafts
        assert!(!gate.probe_holds(ALONE));
        assert!(both_round(
            &mut gate,
            &mut rounds,
            141,
            false,
            ALONE,
            false,
            plain,
            (3, 0.018)
        ));
    }

    /// **A time probe that lost is held again through the time gate's own hold** (the review of 1184782df, its Medium 4):
    /// a request held below [`LONE_LATE_LEAST`] whose first early probe's round is read past it goes to its late probes on
    /// a parking backend (its next wait 64, not 8), and elsewhere it is let go: ten rounds of the same loss are sure.
    ///
    /// **Mutation caught:** a lost time probe setting `held_plain` alone (the next wait 8).
    #[test]
    fn a_lost_time_probe_is_held_through_the_time_gates_hold() {
        for (late_on, ratio) in [(true, None), (false, Some(1.05)), (false, None)] {
            let mut gate = LoneGate::default();
            gate.set_late_probes(late_on);
            run_trace(&mut gate, 3_000, 0.0408, 0.088, &[2; OPENING_ROUNDS]);
            assert_eq!(
                gate.reprobes, 1,
                "{late_on} {ratio:?}: the first early probe asked"
            );
            assert!(!gate.long);
            gate.fed_ratio = ratio;
            let mut rounds = Executor::after(&gate);
            rounds.ask(&mut gate);
            gate.proposed(4_100);
            rounds.dispatch(at(4_100, sample(0, true, 2, 0.088)));
            rounds.ask(&mut gate);
            assert!(gate.plain_now(4_102, false), "its round unjudged: plain");
            rounds.dispatch(at(4_102, sample(0, false, 1, 0.0408)));
            rounds.ask(&mut gate);
            assert!(gate.held_plain(), "{late_on} {ratio:?}");
            let (reprobes, wait) = match (late_on, ratio) {
                (true, _) => (LONE_REPROBES, LONE_LATE_WAITS[0]),
                (false, _) => (1, 0),
            };
            assert_eq!(gate.reprobes, reprobes, "{late_on} {ratio:?}");
            if wait > 0 {
                assert_eq!(gate.time_wait(), Some(wait), "{late_on} {ratio:?}");
            } else {
                assert_eq!(gate.time_wait(), None, "{late_on} {ratio:?}");
            }
        }
    }

    /// **A long seat its acceptance holds probes late too** ([`LONE_LATE_WAITS`]): past its early probes, once at each
    /// late wait from its last draft; a seat short of the length takes none, and its own price drafting again gives every
    /// probe back.
    ///
    /// **Mutation caught:** a late probe of a short seat, a late wait counted from the first hold, or no bound.
    #[test]
    fn a_long_seat_its_acceptance_holds_probes_late() {
        let wait = u64::from(LONE_REPROBE_PLAIN);
        for long in [false, true] {
            let mut gate = LoneGate::default();
            gate.set_late_probes(true);
            for position in 1..=20 {
                assert!(!gate.acceptance_probe(position, false, long));
                gate.proposed(position);
            }
            let mut last = 20;
            for _ in 0..LONE_REPROBES {
                assert!(gate.acceptance_probe(last + wait, true, long));
                gate.proposed(last + wait);
                last += wait;
            }
            for late in LONE_LATE_WAITS.map(u64::from) {
                assert!(!gate.acceptance_probe(last + late - 1, true, long));
                assert_eq!(gate.acceptance_probe_ahead(last + late, long), long);
                assert_eq!(gate.acceptance_probe(last + late, true, long), long);
                if long {
                    gate.proposed(last + late);
                    last += late;
                    // the burst's second probe, LONE_REPROBE_PLAIN after its first, counted in the same bound
                    assert!(!gate.acceptance_probe(last + wait - 1, true, long));
                    assert!(gate.acceptance_probe(last + wait, true, long));
                    gate.proposed(last + wait);
                    last += wait;
                }
            }
            for position in last + 1..last + 512 {
                assert!(
                    !gate.acceptance_probe(position, true, long),
                    "{long} {position}"
                );
            }
            // its own price drafts again: every probe is given back
            assert!(!gate.acceptance_probe(last + 512, false, long));
            gate.proposed(last + 512);
            assert!(gate.acceptance_probe(last + 512 + wait, true, long));
        }
    }

    /// **A seat its acceptance holds plain probes on the gate's schedule**: [`LONE_REPROBE_PLAIN`] positions after the
    /// last draft it proposed, [`LONE_REPROBES`] probes at most; a probe whose draft came back empty (a lookup miss)
    /// spends nothing and is asked again at the next position; a position asked twice answers once; the seat's own
    /// price drafting again gives its probes back.
    ///
    /// **Mutation caught:** the wait counted from the first ask instead of the last proposal, a probe spent by an answer
    /// whose draft was never proposed, a probe spent twice by one position's two proposals, no bound, a bound never
    /// given back, or a seat its acceptance holds settled plain (let go for good, so a price that turns back never drafts).
    #[test]
    fn a_request_its_acceptance_holds_probes_on_the_gates_schedule() {
        let mut gate = LoneGate::default();
        let wait = u64::from(LONE_REPROBE_PLAIN);
        // drafting on its own price to position 20, the last draft proposed there
        for position in 1..=20 {
            assert!(!gate.acceptance_probe(position, false, false));
            gate.proposed(position);
        }
        // held by its acceptance from 21: plain until the wait from its last draft runs out
        for position in 21..20 + wait {
            assert!(!gate.acceptance_probe(position, true, false), "{position}");
        }
        let first = 20 + wait;
        assert!(gate.acceptance_probe(first, true, false));
        // asked again at the position: the same answer
        assert!(gate.acceptance_probe(first, true, false));
        // its draft came back empty: nothing spent, asked again at the next position
        assert!(gate.acceptance_probe(first + 1, true, false));
        gate.proposed(first + 1);
        // (the second asker of the same position spends nothing more)
        gate.proposed(first + 1);
        assert_eq!(gate.acceptance_probes, 1);
        for position in first + 2..first + 1 + wait {
            assert!(!gate.acceptance_probe(position, true, false), "{position}");
        }
        let second = first + 1 + wait;
        assert!(gate.acceptance_probe(second, true, false));
        gate.proposed(second);
        assert_eq!(gate.acceptance_probes, LONE_REPROBES);
        // past its bound: plain while its price holds it, never settled (a price that turns back drafts again, below)
        for position in second + 1..second + 4 * wait {
            assert!(!gate.acceptance_probe(position, true, false), "{position}");
            assert!(!gate.settled_plain(), "{position}");
        }
        // its own price drafts again: the probes are given back
        let back = second + 4 * wait;
        assert!(!gate.acceptance_probe(back, false, false));
        assert!(!gate.settled_plain());
        gate.proposed(back);
        assert_eq!(gate.acceptance_probes, 0);
        assert!(!gate.acceptance_probe(back + wait - 1, true, false));
        assert!(gate.acceptance_probe(back + wait, true, false));
        // a new run asks afresh
        gate.reset();
        assert_eq!(
            (gate.last_proposed, gate.acceptance_probes, gate.asked_probe),
            (None, 0, None)
        );
    }

    /// **A request held where its drafter pays a pass a token probes to its end, and its lost probes cost a hundredth of its
    /// plain steps**, held by its acceptance or by time; one whose text turns drafts again. Past the two early probes a probe
    /// that lost 11 ms against a plain step of 15 waits for 74 of them, one that paid for none.
    #[test]
    fn a_held_request_pays_its_probes_back_and_probes_to_its_end() {
        const PLAIN: f64 = 0.015;
        const VERIFY: f64 = 0.026;
        let held = |gate: &mut LoneGate, from: u64, rounds: u64, tokens: u64| {
            let mut rounds_run = Executor::after(gate);
            let (mut length, mut probes, mut lost) = (from, Vec::new(), 0.0);
            for _ in 0..rounds {
                rounds_run.ask(gate);
                // (as the draft's length asks: the seat's own price holds it plain, a lost probe or not)
                let probes_now = !gate.plain_now(length, false) && {
                    let _ = gate.probe_holds((1, 0));
                    gate.acceptance_probe(length, true, false)
                };
                if probes_now {
                    gate.proposed(length);
                    probes.push(length);
                    lost += VERIFY - tokens as f64 * PLAIN;
                    rounds_run.dispatch(at(length, sample(0, true, tokens, VERIFY)));
                    length += tokens;
                } else {
                    rounds_run.dispatch(at(length, sample(0, false, 1, PLAIN)));
                    length += 1;
                }
            }
            (length, probes, lost)
        };
        let mut gate = LoneGate {
            floor: Some((1, PLAIN)),
            ..LoneGate::default()
        };
        gate.set_late_probes(true);
        gate.set_paid_probes(true);
        let (end, probes, lost) = held(&mut gate, 100, 2_000, 1);
        assert!(probes.len() > 20, "{probes:?}");
        let early = LONE_REPROBES as usize;
        assert!(
            probes[..early]
                .windows(2)
                .all(|own| own[1] - own[0] <= u64::from(LONE_REPROBE_PLAIN) + 2)
        );
        assert!(
            probes[early..]
                .windows(2)
                .all(|own| (74..=78).contains(&(own[1] - own[0]))),
            "{probes:?}"
        );
        assert!(lost < (0.01 + 0.002) * (end - 100) as f64 * PLAIN, "{lost}");
        assert!(!gate.settled_plain());
        // a probe that pays is owed nothing
        let (_, paid, _) = held(&mut gate, end, 200, 2);
        assert!(
            paid.windows(2)
                .skip(1)
                .all(|own| own[1] - own[0] <= u64::from(LONE_REPROBE_PLAIN) + 3),
            "{paid:?}"
        );
        // the time gate's hold: its probes wait as long, and it never lets the request go
        let mut timed = LoneGate::default();
        timed.set_late_probes(true);
        timed.set_paid_probes(true);
        let plain = run(&mut timed, 2_000, (PLAIN, VERIFY, 1), 2_000);
        assert!(timed.held_plain() && !timed.settled_plain());
        assert!(timed.counts().reprobes > 10, "{:?}", timed.counts());
        assert!(plain > 1_900, "{plain}");
        // elsewhere it is let go once it is sure
        let mut bounded = LoneGate::default();
        run(&mut bounded, 2_000, (PLAIN, VERIFY, 1), 2_000);
        assert_eq!(bounded.counts().reprobes, 1);
    }

    /// **A seat the time gate held, then its acceptance holds, probes from the last draft it proposed**: the positions
    /// the time gate held plain ask nothing, and they count toward the wait, so the probe comes no later than
    /// [`LONE_REPROBE_PLAIN`] plain steps after the seat's last draft, before its greedy steps may chain; a seat held by
    /// its acceptance from its first position waits from its first ask.
    ///
    /// **Mutation caught:** the wait counted from the first ask after the hold (a chain could start before the probe).
    #[test]
    fn a_hold_behind_the_time_judgement_probes_from_the_last_draft() {
        let mut gate = LoneGate::default();
        let wait = u64::from(LONE_REPROBE_PLAIN);
        for position in 1..=40 {
            assert!(!gate.acceptance_probe(position, false, false));
            gate.proposed(position);
        }
        // the time gate holds 41 to 46 plain (nothing asked), then the acceptance holds it
        let resumed = 47;
        let mut plain_in_a_row = resumed - 41;
        let mut position = resumed;
        while !gate.acceptance_probe(position, true, false) {
            plain_in_a_row += 1;
            position += 1;
        }
        assert_eq!(position, 40 + wait);
        // (under the passes after which its greedy steps may chain: the const assertion beside the wait)
        assert!(plain_in_a_row <= wait);
        // never proposed in this run: the wait runs from its first ask
        let mut fresh = LoneGate::default();
        assert!(!fresh.acceptance_probe(5, true, false));
        assert!(!fresh.acceptance_probe(4 + wait, true, false));
        assert!(fresh.acceptance_probe(5 + wait, true, false));
    }

    /// Prices of a lagged run: a chained plain step that fed nothing, one that fed the drafter, an unchained one, a
    /// verify round's seconds and its tokens.
    struct Prices {
        unfed: f64,
        fed: f64,
        unchained: f64,
        verify: f64,
        tokens: u64,
    }

    /// Runs the gate as the executor drives it: each round's sample read one round late, a plain step chained only where
    /// the gate asked for a plain run the round before (`chains` false: never), and fed while fewer than the drafters'
    /// idle passes ran since the last verify round; answers the rounds that stepped plain.
    fn run_lagged(
        gate: &mut LoneGate,
        start: u64,
        prices: &Prices,
        chains: bool,
        rounds: u64,
    ) -> u64 {
        run_lagged_as(gate, start, prices, chains, rounds, false)
    }

    /// [`run_lagged`] for a model whose seats rewind or not (`rewinds`, the gate's `plain_now` word).
    fn run_lagged_as(
        gate: &mut LoneGate,
        start: u64,
        prices: &Prices,
        chains: bool,
        rounds: u64,
        rewinds: bool,
    ) -> u64 {
        let mut plain_rounds = 0;
        let mut length = start;
        let mut pending: Option<LoneRoundSample> = None;
        let mut rides = false;
        let mut since_ask = u32::MAX;
        let first = gate.seen.map_or(0, |seen| seen + 1);
        gate.open_run(first);
        for dispatch in first..first + rounds {
            if let Some(sample) = pending.take() {
                gate.note(sample);
            }
            let stepped_plain = gate.plain_now(length, rewinds);
            pending = Some(if stepped_plain {
                plain_rounds += 1;
                let fed = since_ask < tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES;
                since_ask = since_ask.saturating_add(1);
                let chained = chains && rides;
                let seconds = match (chained, fed) {
                    (false, _) => prices.unchained,
                    (true, true) => prices.fed,
                    (true, false) => prices.unfed,
                };
                let read = LoneRoundSample {
                    chained,
                    fed,
                    ..at(length, sample(dispatch, false, 1, seconds))
                };
                length += 1;
                read
            } else {
                since_ask = 0;
                let read = at(length, sample(dispatch, true, prices.tokens, prices.verify));
                length += prices.tokens;
                read
            });
            rides = gate.plain_run();
        }
        plain_rounds
    }

    /// **The step that leaves the chain never prices the plain road, and only a step that fed nothing sets the floor**
    /// (2026-12-15, the R9700 pair's prose answer, and the review of b4578eb5f, its High 1): a code request measured its
    /// plain step at 8.6 ms, but its samples come a round late and the step after the measure, unchained (14.7 ms), was
    /// read as the measure's. And a chained step still feeds a drafter that was asked within its idle passes (8.6 ms
    /// against 7.4 unfed): such a step prices the request's own measure, read at the unfed price once the ratio is
    /// measured, never the floor kept across requests.
    ///
    /// **Mutation caught:** an unchained step read into a measure, a measure that lets the seat draft before its samples
    /// are read, a mean where the least is the price, a fed chained step setting the floor, a floor a later unfed step
    /// does not lower, or a fed step read at its own price where the ratio is measured.
    #[test]
    fn a_fed_step_never_prices_the_plain_road() {
        let code = Prices {
            unfed: 0.0074,
            fed: 0.0086,
            unchained: 0.0147,
            verify: 0.011,
            tokens: 3,
        };
        // the code answer drafts: its measures read fed chained steps, which set no floor
        let mut gate = LoneGate::default();
        run_lagged(&mut gate, 300, &code, true, 64);
        assert!(!gate.held_plain());
        assert_eq!(gate.counts().measures, 1, "its own fed price is its floor");
        let (_, price, floor, _) = gate.trace();
        assert!((price - 0.0086).abs() < 1e-9, "price {price}");
        assert_eq!(floor, None, "a fed step sets no floor");

        // a request held plain long enough to stop feeding: the unfed steps set the floor and, beside the fed ones at
        // comparable lengths, the ratio
        gate.reset();
        let prose = Prices {
            verify: 0.020,
            tokens: 1,
            ..code
        };
        run_lagged(&mut gate, 330, &prose, true, 256);
        assert!(gate.held_plain());
        let (_, _, floor, _) = gate.trace();
        let (_, floor) = floor.expect("an unfed floor");
        assert!((floor - 0.0074).abs() < 1e-9, "floor {floor}");
        let ratio = gate.fed_ratio.expect("a measured ratio");
        assert!((ratio - 0.0086 / 0.0074).abs() < 1e-6, "ratio {ratio}");

        // inside a measure an unchained step counts for nothing; a fed one is read at its unfed price
        let mut measure = LoneGate {
            measuring: 2,
            plain_at: 300,
            fed_ratio: Some(2.0),
            ..LoneGate::default()
        };
        measure.note(LoneRoundSample {
            chained: false,
            ..at(300, sample(1, false, 1, 0.0147))
        });
        assert_eq!(measure.measuring, 2);
        measure.note(LoneRoundSample {
            fed: true,
            ..at(301, sample(2, false, 1, 0.0172))
        });
        measure.note(at(302, sample(3, false, 1, 0.0090)));
        assert_eq!(measure.measuring, 0);
        assert!((measure.plain.0 - 0.0086).abs() < 1e-9);
        assert_eq!(measure.floor, Some((302, 0.0090)), "the unfed step alone");
        // a later unfed step lowers the floor and never raises it
        let mut low = LoneGate {
            floor: Some((100, 0.009)),
            ..LoneGate::default()
        };
        low.note(at(120, sample(1, false, 1, 0.008)));
        low.note(at(130, sample(2, false, 1, 0.012)));
        low.note(LoneRoundSample {
            fed: true,
            ..at(140, sample(3, false, 1, 0.005))
        });
        assert_eq!(low.floor, Some((100, 0.008)));
    }

    /// **A second lone request takes no plain measure where its verify token pays against the fed price the first
    /// measured** (2026-12-15, the GB10's maths answer): on a backend whose measured steps all feed the drafter no unfed
    /// floor is read, and every request measured afresh (two plain steps of 141 ms where a verify token cost 44). The fed
    /// price holds only under [`LONE_FED_FLOOR_OVER`]'s share, at no shorter a length, and for
    /// [`LONE_FED_FLOOR_RUNS`] runs.
    ///
    /// **Mutation caught:** the fed price not kept by a reset, read without its share, read at a shorter length than its
    /// own, or kept past its runs.
    #[test]
    fn a_second_lone_request_takes_no_plain_measure_against_the_fed_price() {
        // the GB10's maths answer: a fed chained step of 143 ms, 16-row verify rounds of 152 ms committing 9 tokens
        let maths = Prices {
            unfed: 0.130,
            fed: 0.143,
            unchained: 0.143,
            verify: 0.152,
            tokens: 9,
        };
        let mut gate = LoneGate::default();
        let first = run_lagged(&mut gate, 200, &maths, true, 40);
        assert!(first > 0, "the first request measures");
        assert_eq!(gate.counts().measures, 1);
        assert_eq!(gate.floor, None, "its steps fed: no unfed floor");
        let (at, fed) = gate.fed_floor.expect("a fed price");
        assert_eq!(at, 200 + 3 * 9);
        assert!((fed - 0.143).abs() < 1e-9, "fed {fed}");
        // a second request, as long or longer: no plain step at all
        gate.reset();
        assert_eq!(run_lagged(&mut gate, 1_500, &maths, true, 40), 0);
        assert_eq!(gate.counts().measures, 1);
        // a shorter one measures its own
        gate.reset();
        assert!(run_lagged(&mut gate, 100, &maths, true, 40) > 0);
        assert_eq!(gate.counts().measures, 2);
        // a verify token within the share of the fed price (the drafter's feed may be what it pays for) measures
        let close = Prices {
            verify: 0.143 * 9.0 / 1.2,
            ..maths
        };
        let mut near = LoneGate {
            fed_floor: Some((100, 0.143)),
            ..LoneGate::default()
        };
        assert!(run_lagged(&mut near, 200, &close, true, 40) > 0);
        assert_eq!(near.counts().measures, 1);
        // the fed price goes after its runs, and the request after them measures again
        let mut old = LoneGate {
            fed_floor: Some((100, 0.143)),
            ..LoneGate::default()
        };
        // a request counts once however many resets come before it (a request joins and leaves: two)
        for request in 0..u64::from(LONE_FED_FLOOR_RUNS) {
            old.reset();
            old.reset();
            old.open_run(request);
        }
        assert!(
            old.fed_floor.is_some(),
            "{} requests hold it",
            LONE_FED_FLOOR_RUNS
        );
        old.reset();
        old.open_run(u64::from(LONE_FED_FLOOR_RUNS));
        assert_eq!(old.fed_floor, None);
        assert!(run_lagged(&mut old, 200, &maths, true, 40) > 0);
        // a measure that reads no lower price does not refresh its age
        let mut kept = LoneGate {
            fed_floor: Some((100, 0.143)),
            fed_floor_runs: 5,
            ..LoneGate::default()
        };
        kept.lower_fed_floor(200, 0.150);
        assert_eq!(
            (kept.fed_floor, kept.fed_floor_runs),
            (Some((100, 0.143)), 5)
        );
        kept.lower_fed_floor(200, 0.140);
        assert_eq!(
            (kept.fed_floor, kept.fed_floor_runs),
            (Some((100, 0.140)), 0)
        );
    }

    /// **A fed price never outlives an unfed one** (the review of 83a1f0225, its High): a request measures its plain
    /// step at 15 ms fed, then reads an unfed chained step of 8 ms (a ratio of 1.875). The fed price kept across
    /// requests would let the next request's verify token of 10 ms skip its measure (10 under 15 over 1.25) and draft
    /// at a loss where a plain step costs 8; the unfed price drops it, so the next request measures and is held plain.
    /// The same on a model whose seats rewind (the Apple GPU's dense Gemma 4 with its DFlash drafter, NVIDIA's dense
    /// engine), whose plain steps all chain.
    ///
    /// **Mutation caught:** the fed price kept beside an unfed one, set again by a measure where an unfed price is known,
    /// or read by the skip where an unfed price stands.
    #[test]
    fn a_fed_price_never_outlives_an_unfed_one() {
        let prices = Prices {
            unfed: 0.008,
            fed: 0.015,
            unchained: 0.015,
            verify: 0.040,
            tokens: 4,
        };
        for rewinds in [false, true] {
            let mut gate = LoneGate::default();
            assert!(
                run_lagged_as(&mut gate, 200, &prices, true, 40, rewinds) > 0,
                "rewinds {rewinds}"
            );
            let (fed_at, fed) = gate.fed_floor.expect("a fed price");
            assert!((fed - 0.015).abs() < 1e-9, "fed {fed}");
            assert!(
                !gate.held_plain(),
                "10 ms a token against 15 fed: it drafts"
            );
            // the same request reads unfed chained steps of 8 ms beside its fed ones
            for (fed, seconds) in [
                (true, 0.015),
                (false, 0.008),
                (false, 0.008),
                (false, 0.008),
            ] {
                let dispatch = gate.seen.map_or(0, |seen| seen + 1);
                gate.note(LoneRoundSample {
                    fed,
                    ..at(fed_at, sample(dispatch, false, 1, seconds))
                });
            }
            assert_eq!(gate.fed_floor, None, "rewinds {rewinds}");
            assert_eq!(gate.floor, Some((fed_at, 0.008)));
            let ratio = gate.fed_ratio.expect("a ratio at comparable lengths");
            assert!((ratio - 1.875).abs() < 1e-9, "ratio {ratio}");
            // the next request measures (its fed steps read at 8 ms by the ratio) and is held plain
            let measures = gate.counts().measures;
            gate.reset();
            assert!(
                run_lagged_as(&mut gate, 1_500, &prices, true, 40, rewinds) > 0,
                "rewinds {rewinds}"
            );
            assert_eq!(gate.counts().measures, measures + 1);
            assert!(
                gate.held_plain(),
                "10 ms a token against 8 unfed: it steps plain"
            );
            assert_eq!(gate.fed_floor, None, "no measure sets it again");
        }
    }

    /// **A losing opening on a backend that never chains a seat with a drafter attached probes as before** (the review of
    /// b4578eb5f, its High 2: the Apple GPU's hybrid engine, NVIDIA's Stream engine for 16 steps after an ask): the
    /// measure takes no extra step, prices the request and the floor from its unchained steps as it always did, and
    /// measures no ratio, so the request is judged, probed and let go.
    ///
    /// **Mutation caught:** an extra step on a gate that never read a chained one, or the unchained price taken as a ratio.
    #[test]
    fn a_losing_opening_without_chaining_probes_as_before() {
        // an opening of one 12 ms step then 10 ms steps, never chained; a verify token of 11 ms loses
        let mut gate = LoneGate::default();
        let mut length = 2_000;
        let mut plain = 0;
        let mut first = true;
        for dispatch in 0..512 {
            if gate.plain_now(length, false) {
                plain += 1;
                let seconds = if std::mem::take(&mut first) {
                    0.012
                } else {
                    0.010
                };
                gate.note(LoneRoundSample {
                    chained: false,
                    fed: true,
                    ..at(length, sample(dispatch, false, 1, seconds))
                });
                length += 1;
            } else {
                gate.note(at(length, sample(dispatch, true, 2, 0.022)));
                length += 2;
            }
        }
        assert!(gate.held_plain());
        assert!(!gate.chained_seen);
        assert_eq!(gate.fed_ratio, None);
        let counts = gate.counts();
        assert_eq!(counts.reprobes, 1, "one probe, then sure");
        assert_eq!(
            counts.measure_steps,
            counts.measures * u64::from(LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS),
            "no extra step: {counts:?}"
        );
        assert!(plain > 0);
        // the same through the lagged driver: one measure, priced from its unchained steps
        let mut never = LoneGate::default();
        let prices = Prices {
            unfed: f64::NAN,
            fed: f64::NAN,
            unchained: 0.022,
            verify: 0.030,
            tokens: 2,
        };
        let plain = run_lagged(&mut never, 2_000, &prices, false, 256);
        assert_eq!(never.counts().measures, 1);
        assert!(
            plain <= u64::from(1 + LONE_PLAIN_SKIP + LONE_PLAIN_ROUNDS),
            "{plain}"
        );
        let (_, price, floor, _) = never.trace();
        assert!((price - 0.022).abs() < 1e-9, "price {price}");
        assert_eq!(
            floor.map(|(_, floor)| floor),
            Some(0.022),
            "its floor, as always"
        );
    }

    /// **A long request's fed steps never price a short one's** (the review of b4578eb5f, its High 3): the ratio is read
    /// only from fed and unfed steps at comparable lengths, so a 30 ms fed step at 100K and an 8 ms unfed one at 2K
    /// measure nothing, and the short request probes. And a run's first ask marks where it starts, so a round dispatched
    /// before it is never read (its Medium b).
    ///
    /// **Mutation caught:** fed timings kept across lengths, a ratio of incomparable lengths, or a reset that reads the
    /// round before the run's first ask.
    #[test]
    fn a_long_requests_fed_steps_never_price_a_short_one() {
        let mut gate = LoneGate::default();
        gate.note(LoneRoundSample {
            fed: true,
            ..at(100_000, sample(1, false, 1, 0.030))
        });
        gate.reset();
        gate.note(at(2_000, sample(2, false, 1, 0.008)));
        assert_eq!(gate.fed_ratio, None);

        // within one request the length moves past reach: the far fed step is passed over, not compared
        let mut moving = LoneGate::default();
        moving.note(LoneRoundSample {
            fed: true,
            ..at(1_000, sample(1, false, 1, 0.020))
        });
        for dispatch in 2..5 {
            moving.note(at(2_000, sample(dispatch, false, 1, 0.008)));
        }
        for dispatch in 5..8 {
            assert_eq!(moving.fed_ratio, None, "three of each before a ratio");
            moving.note(LoneRoundSample {
                fed: true,
                ..at(2_010, sample(dispatch, false, 1, 0.0082))
            });
        }
        let ratio = moving.fed_ratio.expect("comparable lengths");
        assert!((ratio - 0.0082 / 0.008).abs() < 1e-9);

        // a run opened after rounds it never read: the old run's last round is passed over
        let mut opened = LoneGate::default();
        opened.note(at(10, sample(4, false, 1, 0.010)));
        opened.reset();
        opened.open_run(9);
        opened.note(LoneRoundSample {
            verify: true,
            ..at(10, sample(8, true, 2, 0.010))
        });
        assert_eq!(
            opened.verify_rounds, 0,
            "dispatched before the run: never read"
        );
        opened.open_run(20);
        assert_eq!(opened.seen, Some(9), "only a run's first ask marks it");
    }

    /// **A probe is judged at what the rounds behind it cost**, and paid back for what it cost itself: three tokens in 46 ms
    /// lose against a plain step of 12.5, and the rounds behind it take 31.
    ///
    /// **Mutations caught:** the probe judged at its own seconds alone; a probe that keeps one token passed too; the wait
    /// behind a lost probe read off the cheaper round.
    #[test]
    fn a_probe_is_judged_at_what_the_rounds_behind_it_cost() {
        let probed = |committed, followed| {
            let mut gate = LoneGate {
                floor: Some((50, 0.0125)),
                reprobes: 1,
                probe_open: Some(OpenProbe {
                    time: true,
                    proposed_at: Some(4),
                    seats: ALONE,
                }),
                ..LoneGate::default()
            };
            gate.note(LoneRoundSample {
                warm: false,
                followed,
                ..at(100, sample(5, true, committed, 0.046))
            });
            (gate.held_plain(), gate.probe_wait)
        };
        assert_eq!(probed(3, Some(0.031)), (false, 0));
        assert!(probed(3, None).0, "no such price: its own seconds");
        let lost = probed(1, Some(0.031));
        assert_eq!(lost, probed(1, None));
        assert!(lost.0 && lost.1 > 0);
    }

    /// **A request is held on everything its rounds kept** (2026-12-26): the probe that opened with eight tokens, whose rounds
    /// behind it kept 2, 3, 1 and 1, drafts on; so does one whose last round, not published yet, kept ten.
    ///
    /// **Mutations caught:** the round behind plain steps left out of the price; read at its own seconds; the round in hand not
    /// asked; one published already asked again.
    #[test]
    fn a_request_is_held_on_everything_its_rounds_kept() {
        let judged = |first: u64, in_hand: Option<(u64, u64)>| {
            let mut gate = LoneGate {
                plain: (0.0131, 2.0),
                plain_fresh: 1,
                plain_at: 100,
                reprobes: LONE_REPROBES,
                ..LoneGate::default()
            };
            let mut length = 100;
            for (dispatch, tokens) in [first, 2, 3, 1, 1].into_iter().enumerate() {
                length += tokens;
                gate.note(LoneRoundSample {
                    warm: dispatch > 0,
                    followed: (dispatch == 0).then_some(0.0315),
                    ..at(
                        length,
                        sample(
                            1 + dispatch as u64,
                            true,
                            tokens,
                            if dispatch == 0 { 0.15 } else { 0.0315 },
                        ),
                    )
                });
            }
            if let Some((dispatch, tokens)) = in_hand {
                gate.judge_in_hand(at(length, sample(dispatch, true, tokens, 0.0315)));
            }
            gate.plain_now(length, true)
        };
        assert!(!judged(8, None), "the probe's first round kept eight");
        assert!(judged(1, None), "one token a round");
        assert!(!judged(1, Some((6, 10))), "the last round kept ten");
        assert!(judged(1, Some((6, 1))), "the last round kept one");
        assert!(judged(1, Some((5, 10))), "a round already read");
    }

    /// **No request is let go without a probe, though the steps that wait for one feed its drafter** (a fed step 8 % dearer): one
    /// probe where it loses, and a request whose rounds then pay a whole judgement long has its probes again.
    ///
    /// **Mutations caught:** let go at the judgement; two probes at 8 %; the probes never given back.
    #[test]
    fn no_request_is_let_go_without_a_probe() {
        let start = || LoneGate {
            floor: Some((50, 0.0125)),
            fed_ratio: Some(1.08),
            ..LoneGate::default()
        };
        let mut losing = start();
        run(&mut losing, 100, (0.0125, 0.031, 1), 200);
        assert!(losing.settled_plain());
        assert_eq!(losing.counts().reprobes, 1);
        let mut turned = start();
        run(&mut turned, 100, (0.0125, 0.031, 1), 12);
        assert!(turned.held_plain() && !turned.settled_plain());
        run(&mut turned, 200, (0.0125, 0.031, 6), 40);
        assert!(!turned.held_plain());
        assert_eq!((turned.counts().reprobes, turned.reprobes), (1, 0));
    }

    /// **A request whose drafts pay only without the switch does not go to and fro** (2026-12-26): each switch from plain steps
    /// costs 15 ms over a round behind another, and its rounds gain that back only slowly. Its acceptance probes are not
    /// given back; one whose rounds pay for the switch has them again. By time neither loses for sure, so neither is let go.
    ///
    /// **Mutations caught:** probes given back over any judgement that paid; the switch not counted; an acceptance probe given
    /// back at the first round that drafts.
    #[test]
    fn a_request_whose_drafts_do_not_pay_for_the_switch_stops_switching() {
        // a held request's second probe pays by the rounds behind it, then eight rounds keep two tokens in `round` each
        let drafted = |round: f64| {
            let mut gate = LoneGate {
                floor: Some((50, 0.0125)),
                held_plain: true,
                reprobes: 1,
                acceptance_probes: LONE_REPROBES,
                ..LoneGate::default()
            };
            let mut length = 100;
            while gate.plain_now(length, true) {
                length += 1;
            }
            gate.proposed(length);
            gate.note(LoneRoundSample {
                warm: false,
                followed: Some(0.031),
                ..at(length, sample(1, true, 3, 0.046))
            });
            gate.acceptance_probe(length + 1, false, false);
            let spent = gate.acceptance_probes;
            for dispatch in 2..10 {
                length += 3;
                assert!(!gate.plain_now(length, true));
                gate.note(at(length, sample(dispatch, true, 2, round)));
            }
            assert!(!gate.plain_now(length + 3, true));
            gate.acceptance_probe(length + 4, false, false);
            gate.hold();
            (spent, gate.acceptance_probes, gate.settled_plain())
        };
        // (15 ms of a switch; 6.5 back in the probe, then 0.7 a round or 5)
        assert_eq!(
            drafted(0.0243),
            (LONE_REPROBES, LONE_REPROBES, false),
            "it gained 12.1 of the 15 ms: no probe after the hold"
        );
        assert_eq!(drafted(0.020), (LONE_REPROBES, 0, false));
        // (no plain step measured yet: the switch is owed all the same)
        let mut opening = LoneGate {
            acceptance_probes: LONE_REPROBES,
            ..LoneGate::default()
        };
        opening.note(LoneRoundSample {
            warm: false,
            followed: Some(0.031),
            ..at(100, sample(1, true, 3, 0.046))
        });
        opening.acceptance_probe(101, false, false);
        assert_eq!(opening.acceptance_probes, LONE_REPROBES);
    }

    /// **A probe a drafter answers with nothing is spent** (2026-12-26), by acceptance and by time.
    ///
    /// **Mutations caught:** the probe left open (asked at every position); a time probe left open (the request never settles).
    #[test]
    fn a_probe_answered_with_nothing_is_spent() {
        let mut held = LoneGate::default();
        let mut asked = Vec::new();
        for position in 100..200 {
            if held.acceptance_probe(position, true, false) {
                held.asked_in_vain(position);
                held.asked_in_vain(position);
                asked.push(position);
            }
        }
        assert_eq!(asked, [108, 116]);
        let mut timed = LoneGate {
            held_plain: true,
            reprobes: 1,
            ..LoneGate::default()
        };
        let probes = (100..200).filter(|&length| {
            let probe = !timed.plain_now(length, true);
            if probe {
                timed.asked_in_vain(length);
            }
            probe
        });
        assert_eq!(probes.count(), 1);
        assert!(timed.settled_plain());
    }

    /// The plain steps one M5 Max read behind a verify round of Qwen4-35B-A3B (2026-12-27, ms): the first ones feed the drafter,
    /// one that starts the chain reads short, one whose sample came late reads two steps as one.
    const M5_FED: [f64; 8] = [7.6, 8.0, 16.2, 8.1, 7.4, 8.2, 15.9, 8.2];
    const M5_UNFED: [f64; 6] = [8.1, 8.2, 8.1, 8.0, 14.3, 8.2];

    /// **A fed step that costs nothing more is read as one, whatever its odd steps** (2026-12-27): the mean of the M5 Max's fed
    /// steps over its least unfed one is 1.24, their middles are one. A drafter whose feed costs 8 % is still seen.
    ///
    /// **Mutations caught:** a mean or a least in place of a middle; a ratio within the noise kept; a ratio from one step.
    #[test]
    fn the_price_of_a_fed_step_is_read_from_the_middle() {
        let read = |feed: f64| {
            let mut gate = LoneGate::default();
            let steps = M5_FED
                .map(|step| (step * feed, true))
                .into_iter()
                .chain(M5_UNFED.map(|step| (step, false)));
            for (dispatch, (step, fed)) in (1..).zip(steps) {
                gate.note(LoneRoundSample {
                    fed,
                    ..at(200, sample(dispatch, false, 1, step / 1e3))
                });
            }
            (
                gate.fed_ratio.expect("a ratio"),
                gate.known_plain(200).expect("a price"),
            )
        };
        assert_eq!(read(1.0), (1.0, 0.0081));
        let (ratio, plain) = read(1.083);
        assert!((1.05..1.10).contains(&ratio), "{ratio}");
        assert_eq!(plain, 0.0081);
    }

    /// **A request is let go only once its rounds say for sure that it loses** (2026-12-27): 2.6 tokens a round of 19 ms stand
    /// against a plain step of 8.1 (a break-even of 2.35), so a run of poor rounds and three lost probes hold it but never let
    /// it go, and it drafts again when its text turns. One that keeps 1.4 a round goes after its first probe.
    ///
    /// **Mutations caught:** a let-go by a count of probes; the evidence dropped at a probe; no let-go at all.
    #[test]
    fn a_request_is_let_go_only_when_its_loss_is_sure() {
        let answer = |opening: &[u64]| {
            let mut gate = LoneGate::default();
            let mut tokens = opening.to_vec();
            tokens.extend([1; 17]);
            let (plain, _) = run_trace(&mut gate, 300, 0.0081, 0.019, &tokens);
            (gate, plain)
        };
        let (gate, _) = answer(&[4, 1, 5, 2, 3, 1, 4, 6, 1, 3, 2, 5, 1, 4, 3, 1, 5, 2, 4, 6]);
        assert!(gate.counts().reprobes >= 3, "{:?}", gate.counts());
        assert!(!gate.settled_plain(), "its rounds paid as often as not");
        let (gate, plain) = answer(&[2, 1, 1, 2, 1, 2, 1, 1, 2, 1]);
        assert!(gate.settled_plain());
        assert_eq!(gate.counts().reprobes, 1);
        assert!(plain > 400, "plain to its end: {plain}");
    }
}
