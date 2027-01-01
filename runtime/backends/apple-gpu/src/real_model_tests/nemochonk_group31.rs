// =============================================================================
// File: nemochonk_group31.rs
// Description: NemoChonk Nano through the plugin tables on Metal: prompts through group 31 and decode steps through groups 15, 17 and 33 against the pinned texts and the CPU oracles, a row alone against the same row in a batch, and a seat's reset, bit for bit.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib real_model_tests::nemochonk_nano_ -- --ignored --nocapture --test-threads=1
// =============================================================================

//! **A row has the same bits everywhere**: alone and in a batch, as a prompt's row and as a decode step. Two loads hold
//! it, one whose plan names `lone-decode-row` (role 23), as the host's does for a decoder on this backend
//! ([`oracle_tokens`]), and one whose plan leaves it out ([`rows_alone_in_a_batch_and_after_a_reset`]): the role orders
//! nothing of this model. An engine that attended in `f32` for a lone decode row under it told another token at the
//! sixtieth of an answer ([`the_sixtieth_row`]).
//!
//! **A load reads fifty gigabytes**, so a run gathers what does not hold and names all of it at its end ([`Report`]). A
//! word that is refused where it should answer ends the run at once.
//!
//! Every rate printed here is this harness's, a diagnostic, taken without rest (`sustained`).

use super::*;
use crate::nano::NanoEngine;
use crate::platform::PlatformEngine;
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::time::Instant;
use tenta_device::plugin::error::PluginRefusal;
use tenta_device::plugin::repr::{
    GreedyPickRepr, PROMPT_PASS_CUT, PrefillChunkInput, SeatAcquireRepr, precision_role,
};

/// A file of the model beside five rows the external CPU oracle answered over it.
#[derive(Debug)]
pub(super) struct Release {
    /// The file, or the directory of a split pair, told by its length: reading it whole for a digest would double a
    /// load.
    file: &'static str,
    bytes: u64,
    /// Each row a vocabulary of logits and a hidden row, `f32` little-endian.
    oracle: &'static str,
    sha256: &'static str,
    /// The tokens the oracle read, one a row.
    inputs: [u32; 5],
}

pub(super) const Q3_K_XL: Release = Release {
    file: "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
    bytes: 49_906_151_968,
    oracle: "whole/q3.bin",
    sha256: "896c81ca0c4e49d8d43538f13f4233ef55b8413a654e0fb9d02512667863e662",
    inputs: [1, 4559, 2487, 4514, 1046],
};
pub(super) const MXFP4: Release = Release {
    file: "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
    bytes: 53_382_640_032,
    oracle: "whole/mxfp4.bin",
    sha256: "843b58ecaf1ef5746cf19de7ec53d18fedd242968f8f915bc62a9454f64bc041",
    inputs: [1, 4559, 2487, 4514, 1046],
};
/// Four types of expert weights and `IQ4_XS` dense projections.
pub(super) const IQ2_XXS: Release = Release {
    file: "whole/NemoChonk-Nano-95B-A7B-Preview-UD-IQ2_XXS.gguf",
    bytes: 26_760_020_512,
    oracle: "whole/iq2.bin",
    sha256: "e8de710474e2eecb62735057b9c28bd3ef83cdbdb4072ed5d1db37408d4e6136",
    inputs: [1, 4559, 2487, 4514, 1046],
};
pub(super) const Q4_K_XL: Release = Release {
    file: "nano-pair",
    bytes: 53_382_844_864,
    oracle: "whole/split.bin",
    sha256: "2123333e39b0fce2f915d5f08fc2c06fcd6c7791704e5bb1b6bf31340a61ba8c",
    inputs: [1, 35_909, 21_410, 27_649, 27_983],
};
/// The least cosine to an oracle row, as the probes hold it.
const NEAR: f64 = 0.95;
/// How far an oracle row's best logit lies ahead of its second where its pick is held too. The oracle's caches and
/// sums are not this engine's, so a row closer than this may pick the other one.
const DECIDED: f32 = 0.5;

pub(super) const VOCABULARY: usize = 262_144;
pub(super) const HIDDEN: usize = 3_072;
/// Positions a row attends to whole; the index picks the best ones beyond.
const LIMIT: usize = 2_048;
/// Tokens of one prompt call for one seat. The server writes a new prompt in chunks of 2,048, and one that continues a
/// cached prefix in chunks of 256.
pub(super) const CHUNK: usize = 512;
/// One more than a decode pass has rows.
pub(super) const SEATS: u32 = 33;
/// Five extents of [`LIMIT`] positions a seat: a text can cross the first one's end, and stand past the first wave of the index's
/// scores, which is four of them.
pub(super) const WINDOW: u64 = 10_240;
/// `P`: four seats take 212 MB of it, a state and two extents each.
const BUDGET: u64 = 2 << 30;
/// Decode steps behind each prompt that is compared bit for bit.
const STEPS: usize = 8;

/// The greeting's prompt, and its answer up to and with the end token.
pub(super) const GREETING: [u32; 16] = [
    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 35909, 4,
];
const GREETING_ANSWERS: usize = 81;
const GREETING_TEXT: &str = "2033d13a3d8719562c3380856a8349f79267f99379b337833c62910323229def";
pub(super) const END: u32 = 2;

pub(super) const PROMPT: [u32; 39] = [
    1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 19089, 1263, 3779,
    18798, 64674, 16702, 3309, 1263, 7356, 7301, 69481, 1327, 101_021, 1670, 1398, 1263, 72541,
    45493, 1413, 168_563, 1263, 23650, 78986, 1046, 4,
];
const TEXT_ANSWERS: usize = 256;

/// What the probes of this Mac answered behind a prompt of `tokens`. A text is the digest of its token ids.
struct Pinned {
    tokens: usize,
    /// The digest of the first logits, each widened to `f64`.
    logits: &'static str,
    /// The first eight tokens, where they were pinned.
    eight: Option<&'static str>,
    /// 256 tokens.
    text: &'static str,
}

/// The first is [`PROMPT`], the rest are [`extended`].
const PINNED: [Pinned; 4] = [
    Pinned {
        tokens: 39,
        logits: "5d8fbb317bac6d17f92516cbfbe84a7d986377ed162f7c618cfb9be418fec960",
        eight: None,
        text: "f80d9fd289ea77fa9c0eb7b18fd1e5c656766104c397ee302a04480c40cec875",
    },
    Pinned {
        tokens: 256,
        logits: "c38fdb925fcea7c56693b57998ff5237e58d7c6e680e5a93b4d06308004c2bf9",
        eight: Some("ab9dae58bbb4aa74157183d1bfc756cb700470cdd1dc697c00b29916ad05ba4d"),
        text: "093e00abe2634ffd69161c7ba9f83e7263897a5d693f4098c485d95744dfd647",
    },
    Pinned {
        tokens: 1_024,
        logits: "1c1e7372e34a4c8de00f7e06411953a0e9b1dfec141803a812f33a13c611f28c",
        eight: Some("03f684bfeff2e6d31f654ae0c54499efd152ce403d83abbda39934dbee17711e"),
        text: "ceb0b7b2ea22b0d89b8dca51f34aecff799df66785768e89aed1aec7abade782",
    },
    Pinned {
        tokens: 1_792,
        logits: "80d325473e8ee831da6f4779e00f396b69284c19962936a0a25169804c046ae6",
        eight: Some("ab9dae58bbb4aa74157183d1bfc756cb700470cdd1dc697c00b29916ad05ba4d"),
        text: "35eb2607c944ba321a6e8e2a80e776019125005c615f8190c7a554e75df6daae",
    },
];

/// [`PROMPT`] with its middle repeated to `count` tokens, as the probes lengthen it.
pub(super) fn extended(count: usize) -> Vec<u32> {
    let middle = PROMPT[14..38].iter().cycle().take(count - PROMPT.len());
    let tokens = PROMPT[..14].iter().chain(middle).chain(&PROMPT[14..]);
    let tokens: Vec<u32> = tokens.copied().collect();
    assert_eq!(tokens.len(), count);
    tokens
}

// ---- what a run found ---------------------------------------------------------------------------

/// What held and what did not, named together at the end of a run.
#[derive(Default)]
pub(super) struct Report {
    held: usize,
    broken: Vec<String>,
}

impl Report {
    pub(super) fn holds(&mut self, held: bool, what: impl FnOnce() -> String) {
        if held {
            self.held += 1;
            return;
        }
        let what = what();
        eprintln!("nano BROKEN {what}");
        self.broken.push(what);
    }

    /// Holds `got` to the very bits of `wanted`.
    pub(super) fn same_row(&mut self, got: &[u8], wanted: &[u8], what: impl FnOnce() -> String) {
        self.holds(got == wanted, || {
            let (got, wanted) = (row_floats(got), row_floats(wanted));
            let pairs = || got.iter().zip(&wanted);
            let other = pairs().filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let most = pairs().map(|(a, b)| (a - b).abs()).fold(0_f32, f32::max);
            format!(
                "{}: {other} of {} logits have other bits, the furthest {most:e} away, picks {:?} and {:?}",
                what(),
                wanted.len(),
                GreedyPickRepr::of_row(&got).chosen(),
                GreedyPickRepr::of_row(&wanted).chosen()
            )
        });
    }

    /// Holds a word to a refusal as invalid.
    fn refused<T>(&mut self, answer: PluginResult<T>, what: &str) {
        let answer = answer.map(|_| ());
        let invalid = matches!(
            answer,
            Err(PluginRefusal::PluginRefused {
                status: Status::INVALID,
                ..
            })
        );
        self.holds(invalid, || format!("{what} answered {answer:?}"));
    }

    pub(super) fn end(self, run: &str) {
        eprintln!("nano {run} held={} broken={}", self.held, self.broken.len());
        assert!(
            self.broken.is_empty(),
            "{run}: {} checks do not hold:\n{}",
            self.broken.len(),
            self.broken.join("\n")
        );
    }
}

/// The answer of a word that must not be refused.
pub(super) fn ran<T>(what: &str, answer: PluginResult<T>) -> T {
    answer.unwrap_or_else(|refusal| panic!("{what}: {refusal:?}: {}", last_reason()))
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn text_digest(ids: &[u32]) -> String {
    let bytes: Vec<u8> = ids.iter().flat_map(|id| id.to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

/// The probes' digest of a row: every logit widened to `f64`, its bits little-endian.
fn logits_digest(row: &[u8]) -> String {
    let wide = row_floats(row).into_iter().map(f64::from);
    let bytes: Vec<u8> = wide.flat_map(|x| x.to_bits().to_le_bytes()).collect();
    hex(&Sha256::digest(&bytes))
}

/// The greedy pick of a row, whose every logit is finite.
pub(super) fn pick(row: &[u8]) -> u32 {
    let row = row_floats(row);
    assert!(
        row.iter().all(|logit| logit.is_finite()),
        "a row with a logit that is no number: {}",
        last_reason()
    );
    GreedyPickRepr::of_row(&row).token
}

/// How near a row lies to its control.
struct Near {
    cosine: f64,
    /// Each one's pick is among the other's best five.
    in_five: bool,
}

impl Near {
    fn of(own: &[f32], wanted: &[f32]) -> Self {
        assert_eq!(own.len(), wanted.len());
        let dot = |a: &[f32], b: &[f32]| -> f64 {
            let pairs = a.iter().zip(b);
            pairs.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum()
        };
        let best = |row: &[f32]| {
            let mut order: Vec<usize> = (0..row.len()).collect();
            let down = |a: &usize, b: &usize| row[*b].total_cmp(&row[*a]).then(a.cmp(b));
            order.select_nth_unstable_by(5, down);
            order.truncate(5);
            order.sort_unstable_by(down);
            order
        };
        let (mine, theirs) = (best(own), best(wanted));
        Self {
            cosine: dot(own, wanted) / (dot(own, own) * dot(wanted, wanted)).sqrt(),
            in_five: mine.contains(&theirs[0]) && theirs.contains(&mine[0]),
        }
    }

    fn holds(&self) -> bool {
        self.cosine >= NEAR && self.in_five
    }
}

/// The oracle's logits over `release`, a row an input.
fn oracle_rows(release: &Release) -> Vec<Vec<f32>> {
    let path = PathBuf::from(tenta_test_models::path(release.oracle));
    let bytes = std::fs::read(&path)
        .unwrap_or_else(|error| panic!("the CPU oracle's rows at {}: {error}", path.display()));
    assert_eq!(
        hex(&Sha256::digest(&bytes)),
        release.sha256,
        "{} is another oracle",
        path.display()
    );
    let rows = row_floats(&bytes);
    let rows = rows.chunks(VOCABULARY + HIDDEN);
    rows.map(|row| row[..VOCABULARY].to_vec()).collect()
}

// ---- the model and its seats --------------------------------------------------------------------

pub(super) fn model(release: &Release) -> PathBuf {
    let path = PathBuf::from(tenta_test_models::path(release.file));
    let length = if path.is_dir() {
        let members = std::fs::read_dir(&path).expect("the pair's directory");
        members
            .map(|member| member.and_then(|member| std::fs::metadata(member.path())))
            .map(|member| member.map(|file| file.len()))
            .sum()
    } else {
        std::fs::metadata(&path).map(|file| file.len())
    };
    assert!(
        length.as_ref().is_ok_and(|&own| own == release.bytes),
        "the real-model test needs the {} bytes of {}: {length:?}",
        release.bytes,
        path.display()
    );
    path
}

/// The model bound under one budget as the server binds it, with [`SEATS`] seats taken. `lone` names `lone-decode-row`.
fn open(path: &Path, lone: bool) -> Stepping {
    open_with(path, lone, &[], (WINDOW, BUDGET))
}

/// [`open`] under the exact plan, with the window and the pool of the other runs.
pub(super) fn open_exact(path: &Path) -> Stepping {
    open(path, true)
}

/// What a decode row's matrices read beside prompts on the matrix units.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum DecodeRows {
    /// `f32`, as the exact plan's.
    Exact,
    /// 16-bit codes.
    Codes,
}

/// The same with its prompts on the matrix units, the trunk over INT8 blocks.
pub(super) fn open_on_units(path: &Path, decode: DecodeRows, window: u64) -> Stepping {
    open_on_units_in(path, decode, (window, BUDGET))
}

/// The original release bound with its prompt required on FP16 rows of the matrix units and its decode rows exact.
pub(super) fn open_on_half_units(path: &Path, window: u64) -> Stepping {
    open_on_half_units_in(path, (window, BUDGET))
}

pub(super) fn open_on_half_units_in(path: &Path, room: (u64, u64)) -> Stepping {
    let half = PrecisionRoleRepr::request(
        precision_role::PROMPT_ACTIVATION,
        PrecisionRoleRepr::REQUIRED,
        tenta_core_types::encoding_code::PLAN_FP16,
        [1, 0, 0, 0],
    );
    open_with(path, true, &[half], room)
}

/// [`open_on_units`] with a pool of so many bytes.
pub(super) fn open_on_units_in(path: &Path, decode: DecodeRows, room: (u64, u64)) -> Stepping {
    use tenta_core_types::encoding_code::{PLAN_INT16, PLAN_Q8_BLOCKS};
    let required = |role, encoding, parameters| {
        PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, encoding, parameters)
    };
    let mut asked = vec![required(
        precision_role::PROMPT_ACTIVATION,
        PLAN_Q8_BLOCKS,
        [0; 4],
    )];
    if decode == DecodeRows::Codes {
        asked.push(required(
            precision_role::DECODE_ACTIVATION,
            PLAN_INT16,
            [0; 4],
        ));
    }
    open_with(path, true, &asked, room)
}

fn open_with(
    path: &Path,
    lone: bool,
    asked: &[PrecisionRoleRepr],
    (window, bytes): (u64, u64),
) -> Stepping {
    let native = |role, parameters| {
        PrecisionRoleRepr::request(
            role,
            PrecisionRoleRepr::REQUIRED,
            PrecisionRoleRepr::NATIVE,
            parameters,
        )
    };
    // a plan names its roles in order, and the activations' come first
    let mut plan: Vec<_> = asked.iter().copied().chain(fp8_cache_plan()).collect();
    plan.push(native(precision_role::POOL_ACCOUNTING, [1, 0, 0, 0]));
    if lone {
        plan.push(native(precision_role::LONE_DECODE_ROW, [0; 4]));
    }
    let started = Instant::now();
    let mut stepping = Stepping::open_seated_planned(
        path,
        Seating::OneBudgetWindowed {
            seats: SEATS,
            bytes,
            window,
        },
        &plan,
    );
    assert_eq!(stepping.row_bytes, VOCABULARY * 4);
    assert!(
        stepping
            .plan_answers
            .iter()
            .all(PrecisionRoleRepr::honoured),
        "{:?}",
        stepping.plan_answers
    );
    for slot in 0..SEATS {
        assert_eq!(acquired(&mut stepping), slot, "the lowest free id");
    }
    eprintln!(
        "nano lone_decode_row={lone} loaded_and_seated_s={:.1}",
        started.elapsed().as_secs_f64()
    );
    stepping
}

pub(super) fn acquired(stepping: &mut Stepping) -> u32 {
    let workspace = stepping.seat(0);
    let taken = ran("a seat", stepping.adapter.acquire_seat(&workspace));
    assert_eq!(taken.exhausted, SeatAcquireRepr::EXHAUSTED_NONE);
    taken.seat
}

/// The blocks of sixteen positions `slot` holds.
fn held(stepping: &mut Stepping, slot: u32) -> u64 {
    let seat = stepping.seat(slot);
    let (capacity, _) = ran(
        "a seat's figures",
        stepping.adapter.get_seat_capacity(&seat),
    );
    capacity.held_blocks
}

// ---- requests -----------------------------------------------------------------------------------

/// `tokens` on `slot` from position zero through group 31, `cut` tokens a call: the row of the last one.
pub(super) fn prompt(stepping: &mut Stepping, slot: u32, tokens: &[u32], cut: usize) -> Vec<u8> {
    let end = tokens.len() as u64;
    let mut first = 0;
    let mut answered = Vec::new();
    for part in tokens.chunks(cut) {
        let next = first + part.len() as u64;
        let call = [(slot, next == end, first, part.to_vec())];
        answered = ran(
            "a prompt chunk",
            stepping.prefill_rows_ending(&call, &[Some(end)]),
        );
        first = next;
    }
    answered.pop().expect("the row of the deciding chunk")
}

/// One decode step alone in its call.
pub(super) fn step(stepping: &mut Stepping, slot: u32, token: u32, position: usize) -> Vec<u8> {
    let mut rows = ran(
        "a lone decode step",
        stepping.rows_of(&[(slot, token, position as u64)]),
    );
    rows.pop().expect("a row a step")
}

/// One request on its own: its prompt's row, then a row a decode step, and the greedy token of each.
struct Alone {
    prompt: Vec<u32>,
    rows: Vec<Vec<u8>>,
    picks: Vec<u32>,
}

impl Alone {
    fn of(stepping: &mut Stepping, slot: u32, tokens: &[u32], steps: usize) -> Self {
        let mut rows = vec![prompt(stepping, slot, tokens, CHUNK)];
        let mut picks = vec![pick(&rows[0])];
        for at in 0..steps {
            let row = step(stepping, slot, picks[at], tokens.len() + at);
            picks.push(pick(&row));
            rows.push(row);
        }
        Self {
            prompt: tokens.to_vec(),
            rows,
            picks,
        }
    }

    /// Decode step `at` on `slot`, with the token this request gave it.
    fn step(&self, slot: u32, at: usize) -> (u32, u32, u64) {
        (slot, self.picks[at], (self.prompt.len() + at) as u64)
    }

    /// Asks the same again on `slot`, its prompt cut every `cut` tokens, and holds every row.
    fn again(
        &self,
        stepping: &mut Stepping,
        report: &mut Report,
        slot: u32,
        cut: usize,
        what: &str,
    ) {
        let name = |row: &str| format!("{what}, prompt of {}, {row}", self.prompt.len());
        let row = prompt(stepping, slot, &self.prompt, cut);
        report.same_row(&row, &self.rows[0], || name("its row"));
        for at in 0..self.rows.len() - 1 {
            let mut rows = ran(
                "a lone decode step",
                stepping.rows_of(&[self.step(slot, at)]),
            );
            let row = rows.pop().expect("a row a step");
            report.same_row(&row, &self.rows[at + 1], || name(&format!("step {at}")));
        }
    }
}

/// The prompts of `asked` at once, request `i` on `seats[i]`: a chunk of every one that is not through, a call. Answers
/// their rows.
fn prompts_together(stepping: &mut Stepping, asked: &[&Alone], seats: &[u32]) -> Vec<Vec<u8>> {
    let mut rows = vec![Vec::new(); asked.len()];
    let longest = asked.iter().map(|one| one.prompt.len()).max();
    for first in (0..longest.unwrap_or(0)).step_by(CHUNK) {
        let (mut chunks, mut ends, mut deciding) = (Vec::new(), Vec::new(), Vec::new());
        for (at, (one, &slot)) in asked.iter().zip(seats).enumerate() {
            let left = one.prompt.get(first..).unwrap_or(&[]);
            if left.is_empty() {
                continue;
            }
            let part = &left[..left.len().min(CHUNK)];
            let decides = part.len() == left.len();
            if decides {
                deciding.push(at);
            }
            chunks.push((slot, decides, first as u64, part.to_vec()));
            ends.push(Some(one.prompt.len() as u64));
        }
        let answered = ran(
            "a call of several prompts",
            stepping.prefill_rows_ending(&chunks, &ends),
        );
        for (at, row) in deciding.into_iter().zip(answered) {
            rows[at] = row;
        }
    }
    rows
}

/// Decode step `at` of every request in one call, through group 15 or group 17 by turns and the seats in either order.
/// Answers the rows in the order of `asked`.
fn steps_together(
    stepping: &mut Stepping,
    asked: &[&Alone],
    seats: &[u32],
    at: usize,
) -> Vec<Vec<u8>> {
    let steps = asked
        .iter()
        .zip(seats)
        .map(|(one, &slot)| one.step(slot, at));
    let mut steps: Vec<_> = steps.collect();
    let backwards = at % 2 == 1;
    if backwards {
        steps.reverse();
    }
    let answered = if at % 4 < 2 {
        stepping.rows_of(&steps)
    } else {
        stepping.batched(&steps)
    };
    let mut rows = ran("a batch of decode steps", answered);
    if backwards {
        rows.reverse();
    }
    rows
}

/// Every request of `asked` at once, held to its rows alone.
fn together(stepping: &mut Stepping, report: &mut Report, asked: &[&Alone], seats: &[u32]) {
    let name = |one: &Alone, row: &str| {
        let (tokens, count) = (one.prompt.len(), asked.len());
        format!("one of {count} on seats {seats:?}, prompt of {tokens}, {row}")
    };
    let rows = prompts_together(stepping, asked, seats);
    for (row, one) in rows.iter().zip(asked) {
        report.same_row(row, &one.rows[0], || name(one, "its row"));
    }
    let steps = asked.iter().map(|one| one.rows.len() - 1).min();
    for at in 0..steps.unwrap_or(0) {
        let rows = steps_together(stepping, asked, seats, at);
        for (row, one) in rows.iter().zip(asked) {
            report.same_row(row, &one.rows[at + 1], || name(one, &format!("step {at}")));
        }
    }
}

/// A greedy text through the words a server calls, whose decode steps answer a pick and no row.
pub(super) struct Told {
    row: Vec<u8>,
    pub(super) ids: Vec<u32>,
}

pub(super) fn tell(
    stepping: &mut Stepping,
    slot: u32,
    tokens: &[u32],
    answers: usize,
    end: Option<u32>,
) -> Told {
    let started = Instant::now();
    let row = prompt(stepping, slot, tokens, CHUNK);
    let prompt_s = started.elapsed().as_secs_f64();
    let mut token = pick(&row);
    let mut ids = vec![token];
    let started = Instant::now();
    while ids.len() < answers && Some(token) != end {
        let at = (tokens.len() + ids.len() - 1) as u64;
        let (_, picks) = ran(
            "a greedy decode step",
            stepping.greedy_of(&[(slot, token, at)], &[1]),
        );
        token = picks[0]
            .chosen()
            .unwrap_or_else(|| panic!("a row with no number at {at}: {}", last_reason()));
        ids.push(token);
    }
    let decode_s = started.elapsed().as_secs_f64();
    let steps = ids.len() - 1;
    eprintln!(
        "nano told prompt={} prompt_ms={:.1} prompt_tokens_a_s={:.1} decode_steps={steps} decode_ms_a_step={:.2} \
         (harness diagnostic, sustained)",
        tokens.len(),
        prompt_s * 1e3,
        tokens.len() as f64 / prompt_s,
        decode_s * 1e3 / steps.max(1) as f64
    );
    Told { row, ids }
}

impl Told {
    /// Holds the first tokens of the text to a digest.
    fn holds(&self, report: &mut Report, tokens: usize, answers: usize, digest: &str) {
        let ids = self.ids.get(..answers).unwrap_or(&self.ids);
        let own = text_digest(ids);
        report.holds(own == digest, || {
            format!("prompt of {tokens}: {answers} tokens pinned as {digest}, told {own}: {ids:?}")
        });
    }
}

/// The greeting and the pinned texts, all on seat 0, so each one starts over on what the last one left. `text` is how
/// many answers each pinned text is told to.
fn tell_the_pinned(stepping: &mut Stepping, report: &mut Report, text: impl Fn(&Pinned) -> usize) {
    let greeting = tell(stepping, 0, &GREETING, 2 * GREETING_ANSWERS, Some(END));
    report.holds(greeting.ids.len() == GREETING_ANSWERS, || {
        format!("the greeting's answer has {} tokens", greeting.ids.len())
    });
    greeting.holds(report, GREETING.len(), GREETING_ANSWERS, GREETING_TEXT);
    for pinned in &PINNED {
        let told = tell(stepping, 0, &extended(pinned.tokens), text(pinned), None);
        let own = logits_digest(&told.row);
        report.holds(own == pinned.logits, || {
            format!(
                "prompt of {}: its logits are {own}, the probe's {}",
                pinned.tokens, pinned.logits
            )
        });
        if let Some(eight) = pinned.eight {
            told.holds(report, pinned.tokens, 8, eight);
        }
        if told.ids.len() == TEXT_ANSWERS {
            told.holds(report, pinned.tokens, TEXT_ANSWERS, pinned.text);
        }
    }
}

/// The oracle's five tokens on both roads: each one a prompt chunk of its own, then two as a prompt and three decoded.
fn hold_to_the_oracle(
    stepping: &mut Stepping,
    report: &mut Report,
    inputs: &[u32; 5],
    oracle: &[Vec<f32>],
) {
    let mut compare = |road: &str, at: usize, row: &[u8]| {
        let own = pick(row);
        let near = Near::of(&row_floats(row), &oracle[at]);
        let wanted = GreedyPickRepr::of_row(&oracle[at]).token;
        let best = oracle[at][wanted as usize];
        let others = (0_u32..).zip(&oracle[at]).filter(|&(id, _)| id != wanted);
        let ahead = best - others.map(|(_, &logit)| logit).fold(f32::MIN, f32::max);
        eprintln!(
            "nano oracle road={road} row={at} cosine={:.8} pick={own} the oracle's={wanted} ahead={ahead:.3}",
            near.cosine
        );
        report.holds(near.holds(), || {
            format!("{road}, oracle row {at}: cosine {:.8}", near.cosine)
        });
        if ahead >= DECIDED {
            report.holds(own == wanted, || {
                format!("{road}, oracle row {at}: picks {own}, not {wanted}")
            });
        }
    };
    for (at, &token) in inputs.iter().enumerate() {
        let call = [(0, true, at as u64, vec![token])];
        let rows = ran("an oracle token", stepping.prefill_rows(&call));
        compare("prompt", at, &rows[0]);
    }
    let row = prompt(stepping, 0, &inputs[..2], CHUNK);
    compare("decode", 1, &row);
    for (at, &token) in inputs.iter().enumerate().skip(2) {
        let row = step(stepping, 0, token, at);
        compare("decode", at, &row);
    }
}

/// Four prompts of other lengths: inside a pass, over the edge of one, and over the edge of a call.
fn four_prompts() -> [Vec<u32>; 4] {
    [
        GREETING.to_vec(),
        PROMPT.to_vec(),
        extended(300),
        extended(700),
    ]
}

/// The decode row of `one` behind its prompt on seat 0, marked as such in a group 31 call that begins with the prompt
/// of `beside` on seat 1. Answers the prompt's row and the decode row.
fn marked_beside_a_prompt(
    stepping: &mut Stepping,
    one: &Alone,
    beside: &Alone,
) -> (Vec<u8>, Vec<u8>) {
    prompt(stepping, 0, &one.prompt, CHUNK);
    let (slot, token, at) = one.step(0, 0);
    let call = [
        (1, true, 0, beside.prompt.clone()),
        (slot, true, at, vec![token]),
    ];
    let rows = ran(
        "a prompt beside a decode row",
        stepping.prefill_rows_marked(&call, &[], &[false, true]),
    );
    let [prompt, decode] = <[Vec<u8>; 2]>::try_from(rows).expect("two deciding chunks");
    (prompt, decode)
}

// ---- under lone-decode-row ----------------------------------------------------------------------

/// **The pinned texts and the oracle's rows under `lone-decode-row`**, which orders nothing of this model:
/// - the oracle's five rows, as prompt chunks and as decode steps;
/// - the greeting to its end token and 256 tokens behind 39, 256, 1,024 and 1,792;
/// - the row whose best two logits lie closest, alone and in a batch;
/// - lone rows twice, and in a batch of four, bit for bit.
///
/// **Mutation:** give a lone decode row a sum of another order or another width: the 39-token text and the sixtieth row
/// differ, and every lone row from its batch's.
pub(super) fn oracle_tokens() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let (path, oracle) = (model(&Q3_K_XL), oracle_rows(&Q3_K_XL));
    let mut stepping = open(&path, true);
    let mut report = Report::default();

    hold_to_the_oracle(&mut stepping, &mut report, &Q3_K_XL.inputs, &oracle);
    tell_the_pinned(&mut stepping, &mut report, |_| TEXT_ANSWERS);
    the_sixtieth_row(&mut stepping, &mut report);

    let prompts = four_prompts();
    let alone = prompts
        .each_ref()
        .map(|tokens| Alone::of(&mut stepping, 0, tokens, STEPS));
    for one in &alone {
        one.again(&mut stepping, &mut report, 2, CHUNK, "a lone request twice");
    }
    together(&mut stepping, &mut report, &alone.each_ref(), &[0, 1, 2, 3]);

    drop(stepping);
    executor::reset();
    report.end("oracle_tokens");
}

/// **The row behind 59 answers of [`PROMPT`]**, whose best two tokens lie 2e-5 apart: an error of one part in a million
/// tells the other one, and every token behind it. It is held to both tokens, and to its bits in a batch.
fn the_sixtieth_row(stepping: &mut Stepping, report: &mut Report) {
    const BEST: [u32; 2] = [1413, 1046];
    let one = Alone::of(stepping, 0, &PROMPT, 59);
    let row = row_floats(&one.rows[59]);
    let mut order: Vec<u32> = (0..VOCABULARY as u32).collect();
    order.sort_unstable_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]).then(a.cmp(&b)));
    let apart = row[order[0] as usize] - row[order[1] as usize];
    eprintln!("nano sixtieth row best={:?} apart={apart:e}", &order[..2]);
    report.holds(order[..2] == BEST && apart < 1e-4, || {
        format!(
            "the sixtieth row's best are {:?}, {apart:e} apart",
            &order[..2]
        )
    });
    together(stepping, report, &[&one, &one], &[1, 3]);
}

// ---- the other quantizations ---------------------------------------------------------------------

/// The oracle's rows on both roads, the greeting told to its end token, and two requests alone and together, bit for
/// bit. No text of these files is pinned: the oracle's rows are what they are held to.
pub(super) fn against_its_oracle(release: &Release) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let (path, oracle) = (model(release), oracle_rows(release));
    let mut stepping = open(&path, true);
    let mut report = Report::default();
    hold_to_the_oracle(&mut stepping, &mut report, &release.inputs, &oracle);

    let told = tell(&mut stepping, 0, &GREETING, TEXT_ANSWERS, Some(END));
    eprintln!("nano greeting ids={:?}", told.ids);
    report.holds(told.ids.last() == Some(&END), || {
        format!("the greeting's answer does not end in {TEXT_ANSWERS} tokens")
    });

    let alone = [GREETING.to_vec(), extended(300)]
        .map(|tokens| Alone::of(&mut stepping, 0, &tokens, STEPS));
    together(&mut stepping, &mut report, &alone.each_ref(), &[2, 1]);
    drop(stepping);
    executor::reset();
    report.end(release.file);
}

// ---- prompts on the matrix units -----------------------------------------------------------------

/// **A row's bits are its own under the FP16 prompt plan**: a prompt's cut anywhere, inside a tile, a pass and an extent;
/// beside other requests; and on both sides of 2,048 positions, where the index picks what a row attends to. A prompt's
/// row is not a decode step's here, so each is held to its own kind. The oracle's rows are held as the exact plan's are.
///
/// **Mutation:** let a pass begin where its chunk does, or give the narrow tile another order of sums: the cut prompts
/// differ.
///
/// A decode row over 16-bit codes is held the same way: alone, beside others and in every pass the forms of its products
/// differ in.
pub(super) fn prompts_on_the_matrix_units(release: &Release, decode: DecodeRows) {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let (path, oracle) = (model(release), oracle_rows(release));
    let mut stepping = open_on_units(&path, decode, WINDOW);
    let mut report = Report::default();
    hold_to_the_oracle(&mut stepping, &mut report, &release.inputs, &oracle);

    let told = tell(&mut stepping, 0, &GREETING, TEXT_ANSWERS, Some(END));
    eprintln!("nano greeting ids={:?}", told.ids);
    report.holds(told.ids.last() == Some(&END), || {
        format!("the greeting's answer does not end in {TEXT_ANSWERS} tokens")
    });

    rows_keep_their_bits(&mut stepping, &mut report);
    drop(stepping);
    executor::reset();
    report.end(release.file);
}

/// **A row on the matrix units has its own bits**: however its prompt is cut, on any seat, beside other seats' steps and
/// prompts, among short ones and in a verify, on both sides of [`LIMIT`] positions.
pub(super) fn rows_keep_their_bits(stepping: &mut Stepping, report: &mut Report) {
    let prompts = [PROMPT.to_vec(), extended(700), extended(LIMIT + 90)];
    let alone = prompts
        .each_ref()
        .map(|tokens| Alone::of(stepping, 0, tokens, STEPS));
    for (one, cuts) in alone
        .iter()
        .zip([&[1, 7][..], &[33, 256], &[511, WINDOW as usize]])
    {
        for &cut in cuts {
            let what = format!("cut every {cut}");
            one.again(stepping, report, 1, cut, &what);
        }
    }
    together(stepping, report, &alone.each_ref(), &[3, 0, 2]);
    let [short, middle, long] = alone.each_ref();
    // its steps begin where every position is attended to and end where the index picks
    let crossing = Alone::of(stepping, 0, &extended(LIMIT - 3), STEPS);
    several_seats_a_pass(stepping, report, &[short, middle, long, &crossing]);
    long_rows_among_short(stepping, report);
    several_prompts_a_pass(stepping, report, &[short, middle, long, &crossing]);
    verified_rows(stepping, report, &[short, middle, long, &crossing]);
}

/// Lends the engine behind `stepping`.
pub(super) fn with_nano<R>(stepping: &mut Stepping, body: impl FnOnce(&mut NanoEngine) -> R) -> R {
    let model = stepping.seat(0).model.0.raw;
    let lent = executor::backend().with_engine(model, |engine, _, _| match engine {
        PlatformEngine::Nano(engine) => body(engine),
        _ => panic!("another engine serves the file"),
    });
    lent.expect("an engine")
}

pub(super) fn records(stepping: &mut Stepping, slot: u32) -> [u8; 32] {
    let bytes = with_nano(stepping, |engine| engine.records(slot as usize));
    Sha256::digest(&bytes).into()
}

/// **A decode row and what it leaves in its seat are its own beside any others**: every seat of the load decodes, seat `s`
/// what `asked[s % 4]` asked, in calls of all of them, which are two passes, down to two, some seats past the index's limit
/// beside others under it and some over it within the steps. Each row is held to the row alone, and each seat's matrices,
/// histories and codes at the end to those of a seat that stepped alone. Then a seat whose matrix has no number answers
/// none while the others go on, and starts again; and a call with one wrong step moves nobody.
///
/// **Mutation:** give two seats of a pass one word of status, or one room of scores: the rows beside the seat with no
/// number, or those of the long prompts, differ.
fn several_seats_a_pass(stepping: &mut Stepping, report: &mut Report, asked: &[&Alone; 4]) {
    /// The seats of a call at each step: two passes, a whole one, and counts whose rows fill no tile of a product.
    const TOGETHER: [usize; STEPS] = [SEATS as usize, 32, 21, 13, 8, 5, 3, 2];
    let of = |slot: u32| asked[slot as usize % asked.len()];
    let wanted = asked.map(|one| {
        prompt(stepping, 0, &one.prompt, CHUNK);
        for at in 0..STEPS {
            ran("a lone step", stepping.rows_of(&[one.step(0, at)]));
        }
        records(stepping, 0)
    });
    // every step has another count of seats, and other seats stand first in it
    let calls = |at: usize| {
        let seats = (0..SEATS).map(move |place| (place + 2 * at as u32) % SEATS);
        let seats = seats.collect::<Vec<_>>();
        let calls = seats.chunks(TOGETHER[at]).map(<[u32]>::to_vec);
        calls.collect::<Vec<_>>()
    };
    let step_all = |stepping: &mut Stepping, report: &mut Report, at: usize, none: Option<u32>| {
        for seats in calls(at) {
            let steps = seats.iter().map(|&slot| of(slot).step(slot, at));
            let steps = steps.collect::<Vec<_>>();
            let rows = ran("several seats' steps", stepping.rows_of(&steps));
            for (&slot, row) in seats.iter().zip(&rows) {
                let what = || format!("step {at} of seat {slot} in a call of {seats:?}");
                if none == Some(slot) {
                    let silent = row_floats(row).iter().all(|logit| logit.is_nan());
                    report.holds(silent, || format!("{} has numbers", what()));
                } else {
                    report.same_row(row, &of(slot).rows[at + 1], what);
                }
            }
        }
    };
    for slot in 0..SEATS {
        prompt(stepping, slot, &of(slot).prompt, CHUNK);
    }
    for at in 0..STEPS {
        step_all(stepping, report, at, None);
    }
    for slot in 0..SEATS {
        let own = records(stepping, slot);
        report.holds(own == wanted[slot as usize % asked.len()], || {
            format!("seat {slot} holds other records than one that stepped alone")
        });
    }

    // seat 2 is past the limit, so its index and its attention have no number either
    let lost = 2;
    for slot in 0..SEATS {
        prompt(stepping, slot, &of(slot).prompt, CHUNK);
    }
    with_nano(stepping, |engine| engine.spoil(lost as usize));
    for at in 0..2 {
        step_all(stepping, report, at, Some(lost));
    }
    let row = prompt(stepping, lost, &of(lost).prompt, CHUNK);
    report.same_row(&row, &of(lost).rows[0], || {
        "the prompt behind a lost seat".to_owned()
    });
    for at in 0..2 {
        let rows = ran("a lone step", stepping.rows_of(&[of(lost).step(lost, at)]));
        report.same_row(&rows[0], &of(lost).rows[at + 1], || {
            format!("step {at} behind a lost seat")
        });
    }

    let before = (0..SEATS).map(|slot| records(stepping, slot));
    let before = before.collect::<Vec<_>>();
    let steps = (0..4)
        .map(|slot| of(slot).step(slot, 2))
        .collect::<Vec<_>>();
    let mut wrong = steps.clone();
    wrong[3].2 += 1;
    report.refused(
        stepping.rows_of(&wrong),
        "a call whose last step is past what its seat holds",
    );
    let twice = [steps[0], steps[1], steps[0]];
    let answer = stepping.rows_of(&twice).map(|_| ());
    report.holds(answer.is_err(), || {
        "a call that steps a seat twice ran".to_owned()
    });
    for (slot, before) in (0..SEATS).zip(before) {
        let now = records(stepping, slot);
        report.holds(now == before, || {
            format!("a refused call moved seat {slot}")
        });
    }
    step_all(stepping, report, 2, None);
}

/// **A verify's rows are the rows single steps answer, and the kept ones are all it leaves**: seats of other lengths, one
/// past the index's limit and one that crosses it, verify runs of one to four tokens in one call, whose first tokens are
/// their requests' own and the rest others. Each row up to the first wrong token is held to the request's step, each commit
/// keeps from none of them to all, and between verifies some seats decode a plain row in one call with others. At the end
/// every seat's matrices, histories and codes are those of a seat that only stepped. Then a prompt behind
/// a verify stores the rows that wait, whole or by its blocks, and a verify that a seat's lost matrix silences answers no
/// number while the other seat's of its call has every one.
///
/// **Mutation:** store a verify's own rows, or read the waiting rows' rates from the plane the pass writes: the rows behind
/// the first commit differ.
fn verified_rows(stepping: &mut Stepping, report: &mut Report, asked: &[&Alone; 4]) {
    const SEATED: u32 = 8;
    let of = |slot: u32| asked[slot as usize % asked.len()];
    let wanted = asked.map(|one| {
        prompt(stepping, 0, &one.prompt, CHUNK);
        for at in 0..STEPS {
            ran("a lone step", stepping.rows_of(&[one.step(0, at)]));
        }
        records(stepping, 0)
    });
    for slot in 0..SEATED {
        prompt(stepping, slot, &of(slot).prompt, CHUNK);
    }
    // the steps each seat has taken
    let mut taken = [0_usize; SEATED as usize];
    let mut round = 0;
    while taken.iter().any(|&own| own < STEPS) {
        let (mut runs, mut steps) = (Vec::new(), Vec::new());
        for slot in 0..SEATED {
            let (one, at) = (of(slot), taken[slot as usize]);
            let left = STEPS - at;
            if left == 0 {
                continue;
            }
            // a seat verifies in turn with plain steps, and its last row is always one
            if left == 1 || (round + slot as usize) % 3 == 2 {
                steps.push(one.step(slot, at));
                continue;
            }
            // one row is kept as it ran, and four are the most a seat has room for
            let rows = (1 + (round + slot as usize) % 4).min(left);
            // a plain step is every seat's last, so nothing waits at the end
            let right = match rows {
                1 => 1,
                _ => ((round * 5 + slot as usize * 3) % (rows + 1)).min(left - 1),
            };
            let mut tokens = one.picks[at..at + rows].to_vec();
            tokens[right.max(1).min(rows)..]
                .iter_mut()
                .for_each(|token| *token = (*token + 977) % 4_096);
            let first = (one.prompt.len() + at) as u64;
            runs.push(((slot, first, tokens), right, at));
        }
        if !runs.is_empty() {
            let asked = runs.iter().map(|own| own.0.clone()).collect::<Vec<_>>();
            let rows = ran("a verify of several seats", stepping.verify(&asked));
            let mut rows = rows.iter();
            let mut commits = Vec::new();
            for ((slot, first, tokens), right, at) in &runs {
                let one = of(*slot);
                for (row, answered) in rows.by_ref().take(tokens.len()).enumerate() {
                    if row < (*right).max(1) {
                        report.same_row(answered, &one.rows[at + row + 1], || {
                            format!(
                                "row {row} of {} verified at {first} on seat {slot}",
                                tokens.len()
                            )
                        });
                    }
                }
                commits.push((*slot, *right as u64));
                taken[*slot as usize] += right;
            }
            ran("the commits", stepping.commit(&commits));
        }
        if !steps.is_empty() {
            let rows = ran("plain steps beside", stepping.rows_of(&steps));
            for (row, (slot, _, position)) in rows.iter().zip(&steps) {
                let at = taken[*slot as usize];
                report.same_row(row, &of(*slot).rows[at + 1], || {
                    format!("the plain step at {position} on seat {slot} behind a verify")
                });
                taken[*slot as usize] += 1;
            }
        }
        round += 1;
    }
    for slot in 0..SEATED {
        let own = records(stepping, slot);
        report.holds(own == wanted[slot as usize % asked.len()], || {
            format!("seat {slot} holds other records than one that never verified")
        });
    }
    eprintln!("nano verified {round} rounds");

    // a prompt behind a verify stores the rows that wait, whole or stopped at every block's end
    let one = asked[0];
    for (slot, by_blocks) in [(0, false), (1, true)] {
        prompt(stepping, slot, &one.prompt, CHUNK);
        let first = one.prompt.len() as u64;
        let run = [(slot, first, one.picks[..3].to_vec())];
        ran("a verify", stepping.verify(&run));
        ran("its commit", stepping.commit(&[(slot, 3)]));
        let longer = Alone {
            prompt: [
                &one.prompt[..],
                &one.picks[..3],
                &one.prompt[..40.min(one.prompt.len())],
            ]
            .concat(),
            rows: Vec::new(),
            picks: Vec::new(),
        };
        let part = first as usize + 3..longer.prompt.len();
        let rows = if by_blocks {
            portions_by_blocks(stepping, &[(slot, &longer, part)], |_, _| {}).0
        } else {
            ran(
                "a prompt behind it",
                portions_call(stepping, &[(slot, &longer, part)], 0),
            )
        };
        let own = records(stepping, slot);
        prompt(stepping, 2, &one.prompt, CHUNK);
        for at in 0..3 {
            ran("a lone step", stepping.rows_of(&[one.step(2, at)]));
        }
        let part = first as usize + 3..longer.prompt.len();
        let plain = ran(
            "the same prompt",
            portions_call(stepping, &[(2, &longer, part)], 0),
        );
        report.same_row(&rows[0], &plain[0], || {
            format!("a prompt behind a verify, by blocks {by_blocks}")
        });
        report.holds(own == records(stepping, 2), || {
            format!("a prompt behind a verify leaves other records, by blocks {by_blocks}")
        });
    }

    // seat 3's matrix has no number: its rows answer none, seat 2's go on, and seat 3 starts again
    for slot in [2, 3] {
        prompt(stepping, slot, &of(slot).prompt, CHUNK);
    }
    with_nano(stepping, |engine| engine.spoil(3));
    let run = |slot: u32| {
        (
            slot,
            of(slot).prompt.len() as u64,
            of(slot).picks[..2].to_vec(),
        )
    };
    let rows = ran(
        "a verify beside a lost seat",
        stepping.verify(&[run(2), run(3)]),
    );
    for (at, row) in rows[..2].iter().enumerate() {
        report.same_row(row, &of(2).rows[at + 1], || {
            format!("row {at} beside a lost seat")
        });
    }
    report.holds(
        rows[2..]
            .iter()
            .flat_map(|row| row_floats(row))
            .all(f32::is_nan),
        || "a verify of a lost seat has numbers".to_owned(),
    );
    ran("the commits", stepping.commit(&[(2, 2), (3, 1)]));
    let row = ran("a step of a lost seat", {
        let one = of(3);
        stepping.rows_of(&[(3, one.picks[1], one.prompt.len() as u64 + 1)])
    });
    report.holds(
        row_floats(&row[0]).iter().all(|logit| logit.is_nan()),
        || "a lost seat found its numbers again".to_owned(),
    );
    let row = prompt(stepping, 3, &of(3).prompt, CHUNK);
    report.same_row(&row, &of(3).rows[0], || {
        "the prompt behind a lost verify".to_owned()
    });
}

/// **The long rows of a round and its short ones are each their own, however many of either it has**: in rounds of 32 seats and
/// of 8, one to twenty stand past the index's limit, first in the round, last and spread over it, and one in five of them so
/// far past it that its index is scored in a second wave. Each row is held to the row alone, and what each seat holds at the
/// end to a seat that stepped alone.
fn long_rows_among_short(stepping: &mut Stepping, report: &mut Report) {
    /// The seats of a round and how many of them are long, by how many of all seats are.
    const ROUNDS: [(usize, &[(usize, usize)]); 2] =
        [(1, &[(32, 1)]), (20, &[(8, 1), (8, 3), (8, 7), (32, 20)])];
    /// The long ones first, last, and spread.
    const ORDERS: usize = 3;
    let asked = [39, 700, LIMIT + 90, 4 * LIMIT + 60].map(|tokens| {
        let one = Alone::of(stepping, 0, &extended(tokens), STEPS);
        (one, records(stepping, 0))
    });
    for (all_long, rounds) in ROUNDS {
        let of = |slot: usize| match slot {
            slot if slot >= all_long => &asked[slot % 2],
            slot => &asked[if slot.is_multiple_of(5) { 3 } else { 2 }],
        };
        for slot in 0..SEATS {
            let one = &of(slot as usize).0;
            let row = prompt(stepping, slot, &one.prompt, CHUNK);
            report.same_row(&row, &one.rows[0], || format!("the prompt of seat {slot}"));
        }
        let mut stepped = [0; SEATS as usize];
        let mut round = |stepping: &mut Stepping, report: &mut Report, seats: &[usize]| {
            let steps = seats
                .iter()
                .map(|&slot| of(slot).0.step(slot as u32, stepped[slot]));
            let steps = steps.collect::<Vec<_>>();
            let rows = ran("a round of long and short rows", stepping.rows_of(&steps));
            let long = seats.iter().filter(|&&slot| slot < all_long).count();
            for (&slot, row) in seats.iter().zip(&rows) {
                let at = stepped[slot];
                report.same_row(row, &of(slot).0.rows[at + 1], || {
                    format!("step {at} of seat {slot}, {long} long of {seats:?}")
                });
                stepped[slot] += 1;
            }
            (0..SEATS as usize)
                .filter(|&slot| stepped[slot] < STEPS)
                .collect::<Vec<_>>()
        };
        // the seats of a kind take turns
        let kinds = [(0, all_long), (all_long, SEATS as usize - all_long)];
        let mut turn = [0; 2];
        let mut left = Vec::new();
        for (&(count, long), order) in rounds
            .iter()
            .flat_map(|own| (0..ORDERS).map(move |at| (own, at)))
        {
            let is_long = |place: usize| match order {
                0 => place < long,
                1 => place >= count - long,
                _ => place * long / count != (place + 1) * long / count,
            };
            let seats = (0..count).map(|place| {
                let kind = usize::from(!is_long(place));
                let (first, among) = kinds[kind];
                turn[kind] += 1;
                first + (turn[kind] - 1) % among
            });
            left = round(stepping, report, &seats.collect::<Vec<_>>());
        }
        while !left.is_empty() {
            left = round(stepping, report, &left);
        }
        for slot in 0..SEATS {
            let own = records(stepping, slot);
            report.holds(own == of(slot as usize).1, || {
                format!("seat {slot} of {all_long} long ones holds other records than one that stepped alone")
            });
        }
    }
}

/// A part of a prompt in a call of several: its seat, the request, and the positions of its prompt.
type Portion<'a> = (u32, &'a Alone, Range<usize>);

/// One group 31 call of `portions`, whose pass may stop at a block's end after `cut_ms` milliseconds, never for zero. A
/// portion that ends its prompt decides.
fn portions_call(
    stepping: &mut Stepping,
    portions: &[Portion<'_>],
    cut_ms: u16,
) -> PluginResult<Vec<Vec<u8>>> {
    let inputs = portions
        .iter()
        .map(|(slot, one, positions)| PrefillChunkInput {
            slot: *slot,
            decides: positions.end == one.prompt.len(),
            decode_row: false,
            first_position: positions.start as u64,
            tokens: &one.prompt[positions.clone()],
            prompt_end: one.prompt.len() as u64,
        });
    let inputs = inputs.collect::<Vec<_>>();
    let deciding = inputs.iter().filter(|input| input.decides).count();
    let mut rows = vec![vec![0_f32; VOCABULARY]; deciding];
    let seat = stepping.seat(portions[0].0);
    let mut lent = rows.iter_mut().map(Vec::as_mut_slice).collect::<Vec<_>>();
    let written = stepping.adapter.prefill_rows_cut(
        stepping.executable,
        &seat,
        &inputs,
        &mut lent,
        cut_ms,
    )?;
    assert_eq!(written as usize, deciding, "a row a deciding portion");
    let bytes = |row: &Vec<f32>| row.iter().flat_map(|logit| logit.to_le_bytes()).collect();
    Ok(rows.iter().map(bytes).collect())
}

/// Whether a word was answered with a pass that stopped at a block's end.
pub(super) fn stopped<T>(answer: &PluginResult<T>) -> bool {
    let busy = matches!(
        answer,
        Err(PluginRefusal::PluginRefused {
            status: Status::BUSY,
            ..
        })
    );
    busy && last_reason() == PROMPT_PASS_CUT
}

/// [`portions_call`] stopped at every block's end and made again until its pass is through, `between` run at each stop
/// with its number. Answers the rows and the stops.
fn portions_by_blocks(
    stepping: &mut Stepping,
    portions: &[Portion<'_>],
    mut between: impl FnMut(&mut Stepping, usize),
) -> (Vec<Vec<u8>>, usize) {
    let mut stops = 0;
    loop {
        let answer = portions_call(stepping, portions, 1);
        if !stopped(&answer) {
            return (ran("a prompt pass by its blocks", answer), stops);
        }
        between(stepping, stops);
        stops += 1;
    }
}

/// **A prompt's row and what it leaves in its seat are its own beside other prompts and wherever its pass stops**: four
/// prompts of other lengths, two of them past the index's limit, share passes of up to 2,048 rows, whole and stopped at
/// every block's end while four other seats decode. Each row and each seat's matrices, histories and codes are held to
/// those of the prompt alone. Then a pass is given up at a stop, by the release of one of its seats and by a call for
/// another seat, and moved nobody; and a seat whose matrix has no number answers none while the other prompt of its pass
/// goes on.
///
/// **Mutation:** let the walked copies be the seats' own matrices: the pass given up moves its seats. Read a stopped
/// pass's rows of the next block from another place than its streams: every stopped prompt differs.
fn several_prompts_a_pass(stepping: &mut Stepping, report: &mut Report, asked: &[&Alone; 4]) {
    /// Seats that decode, and seats whose prompts are written.
    const DECODERS: [u32; 4] = [0, 1, 2, 3];
    const WRITTEN: [u32; 4] = [7, 4, 6, 5];
    /// The prompts of the fullest pass.
    const MOST: u32 = 32;
    let wanted = asked.map(|one| {
        prompt(stepping, 0, &one.prompt, CHUNK);
        records(stepping, 0)
    });
    let calls = |portion: usize| {
        let longest = asked.iter().map(|one| one.prompt.len()).max();
        let firsts = (0..longest.unwrap_or(0)).step_by(portion);
        let of = move |first: usize| {
            let left = WRITTEN.iter().zip(asked).map(move |(&slot, &one)| {
                let end = one.prompt.len().min(first + portion);
                (slot, one, first..end)
            });
            left.filter(|own| !own.2.is_empty()).collect::<Vec<_>>()
        };
        firsts.map(of).collect::<Vec<Vec<Portion<'_>>>>()
    };
    let hold = |stepping: &mut Stepping,
                report: &mut Report,
                portions: &[Portion<'_>],
                rows: Vec<Vec<u8>>,
                what: &str| {
        let through = portions
            .iter()
            .filter(|own| own.2.end == own.1.prompt.len());
        for ((slot, one, positions), row) in through.zip(rows) {
            let of = asked
                .iter()
                .position(|own| std::ptr::eq(*own, *one))
                .expect("one of the asked");
            let name = || format!("{what}: seat {slot}, positions {positions:?}");
            report.same_row(&row, &one.rows[0], name);
            let own = records(stepping, *slot);
            report.holds(own == wanted[of], || {
                format!("{} leaves other records than alone", name())
            });
        }
    };

    // (three chunks of one prompt as one entry too, beside the others': `BackendRules::packed_runs`)
    for portion in [CHUNK, 77, 3 * CHUNK] {
        for portions in calls(portion) {
            let rows = ran(
                "several prompts a pass",
                portions_call(stepping, &portions, 0),
            );
            hold(stepping, report, &portions, rows, "several prompts a pass");
        }
    }

    // as many seats as a pass takes, every one another part of a prompt than its neighbours
    let of = |slot: u32| asked[slot as usize % asked.len()];
    let part = |slot: u32| (of(slot).prompt.len()).min(37 + slot as usize);
    let seats = (0..MOST).map(|slot| (slot, of(slot), 0..part(slot)));
    let seats = seats.collect::<Vec<Portion<'_>>>();
    let behind = seats.iter().map(|(slot, one, first)| {
        let end = one.prompt.len().min(first.end + 29);
        (*slot, *one, first.end..end)
    });
    let behind = behind.filter(|own| !own.2.is_empty());
    let behind = behind.collect::<Vec<Portion<'_>>>();
    let alone = (0..MOST).map(|slot| {
        let parts = seats.iter().chain(&behind).filter(|own| own.0 == slot);
        for own in parts {
            ran(
                "a part alone",
                portions_call(stepping, std::slice::from_ref(own), 0),
            );
        }
        records(stepping, slot)
    });
    let alone = alone.collect::<Vec<_>>();
    for portions in [&seats, &behind] {
        let rows = ran("a pass of every seat", portions_call(stepping, portions, 0));
        let ends = portions
            .iter()
            .filter(|own| own.2.end == own.1.prompt.len());
        for ((slot, one, _), row) in ends.zip(rows) {
            report.same_row(&row, &one.rows[0], || {
                format!("seat {slot} of {MOST} prompts")
            });
        }
    }
    for (slot, alone) in (0..MOST).zip(alone) {
        report.holds(records(stepping, slot) == alone, || {
            format!("seat {slot} of {MOST} prompts holds other records than alone")
        });
    }

    for (slot, one) in DECODERS.into_iter().zip(asked) {
        prompt(stepping, slot, &one.prompt, CHUNK);
    }
    // a pass that begins over what its seat holds runs whole
    for slot in WRITTEN {
        reset(stepping, slot, Reset::Release);
    }
    let (mut stops, mut stepped) = (0, 0);
    for portions in calls(CHUNK) {
        let (rows, own) = portions_by_blocks(stepping, &portions, |stepping, at| {
            if at % 8 != 3 || stepped == STEPS {
                return;
            }
            let steps = DECODERS.iter().zip(asked);
            let steps = steps.map(|(&slot, one)| one.step(slot, stepped));
            let steps = steps.collect::<Vec<_>>();
            let rows = ran("steps between two blocks", stepping.rows_of(&steps));
            for (row, one) in rows.iter().zip(asked) {
                report.same_row(row, &one.rows[stepped + 1], || {
                    format!("step {stepped} between two blocks of a prompt pass")
                });
            }
            stepped += 1;
        });
        hold(stepping, report, &portions, rows, "a pass by its blocks");
        stops += own;
    }
    eprintln!("nano prompt passes stopped {stops} times, {stepped} steps between");
    report.holds(stops >= 5 * 24 && stepped == STEPS, || {
        format!("{stops} stops and {stepped} steps between them")
    });

    let (short, middle) = (asked[0], asked[1]);
    let begun: [Portion<'_>; 2] = [(4, middle, 0..CHUNK), (5, asked[2], 0..CHUNK)];
    let behind: [Portion<'_>; 2] = [
        (4, middle, CHUNK..middle.prompt.len()),
        (5, asked[2], CHUNK..2 * CHUNK),
    ];
    for by_release in [true, false] {
        ran("two prompts begin", portions_call(stepping, &begun, 0));
        let before = [4, 5].map(|slot| records(stepping, slot));
        for _ in 0..3 {
            let answer = portions_call(stepping, &behind, 1);
            report.holds(stopped(&answer), || {
                format!("a pass of a millisecond answered {:?}", answer.map(|_| ()))
            });
        }
        if by_release {
            reset(stepping, 5, Reset::Release);
        } else {
            let row = prompt(stepping, 6, &short.prompt, CHUNK);
            report.same_row(&row, &short.rows[0], || {
                "a prompt that gives another's pass up".to_owned()
            });
            report.holds(records(stepping, 5) == before[1], || {
                "a pass given up moved seat 5".to_owned()
            });
        }
        report.holds(records(stepping, 4) == before[0], || {
            "a pass given up moved seat 4".to_owned()
        });
        let rows = ran("the rest alone", portions_call(stepping, &behind[..1], 0));
        hold(
            stepping,
            report,
            &behind[..1],
            rows,
            "behind a pass given up",
        );
    }

    for by_blocks in [false, true] {
        ran(
            "a prompt begins",
            portions_call(stepping, &[(5, middle, 0..CHUNK)], 0),
        );
        ran("a prompt begins", portions_call(stepping, &begun[..1], 0));
        with_nano(stepping, |engine| engine.spoil(5));
        let rest = CHUNK..middle.prompt.len();
        let both: [Portion<'_>; 2] = [(5, middle, rest.clone()), (4, middle, rest)];
        let mut rows = if by_blocks {
            portions_by_blocks(stepping, &both, |_, _| {}).0
        } else {
            ran("a lost seat's pass", portions_call(stepping, &both, 0))
        };
        let lost = row_floats(&rows.remove(0));
        report.holds(lost.iter().all(|logit| logit.is_nan()), || {
            "a lost seat's prompt answers numbers".to_owned()
        });
        hold(stepping, report, &both[1..], rows, "beside a lost seat");
    }
}

/// What a clock's command buffers hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cut {
    /// What a served pass's do.
    Served,
    /// A kernel's dispatch each (`--diagnostics apple-profile`).
    Kernel,
    /// The dispatches between two barriers each (`--diagnostics apple-segments`).
    Step,
}

/// **Where a prompt of 8,192 tokens spends its time, a word of 2,048 at a time, and the decode rows behind it**
/// (diagnostic, `sustained`, never a gate). A `cut` by kernel or by step prints the device time of each behind each word;
/// without one a word's wall time is the served pass's.
pub(super) fn prompt_clock(release: &Release, cut: Cut) {
    prompt_clock_of(cut, |window| {
        open_on_units(&model(release), DecodeRows::Exact, window)
    });
}

/// [`prompt_clock`] of the load `open` makes for a window.
pub(super) fn prompt_clock_of(cut: Cut, open: impl FnOnce(u64) -> Stepping) {
    const TOKENS: usize = 8_192;
    const WORD: usize = 2_048;
    const STEPS: usize = 64;
    let set = crate::diagnostics::set(crate::diagnostics::AppleDiagnostics {
        profile: (cut == Cut::Kernel).then_some(None),
        segments: cut == Cut::Step,
        ..Default::default()
    });
    assert!(set.is_ok(), "run alone: {set:?}");
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = open(2 * TOKENS as u64);
    // a repeated text asks few experts for many rows, the spread tokens many for few
    let spread = (0..TOKENS as u32).map(|at| 1_000 + at.wrapping_mul(7_919) % 60_000);
    let texts = [
        ("short", extended(39)),
        ("half a word", extended(WORD / 2)),
        ("repeated", extended(TOKENS)),
        ("spread", spread.collect()),
    ];
    let rounds = if cut == Cut::Served { 3 } else { 1 };
    let report = |title: String| match cut {
        Cut::Served => {}
        Cut::Kernel => crate::device::profile_report(&title),
        Cut::Step => {
            eprintln!("nano prompt clock {title}");
            crate::device::segments_report();
        }
    };
    for (round, (text, tokens)) in
        (0..rounds).flat_map(|round| texts.iter().map(move |text| (round, text)))
    {
        let mut spent = Vec::new();
        for (word, part) in tokens.chunks(WORD).enumerate() {
            let first = word * WORD;
            let ends = first + part.len() == tokens.len();
            crate::device::profile_clear();
            let started = Instant::now();
            ran(
                "a prompt's word",
                stepping.prefill_rows_ending(
                    &[(0, ends, first as u64, part.to_vec())],
                    &[Some(tokens.len() as u64)],
                ),
            );
            spent.push(started.elapsed().as_secs_f64() * 1e3);
            report(format!("{text}, {} rows from {first}", part.len()));
        }
        crate::device::profile_clear();
        let started = Instant::now();
        for at in 0..STEPS {
            step(
                &mut stepping,
                0,
                tokens[at % tokens.len()],
                tokens.len() + at,
            );
        }
        let steps = started.elapsed().as_secs_f64();
        let held = tokens.len();
        report(format!("{text}, {STEPS} decode rows from {held}"));
        eprintln!(
            "nano prompt clock text={text} round={round} cut={cut:?} words_ms={spent:.1?} tokens_a_s={:.1} \
             decode_ms={:.2}",
            held as f64 * 1e3 / spent.iter().sum::<f64>(),
            steps * 1e3 / STEPS as f64
        );
    }
    drop(stepping);
    executor::reset();
}

// ---- one order for every row --------------------------------------------------------------------

/// **A row's bits are its own** where the plan leaves `lone-decode-row` out: alone, beside one or three others, on any
/// seat, in any order, through groups 15, 17, 31 and 33, however the prompt is cut, as a prompt's row and as a decode
/// step, on both sides of 2,048 positions, and after every kind of reset. The probes' texts are held as well.
///
/// **Mutation:** leave the state or the convolution history of a seat as it was when the seat starts over: the rows
/// behind a reset differ. Take the place of a step in its call for its seat: the reversed calls differ.
pub(super) fn rows_alone_in_a_batch_and_after_a_reset() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = open(&model(&Q3_K_XL), false);
    let mut report = Report::default();

    // the other load tells all of them to the end
    tell_the_pinned(&mut stepping, &mut report, |pinned| {
        if pinned.eight.is_some() {
            8
        } else {
            TEXT_ANSWERS
        }
    });

    let prompts = four_prompts();
    let alone = prompts
        .each_ref()
        .map(|tokens| Alone::of(&mut stepping, 0, tokens, STEPS));
    let asked = alone.each_ref();
    let [greeting, short, middle, long] = asked;
    together(&mut stepping, &mut report, &asked, &[0, 1, 2, 3]);
    together(&mut stepping, &mut report, &asked, &[2, 3, 1, 0]);
    together(&mut stepping, &mut report, &[long, short], &[3, 1]);
    picks_are_the_rows(&mut stepping, &mut report, &asked);

    let (prompt, decode) = marked_beside_a_prompt(&mut stepping, short, greeting);
    report.same_row(&prompt, &greeting.rows[0], || {
        "a prompt beside a decode row".to_owned()
    });
    report.same_row(&decode, &short.rows[1], || {
        "a decode row beside a prompt".to_owned()
    });

    // passes end at multiples of 256, so these cuts make passes of other lengths, and the steps read what they left
    for cut in [256, 128, 100, 37] {
        let what = format!("cut every {cut} tokens");
        middle.again(&mut stepping, &mut report, 1, cut, &what);
    }
    short.again(&mut stepping, &mut report, 1, 1, "a token a call");

    a_step_is_a_prompts_row(&mut stepping, &mut report, long);
    resets(&mut stepping, &mut report, short, middle, long);
    refusals(&mut stepping, &mut report, short);

    // the last positions the attention reads whole and the first ones the index picks for
    let crossing = Alone::of(&mut stepping, 0, &extended(LIMIT - 2), 4);
    together(
        &mut stepping,
        &mut report,
        &[middle, &crossing, short],
        &[0, 3, 1],
    );
    a_step_is_a_prompts_row(&mut stepping, &mut report, &crossing);
    drop(stepping);
    executor::reset();
    report.end("rows_alone_in_a_batch_and_after_a_reset");
}

/// The last decode step of `one` as the last row of a prompt, which is attended for among other rows.
fn a_step_is_a_prompts_row(stepping: &mut Stepping, report: &mut Report, one: &Alone) {
    let steps = one.rows.len() - 1;
    let whole = [&one.prompt[..], &one.picks[..steps]].concat();
    let row = prompt(stepping, 2, &whole, CHUNK);
    report.same_row(&row, &one.rows[steps], || {
        format!("position {} as a prompt's row", whole.len() - 1)
    });
}

/// Group 33's records are the picks of the rows: of the prompts in one call, then of a step behind each.
fn picks_are_the_rows(stepping: &mut Stepping, report: &mut Report, asked: &[&Alone; 4]) {
    // the prompts one call holds whole
    let chunks: Vec<_> = (0_u32..)
        .zip(asked)
        .filter(|(_, one)| one.prompt.len() <= CHUNK)
        .map(|(slot, one)| (slot, true, 0, one.prompt.clone()))
        .collect();
    let (_, picks) = ran(
        "greedy prompts",
        stepping.prefill_greedy_of(&chunks, &vec![1; chunks.len()]),
    );
    let steps: Vec<_> = chunks
        .iter()
        .map(|chunk| asked[chunk.0 as usize].step(chunk.0, 0))
        .collect();
    let (_, stepped) = ran(
        "a greedy batch",
        stepping.greedy_of(&steps, &vec![1; steps.len()]),
    );
    for (row, picks) in [picks, stepped].iter().enumerate() {
        report.holds(picks.len() == chunks.len(), || {
            format!(
                "{} greedy records for {} entries",
                picks.len(),
                chunks.len()
            )
        });
        for (chunk, own) in chunks.iter().zip(picks) {
            let wanted = GreedyPickRepr::of_row(&row_floats(&asked[chunk.0 as usize].rows[row]));
            report.holds(*own == wanted, || {
                format!(
                    "the greedy record of seat {} row {row}: {own:?}, not {wanted:?}",
                    chunk.0
                )
            });
        }
    }
}

/// The ways a seat starts over.
#[derive(Clone, Copy, Debug)]
enum Reset {
    /// A prompt from position zero over whatever the seat holds.
    Restart,
    Truncate,
    Release,
    /// The id given back and taken again.
    Retire,
}

fn reset(stepping: &mut Stepping, slot: u32, way: Reset) {
    let seat = stepping.seat(slot);
    match way {
        Reset::Restart => return,
        Reset::Truncate => {
            ran("a cut to zero", stepping.adapter.truncate_seat(&seat, 0));
        }
        Reset::Release => ran("a release", stepping.adapter.release_seat(&seat)),
        Reset::Retire => {
            // an id that holds positions is not given back
            ran("a release", stepping.adapter.release_seat(&seat));
            ran("a retirement", stepping.adapter.retire_seat(&seat));
            assert_eq!(acquired(stepping), slot, "the one free id");
        }
    }
    assert_eq!(held(stepping, slot), 0, "{way:?} leaves positions");
}

/// Seat 1 starts over eight times, on what a prompt with its steps or a prompt cut short left, and answers `one` as it
/// did on a seat of its own. Seat 3 goes on with `neighbour` in between, a step a reset.
fn resets(
    stepping: &mut Stepping,
    report: &mut Report,
    one: &Alone,
    dirt: &Alone,
    neighbour: &Alone,
) {
    prompt(stepping, 3, &neighbour.prompt, CHUNK);
    let ways = [
        Reset::Restart,
        Reset::Truncate,
        Reset::Release,
        Reset::Retire,
    ];
    for (at, way) in ways.into_iter().cycle().take(STEPS).enumerate() {
        if at < ways.len() {
            prompt(stepping, 1, &dirt.prompt, CHUNK);
            ran("a step to undo", stepping.rows_of(&[dirt.step(1, 0)]));
        } else {
            let part = dirt.prompt[..100].to_vec();
            let end = Some(dirt.prompt.len() as u64);
            ran(
                "a prompt left in the middle",
                stepping.prefill_rows_ending(&[(1, false, 0, part)], &[end]),
            );
        }
        reset(stepping, 1, way);
        let what = format!("reset {at} by {way:?}");
        one.again(stepping, report, 1, CHUNK, &what);
        let rows = ran(
            "a neighbour's step",
            stepping.rows_of(&[neighbour.step(3, at)]),
        );
        report.same_row(&rows[0], &neighbour.rows[at + 1], || {
            format!("the neighbour's step {at} beside {what}")
        });
    }
}

/// A seat that cannot rewind refuses a step or a prompt chunk that begins behind or past where it stands, and answers
/// its next step as if nobody had asked.
fn refusals(stepping: &mut Stepping, report: &mut Report, one: &Alone) {
    let end = one.prompt.len() as u64;
    let token = one.picks[0];
    prompt(stepping, 2, &one.prompt, CHUNK);
    let blocks = held(stepping, 2);
    report.refused(
        stepping.rows_of(&[(2, token, end - 1)]),
        "a step behind what its seat holds",
    );
    report.refused(
        stepping.rows_of(&[(2, token, end + 1)]),
        "a step past what its seat holds",
    );
    report.refused(
        stepping.prefill_rows(&[(2, true, end + 1, vec![token, token])]),
        "a prompt chunk past what its seat holds",
    );
    // its status is printed and not held: the executor calls this one `PARTIAL`, though the engine refuses it unmoved
    let behind = stepping.prefill_rows(&[(2, true, end - 1, vec![token, token])]);
    let behind = behind.map(|_| ());
    eprintln!("nano a prompt chunk behind what its seat holds: {behind:?}");
    report.holds(behind.is_err(), || {
        "a prompt chunk behind what its seat holds ran".to_owned()
    });
    let now = held(stepping, 2);
    report.holds(now == blocks, || {
        format!("a refused word moved its seat from {blocks} blocks to {now}")
    });
    let rows = ran(
        "a step behind refusals",
        stepping.rows_of(&[one.step(2, 0)]),
    );
    report.same_row(&rows[0], &one.rows[1], || {
        "the step behind the refusals".to_owned()
    });
}
