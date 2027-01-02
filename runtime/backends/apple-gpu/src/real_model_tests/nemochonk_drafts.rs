// =============================================================================
// File: nemochonk_drafts.rs
// Description: NemoChonk Nano drafting with its own prediction head on Metal: the head against its CPU control, and texts told by
//              drafts and verifies against the same texts told a token at a time, alone and beside others.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib nemochonk_nano_mxfp4_drafts -- --ignored --nocapture
// =============================================================================

//! **A text told with drafts is the text told without them**, whoever drafts beside it. The head itself is held to
//! `evidence/TF-P02-142/mtp_rollout.py`, which computes it in `f64` over the external target's readouts: its tokens, and the
//! direction of its readouts, since its cache holds FP8 codes here and its products are the decode rows'.
//!
//! Every rate printed here is this harness's, a diagnostic, taken without rest (`sustained`).

use super::nemochonk_group31::{
    CHUNK, DecodeRows, GREETING, HIDDEN, MXFP4, PROMPT, Report, SEATS, VOCABULARY, WINDOW,
    extended, model, open_on_units, pick, prompt, ran, step, tell, with_nano,
};
use super::nemochonk_snapshots::{attach as attach_prefix, forget, kept, part, publish, store};
use super::*;
use crate::model_load::{DrafterShape, Sealed};
use crate::nano_price::{LIMIT, WAITING_ROWS};
use crate::platform::HeldAs;
use sha2::{Digest, Sha256};
use std::time::Instant;
use tenta_device::plugin::repr::{GreedyPickRepr, SampledPickRepr, SamplingParamsRepr};
use tenta_serving::dflash::{CATALOGUE, SERVING_NEMOCHONK_MTP, drafter_by_id};
use tenta_serving::mtp::NanoMtpImage;

/// The external target's rows over the control's inputs, and the control's three proposals: each a readout and its logits, `f64`.
const TARGET: (&str, &str) = (
    "whole/mxfp4.bin",
    "843b58ecaf1ef5746cf19de7ec53d18fedd242968f8f915bc62a9454f64bc041",
);
const CONTROL: &str = "whole/mxfp4-mtp.bin";
/// The least cosine of a readout to the control's.
const NEAR: f64 = 0.999;
/// The tokens of each text, and the drafts a round.
const ANSWERS: usize = 160;
const DEPTH: usize = 5;

/// The target with the head of its sidecar attached, and that head.
fn opened() -> (Stepping, NanoMtpImage) {
    let mut stepping = open_on_units(&model(&MXFP4), DecodeRows::Codes, WINDOW);
    let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).expect("the catalogue's head");
    let directory = PathBuf::from(tenta_test_models::path("whole"));
    let image = NanoMtpImage::load_pinned(entry, &directory).expect("the pinned sidecar");
    attach(&mut stepping, &image).expect("the head attaches to an engine whose seats hold nothing");
    (stepping, image)
}

/// Loads `image` as the host does, admitted, written and sealed, and attaches what the seal answers.
fn attach(stepping: &mut Stepping, image: &NanoMtpImage) -> crate::refusal::AppleResult<()> {
    let load = image.load(WINDOW).expect("the head's load");
    if image.head.release_source().is_some() {
        use tenta_device::plugin::repr::ModelSnapshotRepr;
        load.snapshot
            .admit()
            .expect("the embedded head's wire envelope");
        let refused = |edit: fn(&mut ModelSnapshotRepr)| {
            let mut other = load.snapshot;
            edit(&mut other);
            assert!(
                crate::model_load::admit_drafter_manifest(&load.manifest, load.hash, &other)
                    .is_err()
            );
        };
        refused(|s| s.profile.version = 1);
        refused(|s| s.source_artifact_length -= 1);
        refused(|s| s.pinned_model_hash = s.shape_hash);
        refused(|s| s.pinned_processors_hash = s.snapshot_hash);
        refused(|s| s.pinned_configuration_hash = s.shape_hash);
        refused(|s| s.shape_hash = s.pinned_configuration_hash);
        refused(|s| s.shape.vocabulary -= 1);
        refused(|s| s.shape.feed_forward += 1);
        refused(|s| s.shape.context = 0);
        refused(|s| s.shape.context = 1_048_577);
        refused(|s| s.shape.gdp[1] = 1);
    }
    attach_draft(stepping, &load, &image.bytes, |shape| {
        assert!(matches!(shape, DrafterShape::NanoMtp(head) if head == &image.head));
    })
}

fn attach_draft(
    stepping: &mut Stepping,
    load: &tenta_serving::dflash::DFlashLoad,
    bytes: &[u8],
    check: impl FnOnce(&DrafterShape),
) -> crate::refusal::AppleResult<()> {
    let admitted =
        crate::model_load::admit_drafter_manifest(&load.manifest, load.hash, &load.snapshot);
    let admitted = admitted.expect("the head's profile and its encoding are admitted");
    let bound = stepping.seat(0).model.0.raw;
    let attached = executor::backend().with_engine(bound, |engine, device, target| {
        let length = usize::try_from(admitted.arena_bytes).expect("an arena's length");
        let arena = device
            .allocate_as(HeldAs::Weights, length)
            .expect("an arena");
        let owner = SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        };
        let mut writing = crate::model_load::ModelLoad::begin(
            1,
            owner,
            1,
            2,
            &load.snapshot,
            admitted,
            Some(arena),
        );
        for chunk in load.chunks(bytes).expect("the writes") {
            writing
                .write_chunk(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                .expect("a verified write");
        }
        let Sealed::Drafter(mut sealed) = writing.seal_any().expect("a seal") else {
            panic!("the head sealed as a model");
        };
        sealed.lay_matrices().expect("whole bands");
        check(&sealed.shape);
        let at = sealed.image;
        let at = (at.0 as usize, at.1 as usize);
        engine.attach_drafter_shared(device, target, &sealed.arena, at, &sealed.shape)
    });
    attached.expect("an engine")
}

/// Up to `depth` drafts for `slot` behind `token`.
fn drafted(stepping: &mut Stepping, slot: u32, token: u32, depth: usize) -> Vec<u32> {
    let bound = stepping.seat(0).model.0.raw;
    let drafts = executor::backend().with_engine(bound, |engine, device, arena| {
        engine.draft_tokens(device, arena, slot as usize, token, depth)
    });
    let drafts = drafts.expect("an engine").expect("a draft");
    assert!(
        drafts.len() <= depth,
        "seat {slot}: {} drafts where {depth} were asked for",
        drafts.len()
    );
    drafts
}

/// A text told with drafts: its seat, its prompt's length, its tokens, and the rounds it took.
struct Telling {
    slot: u32,
    prompt: usize,
    ids: Vec<u32>,
    rounds: usize,
    /// The tokens proposed for it, round by round.
    proposed: Vec<Vec<u32>>,
    /// Whether it asks for drafts.
    drafts: bool,
    /// How its rows are drawn, or none where the greedy pick answers them.
    drawn: Option<SamplingParamsRepr>,
}

impl Telling {
    fn begin(stepping: &mut Stepping, slot: u32, tokens: &[u32]) -> Self {
        let row = prompt(stepping, slot, tokens, CHUNK);
        Self::behind(slot, tokens.len(), &row)
    }

    /// The text behind a prompt of `prompt` tokens that `slot` has read to its deciding `row`.
    fn behind(slot: u32, prompt: usize, row: &[u8]) -> Self {
        Self {
            slot,
            prompt,
            ids: vec![pick(row)],
            rounds: 0,
            proposed: Vec::new(),
            drafts: true,
            drawn: None,
        }
    }

    fn told(&self) -> bool {
        self.ids.len() >= ANSWERS
    }
}

/// One round of `texts`: drafts for each that asks, one verify of them all, and its commit. Answers the seconds the drafts took.
///
/// Texts beside one another ask for one, two or three drafts, another number each round.
///
/// **Mutation:** answer a seat all that was drafted for it beside another: it is handed more than it asks for.
fn round(stepping: &mut Stepping, texts: &mut [Telling]) -> f64 {
    let alone = texts.len() == 1;
    let mut runs = Vec::new();
    let started = Instant::now();
    for own in texts.iter().filter(|own| !own.told()) {
        let last = own.ids[own.ids.len() - 1];
        let mut tokens = vec![last];
        if own.drafts {
            let depth = if alone {
                DEPTH
            } else {
                1 + (own.rounds + own.slot as usize) % DEPTH
            };
            tokens.extend(drafted(stepping, own.slot, last, depth));
        }
        let first = own.prompt + own.ids.len() - 1;
        runs.push((own.slot, first as u64, tokens));
    }
    let took = started.elapsed().as_secs_f64();
    let drawn = if alone { texts[0].drawn } else { None };
    let picks = if let Some(params) = drawn {
        let params = [params.at_row(runs[0].1)];
        let drawn = ran(
            "a drawn verify",
            stepping.verify_sampled_of(&runs, &[2], &params),
        )
        .2;
        let token =
            |own: SampledPickRepr| (own.token != SampledPickRepr::NONE_TOKEN).then_some(own.token);
        drawn.into_iter().map(token).collect::<Vec<_>>()
    } else {
        let verified = stepping.verify_greedy_of(&runs, &vec![1; runs.len()]);
        let picks = ran("a verify", verified).1.into_iter();
        picks.map(|own| own.chosen()).collect()
    };
    let mut picks = picks.into_iter();
    let mut commits = Vec::new();
    let telling = texts.iter_mut().filter(|own| !own.told());
    for (own, (slot, _, tokens)) in telling.zip(&runs) {
        let row = |pick: Option<u32>| pick.expect("a row with its numbers");
        let picks = picks.by_ref().take(tokens.len()).map(row);
        let picks = picks.collect::<Vec<_>>();
        let right = tokens[1..].iter().zip(&picks);
        let right = right.take_while(|(draft, pick)| draft == pick).count();
        own.ids.extend(&picks[..=right]);
        own.rounds += 1;
        own.proposed.push(tokens[1..].to_vec());
        commits.push((*slot, right as u64 + 1));
    }
    ran("the commits", stepping.commit(&commits));
    took
}

/// **The head answers its control's tokens, and nearly its readouts**, over the external target's readouts: two rows of the
/// prompt and one behind it, then two of the head's own. **As many seats as a pass holds each answer the lone seat's tokens and
/// its readout, bit for bit**.
///
/// **Mutation:** join the readout before the embedding, or read the shortcut behind the attention: the first proposal differs.
/// Read the experts' codes as those of the rows asked for alone: four seats and more answer other readouts.
fn against_its_control(stepping: &mut Stepping, report: &mut Report) {
    let read = |name: &str| {
        let path = PathBuf::from(tenta_test_models::path(name));
        std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
    };
    let target = read(TARGET.0);
    let digest = Sha256::digest(&target);
    let digest = digest.iter().map(|byte| format!("{byte:02x}"));
    assert_eq!(digest.collect::<String>(), TARGET.1);
    let target = row_floats(&target);
    let target = target.chunks(VOCABULARY + HIDDEN).collect::<Vec<_>>();
    let best = |row: &[f32]| GreedyPickRepr::of_row(row).token;
    let rows = vec![
        (1, vec![0.; HIDDEN]),
        (4559, target[0][VOCABULARY..].to_vec()),
        (
            best(&target[1][..VOCABULARY]),
            target[1][VOCABULARY..].to_vec(),
        ),
    ];
    let answers = behind_rows(stepping, &rows, report);
    let control = read(CONTROL);
    let (control, _) = control.as_chunks::<8>();
    let control = control.iter().map(|&value| f64::from_le_bytes(value));
    let control = control.collect::<Vec<_>>();
    for (at, (own, wanted)) in answers
        .iter()
        .zip(control.chunks(HIDDEN + VOCABULARY))
        .enumerate()
    {
        let (hidden, logits) = wanted.split_at(HIDDEN);
        let most = (0..VOCABULARY).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
        let sum = |own: &mut dyn Iterator<Item = f64>| own.sum::<f64>();
        let mine = || own.1.iter().map(|&value| f64::from(value));
        let dot = sum(&mut mine().zip(hidden).map(|(a, b)| a * b));
        let length = sum(&mut mine().map(|a| a * a)) * sum(&mut hidden.iter().map(|b| b * b));
        let cosine = dot / length.sqrt();
        eprintln!("nano head proposal {at}: {} cosine={cosine:.6}", own.0);
        report.holds(most == Some(own.0 as usize) && cosine >= NEAR, || {
            format!(
                "proposal {at} is {}, the control's {most:?}, cosine {cosine}",
                own.0
            )
        });
    }
}

/// **What the head holds of a prompt's rows is the same wherever the prompt was cut and behind a prefix that another seat read**, and
/// the rows of a seat let go on its way say nothing to whoever goes on behind them. A handle keeps no readout, so the head reads the
/// first row behind a prefix beside zeros.
///
/// **Mutation:** tell a chunk's first row no readout, copy no row of the head as a reader grows past the prefix, or leave the rows it
/// did not read as they were.
fn of_a_prompt(stepping: &mut Stepping, report: &mut Report) {
    const CUT: usize = 1_000;
    let tokens = extended(LIMIT + 260);
    let end = tokens.len();
    for slot in 0..4 {
        let seat = stepping.seat(slot);
        ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    }
    let rows =
        |stepping: &mut Stepping, slot: usize| with_nano(stepping, |engine| engine.head_rows(slot));
    prompt(stepping, 0, &tokens, CHUNK);
    let whole = rows(stepping, 0);
    let written = whole.iter().filter(|own| own.iter().any(|&byte| byte != 0));
    let written = written.count();
    report.holds(written == end, || {
        format!("the head holds {written} rows of a prompt of {end}")
    });
    let mut same = |own: &[Vec<u8>], beside_zeros: Option<usize>, what: &str| {
        let differ = |&at: &usize| Some(at) != beside_zeros && own.get(at) != whole.get(at);
        let at = (0..end).find(differ);
        report.holds(at.is_none() && own.len() == end, || {
            format!("{what}: the head's rows differ from position {at:?} on")
        });
    };
    prompt(stepping, 1, &tokens, 96);
    same(&rows(stepping, 1), None, "a prompt in chunks of 96");
    part(stepping, 2, &tokens, 0..CUT);
    part(stepping, 2, &tokens, CUT..end);
    same(&rows(stepping, 2), None, "a prompt cut at 1000");
    assert_eq!(publish(stepping, 0, 7, kept(end)), 1);
    attach_prefix(stepping, 3, 7, kept(end));
    part(stepping, 3, &tokens, kept(end)..end);
    same(
        &rows(stepping, 3),
        Some(kept(end)),
        "a prompt behind a prefix",
    );
    let seat = stepping.seat(1);
    ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    part(stepping, 1, &tokens, 0..CUT);
    with_nano(stepping, |engine| engine.let_go_drafting(1)).expect("let go");
    part(stepping, 1, &tokens, CUT..end);
    assert_eq!(publish(stepping, 1, 8, kept(end)), 1);
    let own = rows(stepping, 1);
    let silent = own[CUT..kept(end)].iter().flatten().all(|&byte| byte == 0);
    report.holds(own[..CUT] == whole[..CUT] && silent, || {
        "a seat let go: its prefix has rows that nobody read".to_owned()
    });
}

/// **The head reads the same of a decode row as of a prompt's**: the target's readout behind the output norm, its gains with it. The
/// two roads run other products, so their readouts are near one another and not equal: as long, since the norm makes every row as
/// long but for its gains, and in the same direction.
///
/// **Mutation:** read a decode row's readout without the gains of the output norm: it is about half as long (the gains' root mean square is 1.94).
fn of_decode_rows(stepping: &mut Stepping, report: &mut Report) {
    let tokens = extended(700);
    let cleared = |stepping: &mut Stepping, slot| {
        let seat = stepping.seat(slot);
        ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    };
    let read = |stepping: &mut Stepping, slot| {
        let own = with_nano(stepping, |engine| engine.last_readout(slot));
        own.expect("a readout of the last position")
    };
    let begins = tokens.len() - 24;
    cleared(stepping, 0);
    prompt(stepping, 0, &tokens[..begins], CHUNK);
    for position in begins..tokens.len() {
        step(stepping, 0, tokens[position], position);
        let decoded = read(stepping, 0);
        if !(position - begins).is_multiple_of(4) {
            continue;
        }
        cleared(stepping, 1);
        prompt(stepping, 1, &tokens[..=position], CHUNK);
        let prompted = read(stepping, 1);
        let product = |a: &[f32], b: &[f32]| {
            let each = a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b));
            each.sum::<f64>()
        };
        let lengths = [&decoded, &prompted].map(|own| product(own, own).sqrt());
        let cosine = product(&decoded, &prompted) / (lengths[0] * lengths[1]);
        let longer = lengths[0] / lengths[1];
        eprintln!(
            "nano readout of position {position}: a decode row's is {longer:.4} times as long as a prompt's, cosine={cosine:.4}"
        );
        report.holds((0.9..1.1).contains(&longer) && cosine > 0.9, || {
            format!("position {position}: a decode row's readout is {longer} times as long as a prompt's, cosine {cosine}")
        });
    }
}

/// **A head that goes leaves its rows in the prefixes that stand**: their extents stay as large, so the pool stays as small, and no
/// other head comes until the last of them is gone. Then the pool is as large as one without a head.
///
/// **Mutation:** ask in `fit_pool` whether a head is attached; settle nothing as a handle goes; or let a head attach where the extents
/// have such rows already.
fn beside_a_prefix_of_another(stepping: &mut Stepping, image: &NanoMtpImage, report: &mut Report) {
    let pool = |stepping: &mut Stepping| {
        with_nano(stepping, |engine| engine.seat_figures(0))
            .expect("figures")
            .pool_blocks
    };
    for slot in 0..SEATS {
        let seat = stepping.seat(slot);
        ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    }
    with_nano(stepping, |engine| engine.cut_past_the_budget());
    let headed = pool(stepping);
    with_nano(stepping, |engine| engine.detach_head()).expect("the head goes");
    let beside = pool(stepping);
    let refused = attach(stepping, image).is_err();
    for handle in [1, 7, 8] {
        forget(stepping, handle);
    }
    let plain = pool(stepping);
    let attached = attach(stepping, image);
    let again = pool(stepping);
    eprintln!(
        "nano pool blocks: head={headed} gone beside prefixes={beside} plain={plain} again={again}"
    );
    report.holds(beside == headed && plain > headed && again == headed, || {
        format!("the pool's blocks: {headed}, {beside} beside prefixes, {plain} without, {again} again")
    });
    report.holds(refused && attached.is_ok(), || {
        format!("a head beside another's rows: refused={refused}, then {attached:?}")
    });
}

fn behind_rows(
    stepping: &mut Stepping,
    rows: &[(u32, Vec<f32>)],
    report: &mut Report,
) -> Vec<(u32, Vec<f32>)> {
    let bound = stepping.seat(0).model.0.raw;
    let beside = |seats: usize, most: usize| {
        let own = executor::backend().with_engine(bound, |engine, device, arena| {
            engine.heads_behind(device, arena, seats, rows, most)
        });
        own.expect("an engine").expect("the heads' rows")
    };
    // a draft of one token, of two and of three: the readout is the last one's
    let answers = (1..=3).map(|most| {
        let mut own = beside(1, most);
        let (tokens, readout) = own.pop().expect("a seat");
        assert_eq!(tokens.len(), most);
        (tokens[most - 1], readout)
    });
    let answers = answers.collect::<Vec<_>>();
    for most in 1..=3 {
        let alone = beside(1, most);
        for seats in [2, 3, 4, 5, 8] {
            let own = beside(seats, most);
            let others = (0..seats).filter(|&seat| {
                own[seat].0 != alone[0].0
                    || !own[seat]
                        .1
                        .iter()
                        .map(|x| x.to_bits())
                        .eq(alone[0].1.iter().map(|x| x.to_bits()))
            });
            let others = others.collect::<Vec<_>>();
            report.holds(others.is_empty(), || {
                format!("{most} tokens of {seats} seats: seats {others:?} answer another than a lone one")
            });
        }
    }
    answers
}

/// An independent f64 rollout in evidence/TF-P02-142/nano_release_mtp.py reads
/// the producer layout. Check all three IDs and the length and direction of
/// their readouts, including the two steps fed by the head's own predictions.
fn against_embedded_control(stepping: &mut Stepping, report: &mut Report) {
    const EXPECTED: [(u32, f64, [f64; 32]); 3] = [
        (
            1043,
            142.21635478,
            [
                -26.197655118,
                4.169965766,
                -17.664991095,
                54.909380996,
                0.915683795,
                8.261171851,
                14.907586235,
                -10.737313559,
                11.437193762,
                4.468357442,
                -5.611982519,
                7.596112536,
                -15.973132706,
                0.510121557,
                -35.169790652,
                52.245145557,
                -9.831154876,
                7.503674646,
                -3.079019753,
                -23.259628373,
                13.045920736,
                7.532302693,
                60.707616145,
                1.014286117,
                -24.480699147,
                17.235896960,
                28.219739380,
                69.191807267,
                -34.698199523,
                -20.564416539,
                6.752539980,
                8.303782136,
            ],
        ),
        (
            1050,
            146.99717373,
            [
                -36.733452930,
                -1.177845507,
                -11.975922212,
                26.808213137,
                3.300211139,
                -0.419561408,
                -2.138510733,
                -15.429971794,
                -16.210094789,
                34.123071243,
                -2.366466977,
                34.051653140,
                -4.410385226,
                -8.310726049,
                -28.851816740,
                38.005815091,
                -24.678744384,
                -1.732014113,
                4.083553970,
                -17.619687339,
                15.316943259,
                -0.391418680,
                62.227853974,
                -5.829936998,
                -12.239274431,
                27.141981121,
                15.237082543,
                66.504961167,
                -21.445130402,
                -0.801743817,
                1.265488180,
                -0.618854887,
            ],
        ),
        (
            1047,
            136.72502634,
            [
                -24.014569643,
                -4.654336191,
                -10.190210195,
                15.958675921,
                5.577356391,
                26.124984111,
                8.594144547,
                1.521710659,
                -26.603919771,
                31.100417332,
                22.044367648,
                15.071159221,
                -37.480668997,
                17.343858009,
                -7.518316649,
                20.731218211,
                17.414640060,
                -13.228011761,
                33.428805253,
                15.548768184,
                -3.677502363,
                -1.686882309,
                63.946185265,
                -15.776291569,
                -47.529002347,
                11.734346705,
                19.782079465,
                60.984740739,
                2.458234590,
                -16.190330054,
                21.450685536,
                -9.321810769,
            ],
        ),
    ];
    let rows = [1, 4559, 35909]
        .into_iter()
        .enumerate()
        .map(|(step, id)| {
            let row = (0..HIDDEN)
                .map(|k| {
                    if step == 0 {
                        return 0.;
                    }
                    let n = (k * (step + 1) + 13 * step) % 97;
                    (n as f32 - 48.) / 64.
                })
                .collect::<Vec<_>>();
            (id, row)
        })
        .collect::<Vec<_>>();
    let answers = behind_rows(stepping, &rows, report);
    assert_eq!(answers.len(), EXPECTED.len());
    for (step, ((id, row), (expected, norm, sums))) in answers.into_iter().zip(EXPECTED).enumerate()
    {
        assert_eq!(row.len(), HIDDEN);
        let length = row
            .iter()
            .map(|&x| f64::from(x).powi(2))
            .sum::<f64>()
            .sqrt();
        let sum = |part: &[f32]| part.iter().map(|&x| f64::from(x)).sum::<f64>();
        let mut projection = [0.; 32];
        let (parts, tail) = row.as_chunks::<{ HIDDEN / 32 }>();
        assert!(tail.is_empty());
        assert_eq!(parts.len(), projection.len());
        for (out, part) in projection.iter_mut().zip(parts) {
            *out = sum(part);
        }
        let dot =
            |a: [f64; 32], b: [f64; 32]| a.into_iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
        let cosine = dot(projection, sums) / (dot(projection, projection) * dot(sums, sums)).sqrt();
        let ratio = length / norm;
        eprintln!("embedded proposal {step}: {id}, relative length={ratio:.6}, cosine={cosine:.6}");
        report.holds(id==expected && cosine>=NEAR && (1.-ratio).abs()<=0.01,|| {
            format!("embedded proposal {step}: {id}, expected {expected}, relative length={ratio}, cosine={cosine}")
        });
    }
    // Independent release controls: full acceptance after the greeting and
    // partial acceptance when the reasoning block is closed explicitly.
    let hello = &super::nemochonk_release::HELLO;
    for (tail, bonus, wanted) in [
        (&[][..], 34, [1073, 2731, 14852]),
        (&[34, 35][..], 21424, [1033, 1408, 6466]),
    ] {
        let prompt_ids = [hello.as_slice(), tail].concat();
        let row = prompt(stepping, 0, &prompt_ids, CHUNK);
        assert_eq!(pick(&row), bonus);
        let got = drafted(stepping, 0, bonus, wanted.len());
        eprintln!("embedded behind {bonus}: {got:?}");
        report.holds(!got.is_empty() && wanted.starts_with(&got), || {
            format!("behind {bonus}, proposed {got:?}, expected a non-empty prefix of {wanted:?}")
        });
        // Exercise the real confidence cut, then independently inspect all
        // three proposals, including any that the policy would not serve.
        let seat = stepping.seat(0);
        ran(
            "restart the greeting",
            stepping.adapter.truncate_seat(&seat, 0),
        );
        let mut rows = vec![(prompt_ids[0], vec![0.; HIDDEN])];
        let mut target = prompt(stepping, 0, &prompt_ids[..1], 1);
        for at in 1..=prompt_ids.len() {
            let before = with_nano(stepping, |engine| engine.last_readout(0))
                .expect("target readout before the next token");
            let id = prompt_ids.get(at).copied().unwrap_or(bonus);
            rows.push((id, before));
            if at < prompt_ids.len() {
                target = step(stepping, 0, id, at);
            }
        }
        assert_eq!(pick(&target), bonus);
        ran(
            "release the greeting",
            stepping.adapter.truncate_seat(&seat, 0),
        );
        let bound = stepping.seat(0).model.0.raw;
        let complete = executor::backend()
            .with_engine(bound, |engine, device, arena| {
                engine.heads_behind(device, arena, 1, &rows, wanted.len())
            })
            .expect("engine")
            .expect("all proposals");
        let [(actual, readout)] = complete.as_slice() else {
            panic!("expected one seat");
        };
        assert_eq!(actual.as_slice(), wanted.as_slice(), "behind {bonus}");
        assert_eq!(readout.len(), HIDDEN);
        assert!(readout.iter().all(|v| v.is_finite()));
    }
}

pub(super) fn with_its_own_head() {
    with_head(opened, against_its_control);
}

pub(super) fn with_embedded_head(directory: &std::path::Path) {
    let open = || {
        let image = {
            let mut body = tenta_serving::model::ModelAdmissionBody::prepare();
            assert!(AdmittedModel::admit(&mut body, directory));
            let original = body.model().expect("the original target");
            let image = NanoMtpImage::from_admitted(original).expect("the embedded head");
            assert_eq!(image.head.release_source(), Some(original.source_digest()));
            assert_eq!(image.bytes.len(), 1_872_623_616);
            let digest: String = Sha256::digest(&image.bytes)
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            assert_eq!(
                digest,
                "78503737334b47eddbc40ff533cc0b6345ba2a93ba498702c4837adf0eafe5ae"
            );
            image
        };
        let mut stepping = super::nemochonk_group31::open_on_half_units(directory, WINDOW);
        attach(&mut stepping, &image).expect("embedded head on the empty target");
        (stepping, image)
    };
    with_head(open, against_embedded_control);
}

fn attach_mixer(stepping: &mut Stepping, directory: &std::path::Path, window: u64, affine: bool) {
    use std::path::Path;
    use tenta_serving::dflash::{NANO_MIXER_AFFINE, NANO_MIXER_DFLASH, NanoMixerImage};
    let id = if affine {
        NANO_MIXER_AFFINE
    } else {
        NANO_MIXER_DFLASH
    };
    let mut image = NanoMixerImage::prepare(
        Path::new(tenta_test_models::path(
            "drafters/tlwu-NemoChonk-Nano-95B-A7B-DFlash2",
        )),
        id,
    )
    .expect("the pinned tlwu draft");
    assert_eq!(image.is_affine(), affine);
    {
        let mut body = tenta_serving::model::ModelAdmissionBody::prepare();
        assert!(AdmittedModel::admit(&mut body, directory));
        let original = body.model().expect("the original target");
        image.bind(original).expect("one compatible target");
        assert!(image.bind(original).is_err());
    }
    let load = image.load(window).expect("a bound draft");
    attach_draft(stepping, &load, image.bytes(), |shape| {
        assert!(matches!(shape, DrafterShape::NanoMixer(mixer) if mixer.affine()==affine));
    })
    .expect("attach the requested draft");
    drop(image);
}

fn joined_mixer(directory: &std::path::Path, source: crate::nano_price::NanoSource, affine: bool) {
    use super::nemochonk_group31::{open_on_half_units_in, records};
    use super::nemochonk_runs::by_runs;
    let window = WINDOW + 2_048;
    let room = (window, 6 << 30);
    let mut stepping = match source {
        crate::nano_price::NanoSource::Release => open_on_half_units_in(directory, room),
        crate::nano_price::NanoSource::Gguf => {
            super::nemochonk_group31::open_on_units_in(directory, DecodeRows::Codes, room)
        }
    };
    attach_mixer(&mut stepping, directory, window, affine);
    // Include output positions in the reservation even at an extent boundary.
    for slot in 0..=2 {
        let seat = stepping.seat(slot);
        let reservation = stepping.adapter.reserve_seat(&seat, window);
        assert_eq!(ran("a prompt and its drafts", reservation).granted, 1);
    }
    // Previous and last block, one aligned block, or no readouts until
    // the next call. Interleave a different prompt at a layer boundary.
    for (n, reclaim) in [
        (2_100, false),
        (8_192, false),
        (10_240, false),
        (2_100, true),
    ] {
        let tokens = extended(n);
        let plain = prompt(&mut stepping, 0, &tokens, CHUNK);
        let before = records(&mut stepping, 0);
        let wanted = drafted(&mut stepping, 0, pick(&plain), DEPTH);
        assert_eq!(
            wanted.len(),
            DEPTH,
            "single blocks at {n}, reclaim={reclaim}"
        );
        let seat = stepping.seat(1);
        ran(
            "restart before a joined run",
            stepping.adapter.truncate_seat(&seat, 0),
        );
        let mut interrupted = false;
        let (got, stops) = by_runs(&mut stepping, &tokens, 0, 1, |stepping, stop, joined| {
            if joined && stop == 18 {
                assert!(with_nano(stepping, |engine| engine.loans().1));
                if reclaim {
                    assert!(with_nano(stepping, |engine| engine.call_in_for_a_test()));
                } else {
                    let other = prompt(stepping, 2, &extended(41), CHUNK);
                    assert_eq!(drafted(stepping, 2, pick(&other), DEPTH).len(), DEPTH);
                }
                interrupted = true;
            }
        });
        assert!(
            interrupted && stops[0] > 18,
            "expected a suspended loan at {n}, got {stops:?}"
        );
        if reclaim {
            assert!(stops[1] > 0);
        }
        assert!(!with_nano(&mut stepping, |engine| engine.loans().1));
        assert!(plain == got, "prompt row at {n}");
        assert!(before == records(&mut stepping, 1), "target records at {n}");
        assert_eq!(
            drafted(&mut stepping, 1, pick(&got), DEPTH),
            wanted,
            "draft at {n}"
        );
    }
    drop(stepping);
    executor::reset();
}

// The FP64 controls in nano_tlwu_target.py and nano_tlwu_gguf.py use the same taps.
// Check the two ends of the pass against every tap. Even at 2% for Metal's
// reduced precision, a permutation must fail before considering draft tokens.
fn check_mixer_inputs(stepping: &mut Stepping, source: crate::nano_price::NanoSource) {
    let expected = match source {
        crate::nano_price::NanoSource::Release => [
            [26.279_835, 33.486_359],
            [22.353_664, 34.106_131],
            [24.327_947, 30.271_072],
            [17.845_687, 35.916_571],
            [168.787_981, 117.253_308],
        ],
        crate::nano_price::NanoSource::Gguf => [
            [26.280_288, 33.477_752],
            [22.363_466, 34.096_049],
            [24.341_775, 30.266_028],
            [17.835_516, 35.899_105],
            [168.748_358, 117.410_698],
        ],
    };
    let got = with_nano(stepping, |engine| engine.mixer_prompt_norms(GREETING.len()));
    eprintln!("mixer prompt endpoint norms {got:?}");
    for (i, pair) in got.iter().enumerate() {
        for (j, reference) in expected.iter().enumerate() {
            let matches = pair
                .iter()
                .zip(reference)
                .all(|(value, norm)| (value / norm - 1.0).abs() < 0.02);
            assert_eq!(
                matches,
                i == j,
                "readout {i} {pair:?} against tap {j} {reference:?}"
            );
        }
    }
}

/// Exercise the same upload, target, speculative verification, and commit path
/// as the service. In particular, changing the cut must preserve *proposals*,
/// not just target tokens after verification.
pub(super) fn with_mixer(directory: &std::path::Path, source: crate::nano_price::NanoSource) {
    exercise_mixer(directory, source, false);
}

pub(super) fn with_affine_mixer(
    directory: &std::path::Path,
    source: crate::nano_price::NanoSource,
) {
    assert!(matches!(source, crate::nano_price::NanoSource::Gguf));
    exercise_mixer(directory, source, true);
}

fn exercise_mixer(
    directory: &std::path::Path,
    source: crate::nano_price::NanoSource,
    affine: bool,
) {
    const COUNT: usize = 32;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = match source {
        crate::nano_price::NanoSource::Release => {
            super::nemochonk_group31::open_on_half_units(directory, WINDOW)
        }
        crate::nano_price::NanoSource::Gguf => open_on_units(directory, DecodeRows::Codes, WINDOW),
    };
    attach_mixer(&mut stepping, directory, WINDOW, affine);
    let prompts = [GREETING.to_vec(), PROMPT.to_vec(), extended(2_100)];
    let plain = prompts
        .each_ref()
        .map(|ts| tell(&mut stepping, 0, ts, COUNT, None).ids);
    for (tokens, wanted) in prompts.iter().zip(&plain) {
        let mut first = None;
        for cut in [CHUNK, if tokens.len() <= CHUNK { 7 } else { 997 }, 2_048] {
            let row = prompt(&mut stepping, 0, tokens, cut);
            let seed = pick(&row);
            assert_eq!(seed, wanted[0]);
            if tokens.as_slice() == GREETING && cut == CHUNK {
                check_mixer_inputs(&mut stepping, source);
            }
            let ids = drafted(&mut stepping, 0, seed, DEPTH);
            if tokens.as_slice() == GREETING {
                // The independent BF16 and four-bit references agree on this prompt.
                assert_eq!(ids.as_slice(), [1_073, 2_731, 14_852, 1_376, 3_236]);
            }
            eprintln!(
                "mixer prompt={} cut={cut} token={seed} draft={ids:?} target={:?}",
                tokens.len(),
                &wanted[1..=DEPTH]
            );
            assert_eq!(ids.len(), DEPTH);
            assert_eq!(&ids, first.get_or_insert_with(|| ids.clone()));
        }
    }

    let mut texts: Vec<_> = prompts
        .iter()
        .enumerate()
        .map(|(slot, ts)| Telling::begin(&mut stepping, slot as u32, ts))
        .collect();
    while texts.iter().any(|own| own.ids.len() < COUNT) {
        round(&mut stepping, &mut texts);
    }
    let (mut accepted, mut offered) = (0, 0);
    for (own, wanted) in texts.iter().zip(&plain) {
        assert_eq!(&own.ids[..COUNT], wanted);
        assert!(own.proposed.iter().all(|ids| !ids.is_empty()));
        offered += own.proposed.iter().map(Vec::len).sum::<usize>();
        accepted += own.ids.len() - 1 - own.rounds;
    }
    eprintln!(
        "mixer greedy seats={} accepted={accepted}/{offered}",
        texts.len()
    );
    assert!(accepted > 0 && accepted < offered);
    let sampling = SamplingParamsRepr {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 0,
        soft_cap: 0.,
        seed: 11,
        position: 0,
    };
    let [plain_drawn, drafted_drawn] = [false, true].map(|drafts| {
        let mut own = [Telling::begin(&mut stepping, 3, &prompts[1])];
        own[0].drawn = Some(sampling);
        own[0].drafts = drafts;
        while own[0].ids.len() < COUNT {
            round(&mut stepping, &mut own);
        }
        assert!(own[0].proposed.iter().all(|p| p.is_empty() != drafts));
        if drafts {
            assert!(with_nano(&mut stepping, |engine| engine.holds_drafting(3)));
            // A multi-row verify can still own the target's committed recurrent
            // state. Its next step must fold the kept rows before returning
            // the loan and must not propose another token in the meantime.
            with_nano(&mut stepping, |engine| engine.let_go_drafting(3)).expect("let go");
            round(&mut stepping, &mut own);
            assert!(own[0].proposed.last().is_some_and(Vec::is_empty));
        } else {
            while own[0].ids.len() < COUNT + DEPTH + 1 {
                round(&mut stepping, &mut own);
            }
        }
        let [own] = own;
        own.ids
    });
    assert_eq!(&plain_drawn[..drafted_drawn.len()], &drafted_drawn);
    assert!(!with_nano(&mut stepping, |engine| engine.holds_drafting(3)));

    // A snapshot stores the target, not the drafter's private history. Until
    // the whole attention window comes from this seat, it must not speculate.
    store(&mut stepping, 1);
    for slot in 0..4 {
        let seat = stepping.seat(slot);
        ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    }
    let tokens = &prompts[2];
    let end = tokens.len();
    part(&mut stepping, 0, tokens, 0..end);
    assert_eq!(publish(&mut stepping, 0, 1, kept(end)), 1);
    attach_prefix(&mut stepping, 1, 1, kept(end));
    let row = part(&mut stepping, 1, tokens, kept(end)..end);
    let mut own = [Telling::behind(1, end, &row)];
    while own[0].ids.len() < COUNT {
        round(&mut stepping, &mut own);
    }
    assert!(own[0].proposed.iter().all(Vec::is_empty));
    assert_eq!(&own[0].ids[..COUNT], &plain[2]);
    forget(&mut stepping, 1);
    drop(stepping);
    executor::reset();
    joined_mixer(directory, source, affine);
}

fn with_head(
    open: impl FnOnce() -> (Stepping, NanoMtpImage),
    control: fn(&mut Stepping, &mut Report),
) {
    const SEATED: usize = 8;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let (mut stepping, image) = open();
    let mut report = Report::default();
    control(&mut stepping, &mut report);

    // the last text passes from its first extent into the second, and from every position it sees to those its index picks
    let prompts = [
        GREETING.to_vec(),
        PROMPT.to_vec(),
        extended(700),
        extended(2_100),
        extended(LIMIT - ANSWERS / 2),
    ];
    let plain = prompts
        .each_ref()
        .map(|tokens| tell(&mut stepping, 0, tokens, ANSWERS, None).ids);
    let same = |report: &mut Report, own: &Telling, wanted: &[u32], what: &str| {
        let ids = own.ids.get(..ANSWERS).unwrap_or(&own.ids);
        report.holds(ids == wanted, || {
            let at = ids.iter().zip(wanted).take_while(|(a, b)| a == b).count();
            format!("{what}: the text differs at token {at}")
        });
    };
    // the same prompts drawn a token at a time: a draw is its row's and its position's, so drafts change no token of it
    let warm = SamplingParamsRepr {
        temperature: 0.7,
        top_p: 0.95,
        top_k: 0,
        soft_cap: 0.,
        seed: 11,
        position: 0,
    };
    let drawn = prompts.each_ref().map(|tokens| {
        let mut own = [Telling::begin(&mut stepping, 1, tokens)];
        (own[0].drafts, own[0].drawn) = (false, Some(warm));
        while !own[0].told() {
            round(&mut stepping, &mut own);
        }
        let [own] = own;
        own.ids[..ANSWERS].to_vec()
    });
    // a request that ended leaves its seat warm, its drafting record with it: the texts below are told alone beside one, as a server's
    // second request is
    //
    // **Mutation:** make a draft behind a verify only where one seat holds a record: none of them is
    let mut idle = [Telling::begin(&mut stepping, 0, &prompts[0])];
    while !idle[0].told() {
        round(&mut stepping, &mut idle);
    }
    let holds = with_nano(&mut stepping, |engine| engine.holds_drafting(0));
    report.holds(holds, || "the idle seat holds no record".to_owned());

    // alone a seat's drafts are made behind its verifies; with those dropped each runs when it is asked for, behind the commit of
    // the rows the target took and no other. Both are the same drafts: one made behind a verify reads no row it refused, and
    // where the rows are drawn it knows the draws the target kept and none to come. One that may pass into the next extent runs when it
    // is asked for
    //
    // **Mutation:** let the last row of a verify ask, taken or not: the drafts differ
    let mut behind_commits = Vec::new();
    let greedy = prompts.iter().zip(&plain).map(|own| (own, None));
    let texts = greedy.chain(prompts.iter().zip(&drawn).map(|own| (own, Some(warm))));
    for (((tokens, wanted), warm), behind) in texts.flat_map(|own| [(own, false), (own, true)]) {
        let mut own = [Telling::begin(&mut stepping, 1, tokens)];
        own[0].drawn = warm;
        let before = with_nano(&mut stepping, |engine| engine.drafts_behind(1, behind));
        let (started, mut drafts) = (Instant::now(), 0.);
        let mut waited = Vec::new();
        while !own[0].told() {
            let _ = crate::ffi::waits::taken();
            drafts += round(&mut stepping, &mut own) * 1e3;
            waited.push(crate::ffi::waits::taken());
            with_nano(&mut stepping, |engine| engine.drafts_behind(1, behind));
        }
        // the first round's draft has no verify before it; in every other round the host stands still for the device once
        let passes = tokens.len() < LIMIT && tokens.len() + own[0].ids.len() > LIMIT;
        let apart = if passes { WAITING_ROWS + DEPTH } else { 0 };
        let more = waited[1..].iter().filter(|own| own.1 != 1).count();
        report.holds(!behind || more <= apart, || {
            format!("rounds of more than one wait, (command buffers, waits) each: {waited:?}")
        });
        let took = started.elapsed().as_secs_f64() * 1e3;
        let [own] = own;
        let asked = own.proposed.iter().map(Vec::len).sum::<usize>() as f64 / own.rounds as f64;
        let made = with_nano(&mut stepping, |engine| engine.drafts_behind(1, behind)) - before;
        let most = if behind { own.rounds - 1 } else { 0 };
        report.holds((most.saturating_sub(apart)..=most).contains(&made), || {
            format!(
                "{made} drafts of {} rounds were made behind a verify",
                own.rounds
            )
        });
        eprintln!(
            "nano drafted prompt={} drawn={} behind={behind} tokens={} rounds={} drafts_a_round={asked:.2} tokens_a_round={:.2} ms_a_round={:.2} drafts_ms={:.2} \
             ms_a_token={:.2} (harness diagnostic, sustained)",
            tokens.len(),
            warm.is_some(),
            own.ids.len(),
            own.rounds,
            (own.ids.len() - 1) as f64 / own.rounds as f64,
            took / own.rounds as f64,
            drafts / own.rounds as f64,
            took / (own.ids.len() - 1) as f64
        );
        same(
            &mut report,
            &own,
            wanted,
            &format!("a prompt of {} alone", tokens.len()),
        );
        if behind {
            report.holds(own.proposed == behind_commits, || {
                format!(
                    "a prompt of {}: other drafts behind a verify than behind its commit",
                    tokens.len()
                )
            });
        }
        behind_commits = own.proposed;
    }

    // several draft in one pass; one is let go on its way, one never asks
    let mut texts = (0..SEATED)
        .map(|slot| Telling::begin(&mut stepping, slot as u32, &prompts[slot % prompts.len()]))
        .collect::<Vec<_>>();
    texts[5].drafts = false;
    let (started, mut drafts) = (Instant::now(), 0.);
    let mut rounds = 0;
    while !texts.iter().all(Telling::told) {
        drafts += round(&mut stepping, &mut texts) * 1e3;
        rounds += 1;
        if rounds == 9 {
            texts[2].drafts = false;
            let holds =
                |stepping: &mut Stepping| with_nano(stepping, |engine| engine.holds_drafting(2));
            let before = holds(&mut stepping);
            with_nano(&mut stepping, |engine| engine.let_go_drafting(2)).expect("let go");
            drafts += round(&mut stepping, &mut texts) * 1e3;
            rounds += 1;
            report.holds(before && !holds(&mut stepping), || {
                format!("a seat let go keeps its record, or never had one: {before}")
            });
        }
    }
    let took = started.elapsed().as_secs_f64() * 1e3;
    let tokens = texts.iter().map(|own| own.ids.len() - 1).sum::<usize>();
    eprintln!(
        "nano drafted {SEATED} seats: rounds={rounds} tokens={tokens} ms_a_round={:.2} drafts_ms={:.2} tokens_a_s={:.1} \
         (harness diagnostic, sustained)",
        took / rounds as f64,
        drafts / rounds as f64,
        tokens as f64 / took * 1e3
    );
    for own in &texts {
        let wanted = &plain[own.slot as usize % plain.len()];
        same(
            &mut report,
            own,
            wanted,
            &format!("seat {} of {SEATED}", own.slot),
        );
    }
    // a seat that attaches a prefix reads its head from there, whether its last request was let go or not: seat 2's was
    //
    // **Mutation:** begin no head at the attach (`Seat::forget`): the first draft reads rows of the seat's last text
    store(&mut stepping, 1);
    let (tokens, wanted) = (&prompts[3], &plain[3]);
    let end = tokens.len();
    for slot in 0..SEATED as u32 {
        let seat = stepping.seat(slot);
        ran("a cut to nothing", stepping.adapter.truncate_seat(&seat, 0));
    }
    part(&mut stepping, 0, tokens, 0..end);
    assert_eq!(publish(&mut stepping, 0, 1, kept(end)), 1);
    let readers = [1, 2, 6].map(|slot| {
        attach_prefix(&mut stepping, slot, 1, kept(end));
        let row = part(&mut stepping, slot, tokens, kept(end)..end);
        let mut own = [Telling::behind(slot, end, &row)];
        while !own[0].told() {
            round(&mut stepping, &mut own);
        }
        let [own] = own;
        let what = format!("seat {slot} behind a prefix it attached");
        same(&mut report, &own, wanted, &what);
        let asked = own.proposed.iter().map(Vec::len).sum::<usize>();
        eprintln!(
            "nano drafted behind a prefix seat={slot} rounds={} drafts={asked}",
            own.rounds
        );
        report.holds(asked * 2 > own.rounds, || {
            format!("{what}: {asked} drafts in {} rounds", own.rounds)
        });
        own.proposed
    });
    report.holds(readers.iter().all(|own| own == &readers[0]), || {
        "a reader's drafts follow what its seat told before".to_owned()
    });
    of_a_prompt(&mut stepping, &mut report);
    of_decode_rows(&mut stepping, &mut report);
    beside_a_prefix_of_another(&mut stepping, &image, &mut report);
    drop(stepping);
    executor::reset();
    report.end("drafts with its own head");
}
