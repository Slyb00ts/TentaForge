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
    CHUNK, DecodeRows, GREETING, HIDDEN, MXFP4, PROMPT, Report, VOCABULARY, WINDOW, extended,
    model, open_on_units, pick, prompt, ran, tell, with_nano,
};
use super::*;
use crate::model_load::{DrafterShape, Sealed};
use crate::platform::HeldAs;
use sha2::{Digest, Sha256};
use std::time::Instant;
use tenta_device::plugin::repr::GreedyPickRepr;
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
const DEPTH: usize = 3;

/// The target with the head of its sidecar attached.
fn opened() -> Stepping {
    let mut stepping = open_on_units(&model(&MXFP4), DecodeRows::Codes, WINDOW);
    let entry = drafter_by_id(CATALOGUE, SERVING_NEMOCHONK_MTP).expect("the catalogue's head");
    let directory = PathBuf::from(tenta_test_models::path("whole"));
    let image = NanoMtpImage::load_pinned(entry, &directory).expect("the pinned sidecar");
    attach(&mut stepping, &image);
    stepping
}

/// Loads `image` as the host does, admitted, written and sealed, and attaches what the seal answers.
fn attach(stepping: &mut Stepping, image: &NanoMtpImage) {
    let load = image.load(WINDOW).expect("the head's load");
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
        for chunk in load.chunks(&image.bytes).expect("the writes") {
            writing
                .write_chunk(chunk.component, chunk.offset, chunk.bytes, chunk.hash)
                .expect("a verified write");
        }
        let Sealed::Drafter(sealed) = writing.seal_any().expect("a seal") else {
            panic!("the head sealed as a model");
        };
        assert!(matches!(sealed.shape, DrafterShape::NanoMtp(head) if head == image.head));
        let at = sealed.image;
        let at = (at.0 as usize, at.1 as usize);
        engine.attach_drafter_shared(device, target, &sealed.arena, at, &sealed.shape)
    });
    attached
        .expect("an engine")
        .expect("the head attaches to an engine whose seats hold nothing");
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
    /// Whether it asks for drafts.
    drafts: bool,
}

impl Telling {
    fn begin(stepping: &mut Stepping, slot: u32, tokens: &[u32]) -> Self {
        let row = prompt(stepping, slot, tokens, CHUNK);
        Self {
            slot,
            prompt: tokens.len(),
            ids: vec![pick(&row)],
            rounds: 0,
            drafts: true,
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
    let flags = vec![1; runs.len()];
    let verified = stepping.verify_greedy_of(&runs, &flags);
    let mut picks = ran("a verify", verified).1.into_iter();
    let mut commits = Vec::new();
    let telling = texts.iter_mut().filter(|own| !own.told());
    for (own, (slot, _, tokens)) in telling.zip(&runs) {
        let row = |pick: GreedyPickRepr| pick.chosen().expect("a row with its numbers");
        let picks = picks.by_ref().take(tokens.len()).map(row);
        let picks = picks.collect::<Vec<_>>();
        let right = tokens[1..].iter().zip(&picks);
        let right = right.take_while(|(draft, pick)| draft == pick).count();
        own.ids.extend(&picks[..=right]);
        own.rounds += 1;
        commits.push((*slot, right as u64 + 1));
    }
    ran("the commits", stepping.commit(&commits));
    took
}

/// **The head answers its control's tokens, and nearly its readouts**, over the external target's readouts: two rows of the
/// prompt and one behind it, then two of the head's own.
///
/// **Mutation:** join the readout before the embedding, or read the shortcut behind the attention: the first proposal differs.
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
    let bound = stepping.seat(0).model.0.raw;
    // a draft of one token, of two and of three: the readout is the last one's
    let answers = (1..=3).map(|most| {
        let rows = rows.clone();
        let own = executor::backend().with_engine(bound, |engine, device, arena| {
            engine.head_behind(device, arena, 0, rows, most)
        });
        let (tokens, readout) = own.expect("an engine").expect("the head's rows");
        assert_eq!(tokens.len(), most);
        (tokens[most - 1], readout)
    });
    let answers = answers.collect::<Vec<_>>();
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

pub(super) fn with_its_own_head() {
    const SEATED: usize = 8;
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = opened();
    let mut report = Report::default();
    against_its_control(&mut stepping, &mut report);

    let prompts = [
        GREETING.to_vec(),
        PROMPT.to_vec(),
        extended(700),
        extended(2_100),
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
    for (tokens, wanted) in prompts.iter().zip(&plain) {
        let mut own = [Telling::begin(&mut stepping, 1, tokens)];
        let (started, mut drafts) = (Instant::now(), 0.);
        while !own[0].told() {
            drafts += round(&mut stepping, &mut own) * 1e3;
        }
        let took = started.elapsed().as_secs_f64() * 1e3;
        let [own] = own;
        eprintln!(
            "nano drafted prompt={} tokens={} rounds={} tokens_a_round={:.2} ms_a_round={:.2} drafts_ms={:.2} ms_a_token={:.2} \
             (harness diagnostic, sustained)",
            tokens.len(),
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
    drop(stepping);
    executor::reset();
    report.end("drafts with its own head");
}
