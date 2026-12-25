// =============================================================================
// File: nemochonk_pictures.rs
// Description: NemoChonk Nano's prompts with image rows beside prompts without in the passes of one engine on Metal, whole and
//              stopped at every block's end, bit for bit the prompt alone.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu --lib nemochonk_nano_iq2_xxs_pictures -- --ignored --nocapture
// =============================================================================

//! **An image row goes through a pass as a text row does**, so a prompt with pictures shares one with any others. The image
//! rows here are made up: what they hold is the tower's matter (`vision_group32`), where they land is this file's.

use super::nemochonk_group31::{
    CHUNK, DecodeRows, HIDDEN, IQ2_XXS, Report, VOCABULARY, WINDOW, extended, model, open_on_units,
    with_nano,
};
use super::*;
use crate::platform::{ImageCall, PackedPrompt, Pick};
use crate::refusal::{AppleRefusal, AppleResult};
use sha2::{Digest, Sha256};
use std::ops::Range;
use std::time::Duration;
use tenta_pool_runtime::RunKind;
use tenta_schedule::image_rows::{
    CallPlan, ImageCursor, NEMOCHONK_IMAGE_PAD_TOKEN, WindowGrid, plan_call,
};

/// The least stops of a pass that may stop behind each of its blocks but the last.
const STOPS: usize = 24;

/// A prompt, and the tower's rows its pads take: none for a prompt of text.
struct Request {
    tokens: Vec<u32>,
    windows: Vec<WindowGrid>,
    /// FP16, [`HIDDEN`] a row.
    rows: Vec<u8>,
}

impl Request {
    fn text(count: usize) -> Self {
        Self {
            tokens: extended(count),
            windows: Vec::new(),
            rows: Vec::new(),
        }
    }

    /// `before` tokens of text, then a picture of as many rows as each of `pictures` says with a token behind it, and
    /// text again.
    fn pictured(before: usize, pictures: &[u32], seed: f32) -> Self {
        let mut tokens = extended(before);
        for &rows in pictures {
            tokens.extend(vec![NEMOCHONK_IMAGE_PAD_TOKEN; rows as usize]);
            tokens.push(13);
        }
        tokens.extend(extended(41));
        let count = pictures.iter().sum::<u32>() as usize * HIDDEN;
        let value = |at: usize| ((at % 1_009) as f32 * 0.37 + seed).sin() * 0.02;
        let rows = (0..count).flat_map(|at| tenta_quant::f32_to_fp16(value(at)).to_le_bytes());
        Self {
            tokens,
            windows: pictures
                .iter()
                .map(|&nx| WindowGrid { nx, ny: 1 })
                .collect(),
            rows: rows.collect(),
        }
    }

    /// What the tokens at `positions` take of the rows on a seat that stands at `held`.
    fn taken(&self, positions: Range<usize>, held: ImageCursor) -> (CallPlan, &[u8]) {
        let (tokens, first) = (&self.tokens[positions.clone()], positions.start);
        let pad = NEMOCHONK_IMAGE_PAD_TOKEN;
        let plan = plan_call(tokens, pad, first, held, &self.windows).expect("the pads' rows");
        let row = plan.segments.first().map_or(0, |own| own.row);
        let bytes = 2 * HIDDEN;
        let rows = &self.rows[row * bytes..][..plan.rows() * bytes];
        (plan, rows)
    }
}

/// The part of a request a call writes to a seat.
type Portion<'a> = (u32, &'a Request, Range<usize>);

fn ends((_, request, positions): &Portion<'_>) -> bool {
    positions.end == request.tokens.len()
}

/// One call of `portions` as the executor makes it: each with its image plan, the ones that end their prompt answered.
fn call(
    stepping: &mut Stepping,
    portions: &[Portion<'_>],
    cut: Option<Duration>,
) -> AppleResult<Vec<f32>> {
    let bound = stepping.seat(0).model.0.raw;
    let answered = executor::backend().with_engine(bound, |engine, device, arena| {
        let taken = portions.iter().map(|(slot, request, positions)| {
            let held = if positions.start == 0 {
                ImageCursor::default()
            } else {
                engine.image_cursor(*slot as usize)
            };
            request.taken(positions.clone(), held)
        });
        let taken = taken.collect::<Vec<_>>();
        let images = taken.iter().map(|(plan, rows)| ImageCall { plan, rows });
        let images = images.collect::<Vec<_>>();
        let runs = portions
            .iter()
            .zip(&images)
            .map(|(own, images)| PackedPrompt {
                seat: own.0 as usize,
                first: own.2.start,
                tokens: &own.1.tokens[own.2.clone()],
                images: Some(images),
                pick: if ends(own) {
                    Pick::Logits
                } else {
                    Pick::Nothing
                },
                kind: RunKind::Prompt,
            });
        let runs = runs.collect::<Vec<_>>();
        engine.set_prompt_rows(true);
        engine.set_prompt_cut(cut);
        let answers = engine.step_prompts(device, arena, &runs);
        engine.set_prompt_rows(false);
        engine.set_prompt_cut(None);
        answers
    });
    Ok(answered.expect("an engine")?.rows)
}

/// What a seat holds: the digest of its records, and what its prompt has taken of its tower's rows.
fn left(stepping: &mut Stepping, slot: u32) -> ([u8; 32], ImageCursor) {
    with_nano(stepping, |engine| {
        let records = Sha256::digest(engine.records(slot as usize));
        (records.into(), engine.image_cursor(slot as usize))
    })
}

fn release(stepping: &mut Stepping, slot: u32) {
    let seat = stepping.seat(slot);
    stepping.adapter.release_seat(&seat).expect("a release");
}

/// **A prompt's row and what it leaves in its seat are its own beside prompts with pictures and without, wherever its pass
/// stops**: two pictured prompts, a picture of one of them cut by the end of a call, share passes with two of text, whole
/// and stopped at every block's end. Each row, each seat's records and its image cursor are held to those of the prompt
/// alone. A stop moves no seat and no cursor, and a pass given up by the release of a pictured seat leaves the others
/// standing. A stopped pass is never taken up by the same words with another picture.
///
/// **Mutation.** Hand a pass's runs on without their image rows: the next call of a pictured prompt finds its picture not
/// begun. Set a seat's cursor when its pass begins, not when it ends: every stop moves it. Know a stopped pass by its tokens
/// alone: the seat cut to nothing answers the picture before.
pub(super) fn beside_prompts_of_text() {
    let _plugin = executor::plugin_lock();
    let _device = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    executor::reset();
    let mut stepping = open_on_units(&model(&IQ2_XXS), DecodeRows::Exact, WINDOW);
    let stepping = &mut stepping;
    let mut report = Report::default();
    let requests = [
        Request::pictured(60, &[545, 192], 0.),
        Request::text(39),
        Request::pictured(44, &[192], 1.),
        Request::text(700),
    ];
    let alone = requests.each_ref().map(|request| {
        let mut row = Vec::new();
        for first in (0..request.tokens.len()).step_by(CHUNK) {
            let end = request.tokens.len().min(first + CHUNK);
            row = call(stepping, &[(0, request, first..end)], None).expect("a prompt alone");
        }
        assert!(row.iter().all(|logit| logit.is_finite()));
        let left = left(stepping, 0);
        release(stepping, 0);
        (row, left)
    });
    let of = |slot: u32| &alone[slot as usize - 1];
    let calls = (0..2).map(|at| {
        let first = at * CHUNK;
        let part = |(slot, request): (u32, _)| -> Portion<'_> {
            let request: &Request = request;
            (
                slot,
                request,
                first..request.tokens.len().min(first + CHUNK),
            )
        };
        let parts = (1..).zip(&requests).map(part);
        parts
            .filter(|own| !own.2.is_empty())
            .collect::<Vec<Portion<'_>>>()
    });
    let calls = calls.collect::<Vec<_>>();
    assert_eq!(calls.iter().map(Vec::len).collect::<Vec<_>>(), [4, 2]);

    let hold = |stepping: &mut Stepping,
                report: &mut Report,
                portions: &[Portion<'_>],
                rows: Vec<f32>,
                what: &str| {
        let through = portions.iter().filter(|own| ends(own));
        let mut rows = rows.as_chunks::<VOCABULARY>().0.iter();
        for (slot, ..) in through {
            let row = rows.next().expect("a row a prompt that ends");
            let (wanted, kept) = of(*slot);
            let same = row
                .iter()
                .zip(wanted)
                .all(|(a, b)| a.to_bits() == b.to_bits());
            report.holds(same, || {
                format!("{what}: seat {slot} answers another row than alone")
            });
            let own = left(stepping, *slot);
            report.holds(own.0 == kept.0, || {
                format!("{what}: seat {slot} holds other records than alone")
            });
            report.holds(own.1 == kept.1, || {
                format!(
                    "{what}: seat {slot} has taken {:?}, not {:?}",
                    own.1, kept.1
                )
            });
        }
        assert!(rows.next().is_none());
    };
    for portions in &calls {
        let rows = call(stepping, portions, None).expect("prompts together");
        hold(stepping, &mut report, portions, rows, "a whole pass");
    }
    for slot in 1..=4 {
        release(stepping, slot);
    }

    for portions in &calls {
        let before = portions.iter().map(|own| left(stepping, own.0));
        let before = before.collect::<Vec<_>>();
        let mut stops = 0;
        let rows = loop {
            match call(stepping, portions, Some(Duration::from_millis(1))) {
                Ok(rows) => break rows,
                Err(AppleRefusal::PromptPassCut) => stops += 1,
                Err(refusal) => panic!("a pass by its blocks: {refusal:?}"),
            }
            for (own, before) in portions.iter().zip(&before) {
                report.holds(left(stepping, own.0) == *before, || {
                    format!("stop {stops} of a pass moved seat {}", own.0)
                });
            }
        };
        report.holds(stops >= STOPS, || format!("a pass stopped {stops} times"));
        hold(
            stepping,
            &mut report,
            portions,
            rows,
            "a pass by its blocks",
        );
    }
    for slot in 1..=4 {
        release(stepping, slot);
    }

    // the pictured seat 3 goes while its pass is stopped: its neighbours write theirs again, without it
    let first = &calls[0];
    for _ in 0..3 {
        let answer = call(stepping, first, Some(Duration::from_millis(1)));
        report.holds(matches!(answer, Err(AppleRefusal::PromptPassCut)), || {
            format!("a pass of a millisecond answered {:?}", answer.map(|_| ()))
        });
    }
    release(stepping, 3);
    let others = first.iter().filter(|own| own.0 != 3).cloned();
    let others = others.collect::<Vec<Portion<'_>>>();
    for portions in [&others, &calls[1]] {
        let rows = call(stepping, portions, None).expect("the prompts left");
        hold(
            stepping,
            &mut report,
            portions,
            rows,
            "behind a pass given up",
        );
    }
    let taken = left(stepping, 3).1;
    report.holds(taken == ImageCursor::default(), || {
        format!("a seat given back has taken {taken:?}")
    });
    for slot in 1..=4 {
        release(stepping, slot);
    }

    // a request that ends with its first pass stopped, its seat cut to nothing; then the same words with another picture
    let other = Request::pictured(44, &[192], 2.);
    assert_eq!(other.tokens, requests[2].tokens);
    let whole = 0..other.tokens.len();
    let asked = |stepping: &mut Stepping, slot: u32, request: &Request, cut| {
        call(stepping, &[(slot, request, whole.clone())], cut)
    };
    let row = asked(stepping, 0, &other, None).expect("the other picture alone");
    let wanted = (row, left(stepping, 0));
    report.holds(wanted.0 != alone[2].0, || {
        "two pictures answer one row".to_owned()
    });
    for by_blocks in [false, true] {
        release(stepping, 3);
        let begun = asked(stepping, 3, &requests[2], Some(Duration::from_millis(1)));
        report.holds(matches!(begun, Err(AppleRefusal::PromptPassCut)), || {
            format!("a picture's pass answered {:?}", begun.map(|_| ()))
        });
        let seat = stepping.seat(3);
        stepping
            .adapter
            .truncate_seat(&seat, 0)
            .expect("a cut to nothing");
        let row = loop {
            match asked(
                stepping,
                3,
                &other,
                by_blocks.then_some(Duration::from_millis(1)),
            ) {
                Err(AppleRefusal::PromptPassCut) => {}
                answered => break answered.expect("the other picture"),
            }
        };
        report.holds((row, left(stepping, 3)) == wanted, || {
            "a seat cut to nothing went on with the picture before".to_owned()
        });
    }
    executor::reset();
    report.end("pictures beside prompts of text");
}
