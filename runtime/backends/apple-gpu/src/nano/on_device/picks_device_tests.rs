// =============================================================================
// File: nano/on_device/picks_device_tests.rs
// Description: The steps between two passes of NemoChonk Nano's prediction head held on the device to their definitions: the
//              candidates a coarse copy names, the best of them, and the head's next row of it, alone and beside others.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::on_device::picks -- --ignored
// =============================================================================

use tenta_quant::coarse_rows;

use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::open;
use crate::nano_price::{
    DRAFT_LAUNCHES, DRAFT_PASSES, MODEL_WIDTH, PROMPT_TOLD_AT, STEP_ROWS, wide,
};

use super::super::super::embed::Embedding;
use super::super::super::floats;
use super::super::super::plan::NanoPlace;
use super::super::super::products::NanoTiles;
use super::super::super::units::{Draw, half_bytes, held, stride};
use super::super::{ahead, encode};
use super::{HeadTarget, NanoPicks, PickSlots, Proposed, drafted, token};

const TOKENS: usize = 4096;
const READOUTS: usize = 7;

fn place(code: u32, at: usize) -> NanoPlace {
    NanoPlace {
        at,
        code,
        width: MODEL_WIDTH,
        rows: TOKENS,
        stride: stride(code, MODEL_WIDTH),
    }
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    let bytes = values.iter().flat_map(|value| value.to_le_bytes());
    bytes.collect()
}

/// The steps over `readouts` as pass `at` of a draft: the candidates, the chosen tokens' words and the next rows.
fn ran(
    device: &MetalDevice,
    own: &NanoPicks,
    (tiles, arena): (&NanoTiles, &MetalBuffer),
    readouts: &[f32],
    at: usize,
) -> (Vec<u32>, Vec<u8>, Vec<f32>) {
    let rows = readouts.len() / MODEL_WIDTH;
    let mut room = (0..wide::COUNT)
        .map(|_| device.allocate(16))
        .collect::<Result<Vec<_>, _>>()
        .expect("a pass's buffers");
    room[wide::INPUT_HALF] = held(device, &float_bytes(readouts)).expect("readouts");
    room[wide::JOBS_HALF] = device
        .allocate(2 * rows * MODEL_WIDTH * 4)
        .expect("the rows");
    let slots = PickSlots::behind(room.len());
    room.extend(NanoPicks::room(device, false).expect("a draft's buffers"));
    let chosen = slots.chosen;
    PickSlots::clear(&mut room[slots.planes..]);
    let mut batch = device.batch_with(&mut room, true).expect("a batch");
    let target = (tiles, arena);
    for step in own.tokens(target, slots, (at, rows)) {
        encode(&mut batch, step).expect("a step");
    }
    encode(
        &mut batch,
        own.next(target, slots, (Proposed::Pass(at), rows), wide::JOBS_HALF),
    )
    .expect("a step");
    batch.finish_spans().expect("it runs");
    let words = room[slots.candidates].as_bytes().as_chunks::<4>().0.iter();
    let words = words.take(rows * coarse_rows::count(TOKENS));
    (
        words.map(|own| u32::from_le_bytes(*own)).collect(),
        room[chosen].as_bytes().to_vec(),
        floats(room[wide::JOBS_HALF].as_bytes()),
    )
}

/// **Every step answers its definition** for the types an output matrix and an embedding have, a readout beside others as alone;
/// a suppressed token is never chosen, and a readout without a number proposes nothing and leaves no number behind it.
///
/// **Mutation:** leave a plane of the codes out, or the scale: a candidate differs.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_drafts_token_is_the_best_of_the_candidates() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut draw = Draw::new();
    for (code, embedding) in [(8, 8), (13, 14), (12, 13), (14, 12)] {
        let output = place(code, 0);
        let embedding = place(embedding, output.bytes());
        let tiles = NanoTiles::compile(device, &[(output, false), (embedding, false)]);
        let tiles = tiles.expect("the books");
        let mut stored = draw.weights(output);
        stored.extend(draw.weights(embedding));
        let arena = held(device, &stored).expect("the matrices");
        let own = Embedding::new(output, "output.weight").expect("a type");
        let rows = (0..TOKENS).map(|token| own.row(&stored, token as u32).expect("a row"));
        let rows = rows.collect::<Vec<_>>();
        // a readout that leans on one token's row, so the best is no tie of rounding
        let mut readouts = draw.halves(READOUTS * MODEL_WIDTH);
        for (at, readout) in readouts
            .as_chunks_mut::<MODEL_WIDTH>()
            .0
            .iter_mut()
            .enumerate()
        {
            let own = &rows[(at * 617 + 31) % TOKENS];
            let most = own.iter().fold(0_f32, |most, own| most.max(own.abs()));
            for (value, own) in readout.iter_mut().zip(own) {
                *value = 0.25 * *value + own / most;
            }
        }
        readouts[3 * MODEL_WIDTH + 5] = f32::NAN;
        let gains = [0, 1].map(|_| draw.halves(MODEL_WIDTH));
        let made = |suppressed: &[u32]| {
            let target = HeadTarget {
                arena: &arena,
                output,
                embedding,
                suppressed,
            };
            NanoPicks::compile(device, &target, &gains, false).expect("the steps")
        };
        let picks = made(&[]);
        let mut copy = vec![0; coarse_rows::bytes(TOKENS, MODEL_WIDTH)];
        let decode = |row: usize, out: &mut [f32]| {
            out.copy_from_slice(rows.get(row)?);
            Some(())
        };
        coarse_rows::lay([TOKENS, MODEL_WIDTH], decode, &mut copy).expect("a copy");
        let (candidates, chosen, next) = ran(device, &picks, (&tiles, &arena), &readouts, 1);
        let kept = Embedding::new(embedding, "token_embd.weight").expect("a type");
        for (at, readout) in readouts.as_chunks::<MODEL_WIDTH>().0.iter().enumerate() {
            let named = format!("readout {at} of types {code} and {}", embedding.code);
            let next = &next[at * 2 * MODEL_WIDTH..][..2 * MODEL_WIDTH];
            let tokens = token(&chosen, STEP_ROWS + at)
                .into_iter()
                .collect::<Vec<_>>();
            if at == 3 {
                assert!(tokens.is_empty(), "{named}");
                assert!(next.iter().all(|own| own.is_nan()), "{named}");
                continue;
            }
            let wanted = coarse_rows::candidates(&copy, MODEL_WIDTH, readout);
            let count = coarse_rows::count(TOKENS);
            let device_own = &candidates[at * count..][..count];
            assert_eq!(device_own, wanted, "{named}");
            let whole = |&token: &u32| {
                let own = rows[token as usize].iter().zip(readout);
                own.map(|(a, b)| f64::from(*a) * f64::from(*b)).sum::<f64>()
            };
            let wanted = wanted
                .iter()
                .copied()
                .max_by(|a, b| whole(a).total_cmp(&whole(b)));
            assert_eq!(tokens, wanted.as_slice(), "{named}");
            let sides = [&kept.row(&stored, tokens[0]).expect("a row")[..], readout];
            let mut wanted = Vec::with_capacity(2 * MODEL_WIDTH);
            for (own, gain) in sides.into_iter().zip(&gains) {
                let energy = own.iter().map(|own| f64::from(*own).powi(2)).sum::<f64>();
                let scale = (energy / MODEL_WIDTH as f64 + 1e-5).sqrt().recip();
                let own = own.iter().zip(gain);
                wanted.extend(own.map(|(own, gain)| f64::from(*own) * scale * f64::from(*gain)));
            }
            let near = |(own, wanted): (&f32, &f64)| {
                (f64::from(*own) - wanted).abs() <= 1e-5 * wanted.abs().max(1e-6)
            };
            assert!(next.iter().zip(&wanted).all(near), "{named}: the next row");
            let alone = ran(device, &picks, (&tiles, &arena), readout, 0);
            assert_eq!(alone.0, device_own, "{named} alone");
            assert_eq!(
                alone.1[..8],
                chosen[(STEP_ROWS + at) * 8..][..8],
                "{named} alone"
            );
            let bits = |own: &[f32]| own.iter().map(|own| own.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&alone.2), bits(next), "{named} alone");
        }
        // the second readout's token, suppressed, is no pick
        let best = token(&chosen, STEP_ROWS + 1).expect("a token");
        let one = &readouts[MODEL_WIDTH..2 * MODEL_WIDTH];
        let picks = made(&[7, best]);
        let own = ran(device, &picks, (&tiles, &arena), one, 0);
        assert_ne!(token(&own.1, 0), Some(best));
    }
}

/// **A prompt's rows are joined as a draft's are**, to FP16: each token beside the readout of the row before it, the one the host kept,
/// or none.
///
/// **Mutation:** read the row's own readout, or the gain of the other side.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_prompts_rows_are_joined_as_a_drafts() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut draw = Draw::new();
    let (output, embedding) = (place(8, 0), place(8, place(8, 0).bytes()));
    let tiles = NanoTiles::compile(device, &[(output, false), (embedding, false)]);
    let tiles = tiles.expect("the books");
    let mut stored = draw.weights(output);
    stored.extend(draw.weights(embedding));
    let arena = held(device, &stored).expect("the matrices");
    let gains = [0, 1].map(|_| draw.halves(MODEL_WIDTH));
    let target = HeadTarget {
        arena: &arena,
        output,
        embedding,
        suppressed: &[],
    };
    let own = NanoPicks::compile(device, &target, &gains, false).expect("the steps");
    let (readouts, before) = (draw.halves(4 * MODEL_WIDTH), draw.halves(2 * MODEL_WIDTH));
    let row = |values: &[f32], at: usize| values[at * MODEL_WIDTH..][..MODEL_WIDTH].to_vec();
    let rows = [
        (7_u32, u32::MAX, vec![0.; MODEL_WIDTH]),
        (31, 0, row(&readouts, 0)),
        (900, 1 << 31 | 1, row(&before, 1)),
        (2, 2, row(&readouts, 2)),
    ];
    let wanted = rows.iter().map(|(token, _, readout)| {
        let mut room = room_of(device, readout);
        let slots = PickSlots::behind(room.len() - 9);
        let words = u64::from(!token).to_le_bytes();
        room[slots.ahead].as_bytes_mut()[ahead::TOLD..][..8].copy_from_slice(&words);
        let mut batch = device.batch_with(&mut room, true).expect("a batch");
        let from = (Proposed::Told, 1);
        encode(
            &mut batch,
            own.next((&tiles, &arena), slots, from, wide::JOBS_HALF),
        )
        .expect("a step");
        batch.finish_spans().expect("it runs");
        half_bytes(&floats(
            &room[wide::JOBS_HALF].as_bytes()[..2 * MODEL_WIDTH * 4],
        ))
    });
    let wanted = wanted.collect::<Vec<_>>().concat();
    let mut told = vec![0; crate::nano_price::HEAD_BESIDE[10]];
    let kept = float_bytes(&before);
    told[..kept.len()].copy_from_slice(&kept);
    for (at, (token, from, _)) in rows.iter().enumerate() {
        let word = u64::from(*from) << 32 | u64::from(*token);
        told[PROMPT_TOLD_AT + at * 8..][..8].copy_from_slice(&word.to_le_bytes());
    }
    let mut room = room_of(device, &readouts);
    room[wide::INPUT_HALF] = held(device, &half_bytes(&readouts)).expect("the readouts");
    room.push(held(device, &told).expect("what the host tells"));
    let slots = [room.len() - 1, wide::INPUT_HALF, wide::JOBS_HALF];
    let mut batch = device.batch_with(&mut room, true).expect("a batch");
    encode(&mut batch, own.stores((&tiles, &arena), slots, rows.len())).expect("a step");
    batch.finish_spans().expect("it runs");
    let laid = &room[wide::JOBS_HALF].as_bytes()[..wanted.len()];
    let other = laid.iter().zip(&wanted).position(|(a, b)| a != b);
    assert_eq!(other, None, "the first byte that differs");
}

/// **The rows behind a verify are laid as its commit would lay them**, however many the target keeps: the
/// row that asks first, each row's token and readout, their places, none for a row it does not keep, how far each pass sees, and
/// the verify's own reports aside.
/// The next rows are those of the tokens and readouts named.
///
/// **Mutation:** keep a row whose token the target did not pick, lay the asking row last, or lay a refused row in the extent.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_draft_behind_a_verify_reads_the_rows_it_keeps() {
    use crate::nano_price::{LIMIT, WAITING_ROWS};
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut draw = Draw::new();
    let (output, embedding) = (place(8, 0), place(8, place(8, 0).bytes()));
    let tiles = NanoTiles::compile(device, &[(output, false), (embedding, false)]);
    let tiles = tiles.expect("the books");
    let mut stored = draw.weights(output);
    stored.extend(draw.weights(embedding));
    let arena = held(device, &stored).expect("the matrices");
    let gains = [0, 1].map(|_| draw.halves(MODEL_WIDTH));
    let target = HeadTarget {
        arena: &arena,
        output,
        embedding,
        suppressed: &[],
    };
    let own = NanoPicks::compile(device, &target, &gains, false).expect("the steps");
    let readouts = draw.halves(WAITING_ROWS * MODEL_WIDTH);
    let row_of = |readouts: &[f32], token: u32| {
        // the same row laid behind a pass of the head that proposed the token
        let mut room = room_of(device, readouts);
        let slots = PickSlots::behind(room.len() - 9);
        room[slots.chosen].as_bytes_mut()[..8].copy_from_slice(&u64::from(!token).to_le_bytes());
        let mut batch = device.batch_with(&mut room, true).expect("a batch");
        let step = own.next(
            (&tiles, &arena),
            slots,
            (Proposed::Pass(0), 1),
            wide::JOBS_HALF,
        );
        encode(&mut batch, step).expect("a step");
        batch.finish_spans().expect("it runs");
        room[wide::JOBS_HALF].as_bytes()[..2 * MODEL_WIDTH * 4].to_vec()
    };
    let picks = [31_u32, 7, 4095, 900, 2, 1777];
    for (rows, kept, behind, wants) in [
        (2, 1, 5, 1),
        (2, 2, 5, 3),
        (3, 2, LIMIT, 2),
        (4, 1, LIMIT - 8, 3),
        (4, 3, 3 * LIMIT - 9, 3),
        (4, 4, 40, 3),
        (1, 1, 9, DRAFT_PASSES),
        (WAITING_ROWS, 2, 5 * LIMIT + 7, 1),
        (WAITING_ROWS, WAITING_ROWS, LIMIT - 12, DRAFT_PASSES),
    ] {
        let named = format!("{kept} of {rows} rows behind {behind}");
        // the verify's own tokens: what the target picked before each, as far as it keeps them
        let mut tokens = vec![11];
        tokens.extend((1..rows).map(|row| picks[row - 1] + u32::from(row >= kept)));
        let mut room = room_of(device, &readouts);
        let slots = PickSlots::behind(room.len() - 9);
        let records = room.len() - 1;
        for (at, pick) in picks.iter().enumerate() {
            room[records].as_bytes_mut()[at * 16..][..4].copy_from_slice(&pick.to_le_bytes());
        }
        let reported = [9_u32, u32::MAX, 3, u32::MAX, 8, u32::MAX];
        let words = |own: &[u32]| super::super::super::words(own.iter().copied());
        room[wide::STATUS].as_bytes_mut()[..24].copy_from_slice(&words(&reported));
        let mut run = vec![rows as u32, wants as u32, behind as u32];
        run.extend(&tokens);
        run.resize(11, 0);
        let mut batch = device.batch_with(&mut room, true).expect("a batch");
        encode(&mut batch, own.lay(slots, records, words(&run))).expect("a step");
        let mut step = own.next(
            (&tiles, &arena),
            slots,
            (Proposed::Verify, rows),
            wide::JOBS_HALF,
        );
        step.extend(own.aside(slots, rows));
        encode(&mut batch, step).expect("a step");
        batch.finish_spans().expect("it runs");

        // the commit's own order: the rows kept, whose last one asks, then those that are none
        let mut order = vec![kept - 1];
        order.extend(0..kept - 1);
        order.extend(kept..rows);
        let laid = room[slots.ahead].as_bytes();
        let own_order = &laid[ahead::ORDER..][..rows * 4];
        let wanted = order.iter().map(|&row| row as u32).collect::<Vec<_>>();
        assert_eq!(own_order, words(&wanted), "{named}");
        let [places, sees, picked] = ahead::laid_places(laid, rows, wants);
        let asking = behind + kept - 1;
        let place = |at: usize| (at % LIMIT) as u32;
        let first = order.iter().map(|&row| {
            if row < kept {
                place(behind + row)
            } else {
                u32::MAX
            }
        });
        let wanted = first.chain((1..wants).map(|step| place(asking + step)));
        let wanted = wanted.collect::<Vec<_>>();
        assert_eq!(places, wanted, "{named}: the places");
        let wanted = (0..wants).map(|step| (asking + step) as u32);
        let wanted = wanted.collect::<Vec<_>>();
        assert_eq!([sees, picked], [&wanted[..]; 2], "{named}");
        assert_eq!(
            &laid[224..][..rows * 4],
            words(&reported[..rows]),
            "{named}"
        );
        let status = &room[wide::STATUS].as_bytes()[..rows * 4];
        assert!(status.iter().all(|&byte| byte == 0xff), "{named}");
        let bytes = float_bytes(&readouts[..rows * MODEL_WIDTH]);
        assert_eq!(
            &room[slots.aside].as_bytes()[..bytes.len()],
            bytes,
            "{named}"
        );
        let next = room[wide::JOBS_HALF].as_bytes();
        for (slot, &row) in order.iter().enumerate() {
            let wanted = row_of(&readouts[row * MODEL_WIDTH..][..MODEL_WIDTH], picks[row]);
            let own = &next[slot * wanted.len()..][..wanted.len()];
            assert!(own == wanted, "{named}: the row in place {slot}");
        }
    }
}

/// **A draft ends where the shared rule ends it, and only then do the later passes' launches run nothing**: the share of each token is
/// its part of the candidates' softmax, the host's walk of the shares gives the tokens, and the grids are zeros exactly where no
/// seat of the next pass goes on. A row without a number ends its seat's draft.
///
/// **Mutation:** count a seat that asks for no further token among those that go on: a draft beside it never ends.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_draft_ends_where_the_head_is_unsure() {
    use tenta_pool_runtime::head_chance::DraftChance;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut draw = Draw::new();
    let (output, embedding) = (place(8, 0), place(8, place(8, 0).bytes()));
    let mut stored = draw.weights(output);
    stored.extend(draw.weights(embedding));
    let arena = held(device, &stored).expect("the matrices");
    let gains = [0, 1].map(|_| draw.halves(MODEL_WIDTH));
    let target = HeadTarget {
        arena: &arena,
        output,
        embedding,
        suppressed: &[],
    };
    let own = NanoPicks::compile(device, &target, &gains, false).expect("the steps");
    let count = coarse_rows::count(TOKENS);
    let passes = 4;
    // how far the best candidate stands above the others, by pass and row: ln(n) + 5 is a share of 0.993
    let sure = (count as f32).ln() + 5.;
    let half = (count as f32).ln() + 0.2;
    let runs: [(&str, &[&[f32]]); 5] = [
        ("one sure to its end", &[&[sure], &[sure], &[sure], &[sure]]),
        (
            "one unsure behind its second",
            &[&[sure], &[half], &[sure], &[sure]],
        ),
        (
            "two, the second unsure at once",
            &[&[sure, 0.], &[half, sure], &[sure, sure], &[sure, sure]],
        ),
        (
            "two, the second asks for one",
            &[&[half, sure], &[sure], &[sure], &[sure]],
        ),
        (
            "one of no number",
            &[&[sure], &[f32::NAN], &[sure], &[sure]],
        ),
    ];
    for (named, run) in runs {
        let mut room = room_of(device, &[0.; MODEL_WIDTH]);
        room.pop();
        let slots = PickSlots::behind(room.len() - 8);
        PickSlots::clear(&mut room[slots.planes..]);
        room[slots.grids].as_bytes_mut().fill(1);
        room[wide::GRIDS].as_bytes_mut().fill(1);
        let mut chances = vec![(DraftChance::default(), true); run[0].len()];
        let mut ended = false;
        for (pass, rows) in run.iter().enumerate() {
            let next = run.get(pass + 1).map_or(0, |own| own.len());
            for (row, &above) in rows.iter().enumerate() {
                let scores = room[slots.scores].as_bytes_mut().as_chunks_mut::<4>().0;
                for (at, word) in scores[row * count..][..count].iter_mut().enumerate() {
                    let own = if at == 77 { above } else { 0. };
                    let own = if above.is_nan() {
                        f32::NEG_INFINITY
                    } else {
                        3. + own
                    };
                    *word = own.to_le_bytes();
                }
                let word = if above.is_nan() {
                    0
                } else {
                    u64::from(!(pass as u32))
                };
                let at = (pass * STEP_ROWS + row) * 8;
                room[slots.chosen].as_bytes_mut()[at..at + 8].copy_from_slice(&word.to_le_bytes());
            }
            let mut batch = device.batch_with(&mut room, true).expect("a batch");
            encode(
                &mut batch,
                own.ends(slots, (pass, passes), (rows.len(), next)),
            )
            .expect("a step");
            batch.finish_spans().expect("it runs");
            let words = room[slots.shares].as_bytes().as_chunks::<4>().0;
            let scores = floats(&room[slots.scores].as_bytes()[..rows.len() * count * 4]);
            for (row, (&above, scores)) in rows.iter().zip(scores.chunks(count)).enumerate() {
                let share = f32::from_le_bytes(words[pass * STEP_ROWS + row]);
                if ended {
                    assert_eq!(share, -1., "{named}: pass {pass} did not run");
                    continue;
                }
                let wanted = coarse_rows::share(scores);
                let near = (f64::from(share) - wanted).abs() <= coarse_rows::SHARE_BOUND * wanted;
                assert!(
                    near || above.is_nan() && share.is_nan(),
                    "{named}: {share} {wanted}"
                );
                let (chance, goes_on) = &mut chances[row];
                *goes_on = chance.takes(share).goes_on;
            }
            ended |= next > 0 && !chances[..next].iter().any(|own| own.1);
            let each = DRAFT_LAUNCHES * 12;
            let grids = room[slots.grids].as_bytes();
            let (before, later) = grids[..passes * each].split_at((pass + 1) * each);
            let zeros = |own: &[u8]| own.iter().all(|&own| own == 0);
            assert!(
                !zeros(&before[pass * each..]) || ended,
                "{named}: pass {pass}"
            );
            assert_eq!(
                zeros(later),
                ended || later.is_empty(),
                "{named}: behind {pass}"
            );
            let listed = &room[wide::GRIDS].as_bytes()[..24];
            assert_eq!(zeros(listed), ended, "{named}: the counted grids");
        }
        for row in 0..run[0].len() {
            let wants = run.iter().filter(|own| own.len() > row).count();
            let told = drafted(&room[slots.planes..], row, wants);
            // a token's own pass is its number here
            let mut chance = DraftChance::default();
            let mut wanted = Vec::new();
            for (pass, own) in run[..wants].iter().enumerate() {
                if own[row].is_nan() {
                    break;
                }
                let step = chance.takes(own[row].exp() / (own[row].exp() + (count - 1) as f32));
                wanted.extend(step.verified.then_some(pass as u32));
                if !step.goes_on {
                    break;
                }
            }
            assert_eq!(told.tokens, wanted, "{named}: row {row}");
            assert_eq!(told.no_number, named == "one of no number", "{named}");
        }
    }
}

/// A pass's slots with `readouts` in theirs and the reports' words, behind them a draft's own buffers and one of records.
fn room_of(device: &MetalDevice, readouts: &[f32]) -> Vec<MetalBuffer> {
    let mut room = (0..wide::COUNT)
        .map(|_| device.allocate(256))
        .collect::<Result<Vec<_>, _>>()
        .expect("a pass's buffers");
    room[wide::INPUT_HALF] = held(device, &float_bytes(readouts)).expect("readouts");
    let bytes = 2 * STEP_ROWS * MODEL_WIDTH * 4;
    room[wide::JOBS_HALF] = device.allocate(bytes).expect("the rows");
    room.extend(NanoPicks::room(device, false).expect("a draft's buffers"));
    room.push(device.allocate(256).expect("records"));
    room
}

/// The embedded head reduces every BF16 logit. The winning token can be the last
/// row, tied across tiles, or the smallest unmasked index in a uniform vocabulary.
#[test]
#[ignore = "opens the Apple GPU"]
fn the_embedded_head_picks_the_full_bf16_vocabulary_and_keeps_each_rows_share() {
    use crate::nano_price::VOCABULARY;

    let Some(opened) = open() else { return };
    let device = &opened.device;
    let matrix = NanoPlace {
        at: 0,
        code: 30,
        width: MODEL_WIDTH,
        rows: VOCABULARY,
        stride: 2 * MODEL_WIDTH,
    };
    let mut arena = device.allocate(matrix.bytes()).expect("one BF16 matrix");
    let last = VOCABULARY - 1;
    let suppressed = [0, 1023, (last - 1) as u32];
    let entries = [
        (0, 0, 63.0_f32),
        (31, 0, 13.0),
        (32, 0, 14.0),
        (1023, 0, 63.0),
        (1024, 0, 14.0),
        (last, 0, 14.0),
        (last, 1, 16.0),
        (last - 1, 1, 64.0),
        (31, 1, 14.0),
        (2049, 3, -1.0),
        (97, 5, 2.0),
        (2048, 5, 13.0),
        (13, 6, 2.0),
        (9231, 6, 0.5),
    ];
    let bits = |value: f32| ((value.to_bits() >> 16) as u16).to_le_bytes();
    let data = arena.as_bytes_mut();
    data.fill(0);
    for row in data.chunks_exact_mut(matrix.stride) {
        row[6..8].copy_from_slice(&bits(-3.0));
    }
    for (row, column, value) in entries {
        let start = row * matrix.stride + column * 2;
        data[start..start + 2].copy_from_slice(&bits(value));
    }
    // Touch every residue in every input lane, through the very last word. The
    // contributions are exact multiples of 1/256 and the bias of row 97 is 2.
    let sign = |i: usize| {
        if (i ^ (i / 32)).count_ones().is_multiple_of(2) {
            1.0_f32
        } else {
            -1.0_f32
        }
    };
    for column in 32..MODEL_WIDTH {
        let start = 97 * matrix.stride + column * 2;
        data[start..start + 2].copy_from_slice(&bits(sign(column) / 16.0));
    }
    let gains = [0, 1].map(|_| vec![1.0; MODEL_WIDTH]);
    let target = HeadTarget {
        arena: &arena,
        output: matrix,
        embedding: matrix,
        suppressed: &suppressed,
    };
    let own = NanoPicks::compile(device, &target, &gains, true).expect("a full vocabulary");
    let tiles = NanoTiles::compile(device, &[(matrix, false)]).expect("BF16 rows");
    let run = |columns: &[usize], pass: usize| {
        let rows = columns.len();
        let mut readouts = vec![0.0; rows * MODEL_WIDTH];
        for (row, &column) in columns.iter().enumerate() {
            let start = row * MODEL_WIDTH;
            readouts[start + column] = match column {
                4 => f32::NAN,
                6 => f32::MAX,
                _ => 1.0,
            };
            if column == 5 {
                for (i, own) in readouts[start..start + MODEL_WIDTH]
                    .iter_mut()
                    .enumerate()
                    .skip(32)
                {
                    *own = sign(i) / 16.0;
                }
            }
        }
        let mut room = (0..wide::COUNT)
            .map(|_| device.allocate(256))
            .collect::<Result<Vec<_>, _>>()
            .expect("a pass");
        room[wide::INPUT_HALF] = held(device, &float_bytes(&readouts)).expect("readouts");
        let slots = PickSlots::behind(room.len());
        room.extend(NanoPicks::room(device, true).expect("full vocabulary buffers"));
        PickSlots::clear(&mut room[slots.planes..]);
        let mut batch = device.batch_with(&mut room, true).expect("a batch");
        for step in own.tokens((&tiles, &arena), slots, (pass, rows)) {
            encode(&mut batch, step).expect("a vocabulary reduction");
        }
        encode(&mut batch, own.ends(slots, (pass, pass + 1), (rows, 0))).expect("shares");
        batch.finish_spans().expect("the pick runs");
        let chosen = room[slots.chosen].as_bytes();
        let shares = floats(room[slots.shares].as_bytes());
        let start = pass * STEP_ROWS;
        for at in 0..DRAFT_PASSES * STEP_ROWS {
            if !(start..start + rows).contains(&at) {
                assert_eq!(token(chosen, at), None, "outside the pass");
            }
        }
        (start..start + rows)
            .map(|at| (token(chosen, at), shares[at].to_bits()))
            .collect::<Vec<_>>()
    };
    let columns: [usize; STEP_ROWS] = std::array::from_fn(|row| row % 7);
    let many = run(&columns, DRAFT_PASSES - 1);
    let singles = [0, 1, 2, 3, 4, 5, 6].map(|column| run(&[column], 0)[0]);
    for (&column, result) in columns.iter().zip(&many) {
        assert_eq!(*result, singles[column], "order, position and neighbours");
    }
    let allowed = (VOCABULARY - suppressed.len()) as f64;
    let expected = [
        (
            32,
            3.0 + (-1.0_f64).exp() + (allowed - 4.0) * (-14.0_f64).exp(),
        ),
        (
            last as u32,
            1.0 + (-2.0_f64).exp() + (allowed - 2.0) * (-16.0_f64).exp(),
        ),
        (1, allowed),
        (2049, 1.0 + (allowed - 1.0) * (-2.0_f64).exp()),
    ];
    for ((word, value), (winner, mass)) in singles.into_iter().zip(expected) {
        assert_eq!(word, Some(winner));
        let relative = (f64::from(f32::from_bits(value)) * mass - 1.0).abs();
        assert!(relative < 2.0e-6, "relative error {relative}");
    }
    assert!(singles[4].0.is_none() && f32::from_bits(singles[4].1).is_nan());
    let best = 2.0 + (MODEL_WIDTH - 32) as f64 / 256.0;
    let mass = 1.0 + (13.0 - best).exp() + (allowed - 2.0) * (-best).exp();
    assert_eq!(singles[5].0, Some(97));
    assert!((f64::from(f32::from_bits(singles[5].1)) * mass - 1.0).abs() < 2.0e-6);
    // A single overflowing product cannot win or contaminate a different token.
    assert_eq!(singles[6], (Some(9231), 1.0_f32.to_bits()));
}
