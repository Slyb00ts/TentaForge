// =============================================================================
// File: nano/on_device/picks_device_tests.rs
// Description: The steps between two passes of NemoChonk Nano's prediction head held on the device to their definitions: the
//              candidates a coarse copy names, the best of them, and the head's next row of it, alone and beside others.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::on_device::picks -- --ignored
// =============================================================================

use tenta_quant::coarse_rows;

use crate::device::{MetalBuffer, MetalDevice};
use crate::device_tests::open;
use crate::nano_price::{MODEL_WIDTH, STEP_ROWS, wide};

use super::super::super::embed::Embedding;
use super::super::super::floats;
use super::super::super::plan::NanoPlace;
use super::super::super::products::NanoTiles;
use super::super::super::units::{Draw, held, stride};
use super::super::encode;
use super::{HeadTarget, NanoPicks, PickSlots, proposed};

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
    room.extend(NanoPicks::room(device).expect("a draft's buffers"));
    let chosen = slots.chosen;
    room[chosen].as_bytes_mut().fill(0);
    let mut batch = device.batch_with(&mut room, true).expect("a batch");
    let target = (tiles, arena);
    for step in own.tokens(target, slots, (at, rows)) {
        encode(&mut batch, step).expect("a step");
    }
    encode(
        &mut batch,
        own.next(target, slots, (at, rows), wide::JOBS_HALF),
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
            NanoPicks::compile(device, &target, &gains).expect("the steps")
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
            let tokens = proposed(&chosen[STEP_ROWS * 8..], at, 1);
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
        let best = proposed(&chosen[STEP_ROWS * 8..], 1, 1)[0];
        let one = &readouts[MODEL_WIDTH..2 * MODEL_WIDTH];
        let picks = made(&[7, best]);
        let own = ran(device, &picks, (&tiles, &arena), one, 0);
        assert_ne!(proposed(&own.1, 0, 1), [best]);
    }
}
