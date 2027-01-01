// =============================================================================
// File: host_tests.rs
// Description: The host's part of a NemoChonk block, its prices and its load's bookkeeping, against the shared definitions. No card is opened.
// Example: cargo test -p tenta-backend-amd --features amd --lib kernels::nemochonk::host_tests
// =============================================================================

use super::coarse::picked_from;
use super::decode::StepProducts;
use super::drafts::COPIED_ROW_BYTES;
use super::host::{
    Blocks, Decays, IndexNorm, Landed, StoredRowDecoder, Team, abreast, abreast_into, add_rows,
    blend, blend_plain, finite_block, route_block,
};
use super::matrix::{CodeWidth, lane_table};
use super::plan::{DECAYS, HEAD_BANDS, Picks, STORAGES, TILE_TOKENS, TileStorage, head_runs};
use super::plan_tests::{Noise, same};
use super::price::{
    Directory, GAIN, LaidWeights, NemochonkAllowance, NemochonkQuote, NemochonkSeats, PlacedTensor,
    Price, READOUT, SHARED_PAIR, TAPS, TOKEN_ROWS, copy_end, mapped_bytes, matrices, named, pieces,
    residual_vectors,
};
use super::script::clear_waves;
use super::seats::{BLOCK_POSITIONS, STANDING_RECORDS, SeatRoomShape};
use super::single::{self, SingleProduct};
use super::sparse::NANO_CHOSEN_POSITIONS;
use super::step::{GatheredRecords, MOST_STEP_ROWS, StepGather, embeds, gathered, gathered_downs};
use super::target::{Twin, layer_key, twin_parts};
use super::{GATES, LATENT_WORDS, NANO, PAIR_CARDS, STREAM_WORDS, WINDOW, own_experts};
use crate::memory::PAGE_BYTES;
use std::ops::Range;
use tenta_core_types::encoding_code::PLAN_FP8_E4M3;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_device::plugin::repr::precision_role::{KV_CACHE_KEY, KV_CACHE_VALUE};
use tenta_execution_artifact::{
    ExecutionManifest, NEMOCHONK_EXPERTS, NanoRowGeometry, nemochonk_branches,
};
use tenta_quant::NumericRegistry;
use tenta_schedule::nemochonk::{Alone, normalized_latent, route_rows, routed_rows};
use tenta_schedule::routed::RoutedOrder;

/// Positions of a seat that chooses among them.
const SEAT_POSITIONS: usize = 1 << 18;

const HEAD_VALUES: usize = 256;

/// The wide form against the plain one, on values that do not round alike in two steps.
#[test]
fn the_wide_blend_is_the_plain_one() {
    let mut noise = Noise(0x9e1);
    let weights = noise.row(100, 1.);
    for weight in weights
        .into_iter()
        .chain([0., 1., f32::MIN_POSITIVE, 1e-42])
    {
        let values: [f32; HEAD_VALUES] = noise.row(HEAD_VALUES, 4.).try_into().unwrap();
        let first: [f32; HEAD_VALUES] = noise.row(HEAD_VALUES, 4.).try_into().unwrap();
        let (mut wide, mut plain) = (first, first);
        blend(weight, &values, &mut wide);
        blend_plain(weight, &values, &mut plain);
        assert!(same(&wide, &plain));
    }
}

/// Routes chosen on several threads are the shared ones, and a score that is no number is refused by both.
#[test]
fn a_routed_block_has_the_shared_order() {
    let mut noise = Noise(0x90a7);
    let bias = noise.row(NEMOCHONK_EXPERTS, 0.1);
    let team = Team::lease();
    for rows in [1, 3, 39, 77, 256] {
        let mut scores = noise.row(rows * NEMOCHONK_EXPERTS, 4.);
        let (weights, order) = route_block(&team, &scores, &bias, rows).unwrap();
        let (want, known) = route_rows(&scores, &bias, TILE_TOKENS).unwrap();
        assert!(order == known && same(weights.as_flattened(), want.as_flattened()));
        scores[rows * NEMOCHONK_EXPERTS - 1] = f32::NAN;
        assert!(route_block(&team, &scores, &bias, rows).is_none());
        assert!(route_rows(&scores, &bias, TILE_TOKENS).is_none());
    }
    assert!(route_block(&team, &[], &bias, 0).is_none());
    assert!(route_block(&team, &[0.; NEMOCHONK_EXPERTS], &bias, 2).is_none());
}

/// A routed block as two cards leave it: the shared rows cut in two, every other expert row on the second card.
struct Split {
    cards: [Picks; 2],
    raw: [Vec<f32>; 2],
    /// The expert rows by sorted position and the shared rows, as `routed_rows` takes them.
    outputs: Vec<f32>,
    shared: Vec<f32>,
}

fn made_split(noise: &mut Noise, rows: usize) -> Split {
    let outputs = noise.row(rows * GATES * LATENT_WORDS, 1.);
    let shared = noise.row(rows * STREAM_WORDS, 1.);
    let mut cards = [Picks::default(), Picks::default()];
    let mut raw = [Vec::new(), Vec::new()];
    let cut = rows / 3;
    for (rank, (card, raw)) in cards.iter_mut().zip(&mut raw).enumerate() {
        card.shared = if rank == 0 { 0..cut } else { cut..rows };
        raw.extend_from_slice(
            &shared[card.shared.start * STREAM_WORDS..card.shared.end * STREAM_WORDS],
        );
        for position in (rank..rows * GATES).step_by(2) {
            card.placed.push(position);
            raw.extend_from_slice(&outputs[position * LATENT_WORDS..][..LATENT_WORDS]);
        }
        card.used = raw.len();
    }
    Split {
        cards,
        raw,
        outputs,
        shared,
    }
}

/// The latent rows and the sums of a block, from the words its cards left. `expanded` stands for the last product.
fn reduced(
    team: &Team,
    split: &Split,
    (weights, order): (&[[f32; GATES]], &RoutedOrder),
    gain: &[f32],
    expanded: &[f32],
) -> Option<(Vec<f32>, Vec<f32>)> {
    let rows = weights.len();
    let raw = split.raw.each_ref().map(Vec::as_slice);
    // What an earlier block left in the buffers does not matter.
    let mut shared = vec![f32::NAN; rows * STREAM_WORDS];
    let mut latents = vec![f32::NAN; rows * LATENT_WORDS];
    Landed::find(&split.cards, &raw, rows, order)?.reduce(
        team,
        weights,
        gain,
        &mut shared,
        &mut latents,
    )?;
    add_rows(team, &mut shared, expanded)?;
    Some((latents, shared))
}

/// Rows reduced where they landed have the bits of the shared reduction over sorted copies of them.
#[test]
fn a_reduction_in_place_is_the_shared_one() {
    let mut noise = Noise(0x4ed);
    let bias = noise.row(NEMOCHONK_EXPERTS, 0.1);
    let gain = noise.row(LATENT_WORDS, 1.);
    let team = Team::lease();
    for rows in [1, 3, 8, 39, 77, 256] {
        let scores = noise.row(rows * NEMOCHONK_EXPERTS, 4.);
        let (weights, order) = route_rows(&scores, &bias, TILE_TOKENS).unwrap();
        let split = made_split(&mut noise, rows);
        let expanded = noise.row(rows * STREAM_WORDS, 1.);
        let mut known = Vec::new();
        let sums = routed_rows(
            &weights,
            &order,
            &split.outputs,
            &gain,
            split.shared.clone(),
            |latents| {
                known = latents.to_vec();
                Ok(expanded.clone())
            },
            || "refused",
        );
        let routes = (weights.as_slice(), &order);
        let (latents, shared) = reduced(&team, &split, routes, &gain, &expanded).unwrap();
        assert!(same(&latents, &known), "the latents of {rows} rows");
        assert!(same(&shared, &sums.unwrap()), "the sums of {rows} rows");
    }
}

/// The sum of a row runs in gate order. Picks in another order of the same values give other bits.
#[test]
fn a_row_is_summed_in_gate_order() {
    let (mut large, mut opposite, small) = (
        [1e20; LATENT_WORDS],
        [-1e20; LATENT_WORDS],
        [3.; LATENT_WORDS],
    );
    (large[0], opposite[0]) = (0., 0.);
    let zero = [0.; LATENT_WORDS];
    let mut picks = [&zero[..]; GATES];
    (picks[0], picks[1], picks[2]) = (&large[..], &opposite[..], &small[..]);
    let gain = [1.; LATENT_WORDS];
    let kept = normalized_latent(&[1.; GATES], &picks, &gain).unwrap();
    picks.swap(1, 2);
    let lost = normalized_latent(&[1.; GATES], &picks, &gain).unwrap();
    assert!(kept[1] > 0.9 && lost[1] == 0. && lost[0] > 0.);
}

/// A block whose picks do not fill it, or whose rows are no numbers, leaves no answer.
#[test]
fn a_block_with_a_missing_pick_is_refused() {
    let mut noise = Noise(5);
    let rows = 6;
    let team = Team::lease();
    let scores = noise.row(rows * NEMOCHONK_EXPERTS, 4.);
    let (weights, order) = route_rows(&scores, &[0.; NEMOCHONK_EXPERTS], TILE_TOKENS).unwrap();
    let gain = [1.; LATENT_WORDS];
    let expanded = vec![0.5; rows * STREAM_WORDS];
    let answers = |split: &Split, order: &RoutedOrder, gain: &[f32], expanded: &[f32]| {
        let routes = (weights.as_slice(), order);
        reduced(&team, split, routes, gain, expanded).is_some()
    };
    let refuses = |spoil: &dyn Fn(&mut Split)| {
        let mut split = made_split(&mut Noise(6), rows);
        spoil(&mut split);
        !answers(&split, &order, &gain, &expanded)
    };
    assert!(!refuses(&|_| ()));
    // One pick twice, one off the block, one card's words short, a shared row twice, a row no card ran.
    assert!(refuses(
        &|split| split.cards[1].placed[3] = split.cards[0].placed[3]
    ));
    assert!(refuses(&|split| split.cards[0].placed[3] = rows * GATES));
    assert!(refuses(&|split| split.raw[1].truncate(1)));
    assert!(refuses(&|split| split.cards[1].shared = 1..rows - 1));
    assert!(refuses(&|split| split.cards[1].shared = 2..rows - 1));
    // A word that is no number in the first and the last row of each card.
    for rank in 0..2 {
        assert!(refuses(&|split| split.raw[rank][0] = f32::NAN));
        assert!(refuses(&|split| {
            let last = split.raw[rank].len() - 1;
            split.raw[rank][last] = f32::INFINITY;
        }));
    }
    let split = made_split(&mut Noise(6), rows);
    for change in [
        |order: &mut RoutedOrder| order.slot_of[1] = order.slot_of[0],
        |order: &mut RoutedOrder| order.slot_of[0] = u32::MAX,
        |order: &mut RoutedOrder| order.order.swap(0, 1),
        |order: &mut RoutedOrder| order.order.truncate(1),
    ] {
        let mut bad = order.clone();
        change(&mut bad);
        assert!(!answers(&split, &bad, &gain, &expanded));
    }
    assert!(!answers(&split, &order, &gain[1..], &expanded));
    assert!(!answers(&split, &order, &gain, &expanded[1..]));
    let mut huge = expanded.clone();
    huge[rows * STREAM_WORDS - 1] = f32::INFINITY;
    assert!(!answers(&split, &order, &gain, &huge));
}

#[test]
fn a_team_keeps_the_rows_in_order() {
    let team = Team::lease();
    for rows in 0..70 {
        let squares = (0..rows).map(|row| row * row).collect::<Vec<_>>();
        assert_eq!(abreast(&team, rows, |row| row * row), Some(squares.clone()));
        assert_eq!(abreast(&Alone, rows, |row| row * row), Some(squares));
        let mut out = vec![0.; rows * 3];
        let done = abreast_into(&team, &mut out, 3, |row, words| {
            words.fill(row as f32);
            Some(())
        });
        assert!(done.is_some() && out.iter().enumerate().all(|(i, &v)| v == (i / 3) as f32));
        let refused = abreast_into(&team, &mut out, 3, |row, _| (row + 1 != rows).then_some(()));
        assert_eq!(refused.is_none(), rows > 0);
    }
    assert!(abreast_into(&team, &mut [0.; 4], 3, |_, _| Some(())).is_none());
    let mut words = vec![1.; 9 * STREAM_WORDS + 1];
    assert!(finite_block(&team, &words) && finite_block(&team, &[]));
    for place in [0, 5 * STREAM_WORDS, 9 * STREAM_WORDS] {
        words[place] = f32::NAN;
        assert!(!finite_block(&team, &words));
        words[place] = 1.;
    }
}

/// The exponents are `decay * softplus(alpha . x + bias)`, also where the exponential of the sum overflows.
#[test]
fn exponents_follow_the_softplus() {
    let mut noise = Noise(0xdeca);
    let alpha = noise.row(DECAYS * STREAM_WORDS, 0.05);
    let mut bias = noise.row(DECAYS, 2.);
    (bias[0], bias[1]) = (900., -900.);
    let decay = noise.row(DECAYS, 2550.);
    let decays = Decays::checked(alpha.clone(), bias.clone(), decay.clone()).unwrap();
    let x = noise.row(STREAM_WORDS, 2.);
    let got = decays.exponents(&x);
    for (head, got) in got.into_iter().enumerate() {
        let row = &alpha[head * STREAM_WORDS..][..STREAM_WORDS];
        let sum = row
            .iter()
            .zip(&x)
            .map(|(&a, &b)| f64::from(a) * f64::from(b));
        let z = sum.sum::<f64>() + f64::from(bias[head]);
        let softplus = if z > 700. { z } else { z.exp().ln_1p() };
        let want = f64::from(decay[head]) * softplus;
        assert!(
            (f64::from(got) - want).abs() <= want.abs() * 1e-6 + 1e-30,
            "head {head}"
        );
    }
    assert!(Decays::checked(alpha[1..].to_vec(), bias.clone(), decay.clone()).is_err());
    bias[3] = f32::NAN;
    assert!(Decays::checked(alpha, bias, decay).is_err());
}

/// A stored position is the shared E4M3 row over the key, the value and the normalized index.
#[test]
fn a_stored_position_is_the_shared_cache_row() {
    let mut noise = Noise(0x5703);
    let (gain, bias) = (noise.row(128, 1.), noise.row(128, 0.5));
    let norm = IndexNorm::checked(gain.clone(), bias.clone()).unwrap();
    for size in [0., 1e-6, 0.004, 3., 60.] {
        let row = noise.row(640, size);
        let (kept, index) = row.split_at(512);
        let mean = index.iter().map(|&v| f64::from(v)).sum::<f64>() / 128.;
        let spread = index
            .iter()
            .map(|&v| (f64::from(v) - mean).powi(2))
            .sum::<f64>()
            / 128.;
        let mut want = kept.to_vec();
        for ((&v, &gain), &bias) in index.iter().zip(&gain).zip(&bias) {
            let unit = (f64::from(v) - mean) / (spread + 1e-6).sqrt();
            want.push((unit * f64::from(gain) + f64::from(bias)) as f32);
        }
        let want = <[f32; 640]>::try_from(want).unwrap();
        let got = norm.stored_row(&row[..256], &row[256..512], index);
        assert_eq!(
            got.unwrap(),
            tenta_numerics::nano_cache::target_row(&want).unwrap()
        );
    }
    let bad = [f32::NAN; 128];
    assert!(norm.stored_row(&[0.; 256], &[0.; 256], &bad).is_none());
    assert!(
        norm.stored_row(&[0.; 255], &[0.; 256], &[0.; 128])
            .is_none()
    );
    assert!(IndexNorm::checked(gain, bad.to_vec()).is_err());
}

/// FP16 steps of a block: ordinary, subnormal, zero and the largest of either sign, and one that is no number.
const STEPS: [u16; 8] = [
    0x3800, 0xb8a7, 0x0001, 0x83ff, 0x0000, 0x8000, 0x7bff, 0x7e00,
];

/// The rows the host decodes, against the layouts of their GGUF types.
#[test]
fn stored_rows_decode_to_their_values() {
    let decoder = |code: u32| StoredRowDecoder::of(code).unwrap().unwrap();
    let mut out = [0.; 32];
    let values: [f32; 32] = std::array::from_fn(|i| i as f32 * 0.25 - 3.);
    let bytes = values.map(f32::to_le_bytes);
    decoder(0).decode(bytes.as_flattened(), &mut out).unwrap();
    assert!(same(&out, &values));
    assert!(
        decoder(0)
            .decode(&bytes.as_flattened()[1..], &mut out)
            .is_none()
    );
    // GGUF 30 stores the high two bytes of each IEEE binary32 value.
    let bf = decoder(30);
    bf.decode(&[0x80, 0x3f, 0, 0x3f, 0, 0xc0], &mut out[..3])
        .unwrap();
    assert_eq!(out[..3], [1., 0.5, -2.]);
    assert!(bf.decode(&[0x80], &mut out[..1]).is_none());
    for word in 0..=u16::MAX {
        let [lo, hi] = word.to_le_bytes();
        let wanted = f32::from_le_bytes([0, 0, lo, hi]);
        assert_eq!(
            bf.decode(&[lo, hi], &mut out[..1]).is_some(),
            wanted.is_finite()
        );
        if wanted.is_finite() {
            assert_eq!(out[0].to_bits(), wanted.to_bits());
        }
    }
    // Q8_0: an FP16 scale, then 32 signed codes.
    let codes: [i8; 32] = std::array::from_fn(|i| (i * 9) as i8);
    let mut block = vec![0x00, 0x38];
    block.extend(codes.map(|code| code as u8));
    decoder(8).decode(&block, &mut out).unwrap();
    assert!(same(&out, &codes.map(|code| f32::from(code) * 0.5)));
    assert!(decoder(8).decode(&block[1..], &mut out).is_none());
    // Every code has the registry's bits under any step.
    let registered = Blocks::of("gguf-q8-0", 32, 34).unwrap();
    for step in STEPS {
        for codes in 0..8u8 {
            block[..2].copy_from_slice(&step.to_le_bytes());
            for (byte, i) in block[2..].iter_mut().zip(0..32) {
                *byte = codes * 32 + i;
            }
            let number = decoder(8).decode(&block, &mut out).is_some();
            assert_eq!(number, step != 0x7e00);
            if number {
                let mut want = [0.; 32];
                registered.decode(&block, &mut want).unwrap();
                assert!(same(&out, &want), "step {step:#x}");
            }
        }
    }
    // Q6_K: 128 bytes of low bits, 64 of high ones, 16 signed scales and an FP16 one, two blocks of it.
    let mut noise = Noise(0x6b);
    let mut stored = (0..420).map(|_| noise.next() as u8).collect::<Vec<_>>();
    let mut want = Vec::new();
    for block in stored.as_chunks_mut::<210>().0.iter_mut() {
        block[208..].copy_from_slice(&[0x00, 0x38]);
        for i in 0..256 {
            let (half, part, lane) = (i / 128, i % 128 / 32, i % 32);
            let low = (block[half * 64 + part % 2 * 32 + lane] >> (part / 2 * 4)) & 15;
            let high = (block[128 + half * 32 + lane] >> (part * 2)) & 3;
            let code = f32::from(low | (high << 4)) - 32.;
            want.push(0.5 * f32::from(block[192 + i / 16] as i8) * code);
        }
    }
    let mut out = vec![0.; 512];
    decoder(14).decode(&stored, &mut out).unwrap();
    assert!(out == want, "a sign of zero may differ, a value may not");
    // The registry has the signs as well, under steps that are negative, subnormal, zero or no number.
    let registered = Blocks::of("gguf-q6-k", 256, 210).unwrap();
    for step in STEPS {
        for block in stored.as_chunks_mut::<210>().0.iter_mut() {
            block[208..].copy_from_slice(&u16::to_le_bytes(step));
        }
        let number = decoder(14).decode(&stored, &mut out).is_some();
        assert_eq!(number, step != 0x7e00);
        if number {
            let mut want = vec![0.; 512];
            registered.decode(&stored, &mut want).unwrap();
            assert!(same(&out, &want), "step {step:#x}");
        }
    }
    assert!(decoder(14).decode(&stored[..419], &mut out).is_none());
    for (code, bytes) in [(12, 144), (13, 176), (23, 136)] {
        let mut out = [1.; 256];
        decoder(code).decode(&vec![0; bytes], &mut out).unwrap();
        assert_eq!(out, [0.; 256], "GGUF type {code}");
        assert!(
            decoder(code)
                .decode(&vec![0; bytes + 1], &mut out)
                .is_none()
        );
    }
    assert!(StoredRowDecoder::of(21).unwrap().is_none());
}

/// A write that crosses copied ranges sends exactly their bytes on, wherever it was cut.
#[test]
fn a_copied_range_receives_every_byte_once() {
    let twins = [(100..140, 0), (140..150, 256), (300..420, 512)];
    let twins = twins.map(|(source, copy)| Twin { source, copy });
    let source = (0..500u32).map(|i| (i * 7 % 251) as u8).collect::<Vec<_>>();
    for cut in [1, 9, 64, 149, 500] {
        let mut copies = vec![None; 640];
        for (i, part) in source.chunks(cut).enumerate() {
            for (bytes, to) in twin_parts(&twins, (i * cut) as u64, part.len() as u64) {
                for (slot, &byte) in copies[to..].iter_mut().zip(&part[bytes]) {
                    assert!(slot.replace(byte).is_none(), "a byte is copied twice");
                }
            }
        }
        for (i, copied) in copies.iter().enumerate() {
            let of = twins.iter().find_map(|twin| {
                let from = (i as u64).checked_sub(twin.copy)? + twin.source.start;
                twin.source.contains(&from).then(|| source[from as usize])
            });
            assert_eq!(*copied, of, "byte {i} in cuts of {cut}");
        }
    }
    assert!(twin_parts(&twins, 150, 150).is_empty() && twin_parts(&[], 0, 9).is_empty());
}

#[test]
fn a_tensor_name_gives_its_layer_and_key() {
    assert_eq!(
        layer_key("output_norm.weight").unwrap(),
        (NANO.layers, "output_norm.weight")
    );
    assert_eq!(
        layer_key(&named(7, "indexer.k_norm.bias")).unwrap(),
        (7, "indexer.k_norm.bias")
    );
    for bad in ["blk.40.ssm_a.weight", "blk.x.ssm_a.weight", "blk.7"] {
        assert!(layer_key(bad).is_err(), "{bad}");
    }
}

/// A file of the target's shapes: the experts in two types, everything else in a third.
fn made_directory() -> Directory {
    directory_of(|name| {
        if name.ends_with("ffn_up_exps.weight") {
            39
        } else if name.ends_with("ffn_down_exps.weight") {
            21
        } else {
            14
        }
    })
}

/// The types of the MXFP4 release: its experts and routers aside, every matrix is `Q8_0`.
fn mxfp4_release(name: &str) -> u32 {
    if name.ends_with("_exps.weight") {
        39
    } else if name.ends_with("ffn_gate_inp.weight") {
        0
    } else {
        8
    }
}

/// A file of the target's shapes whose matrices have the types `code` gives their names.
fn directory_of(code: impl Fn(&str) -> u32) -> Directory {
    let stored = |code: u32, rows: usize, columns: usize| {
        let storage = TileStorage::of(code).unwrap();
        PlacedTensor {
            span: 0,
            offset: 0,
            geometry: NanoRowGeometry {
                ggml_type: code,
                columns: columns as u64,
                rows: rows as u64,
                stride: (columns * storage.bytes / storage.elements) as u64,
            },
        }
    };
    let made = matrices()
        .unwrap()
        .into_iter()
        .map(|(name, rows, columns)| {
            let matrix = stored(code(&name), rows, columns);
            (name, matrix)
        });
    let recurrent = (0..NANO.layers)
        .filter(|&layer| nemochonk_branches(layer).is_some_and(|(sparse, _)| !sparse))
        .flat_map(|layer| {
            let decays = named(layer, "ssm_alpha.weight");
            let alpha = stored(code(&decays), DECAYS, STREAM_WORDS);
            let others = [TAPS, GAIN].map(|(key, rows, columns)| {
                let name = named(layer, &format!("{key}.weight"));
                (name, stored(0, rows, columns))
            });
            others.into_iter().chain([(decays, alpha)])
        });
    let vector = ("output_norm.weight".to_owned(), stored(0, 1, STREAM_WORDS));
    let (name, rows, columns) = TOKEN_ROWS;
    let tokens = (name.to_owned(), stored(code(name), rows, columns));
    Directory::made(made.chain(recurrent).chain([vector, tokens]))
}

fn cache_plan() -> [PrecisionRoleRepr; 2] {
    [KV_CACHE_KEY, KV_CACHE_VALUE].map(|role| {
        PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
    })
}

/// The quote of one seat over two cards that have room for everything, for a file of the MXFP4 release's types, whose
/// prompt and steps run on the matrix units, with room for a verify.
pub(crate) fn made_quote(positions: usize) -> NemochonkQuote {
    quote_of(positions, true)
}

/// Weights of a pair that do not depend on how many cards step the heads.
fn laid(whole: &[u64], halves: Option<&[u64]>) -> [LaidWeights; 2] {
    std::array::from_fn(|_| LaidWeights {
        whole: whole.to_vec(),
        halves: halves.map(<[u64]>::to_vec),
    })
}

/// [`made_quote`] with the exact products.
pub(crate) fn made_exact_quote(positions: usize) -> NemochonkQuote {
    quote_of(positions, false)
}

fn quote_of(positions: usize, units: bool) -> NemochonkQuote {
    let (directory, plan) = (directory_of(mxfp4_release), cache_plan());
    let arena = vec![1 << 30, 3 << 28];
    let seat = NemochonkSeats {
        units,
        coded: units,
        tries: units,
        single: false,
        count: 1,
        whole: 1,
        positions,
        requested: &plan,
        effective: &plan,
    };
    let room = NemochonkAllowance {
        cards: vec![u64::MAX; 2],
        weights: None,
        host: u64::MAX,
    };
    let price = Price::admitted(&directory, &laid(&arena, None), &seat, &room, 2).unwrap();
    NemochonkQuote {
        directory,
        arena,
        price,
        room: SeatRoomShape::whole(1, positions),
        single: false,
    }
}

/// Every type a file may store the embeddings in has the program that reads it or none, and a BF16 table and output matrix are
/// priced at their own rows on the host and on both cards.
#[test]
fn bf16_ends_are_priced_at_their_own_rows() {
    let programs =
        [8, 12, 13, 14, 30].map(|code| embeds(code).map(|program| format!("{program:?}")));
    let named =
        ["Q8", "Q4k", "Q5k", "Q6k", "Bf16"].map(|name| Some(format!("NanoStepEmbed{name}")));
    assert_eq!(programs, named);
    assert!([0, 23, 39].into_iter().all(|code| embeds(code).is_none()));
    let plan = cache_plan();
    let price = |code: u32| {
        let ends = [TOKEN_ROWS.0, READOUT.0];
        let directory = directory_of(|name| {
            if ends.contains(&name) {
                code
            } else {
                mxfp4_release(name)
            }
        });
        // The matrix units take the layers whatever the two ends are stored in.
        assert!(directory.takes_units().unwrap());
        let row = |name: &str| {
            let stored = directory.shaped(name, NANO.vocabulary, STREAM_WORDS);
            stored.unwrap().geometry.stride
        };
        let half = NANO.vocabulary as u64 / 2 * row(READOUT.0);
        let seat = NemochonkSeats {
            units: true,
            coded: true,
            tries: true,
            single: false,
            count: 1,
            whole: 1,
            positions: 4096,
            requested: &plan,
            effective: &plan,
        };
        let room = NemochonkAllowance {
            cards: vec![u64::MAX; 2],
            weights: None,
            host: u64::MAX,
        };
        let laid = laid(&[2 * half, 0], Some(&[half, half]));
        let price = Price::admitted(&directory, &laid, &seat, &room, 2).unwrap();
        assert!(price.is_halved() && price.tries());
        (price, NANO.vocabulary as u64 * row(TOKEN_ROWS.0))
    };
    let [(eights, eight_bytes), (halves, half_bytes)] = [8, 30].map(price);
    assert_eq!(half_bytes, 262_144 * 6_144);
    assert_eq!(eights.tokens, eight_bytes.next_multiple_of(4096));
    assert_eq!(halves.tokens, half_bytes.next_multiple_of(4096));
    assert_eq!(halves.host - eights.host, halves.tokens - eights.tokens);
    for (eights, halves) in eights.cards.iter().zip(&halves.cards) {
        let [eights, halves] = [eights, halves].map(|card| card.holding().unwrap());
        assert_eq!(
            halves.weights - eights.weights,
            (half_bytes - eight_bytes) / 2
        );
        assert_eq!(
            (halves.seats, halves.working),
            (eights.seats, eights.working)
        );
    }
}

/// The room a head asks for holds the copied rows of every output matrix its pick reads. Any other type is refused by its
/// number, which [`super::drafts`] asks for before it allocates.
#[test]
fn a_head_is_priced_for_every_output_matrix_it_reads() {
    for storage in STORAGES {
        let row = STREAM_WORDS * storage.bytes / storage.elements;
        match picked_from(storage.code) {
            Ok(_) => assert!(row <= COPIED_ROW_BYTES, "type {}", storage.code),
            Err(error) => {
                let named = format!("not of type {}", storage.code);
                assert!(error.to_string().contains(&named), "{error}");
                assert!(![8, 13, 14].contains(&storage.code));
            }
        }
    }
    assert!(picked_from(30).is_err());
}

/// A start is priced whole before it takes anything, and one byte less than its price refuses it.
#[test]
fn a_start_is_admitted_at_its_price_and_not_below_it() {
    let (directory, plan) = (made_directory(), cache_plan());
    let seat = |positions: usize| NemochonkSeats {
        units: false,
        coded: false,
        tries: false,
        single: false,
        count: 1,
        whole: 1,
        positions,
        requested: &plan,
        effective: &plan,
    };
    let price = Price::of(&directory, &[1 << 30, 3 << 28], &seat(SEAT_POSITIONS), 1).unwrap();
    let [first, second] = price.cards.as_slice() else {
        panic!("two cards");
    };
    // Only the types the matrices use have a table, on both cards.
    for card in [first, second] {
        assert_eq!(card.maps.keys().copied().collect::<Vec<_>>(), [14, 21]);
    }
    // The copies are the shared pairs of 28 layers, each matrix on a multiple of 256.
    let copies = (0..NANO.layers)
        .flat_map(|layer| SHARED_PAIR.map(|(key, ..)| named(layer, &format!("{key}.weight"))))
        .filter_map(|name| directory.get(&name).ok())
        .map(|stored| (stored.geometry.rows * stored.geometry.stride).next_multiple_of(256))
        .sum::<u64>();
    assert!(first.copies == 0 && (copies - 255..=copies).contains(&second.copies));
    // A seat's record is all heads' and so the first card's, beside those that stand whoever has a seat.
    let record = 32 * 24 * (64 * 128 + 3 * 704) * 4;
    let standing = 1 + STANDING_RECORDS as u64;
    assert_eq!(first.seats.records, [standing, record]);
    assert_eq!(second.seats.records, [standing, 0]);
    // Eight sparse layers: half of the keys and the values on each card, and the whole index on the last one.
    let positions = SEAT_POSITIONS as u64;
    let halves = 8 * positions * 256;
    let bytes = |[count, bytes]: [u64; 2]| count * bytes;
    assert_eq!(bytes(first.seats.extents), halves);
    assert_eq!(bytes(second.seats.extents), halves + 8 * positions * 128);
    let lists = positions / BLOCK_POSITIONS as u64 * 4;
    assert_eq!([first.seats.lists, second.seats.lists], [lists; 2]);
    let cards = [first.total().unwrap(), second.total().unwrap()];
    let admits = |cards: &[u64], host: u64| {
        let cards = cards.to_vec();
        price
            .admit(&NemochonkAllowance {
                cards,
                weights: None,
                host,
            })
            .is_ok()
    };
    assert!(admits(&cards, price.host));
    assert!(!admits(&[cards[0] - 1, cards[1]], price.host));
    assert!(!admits(&[cards[0], cards[1] - 1], price.host));
    assert!(!admits(&cards, price.host - 1) && !admits(&cards[..1], price.host));
    // The token embeddings are the host's, whole pages of them, and a host without room for them is told so.
    let rows = directory.get(TOKEN_ROWS.0).unwrap().geometry.bytes();
    assert!((rows..rows + 2 * PAGE_BYTES).contains(&price.tokens) && price.host > price.tokens);
    let bare = NemochonkAllowance {
        cards: cards.to_vec(),
        weights: None,
        host: price.host - price.tokens,
    };
    let refusal = price.admit(&bare).unwrap_err().to_string();
    let named = format!("{} of them for the token embeddings", price.tokens);
    assert!(refusal.contains(&named), "{refusal}");
    // The parts a card is accounted by add up to its price, and a bound on its weights is one more limit.
    let held = second.holding().unwrap();
    assert_eq!(held.total().unwrap(), cards[1]);
    assert_eq!(held.seats, [0, bytes(second.seats.extents), lists]);
    assert!(held.weights >= second.arena + second.copies && held.working > 0 && held.tables > 0);
    let heaviest = first.holding().unwrap().weights.max(held.weights);
    let bounded = |most: u64| {
        price.admit(&NemochonkAllowance {
            cards: cards.to_vec(),
            weights: Some(most),
            host: price.host,
        })
    };
    assert!(bounded(heaviest).is_ok());
    let short = bounded(heaviest - 1).unwrap_err();
    assert_eq!(short.kind(), std::io::ErrorKind::OutOfMemory);
    // A shorter seat holds fewer keys and values and the same buffers.
    let short = Price::of(&directory, &[1 << 30, 3 << 28], &seat(17), 1).unwrap();
    assert!(short.cards[0].seats.extents[0] == 1 && short.host == price.host);
    for positions in [0, WINDOW + 1] {
        assert!(Price::of(&directory, &[1 << 30, 3 << 28], &seat(positions), 1).is_err());
    }
    // No card chooses positions for itself alone.
    let alone = |positions: usize| Price::of(&directory, &[1 << 30], &seat(positions), 1);
    assert!(alone(NANO_CHOSEN_POSITIONS).is_ok());
    let refusal = alone(NANO_CHOSEN_POSITIONS + 1).unwrap_err().to_string();
    assert!(
        refusal.contains("2049 positions off a pair of cards"),
        "{refusal}"
    );
    let half = [KV_CACHE_KEY].map(|role| {
        PrecisionRoleRepr::request(role, PrecisionRoleRepr::REQUIRED, PLAN_FP8_E4M3, [0; 4])
    });
    let seat = NemochonkSeats {
        units: false,
        coded: false,
        tries: false,
        single: false,
        count: 1,
        whole: 1,
        positions: 64,
        requested: &half,
        effective: &half,
    };
    assert!(Price::of(&directory, &[1 << 30], &seat, 1).is_err());
}

fn stride_of_readout(directory: &Directory) -> u64 {
    directory.get(READOUT.0).unwrap().geometry.stride
}

/// The heads of the recurrent layers go to every card that has room for its part of them, and a card without that
/// room costs no start.
#[test]
fn the_recurrent_heads_go_where_there_is_room() {
    let (directory, plan) = (made_directory(), cache_plan());
    let seat = NemochonkSeats {
        units: false,
        coded: false,
        tries: false,
        single: false,
        count: 1,
        whole: 1,
        positions: SEAT_POSITIONS,
        requested: &plan,
        effective: &plan,
    };
    let arena = [1 << 30, 3 << 28];
    let half = NANO.vocabulary as u64 / 2 * stride_of_readout(&directory);
    let halves = [arena[0] - half, arena[1] + half];
    let price = |stepping: usize| Price::of(&directory, &arena, &seat, stepping);
    let (one, two) = (price(1).unwrap(), price(2).unwrap());
    assert!(price(0).is_err() && price(3).is_err());
    let heads = |price: &Price| {
        price
            .cards
            .iter()
            .map(|card| card.heads.clone())
            .collect::<Vec<_>>()
    };
    assert_eq!(
        (heads(&one), heads(&two)),
        (vec![0..24, 0..0], vec![0..12, 12..24])
    );
    // State and past rows are divided, not copied.
    let record = |price: &Price, rank: usize| price.cards[rank].seats.records[1];
    let whole = record(&one, 0);
    assert_eq!([0, 1].map(|rank| record(&two, rank)), [whole / 2; 2]);
    // The first card reads its own arena alone. The second copies the strengths and the gain of its heads.
    assert_eq!(two.cards[0].copies, 0);
    assert!(two.cards[1].copies > one.cards[1].copies);
    assert_eq!(two.host, one.host);
    let room = |price: &Price| {
        price
            .cards
            .iter()
            .map(|card| card.total().unwrap())
            .collect::<Vec<_>>()
    };
    let placed = |cards: &[u64], most: usize| {
        let (cards, host) = (cards.to_vec(), one.host);
        Price::admitted(
            &directory,
            &laid(&arena, Some(&halves)),
            &seat,
            &NemochonkAllowance {
                cards,
                weights: None,
                host,
            },
            most,
        )
        .ok()
    };
    let (alone, shared) = (room(&one), room(&two));
    // The second card takes half of the readout behind the heads, and only where it fits as well.
    let wide = |price: &Price| price.clone().halved(&halves);
    let ample = [alone[0].max(shared[0]), alone[1].max(shared[1])];
    let wider = room(&wide(&two))[1].max(room(&wide(&one))[1]);
    assert!(wider > ample[1]);
    assert!(wide(&two).is_halved() && !two.is_halved());
    assert_eq!(wide(&two).cards[0].readout, 0..NANO.vocabulary / 2);
    assert_eq!(
        wide(&two).cards[1].readout,
        NANO.vocabulary / 2..NANO.vocabulary
    );
    assert_eq!(placed(&ample, 9).as_ref(), Some(&two));
    assert_eq!(placed(&[ample[0], wider], 9), Some(wide(&two)));
    assert_eq!(placed(&[ample[0], wider], 1), Some(wide(&one)));
    let least = room(&wide(&one))[1];
    assert_eq!(placed(&[ample[0], least - 1], 1).as_ref(), Some(&one));
    let kept = placed(&[ample[0], shared[1] - 1], 2).unwrap();
    assert_eq!(heads(&kept), heads(&one));
    // A first card too short for the whole readout starts with the half of it.
    let tight = [room(&wide(&two))[0], wider];
    assert!(tight[0] < shared[0]);
    assert_eq!(placed(&tight, 2), Some(wide(&two)));
    // All heads on the first card take more of it than half of them and the packed taps, so nothing fits below that.
    assert!(room(&wide(&one))[0] > tight[0]);
    assert_eq!(placed(&[tight[0] - 1, wider], 2), None);
}

/// The prompt goes to the matrix units where it is asked to, the file's types have a product there and both cards have
/// the room. Everywhere else the start is the one of the exact products.
#[test]
fn a_prompt_goes_to_the_units_where_they_take_the_file() {
    let (release, plan) = (directory_of(mxfp4_release), cache_plan());
    let seat = |units: bool| NemochonkSeats {
        units,
        coded: false,
        tries: false,
        single: false,
        count: 1,
        whole: 1,
        positions: SEAT_POSITIONS,
        requested: &plan,
        effective: &plan,
    };
    let arena = [1 << 30, 3 << 28];
    let ample = [u64::MAX; 2];
    let admitted = |directory: &Directory, asked: bool, cards: &[u64], most: usize| {
        let allowance = NemochonkAllowance {
            cards: cards.to_vec(),
            weights: None,
            host: u64::MAX,
        };
        Price::admitted(
            directory,
            &laid(&arena, None),
            &seat(asked),
            &allowance,
            most,
        )
        .unwrap()
    };
    assert!(release.takes_units().unwrap());
    let (exact, coded) = (
        admitted(&release, false, &ample, 2),
        admitted(&release, true, &ample, 2),
    );
    assert!(!exact.units() && coded.units() && coded.host > exact.host);
    assert!(coded.cards.iter().all(|card| card.units > 0));
    // Several seats at once take steps that read codes, and room for the rows of all in the scratch and beside it.
    let crowd = Price::of(&release, &arena, &seat(true), 2).unwrap();
    let crowd = crowd.with_codes(&release).unwrap();
    assert!(crowd.coded() && !crowd.units() && !coded.coded());
    for (crowd, exact) in crowd.cards.iter().zip(&exact.cards) {
        assert!(crowd.step > exact.step && crowd.scratch > exact.scratch);
    }
    // A verify's rows wait in room of their own on both cards, and a pair that is a byte short of it steps without.
    let asked = NemochonkSeats {
        coded: true,
        tries: true,
        single: false,
        ..seat(true)
    };
    let start = |cards: &[u64]| {
        let allowance = NemochonkAllowance {
            cards: cards.to_vec(),
            weights: None,
            host: u64::MAX,
        };
        Price::admitted(&release, &laid(&arena, None), &asked, &allowance, 2).unwrap()
    };
    let trying = start(&ample);
    assert!(trying.tries() && trying.cards.iter().all(|card| card.tries));
    let unread = Price::of(&release, &arena, &asked, 2).unwrap();
    let unread = unread
        .with_units(&release)
        .unwrap()
        .with_codes(&release)
        .unwrap();
    assert!(!unread.tries());
    let unread = unread.with_tries().unwrap();
    let whole = [0, 1].map(|rank| unread.cards[rank].total().unwrap());
    assert!(start(&whole).tries());
    for short in [[whole[0] - 1, whole[1]], [whole[0], whole[1] - 1]] {
        let price = start(&short);
        assert!(price.coded() && price.units() && !price.tries());
    }
    // They start at their price, and a byte below it on either card the exact products do.
    let least = Price::of(&release, &arena, &seat(true), 2).unwrap();
    let least = least.with_units(&release).unwrap();
    let least = [0, 1].map(|rank| least.cards[rank].total().unwrap());
    assert!(admitted(&release, true, &least, 2).units());
    for rank in 0..2 {
        let mut cards = least;
        cards[rank] -= 1;
        assert!(!admitted(&release, true, &cards, 2).units());
    }
    // One card, heads on one card, and a matrix no unit takes.
    assert!(!admitted(&release, true, &ample, 1).units());
    assert!(!made_directory().takes_units().unwrap());
    for (odd, code) in [
        ("blk.3.attn_output.weight", 30),
        ("blk.9.ffn_up_exps.weight", 21),
    ] {
        let other = directory_of(|name| {
            if name == odd {
                code
            } else {
                mxfp4_release(name)
            }
        });
        assert!(!other.takes_units().unwrap(), "{odd}");
        assert!(!admitted(&other, true, &ample, 2).units());
    }
    // Every type of the smaller release, whose layers mix them.
    let mixed = directory_of(|name| match name {
        _ if name.ends_with(".indexer.attn_k.weight") => 30,
        "blk.9.ffn_down_exps.weight" => 21,
        "blk.12.ffn_down_exps.weight" => 18,
        _ if name.ends_with(".attn_k.weight") || name.contains("_shexp") => 14,
        _ => mxfp4_release(name),
    });
    assert!(mixed.takes_units().unwrap() && mixed.tiled().unwrap());
    assert!(admitted(&mixed, true, &ample, 2).units());
    // The smallest release mixes more of them, most without a tile program: there an exact prompt goes token by token.
    let smallest = |name: &str| match name {
        "blk.5.ffn_up_exps.weight" => 17,
        "blk.4.ffn_down_exps.weight" => 22,
        "blk.6.ffn_down_exps.weight" => 16,
        "blk.7.ffn_down_exps.weight" => 17,
        "blk.0.ffn_up.weight" | "blk.1.ffn_down.weight" => 23,
        _ if name.ends_with(".ffn_up_exps.weight") => 16,
        _ if name.ends_with(".ffn_down_exps.weight") => 19,
        _ if name.ends_with(".ffn_up.weight") || name.ends_with(".ffn_down.weight") => 12,
        "output.weight" => 13,
        _ if name.contains(".indexer.") => mxfp4_release(name),
        _ if name.ends_with(".attn_k.weight") => 12,
        _ if name.contains("_shexp") || name.ends_with(".attn_q.weight") => 13,
        _ => mxfp4_release(name),
    };
    let release = directory_of(smallest);
    assert!(release.takes_units().unwrap() && !release.tiled().unwrap());
    assert!(admitted(&release, true, &ample, 2).units());
    // A router the tiles cannot read, and ups that no program activates.
    for (odd, code) in [
        ("blk.9.ffn_gate_inp.weight", 13),
        ("blk.9.ffn_up_exps.weight", 22),
        ("blk.9.ffn_up_exps.weight", 19),
    ] {
        let other = directory_of(|name| if name == odd { code } else { smallest(name) });
        assert!(!other.takes_units().unwrap(), "{odd}");
    }
}

/// The types of the original release: MXFP4 experts beside BF16.
fn original_release(name: &str) -> u32 {
    if name.ends_with("_exps.weight") {
        39
    } else {
        30
    }
}

/// A prompt has one BF16 term over every matrix of the original release that takes it or over none: 280 of them and the experts.
/// A GGUF file in the same types has none, nor has a release with one matrix in another type.
#[test]
fn a_bf16_prompt_takes_the_release_whole_or_not_at_all() {
    let of = |product: SingleProduct| {
        let all = matrices().unwrap().into_iter().map(|(name, ..)| name);
        let own = all.filter(|name| single::product_of(name).unwrap() == product);
        own.collect::<Vec<_>>()
    };
    let grouped = of(SingleProduct::Grouped);
    assert_eq!(grouped.len(), 280);
    let ends = |key: &str| grouped.iter().filter(|name| name.ends_with(key)).count();
    for key in ["attn_q", "attn_k", "attn_v", "attn_gate", "attn_output"] {
        assert_eq!(ends(&format!(".{key}.weight")), 32, "{key}");
    }
    let [dense, routed] = [4, 28];
    assert_eq!(
        (ends(".ffn_up.weight"), ends(".ffn_down.weight")),
        (dense, dense)
    );
    for key in [
        "ffn_up_shexp",
        "ffn_down_shexp",
        "ffn_latent_down",
        "ffn_latent_up",
    ] {
        assert_eq!(ends(&format!(".{key}.weight")), routed, "{key}");
    }
    assert_eq!(of(SingleProduct::Expert).len() * NEMOCHONK_EXPERTS, 28_672);
    let exact = of(SingleProduct::Exact);
    for key in [
        "ssm_beta",
        "ffn_gate_inp",
        "indexer.proj",
        "indexer.attn_k",
        "indexer.attn_q_b",
    ] {
        assert!(
            exact
                .iter()
                .any(|name| name.ends_with(&format!(".{key}.weight"))),
            "{key}"
        );
    }
    assert!(exact.iter().any(|name| name == READOUT.0));
    let release = directory_of(original_release);
    assert!(!release.takes_single().unwrap());
    assert!(release.released().takes_single().unwrap());
    assert!(
        !directory_of(mxfp4_release)
            .released()
            .takes_single()
            .unwrap()
    );
    for (odd, code) in [
        ("blk.0.attn_gate.weight", 0),
        ("blk.9.ffn_latent_up.weight", 8),
        ("blk.9.ffn_up_exps.weight", 30),
        ("blk.9.ffn_gate_inp.weight", 13),
    ] {
        let other = directory_of(|name| {
            if name == odd {
                code
            } else {
                original_release(name)
            }
        });
        assert!(!other.released().takes_single().unwrap(), "{odd}");
    }
}

/// A pair steps over codes where BF16 lies beside the experts. The second card has no copies for products that stay whole,
/// the planes have room for their FP32 rows, and a byte less on either card refuses the codes before anything is allocated.
#[test]
fn steps_over_codes_take_bf16_beside_the_experts() {
    let (release, plan) = (directory_of(original_release), cache_plan());
    let (arena, ample) = ([1 << 30, 3 << 28], [u64::MAX; 2]);
    let seat = |coded: bool| NemochonkSeats {
        units: true,
        coded,
        tries: coded,
        single: false,
        count: 1,
        whole: 1,
        positions: SEAT_POSITIONS,
        requested: &plan,
        effective: &plan,
    };
    let admitted = |directory: &Directory, coded: bool, cards: &[u64], most: usize| {
        let allowance = NemochonkAllowance {
            cards: cards.to_vec(),
            weights: None,
            host: u64::MAX,
        };
        let laid = laid(&arena, None);
        Price::admitted(directory, &laid, &seat(coded), &allowance, most).unwrap()
    };
    let steps = |code: &dyn Fn(&str) -> u32| directory_of(code).steps().unwrap();
    assert_eq!(steps(&original_release), Some(StepProducts::Mixed));
    assert_eq!(steps(&mxfp4_release), Some(StepProducts::Codes));
    let (exact, coded) = (
        admitted(&release, false, &ample, 2),
        admitted(&release, true, &ample, 2),
    );
    // The prompt has no units for the file, and the steps do not need them.
    assert!(!exact.units() && !exact.coded() && !coded.units());
    assert!(coded.coded() && coded.tries() && !coded.copied());
    assert_eq!(coded.products(), StepProducts::Mixed);
    for (coded, exact) in coded.cards.iter().zip(&exact.cards) {
        assert_eq!(coded.copies, exact.copies);
        assert!(coded.step > exact.step && coded.scratch > exact.scratch);
    }
    // The room of a verify goes first, then the codes.
    let mut bare = Price::of(&release, &arena, &seat(true), 2).unwrap();
    bare = bare.with_codes(&release).unwrap();
    let least = [0, 1].map(|rank| bare.cards[rank].total().unwrap());
    let price = admitted(&release, true, &least, 2);
    assert!(price.coded() && !price.tries());
    for rank in 0..2 {
        let mut cards = least;
        cards[rank] -= 1;
        assert!(!admitted(&release, true, &cards, 2).coded());
    }
    assert!(!admitted(&release, true, &ample, 1).coded());
    // One matrix over codes that both cards share brings the copies back.
    let mixed = |name: &str| match name {
        "blk.3.attn_output.weight" => 8,
        _ => original_release(name),
    };
    assert!(admitted(&directory_of(mixed), true, &ample, 2).copied());
    // Experts in BF16, half a pair of them, and a type that no unit takes keep the exact products.
    for (odd, code) in [
        ("blk.9.ffn_up_exps.weight", 30),
        ("blk.9.ffn_down_exps.weight", 30),
        ("blk.9.ffn_up_shexp.weight", 8),
        ("blk.9.ffn_down_shexp.weight", 8),
        ("blk.0.ffn_up.weight", 8),
        ("blk.9.ffn_latent_up.weight", 0),
    ] {
        let other = |name: &str| {
            if name == odd {
                code
            } else {
                original_release(name)
            }
        };
        assert_eq!(steps(&other), None, "{odd}");
        assert!(!admitted(&directory_of(other), true, &ample, 2).coded());
    }
}

/// Several seats of the original release get exact steps of a row for each of them, 32 at the most, on planes of that many
/// rows. One seat costs what it did, and a GGUF file in the same types keeps its steps of one row. A byte less on a card or the
/// host refuses the start with that card, both amounts and what to lower, and says rightly whether one seat would start.
#[test]
fn several_seats_of_the_release_step_together_or_not_at_all() {
    let (release, plan) = (directory_of(original_release).released(), cache_plan());
    let arena = [1 << 30, 3 << 28];
    let admitted = |directory: &Directory, count: usize, cards: [u64; 2], host: u64| {
        let allowance = NemochonkAllowance {
            cards: cards.to_vec(),
            weights: None,
            host,
        };
        let seat = NemochonkSeats {
            units: true,
            coded: false,
            tries: false,
            single: false,
            count,
            whole: 1,
            positions: SEAT_POSITIONS,
            requested: &plan,
            effective: &plan,
        };
        Price::admitted(directory, &laid(&arena, None), &seat, &allowance, 2)
    };
    let ample = |directory: &Directory, count: usize| {
        admitted(directory, count, [u64::MAX; 2], u64::MAX).unwrap()
    };
    let stored = directory_of(original_release);
    for count in [1, 2, 32] {
        assert_eq!(ample(&stored, count).products(), StepProducts::Exact);
    }
    assert_eq!(ample(&release, 1), ample(&stored, 1));
    let totals = |price: &Price| [0, 1].map(|rank| price.cards[rank].total().unwrap());
    let mut before = ample(&release, 2);
    for (count, rows) in [
        (2, 2),
        (3, 3),
        (8, 8),
        (31, 31),
        (32, 32),
        (33, 32),
        (1024, 32),
    ] {
        let price = ample(&release, count);
        assert_eq!(price.products(), StepProducts::Several { rows });
        assert!(!price.coded() && !price.tries() && !price.copied());
        for (wide, narrow) in price.cards.iter().zip(&before.cards) {
            assert!(wide.step >= narrow.step && wide.scratch >= narrow.scratch);
            assert_eq!(wide.copies, narrow.copies);
        }
        assert!(price.host >= before.host);
        let least = totals(&price);
        assert_eq!(admitted(&release, count, least, price.host).unwrap(), price);
        for rank in 0..2 {
            let mut cards = least;
            cards[rank] -= 1;
            let refusal = admitted(&release, count, cards, price.host).unwrap_err();
            assert_eq!(refusal.kind(), std::io::ErrorKind::OutOfMemory);
            let (refusal, [need, room]) = (refusal.to_string(), [least[rank], cards[rank]]);
            let short = format!(
                "card {rank} needs {need} bytes and may take {room}, with exact steps of {rows} rows"
            );
            assert!(refusal.contains(&short), "{refusal}");
            let alone = admitted(&release, 1, cards, price.host).is_ok();
            assert_eq!(
                refusal.contains("Lower --max-sequences or"),
                alone,
                "{refusal}"
            );
            assert_eq!(refusal.contains("not even one seat"), !alone, "{refusal}");
        }
        let refusal = admitted(&release, count, least, price.host - 1).unwrap_err();
        assert!(refusal.to_string().contains("the host needs"), "{refusal}");
        before = price;
    }
    // Planes for two seats do not take the room of 32. A card with room for one seat is not filled with more rows.
    let [one, two, most] = [1, 2, 32].map(|count| ample(&release, count));
    let most_second = totals(&most)[1];
    assert!(totals(&two)[1] < most_second && totals(&one)[1] < most_second);
    let room = [totals(&one)[0], most_second - 1];
    let refusal = admitted(&release, 32, room, u64::MAX).unwrap_err();
    assert!(
        refusal.to_string().contains("one seat of this window fits"),
        "{refusal}"
    );
    let alone = admitted(&release, 1, room, one.host).unwrap();
    assert_eq!(alone.products(), StepProducts::Exact);
}

/// The manifest says which file the tensors come from, and one tensor of another origin makes it no release.
#[test]
fn only_the_release_steps_several_seats_together() {
    let (mut manifest, plan) = (super::release_device_tests::manifest(), cache_plan());
    let seat = NemochonkSeats {
        units: false,
        coded: false,
        tries: false,
        single: false,
        count: 8,
        whole: 1,
        positions: SEAT_POSITIONS,
        requested: &plan,
        effective: &plan,
    };
    let room = NemochonkAllowance {
        cards: vec![u64::MAX; 2],
        weights: None,
        host: u64::MAX,
    };
    let products = |manifest: &ExecutionManifest| {
        let quote = NemochonkQuote::of(manifest, &room, &seat).unwrap();
        quote.price.products()
    };
    assert_eq!(products(&manifest), StepProducts::Several { rows: 8 });
    manifest.tensors.last_mut().unwrap().provenance = "gguf".to_owned();
    assert_eq!(products(&manifest), StepProducts::Exact);
}

/// The table of a type whose index names eight columns has every literal of its grid, and the mask of every run of signs.
#[test]
fn the_tables_hold_every_literal() {
    let registry = NumericRegistry::with_standard_formats().unwrap();
    for (code, literals, values) in [
        (16, 256, [8, 25, 43]),
        (17, 512, [8, 25, 43]),
        (22, 1024, [8, 25, 43]),
        (19, 2048, [u8::MAX, 0, 1]),
    ] {
        let lanes = tenta_quant::packed_lanes::compile(&registry, code).unwrap();
        let grid = &lanes[4224..];
        assert_eq!(grid.len(), 8 * literals);
        let table = lane_table(&registry, code).unwrap();
        assert_eq!(table.len(), 8192 + 4096);
        let words = literals.min(512).max(literals / 2);
        for (at, value) in grid.iter().enumerate() {
            let (literal, column) = (at / 8, at % 8);
            let read = |from: usize| {
                let byte = table[from + 4 * (literal % words) + column % 4];
                values[usize::from(byte >> (4 * (literal / words) + 2 * (column / 4)) & 3)]
            };
            assert_eq!(read(0), *value, "type {code}, literal {literal}");
            let looked_up = if code == 16 {
                table[8192 + at]
            } else {
                read(8192)
            };
            assert_eq!(looked_up, *value, "type {code}, literal {literal}");
        }
        // IQ1_S has no signs, and its literals take the room of the masks
        let runs = [128, 256][usize::from(code == 22)];
        for run in (0..runs).filter(|_| code != 19) {
            let parity = (run as u32).count_ones() as usize % 2;
            let signs = if code == 22 { run } else { run | parity << 7 };
            let masks = &table[8192 + 2048 + 8 * run..][..8];
            let want: [u8; 8] = std::array::from_fn(|i| if signs >> i & 1 == 1 { 255 } else { 0 });
            assert_eq!(masks, want, "type {code}, signs {run}");
        }
    }
    // a type whose codes are values has nothing to look up
    for storage in STORAGES {
        assert_eq!(
            storage.indexed(),
            matches!(storage.code, 14 | 16..=19 | 21 | 22)
        );
    }
}

/// A card copies what its heads read of the first card's and nothing else.
#[test]
fn a_card_copies_what_its_heads_read() {
    let count = |rank: usize, heads: Range<usize>| pieces(rank, &heads, false).unwrap().len();
    // 28 routed layers have a shared pair. A recurrent one has three runs of strengths and a gain.
    assert_eq!((count(0, 0..24), count(0, 0..12)), (0, 0));
    assert_eq!(
        (count(1, 0..0), count(1, 12..24)),
        (28 * 2, 28 * 2 + 32 * 4)
    );
    // With rows of its own a card also has the other matrices of each layer and the strengths of the other card's heads.
    let whole = |rank: usize, heads: Range<usize>| pieces(rank, &heads, true).unwrap().len();
    assert_eq!(whole(0, 0..12), count(0, 0..12));
    let strengths = head_runs(HEAD_BANDS[3].0, HEAD_BANDS[3].1, &(0..12)).len();
    assert_eq!(
        whole(1, 12..24),
        count(1, 12..24) + 28 * 3 + 4 * 2 + 8 * 7 + 32 * (2 + strengths)
    );
    let directory = made_directory();
    for (rank, heads, rows) in [
        (1, 12..24, false),
        (1, 12..24, true),
        (1, 8..16, false),
        (5, 20..24, false),
    ] {
        let mut end = 0;
        for piece in pieces(rank, &heads, rows).unwrap() {
            let (rows, columns) = piece.shape;
            let stored = directory.shaped(&piece.name, rows, columns).unwrap();
            assert!(!piece.rows.is_empty() && piece.rows.end <= rows);
            let next = copy_end(end, stored, piece.rows.len()).unwrap();
            assert!(next >= end + piece.rows.len() as u64 * stored.geometry.stride);
            end = next;
        }
    }
}

/// A tensor of another shape or of a type without a product is refused by its name.
#[test]
fn a_tensor_no_product_reads_is_named() {
    let directory = made_directory();
    let name = named(3, "attn_q.weight");
    let (stored, storage) = directory.matrix(&name, 4096, STREAM_WORDS).unwrap();
    assert_eq!((storage.code, stored.geometry.rows), (14, 4096));
    let refusal = |directory: &Directory, name: &str, rows: usize| {
        let answer = directory.matrix(name, rows, STREAM_WORDS);
        answer.map(|_| ()).unwrap_err().to_string()
    };
    assert!(refusal(&directory, &name, 4095).contains(&name));
    assert!(refusal(&directory, "blk.3.none", 4096).contains("blk.3.none"));
    let mut other = *stored;
    other.geometry.ggml_type = 2;
    let made = Directory::made([(name.clone(), other)]);
    let refusal = refusal(&made, &name, 4096);
    assert!(
        refusal.contains(&name) && refusal.contains("type 2,"),
        "{refusal}"
    );
}

#[test]
fn buffers_and_copies_are_sized_as_they_are_mapped() {
    let sizes = [0, 1, 4096, 4097].map(|bytes| mapped_bytes(bytes).unwrap());
    assert_eq!(sizes, [0, 4096, 4096, 8192]);
    assert!(mapped_bytes(u64::MAX).is_err());
    let geometry = NanoRowGeometry {
        ggml_type: 14,
        columns: 256,
        rows: 3,
        stride: 210,
    };
    let stored = PlacedTensor {
        span: 0,
        offset: 0,
        geometry,
    };
    let first = copy_end(0, &stored, 3).unwrap();
    assert_eq!(
        (first, copy_end(first, &stored, 2).unwrap()),
        (630, 768 + 420)
    );
    assert!(copy_end(u64::MAX - 300, &stored, 3).is_err());
    let counts = [0, 1, 2].map(|forward| residual_vectors(forward).len());
    assert_eq!(counts, [4, 8, 10]);
}

/// Process isolation prevents another user of the global pool from warming it during admission.
#[test]
#[ignore = "requires a fresh process without other pool users"]
fn cold_host_refusal_does_not_start_workers() {
    use tenta_cpu_simd::WorkerPool;
    let (directory, plan) = (made_directory(), cache_plan());
    let seat = NemochonkSeats {
        units: false,
        coded: false,
        tries: false,
        single: false,
        count: 1,
        whole: 1,
        positions: SEAT_POSITIONS,
        requested: &plan,
        effective: &plan,
    };
    let arena = [1 << 30, 3 << 28];
    assert!(!WorkerPool::global_started());
    let cold = Price::of(&directory, &arena, &seat, 2).unwrap();
    let mut limit = NemochonkAllowance {
        cards: vec![u64::MAX; 2],
        weights: None,
        host: cold.host - 1,
    };
    assert!(Price::admitted(&directory, &laid(&arena, None), &seat, &limit, 2).is_err());
    assert!(!WorkerPool::global_started());
    limit.host += 1;
    let admitted = Price::admitted(&directory, &laid(&arena, None), &seat, &limit, 2).unwrap();
    assert_eq!(cold.host, admitted.host);
    assert!(!WorkerPool::global_started());
    let reservation = WorkerPool::global_reservation_bytes() as u64;
    let actual = WorkerPool::global().held_bytes() as u64;
    let warm = Price::admitted(&directory, &laid(&arena, None), &seat, &limit, 2).unwrap();
    assert_eq!(cold.host - warm.host, reservation - actual);
}

/// A launch is moved off the end of a full card, by no more waves than that takes, and no other launch is changed.
#[test]
fn no_launch_ends_at_a_full_card() {
    assert_eq!(clear_waves(0), 0);
    let ends_there = |waves: usize| waves.is_multiple_of(2048) || waves % 2048 > 2016;
    for waves in 1..=1 << 16 {
        let clear = clear_waves(waves);
        assert!(!ends_there(clear), "{waves} waves");
        assert!((waves..clear).all(ends_there), "{waves} waves");
    }
}

/// No step launches its experts with waves that end at a full card, and it adds no more records for that than it must.
#[test]
fn no_step_ends_the_waves_of_its_experts_at_a_full_card() {
    let width = CodeWidth::Int16;
    let ends_there = |waves: usize| waves.is_multiple_of(2048) || waves % 2048 > 2016;
    let mut added = 0;
    for count in [0, 1].map(|rank| own_experts(rank, PAIR_CARDS)) {
        for rows in 1..=MOST_STEP_ROWS {
            for (down_rows, down_waves) in [(width.record_rows(), 24), (width.turned_rows(), 12)] {
                let gather = StepGather {
                    picks: 0,
                    own: 0,
                    records: GatheredRecords {
                        ups: 0,
                        downs: 0,
                        slots: 0,
                    },
                    places: 0,
                    first: 0,
                    count,
                    rows,
                    down_rows,
                };
                let counts = gather.counts();
                let ups = (counts.ups, gathered(rows, count).0, 128);
                let downs = gathered_downs(rows, count, down_rows);
                for (records, least, waves) in [ups, (counts.downs, downs, down_waves)] {
                    assert!(
                        !ends_there(records * waves),
                        "{rows} rows, {records} records"
                    );
                    assert!((least..records).all(|fewer| ends_there(fewer * waves)));
                    added += records - least;
                }
            }
        }
    }
    assert!(added > 0);
}

/// The rows of every step up to the widest are gathered for the experts of either card of a pair, in records of either width.
#[test]
fn a_full_step_is_gathered_for_the_experts_of_either_card() {
    let width = CodeWidth::Int16;
    let mut first = 0;
    for rank in 0..PAIR_CARDS {
        let count = own_experts(rank, PAIR_CARDS);
        for rows in 1..=MOST_STEP_ROWS {
            for down_rows in [width.record_rows(), width.turned_rows()] {
                let gather = StepGather {
                    picks: 0x1000,
                    own: 0x2000,
                    records: GatheredRecords {
                        ups: 0x3000,
                        downs: 0x4000,
                        slots: 0x5000,
                    },
                    places: 0,
                    first,
                    count,
                    rows,
                    down_rows,
                };
                assert!(gather.packet().is_ok(), "card {rank}, {rows} rows");
            }
        }
        first += count;
    }
    assert_eq!(first, NEMOCHONK_EXPERTS);
}
