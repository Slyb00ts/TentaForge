// =============================================================================
// File: nano/turns_device_tests.rs
// Description: The kernels a NemoChonk Nano pass runs in place of the host's turns, and the matrix units' activations, held
//              on the device to their host definitions bit for bit, and every row alone to the same row beside others.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::turns_device_tests -- --ignored
// =============================================================================

use crate::device::{MetalBuffer, MetalDevice, MetalDispatch};
use crate::device_tests::open;
use crate::error::MetalError;
use crate::nano_price::{
    EXPERTS, EXTENT_BYTES, INDEX, INDEX_SIDES, JOBS_CODE, LATENT_CHANNELS, LIMIT, LISTED,
    MODEL_WIDTH, ROUTE_PICKS, ROWS_CODE, SIDE_WIDTH, SIDES, TILE_WORDS, WAVE, WIDE, index_at,
    plane_at,
};

use super::floats;
use super::plan::NanoPlace;
use super::turns::{GRIDS, NanoTurns, PassSpan, RowKind};
use super::units::{
    Draw, NanoUnits, UnitAnswer, answer, clipped, exponential, half_bytes, held, nibble, tiles_of,
};

const CLEAN: [u8; 4] = u32::MAX.to_le_bytes();

type Built<'a> = Result<MetalDispatch<'a>, MetalError>;

fn run(device: &MetalDevice, job: Built<'_>) {
    device.run(&[job.expect("a dispatch")]).expect("it runs");
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn floats_of(device: &MetalDevice, values: &[f32]) -> MetalBuffer {
    held(device, &float_bytes(values)).expect("a buffer")
}

fn empty(device: &MetalDevice, bytes: usize) -> MetalBuffer {
    device.allocate(bytes).expect("a buffer")
}

fn clean(status: &MetalBuffer) {
    assert_eq!(status.as_bytes()[..4], CLEAN, "a site is reported");
}

fn words_of(buffer: &MetalBuffer) -> Vec<u32> {
    let words = buffer.as_bytes().as_chunks::<4>().0.iter();
    words.map(|&word| u32::from_le_bytes(word)).collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn halves_of(buffer: &MetalBuffer) -> Vec<u16> {
    let halves = buffer.as_bytes().as_chunks::<2>().0.iter();
    halves.map(|&half| u16::from_le_bytes(half)).collect()
}

/// How many of `own` are not `wanted`.
fn apart<T: PartialEq>(own: &[T], wanted: &[T]) -> usize {
    assert_eq!(own.len(), wanted.len());
    own.iter().zip(wanted).filter(|(a, b)| a != b).count()
}

// ---- the definitions ---------------------------------------------------------------------------

/// The butterfly over the 32 lanes of a SIMD group.
fn total(mut sums: [f32; 32]) -> f32 {
    for distance in [16, 8, 4, 2, 1] {
        let (left, right) = sums.split_at_mut(distance);
        for (sum, other) in left.iter_mut().zip(right) {
            *sum += *other;
        }
    }
    sums[0]
}

fn normed(row: &[f32], gain: &[f32], bias: &[f32]) -> Vec<f32> {
    let width = row.len() as f32;
    let mut sums = [0f32; 32];
    for (at, value) in row.iter().enumerate() {
        sums[at % 32] += value;
    }
    let mean = total(sums) / width;
    let mut spread = [0f32; 32];
    for (at, value) in row.iter().enumerate() {
        let apart = value - mean;
        spread[at % 32] = apart.mul_add(apart, spread[at % 32]);
    }
    let root = (total(spread) / width + 1e-6).sqrt();
    let values = row.iter().zip(gain).zip(bias);
    values
        .map(|((value, gain), bias)| (value - mean) / root * gain + bias)
        .collect()
}

fn route(scores: &[f32], bias: &[f32]) -> ([usize; ROUTE_PICKS], [f32; ROUTE_PICKS]) {
    let shares = scores
        .iter()
        .map(|&score| 1. / (1. + exponential((-score).clamp(-80., 80.))))
        .collect::<Vec<_>>();
    let mut order = (0..EXPERTS).collect::<Vec<_>>();
    order.sort_by(|&a, &b| (shares[b] + bias[b]).total_cmp(&(shares[a] + bias[a])));
    let order: [usize; ROUTE_PICKS] = std::array::from_fn(|at| order[at]);
    let mass = order.iter().fold(0f32, |sum, &at| sum + shares[at]);
    let scale = tenta_execution_artifact::NEMOCHONK_EXPERT_SCALE;
    let mass = mass.max(f32::from_bits(0x3880_0000));
    (order, order.map(|at| shares[at] * scale / mass))
}

fn four(sums: [f32; 4]) -> f32 {
    (sums[0] + sums[1]) + (sums[2] + sums[3])
}

fn dot(query: &[f32], codes: &[u8]) -> f32 {
    let mut sums = [0f32; 4];
    for (at, (value, &code)) in query.iter().zip(codes).enumerate() {
        sums[at % 4] = value.mul_add(tenta_numerics::nvfp4::e4m3_value(code), sums[at % 4]);
    }
    four(sums)
}

fn index_score(query: &[f32], gate: &[f32], codes: &[u8]) -> f32 {
    let heads = query.chunks(INDEX).zip(gate);
    heads.fold(0., |score, (query, gate)| {
        dot(query, codes)
            .max(0.)
            .mul_add(gate * 0.044_194_173, score)
    })
}

/// The best [`LIMIT`] of `scores` in order, the earlier first among equals.
fn best(scores: &[f32]) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(LIMIT);
    order.sort_unstable();
    order
}

fn share(below: f32) -> f32 {
    if below < -80. { 0. } else { exponential(below) }
}

/// One head over the stored rows of `positions`, 128 of them a turn.
fn attended(query: &[f32], rows: &[&[u8]]) -> Vec<f32> {
    let (mut peak, mut mass) = (f32::NEG_INFINITY, 0f32);
    let mut sums = vec![0f32; SIDE_WIDTH];
    for turn in rows.chunks(128) {
        let scores = turn
            .iter()
            .map(|row| dot(query, &row[..SIDE_WIDTH]) * (1. / 16.))
            .collect::<Vec<_>>();
        let next = scores.iter().fold(peak, |most, &score| most.max(score));
        let shrink = share(peak - next);
        peak = next;
        let shares = scores.iter().map(|&score| share(score - next));
        let shares = shares.collect::<Vec<_>>();
        let lane = |at: usize| shares.get(at).copied().unwrap_or(0.);
        let parts: [f32; 4] =
            std::array::from_fn(|part| total(std::array::from_fn(|at| lane(32 * part + at))));
        mass = mass * shrink + (((parts[0] + parts[1]) + parts[2]) + parts[3]);
        for sum in &mut sums {
            *sum *= shrink;
        }
        for (share, row) in shares.iter().zip(turn) {
            for (sum, &code) in sums.iter_mut().zip(&row[SIDE_WIDTH..]) {
                *sum = share.mul_add(tenta_numerics::nvfp4::e4m3_value(code), *sum);
            }
        }
    }
    sums.iter().map(|sum| sum / mass).collect()
}

/// One head as a decode row has it: the turns' sums from zero against the best score of all, then the turns in order.
fn attended_in_turns(query: &[f32], rows: &[&[u8]]) -> Vec<f32> {
    let scores = rows
        .iter()
        .map(|row| dot(query, &row[..SIDE_WIDTH]) * (1. / 16.))
        .collect::<Vec<_>>();
    let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let (mut mass, mut sums) = (0f32, vec![0f32; SIDE_WIDTH]);
    for (scores, turn) in scores.chunks(128).zip(rows.chunks(128)) {
        let shares = scores.iter().map(|&score| share(score - peak));
        let shares = shares.collect::<Vec<_>>();
        let lane = |at: usize| shares.get(at).copied().unwrap_or(0.);
        mass += (0..4)
            .map(|part| total(std::array::from_fn(|at| lane(32 * part + at))))
            .reduce(|sum, part| sum + part)
            .unwrap_or(0.);
        let mut own = vec![0f32; SIDE_WIDTH];
        for (share, row) in shares.iter().zip(turn) {
            for (sum, &code) in own.iter_mut().zip(&row[SIDE_WIDTH..]) {
                *sum = share.mul_add(tenta_numerics::nvfp4::e4m3_value(code), *sum);
            }
        }
        for (sum, own) in sums.iter_mut().zip(own) {
            *sum += own;
        }
    }
    sums.iter().map(|sum| sum / mass).collect()
}

// ---- the kernels -------------------------------------------------------------------------------

#[test]
#[ignore = "opens the Apple GPU"]
fn an_activation_is_the_definitions_in_every_tile_and_beside_any_rows() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    // the compile holds the sums of both tile heights to the definition
    let units = NanoUnits::compile(device).expect("the units");
    let mut draw = Draw::new();
    let (width, tall, rows) = (LATENT_CHANNELS, 128, 90);
    let inputs = draw.halves(128 * width);
    let x = held(device, &half_bytes(&inputs)).expect("the rows");
    let part = NanoPlace {
        at: 0,
        code: ROWS_CODE,
        width,
        rows: tall,
        stride: width / 32 * 34,
    };
    let stored = draw.blocks(part);
    let matrix = held(device, &stored).expect("a matrix");
    let wanted = inputs
        .chunks(width)
        .take(rows)
        .flat_map(|row| {
            stored
                .chunks(part.stride)
                .map(|codes| answer(part.code, codes, row))
        })
        .map(|sum| tenta_quant::f32_to_fp16(clipped(sum)))
        .collect::<Vec<_>>();
    assert!(wanted.iter().filter(|&&half| half != 0).count() > wanted.len() / 4);
    for cuts in [vec![0, rows], vec![0, 1, 40, rows]] {
        let mut y = empty(device, rows * tall * 2);
        for cut in cuts.windows(2) {
            for (first, count, wide) in tiles_of(cut[1] - cut[0]) {
                // a tile reads its whole height, so a cut's rows are its own buffer's first
                let own = held(device, &half_bytes(&inputs[cut[0] * width..])).expect("rows");
                let mut out = empty(device, (cut[1] - cut[0]) * tall * 2);
                let tile = (first, count, wide);
                run(
                    device,
                    units.rows(
                        part,
                        &matrix,
                        (&own, &mut out),
                        tile,
                        UnitAnswer::Activations,
                    ),
                );
                let (from, bytes) = ((cut[0] + first) * tall * 2, count * tall * 2);
                y.as_bytes_mut()[from..from + bytes]
                    .copy_from_slice(&out.as_bytes()[first * tall * 2..][..bytes]);
            }
        }
        assert_eq!(apart(&halves_of(&y), &wanted), 0, "{cuts:?}");
    }

    // the experts' lie in the order the down projection reads
    let experts = NanoPlace {
        code: JOBS_CODE,
        rows: EXPERTS * tall,
        stride: width / 32 * 17,
        ..part
    };
    let stored = draw.blocks(experts);
    let matrix = held(device, &stored).expect("the experts");
    let jobs = [(7u32, 0u32, 32u32), (300, 32, 5)];
    let mut list = vec![0; 2 * LISTED * 3];
    let words = |jobs: &[(u32, u32, u32)]| {
        let words = jobs
            .iter()
            .flat_map(|&(expert, first, count)| [expert, first, count]);
        words.collect::<Vec<_>>()
    };
    list.splice(..6, words(&jobs));
    let narrow = [(7, 0, 16), (7, 16, 16), (300, 32, 5)];
    list.splice(LISTED * 3..LISTED * 3 + 9, words(&narrow));
    let tiles = held(device, &super::words(list)).expect("the tiles");
    let grids = held(device, &super::words([2, 2, 1, 2, 3, 1])).expect("the grids");
    let mut wanted = vec![0u16; 37 * tall];
    for (expert, first, count) in jobs {
        let own = &stored[expert as usize * tall * experts.stride..][..tall * experts.stride];
        for job in first as usize..(first + count) as usize {
            for (at, codes) in own.chunks(experts.stride).enumerate() {
                let sum = answer(JOBS_CODE, codes, &inputs[job * width..][..width]);
                wanted[job * tall + nibble(at)] = tenta_quant::f32_to_fp16(clipped(sum));
            }
        }
    }
    for (wide, at) in [(true, 0), (false, 12)] {
        let mut y = empty(device, 37 * tall * 2);
        let list = (&tiles, wide);
        run(
            device,
            units.jobs(
                experts,
                &matrix,
                (&x, &mut y),
                list,
                (&grids, at),
                37,
                UnitAnswer::Activations,
            ),
        );
        assert_eq!(apart(&halves_of(&y), &wanted), 0, "wide {wide}");
    }
}

#[test]
#[ignore = "opens the Apple GPU"]
fn the_experts_are_chosen_laid_and_merged_as_defined() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    let rows = 70;
    // equal scores among them, whose lower expert goes first
    let mut scores = draw.halves(rows * EXPERTS);
    for row in scores.chunks_mut(EXPERTS) {
        (row[17], row[400]) = (9., 9.);
    }
    let bias = draw
        .halves(EXPERTS)
        .iter()
        .map(|v| v / 64.)
        .collect::<Vec<_>>();
    let bias = {
        let mut bias = bias;
        (bias[17], bias[400]) = (0.5, 0.5);
        bias
    };
    let wanted = scores
        .chunks(EXPERTS)
        .map(|row| route(row, &bias))
        .collect::<Vec<_>>();
    let latent = draw.halves(rows * LATENT_CHANNELS);
    let reduced = draw.halves(rows * ROUTE_PICKS * LATENT_CHANNELS);
    let gain = draw.halves(LATENT_CHANNELS);
    let gains = floats_of(device, &gain);
    let jobs = rows * ROUTE_PICKS;
    // all of them, and one alone
    for (first, count) in [(0, rows), (41, 1)] {
        let own = floats_of(device, &scores[first * EXPERTS..][..count * EXPERTS]);
        let latents = &latent[first * LATENT_CHANNELS..][..count * LATENT_CHANNELS];
        let mut order = empty(device, jobs * 4);
        let mut weights = empty(device, jobs * 4);
        let mut counts = empty(device, EXPERTS * 4);
        let mut status = held(device, &CLEAN).expect("a word");
        let out = [&mut order, &mut weights, &mut counts, &mut status];
        run(
            device,
            turns.route(count, &own, out, &bias, 3, RowKind::Prompt),
        );
        clean(&status);
        let picks = &wanted[first..first + count];
        let orders = picks.iter().flat_map(|route| route.0).map(|at| at as u32);
        assert!(
            words_of(&order)
                .into_iter()
                .take(count * ROUTE_PICKS)
                .eq(orders)
        );
        let shares = picks.iter().flat_map(|route| route.1).map(f32::to_bits);
        let shares = shares.collect::<Vec<_>>();
        assert_eq!(words_of(&weights)[..shares.len()], shares);
        // the exact products' list names the same experts, a job a tile
        let mut list = empty(device, jobs * TILE_WORDS * 4);
        let mut alike = empty(device, jobs * 4);
        let mut idle = empty(device, EXPERTS * 4);
        let out = [&mut list, &mut alike, &mut idle, &mut status];
        run(
            device,
            turns.route(count, &own, out, &bias, 3, RowKind::Decode),
        );
        clean(&status);
        assert_eq!(words_of(&alike)[..shares.len()], shares);
        assert!(words_of(&idle).iter().all(|&jobs| jobs == 0));
        let experts = picks.iter().flat_map(|route| route.0).enumerate();
        for ((slot, expert), tile) in experts.zip(words_of(&list).chunks(TILE_WORDS)) {
            assert_eq!(tile[..2], [expert as u32, 1]);
            assert!(tile[2..].iter().all(|&own| own == slot as u32));
        }

        let mut starts = empty(device, EXPERTS * 4);
        let mut tiles = empty(device, 2 * LISTED * 12);
        let mut grids = empty(device, 48);
        run(
            device,
            turns.start(&counts, [&mut starts, &mut tiles, &mut grids]),
        );
        let counted = words_of(&counts);
        let mut inputs = empty(device, jobs * LATENT_CHANNELS * 2);
        let mut places = empty(device, jobs * 4);
        let laid = floats_of(device, latents);
        let out = [&mut counts, &mut inputs, &mut places, &mut status];
        run(device, turns.lay(count, [&order, &starts, &laid], out, 3));
        clean(&status);
        assert!(words_of(&counts).iter().all(|&left| left == 0));
        // every job has a place of its own among its expert's, and its input lies there
        let (starts, places_of, halves) =
            (words_of(&starts), words_of(&places), halves_of(&inputs));
        let mut taken = vec![false; count * ROUTE_PICKS];
        for (job, &place) in places_of[..count * ROUTE_PICKS].iter().enumerate() {
            let expert = picks[job / ROUTE_PICKS].0[job % ROUTE_PICKS];
            assert!((starts[expert]..starts[expert] + counted[expert]).contains(&place));
            assert!(!std::mem::replace(&mut taken[place as usize], true));
            let row = &latents[job / ROUTE_PICKS * LATENT_CHANNELS..][..LATENT_CHANNELS];
            let laid = &halves[place as usize * LATENT_CHANNELS..][..LATENT_CHANNELS];
            let same = |(at, &value)| laid[nibble(at)] == tenta_quant::f32_to_fp16(value);
            assert!(row.iter().enumerate().all(same), "job {job}");
        }
        // the tiles name every job once, under its expert
        let (grids, list) = (words_of(&grids), words_of(&tiles));
        let across = [WIDE / 64, LATENT_CHANNELS / 64].map(|groups| groups as u32);
        let mut answered = vec![0; count * ROUTE_PICKS];
        for (at, tall) in [(0, 32), (1, 16)] {
            let [up, down] = [GRIDS[0][at] / 4, GRIDS[1][at] / 4];
            assert_eq!((grids[up], grids[down]), (across[0], across[1]));
            assert_eq!((grids[up + 1], grids[up + 2]), (grids[down + 1], 1));
            let from = at * LISTED * 3;
            for tile in list[from..from + grids[up + 1] as usize * 3].chunks(3) {
                let (expert, first, size) = (tile[0] as usize, tile[1], tile[2]);
                assert!((1..=tall).contains(&size));
                assert!(first >= starts[expert]);
                assert!(first + size <= starts[expert] + counted[expert]);
                (first..first + size).for_each(|job| answered[job as usize] += 1);
            }
        }
        assert!(answered.iter().all(|&times| times == 1));

        // the answers lie where the jobs were laid
        let mut stored = vec![0f32; jobs * LATENT_CHANNELS];
        let answers = &reduced[first * ROUTE_PICKS * LATENT_CHANNELS..];
        for (job, &place) in places_of[..count * ROUTE_PICKS].iter().enumerate() {
            stored[place as usize * LATENT_CHANNELS..][..LATENT_CHANNELS]
                .copy_from_slice(&answers[job * LATENT_CHANNELS..][..LATENT_CHANNELS]);
        }
        let stored = floats_of(device, &stored);
        let mut merged = empty(device, count * LATENT_CHANNELS * 2);
        let view = crate::device::MetalView::new(&gains, 0, LATENT_CHANNELS * 4).expect("a view");
        let from = [&stored, &places, &weights];
        run(
            device,
            turns.merge(count, from, view, [&mut merged, &mut status], 3),
        );
        clean(&status);
        let wanted = picks.iter().enumerate().flat_map(|(row, (_, weights))| {
            let answers = &answers[row * ROUTE_PICKS * LATENT_CHANNELS..];
            let sums = (0..LATENT_CHANNELS).map(|at| {
                let picks = weights.iter().enumerate();
                picks.fold(0f32, |sum, (pick, weight)| {
                    sum + answers[pick * LATENT_CHANNELS + at] * weight
                })
            });
            let sums = sums.collect::<Vec<_>>();
            let energy = sums.iter().fold(0f32, |energy, sum| energy + sum * sum);
            let scale = 1. / (energy / 768. + 1e-5).sqrt();
            let values = sums.into_iter().zip(&gain);
            values
                .map(|(sum, gain)| tenta_quant::f32_to_fp16(sum * scale * gain))
                .collect::<Vec<_>>()
        });
        assert_eq!(apart(&halves_of(&merged), &wanted.collect::<Vec<_>>()), 0);
    }
}

/// Codes of finite values.
fn codes(draw: &mut Draw, count: usize) -> Vec<u8> {
    let code = |_| match draw.next() as u8 {
        none if none & 127 == 127 => none ^ 1,
        code => code,
    };
    (0..count).map(code).collect()
}

#[test]
#[ignore = "opens the Apple GPU"]
fn a_sparse_row_stores_picks_and_attends_as_defined() {
    const BLOCK: usize = 5;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    // over a turn of positions, before and behind the limit, and past a wave of extents
    for (base, rows) in [(120, 20), (LIMIT, 5), (LIMIT * (WAVE + 1) + 300, 5)] {
        let span = PassSpan { base, rows };
        let held_extents = span.end().div_ceil(LIMIT);
        let (home, position) = (base / LIMIT, base % LIMIT);
        // small keys, so many positions weigh in every share
        let small = |draw: &mut Draw, count| {
            let values = draw.halves(count).into_iter();
            values.map(|value| value / 32.).collect::<Vec<_>>()
        };
        let mut before = codes(&mut draw, held_extents * EXTENT_BYTES);
        for code in &mut before {
            *code &= 0xbf;
        }
        let mut extents = before
            .chunks(EXTENT_BYTES)
            .map(|bytes| held(device, bytes).expect("an extent"))
            .collect::<Vec<_>>();
        let [keys, values] = [(); 2].map(|()| small(&mut draw, rows * SIDE_WIDTH));
        let raw = draw.halves(rows * INDEX);
        let norm = [(); 2].map(|()| small(&mut draw, INDEX));
        let wide = norm.each_ref().map(|side| {
            let values = side.iter().map(|&value| f64::from(value));
            values.collect::<Vec<_>>()
        });
        let mut status = held(device, &CLEAN).expect("a word");
        let sides = [&keys, &values, &raw].map(|side| floats_of(device, side));
        run(
            device,
            turns.cache(
                span,
                sides.each_ref(),
                (&mut extents[home], BLOCK),
                &wide,
                &mut status,
                9,
            ),
        );
        clean(&status);
        // what is stored is the definition's, and nothing else moved
        let mut wanted = before;
        for row in 0..rows {
            let mut own = [0f32; 640];
            own[..SIDE_WIDTH].copy_from_slice(&keys[row * SIDE_WIDTH..][..SIDE_WIDTH]);
            own[SIDE_WIDTH..512].copy_from_slice(&values[row * SIDE_WIDTH..][..SIDE_WIDTH]);
            let index = normed(&raw[row * INDEX..][..INDEX], &norm[0], &norm[1]);
            own[512..].copy_from_slice(&index);
            let stored = tenta_numerics::nano_cache::target_row(&own).expect("finite rows");
            let home = home * EXTENT_BYTES;
            wanted[home + plane_at(BLOCK) + (position + row) * 512..][..512]
                .copy_from_slice(&stored[..512]);
            wanted[home + index_at(BLOCK) + (position + row) * INDEX..][..INDEX]
                .copy_from_slice(&stored[512..]);
        }
        for (at, extent) in extents.iter().enumerate() {
            let wanted = &wanted[at * EXTENT_BYTES..][..EXTENT_BYTES];
            assert_eq!(
                apart(extent.as_bytes(), wanted),
                0,
                "extent {at} from {base}"
            );
        }
        let stored = |position: usize| {
            let from = position / LIMIT * EXTENT_BYTES + plane_at(BLOCK) + position % LIMIT * 512;
            &wanted[from..from + 512]
        };
        let index = |position: usize| {
            let from = position / LIMIT * EXTENT_BYTES + index_at(BLOCK) + position % LIMIT * INDEX;
            &wanted[from..from + INDEX]
        };

        let asked = draw.halves(rows * INDEX_SIDES * INDEX);
        let gate = draw.halves(rows * INDEX_SIDES);
        let query = small(&mut draw, rows * SIDES * SIDE_WIDTH);
        let listed = base >= LIMIT;
        let positions = (0..rows).map(|row| {
            let seen = base + row + 1;
            if !listed {
                return (0..seen).collect();
            }
            let query = &asked[row * INDEX_SIDES * INDEX..][..INDEX_SIDES * INDEX];
            let gate = &gate[row * INDEX_SIDES..][..INDEX_SIDES];
            let scores = (0..seen).map(|at| index_score(query, gate, index(at)));
            best(&scores.collect::<Vec<_>>())
        });
        let positions = positions.collect::<Vec<Vec<usize>>>();
        let answers = |one: fn(&[f32], &[&[u8]]) -> Vec<f32>| {
            let rows = positions.iter().enumerate().flat_map(|(row, positions)| {
                let rows = positions.iter().map(|&at| stored(at)).collect::<Vec<_>>();
                let heads =
                    query[row * SIDES * SIDE_WIDTH..][..SIDES * SIDE_WIDTH].chunks(SIDE_WIDTH);
                heads.flat_map(|head| one(head, &rows)).collect::<Vec<_>>()
            });
            rows.collect::<Vec<_>>()
        };
        let (answers, in_turns) = (answers(attended), answers(attended_in_turns));

        for (first, count) in [(0, rows), (rows - 1, 1), (0, 1)] {
            let own = PassSpan {
                base: base + first,
                rows: count,
            };
            let cut = |values: &[f32], width: usize| {
                floats_of(device, &values[first * width..][..count * width])
            };
            let asked = cut(&asked, INDEX_SIDES * INDEX);
            let gate = cut(&gate, INDEX_SIDES);
            let mut scores = empty(device, count * (1 + WAVE) * LIMIT * 4);
            let mut picked = empty(device, count * LIMIT * 4);
            for wave in own.waves().filter(|_| listed) {
                for (place, at) in wave.clone().enumerate() {
                    let from = (&extents[at], BLOCK);
                    run(
                        device,
                        turns.score(own, from, [&asked, &gate], &mut scores, at, place),
                    );
                }
                run(
                    device,
                    turns.pick(own, &wave, [&mut scores, &mut picked, &mut status], 9),
                );
            }
            clean(&status);
            if listed {
                let own = words_of(&picked);
                for (own, wanted) in own.chunks(LIMIT).zip(&positions[first..]) {
                    let wanted = wanted.iter().map(|&at| at as u32).collect::<Vec<_>>();
                    assert_eq!(apart(own, &wanted), 0, "the picks from {base}");
                }
            }
            let query = cut(&query, SIDES * SIDE_WIDTH);
            let mut out = empty(device, count * SIDES * SIDE_WIDTH * 2);
            let places = extents.iter_mut().collect();
            let to = [&mut out, &mut status];
            let sides = [&query, &picked];
            run(
                device,
                turns.attend(own, sides, (places, BLOCK), listed, to, 9),
            );
            clean(&status);
            let wanted = &answers[first * SIDES * SIDE_WIDTH..][..count * SIDES * SIDE_WIDTH];
            let halves = wanted.iter().map(|&value| tenta_quant::f32_to_fp16(value));
            let halves = halves.collect::<Vec<_>>();
            assert_eq!(
                apart(&halves_of(&out), &halves),
                0,
                "{count} rows from {base}"
            );
            let mut out = empty(device, count * SIDES * SIDE_WIDTH * 4);
            let turned = own.end().min(LIMIT).div_ceil(128) * SIDES * 4;
            let mut scores = empty(device, count * turned * 129);
            let mut sums = empty(device, count * turned * (SIDE_WIDTH + 1));
            let places = (extents.iter_mut().collect(), BLOCK);
            run(device, turns.weigh(own, sides, places, listed, &mut scores));
            let places = (extents.iter_mut().collect(), BLOCK);
            let sides = [&scores, &picked];
            run(device, turns.gather(own, sides, places, listed, &mut sums));
            run(device, turns.join(own, &sums, [&mut out, &mut status], 9));
            clean(&status);
            let wanted = &in_turns[first * SIDES * SIDE_WIDTH..][..count * SIDES * SIDE_WIDTH];
            assert_eq!(
                apart(&words_of(&out), &bits(wanted)),
                0,
                "{count} decode rows from {base}"
            );
        }
    }
}

#[test]
#[ignore = "opens the Apple GPU"]
fn an_index_query_is_normalized_as_defined() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    let rows = 3;
    let input = draw.halves(rows * MODEL_WIDTH);
    let norms = draw.halves(4 * MODEL_WIDTH);
    let (x, held_norms) = (floats_of(device, &input), floats_of(device, &norms));
    let mut out = empty(device, rows * MODEL_WIDTH * 4);
    run(device, turns.norm(rows, &x, (&held_norms, 1), &mut out));
    let (gain, bias) = norms[2 * MODEL_WIDTH..].split_at(MODEL_WIDTH);
    let wanted = input
        .chunks(MODEL_WIDTH)
        .flat_map(|row| normed(row, gain, bias));
    let wanted = wanted.collect::<Vec<_>>();
    assert_eq!(apart(&bits(&floats(out.as_bytes())), &bits(&wanted)), 0);
}
