// =============================================================================
// File: nano/turns_device_tests.rs
// Description: The kernels a NemoChonk Nano pass runs in place of the host's turns, and the matrix units' activations, held
//              on the device to their host definitions bit for bit, and every row alone to the same row beside others.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::turns_device_tests -- --ignored
// =============================================================================

use crate::device::{MetalBuffer, MetalDevice, MetalDispatch, MetalView, MetalViewMut};
use crate::device_tests::open;
use crate::error::MetalError;
use crate::nano_price::{
    BANDED, BYTE_ROWS, BYTE_SIZES, COLUMNS, DECODED, EXPERTS, EXTENT_BYTES, HEAD_BLOCK, INDEX,
    INDEX_SIDES, LATENT_CHANNELS, LIMIT, LISTED, MODEL_WIDTH, ROUTE_PICKS, SHARED_JOBS, SIDE_WIDTH,
    SIDES, STEP_ROWS, STREAMS, TILE_JOBS, TILE_WORDS, TILED, WAVE, WIDE, index_at, plane_at,
    unit_types,
};

use super::coded::{CodedAnswer, CodedForm, CodedRows, NanoCoded};
use super::floats;
use super::plan::{NanoPlace, StreamsWrite};
use super::products::{Inputs, NanoTiles, Run, chained, pack};
use super::rows::NanoRows;
use super::turns::picked::{self, attended, share, total};
use super::turns::{
    Advanced, DECODE_ROOM, NanoTurns, PLACES, PassSpan, PickStep, ResidualReading, RowKind, Stated,
    TURNED, coder_grid, listed, shared_grid, tallest,
};
use super::units::{
    Draw, NanoUnits, UnitAnswer, UnitMatrix, UnitWeights, across, byte_answers, clipped,
    exponential, half_bytes, held, nibble, stride, tiles_of,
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

/// The quantizer alone, and how it lays `rows` rows of `width` for the matrix units and for the vector units.
pub(super) fn coder(
    device: &MetalDevice,
    width: usize,
    rows: usize,
) -> (NanoCoded, [CodedRows; 2]) {
    let part = NanoPlace {
        at: 0,
        code: 8,
        width,
        rows: 4096,
        stride: stride(8, width),
    };
    let form = CodedForm::of_rows(part, 4);
    let books = NanoTiles::compile(device, &[(part, false)]).expect("the books");
    let parts = [(part, false, form, CodedAnswer::Sums)];
    let own = NanoCoded::compile_forms(device, parts, &books).expect("the quantizer");
    let lays = [CodedRows::halves(part, rows), CodedRows::whole(width, rows)];
    (own, lays)
}

/// `slot` with the codes of `rows` of its `f32` rows from the byte `from` on, laid by the quantizer from the byte `to` on.
pub(super) fn coded_slot(
    device: &MetalDevice,
    (coder, coded): (&NanoCoded, CodedRows),
    slot: &MetalBuffer,
    (from, to): (usize, usize),
    rows: usize,
) -> Vec<u8> {
    let mut own = slot.as_bytes().to_vec();
    own[to..].fill(0);
    let mut own = held(device, &own).expect("a slot");
    let job = coder.codes(&mut own, (from, to), (rows, coded));
    run(device, job);
    own.as_bytes().to_vec()
}

/// A word for each of `rows` rows, with nothing reported.
fn silent(device: &MetalDevice, rows: usize) -> MetalBuffer {
    held(device, &CLEAN.repeat(rows)).expect("the words")
}

fn clean(status: &MetalBuffer) {
    let reported = words_of(status)
        .into_iter()
        .filter(|&word| word != u32::MAX);
    assert_eq!(reported.count(), 0, "a site is reported");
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

fn halves(values: &[f32]) -> Vec<u16> {
    let halves = values.iter().map(|&value| tenta_quant::f32_to_fp16(value));
    halves.collect()
}

/// How many of `own` are not `wanted`.
fn apart<T: PartialEq>(own: &[T], wanted: &[T]) -> usize {
    assert_eq!(own.len(), wanted.len());
    own.iter().zip(wanted).filter(|(a, b)| a != b).count()
}

// ---- the definitions ---------------------------------------------------------------------------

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

/// The energy of a row whose threads hold four channels each: a thread's squares, `4 * threads` channels apart, then its
/// four, the SIMD group's threads and the groups.
fn energy(row: &[f32], threads: usize) -> f32 {
    let mut lanes = vec![[0f32; 4]; threads];
    for (at, value) in row.iter().enumerate() {
        let own = &mut lanes[at / 4 % threads][at % 4];
        *own = value.mul_add(*value, *own);
    }
    let lanes = lanes.into_iter().map(four).collect::<Vec<_>>();
    let groups = lanes.as_chunks::<32>().0.iter().map(|group| total(*group));
    groups.reduce(|sum, group| sum + group).unwrap_or(0.)
}

/// A row of three streams advanced by `update`.
fn written(streams: &[f32], update: &[f32], residual: &StreamsWrite) -> Vec<f32> {
    let at = |stream: usize, channel: usize| streams[stream * MODEL_WIDTH + channel];
    let value = |own: usize, channel: usize| {
        let mix = &residual.mix[STREAMS * own..];
        let mixed = mix[0] * at(0, channel) + mix[1] * at(1, channel) + mix[2] * at(2, channel);
        mixed + residual.gain[own] * update[channel]
    };
    (0..STREAMS)
        .flat_map(|own| (0..MODEL_WIDTH).map(move |channel| (own, channel)))
        .map(|(own, channel)| value(own, channel))
        .collect()
}

/// The row an operation reads from three streams.
fn reading(streams: &[f32], mix: [f32; STREAMS], gain: &[f32]) -> Vec<f32> {
    let at = |stream: usize, channel: usize| streams[stream * MODEL_WIDTH + channel];
    let mixed = (0..MODEL_WIDTH)
        .map(|own| mix[0] * at(0, own) + mix[1] * at(1, own) + mix[2] * at(2, own))
        .collect::<Vec<_>>();
    let scale = 1. / (energy(&mixed, 128) / 3072. + 1e-5).sqrt();
    let values = mixed.iter().zip(gain);
    values.map(|(value, gain)| value * scale * gain).collect()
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

fn index_score(query: &[f32], gate: &[f32], codes: &[u8], kind: RowKind) -> f32 {
    if kind == RowKind::Prompt {
        return picked::index_score(query, gate, codes);
    }
    let heads = query.chunks(INDEX).zip(gate);
    heads.fold(0., |score, (query, gate)| {
        let own = dot(query, codes);
        own.max(0.).mul_add(gate * 0.044_194_173, score)
    })
}

/// The best [`LIMIT`] of `scores` in order, the earlier first among equals.
pub(super) fn best(scores: &[f32]) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order.truncate(LIMIT);
    order.sort_unstable();
    order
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

/// A matrix of `rows` rows of [`LATENT_CHANNELS`] in GGUF type `code`.
fn matrix_of(code: u32, rows: usize) -> NanoPlace {
    let own = unit_types().find(|own| own.0 == code);
    NanoPlace {
        at: 0,
        code,
        width: LATENT_CHANNELS,
        rows,
        stride: LATENT_CHANNELS / 256 * own.expect("a type").1,
    }
}

/// The whole of both buffers of a product.
fn sides<'a>(x: &'a MetalBuffer, y: &'a mut MetalBuffer) -> (MetalView<'a>, MetalViewMut<'a>) {
    let bytes = y.byte_len();
    (
        MetalView::new(x, 0, x.byte_len()).expect("a view"),
        MetalViewMut::new(y, 0, bytes).expect("a view"),
    )
}

/// Every stored type's weights are the reference decoder's, and an answer is the chain over them, for one row, for several,
/// and for an expert's job alone and in a tile.
#[test]
#[ignore = "opens the Apple GPU"]
fn an_exact_product_is_the_chain_over_every_types_weights() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let registry = tenta_quant::NumericRegistry::with_standard_formats().expect("the formats");
    let mut draw = Draw::new();
    let (width, rows) = (LATENT_CHANNELS, 16);
    // expert 5 has one job, 300 three and 511 the others
    let orders = [0, 1, 2].map(|row| {
        std::array::from_fn(|place| match (row, place) {
            (0, 0) => 5,
            (_, 1) => 300,
            _ => 511 - 10 * usize::from(place > 1) * place,
        })
    });
    let (list, runs) = pack(&orders).expect("experts of the model");
    let list = held(device, &super::words(list)).expect("the list");
    let slots = orders.len() * ROUTE_PICKS;
    // values that round, so another order shows
    let inputs = draw.halves(rows * width);
    let inputs = inputs.iter().map(|x| x * 1.1).collect::<Vec<_>>();
    let x = floats_of(device, &inputs);
    let laid = [BANDED, COLUMNS, TILED].map(|code| (code, 64));
    for (code, tall) in DECODED.map(|own| (own.0, 16)).into_iter().chain(laid) {
        let experts = matrix_of(code, EXPERTS * tall);
        let few = NanoPlace {
            rows: tall,
            ..experts
        };
        let tiles = NanoTiles::compile(device, &[(few, false), (experts, true)]).expect("kernels");
        let stored = draw.weights(experts);
        let matrix = held(device, &stored).expect("the experts");
        let answers = |expert: usize, row: usize| {
            let own = &stored[expert * tall * experts.stride..][..tall * experts.stride];
            let own = crate::nano_order::rows_of(code, width, own);
            let code = crate::nano_order::stored_as(code);
            let mut weights = vec![0f32; tall * width];
            tenta_reference::nemochonk::decode_weight_row(&registry, code, &own, &mut weights)
                .expect("a type");
            let x = &inputs[row * width..][..width];
            let chains = weights.chunks(width).map(|own| chained(own, x));
            chains.collect::<Vec<_>>()
        };
        for count in [1, 2, 3, 4, 5, rows] {
            let mut y = empty(device, count * tall * 4);
            let from = Inputs::Rows(count);
            run(
                device,
                tiles.product(few, &matrix, sides(&x, &mut y), from, false),
            );
            let wanted = (0..count).flat_map(|row| answers(0, row));
            let wanted = bits(&wanted.collect::<Vec<_>>());
            assert_eq!(
                apart(&words_of(&y), &wanted),
                0,
                "type {code}, {count} rows"
            );
        }
        let mut y = empty(device, slots * tall * 4);
        for &own in &runs {
            let from = Inputs::Jobs {
                list: &list,
                run: own,
                picks: ROUTE_PICKS,
                slots,
                grid: None,
            };
            run(
                device,
                tiles.product(experts, &matrix, sides(&x, &mut y), from, false),
            );
        }
        let named = orders.iter().enumerate();
        let wanted = named.flat_map(|(row, own)| own.iter().map(move |&expert| (expert, row)));
        let wanted = wanted.flat_map(|(expert, row)| answers(expert, row));
        let wanted = bits(&wanted.collect::<Vec<_>>());
        assert_eq!(
            apart(&words_of(&y), &wanted),
            0,
            "type {code}, an expert's jobs"
        );
    }
}

/// **A row that holds no number has none behind the experts' activation either**, in every form that computes it in `f32`:
/// rows behind one another, one, a few and a band, and the jobs of an expert, alone and sharing a tile. The rows beside it
/// keep their bits.
///
/// **Mutation caught:** `max(0, sum)` in place of [`nano_positive_square`]'s comparison (Metal's `max` answers the number, so
/// the row reads zeros and its pass ends in a token).
///
/// [`nano_positive_square`]: ../nano_tiles.metal
#[test]
#[ignore = "opens the Apple GPU"]
fn a_row_without_a_number_has_none_behind_the_exact_activation() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let mut draw = Draw::new();
    let (width, rows) = (LATENT_CHANNELS, 16);
    // every row names expert 300, sixteen jobs of one tile, and nine experts of its own
    let picked: [[usize; ROUTE_PICKS]; 16] = std::array::from_fn(|row| {
        std::array::from_fn(|place| if place == 1 { 300 } else { 10 * row + place })
    });
    // and three of them alone share a smaller one
    let picked = [&picked[..], &picked[..3], &picked[..1]];
    let listed = picked.map(|own| {
        let (list, runs) = pack(own).expect("experts of the model");
        let list = held(device, &super::words(list)).expect("the list");
        (list, runs, own.len() * ROUTE_PICKS)
    });
    let numbers = draw.halves(rows * width);
    let laid = [BANDED, COLUMNS, TILED].map(|code| (code, 64));
    for (code, tall) in DECODED.map(|own| (own.0, 16)).into_iter().chain(laid) {
        let experts = matrix_of(code, EXPERTS * tall);
        let few = NanoPlace {
            rows: tall,
            ..experts
        };
        let tiles = NanoTiles::compile(device, &[(few, false), (experts, true)]).expect("kernels");
        let matrix = held(device, &draw.weights(experts)).expect("the experts");
        // the answers of the rows of `x`, and those of every list's jobs
        let answers = |x: &[f32], count: usize| {
            let x = floats_of(device, x);
            let mut y = empty(device, count * tall * 4);
            let from = Inputs::Rows(count);
            run(
                device,
                tiles.product(few, &matrix, sides(&x, &mut y), from, true),
            );
            let jobs = listed.iter().map(|(list, runs, slots)| {
                let mut y = empty(device, slots * tall * 4);
                for &own in runs {
                    let from = Inputs::Jobs {
                        list,
                        run: own,
                        picks: ROUTE_PICKS,
                        slots: *slots,
                        grid: None,
                    };
                    run(
                        device,
                        tiles.product(experts, &matrix, sides(&x, &mut y), from, true),
                    );
                }
                (words_of(&y), ROUTE_PICKS * tall)
            });
            std::iter::once((words_of(&y), tall))
                .chain(jobs)
                .collect::<Vec<_>>()
        };
        for (count, row) in [(1, 0), (5, 1), (rows, 2)] {
            let mut holed = numbers.clone();
            holed[row * width + 77] = f32::NAN;
            let (whole, holed) = (answers(&numbers, count), answers(&holed, count));
            for ((whole, each), (holed, _)) in whole.iter().zip(&holed) {
                for (at, (own, beside)) in holed.iter().zip(whole).enumerate() {
                    let (own, beside) = (f32::from_bits(*own), f32::from_bits(*beside));
                    assert!(beside.is_finite(), "type {code}, {count} rows");
                    if at / each == row {
                        assert!(
                            own.is_nan(),
                            "type {code}, {count} rows, answer {at}: {own}"
                        );
                    } else {
                        assert_eq!(own.to_bits(), beside.to_bits(), "type {code}, answer {at}");
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "opens the Apple GPU"]
fn an_activation_is_the_definitions_in_every_tile_and_beside_any_rows() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let books = NanoTiles::compile(device, &[]).expect("the books");
    let mut draw = Draw::new();
    let (width, tall, rows) = (LATENT_CHANNELS, 128, 90);
    let inputs = draw.halves(128 * width);
    let x = held(device, &half_bytes(&inputs)).expect("the rows");
    // the compile holds the sums of every form in each of its tile heights to the definition: a router's, the blocks', the
    // rates', the index's and the experts'
    let packed = [8, 12, 13, 14, 16, 17, 18, 19, 21, 22, 23];
    let dense = packed.into_iter().chain([0, 1, 30]);
    let forms = dense
        .map(|code| (matrix_of(code, tall), false))
        .chain(
            [
                (8, 72),
                (1, 72),
                (1, 24),
                (30, 72),
                (30, 24),
                (30, 4),
                (0, 4),
            ]
            .map(|(code, rows)| (matrix_of(code, rows), false)),
        )
        .chain(
            packed
                .into_iter()
                .chain([BANDED, COLUMNS])
                .map(|code| (matrix_of(code, EXPERTS * tall), true)),
        );
    let bytes = [matrix_of(TILED, tall)];
    let forms = forms.chain([(bytes[0], false)]);
    let units =
        NanoUnits::compile(device, forms, &UnitAnswer::TEXT, &books, &bytes).expect("the units");
    // a picture's answers of every type a vision tower may store: its rows in two parts, a pair on one thread
    let pictured = packed.into_iter().chain([0, 1, 30]);
    let pictured = pictured.map(|code| (matrix_of(code, tall), false));
    NanoUnits::compile(device, pictured, &UnitAnswer::PICTURE, &books, &[])
        .expect("a picture's units");
    // too few rows for a tile that decodes, and a type no unit reads where it is asked
    for part in [
        (matrix_of(14, 24), false),
        (matrix_of(39, EXPERTS * tall), true),
        (matrix_of(BANDED, tall), false),
        (matrix_of(30, EXPERTS * tall), true),
    ] {
        assert!(NanoUnits::compile(device, [part], &UnitAnswer::TEXT, &books, &[]).is_err());
    }
    let activation = |sum: &f32| tenta_quant::f32_to_fp16(clipped(*sum));
    for code in [8, 14, TILED] {
        let part = matrix_of(code, tall);
        let stored = draw.weights(part);
        let matrix = held(device, &stored).expect("a matrix");
        let from = UnitMatrix {
            part,
            arena: &matrix,
            book: None,
        };
        let weights = UnitWeights::of(code).expect("a type");
        let sums = weights.answers(&stored, &inputs[..rows * width], width);
        let wanted = sums.iter().map(activation).collect::<Vec<_>>();
        assert!(wanted.iter().filter(|&&half| half != 0).count() > wanted.len() / 4);
        for cuts in [vec![0, rows], vec![0, 1, 40, rows]] {
            let mut y = empty(device, rows * tall * 2);
            for cut in cuts.windows(2) {
                for (first, count, wide) in tiles_of(cut[1] - cut[0]) {
                    // a tile reads its whole height, so a cut's rows are its own buffer's first
                    let own = held(device, &half_bytes(&inputs[cut[0] * width..])).expect("rows");
                    let mut out = empty(device, (cut[1] - cut[0]) * tall * 2);
                    let tile = (first, count, wide);
                    let whole = MetalView::new(&own, 0, own.byte_len()).expect("rows");
                    let sides = (whole, &mut out);
                    run(
                        device,
                        units.rows(from, sides, tile, UnitAnswer::Activations),
                    );
                    let (from, bytes) = ((cut[0] + first) * tall * 2, count * tall * 2);
                    y.as_bytes_mut()[from..from + bytes]
                        .copy_from_slice(&out.as_bytes()[first * tall * 2..][..bytes]);
                }
            }
            assert_eq!(apart(&halves_of(&y), &wanted), 0, "type {code}, {cuts:?}");
        }
    }

    // INT8 rows from any one on, in tiles that stand inside the bands of their codes: their answers and nothing else
    let [part] = bytes;
    let stored = draw.weights(part);
    let matrix = held(device, &stored).expect("a matrix");
    let wanted = bits(&byte_answers(&stored, &inputs[..rows * width], width));
    let lie = [BYTE_ROWS * width * 2, BYTE_ROWS * width * 3];
    for (first, count) in [(0, rows), (5, rows - 5), (17, 48), (rows - 1, 1)] {
        for wide in [true, false] {
            let mut room = empty(device, lie[1] + BYTE_SIZES);
            let own = half_bytes(&inputs[..rows * width]);
            room.as_bytes_mut()[..own.len()].copy_from_slice(&own);
            run(device, units.codes(&mut room, width, (first, count), lie));
            let mut y = empty(device, rows * tall * 4);
            y.as_bytes_mut().fill(0xa5);
            let from = UnitMatrix {
                part,
                arena: &matrix,
                book: None,
            };
            let tiles = (first, count, wide);
            run(
                device,
                units.over(from, (&room, &mut y), lie, tiles, UnitAnswer::Sums),
            );
            let asked = first * tall..(first + count) * tall;
            let own = words_of(&y);
            for (at, (own, wanted)) in own.iter().zip(&wanted).enumerate() {
                let wanted = if asked.contains(&at) {
                    *wanted
                } else {
                    0xa5a5_a5a5
                };
                assert_eq!(*own, wanted, "{count} rows from {first} on, answer {at}");
            }
        }
    }

    // the same jobs in tiles of every height
    let jobs = [(7u32, 0u32, 32u32), (300, 32, 5)];
    let halved = [(7, 0, 16), (7, 16, 16), (300, 32, 5)];
    let mut list = vec![0; TILE_JOBS.len() * LISTED * 3];
    for (at, tiles) in [&jobs[..], &jobs, &halved].into_iter().enumerate() {
        for (tile, &(expert, first, count)) in tiles.iter().enumerate() {
            list[3 * (at * LISTED + tile)..][..3].copy_from_slice(&[expert, first, count]);
        }
    }
    let tiles = held(device, &super::words(list)).expect("the tiles");
    for (code, down) in [
        (BANDED, COLUMNS),
        (COLUMNS, BANDED),
        (COLUMNS, 18),
        (18, BANDED),
        (18, 18),
    ] {
        let part = matrix_of(code, EXPERTS * tall);
        let across = across(part) as u32;
        let grids = super::words([2, 2, 3].into_iter().flat_map(|tiles| [across, tiles, 1]));
        let grids = held(device, &grids).expect("the grids");
        let stored = draw.weights(part);
        let matrix = held(device, &stored).expect("the experts");
        let from = UnitMatrix {
            part,
            arena: &matrix,
            book: books.book(code),
        };
        let weights = UnitWeights::of(code).expect("a type");
        let answer = UnitAnswer::read_by(matrix_of(down, EXPERTS * tall));
        let mut wanted = vec![0u16; 37 * tall];
        for (expert, first, count) in jobs {
            let own = &stored[expert as usize * tall * part.stride..][..tall * part.stride];
            let rows = &inputs[first as usize * width..][..count as usize * width];
            for (at, sum) in weights.answers(own, rows, width).iter().enumerate() {
                let (job, channel) = (first as usize + at / tall, at % tall);
                let place = if crate::nano_order::is_laid(down) {
                    nibble(channel)
                } else {
                    channel
                };
                wanted[job * tall + place] = activation(sum);
            }
        }
        for (height, tall_jobs) in TILE_JOBS.into_iter().enumerate() {
            let (first, grid) = listed(false, height);
            let mut y = empty(device, 37 * tall * 2);
            let list = (&tiles, first, height);
            run(
                device,
                units.jobs(from, (&x, &mut y), list, (&grids, grid), 37, answer),
            );
            assert_eq!(
                apart(&halves_of(&y), &wanted),
                0,
                "type {code} for {down}, tiles of {tall_jobs} jobs"
            );
        }
    }
}

/// The coder looks for a row's greatest in eight SIMD groups of 128 columns, then in the next 1024: each of them holds it alone in
/// one row here, and a row without a number or without a value answers as defined beside them.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_prompt_rows_scale_is_its_greatest_wherever_it_stands() {
    const GREATEST: f32 = 6.;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let books = NanoTiles::compile(device, &[]).expect("the books");
    let (width, tall) = (MODEL_WIDTH, 128);
    let part = NanoPlace {
        width,
        stride: stride(TILED, width),
        ..matrix_of(TILED, tall)
    };
    let units = NanoUnits::compile(device, [(part, false)], &UnitAnswer::TEXT, &books, &[part])
        .expect("the units");
    // the eight groups, one of the second 1024 columns and the last column; then no value, no number and no bound
    let groups = (0..8).map(|group| 128 * group + (37 * group + 5) % 128);
    let places = groups.chain([1024 + 3 * 128 + 77, width - 1]);
    let mut kinds = places.map(|at| (at, GREATEST)).collect::<Vec<_>>();
    for (row, own) in kinds.iter_mut().enumerate() {
        own.1 *= [1., -1.][row % 2];
    }
    kinds.extend([(0, 0.), (1801, f32::NAN), (2994, f32::NEG_INFINITY)]);
    let count = kinds.len();
    let mut draw = Draw::new();
    // every other value lies under 4
    let mut rows = draw.halves(count * width);
    rows.iter_mut().for_each(|value| *value /= 1024.);
    assert!(rows.iter().all(|value| value.abs() < 4.));
    for (row, &(at, value)) in rows.chunks_mut(width).zip(&kinds) {
        if value == 0. {
            row.fill(0.);
        }
        row[at] = value;
    }
    let lie = [BYTE_ROWS * width * 2, BYTE_ROWS * width * 3];
    let mut room = empty(device, lie[1] + BYTE_SIZES);
    let own = half_bytes(&rows);
    room.as_bytes_mut()[..own.len()].copy_from_slice(&own);
    run(device, units.codes(&mut room, width, (0, count), lie));
    let scales = room.as_bytes()[lie[1]..].as_chunks::<4>().0.iter();
    for (scale, (at, value)) in scales.zip(&kinds) {
        let (scale, wanted) = (f32::from_le_bytes(*scale), value.abs() / 127.);
        if value.is_finite() {
            assert_eq!(scale.to_bits(), wanted.to_bits(), "column {at}");
        } else {
            assert!(scale.is_nan(), "column {at}: {scale}");
        }
    }

    let stored = draw.weights(part);
    let matrix = held(device, &stored).expect("a matrix");
    let from = UnitMatrix {
        part,
        arena: &matrix,
        book: None,
    };
    let sums = byte_answers(&stored, &rows, width);
    let clip = sums.iter().map(|sum| clipped(*sum)).collect::<Vec<_>>();
    // the device leaves open which NaN it answers
    let number = |half: u16| (half & 0x7fff <= 0x7c00).then_some(half);
    let numbers = |halves: Vec<u16>| halves.into_iter().map(number).collect::<Vec<_>>();
    let holed = numbers(halves(&sums));
    let holed = holed.chunks(tall).map(|row| row.iter().flatten().count());
    let mut whole = vec![tall; count];
    whole[count - 2..].fill(0);
    assert_eq!(holed.collect::<Vec<_>>(), whole);
    for wide in [true, false] {
        let answer = |answer: UnitAnswer| {
            let mut y = empty(device, count * tall * answer.bytes());
            let tiles = (0, count, wide);
            run(
                device,
                units.over(from, (&room, &mut y), lie, tiles, answer),
            );
            y
        };
        let own = words_of(&answer(UnitAnswer::Sums));
        for (at, (&own, wanted)) in own.iter().zip(&sums).enumerate() {
            let same = own == wanted.to_bits() || (wanted.is_nan() && f32::from_bits(own).is_nan());
            assert!(same, "row {}, answer {}, {wide}", at / tall, at % tall);
        }
        for (kind, wanted) in [
            (UnitAnswer::Queries, &sums),
            (UnitAnswer::Activations, &clip),
        ] {
            let own = numbers(halves_of(&answer(kind)));
            assert_eq!(apart(&own, &numbers(halves(wanted))), 0, "{kind:?}, {wide}");
        }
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
    // all of them, and one alone; an up bank read in either order beside a down bank of either kind
    let bank = |code: u32, rows: usize| matrix_of(code, EXPERTS * rows);
    for (first, count, banks) in [
        (0, rows, [bank(BANDED, WIDE), bank(18, LATENT_CHANNELS)]),
        (41, 1, [bank(18, WIDE), bank(COLUMNS, LATENT_CHANNELS)]),
        (0, 9, [bank(BANDED, WIDE), bank(COLUMNS, LATENT_CHANNELS)]),
    ] {
        let own = floats_of(device, &scores[first * EXPERTS..][..count * EXPERTS]);
        let latents = &latent[first * LATENT_CHANNELS..][..count * LATENT_CHANNELS];
        let mut order = empty(device, jobs * 4);
        let mut weights = empty(device, jobs * 4);
        let mut counts = empty(device, EXPERTS * 4);
        let mut status = silent(device, count);
        let out = [&mut order, &mut weights, &mut counts, &mut status];
        run(
            device,
            turns.route(count, &own, out, (&bias, 3), RowKind::Prompt),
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
            turns.route(count, &own, out, (&bias, 3), RowKind::Decode),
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
        let mut tiles = empty(device, TILE_JOBS.len() * LISTED * 12);
        let mut grids = empty(device, 2 * TILE_JOBS.len() * 12);
        run(
            device,
            turns.start(&counts, [&mut starts, &mut tiles, &mut grids], banks),
        );
        let counted = words_of(&counts);
        let mut inputs = empty(device, jobs * LATENT_CHANNELS * 2);
        let mut places = empty(device, jobs * 4);
        let laid = floats_of(device, latents);
        let out = [&mut counts, &mut inputs, &mut places, &mut status];
        run(
            device,
            turns.lay(count, [&order, &starts, &laid], out, banks[0], 3),
        );
        clean(&status);
        assert!(words_of(&counts).iter().all(|&left| left == 0));
        // every job has a place of its own among its expert's, and its input lies there
        let (starts, places_of, stored) =
            (words_of(&starts), words_of(&places), halves_of(&inputs));
        let mut taken = vec![false; count * ROUTE_PICKS];
        for (job, &place) in places_of[..count * ROUTE_PICKS].iter().enumerate() {
            let expert = picks[job / ROUTE_PICKS].0[job % ROUTE_PICKS];
            assert!((starts[expert]..starts[expert] + counted[expert]).contains(&place));
            assert!(!std::mem::replace(&mut taken[place as usize], true));
            let row = &latents[job / ROUTE_PICKS * LATENT_CHANNELS..][..LATENT_CHANNELS];
            let laid = &stored[place as usize * LATENT_CHANNELS..][..LATENT_CHANNELS];
            let place = |at: usize| {
                if banks[0].code == BANDED {
                    nibble(at)
                } else {
                    at
                }
            };
            let same = |(at, &value)| laid[place(at)] == tenta_quant::f32_to_fp16(value);
            assert!(row.iter().enumerate().all(same), "job {job}");
        }
        // either bank's tiles name every job once, under its expert
        let (grids, list) = (words_of(&grids), words_of(&tiles));
        for (down, bank) in banks.into_iter().enumerate() {
            let across = across(bank) as u32;
            let mut answered = vec![0; count * ROUTE_PICKS];
            for (height, most) in TILE_JOBS.into_iter().enumerate() {
                let (from, grid) = listed(down == 1, height);
                let grid = &grids[grid / 4..][..3];
                assert_eq!((grid[0], grid[2]), (across, 1));
                assert!(height >= tallest(banks) || grid[1] == 0);
                // the least height that holds what is left past the full ones
                let least = TILE_JOBS.get(height + 1).map_or(1, |&below| below + 1);
                for tile in list[from * 3..][..grid[1] as usize * 3].chunks(3) {
                    let (expert, first, size) = (tile[0] as usize, tile[1], tile[2]);
                    assert!((least as u32..=most as u32).contains(&size));
                    assert!(first >= starts[expert]);
                    assert!(first + size <= starts[expert] + counted[expert]);
                    (first..first + size).for_each(|job| answered[job as usize] += 1);
                }
            }
            assert!(answered.iter().all(|&times| times == 1));
        }

        // the answers lie where the jobs were laid
        let mut stored = vec![0f32; jobs * LATENT_CHANNELS];
        let answers = &reduced[first * ROUTE_PICKS * LATENT_CHANNELS..];
        for (job, &place) in places_of[..count * ROUTE_PICKS].iter().enumerate() {
            stored[place as usize * LATENT_CHANNELS..][..LATENT_CHANNELS]
                .copy_from_slice(&answers[job * LATENT_CHANNELS..][..LATENT_CHANNELS]);
        }
        let stored = floats_of(device, &stored);
        let mut merged = empty(device, count * LATENT_CHANNELS * 2);
        let view = MetalView::new(&gains, 0, LATENT_CHANNELS * 4).expect("a view");
        let from = [&stored, &weights];
        let out = [&mut merged, &mut status];
        run(
            device,
            turns.merge(count, from, &places, view, out, 3, RowKind::Prompt),
        );
        clean(&status);
        // a decode row's lie in its own slots
        let slots = floats_of(device, &answers[..count * ROUTE_PICKS * LATENT_CHANNELS]);
        let mut alike = empty(device, count * LATENT_CHANNELS * 4);
        let view = MetalView::new(&gains, 0, LATENT_CHANNELS * 4).expect("a view");
        let from = [&slots, &weights];
        let out = [&mut alike, &mut status];
        run(
            device,
            turns.merge(count, from, &places, view, out, 3, RowKind::Decode),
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
            let scale = 1. / (energy(&sums, 64) / 768. + 1e-5).sqrt();
            let values = sums.into_iter().zip(&gain);
            values
                .map(|(sum, gain)| sum * scale * gain)
                .collect::<Vec<_>>()
        });
        let wanted = wanted.collect::<Vec<_>>();
        assert_eq!(apart(&words_of(&alike), &bits(&wanted)), 0);
        assert_eq!(apart(&halves_of(&merged), &halves(&wanted)), 0);
    }
}

#[test]
#[ignore = "opens the Apple GPU"]
fn rows_are_routed_and_share_the_tiles_of_one_expert() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let banks = |down: u32| {
        [(BANDED, WIDE), (down, LATENT_CHANNELS)]
            .map(|(code, rows)| matrix_of(code, EXPERTS * rows))
    };
    let mut draw = Draw::new();
    let bias = draw.halves(EXPERTS).into_iter().map(|v| v / 64.);
    let bias = bias.collect::<Vec<_>>();
    // the rows' picks drawn, or named so that every height of tiles is there
    for (rows, coded, down, drawn) in [
        (STEP_ROWS, false, 18, false),
        (STEP_ROWS, true, COLUMNS, false),
        (STEP_ROWS, true, COLUMNS, true),
        (21, true, 18, false),
        (3, true, COLUMNS, false),
        (3, true, COLUMNS, true),
        (2, false, COLUMNS, false),
        (1, false, 18, true),
    ] {
        let banks = banks(down);
        // place `p` names one expert for `p` rows behind one another, and place 0 one for all of them
        let named = |job: usize| match (job / ROUTE_PICKS, job % ROUTE_PICKS) {
            (_, 0) => 511,
            (row, place) => 50 * place + row / place,
        };
        let jobs = rows * ROUTE_PICKS;
        let mut scores = draw.halves(rows * EXPERTS);
        if !drawn {
            scores.fill(-60.);
            // the first of a row's scores the highest
            for job in 0..jobs {
                scores[job / ROUTE_PICKS * EXPERTS + named(job)] = 4.5 - (job % ROUTE_PICKS) as f32;
            }
        }
        let bias = if drawn {
            bias.clone()
        } else {
            vec![0.; EXPERTS]
        };
        let routes = scores.chunks(EXPERTS).map(|row| route(row, &bias));
        let routes = routes.collect::<Vec<_>>();
        let experts = routes.iter().flat_map(|own| own.0).collect::<Vec<_>>();
        assert!(drawn || experts.iter().copied().eq((0..jobs).map(named)));
        let scores = floats_of(device, &scores);
        let mut weights = empty(device, jobs * 4);
        let mut status = silent(device, rows);
        let mut tiles = empty(device, SHARED_JOBS.len() * jobs * TILE_WORDS * 4);
        let mut grids = empty(device, 3 * SHARED_JOBS.len() * 12);
        let out = [&mut tiles, &mut weights, &mut grids, &mut status];
        let told = (bias.as_slice(), 3);
        run(device, turns.share(rows, &scores, out, told, banks, coded));
        clean(&status);
        let shares = routes.iter().flat_map(|own| own.1).map(f32::to_bits);
        assert!(words_of(&weights).into_iter().eq(shares));
        let (tiles, grids) = (words_of(&tiles), words_of(&grids));
        // the definition: an expert's jobs in order, eight a tile, in the list of the least most that holds them
        let mut wanted = SHARED_JOBS.map(|_| Vec::new());
        for (job, expert) in experts.iter().enumerate() {
            let alike = |&own: &usize| experts[own] == *expert;
            if (0..job).filter(alike).count().is_multiple_of(8) {
                let slots = (job..jobs).filter(alike).take(8).collect::<Vec<_>>();
                let height = SHARED_JOBS.iter().position(|&most| slots.len() <= most);
                let last = slots[slots.len() - 1];
                let mut tile = vec![*expert, slots.len()];
                tile.extend(slots.into_iter().chain(std::iter::repeat(last)).take(8));
                wanted[height.expect("at most eight")].push(tile);
            }
        }
        for (height, wanted) in wanted.iter().enumerate() {
            assert!(
                rows < 21 || drawn || !wanted.is_empty(),
                "no tile of height {height}"
            );
            for (down, bank) in [false, true].into_iter().zip(banks) {
                let across = if coded {
                    let form = CodedForm::of_jobs(bank, SHARED_JOBS[height]);
                    (bank.rows / EXPERTS).div_ceil(form.tall(!down))
                } else {
                    Run::shared(jobs, height).across(bank)
                };
                let grid = &grids[shared_grid(down, height) / 4..][..3];
                assert_eq!(grid, [across, wanted.len(), 1].map(|word| word as u32));
            }
            let coders = NanoCoded::banded_groups(banks[0].width);
            let grid = &grids[coder_grid(height) / 4..][..3];
            assert_eq!(grid, [coders, wanted.len(), 1].map(|word| word as u32));
            let listed = tiles[height * jobs * TILE_WORDS..].chunks(TILE_WORDS);
            for (tile, wanted) in listed.zip(wanted) {
                assert!(
                    tile.iter()
                        .map(|&word| word as usize)
                        .eq(wanted.iter().copied())
                );
            }
        }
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
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    // over a turn of positions, before and behind the limit, and past a wave of extents; and the rows that fill an extent, whose
    // last block's records end with it: up to the limit, where a row sees as many positions as it may attend to, and behind it
    for (base, rows, block) in [
        (120, 20, 5),
        (LIMIT - 9, 9, HEAD_BLOCK - 1),
        (LIMIT + 60, 11, 5),
        (3 * LIMIT - 9, 9, HEAD_BLOCK - 1),
        (LIMIT * (WAVE + 1) + 300, 5, 5),
    ] {
        let span = PassSpan {
            kind: RowKind::Prompt,
            first: 0,
            base,
            rows,
        };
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
        let mut status = silent(device, rows);
        let sides = [&keys, &values, &raw].map(|side| floats_of(device, side));
        run(
            device,
            turns.cache(
                span,
                sides.each_ref(),
                (&mut extents[home], block),
                &wide,
                &mut status,
                (Stated::Host, 9),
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
            wanted[home + plane_at(block) + (position + row) * 512..][..512]
                .copy_from_slice(&stored[..512]);
            wanted[home + index_at(block) + (position + row) * INDEX..][..INDEX]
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
            let from = position / LIMIT * EXTENT_BYTES + plane_at(block) + position % LIMIT * 512;
            &wanted[from..from + 512]
        };
        let index = |position: usize| {
            let from = position / LIMIT * EXTENT_BYTES + index_at(block) + position % LIMIT * INDEX;
            &wanted[from..from + INDEX]
        };

        // no FP16 holds what a row asks its index with
        let asked = draw.halves(rows * INDEX_SIDES * INDEX).into_iter();
        let asked = asked.map(|value| value * 1.0001).collect::<Vec<_>>();
        let gate = draw.halves(rows * INDEX_SIDES);
        let query = small(&mut draw, rows * SIDES * SIDE_WIDTH);
        let listed = base >= LIMIT;
        let picks = |kind: RowKind| {
            let positions = (0..rows).map(|row| {
                let seen = base + row + 1;
                if !listed {
                    return (0..seen).collect();
                }
                let query = &asked[row * INDEX_SIDES * INDEX..][..INDEX_SIDES * INDEX];
                let gate = &gate[row * INDEX_SIDES..][..INDEX_SIDES];
                let scores = (0..seen).map(|at| index_score(query, gate, index(at), kind));
                best(&scores.collect::<Vec<_>>())
            });
            positions.collect::<Vec<Vec<usize>>>()
        };
        let kinds = [RowKind::Prompt, RowKind::Decode];
        let positions = kinds.map(picks);
        // some row attends to rows of its own pass
        assert!(positions[0].iter().flatten().any(|&at| at >= base));
        let answers = |kind: RowKind, one: fn(&[f32], &[&[u8]]) -> Vec<f32>| {
            let positions = positions[kind as usize].iter().enumerate();
            let rows = positions.flat_map(|(row, positions)| {
                let rows = positions.iter().map(|&at| stored(at)).collect::<Vec<_>>();
                let heads =
                    query[row * SIDES * SIDE_WIDTH..][..SIDES * SIDE_WIDTH].chunks(SIDE_WIDTH);
                heads.flat_map(|head| one(head, &rows)).collect::<Vec<_>>()
            });
            rows.collect::<Vec<_>>()
        };
        let in_turns = answers(RowKind::Decode, attended_in_turns);
        let answers = answers(RowKind::Prompt, attended);

        // a seat's rows from the pass's start on, and one behind other seats' rows, which are no numbers here
        for (from, count, first) in [(0, rows, 0), (rows - 1, 1, 0), (0, 1, 0), (0, 1, 2)] {
            let [own, decoded] = kinds.map(|kind| PassSpan {
                kind,
                first,
                base: base + from,
                rows: count,
            });
            let all = first + count + 1;
            let beside = |values: &[f32], width: usize| {
                let mut beside = vec![f32::NAN; all * width];
                beside[first * width..][..count * width]
                    .copy_from_slice(&values[from * width..][..count * width]);
                beside
            };
            let cut = |values: &[f32], width: usize| floats_of(device, &beside(values, width));
            // the rows of a slot are the seat's, and those beside them stay what they were
            let alone = |out: &MetalBuffer, bytes: usize| {
                let (before, own) = out.as_bytes().split_at(first * bytes);
                let (own, behind) = own.split_at(count * bytes);
                assert!(before.iter().chain(behind).all(|&byte| byte == 0));
                own.to_vec()
            };
            let mut status = silent(device, all);
            // a prompt's queries lie in FP16, and a tile of rows reads past the last one
            let whole = [f32::NAN; 8 * INDEX_SIDES * INDEX];
            let halves = [&beside(&asked, INDEX_SIDES * INDEX)[..], &whole].concat();
            let halves = held(device, &half_bytes(&halves)).expect("the index's queries");
            let asked = [halves, cut(&asked, INDEX_SIDES * INDEX)];
            let gate = cut(&gate, INDEX_SIDES);
            let mut picks = kinds.map(|_| empty(device, all * LIMIT * 4));
            let asking = [own, decoded].into_iter().zip(&mut picks);
            for (own, picked) in asking.filter(|_| listed) {
                let mut scores = empty(device, all * DECODE_ROOM);
                for (scored, picks) in own.picking() {
                    for (at, column) in scored {
                        let from = (&extents[at], block);
                        let sides = [&asked[own.kind as usize], &gate];
                        run(
                            device,
                            turns.score(own, from, sides, &mut scores, at, column),
                        );
                    }
                    run(
                        device,
                        turns.pick(
                            own,
                            &picks,
                            [&mut scores, picked, &mut status],
                            (Stated::Host, 9),
                        ),
                    );
                }
                clean(&status);
                let positions = &positions[own.kind as usize][from..];
                let own = alone(picked, LIMIT * 4);
                for (own, wanted) in own.chunks(LIMIT * 4).zip(positions) {
                    let wanted = super::words(wanted.iter().map(|&at| at as u32));
                    assert_eq!(apart(own, &wanted), 0, "the picks from {base}");
                }
            }
            let halves = half_bytes(&beside(&query, SIDES * SIDE_WIDTH));
            let halves = held(device, &halves).expect("the queries");
            let query = cut(&query, SIDES * SIDE_WIDTH);
            let mut out = empty(device, all * SIDES * SIDE_WIDTH * 2);
            let places = extents.iter_mut().collect();
            let to = [&mut out, &mut status];
            let sides = [&halves, &picks[0]];
            run(
                device,
                turns.attend(own, sides, (places, block), listed, to, 9),
            );
            clean(&status);
            let wanted = &answers[from * SIDES * SIDE_WIDTH..][..count * SIDES * SIDE_WIDTH];
            assert_eq!(
                apart(&alone(&out, SIDES * SIDE_WIDTH * 2), &half_bytes(wanted)),
                0,
                "{count} rows from {base} at {first}"
            );
            let mut out = empty(device, all * SIDES * SIDE_WIDTH * 4);
            let mut scores = empty(device, all * DECODE_ROOM);
            let mut sums = empty(device, all * TURNED);
            let places = (extents.iter_mut().collect(), block);
            let sides = [&query, &picks[1]];
            run(
                device,
                turns.weigh(decoded, sides, places, listed, &mut scores, Stated::Host),
            );
            let places = (extents.iter_mut().collect(), block);
            let sides = [&scores, &picks[1]];
            run(
                device,
                turns.gather(decoded, sides, places, listed, &mut sums, Stated::Host),
            );
            run(
                device,
                turns.join(decoded, &sums, [&mut out, &mut status], (Stated::Host, 9)),
            );
            clean(&status);
            let wanted = &in_turns[from * SIDES * SIDE_WIDTH..][..count * SIDES * SIDE_WIDTH];
            assert_eq!(
                apart(&alone(&out, SIDES * SIDE_WIDTH * 4), &float_bytes(wanted)),
                0,
                "{count} decode rows from {base} at {first}"
            );
        }
    }
}

/// A wave's best positions among few different scores, most of them equal to the least that enters, and a wave of which
/// none enters: the earlier position first.
#[test]
#[ignore = "opens the Apple GPU"]
fn the_earlier_of_equal_scores_is_picked() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    let span = PassSpan {
        kind: RowKind::Prompt,
        first: 0,
        base: LIMIT * (2 * WAVE + 1) + 300,
        rows: 3,
    };
    let of_row = (1 + WAVE) * LIMIT;
    let mut scores = empty(device, span.rows * of_row * 4);
    let mut picked = empty(device, span.rows * LIMIT * 4);
    let mut status = silent(device, span.rows);
    let mut all = vec![Vec::new(); span.rows];
    for (at, wave) in span.waves().enumerate() {
        let mut room = super::floats(scores.as_bytes());
        for (row, all) in all.iter_mut().enumerate() {
            let own = &mut room[row * of_row + LIMIT..][..WAVE * LIMIT];
            // the last wave of the middle row holds nothing above what is kept
            let level = |bits: u32| match (at, row) {
                (2, 1) => -1.,
                _ => [-1., 0., 0.5, 0.5, 0.5, 0.75, -0.25, 2.][(bits >> 13) as usize % (6 + at)],
            };
            own.fill_with(|| level(draw.next()));
            let seen = span.base + row + 1 - wave.start * LIMIT;
            all.extend_from_slice(&own[..seen.min(WAVE * LIMIT)]);
        }
        scores.write(&float_bytes(&room)).expect("the scores");
        let out = [&mut scores, &mut picked, &mut status];
        run(
            device,
            turns.pick(span, &PickStep::Wave(wave), out, (Stated::Host, 9)),
        );
    }
    clean(&status);
    for (row, all) in all.iter().enumerate() {
        let wanted = super::words(best(all).into_iter().map(|at| at as u32));
        let own = &picked.as_bytes()[row * LIMIT * 4..][..LIMIT * 4];
        assert_eq!(apart(own, &wanted), 0, "row {row}");
    }
}

/// **The rows that end the longest window attend to its first extent and to its last**: every extent it has by address, and
/// the bits of a short seat that holds the same codes in its few.
#[test]
#[ignore = "opens the Apple GPU"]
fn the_rows_that_end_a_window_attend_to_its_first_extent_and_its_last() {
    const BLOCK: usize = 3;
    const ROWS: usize = 4;
    /// The extents the rows attend to.
    const ASKED: [usize; 4] = [0, 129, 300, PLACES - 1];
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    let mut stored = codes(&mut draw, ASKED.len() * EXTENT_BYTES);
    stored.iter_mut().for_each(|code| *code &= 0xbf);
    let stored = stored.chunks(EXTENT_BYTES).collect::<Vec<_>>();
    let query = draw.halves(ROWS * SIDES * SIDE_WIDTH).into_iter();
    let query = query.map(|value| value / 32.).collect::<Vec<_>>();
    let halves = held(device, &half_bytes(&query)).expect("the queries");
    let query = floats_of(device, &query);
    // a quarter of a row's positions in each of those extents, in order
    let picks = (0..ROWS * LIMIT).map(|pick| {
        let pick = pick % LIMIT;
        let (extent, nth) = (pick / (LIMIT / 4), pick % (LIMIT / 4));
        (extent, 3 * nth + draw.next() as usize % 3)
    });
    let picks = picks.collect::<Vec<_>>();
    let answers = |extents: &mut [MetalBuffer], named: [usize; 4]| {
        let end = extents.len() * LIMIT;
        let own = picks
            .iter()
            .map(|&(extent, at)| (named[extent] * LIMIT + at) as u32);
        let picked = held(device, &super::words(own)).expect("the picks");
        let mut status = silent(device, ROWS);
        let [prompt, decoded] = [RowKind::Prompt, RowKind::Decode].map(|kind| PassSpan {
            kind,
            first: 0,
            base: end - ROWS,
            rows: ROWS,
        });
        let mut half = empty(device, ROWS * SIDES * SIDE_WIDTH * 2);
        let places = (extents.iter_mut().collect(), BLOCK);
        let to = [&mut half, &mut status];
        run(
            device,
            turns.attend(prompt, [&halves, &picked], places, true, to, 9),
        );
        let mut scores = empty(device, ROWS * DECODE_ROOM);
        let mut sums = empty(device, ROWS * TURNED);
        let mut whole = empty(device, ROWS * SIDES * SIDE_WIDTH * 4);
        let places = (extents.iter_mut().collect(), BLOCK);
        let sides = [&query, &picked];
        run(
            device,
            turns.weigh(decoded, sides, places, true, &mut scores, Stated::Host),
        );
        let places = (extents.iter_mut().collect(), BLOCK);
        let sides = [&scores, &picked];
        run(
            device,
            turns.gather(decoded, sides, places, true, &mut sums, Stated::Host),
        );
        run(
            device,
            turns.join(decoded, &sums, [&mut whole, &mut status], (Stated::Host, 9)),
        );
        clean(&status);
        [half, whole].map(|out| out.as_bytes().to_vec())
    };
    let extent = |at: usize| held(device, stored[at]).expect("an extent");
    let short = answers(&mut [0, 1, 2, 3].map(extent), [0, 1, 2, 3]);
    // nobody picked a position of the others
    let long = (0..PLACES).map(|at| match ASKED.iter().position(|&asked| asked == at) {
        Some(at) => extent(at),
        None => empty(device, 16),
    });
    let long = answers(&mut long.collect::<Vec<_>>(), ASKED);
    for (short, long) in short.iter().zip(&long) {
        assert!(short.iter().any(|&byte| byte != 0));
        assert_eq!(apart(short, long), 0);
    }
}

/// **A decode row picks the same positions from waves beside one another**, however many lists are merged and however often:
/// few different scores, so nearly every list ends among equals, and rows that see a part of the last wave or nothing of it.
#[test]
#[ignore = "opens the Apple GPU"]
fn waves_beside_one_another_pick_as_one_behind_the_other() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    const FULL: usize = WAVE * LIMIT;
    let mut steps = Vec::new();
    // the whole waves before the last one: a list, some and five merged with it, a merge before, two, and all there is room for
    for (whole, more) in [
        (1, 299),
        (2, 0),
        (3, 4096),
        (5, 8188),
        (6, -2),
        (27, 4999),
        (63, -1),
    ] {
        let span = PassSpan {
            kind: RowKind::Decode,
            first: 1,
            base: (whole * FULL).wrapping_add_signed(more),
            rows: 3,
        };
        let words = DECODE_ROOM / 4;
        let mut room = vec![0f32; (span.first + span.rows) * words];
        let mut picked = empty(device, (span.first + span.rows) * LIMIT * 4);
        let mut status = silent(device, span.first + span.rows);
        let picking = span.picking();
        let mut all = vec![Vec::new(); span.rows];
        for &(at, column) in picking.iter().flat_map(|(scored, _)| scored) {
            for (row, all) in all.iter_mut().enumerate() {
                let own = &mut room[(span.first + row) * words + column..][..LIMIT];
                // a wave has a level of its own beside the common ones
                let level = [-1., 0., 0.5, 0.5, 0.75, (at / WAVE) as f32 / 64.];
                own.fill_with(|| level[(draw.next() >> 13) as usize % level.len()]);
                let seen = (span.base + row + 1).saturating_sub(at * LIMIT).min(LIMIT);
                own[seen..].fill(f32::NEG_INFINITY);
                all.extend_from_slice(&own[..seen]);
            }
        }
        let mut scores = floats_of(device, &room);
        steps.push(picking.len());
        for (_, picks) in &picking {
            let out = [&mut scores, &mut picked, &mut status];
            run(device, turns.pick(span, picks, out, (Stated::Host, 9)));
        }
        clean(&status);
        for (row, all) in all.iter().enumerate() {
            assert_eq!(all.len(), span.base + row + 1);
            let wanted = super::words(best(all).into_iter().map(|at| at as u32));
            let own = &picked.as_bytes()[(span.first + row) * LIMIT * 4..][..LIMIT * 4];
            assert_eq!(apart(own, &wanted), 0, "row {row} behind {whole} waves");
        }
    }
    assert_eq!(steps, [2, 2, 2, 2, 3, 4, 4]);
    // past the room of a row the waves follow one another
    let behind = PassSpan {
        kind: RowKind::Decode,
        first: 0,
        base: 64 * FULL,
        rows: 1,
    };
    assert_eq!(behind.picking().len(), 65);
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
    let norms_of = (&held_norms, 1);
    run(
        device,
        turns.norm(rows, &x, norms_of, &mut out, RowKind::Decode),
    );
    let (gain, bias) = norms[2 * MODEL_WIDTH..].split_at(MODEL_WIDTH);
    let wanted = input
        .chunks(MODEL_WIDTH)
        .flat_map(|row| normed(row, gain, bias));
    let wanted = wanted.collect::<Vec<_>>();
    assert_eq!(apart(&bits(&floats(out.as_bytes())), &bits(&wanted)), 0);
    // the drawn values are FP16's own, so a prompt's row is the same one
    let x = held(device, &half_bytes(&input)).expect("the rows");
    let mut out = empty(device, rows * MODEL_WIDTH * 2);
    run(
        device,
        turns.norm(rows, &x, norms_of, &mut out, RowKind::Prompt),
    );
    assert_eq!(apart(&halves_of(&out), &halves(&wanted)), 0);
}

#[test]
#[ignore = "opens the Apple GPU"]
fn the_streams_advance_and_are_read_as_defined() {
    const ROW: usize = MODEL_WIDTH * 4;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let mut draw = Draw::new();
    let rows = 9;
    let streams = draw.halves(rows * STREAMS * MODEL_WIDTH);
    let updates = [(); 2].map(|()| draw.halves(rows * MODEL_WIDTH));
    let mut gains = [(); 2].map(|()| draw.halves(MODEL_WIDTH));
    // a block of nothing has no scale, and one of its first values alone has theirs
    gains[0][64..96].fill(0.);
    gains[1][33..64].fill(0.);
    let (coder, lays) = coder(device, MODEL_WIDTH, rows);
    let to = (rows + 1) * ROW;
    let mut few = |count| draw.halves(count);
    let residual = StreamsWrite {
        mix: few(9).try_into().expect("nine"),
        gain: few(3).try_into().expect("three"),
    };
    let mixes = [(); 2].map(|()| <[f32; STREAMS]>::try_from(few(STREAMS)).expect("three"));
    let held_updates = updates.each_ref().map(|own| floats_of(device, own));
    let held_gains = gains.each_ref().map(|own| floats_of(device, own));
    let mut status = silent(device, rows);
    // no update with one row read, then one or two of each
    let cases = [(0, 1), (1, 1), (1, 2), (2, 1), (2, 2)];
    let ranges = [(0, rows, 0), (4, 1, 4), (rows - 1, 1, 0)];
    for ((count, reads), (first, some, from)) in cases
        .into_iter()
        .flat_map(|case| ranges.map(|range| (case, range)))
    {
        let update = |row: usize| {
            let own = |at: usize| &updates[at][(from + row) * MODEL_WIDTH..][..MODEL_WIDTH];
            let sum = own(0).iter().zip(own(1)).map(|(a, b)| a + b);
            if count == 2 {
                sum.collect()
            } else {
                own(0).to_vec()
            }
        };
        let advanced = (0..some).map(|row| {
            let own = &streams[(first + row) * STREAMS * MODEL_WIDTH..][..STREAMS * MODEL_WIDTH];
            if count == 0 {
                own.to_vec()
            } else {
                written(own, &update(row), &residual)
            }
        });
        let advanced = advanced.collect::<Vec<_>>();
        let decode = [[false; 2], [true, false], [false, true], [true; 2]];
        let decode = lays.map(|lay| decode.map(|codes| (RowKind::Decode, codes, lay)));
        let prompt = [(RowKind::Prompt, [false; 2], lays[0])];
        for (kind, codes, lay) in prompt.into_iter().chain(decode.into_iter().flatten()) {
            let mut own = floats_of(device, &streams);
            // the rows read lie behind one that is another's, and their codes behind them all
            let mut out = [(); 2].map(|()| empty(device, to + lay.bytes()));
            let readings = out.iter_mut().zip(&held_gains).zip(mixes).take(reads);
            let readings = readings
                .enumerate()
                .map(|(at, ((out, gain), mix))| ResidualReading {
                    mix,
                    gain: MetalView::new(gain, 0, ROW).expect("a view"),
                    out,
                    at: 1,
                    site: 5 + at as u32,
                    codes: codes[at].then_some((lay, to)),
                });
            let readings = readings.collect();
            let write = (count > 0).then(|| Advanced {
                residual,
                updates: held_updates.iter().take(count).collect(),
                first: from,
                site: 4,
            });
            let job = turns.advance((first, some), &mut own, &mut status, write, readings, kind);
            run(device, job);
            clean(&status);
            let mut wanted = streams.clone();
            let place = first * STREAMS * MODEL_WIDTH;
            wanted[place..][..some * STREAMS * MODEL_WIDTH].copy_from_slice(&advanced.concat());
            assert_eq!(apart(&words_of(&own), &bits(&wanted)), 0, "{count} updates");
            for (out, _) in out.iter().zip(codes).take(reads).filter(|own| own.1) {
                let coded = coded_slot(device, (&coder, lay), out, (ROW, to), some);
                let way = format!("{count} updates, {reads} reads, {some} rows");
                assert!(out.as_bytes() == coded, "{way}: the codes");
                assert!(coded[to..].iter().any(|&own| own != 0));
            }
            for ((out, gain), mix) in out.iter().zip(&gains).zip(mixes).take(reads) {
                let wanted = advanced.iter().flat_map(|own| reading(own, mix, gain));
                let wanted = wanted.collect::<Vec<_>>();
                let missed = if kind == RowKind::Decode {
                    let own = &words_of(out)[MODEL_WIDTH..];
                    apart(&own[..wanted.len()], &bits(&wanted))
                } else {
                    let own = &halves_of(out)[MODEL_WIDTH..];
                    apart(&own[..wanted.len()], &halves(&wanted))
                };
                assert_eq!(
                    missed, 0,
                    "{count} updates, {reads} reads, {some} rows, {kind:?}"
                );
            }
        }
    }
    // a row the read alone overflows is reported by the read, to its own word
    for kind in [RowKind::Prompt, RowKind::Decode] {
        let mut large = vec![1.; 3 * STREAMS * MODEL_WIDTH];
        large[STREAMS * MODEL_WIDTH..][..STREAMS * MODEL_WIDTH].fill(f32::MAX);
        let mut own = floats_of(device, &large);
        let mut out = empty(device, 3 * ROW);
        let mut status = silent(device, 3);
        let reading = ResidualReading {
            mix: [1., 0., 0.],
            gain: MetalView::new(&held_gains[0], 0, ROW).expect("a view"),
            out: &mut out,
            at: 0,
            site: 5,
            codes: None,
        };
        let job = turns.advance((0, 3), &mut own, &mut status, None, vec![reading], kind);
        run(device, job);
        assert_eq!(words_of(&status), [u32::MAX, 5, u32::MAX], "{kind:?}");
    }
}

/// **A prompt row whose value fits `f32` and not FP16 reports its site, to its own word**, wherever a row is rounded for the
/// matrix units: a block's input, an expert's, the merged experts' and the recurrent output's. The greatest value that rounds
/// into FP16 reports nothing, and a decode row, which stays `f32`, nothing at either.
///
/// **Mutation:** test the value before it is rounded: an infinite input reaches the activation, whose clip hides it.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_prompt_row_past_fp16_reports_where_it_was_rounded() {
    const ROWS: usize = 3;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let turns = NanoTurns::compile(device).expect("the kernels");
    let rows = NanoRows::compile(device).expect("the kernels");
    // the middle row holds ones, so that its norm leaves the gain, less five parts in a million, and the others nothing
    let middle = |width: usize| {
        let mut own = vec![0f32; ROWS * width];
        own[width..2 * width].fill(1.);
        own
    };
    for (value, past) in [(65_519f32, false), (65_521., true)] {
        let wanted = |kind: RowKind| {
            let site = if past && kind == RowKind::Prompt {
                5
            } else {
                u32::MAX
            };
            [u32::MAX, site, u32::MAX]
        };
        // the norm's epsilon given back
        let gain = value * (1. + 1e-5f32).sqrt();
        let gains = floats_of(device, &vec![gain; MODEL_WIDTH]);
        let view = |width: usize| MetalView::new(&gains, 0, width * 4).expect("a view");
        for kind in [RowKind::Prompt, RowKind::Decode] {
            let mut streams = floats_of(device, &middle(STREAMS * MODEL_WIDTH));
            let mut out = empty(device, ROWS * MODEL_WIDTH * 4);
            let mut status = silent(device, ROWS);
            let reading = ResidualReading {
                mix: [1., 0., 0.],
                gain: view(MODEL_WIDTH),
                out: &mut out,
                at: 0,
                site: 5,
                codes: None,
            };
            let reading = vec![reading];
            let job = turns.advance((0, ROWS), &mut streams, &mut status, None, reading, kind);
            run(device, job);
            assert_eq!(words_of(&status), wanted(kind), "a block's input, {kind:?}");

            let mut answers = vec![0f32; ROWS * ROUTE_PICKS * LATENT_CHANNELS];
            answers[ROUTE_PICKS * LATENT_CHANNELS..][..ROUTE_PICKS * LATENT_CHANNELS].fill(1.);
            // one expert's answer whole, so that the sum is one to the bit
            let mut shares = [0f32; ROUTE_PICKS];
            shares[0] = 1.;
            let answers = floats_of(device, &answers);
            let shares = floats_of(device, &shares.repeat(ROWS));
            let places: Vec<u8> = (0..(ROWS * ROUTE_PICKS) as u32)
                .flat_map(u32::to_le_bytes)
                .collect();
            let places = held(device, &places).expect("the places");
            let mut merged = empty(device, ROWS * LATENT_CHANNELS * 4);
            let mut status = silent(device, ROWS);
            let out = [&mut merged, &mut status];
            let from = [&answers, &shares];
            let job = turns.merge(ROWS, from, &places, view(LATENT_CHANNELS), out, 5, kind);
            run(device, job);
            assert_eq!(words_of(&status), wanted(kind), "merged, {kind:?}");
        }

        let width = MODEL_WIDTH / 2;
        let row = floats_of(device, &middle(width));
        let gate = floats_of(device, &vec![40f32; ROWS * width]);
        let mut out = empty(device, ROWS * width * 2);
        let mut status = silent(device, ROWS);
        let watch = Some((&mut status, 5));
        run(
            device,
            rows.gate(ROWS, [&row, &gate], view(width), &mut out, watch),
        );
        assert_eq!(words_of(&status), wanted(RowKind::Prompt), "the gated row");

        let mut latent = middle(LATENT_CHANNELS);
        latent[LATENT_CHANNELS + 700] = value;
        let latent = floats_of(device, &latent);
        let words = |own: Vec<u32>| {
            let own: Vec<u8> = own.into_iter().flat_map(u32::to_le_bytes).collect();
            held(device, &own).expect("the words")
        };
        let order = words((0..ROWS).flat_map(|_| 0..ROUTE_PICKS as u32).collect());
        let experts = 0..EXPERTS as u32;
        let used = |expert: u32| (expert as usize) < ROUTE_PICKS;
        let counts = experts
            .clone()
            .map(|own| if used(own) { ROWS as u32 } else { 0 });
        let mut counts = words(counts.collect());
        let starts = experts.map(|own| if used(own) { own * ROWS as u32 } else { 0 });
        let starts = words(starts.collect());
        let mut inputs = empty(device, ROWS * ROUTE_PICKS * LATENT_CHANNELS * 2);
        let mut places = empty(device, ROWS * ROUTE_PICKS * 4);
        let mut status = silent(device, ROWS);
        let out = [&mut counts, &mut inputs, &mut places, &mut status];
        let up = matrix_of(BANDED, EXPERTS * WIDE);
        run(
            device,
            turns.lay(ROWS, [&order, &starts, &latent], out, up, 5),
        );
        assert_eq!(
            words_of(&status),
            wanted(RowKind::Prompt),
            "an expert's input"
        );
    }
}
