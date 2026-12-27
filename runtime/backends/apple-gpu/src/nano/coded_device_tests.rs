// =============================================================================
// File: nano/coded_device_tests.rs
// Description: NemoChonk Nano's decode products over 16-bit codes held on the device to the host's definition bit for bit,
//              in every form, so a row alone and the same row beside others.
// Example: cargo test -p tenta-backend-apple-gpu --features apple-gpu nano::coded_device_tests -- --ignored
// =============================================================================

use tenta_quant::block_int16::{INT16_BLOCK, Int16Block, quantize_block_int16};

use crate::device::{MetalBuffer, MetalDevice, MetalView, MetalViewMut};
use crate::device_tests::open;
use crate::nano_price::{BANDED, COLUMNS, EXPERTS, ROUTE_PICKS, SHARED_JOBS, TILE_WORDS, TILED};

use super::coded::{CodedAnswer, CodedForm, CodedInputs, CodedRows, NanoCoded};
use super::floats;
use super::plan::NanoPlace;
use super::products::NanoTiles;
use super::units::{Draw, UnitMatrix, UnitWeights, clipped, held, stride};

fn place(code: u32, width: usize, rows: usize) -> NanoPlace {
    NanoPlace {
        at: 0,
        code,
        width,
        rows,
        stride: stride(code, width),
    }
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// A stored row's blocks as the definition reads them.
fn blocks_of(own: &UnitWeights, code: u32, row: &[u8]) -> Vec<Int16Block> {
    let half = |bytes: &[u8]| tenta_quant::fp16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
    let plain = |codes, scale| Int16Block {
        codes,
        groups: [1; 2],
        scale,
        minimum: None,
    };
    if code == 8 {
        let blocks = row.as_chunks::<34>().0.iter();
        let codes = |own: &[u8]| std::array::from_fn(|at| i8::from_le_bytes([own[2 + at]]));
        return blocks.map(|own| plain(codes(own), half(own))).collect();
    }
    if code == 39 {
        let block = |own: &[u8; 17]| {
            let digit = |at: usize| {
                let pair = own[1 + at % 16];
                let digit = if at < 16 { pair & 15 } else { pair >> 4 };
                let twice = [0, 1, 2, 3, 4, 6, 8, 12][usize::from(digit & 7)];
                if digit & 8 == 0 { twice } else { -twice }
            };
            let power = match own[0] {
                0 => f32::from_bits(0x0040_0000),
                255 => f32::NAN,
                e => f32::from_bits(u32::from(e) << 23),
            };
            plain(std::array::from_fn(digit), 0.5 * power)
        };
        return row.as_chunks::<17>().0.iter().map(block).collect();
    }
    let blocks = |unit: &[u8]| {
        let fields = own.fields(unit).collect::<Vec<_>>();
        let d = half(unit);
        let block = |fields: &[[u32; 4]; 32]| {
            let by = fields[0][1];
            let odd = (2 * by + 1) as f32;
            let groups = [0, 16].map(|at| match code {
                17 | 22 => (2 * fields[at][1] + 1) as i8,
                _ => 1,
            });
            Int16Block {
                codes: std::array::from_fn(|at| own.integer(fields[at])),
                groups,
                scale: match code {
                    17 | 22 => d / 8.,
                    18 => d * odd / 4.,
                    21 => d * odd,
                    _ => d * odd / 8.,
                },
                minimum: None,
            }
        };
        let blocks = fields.as_chunks::<32>().0.iter();
        blocks.map(block).collect::<Vec<_>>()
    };
    row.chunks_exact(stride(code, 256))
        .flat_map(blocks)
        .collect()
}

/// Every matrix row of `stored` times every row of `x`, a row of `x` behind another.
fn wanted(part: NanoPlace, stored: &[u8], x: &[f32], square: bool) -> Vec<f32> {
    let stored = crate::nano_order::rows_of(part.code, part.width, stored);
    let code = crate::nano_order::stored_as(part.code);
    let own = UnitWeights::of(code).expect("a type");
    let rows = stored.chunks_exact(part.stride);
    let rows = rows.map(|row| blocks_of(&own, code, row));
    let rows = rows.collect::<Vec<_>>();
    x.chunks_exact(part.width)
        .flat_map(|x| {
            let coded = x.as_chunks::<INT16_BLOCK>().0.iter();
            let coded = coded.map(quantize_block_int16).collect::<Vec<_>>();
            let sums = rows.iter().map(move |row| {
                let blocks = row.iter().zip(&coded);
                let sum = blocks.fold(0., |sum, (own, (codes, scale))| {
                    own.step(codes, *scale, sum)
                });
                if square { clipped(sum) } else { sum }
            });
            sums.collect::<Vec<_>>()
        })
        .collect()
}

fn same(own: &[f32], wanted: &[f32]) -> bool {
    let bits = |value: &f32| {
        if value.is_nan() {
            f32::NAN.to_bits()
        } else {
            value.to_bits()
        }
    };
    own.len() == wanted.len() && own.iter().map(bits).eq(wanted.iter().map(bits))
}

/// Rows with blocks of nothing, of the smallest numbers and, in the third, without a number.
fn question(draw: &mut Draw, rows: usize, width: usize) -> Vec<f32> {
    let mut x = draw.halves(rows * width);
    x[..INT16_BLOCK].fill(-0.);
    x[width - 1] = 3e-39;
    if rows > 2 {
        x[2 * width + 40] = f32::INFINITY;
    }
    x
}

/// The rows, and behind them their codes.
fn coded(
    device: &MetalDevice,
    own: &NanoCoded,
    x: &[f32],
    rows: usize,
    lay: CodedRows,
) -> (MetalBuffer, usize) {
    let mut room = float_bytes(x);
    let at = room.len();
    room.resize(at + lay.bytes(), 0);
    let mut room = held(device, &room).expect("rows");
    let job = own.codes(&mut room, (0, at), (rows, lay));
    device.run(&[job.expect("a dispatch")]).expect("it runs");
    (room, at)
}

/// What a form reads: the few rows' own, or the units' halves.
fn reads<'a>(
    form: CodedForm,
    few: (&'a MetalBuffer, usize),
    halves: (&'a MetalBuffer, usize),
) -> MetalView<'a> {
    let (own, at) = if form.on_vectors() { few } else { halves };
    MetalView::new(own, at, own.byte_len() - at).expect("a view")
}

/// Every form some count of rows or jobs may be answered in.
const FORMS: [CodedForm; 14] = [
    CodedForm::few(1),
    CodedForm::few(2),
    CodedForm::few(3),
    CodedForm::Wide { inputs: 1 },
    CodedForm::Wide { inputs: 2 },
    CodedForm::Wide { inputs: 3 },
    CodedForm::Lines { inputs: 1 },
    CodedForm::Lines { inputs: 2 },
    CodedForm::many(16, 32, 2),
    CodedForm::many(8, 32, 1),
    CodedForm::many(32, 64, 4),
    CodedForm::split(8, 16, 8, 1),
    CodedForm::split(8, 16, 4, 3),
    CodedForm::split(8, 32, 4, 1),
];
/// The types no unit of the device reads.
const DECODED: [u32; 6] = [16, 17, 18, 19, 21, 22];

/// **Rows behind one another**: every form answers the definition for every count, one row and a whole step, and the first of
/// more rows whose codes were laid together.
///
/// **Mutation:** take the scales behind the codes of the rows asked for alone: one of three rows laid whole takes codes for scales.
#[test]
#[ignore = "opens the Apple GPU"]
fn coded_rows_are_the_definitions() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let books = NanoTiles::compile(device, &[]).expect("the books");
    let mut draw = Draw::new();
    let packed = DECODED.map(|code| [(code, 768, 48), (code, 1024, 37)]);
    let native = [
        (8, 768, 64),
        (8, 3072, 64),
        (8, 4096, 192),
        (TILED, 768, 64),
        (TILED, 3072, 64),
        (TILED, 4096, 192),
        (BANDED, 768, 192),
        (BANDED, 4096, 64),
        (COLUMNS, 4096, 256),
        (COLUMNS, 512, 128),
    ];
    for (code, width, rows) in native.into_iter().chain(packed.concat()) {
        let part = place(code, width, rows);
        let forms = FORMS.into_iter().filter(|form| {
            let fits = rows.is_multiple_of(form.tall(false)) && form.fills(width);
            match form {
                CodedForm::Few { .. } => code != COLUMNS,
                CodedForm::Lines { .. } => code == COLUMNS && fits,
                CodedForm::Wide { .. } | CodedForm::Many { .. } => {
                    matches!(code, 8 | TILED) && fits
                }
                CodedForm::Split { .. } => fits,
            }
        });
        let forms = forms.collect::<Vec<_>>();
        let compiled = forms
            .iter()
            .map(|&form| (part, false, form, CodedAnswer::Sums));
        let own = NanoCoded::compile_forms(device, compiled, &books).expect("the products");
        let stored = draw.weights(part);
        let arena = held(device, &stored).expect("a matrix");
        let x = question(&mut draw, 32, width);
        for square in [false, true] {
            let truth = wanted(part, &stored, &x, square);
            let alone = [1, 2, 3, 7, 8, 13, 16, 31, 32].map(|count| (count, count));
            let among = [(1, 3), (2, 3), (2, 9), (8, 9), (5, 24), (13, 32)];
            for (count, laid) in alone.into_iter().chain(among) {
                let lay = CodedRows::halves(part, laid);
                let (room, at) = coded(device, &own, &x[..laid * width], laid, lay);
                let lay = CodedRows::whole(width, laid);
                let ready = coded(device, &own, &x[..laid * width], laid, lay);
                for &form in &forms {
                    // it answers its own rows alone
                    if matches!(form, CodedForm::Wide { inputs } if inputs != count) {
                        continue;
                    }
                    let mut y = device.allocate(count * rows * 4).expect("answers");
                    let bytes = y.byte_len();
                    let job = own.answer(
                        form,
                        UnitMatrix {
                            part,
                            arena: &arena,
                            book: books.book(code),
                        },
                        match form {
                            CodedForm::Wide { .. } => reads(form, (&ready.0, ready.1), (&room, at)),
                            _ => reads(form, (&room, 0), (&room, at)),
                        },
                        MetalViewMut::new(&mut y, 0, bytes).expect("a view"),
                        CodedInputs::Rows { count, laid },
                        if square {
                            CodedAnswer::Activations
                        } else {
                            CodedAnswer::Sums
                        },
                    );
                    device.run(&[job.expect("a product")]).expect("it runs");
                    assert!(
                        same(&floats(y.as_bytes()), &truth[..count * rows]),
                        "{form:?} answers {count} of {laid} rows of {width} by {rows} of type {code}"
                    );
                }
            }
        }
    }
}

/// **Listed jobs**, alone and several of one expert, the inputs ten slots to a row or one: their answers, and the codes a
/// next product reads, which are the quantizer's of their activations.
#[test]
#[ignore = "opens the Apple GPU"]
fn coded_jobs_are_the_definitions() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let books = NanoTiles::compile(device, &[]).expect("the books");
    let mut draw = Draw::new();
    let shapes = [
        (BANDED, 768, 128),
        (COLUMNS, 4096, 128),
        (COLUMNS, 512, 256),
        (8, 768, 64),
    ];
    let packed = DECODED.map(|code| (code, 768, 32));
    for (code, width, tall) in shapes.into_iter().chain(packed) {
        let part = place(code, width, EXPERTS * tall);
        let forms = FORMS
            .into_iter()
            .filter(|form| match form {
                CodedForm::Few { .. } => code != COLUMNS,
                CodedForm::Lines { .. } => code == COLUMNS,
                CodedForm::Wide { .. } | CodedForm::Many { .. } => false,
                CodedForm::Split { inputs, .. } => {
                    *inputs == 8 && form.fills(width) && tall % form.tall(false) == 0
                }
            })
            .collect::<Vec<_>>();
        // what may read their codes behind them, a matrix of each type
        let next = [BANDED, COLUMNS, 8].map(|code| NanoPlace {
            code,
            width: tall,
            ..part
        });
        let leaves = |form: CodedForm, tiles: usize, slots: usize| {
            let next = next
                .iter()
                .filter(move |_| form.tall(true) == INT16_BLOCK && tall % 32 == 0);
            let codes = next.map(move |&next| {
                let rows = if form.reads_bands() { tiles } else { slots };
                CodedAnswer::Codes(form.read(next, rows))
            });
            [CodedAnswer::Sums].into_iter().chain(codes)
        };
        let compiled = forms.iter().flat_map(|&form| {
            let every = leaves(form, 1, 1);
            every.map(move |answer| (part, true, form, answer))
        });
        let own = NanoCoded::compile_forms(device, compiled, &books).expect("the products");
        let stored = draw.weights(part);
        let arena = held(device, &stored).expect("the experts");
        for picks in [1, ROUTE_PICKS] {
            let slots = 4 * ROUTE_PICKS;
            let x = question(&mut draw, slots.div_ceil(picks), width);
            let rows = slots.div_ceil(picks);
            let (whole, at) = coded(device, &own, &x, rows, CodedRows::whole(width, rows));
            let alone = forms.iter().map(|&form| (form.inputs(), vec![(0, form)]));
            // a tile that several launches answer
            let shared = SHARED_JOBS.map(|jobs| (jobs, CodedForm::launches(part, jobs).collect()));
            let shared = shared
                .into_iter()
                .filter(|(_, own): &(_, Vec<_>)| own.len() > 1);
            for (height, launches) in alone.chain(shared) {
                // every slot is a job of the tile it falls in, and the last tile is not full
                let form = launches[0].1;
                assert!(SHARED_JOBS.contains(&height));
                let expert = |tile: usize| (tile * 151 + 511) % EXPERTS;
                let mut list = Vec::new();
                for (tile, own) in (0..slots - 1)
                    .collect::<Vec<_>>()
                    .chunks(height)
                    .enumerate()
                {
                    list.extend([expert(tile) as u32, own.len() as u32]);
                    let last = own[own.len() - 1];
                    list.extend((0..8).map(|at| *own.get(at).unwrap_or(&last) as u32));
                }
                let tiles = list.len() / TILE_WORDS;
                let mut truth = vec![0f32; slots * tall];
                for slot in 0..slots - 1 {
                    let first = expert(slot / height) * tall * part.stride;
                    let matrix = NanoPlace { rows: tall, ..part };
                    let row = &x[slot / picks * width..][..width];
                    truth[slot * tall..][..tall].copy_from_slice(&wanted(
                        matrix,
                        &stored[first..][..tall * part.stride],
                        row,
                        false,
                    ));
                }
                let list_words = list;
                let list = held(device, &super::words(list_words.clone())).expect("a list");
                let split = matches!(form, CodedForm::Split { .. });
                let banded = CodedRows::halves(part, 8 * tiles);
                let mut bands = float_bytes(&x);
                let behind = bands.len();
                bands.resize(behind + banded.bytes(), 0);
                let mut bands = held(device, &bands).expect("codes");
                if split {
                    let across = NanoCoded::banded_groups(width) as u32;
                    let grid =
                        held(device, &super::words([across, tiles as u32, 1])).expect("a grid");
                    let list = (&list, 0, tiles, picks);
                    let job = own.banded(part, &mut bands, (0, behind), list, (&grid, 0));
                    device.run(&[job.expect("codes")]).expect("it runs");
                }
                for answer in leaves(form, tiles, slots) {
                    // the rows whose codes it leaves, as they lie
                    let left = match answer {
                        CodedAnswer::Codes(_) if split => {
                            let rows = list_words.chunks(TILE_WORDS).flat_map(|tile| &tile[2..]);
                            rows.map(|&slot| slot as usize).collect()
                        }
                        CodedAnswer::Codes(_) => (0..slots).collect::<Vec<_>>(),
                        _ => Vec::new(),
                    };
                    let bytes = match answer {
                        CodedAnswer::Codes(lay) => lay.bytes(),
                        _ => slots * tall * 4,
                    };
                    let mut y = held(device, &vec![0; bytes]).expect("answers");
                    for &(skips, form) in &launches {
                        let from = CodedInputs::Jobs {
                            list: &list,
                            first: 0,
                            tiles,
                            picks,
                            slots,
                            skips,
                            grid: None,
                        };
                        let job = own.answer(
                            form,
                            UnitMatrix {
                                part,
                                arena: &arena,
                                book: books.book(code),
                            },
                            reads(form, (&whole, at), (&bands, behind)),
                            MetalViewMut::new(&mut y, 0, bytes).expect("a view"),
                            from,
                            answer,
                        );
                        device.run(&[job.expect("jobs")]).expect("it runs");
                    }
                    let what = format!(
                        "{launches:?} of type {code}, {width} by {tall}, {picks} to a row, {answer:?}"
                    );
                    let CodedAnswer::Codes(lay) = answer else {
                        assert!(same(&floats(y.as_bytes()), &truth), "{what}");
                        continue;
                    };
                    let active = left.iter().flat_map(|slot| &truth[slot * tall..][..tall]);
                    let active = active.map(|&sum| clipped(sum)).collect::<Vec<_>>();
                    let (codes, at) = coded(device, &own, &active, left.len(), lay);
                    assert!(y.as_bytes() == &codes.as_bytes()[at..][..bytes], "{what}");
                }
            }
        }
    }
}
