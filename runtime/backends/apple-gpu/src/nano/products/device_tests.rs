// =============================================================================
// File: nano/products/device_tests.rs
// Description: The forms of NemoChonk Nano's products for a few rows by plain values, timed beside one another on the
//              matrices of the original release and held to one another's bits.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu nano::products::device_tests -- --ignored --nocapture
// =============================================================================

use std::io::{Read, Seek, SeekFrom};

use super::*;
use crate::device_tests::open;
use crate::nano::units::{Draw, held, stride};
use crate::nano_price::{BANDED, COLUMNS};

/// The release's own matrices a decode step multiplies one row by, and how many copies of each a timed command buffer
/// reads behind one another. A step reads a matrix once, so the copies are more than the device's caches hold.
const ASKED: [(&str, usize); 7] = [
    ("output.weight", 1),
    ("layers.0.attention.wk.weight", 16),
    ("layers.0.attention.wq.weight", 48),
    ("layers.0.attention.wo.weight", 96),
    ("layers.0.attention.w_decay.weight", 2048),
    ("layers.12.attention.indexer.wq_b.weight", 256),
    ("layers.12.routed_expert_up_proj.weight", 192),
];

/// A BF16 matrix of the release as its file stores it.
fn stored(name: &str) -> (NanoPlace, Vec<u8>) {
    let path = std::path::PathBuf::from(tenta_test_models::path("whole/release"));
    for entry in std::fs::read_dir(&path).expect("the release's directory") {
        let path = entry.expect("an entry").path();
        if path.extension().is_none_or(|own| own != "safetensors") {
            continue;
        }
        let mut file = std::fs::File::open(&path).expect("a shard");
        let mut long = [0; 8];
        file.read_exact(&mut long).expect("the header's length");
        let long = u64::from_le_bytes(long);
        let mut header = vec![0; long as usize];
        file.read_exact(&mut header).expect("the header");
        let header = String::from_utf8(header).expect("the header's text");
        let Some((_, own)) = header.split_once(&format!("\"{name}\":{{")) else {
            continue;
        };
        let own = own.split_once('}').expect("a tensor's entry").0;
        assert!(own.contains("BF16"), "{name}: {own}");
        let pair = |key: &str| -> [u64; 2] {
            let list = own.split_once(key).expect("a key").1;
            let list = list.split_once('[').expect("a list").1;
            let list = list.split_once(']').expect("its end").0;
            let list = list.split(',').map(|n| n.trim().parse().expect("a number"));
            list.collect::<Vec<_>>().try_into().expect("two numbers")
        };
        let [rows, width] = pair("\"shape\"").map(|n| n as usize);
        let [from, to] = pair("\"data_offsets\"");
        let mut bytes = vec![0; (to - from) as usize];
        file.seek(SeekFrom::Start(8 + long + from)).expect("a seek");
        file.read_exact(&mut bytes).expect("the tensor");
        let part = NanoPlace {
            at: 0,
            code: 30,
            width,
            rows,
            stride: stride(30, width),
        };
        assert_eq!(part.bytes(), bytes.len());
        return (part, bytes);
    }
    panic!("{name} is in no shard");
}

/// A form that could answer some rows, and how many rounds of the plain kernel's loop are unrolled.
type Tried = (Form, usize);

/// Times `forms`, in turns, on `rows` input rows by every matrix of [`ASKED`]. Each answers the first one's bits.
fn beside_one_another(device: &MetalDevice, rows: usize, forms: &[Tried]) {
    const ROUNDS: usize = 12;
    let source = include_str!("../../nano_tiles.metal");
    let counted = "unroll_count(6)";
    assert_eq!(source.matches(counted).count(), 1);
    let pipelines = forms.iter().map(|&(form, unroll)| {
        let source = source.replace(counted, &format!("unroll_count({unroll})"));
        let library = device.compile(&source).expect("the kernels");
        let constants = [30, form.rows as u32, form.inputs as u32, 0];
        let own = device.pipeline_with(&library, form.function(), &constants);
        own.expect("a pipeline")
    });
    let pipelines = pipelines.collect::<Vec<_>>();
    let mut draw = Draw::new();
    for (name, launches) in ASKED {
        let (part, bytes) = stored(name);
        let arena = held(device, &bytes.repeat(launches)).expect("the matrix");
        let values = draw.halves(rows.next_multiple_of(WIDEST) * part.width);
        let values = values.into_iter().flat_map(|x| (x * 1.1).to_le_bytes());
        let x = held(device, &values.collect::<Vec<_>>()).expect("the rows");
        let units = part.width / 256;
        let stated = [units, part.stride / units, part.rows, 0];
        let stated = [&stated[..], &[part.bytes(), part.rows, rows, 0, 1, 0]].concat();
        let words = crate::nano::words(stated.into_iter().map(|word| word as u32));
        let copy = |own| MetalView::new(&arena, own * part.bytes(), part.bytes());
        let mut spent = vec![Vec::new(); forms.len()];
        let mut wanted = None;
        for round in 0..ROUNDS {
            for turn in 0..forms.len() {
                let at = (turn + round) % forms.len();
                let form = forms[at].0;
                let mut answers = (0..launches)
                    .map(|_| device.allocate(rows * part.rows * 4).expect("the answer"))
                    .collect::<Vec<_>>();
                let jobs = answers.iter_mut().enumerate().map(|(own, y)| {
                    let bindings = vec![
                        MetalBinding::ReadAt(copy(own).expect("a copy")),
                        MetalBinding::Read(&x),
                        MetalBinding::Write(y),
                        MetalBinding::Inline(words.clone()),
                    ];
                    let tiles = rows.div_ceil(form.inputs);
                    let grid = [part.rows.div_ceil(form.tall()), tiles, 1];
                    let threads = [form.threads(), 1, 1];
                    MetalDispatch::checked(&pipelines[at], bindings, grid, threads)
                });
                let jobs = jobs.collect::<Vec<_>>();
                let report = device.run(&jobs).expect("it runs");
                drop(jobs);
                spent[at].push(report.gpu_seconds / launches as f64);
                let own = answers.pop().expect("an answer").as_bytes().to_vec();
                let wanted = wanted.get_or_insert_with(|| own.clone());
                assert!(own == *wanted, "{name}: {:?} has other bits", forms[at]);
            }
        }
        for (&(form, unroll), mut spent) in forms.iter().zip(spent) {
            spent.sort_by(f64::total_cmp);
            let middle = spent[ROUNDS / 2];
            eprintln!(
                "NANOFORM rows={rows} {name} {}x{} {:?} {} by {} unrolled {unroll}: median {:.2} us, least {:.2}, {:.0} GB/s",
                part.rows,
                part.width,
                form.kernel,
                form.rows,
                form.inputs,
                middle * 1e6,
                spent[0] * 1e6,
                part.bytes() as f64 / middle / 1e9
            );
        }
    }
}

/// **What one row by the release's BF16 matrices costs in each form** (diagnostic, prints `NANOFORM`): the plain
/// kernel by one and three input rows, its rounds unrolled by several counts, and the kernels of packed types.
#[test]
#[ignore = "a diagnostic: opens the Apple GPU and reads the original NemoChonk Nano release; run it alone"]
fn what_one_row_by_the_releases_matrices_costs() {
    let Some(opened) = open() else { return };
    let [three, two, one] = [3, 2, 1].map(Form::plain);
    let [pair, four] = [2, 4].map(Form::block);
    let forms = [
        (three, 6),
        (two, 6),
        (one, 6),
        (one, 12),
        (Form::ROW, 6),
        (pair, 6),
        (four, 6),
        (Form::shared(1), 6),
    ];
    beside_one_another(&opened.device, 1, &forms);
}

/// The same of two, three and four rows, the decode rows of as many clients.
#[test]
#[ignore = "a diagnostic: opens the Apple GPU and reads the original NemoChonk Nano release; run it alone"]
fn what_a_few_rows_by_the_releases_matrices_cost() {
    let Some(opened) = open() else { return };
    for rows in 2..=4 {
        let own = Form::of_rows(30, rows);
        let tried = [
            Form::plain(rows),
            Form::plain(4),
            Form::shared(rows),
            Form::MATRIX,
        ];
        let mut forms = vec![(own, 6)];
        for form in tried {
            if !forms.contains(&(form, 6)) {
                forms.push((form, 6));
            }
        }
        beside_one_another(&opened.device, rows, &forms);
    }
}

/// **What a decode row's ten expert jobs cost in each form** (diagnostic, prints `NANOFORM`), a tile a job, over drawn
/// banks as large as the release's: another ten experts a launch, more than the device's caches hold.
#[test]
#[ignore = "a diagnostic: opens the Apple GPU; run it alone"]
fn what_a_rows_expert_jobs_cost() {
    const ROUNDS: usize = 12;
    const LAUNCHES: usize = 48;
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let source = include_str!("../../nano_tiles.metal");
    let counted = "nano_ahead = 4;";
    assert_eq!(source.matches(counted).count(), 1);
    let mut draw = Draw::new();
    let up = [1, 2, 3, 4, 6].map(|own| (BANDED, 768, 4096, ROUTE_PICKS, own));
    let down = [1, 2, 3, 4, 6].map(|own| (COLUMNS, 4096, 768, 1, own));
    for (code, width, tall, picks, shared) in up.into_iter().chain(down) {
        let part = NanoPlace {
            at: 0,
            code,
            width,
            rows: EXPERTS * tall,
            stride: stride(code, width),
        };
        let mut forms = vec![(Form::shared(shared), 4), (Form::MATRIX, 4)];
        if shared == 1 {
            forms.extend([Form::JOB, Form::ROW, Form::block(4)].map(|form| (form, 4)));
        }
        if code == COLUMNS && shared == 1 {
            forms.extend([1, 2, 4, 8].map(|own| (Form::LINES, own)));
        }
        let pipelines = forms.iter().map(|(form, ahead)| {
            let source = source.replace(counted, &format!("nano_ahead = {ahead};"));
            let library = device.compile(&source).expect("the kernels");
            let constants = [code, form.rows as u32, form.inputs as u32, 1];
            let own = device.pipeline_with(&library, form.function(), &constants);
            own.expect("a pipeline")
        });
        let pipelines = pipelines.collect::<Vec<_>>();
        let bank = held(device, &draw.weights(part)).expect("the bank");
        let slots = ROUTE_PICKS * shared;
        let values = draw.halves(slots * width).into_iter();
        let values = values.flat_map(|x| (x * 1.1).to_le_bytes());
        let x = held(device, &values.collect::<Vec<_>>()).expect("the rows");
        // the experts in an order no neighbour predicts
        let tiles = (0..LAUNCHES * ROUTE_PICKS).flat_map(|job| {
            let expert = (job * 181 % EXPERTS) as u32;
            let mut tile = [0; TILE_WORDS];
            tile[..2].copy_from_slice(&[expert, shared as u32]);
            for (at, slot) in tile[2..].iter_mut().enumerate() {
                *slot = (job % ROUTE_PICKS + ROUTE_PICKS * at.min(shared - 1)) as u32;
            }
            tile
        });
        let list = held(device, &crate::nano::words(tiles)).expect("the list");
        let units = width / 256;
        let words = (0..LAUNCHES).map(|own| {
            let stated = [
                units,
                part.stride / units,
                tall,
                0,
                tall * part.stride,
                tall,
            ];
            let stated = [&stated[..], &[0, own * ROUTE_PICKS, picks, 0]].concat();
            crate::nano::words(stated.into_iter().map(|word| word as u32))
        });
        let words = words.collect::<Vec<_>>();
        let mut spent = vec![Vec::new(); forms.len()];
        let mut wanted = None;
        for round in 0..ROUNDS {
            for turn in 0..forms.len() {
                let at = (turn + round) % forms.len();
                let form = forms[at].0;
                let mut answers = (0..LAUNCHES)
                    .map(|_| device.allocate(slots * tall * 4).expect("the answer"))
                    .collect::<Vec<_>>();
                let jobs = answers.iter_mut().zip(&words).map(|(y, words)| {
                    let bindings = vec![
                        MetalBinding::Read(&bank),
                        MetalBinding::Read(&x),
                        MetalBinding::Write(y),
                        MetalBinding::Inline(words.clone()),
                        MetalBinding::Read(&list),
                    ];
                    let grid = [tall.div_ceil(form.tall()), ROUTE_PICKS, 1];
                    MetalDispatch::checked(&pipelines[at], bindings, grid, [form.threads(), 1, 1])
                });
                let jobs = jobs.collect::<Vec<_>>();
                let report = device.run(&jobs).expect("it runs");
                drop(jobs);
                spent[at].push(report.gpu_seconds / LAUNCHES as f64);
                let own = answers.pop().expect("an answer").as_bytes().to_vec();
                let wanted = wanted.get_or_insert_with(|| own.clone());
                assert!(own == *wanted, "{code}: {form:?} has other bits");
            }
        }
        for ((form, ahead), mut spent) in forms.into_iter().zip(spent) {
            spent.sort_by(f64::total_cmp);
            let (middle, read) = (spent[ROUNDS / 2], ROUTE_PICKS * tall * part.stride);
            eprintln!(
                "NANOFORM experts type={code} {tall}x{width} jobs={shared} {:?} {} by {} ahead {ahead}: median {:.2} us, least {:.2}, {:.0} GB/s",
                form.kernel,
                form.rows,
                form.inputs,
                middle * 1e6,
                spent[0] * 1e6,
                read as f64 / middle / 1e9
            );
        }
    }
}

/// **A job of a bank turned by columns keeps the bits [`Form::JOB`] gives it**, alone and in a tile of two to eight: for
/// every scale byte, the one of 2^-127 and the one of no number among them, every code, inputs of nothing and inputs so
/// small or large that answers leave the normal numbers, and the model's first and last expert.
///
/// **Mutations caught:** scale the rows 4 to 7 by the bytes of 0 to 3, add a block's columns behind those of the next.
#[test]
#[ignore = "opens the Apple GPU"]
fn a_job_of_a_bank_by_columns_keeps_the_bits_of_the_form_before() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let (width, tall) = (512, 768);
    let part = NanoPlace {
        at: 0,
        code: COLUMNS,
        width,
        rows: EXPERTS * tall,
        stride: stride(COLUMNS, width),
    };
    let mut draw = Draw::new();
    let mut bank = draw.weights(part);
    // a band's block is its codes and then a scale byte a row: a row has one byte all along or, every fourth, any
    for (block, own) in bank.as_chunks_mut::<{ 64 * 17 }>().0.iter_mut().enumerate() {
        let band = block / (width / 32);
        for (row, scale) in own[1024..].iter_mut().enumerate() {
            let any = draw.next() as u8;
            *scale = if row % 4 == 3 {
                any
            } else {
                (64 * band + row) as u8
            };
        }
    }
    let bank = held(device, &bank).expect("the bank");
    let slots = RECORD;
    let mut values = draw.halves(slots * width);
    for (at, value) in values.iter_mut().enumerate() {
        *value *= match at / width {
            0 | 4 => 1.1,
            1 | 5 => 1.1 * 2f32.powi(100),
            2 | 6 => 1.1 * 2f32.powi(-100),
            _ => 0.,
        };
        if draw.next().is_multiple_of(3) {
            *value = 0.;
        }
    }
    let values = values.into_iter().flat_map(f32::to_le_bytes);
    let x = held(device, &values.collect::<Vec<_>>()).expect("the rows");
    let tiles = NanoTiles::compile(device, &[(part, true)]).expect("the kernels");
    let library = device.compile(include_str!("../../nano_tiles.metal"));
    let library = library.expect("the kernels");
    let before = Form::JOB;
    let constants = [COLUMNS, before.rows as u32, before.inputs as u32, 1];
    let before = device.pipeline_with(&library, before.function(), &constants);
    let before = before.expect("a pipeline");
    for expert in [0, 1, 300, EXPERTS - 1] {
        let single = (0..slots).flat_map(|slot| {
            let mut tile = [slot as u32; TILE_WORDS];
            tile[..2].copy_from_slice(&[expert as u32, 1]);
            tile
        });
        let single = held(device, &crate::nano::words(single)).expect("the list");
        let answers = |job: &dyn Fn(MetalViewMut<'_>)| {
            let mut y = held(device, &vec![0xaa; slots * tall * 4]).expect("the answers");
            let bytes = y.byte_len();
            job(MetalViewMut::new(&mut y, 0, bytes).expect("a view"));
            let words = y.as_bytes().as_chunks::<4>().0.iter();
            let words = words.map(|&word| f32::from_le_bytes(word));
            words.collect::<Vec<_>>()
        };
        let row = || MetalView::new(&x, 0, x.byte_len()).expect("a view");
        let wanted = answers(&|y| {
            let grid = [tall.div_ceil(Form::JOB.tall()), slots, 1];
            let units = width / 256;
            let stated = [
                units,
                part.stride / units,
                tall,
                0,
                tall * part.stride,
                tall,
            ];
            let stated = [&stated[..], &[0, 0, 1, 0]].concat();
            let words = crate::nano::words(stated.into_iter().map(|word| word as u32));
            let bindings = vec![
                MetalBinding::Read(&bank),
                MetalBinding::ReadAt(row()),
                MetalBinding::WriteAt(y),
                MetalBinding::Inline(words),
                MetalBinding::Read(&single),
            ];
            let job = MetalDispatch::checked(&before, bindings, grid, [32, 1, 1]);
            device.run(&[job]).expect("it runs");
        });
        let holds = |kind: fn(&f32) -> bool| wanted.iter().any(kind);
        assert!(holds(|own| own.is_nan()) && holds(|own| own.is_normal()));
        assert!(holds(|own| *own == 0.) && wanted.iter().all(|own| own.to_bits() != 0xaaaa_aaaa));
        for jobs in 1..=RECORD {
            let own = answers(&|y| {
                let mut list = Vec::new();
                for first in (0..slots).step_by(jobs) {
                    let count = jobs.min(slots - first);
                    list.extend([expert as u32, count as u32]);
                    list.extend((0..RECORD).map(|at| (first + at.min(count - 1)) as u32));
                }
                let run = Run {
                    height: jobs,
                    first: 0,
                    tiles: list.len() / TILE_WORDS,
                };
                let list = held(device, &crate::nano::words(list)).expect("the list");
                let from = Inputs::Jobs {
                    list: &list,
                    run,
                    picks: 1,
                    slots,
                    grid: None,
                };
                let job = tiles.product(part, &bank, (row(), y), from, false);
                device.run(&[job.expect("a dispatch")]).expect("it runs");
            });
            for (at, (own, wanted)) in own.iter().zip(&wanted).enumerate() {
                let same = own.to_bits() == wanted.to_bits() || own.is_nan() && wanted.is_nan();
                assert!(
                    same,
                    "expert {expert}, tiles of {jobs}, job {}, row {}: {own:e}, not {wanted:e}",
                    at / tall,
                    at % tall
                );
            }
        }
    }
}

/// What the device makes of a BF16 weight below the normal numbers, by every form of a few rows (diagnostic).
#[test]
#[ignore = "a diagnostic: opens the Apple GPU"]
fn what_becomes_of_a_subnormal_weight() {
    let Some(opened) = open() else { return };
    let device = &opened.device;
    let part = NanoPlace {
        at: 0,
        code: 30,
        width: 256,
        rows: 16,
        stride: 512,
    };
    let weights = (0..16 * 256).map(|at| if at % 256 == 5 { 0x0040_u16 } else { 0 });
    let arena = held(
        device,
        &weights.flat_map(u16::to_le_bytes).collect::<Vec<_>>(),
    );
    let arena = arena.expect("the matrix");
    let x = (0..16 * 256).flat_map(|_| 2f32.powi(100).to_le_bytes());
    let x = held(device, &x.collect::<Vec<_>>()).expect("the rows");
    let tiles = NanoTiles::compile(device, &[(part, false)]).expect("the kernels");
    for rows in [1, 2, 3, 4, 5, 16] {
        let mut y = device.allocate(rows * 64).expect("the answers");
        let sides = (
            MetalView::new(&x, 0, x.byte_len()).expect("a view"),
            MetalViewMut::new(&mut y, 0, rows * 64).expect("a view"),
        );
        let job = tiles.product(part, &arena, sides, Inputs::Rows(rows), false);
        device.run(&[job.expect("a dispatch")]).expect("it runs");
        let own = f32::from_le_bytes(y.as_bytes()[..4].try_into().expect("a float"));
        let wanted = f32::from_bits(0x0040 << 16) * 2f32.powi(100);
        eprintln!("NANOSUB rows={rows}: {own:e}, the definition {wanted:e}");
    }
}
