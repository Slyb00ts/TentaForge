// =============================================================================
// File: sampled_pick.rs
// Description: The sampled pick kernel on a card (ABI 45, group 42): `sampled_pick_f32` against the one definition,
//              `SampledPickRepr::of_row`, bit for bit. Vocabulary-wide rows of every adversarial shape under many
//              parameter sets and counters, and a row's pick the same alone, in reverse order and beside other rows;
//              the soft-cap (ABI 71) the bits of `tenta_numerics::tenta_soft_cap`, and a capped pick the capped row's.
//              Ignored by default (a GPU process); run with `--ignored`, one test at a time, on one card.
// Example: CUDA_VISIBLE_DEVICES=<card> cargo test -p tenta-backend-nvidia --test sampled_pick -- --ignored --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

#[path = "support/pick_rows.rs"]
mod pick_rows;

use pick_rows::{Xorshift, parameter_sets, rows_of};
use tenta_backend_nvidia::driver::{Arg, Driver, Function};
use tenta_backend_nvidia::emitter::kernels::sampled_pick::{
    PARAMS_BYTES, SAMPLED_RECORD_BYTES, launch_config, params_record, sampled_pick_f32,
    sampled_soft_cap_f32, soft_cap_launch_config,
};
use tenta_backend_nvidia::kernel::Target;
use tenta_device::plugin::repr::{SampledPickRepr, SamplingParamsRepr};

/// The pick and the soft-cap pass the picker launches before it where a record carries a cap.
struct Kernels {
    pick: Function,
    cap: Function,
    _modules: [std::sync::Arc<tenta_backend_nvidia::driver::LoadedModule>; 2],
}

fn function_for(card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>) -> Kernels {
    let target = match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 9) => Target::Sm89,
        _ => Target::Sm86,
    };
    let kernel = sampled_pick_f32(target).expect("kernel");
    let module = card.load_ptx(kernel.image.text()).expect("module loads");
    let cap = sampled_soft_cap_f32(target).expect("kernel");
    let cap_module = card.load_ptx(cap.image.text()).expect("module loads");
    Kernels {
        pick: module.function(&kernel.descriptor.name).expect("entry"),
        cap: cap_module.function(&cap.descriptor.name).expect("entry"),
        _modules: [module, cap_module],
    }
}

/// One launch as the picker makes it: the soft-cap pass over the capped records' rows where any record carries a cap,
/// then block `b` picks row `jobs[b].0` of `logits` under `jobs[b].1`.
fn launch(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    kernels: &Kernels,
    logits: &tenta_backend_nvidia::driver::DeviceBuffer,
    width: usize,
    jobs: &[(u32, SamplingParamsRepr)],
) -> Vec<SampledPickRepr> {
    let params = card.alloc(jobs.len() * PARAMS_BYTES).unwrap();
    params
        .write(
            &jobs
                .iter()
                .flat_map(|(row, entry)| params_record(entry, *row))
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let out = card.alloc(jobs.len() * SAMPLED_RECORD_BYTES).unwrap();
    out.fill(0xee).unwrap();
    if jobs.iter().any(|(_, entry)| entry.soft_cap != 0.0) {
        let config = soft_cap_launch_config(jobs.len() as u32, width as u32).unwrap();
        kernels
            .cap
            .launch(
                config.grid,
                config.block,
                0,
                &[Arg::Ptr(logits), Arg::Ptr(&params), Arg::U32(width as u32)],
                None,
            )
            .expect("launch");
    }
    let config = launch_config(jobs.len() as u32).unwrap();
    kernels
        .pick
        .launch(
            config.grid,
            config.block,
            0,
            &[
                Arg::Ptr(logits),
                Arg::Ptr(&params),
                Arg::Ptr(&out),
                Arg::U32(width as u32),
            ],
            None,
        )
        .expect("launch");
    card.synchronize().expect("synchronize");
    let mut bytes = vec![0u8; jobs.len() * SAMPLED_RECORD_BYTES];
    out.read(&mut bytes).unwrap();
    bytes
        .as_chunks::<SAMPLED_RECORD_BYTES>()
        .0
        .iter()
        .map(|record| {
            let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
            SampledPickRepr {
                token: word(0),
                candidates: word(4),
                draws: word(8),
                reserved: word(12),
            }
        })
        .collect()
}

fn upload(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    rows: &[Vec<f32>],
) -> tenta_backend_nvidia::driver::DeviceBuffer {
    let flat: Vec<u8> = rows
        .iter()
        .flat_map(|row| row.iter().flat_map(|value| value.to_le_bytes()))
        .collect();
    let buffer = card.alloc(flat.len()).unwrap();
    buffer.write(&flat).unwrap();
    buffer
}

#[test]
#[ignore = "opens card 0 of CUDA_VISIBLE_DEVICES"]
fn the_sampled_pick_kernel_answers_of_row() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let function = function_for(&card);
    let mut rng = Xorshift(0x5eed_0bad_cafe_f00d);
    let (mut checked, mut kept_first, mut later, mut peak_after_all, mut none) = (0, 0, 0, 0, 0);
    for width in [
        17usize, 255, 256, 257, 1_000, 4_099, 65_537, 248_320, 262_144,
    ] {
        let rows = rows_of(width, &mut rng);
        let sets = parameter_sets(&mut rng);
        let logits = upload(&card, &rows);
        let jobs: Vec<(u32, SamplingParamsRepr)> = (0..rows.len() as u32)
            .flat_map(|row| sets.iter().map(move |entry| (row, *entry)))
            .collect();
        let got = launch(&card, &function, &logits, width, &jobs);
        for ((row, entry), record) in jobs.iter().zip(&got) {
            let want = SampledPickRepr::of_row(&rows[*row as usize], entry);
            assert_eq!(
                *record, want,
                "width {width} row {row} under {entry:?}: card {record:?}, definition {want:?}"
            );
            checked += 1;
            match want.draws {
                0 => none += 1,
                1 => kept_first += 1,
                33 => peak_after_all += 1,
                _ => later += 1,
            }
        }
        println!("width {width}: {} picks equal", jobs.len());
    }
    println!(
        "{checked} picks equal: {kept_first} kept at the first draw, {later} after a refusal, {peak_after_all} the peak after every draw, {none} no token"
    );
    // a refused draw narrows the eligible set to the elements ranked before it, so the peak after every draw is out of
    // reach in practice; the rounds of a refusal are what the picks above exercise
    assert!(kept_first > 100 && later > 20 && none > 20);
}

#[test]
#[ignore = "opens card 0 of CUDA_VISIBLE_DEVICES"]
fn a_rows_sampled_pick_is_the_same_alone_and_beside_other_rows() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let function = function_for(&card);
    let mut rng = Xorshift(0x1234_5678_9abc_def1);
    let width = 248_320usize;
    let rows: Vec<Vec<f32>> = rows_of(width, &mut rng).into_iter().take(8).collect();
    let logits = upload(&card, &rows);
    let sets = parameter_sets(&mut rng);
    // 64 jobs, each its own row and parameters
    let jobs: Vec<(u32, SamplingParamsRepr)> = (0..64)
        .map(|i| ((i % rows.len()) as u32, sets[i % sets.len()]))
        .map(|(row, mut entry)| {
            entry.seed = rng.next();
            entry.position = rng.next() >> 20;
            (row, entry)
        })
        .collect();
    let together = launch(&card, &function, &logits, width, &jobs);
    let reversed_jobs: Vec<_> = jobs.iter().rev().copied().collect();
    let mut reversed = launch(&card, &function, &logits, width, &reversed_jobs);
    reversed.reverse();
    assert_eq!(together, reversed, "the order of the blocks moved a pick");
    for (at, job) in jobs.iter().enumerate() {
        let alone = launch(&card, &function, &logits, width, std::slice::from_ref(job));
        assert_eq!(
            alone[0], together[at],
            "job {at} alone differs from beside others"
        );
        let want = SampledPickRepr::of_row(&rows[job.0 as usize], &job.1);
        assert_eq!(together[at], want, "job {at} differs from the definition");
    }
}

#[test]
#[ignore = "opens card 0 of CUDA_VISIBLE_DEVICES"]
fn the_answered_tokens_follow_the_nucleus() {
    // One row, 4,096 counters: the answered tokens are distributed by weight over the nucleus (the definition's
    // own guarantee), so every drawn token is inside it and the heavy tokens are drawn in proportion.
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let function = function_for(&card);
    let mut rng = Xorshift(0x00dd_ba11_5eed_1234);
    let width = 4_099usize;
    let mut row: Vec<f32> = (0..width).map(|_| rng.unit() * 2.0 - 1.0).collect();
    for (at, value) in [3.0f32, 2.5, 2.0, 1.5].iter().enumerate() {
        row[at * 1000] = *value;
    }
    let logits = upload(&card, std::slice::from_ref(&row));
    let base = SamplingParamsRepr {
        temperature: 1.0,
        top_p: 0.9,
        top_k: 0,
        soft_cap: 0.0,
        seed: 77,
        position: 0,
    };
    let jobs: Vec<(u32, SamplingParamsRepr)> = (0..4096u64)
        .map(|counter| {
            let mut entry = base;
            entry.position = counter;
            (0, entry)
        })
        .collect();
    let got = launch(&card, &function, &logits, width, &jobs);
    let mut heavy = [0u32; 4];
    for (job, record) in jobs.iter().zip(&got) {
        assert_eq!(*record, SampledPickRepr::of_row(&row, &job.1));
        if let Some(at) = (0..4).find(|at| record.token as usize == at * 1000) {
            heavy[at] += 1;
        }
    }
    println!("heavy tokens drawn: {heavy:?}");
    assert!(heavy[0] > heavy[1] && heavy[1] > heavy[2] && heavy[2] > heavy[3]);
}

/// Reads a whole logits buffer back as `f32`s.
fn download(logits: &tenta_backend_nvidia::driver::DeviceBuffer, count: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; count * 4];
    logits.read(&mut bytes).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

/// **The card's soft-cap is `tenta_numerics::tenta_soft_cap`, bit for bit** (ABI 71, `tenta-soft-cap` v2): every 251st
/// binary32 bit pattern (17,111,424 values: NaNs of many payloads, both infinities, both zeros, subnormals) and, for each
/// cap, the quotient's edges (`2^-12`, 0.625, 9.5 times the cap and the values a few ulps around them), under caps of 30,
/// 4, 0.5 and 0.001; `sampled_soft_cap_f32` caps each record's row in place, and the rows are read back.
#[test]
#[ignore = "opens card 0 of CUDA_VISIBLE_DEVICES"]
fn the_soft_cap_on_the_card_is_the_definitions_bits() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let function = function_for(&card);
    let mut sweep: Vec<f32> = (0..=u32::MAX / 251)
        .map(|n| f32::from_bits(n * 251))
        .collect();
    let specials = [
        0.0f32,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7F80_0001),
        f32::from_bits(0xFFC0_1234),
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::from_bits(0x007F_FFFF),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
    ];
    sweep.extend(specials);
    let width = 65_536usize;
    let mut differ_total = 0usize;
    for cap in [30.0f32, 4.0, 0.5, 0.001] {
        let mut values = sweep.clone();
        for edge in [
            tenta_numerics::TANH_F32_SMALL_BITS,
            tenta_numerics::TANH_F32_NEAR_BITS,
            tenta_numerics::TANH_F32_SATURATION_BITS,
        ] {
            let at = f32::from_bits(edge) * cap;
            let mut up = at;
            let mut down = at;
            for _ in 0..8 {
                values.extend([up, down, -up, -down]);
                up = up.next_up();
                down = down.next_down();
            }
        }
        values.resize(values.len().div_ceil(width) * width, 1.0);
        let rows = values.len() / width;
        let flat: Vec<u8> = values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect();
        let logits = card.alloc(flat.len()).unwrap();
        logits.write(&flat).unwrap();
        let params = SamplingParamsRepr {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            soft_cap: cap,
            seed: 1,
            position: 0,
        };
        let jobs: Vec<(u32, SamplingParamsRepr)> =
            (0..rows as u32).map(|row| (row, params)).collect();
        launch(&card, &function, &logits, width, &jobs);
        let got = download(&logits, values.len());
        let mut differ = 0usize;
        for (value, card_value) in values.iter().zip(&got) {
            let want = tenta_numerics::tenta_soft_cap(*value, cap);
            if want.to_bits() != card_value.to_bits() {
                if differ < 8 {
                    println!(
                        "cap {cap}: x {:#010x} card {:#010x} definition {:#010x}",
                        value.to_bits(),
                        card_value.to_bits(),
                        want.to_bits()
                    );
                }
                differ += 1;
            }
        }
        println!(
            "cap {cap}: {} values over {rows} rows, {differ} differ",
            values.len()
        );
        differ_total += differ;
    }
    assert_eq!(differ_total, 0, "the card's soft-cap moved values");
}

/// **A capped sampled pick on the card is the draw of the capped row** (ABI 71): each record its own copy of a row,
/// under caps of 30, 4 and 0.5 and many temperatures, nucleus masses, top-k bounds and counters, answers
/// `SampledPickRepr::of_row` of the raw row under the capped parameters (which reads the capped row); the cap moves some
/// draws; an uncapped record in the same launch reads and leaves its row bit for bit.
#[test]
#[ignore = "opens card 0 of CUDA_VISIBLE_DEVICES"]
fn a_capped_sampled_pick_is_the_draw_of_the_capped_row() {
    let driver = Driver::load().expect("libcuda loads");
    let card = driver.open(0).expect("open");
    let function = function_for(&card);
    let mut rng = Xorshift(0x50f7_ca95_0bad_5eed);
    let (mut checked, mut moved) = (0usize, 0usize);
    for width in [257usize, 4_099, 65_537, 262_144] {
        // the rows of every shape, and the model-shaped one stretched past the caps
        let mut base = rows_of(width, &mut rng);
        base[0] = base[0].iter().map(|value| value * 4.0).collect();
        let sets = parameter_sets(&mut rng);
        let caps = [30.0f32, 4.0, 0.5, 0.0];
        let mut rows = Vec::new();
        let mut jobs = Vec::new();
        for (at, row) in base.iter().enumerate() {
            for (c, cap) in caps.iter().enumerate() {
                let mut entry = sets[(at * caps.len() + c) % sets.len()];
                entry.soft_cap = *cap;
                jobs.push((rows.len() as u32, entry, at));
                rows.push(row.clone());
            }
        }
        let logits = upload(&card, &rows);
        let launched: Vec<(u32, SamplingParamsRepr)> =
            jobs.iter().map(|(row, entry, _)| (*row, *entry)).collect();
        let got = launch(&card, &function, &logits, width, &launched);
        let after = download(&logits, rows.len() * width);
        for ((row, entry, source), record) in jobs.iter().zip(&got) {
            let raw = &base[*source];
            let want = SampledPickRepr::of_row(raw, entry);
            assert_eq!(
                *record, want,
                "width {width} row {source} under {entry:?}: card {record:?}, definition {want:?}"
            );
            let held = &after[*row as usize * width..(*row as usize + 1) * width];
            if entry.soft_cap == 0.0 {
                assert!(
                    held.iter()
                        .zip(raw)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "an uncapped record's row moved"
                );
            } else {
                let uncapped = SampledPickRepr::of_row(
                    raw,
                    &SamplingParamsRepr {
                        soft_cap: 0.0,
                        ..*entry
                    },
                );
                moved += usize::from(uncapped != want);
            }
            checked += 1;
        }
        println!("width {width}: {} picks equal", jobs.len());
    }
    println!("{checked} picks equal, the cap moved {moved} capped draws");
    assert!(moved > 10, "the cap moved too few draws to be seen");
}
