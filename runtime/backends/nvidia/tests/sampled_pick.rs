// =============================================================================
// File: sampled_pick.rs
// Description: The sampled pick kernel on a card (ABI 45, group 42): `sampled_pick_f32` against the one definition,
//              `SampledPickRepr::of_row`, bit for bit. Vocabulary-wide rows of every adversarial shape under many
//              parameter sets and counters, and a row's pick the same alone, in reverse order and beside other rows.
//              Ignored by default (a GPU process); run with `--ignored`, one test at a time, on one card.
// Example: CUDA_VISIBLE_DEVICES=<card> cargo test -p tenta-backend-nvidia --test sampled_pick -- --ignored --test-threads=1
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use tenta_backend_nvidia::driver::{Arg, Driver, Function};
use tenta_backend_nvidia::emitter::kernels::sampled_pick::{
    PARAMS_BYTES, SAMPLED_RECORD_BYTES, launch_config, params_record, sampled_pick_f32,
};
use tenta_backend_nvidia::kernel::Target;
use tenta_device::plugin::repr::{SampledPickRepr, SamplingParamsRepr};

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn below(&mut self, bound: usize) -> usize {
        (self.next() % bound as u64) as usize
    }
}

/// Rows of one width, every shape the definition has a rule for.
fn rows_of(width: usize, rng: &mut Xorshift) -> Vec<Vec<f32>> {
    let mut rows = Vec::new();
    let normal = |rng: &mut Xorshift| {
        (0..width)
            .map(|_| (rng.unit() + rng.unit() + rng.unit() - 1.5) * 4.0)
            .collect::<Vec<f32>>()
    };
    // model-shaped: a bulk and a few strong tokens
    let mut shaped = normal(rng);
    for _ in 0..8 {
        let at = rng.below(width);
        shaped[at] = 9.0 + rng.unit() * 6.0;
    }
    rows.push(shaped);
    rows.push(vec![0.0; width]);
    rows.push(
        (0..width)
            .map(|_| (rng.unit() * 2.0 - 1.0) * 10.0)
            .collect(),
    );
    // a peak tied across lanes, warps and the row
    let mut tied = vec![-1.0f32; width];
    for at in [0, width / 7, width / 3, width / 2, width - 1] {
        tied[at.min(width - 1)] = 5.0;
    }
    rows.push(tied);
    // a long run of equal values straddling every top-k and mass boundary
    let mut run: Vec<f32> = (0..width).map(|_| rng.unit() * 1.5 - 4.0).collect();
    let length = 3000.min(width / 2).max(1);
    let start = rng.below(width - length + 1);
    run[start..start + length].fill(2.0);
    run[width / 2] = 3.0;
    rows.push(run);
    // signed zeros
    let mut zeros = vec![0.0f32; width];
    for (at, value) in zeros.iter_mut().enumerate() {
        if at % 3 == 0 {
            *value = -0.0;
        }
    }
    zeros[width / 2] = -1.0;
    rows.push(zeros);
    // subnormal values
    rows.push(
        (0..width)
            .map(|_| {
                f32::from_bits((rng.next() % 0x7f_ffff) as u32)
                    * if rng.next() & 1 == 0 { 1.0 } else { -1.0 }
            })
            .collect(),
    );
    // levels with negative infinity
    let mut levels = normal(rng);
    for value in levels.iter_mut() {
        if rng.next().is_multiple_of(3) {
            *value = f32::NEG_INFINITY;
        }
    }
    rows.push(levels);
    let mut nan = normal(rng);
    nan[rng.below(width)] = f32::NAN;
    rows.push(nan);
    let mut inf = normal(rng);
    inf[rng.below(width)] = f32::INFINITY;
    rows.push(inf);
    rows.push(vec![f32::NEG_INFINITY; width]);
    rows.push(vec![f32::NAN; width]);
    // a peak far above the rest: every other weight is zero
    let mut steep = vec![0.0f32; width];
    steep[rng.below(width)] = 100.0;
    rows.push(steep);
    // values on the weight floor at temperature one: (x - 0) * log2(e) near -31
    let mut floor: Vec<f32> = (0..width).map(|_| -21.4 - rng.unit() * 0.2).collect();
    floor[rng.below(width)] = 0.0;
    rows.push(floor);
    // magnitudes that overflow the difference
    let mut huge: Vec<f32> = (0..width)
        .map(|_| if rng.next() & 1 == 0 { 3.0e38 } else { -3.0e38 })
        .collect();
    huge[rng.below(width)] = 3.4e38;
    rows.push(huge);
    rows
}

fn parameter_sets(rng: &mut Xorshift) -> Vec<SamplingParamsRepr> {
    let shape = [
        (1.0f32, 0.95f32, 20u32),
        (0.7, 0.8, 20),
        (1.0, 1.0, 0),
        (0.1, 1.0, 0),
        (2.0, 0.5, 40),
        (1.0, 1e-6, 0),
        (1.0, 1.0, 1),
        (1.0, 0.9, 3),
        (0.5, 0.99, 2000),
        (1.3, 0.3, 5),
        (1.0, 1.0, 17),
        (0.003, 0.95, 0),
        (4.0, 0.999, 0),
        (1.0, 0.95, 1),
    ];
    shape
        .iter()
        .map(|&(temperature, top_p, top_k)| SamplingParamsRepr {
            temperature,
            top_p,
            top_k,
            soft_cap: 0.0,
            seed: rng.next(),
            position: rng.next() >> (rng.next() % 40),
        })
        .collect()
}

fn function_for(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
) -> (
    Function,
    std::sync::Arc<tenta_backend_nvidia::driver::LoadedModule>,
) {
    let target = match card.info().compute_capability {
        (12, 1) => Target::Sm121a,
        (8, 9) => Target::Sm89,
        _ => Target::Sm86,
    };
    let kernel = sampled_pick_f32(target).expect("kernel");
    let module = card.load_ptx(kernel.image.text()).expect("module loads");
    let function = module.function(&kernel.descriptor.name).expect("entry");
    (function, module)
}

/// One launch: block `b` picks row `jobs[b].0` of `logits` under `jobs[b].1`.
fn launch(
    card: &std::sync::Arc<tenta_backend_nvidia::driver::Card>,
    function: &Function,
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
    let config = launch_config(jobs.len() as u32).unwrap();
    function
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
    let (function, _module) = function_for(&card);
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
    let (function, _module) = function_for(&card);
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
    let (function, _module) = function_for(&card);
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
