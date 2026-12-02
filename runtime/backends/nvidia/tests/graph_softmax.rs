// =============================================================================
// File: graph_softmax.rs
// Description: The three Softmax kernels of the NVIDIA graph engine against the CPU oracle and against one another, bit for bit: a thread a row
//              (short rows), a block a row with the row in shared memory, and a block a row with the row in global memory (the parallel
//              maximum and the ordered sum that skips the rounds which cannot move it). Rows that walk every addition, rows whose rounds are
//              skipped, terms on both sides of the skip's bound, NaN, infinities, signed zeros and subnormals; a row alone against any batch.
//              Ignored by default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia --features nvidia
//          --test graph_softmax -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_cpu::graph_kernels::softmax_row;
use tenta_backend_nvidia::driver::{Arg, Card, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    GRAPH_KERNEL_BLOCK, LAYERNORM_ROWS_MAX_N, layernorm_rows_shared_bytes, softmax_f32,
    softmax_rows_f32, softmax_thread_f32, softmax_thread_max_n, softmax_thread_threads,
};
use tenta_backend_nvidia::kernel::Target;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A value in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1_u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// The three kernels, by how a row is run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    /// `graph_softmax_thread_f32`: a thread a row.
    Thread,
    /// `graph_softmax_rows_f32`: a block a row, the row in shared memory.
    Rows,
    /// `graph_softmax_f32`: a block a row, the row in global memory.
    Wide,
}

struct Kernels {
    card: Arc<Card>,
    thread: Function,
    rows: Function,
    wide: Function,
    _modules: Vec<Arc<LoadedModule>>,
}

fn open() -> Kernels {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability)
        .expect("a card of a profile the backend has kernels for");
    let mut modules = Vec::new();
    let mut load = |kernel: tenta_backend_nvidia::emitter::PtxKernel| {
        let module = card.load_ptx(kernel.image.text()).unwrap();
        let function = module.function(&kernel.descriptor.name).unwrap();
        modules.push(module);
        function
    };
    let thread = load(softmax_thread_f32(target, &[]).unwrap());
    let rows = load(softmax_rows_f32(target, &[]).unwrap());
    let wide = load(softmax_f32(target, &[]).unwrap());
    Kernels {
        card,
        thread,
        rows,
        wide,
        _modules: modules,
    }
}

impl Kernels {
    /// The softmax of `x` (rows of `n`) by the kernel `kind`, as bits, and the seconds the launch took.
    fn run_timed(&self, kind: Kind, x: &[f32], n: usize) -> (Vec<u32>, f64) {
        let rows = x.len() / n;
        let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let input = self.card.alloc(bytes.len().max(16)).unwrap();
        input.write(&bytes).unwrap();
        let out = self.card.alloc(bytes.len().max(16)).unwrap();
        let block = [GRAPH_KERNEL_BLOCK, 1, 1];
        let (function, grid, shared) = match kind {
            Kind::Thread => (
                &self.thread,
                softmax_thread_threads(rows as u64) / u64::from(GRAPH_KERNEL_BLOCK),
                0,
            ),
            Kind::Rows => (
                &self.rows,
                rows as u64,
                layernorm_rows_shared_bytes(n as u64),
            ),
            Kind::Wide => (&self.wide, rows as u64, 0),
        };
        self.card.synchronize().unwrap();
        let started = std::time::Instant::now();
        function
            .launch(
                [u32::try_from(grid).unwrap(), 1, 1],
                block,
                u32::try_from(shared).unwrap(),
                &[
                    Arg::Ptr(&input),
                    Arg::Ptr(&out),
                    Arg::U32(u32::try_from(n).unwrap()),
                    Arg::U32(u32::try_from(rows).unwrap()),
                ],
                None,
            )
            .unwrap();
        self.card.synchronize().unwrap();
        let seconds = started.elapsed().as_secs_f64();
        let mut answer = vec![0_u8; bytes.len()];
        out.read(&mut answer).unwrap();
        (
            answer
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            seconds,
        )
    }

    fn run(&self, kind: Kind, x: &[f32], n: usize) -> Vec<u32> {
        self.run_timed(kind, x, n).0
    }
}

/// The oracle's softmax of `x` (rows of `n`), as bits.
fn oracle(x: &[f32], n: usize) -> Vec<u32> {
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut out = vec![0_u8; bytes.len()];
    for row in 0..x.len() / n {
        softmax_row(&bytes, n, row, &mut out[row * n * 4..]);
    }
    out.chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The rows of one length a test runs, each of another kind (the comments name what a row holds).
fn rows_of(n: usize, rng: &mut Rng) -> Vec<Vec<f32>> {
    let spread =
        |rng: &mut Rng, scale: f32| -> Vec<f32> { (0..n).map(|_| rng.unit() * scale).collect() };
    let mut rows = vec![
        // every term near the largest: the sum walks every addition
        spread(rng, 1.0),
        // all equal: the sum is `n` ones, exact while it fits and rounded after
        vec![0.25; n],
        // logits spread over hundreds: most terms are far below the largest
        spread(rng, 300.0),
    ];
    // one peak, at the start, in the middle and last: the rounds behind the peak are skipped, the ones before it are walked
    for at in [0, n / 2, n - 1] {
        let mut row = spread(rng, 1.0);
        for value in &mut row {
            *value -= 40.0;
        }
        row[at] = 3.0;
        rows.push(row);
    }
    // terms on both sides of the skip's bound, 2^-24 of the largest: exp(-16.6355...) and its neighbours
    let mut edge: Vec<f32> = (0..n)
        .map(|i| -16.635_532 + ((i % 9) as f32 - 4.0) * 1.0e-6)
        .collect();
    edge[0] = 0.0;
    rows.push(edge);
    // two peaks: the sum passes 2.0 and the bound of a skipped term rises with it
    let mut two = spread(rng, 1.0);
    for value in &mut two {
        *value -= 17.0;
    }
    two[0] = 0.0;
    two[n / 3] = 0.0;
    rows.push(two);
    // specials
    let mut nan_first = spread(rng, 4.0);
    nan_first[0] = f32::NAN;
    rows.push(nan_first);
    let mut nan_later = spread(rng, 4.0);
    nan_later[n - 1] = f32::NAN;
    nan_later[n / 2] = f32::from_bits(0x7fc0_1234);
    rows.push(nan_later);
    let mut infinite = spread(rng, 4.0);
    infinite[n / 2] = f32::INFINITY;
    rows.push(infinite);
    let mut both = spread(rng, 4.0);
    both[0] = f32::NEG_INFINITY;
    both[n - 1] = f32::INFINITY;
    both[n / 2] = f32::INFINITY;
    rows.push(both);
    rows.push(vec![f32::NEG_INFINITY; n]);
    rows.push(vec![f32::NAN; n]);
    // signed zeros as the largest, either first, and subnormals below them
    let mut zeros: Vec<f32> = (0..n)
        .map(|i| if i % 2 == 0 { -0.0 } else { 0.0 })
        .collect();
    zeros[n - 1] = -f32::from_bits(1);
    rows.push(zeros.clone());
    zeros.swap(0, n.min(2) - 1);
    rows.push(zeros);
    rows.push(
        (0..n)
            .map(|i| f32::from_bits(1 + (i as u32 % 7)) * if i % 3 == 0 { -1.0 } else { 1.0 })
            .collect(),
    );
    // large magnitudes: differences that overflow the exponential's range downwards
    rows.push(spread(rng, 3.0e38));
    rows
}

fn same(got: u32, want: u32) -> bool {
    got == want || (f32::from_bits(got).is_nan() && f32::from_bits(want).is_nan())
}

/// The kernels that run rows of `n`: the one the engine chooses for that length on any target, and every other whose launch holds such a
/// row (the thread kernel up to the longest row any target gives it, so every target's row is held, each on its own card).
fn kinds_for(n: usize) -> Vec<Kind> {
    let mut kinds = Vec::new();
    let thread_max = [Target::Sm86, Target::Sm89, Target::Sm121a]
        .into_iter()
        .map(softmax_thread_max_n)
        .max()
        .unwrap_or(0);
    if n as u64 <= thread_max {
        kinds.push(Kind::Thread);
    }
    if n as u64 <= LAYERNORM_ROWS_MAX_N {
        kinds.push(Kind::Rows);
    }
    kinds.push(Kind::Wide);
    kinds
}

const LENGTHS: [usize; 16] = [
    1, 2, 3, 16, 17, 32, 33, 64, 65, 160, 511, 512, 513, 8192, 8193, 18_385,
];

/// **Every Softmax kernel answers the oracle's bits, and the kernels answer one another's** (the kernels of one row length are held to the
/// same bits, NaN payloads included, so the choice by a row's length moves none): rows of sixteen lengths, each in the kinds [`rows_of`]
/// names, through every kernel whose launch holds the length. The block-a-row kernel with the row in shared memory is the program the other
/// two were written from; its bits are the reference wherever it runs.
///
/// **Mutation.** In the ordered sum: skip a round on terms below `2^-23`, skip without asking that the sum is at least one, or add a
/// position past the row as anything but `+0.0`. In the parallel maximum: take the later of two equal values, let a NaN win, or leave the
/// first element out where it is a NaN. In the thread kernel: sum before the store, or fold the maximum from the second element. Each fails
/// a row here.
#[test]
#[ignore = "opens card 0"]
fn every_softmax_kernel_answers_the_oracle_and_the_others() {
    let kernels = open();
    let mut rng = Rng(0x5eed_50f7_3a11_0001);
    for n in LENGTHS {
        let kinds = rows_of(n, &mut rng);
        let x: Vec<f32> = kinds.iter().flatten().copied().collect();
        let want = oracle(&x, n);
        let mut reference: Option<Vec<u32>> = None;
        for kind in kinds_for(n) {
            let got = kernels.run(kind, &x, n);
            for (at, (got, want)) in got.iter().zip(&want).enumerate() {
                assert!(
                    same(*got, *want),
                    "{kind:?}, rows of {n}: row {} element {}: got {got:08x}, the oracle {want:08x}",
                    at / n,
                    at % n
                );
            }
            match &reference {
                Some(first) => assert!(
                    *first == got,
                    "{kind:?}, rows of {n}: other bits than the first kernel of this length"
                ),
                None => reference = Some(got),
            }
        }
    }
}

/// **A row's bits are the same alone, inside any batch and at any position**, in every kernel: the rows of [`rows_of`] one a launch, all in
/// one launch, and in the reversed order.
///
/// **Mutation.** Let a thread's row, a block's row or the sum's skip depend on the launch's rows: a batch differs from the rows alone.
#[test]
#[ignore = "opens card 0"]
fn a_row_has_the_same_bits_alone_and_in_any_batch() {
    let kernels = open();
    let mut rng = Rng(0x5eed_50f7_3a11_0002);
    for n in [16_usize, 32, 64, 160, 8192, 9000] {
        let rows = rows_of(n, &mut rng);
        for kind in kinds_for(n) {
            let alone: Vec<Vec<u32>> = rows.iter().map(|row| kernels.run(kind, row, n)).collect();
            let flat: Vec<f32> = rows.iter().flatten().copied().collect();
            let together = kernels.run(kind, &flat, n);
            let reversed: Vec<f32> = rows.iter().rev().flatten().copied().collect();
            let back = kernels.run(kind, &reversed, n);
            for (at, row) in alone.iter().enumerate() {
                assert!(
                    together[at * n..(at + 1) * n] == row[..],
                    "{kind:?}, rows of {n}: row {at} differs inside the batch"
                );
                let mirrored = rows.len() - 1 - at;
                assert!(
                    back[mirrored * n..(mirrored + 1) * n] == row[..],
                    "{kind:?}, rows of {n}: row {at} differs at another position"
                );
            }
        }
    }
}

/// **The launches the choice by a row's length rests on** (a diagnostic of the kernels alone, printed; no assertion on a time): the thread
/// kernel against the block-a-row kernel over 537,600 elements in rows of 16 (YOLOv8n-pose's distribution), 32, 64, 128 and 160 (the
/// recognizer's attention), and the wide kernel over 160 rows of 18,385 (the recognizer's dictionary) for rows of one peak and for rows that
/// walk every addition.
#[test]
#[ignore = "opens card 0"]
fn the_softmax_launches_are_timed() {
    let kernels = open();
    let mut rng = Rng(0x5eed_50f7_3a11_0003);
    let best = |kind: Kind, x: &[f32], n: usize| -> f64 {
        (0..20)
            .map(|_| kernels.run_timed(kind, x, n).1)
            .fold(f64::INFINITY, f64::min)
            * 1e6
    };
    for n in [16_usize, 32, 64, 128, 160] {
        let rows = 537_600 / n;
        let x: Vec<f32> = (0..rows * n).map(|_| rng.unit() * 4.0).collect();
        let thread = best(Kind::Thread, &x, n);
        let block = best(Kind::Rows, &x, n);
        eprintln!(
            "rows of {n} x {rows}: a thread a row {thread:.0} us, a block a row {block:.0} us"
        );
        assert!(kernels.run(Kind::Thread, &x, n) == kernels.run(Kind::Rows, &x, n));
    }
    let (n, rows) = (18_385_usize, 160_usize);
    let flat: Vec<f32> = (0..rows * n).map(|_| rng.unit()).collect();
    let peaked: Vec<f32> = (0..rows * n)
        .map(|i| {
            if i % n == (i / n * 131) % n {
                12.0
            } else {
                rng.unit() * 4.0 - 30.0
            }
        })
        .collect();
    eprintln!(
        "rows of {n} x {rows}: every addition walked {:.0} us, one peak a row {:.0} us",
        best(Kind::Wide, &flat, n),
        best(Kind::Wide, &peaked, n)
    );
}
