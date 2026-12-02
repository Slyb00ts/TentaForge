// =============================================================================
// File: graph_resize_linear.rs
// Description: The linear Resize of the NVIDIA graph engine (`graph_resize_linear_f32`, profile version 8; ADR-0045 amendment of
//              2026-12-01) against the CPU oracle (`tenta_backend_cpu::graph_kernels::resize_linear_f32`, which is
//              `tenta_schedule::graph::resize_linear_plane` plane by plane) in every bit of every number, a NaN a NaN: AMD's fourteen shapes (the
//              palm detector's two planes, MoveNet's, scales that differ by axis, a scale of one, planes of one row, one column and one
//              element, counts on both sides of a block's edge), values with NaN, both infinities, both zeros, subnormals and the largest
//              numbers; and a plane alone against the same plane among the planes of a batch.
//              Ignored by default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia --features nvidia
//          --test graph_resize_linear -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_cpu::graph_kernels as cpu;
use tenta_backend_nvidia::driver::{Arg, Card, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    GRAPH_KERNEL_BLOCK, resize_linear_f32, resize_linear_table, resize_linear_words,
};
use tenta_backend_nvidia::kernel::Target;
use tenta_schedule::graph::resize_linear_axis;

struct Kernel {
    card: Arc<Card>,
    function: Function,
    _module: Arc<LoadedModule>,
}

fn open() -> Kernel {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability)
        .expect("a card of a profile the backend has kernels for");
    let kernel = resize_linear_f32(target, &[]).unwrap();
    let module = card.load_ptx(kernel.image.text()).unwrap();
    let function = module.function(&kernel.descriptor.name).unwrap();
    Kernel {
        card,
        function,
        _module: module,
    }
}

/// SplitMix64 magnitudes over several binades with planted NaNs (two payloads), infinities, signed zeros, subnormals and the largest
/// finite values: AMD's `specials` of its device tests.
fn specials(seed: u64, count: usize) -> Vec<f32> {
    let mut state = seed;
    (0..count)
        .map(|_| {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            match z % 97 {
                0 => f32::NAN,
                1 => f32::from_bits(0x7fc0_1234 | ((z >> 40) as u32 & 0x8000_0000)),
                2 => f32::INFINITY,
                3 => f32::NEG_INFINITY,
                4 => -0.0,
                5 => 0.0,
                6 => f32::from_bits(1 + (z >> 8) as u32 % 0x007f_ffff),
                7 => f32::MAX,
                8 => -f32::MAX,
                _ => {
                    let unit = ((z >> 40) as i64 - (1 << 23)) as f32 / 8_388_608.0;
                    unit * 2_f32.powi(((z >> 20) % 12) as i32 - 6)
                }
            }
        })
        .collect()
}

/// [`specials`] with every value that is not finite made 0.75.
fn finite(seed: u64, count: usize) -> Vec<f32> {
    specials(seed, count)
        .into_iter()
        .map(|v| if v.is_finite() { v } else { 0.75 })
        .collect()
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bits_of(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}

impl Kernel {
    /// The kernel over `x` (`dims`, `[N, C, H, W]`) into planes of `rows` by `columns` under the two plane scales: the answer's bits.
    fn run(
        &self,
        x: &[f32],
        dims: [u64; 4],
        (rows, columns): (u64, u64),
        scales: (f32, f32),
    ) -> Vec<u32> {
        let row_taps = resize_linear_axis(dims[2], rows, scales.0).expect("row taps");
        let column_taps = resize_linear_axis(dims[3], columns, scales.1).expect("column taps");
        let table = resize_linear_table(dims[3], &row_taps, &column_taps).unwrap();
        let words = resize_linear_words(&dims, rows, columns).unwrap();
        let total = words[3];
        let src = self.card.alloc(x.len() * 4).unwrap();
        src.write(&bytes_of(x)).unwrap();
        let taps = self.card.alloc(table.len() * 4).unwrap();
        let table_bytes: Vec<u8> = table.iter().flat_map(|w| w.to_le_bytes()).collect();
        taps.write(&table_bytes).unwrap();
        let out = self.card.alloc(total as usize * 4).unwrap();
        self.function
            .launch(
                [total.div_ceil(GRAPH_KERNEL_BLOCK), 1, 1],
                [GRAPH_KERNEL_BLOCK, 1, 1],
                0,
                &[
                    Arg::Ptr(&src),
                    Arg::Ptr(&out),
                    Arg::Ptr(&taps),
                    Arg::U32(words[0]),
                    Arg::U32(words[1]),
                    Arg::U32(words[2]),
                    Arg::U32(total),
                ],
                None,
            )
            .unwrap();
        self.card.synchronize().unwrap();
        let mut answer = vec![0_u8; total as usize * 4];
        out.read(&mut answer).unwrap();
        bits_of(&answer)
    }
}

/// The CPU oracle over `x` under integer plane scales: the answer's bits and the result plane.
fn oracle(x: &[f32], dims: [u64; 4], scales: (u32, u32)) -> (Vec<u32>, (u64, u64)) {
    let out = [
        dims[0],
        dims[1],
        dims[2] * u64::from(scales.0),
        dims[3] * u64::from(scales.1),
    ];
    let mut want = vec![0_u8; out.iter().product::<u64>() as usize * 4];
    let bits = [
        1.0_f32.to_bits(),
        1.0_f32.to_bits(),
        (scales.0 as f32).to_bits(),
        (scales.1 as f32).to_bits(),
    ];
    assert!(cpu::resize_linear_f32(
        &bytes_of(x),
        cpu::Dims::of(&dims).unwrap(),
        &bits,
        &mut want,
        cpu::Dims::of(&out).unwrap(),
    ));
    (bits_of(&want), (out[2], out[3]))
}

/// **The linear Resize holds the definition's bits on the card**: against the CPU oracle in every bit of every element that is not a
/// NaN, and a NaN wherever the oracle answers one, on AMD's fourteen shapes, each over values with the specials and over finite values;
/// and a plane alone is the same bits as among the twelve planes of a batch, NaNs included. The payload of a NaN is not held: the card's
/// arithmetic answers the canonical NaN (`0x7fffffff`) for every NaN result, where the host's answers its own processor's rule (the first
/// NaN operand quieted, or that processor's default NaN), so the oracle's NaN bits are the host's and not the definition's.
///
/// **Mutations** (each run on the GB10, each failing a case): each axis's weights exchanged; the columns summed before the rows; a fused
/// product (`fma.rn` for a product and its sum); the operands of each sum exchanged; the lower row read from the upper one's offsets; the
/// row offsets not multiplied by the width.
#[test]
#[ignore = "opens card 0"]
fn the_linear_resize_is_the_definition_on_the_card() {
    let kernel = open();
    let mut seed = 0x8e51_0000_u64;
    let mut failed = Vec::new();
    for (dims, scales) in [
        ([1_u64, 256, 6, 6], (2_u32, 2_u32)),
        ([1, 256, 12, 12], (2, 2)),
        ([1, 24, 48, 48], (2, 2)),
        ([2, 3, 5, 7], (2, 3)),
        ([2, 3, 5, 7], (3, 1)),
        ([2, 3, 5, 7], (1, 2)),
        ([1, 2, 7, 5], (1, 1)),
        ([3, 1, 1, 9], (2, 2)),
        ([1, 3, 9, 1], (4, 4)),
        ([1, 1, 1, 1], (4, 3)),
        ([1, 1, 8, 8], (2, 2)),
        ([1, 1, 8, 16], (2, 1)),
        ([1, 1, 3, 43], (1, 2)),
        ([1, 5, 17, 13], (5, 3)),
    ] {
        let count = dims.iter().product::<u64>() as usize;
        for (label, x) in [
            ("specials", {
                seed += 1;
                specials(seed, count)
            }),
            ("finite", {
                seed += 1;
                finite(seed, count)
            }),
        ] {
            let (want, plane) = oracle(&x, dims, scales);
            let got = kernel.run(&x, dims, plane, (scales.0 as f32, scales.1 as f32));
            assert_eq!(got.len(), want.len());
            let same = |g: &u32, w: &u32| {
                g == w || (f32::from_bits(*g).is_nan() && f32::from_bits(*w).is_nan())
            };
            let differ = got.iter().zip(&want).filter(|(g, w)| !same(g, w)).count();
            let nans = want.iter().filter(|w| f32::from_bits(**w).is_nan()).count();
            eprintln!(
                "{dims:?} x {scales:?} {label}: {} elements, {nans} NaN, {differ} differ",
                want.len()
            );
            if differ > 0 {
                let first = got
                    .iter()
                    .zip(&want)
                    .position(|(g, w)| !same(g, w))
                    .unwrap();
                failed.push(format!(
                    "{dims:?} x {scales:?} {label}: {differ} differ, the first at {first}: {:08x} against {:08x}",
                    got[first], want[first]
                ));
            }
        }
    }
    assert!(failed.is_empty(), "{failed:#?}");
    // a plane alone is the same bits as among the planes of a batch
    let dims = [4_u64, 3, 9, 11];
    let x = specials(0x8e51_ffff, dims.iter().product::<u64>() as usize);
    let plane = (18_u64, 33_u64);
    let all = kernel.run(&x, dims, plane, (2.0, 3.0));
    let (in_plane, out_plane) = (9 * 11, (plane.0 * plane.1) as usize);
    for index in 0..12 {
        let alone = kernel.run(
            &x[index * in_plane..(index + 1) * in_plane],
            [1, 1, 9, 11],
            plane,
            (2.0, 3.0),
        );
        assert!(
            alone == all[index * out_plane..(index + 1) * out_plane],
            "plane {index}: alone and among the batch differ"
        );
    }
}
