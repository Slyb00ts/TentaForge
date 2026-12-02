// =============================================================================
// File: graph_exp_f32.rs
// Description: The device exponential of a binary32 value (`graph_exp_f32`, the road every Softmax kernel and the Exp node take) against its
//              definition for EVERY input: all 4,294,967,296 binary32 values through the kernel on the card, each answer compared bit for
//              bit with the host's `tenta_numerics::tenta_exp` of the value, rounded once to binary32. The binary32 road answers most inputs and
//              the definition in binary64 the others; this test is what makes the choice between them certain, and what turns a target's
//              row of `binary32_exp_road` on (off, the graphs' kernel runs the definition for every element).
//              Ignored by default (a GPU process on card 0, about two minutes); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia --features nvidia
//          --test graph_exp_f32 -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    GRAPH_KERNEL_BLOCK, binary32_exp_road, exp_binary32_f32, exp_f32, exp_road_f32,
};
use tenta_backend_nvidia::kernel::Target;

/// The inputs of one launch: every binary32 value whose upper eight bits are the launch's number.
const CHUNK: usize = 1 << 24;

struct Device {
    card: Arc<Card>,
    target: Target,
    exp: Function,
    binary32: Function,
    road: Function,
    input: DeviceBuffer,
    output: DeviceBuffer,
    _modules: Vec<Arc<LoadedModule>>,
}

fn open() -> Device {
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
    let exp = load(exp_f32(target, &[]).unwrap());
    let binary32 = load(exp_binary32_f32(target, &[]).unwrap());
    let road = load(exp_road_f32(target, &[]).unwrap());
    let input = card.alloc(CHUNK * 4).unwrap();
    let output = card.alloc(CHUNK * 4).unwrap();
    Device {
        card,
        target,
        exp,
        binary32,
        road,
        input,
        output,
        _modules: modules,
    }
}

impl Device {
    /// `function` over the `CHUNK` values whose bits are `first + i`.
    fn run(&self, function: &Function, first: u32) -> Vec<u32> {
        let bytes: Vec<u8> = (0..CHUNK as u32)
            .flat_map(|i| (first + i).to_le_bytes())
            .collect();
        self.input.write(&bytes).unwrap();
        function
            .launch(
                [(CHUNK as u32) / GRAPH_KERNEL_BLOCK, 1, 1],
                [GRAPH_KERNEL_BLOCK, 1, 1],
                0,
                &[
                    Arg::Ptr(&self.input),
                    Arg::Ptr(&self.output),
                    Arg::U32(CHUNK as u32),
                ],
                None,
            )
            .unwrap();
        self.card.synchronize().unwrap();
        let mut answer = vec![0_u8; CHUNK * 4];
        self.output.read(&mut answer).unwrap();
        answer
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }
}

/// The definition: `tenta-exp` v1 of the value in binary64, rounded once to binary32.
#[allow(clippy::cast_possible_truncation)]
fn definition(bits: u32) -> u32 {
    (tenta_numerics::tenta_exp(f64::from(f32::from_bits(bits))) as f32).to_bits()
}

/// The first few `(input, device, definition)` that differ, and their count.
type Mismatches = (Vec<(u32, u32, u32)>, usize);

/// The inputs of the chunk at `first` whose device answer is not the definition's: `(input, device, definition)`, the first few, and their count.
/// A NaN input must answer a NaN (the payload the conversions leave is the processor's on the host and the card's on the device, as it was
/// with the binary64 kernel this road replaced: a NaN takes the definition's road unchanged).
fn mismatches(first: u32, device: &[u32]) -> Mismatches {
    let threads = std::thread::available_parallelism().map_or(4, usize::from);
    let per = device.len().div_ceil(threads);
    let parts: Vec<Mismatches> = std::thread::scope(|scope| {
        let handles: Vec<_> = device
            .chunks(per)
            .enumerate()
            .map(|(part, answers)| {
                scope.spawn(move || {
                    let mut shown = Vec::new();
                    let mut count = 0;
                    for (i, got) in answers.iter().enumerate() {
                        let input = first + (part * per + i) as u32;
                        let want = definition(input);
                        let nan = f32::from_bits(input).is_nan();
                        let same = if nan {
                            f32::from_bits(*got).is_nan()
                        } else {
                            *got == want
                        };
                        if !same {
                            count += 1;
                            if shown.len() < 4 {
                                shown.push((input, *got, want));
                            }
                        }
                    }
                    (shown, count)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let count = parts.iter().map(|part| part.1).sum();
    (
        parts.into_iter().flat_map(|part| part.0).take(8).collect(),
        count,
    )
}

/// **The device exponential is the definition for every binary32 value**: all 2^32 inputs, 2^24 a launch, each answer the bits of
/// `tenta_exp` of the value rounded once (a NaN a NaN), for two kernels: `graph_exp_binary32_f32`, the binary32 road on whatever the
/// target's row of `binary32_exp_road` says (this run is what turns a row on), and `graph_exp_f32`, the kernel the graphs run on this
/// target. The binary32 road answers where it is certain and the definition's binary64 code everywhere else, so one input the road rounded
/// otherwise is a failure here, named with its bits.
///
/// **Mutations** (run on the GB10, 2026-12-01). Failing: the doubt margin taken away (a doubtful input answered by the road: 4 inputs,
/// `bae0e25c` the first); the subnormal results left to the road (the range's lower bound moved to -200: 10,009,372 inputs); the last bit
/// of `1/3!`'s high part (151,483 inputs). Not failing, so not held by this test: the margin halved (`2^-11` to `2^-12` of the half unit:
/// the error bound has that slack), the last bit of `1/5!`'s low part and the third part of `ln 2` dropped (below what the margin absorbs).
#[test]
#[ignore = "opens card 0; every binary32 value, twice"]
fn the_device_exponential_is_the_definition_for_every_input() {
    let device = open();
    eprintln!(
        "{:?}: the graphs' exponential takes the binary32 road: {}",
        device.target,
        binary32_exp_road(device.target)
    );
    for (name, function) in [
        ("graph_exp_binary32_f32", &device.binary32),
        ("graph_exp_f32", &device.exp),
    ] {
        let mut failed = Vec::new();
        let mut total = 0;
        for chunk in 0..=255_u32 {
            let first = chunk << 24;
            let (shown, count) = mismatches(first, &device.run(function, first));
            total += count;
            failed.extend(shown);
        }
        assert!(
            total == 0,
            "{name}: {total} inputs differ from the definition; the first (input, device, definition): {:08x?}",
            &failed[..failed.len().min(8)]
        );
    }
}

/// **The share of the inputs each road answers** (printed; the instrument kernel `graph_exp_road_f32`): over the arguments a Softmax has,
/// the non-positive values, how many take the definition's binary64 road, by range. The road taken is a function of the element alone: the
/// same input answers the same road at any place of a launch.
#[test]
#[ignore = "opens card 0; every non-positive binary32 value"]
fn the_share_of_each_road_is_counted() {
    let device = open();
    // (label, the inputs' bits from, to): the negative values by magnitude
    let ranges: [(&str, u32, u32); 4] = [
        ("-0.0 down to -1.0", 0x8000_0000, 0xBF80_0000),
        ("-1.0 down to -16.0", 0xBF80_0000, 0xC180_0000),
        ("-16.0 down to -86.0", 0xC180_0000, 0xC2AC_0000),
        (
            "below -86.0 (a subnormal or zero result)",
            0xC2AC_0000,
            0xFF80_0000,
        ),
    ];
    for (label, from, to) in ranges {
        let (mut slow, mut count) = (0_u64, 0_u64);
        let mut first = from & 0xFF00_0000;
        while first < to {
            let road = device.run(&device.road, first);
            for (i, taken) in road.iter().enumerate() {
                let bits = first + i as u32;
                if bits >= from && bits < to {
                    count += 1;
                    slow += u64::from(*taken == 1.0_f32.to_bits());
                }
            }
            let Some(next) = first.checked_add(CHUNK as u32) else {
                break;
            };
            first = next;
        }
        eprintln!(
            "{label}: {slow} of {count} inputs take the binary64 road ({:.4} %)",
            slow as f64 / count as f64 * 100.0
        );
    }
    // the same inputs at other places of a launch take the same road
    let a = device.run(&device.road, 0xBF00_0000);
    let b = device.run(&device.road, 0xBF00_0000 - 77);
    assert!(
        a[..CHUNK - 77] == b[77..],
        "the road depends on an element's place"
    );
}
