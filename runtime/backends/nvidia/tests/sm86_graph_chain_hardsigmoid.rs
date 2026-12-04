// =============================================================================
// File: sm86_graph_chain_hardsigmoid.rs
// Description: The hard sigmoid as a step of a fused elementwise chain on a real card: a chain of the step alone answers the standalone
//              `graph_hardsigmoid_f32` bit for bit over values that include NaN, both infinities, both zeros, subnormals and the clamp
//              edges, and the hard-swish pair (the step, then a multiplication of the input by it) answers the CPU restatement of the
//              two operations. Ignored by default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test sm86_graph_chain_hardsigmoid -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    ChainOp, ChainSrc, ChainStep, chain_f32, hardsigmoid_f32, launch_config,
};
use tenta_backend_nvidia::kernel::Target;

type R<T> = Result<T, Box<dyn std::error::Error>>;

/// The card's target by its compute capability, as a load takes it (`Target::of_capability`).
fn target_of(capability: (u32, u32)) -> Target {
    Target::of_capability(capability).expect("a card of a profile the backend has kernels for")
}

fn load(
    card: &Arc<Card>,
    kernel: tenta_backend_nvidia::emitter::PtxKernel,
    keep: &mut Vec<Arc<LoadedModule>>,
) -> R<Function> {
    let module = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    keep.push(module);
    Ok(function)
}

fn upload(card: &Arc<Card>, values: &[f32]) -> R<DeviceBuffer> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buffer = card.alloc(bytes.len().max(16))?;
    buffer.write(&bytes)?;
    Ok(buffer)
}

fn download(buffer: &DeviceBuffer, count: usize) -> R<Vec<f32>> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(&mut bytes)?;
    Ok(bytes
        .chunks(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

/// The oracle's hard sigmoid: `max(0, min(1, (alpha * x) + beta))`, each operation rounded, a NaN read as above one, a signed zero read as zero.
fn hard_sigmoid(x: f32, alpha: f32, beta: f32) -> f32 {
    let mut v = alpha * x;
    v += beta;
    if v.is_nan() || v > 1.0 {
        v = 1.0;
    }
    if v > 0.0 { v } else { 0.0 }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

fn values(count: usize) -> Vec<f32> {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let specials = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MAX,
        -f32::MAX,
        3.0,
        -3.0,
        2.999_999_8,
        -2.999_999_8,
        6.0,
        -6.0,
    ];
    (0..count)
        .map(|i| {
            let r = rng.next();
            if i % 7 == 0 {
                specials[(r >> 8) as usize % specials.len()]
            } else {
                // mostly the range where the clamps bite: -8 to 8, with the odd large value
                let unit = (r >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0;
                unit * if r & 0xff == 0 { 1e6 } else { 8.0 }
            }
        })
        .collect()
}

/// **A hard sigmoid step of a chain is the standalone kernel's bits, and the hard-swish pair is the two operations' bits.**
///
/// **Mutation.** Swap the two constants, drop a clamp or fuse the product and the sum in the step: the first or the second comparison fails.
#[test]
#[ignore = "opens card 0"]
fn a_chain_with_a_hard_sigmoid_step_answers_the_standalone_bits() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(card.info().compute_capability);
    let mut keep = Vec::new();
    let standalone = load(&card, hardsigmoid_f32(target, &[]).unwrap(), &mut keep).unwrap();
    let (alpha, beta) = (1.0_f32 / 6.0, 0.5_f32);
    let step = ChainOp::HardSigmoid {
        alpha: alpha.to_bits(),
        beta: beta.to_bits(),
    };
    let alone = [ChainStep {
        op: step,
        lhs: ChainSrc::In(0),
        rhs: ChainSrc::In(0),
    }];
    let swish = [
        ChainStep {
            op: step,
            lhs: ChainSrc::In(0),
            rhs: ChainSrc::In(0),
        },
        ChainStep {
            op: ChainOp::Mul,
            lhs: ChainSrc::In(0),
            rhs: ChainSrc::Acc,
        },
    ];
    let chain_alone = load(
        &card,
        chain_f32(target, "graph_chain_hardsigmoid_alone", 1, &[], &alone, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    let chain_swish = load(
        &card,
        chain_f32(target, "graph_chain_hardswish", 1, &[], &swish, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    for count in [1usize, 33, 4096, 100_003] {
        let x = values(count);
        let input = upload(&card, &x).unwrap();
        let total = u32::try_from(count).unwrap();
        let config = launch_config(count as u64).unwrap();
        // the standalone kernel
        let reference = card.alloc(count * 4).unwrap();
        standalone
            .launch(
                config.grid,
                config.block,
                0,
                &[
                    Arg::Ptr(&input),
                    Arg::Ptr(&reference),
                    Arg::U32(alpha.to_bits()),
                    Arg::U32(beta.to_bits()),
                    Arg::U32(total),
                ],
                None,
            )
            .unwrap();
        // the chain of the step alone, and the hard-swish pair, over the same input read whole and in order
        let (single, pair) = (
            card.alloc(count * 4).unwrap(),
            card.alloc(count * 4).unwrap(),
        );
        for (function, out) in [(&chain_alone, &single), (&chain_swish, &pair)] {
            function
                .launch(
                    config.grid,
                    config.block,
                    0,
                    &[
                        Arg::Ptr(&input),
                        Arg::Ptr(out),
                        Arg::U32(1),
                        Arg::U32(total),
                        Arg::U32(u32::MAX),
                        Arg::U32(total),
                    ],
                    None,
                )
                .unwrap();
        }
        card.synchronize().unwrap();
        let (want, got_single, got_pair) = (
            download(&reference, count).unwrap(),
            download(&single, count).unwrap(),
            download(&pair, count).unwrap(),
        );
        for i in 0..count {
            assert_eq!(
                got_single[i].to_bits(),
                want[i].to_bits(),
                "the step alone, element {i} of {count}: x = {:e}",
                x[i]
            );
            assert_eq!(
                want[i].to_bits(),
                hard_sigmoid(x[i], alpha, beta).to_bits(),
                "the standalone kernel against the restatement, element {i}"
            );
            let swish_want = x[i] * hard_sigmoid(x[i], alpha, beta);
            let same = got_pair[i].to_bits() == swish_want.to_bits()
                || (got_pair[i].is_nan() && swish_want.is_nan());
            assert!(
                same,
                "the hard-swish pair, element {i} of {count}: x = {:e}, got {:e}, want {:e}",
                x[i], got_pair[i], swish_want
            );
        }
    }
}
