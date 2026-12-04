// =============================================================================
// File: graph_chain_batchnorm.rs
// Description: A batch normalization as five steps of a fused elementwise chain (`x - mean`, `sqrt(var + epsilon)` as one `SqrtPlus` step,
//              the division, the product by `scale`, the sum with `bias`) on a real card: the chain kernel answers the standalone
//              `graph_batchnorm_f32` bit for bit, NaN payloads included, over inputs and per-channel statistics that plant NaNs with payloads,
//              both infinities, both zeros, subnormals, a variance whose sum with epsilon is zero or negative, and over batches, channel
//              counts and planes that are no multiple of a block; a host restatement of the five rounded operations agrees wherever it is a
//              number. Ignored by default (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test graph_chain_batchnorm -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    ChainOp, ChainSrc, ChainStep, batchnorm_f32, chain_f32, launch_config,
};
use tenta_backend_nvidia::kernel::Target;

type R<T> = Result<T, Box<dyn std::error::Error>>;

/// The mark and the length of the band a result buffer carries past its last element.
const GUARD: f32 = -123_456.79;
const GUARD_BAND: usize = 1024;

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

fn download(buffer: &DeviceBuffer, count: usize) -> R<Vec<u32>> {
    let mut bytes = vec![0u8; count * 4];
    buffer.read(&mut bytes)?;
    Ok(bytes
        .chunks(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect())
}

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
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// Values a batch normalization can meet, planted among ordinary ones: NaNs with payloads of both signs, the infinities, the zeros, the
/// smallest subnormals and the largest finite values.
const SPECIALS: [u32; 12] = [
    0x7FC0_1234,
    0xFFA0_0001,
    0x7F80_0000,
    0xFF80_0000,
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x8000_0001,
    0x007F_FFFF,
    0x7F7F_FFFF,
    0xFF7F_FFFF,
    0x3F80_0000,
];

/// The five steps, in the order `graph_batchnorm_f32` rounds them; inputs `x mean var scale bias`.
fn steps(epsilon: u32) -> [ChainStep; 5] {
    let step = |op, lhs, rhs| ChainStep { op, lhs, rhs };
    [
        step(ChainOp::Sub, ChainSrc::In(0), ChainSrc::In(1)),
        step(
            ChainOp::SqrtPlus { addend: epsilon },
            ChainSrc::In(2),
            ChainSrc::In(2),
        ),
        step(ChainOp::Div, ChainSrc::Step(0), ChainSrc::Acc),
        step(ChainOp::Mul, ChainSrc::Acc, ChainSrc::In(3)),
        step(ChainOp::Add, ChainSrc::Acc, ChainSrc::In(4)),
    ]
}

/// **A batch normalization of five chain steps is the standalone kernel's bits.**
///
/// **Mutation.** Add the epsilon after the square root, read the variance where the mean is, divide the other way, contract the product and
/// the sum, or store past the last element: the comparison with the standalone kernel or the guard fails.
#[test]
#[ignore = "opens the card"]
#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn five_chain_steps_answer_the_batch_normalization_kernels_bits() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(card.info().compute_capability);
    let mut keep = Vec::new();
    let standalone = load(&card, batchnorm_f32(target, &[]).unwrap(), &mut keep).unwrap();
    let mut rng = Rng(0x5eed_b47c_0a11_0e57);
    for epsilon in [1e-5_f32, 1e-3, 0.0] {
        let bits = epsilon.to_bits();
        let chain = load(
            &card,
            chain_f32(
                target,
                &format!("graph_chain_bn_{bits:08x}"),
                5,
                &[],
                &steps(bits),
                &[],
            )
            .unwrap(),
            &mut keep,
        )
        .unwrap();
        for (images, channels, plane) in [
            (1_usize, 3_usize, 37 * 53_usize),
            (2, 16, 160 * 160),
            (3, 33, 1),
            (1, 64, 257),
            (2, 7, 4099),
        ] {
            let total = images * channels * plane;
            let x: Vec<f32> = (0..total)
                .map(|at| {
                    let r = rng.next();
                    if at.is_multiple_of(11) {
                        f32::from_bits(SPECIALS[(r >> 8) as usize % SPECIALS.len()])
                    } else {
                        rng.unit() * 40.0
                    }
                })
                .collect();
            // per channel: mostly ordinary statistics, the specials planted in every one of the four, a variance of minus epsilon (a
            // zero denominator) and a negative variance (a NaN one)
            let mut stat = |which: usize, scale: f32, offset: f32| -> Vec<f32> {
                (0..channels)
                    .map(|c| {
                        if (c + which).is_multiple_of(5) {
                            f32::from_bits(SPECIALS[(c * 7 + which) % SPECIALS.len()])
                        } else {
                            rng.unit() * scale + offset
                        }
                    })
                    .collect()
            };
            let mean = stat(0, 3.0, 0.0);
            let mut var = stat(1, 2.0, 2.5);
            if channels > 3 {
                var[2] = -epsilon;
                var[3] = -0.5;
            }
            let scale = stat(2, 1.5, 0.0);
            let bias = stat(3, 4.0, 0.0);
            let buffers = [&x, &mean, &var, &scale, &bias].map(|v| upload(&card, v).unwrap());
            let guarded: Vec<f32> = vec![GUARD; total + GUARD_BAND];
            let (reference, fused) = (
                upload(&card, &guarded).unwrap(),
                upload(&card, &guarded).unwrap(),
            );
            let config = launch_config(total as u64).unwrap();
            let words = (plane as u32, channels as u32, total as u32);
            standalone
                .launch(
                    config.grid,
                    config.block,
                    0,
                    &[
                        Arg::Ptr(&buffers[0]),
                        Arg::Ptr(&buffers[3]),
                        Arg::Ptr(&buffers[4]),
                        Arg::Ptr(&buffers[1]),
                        Arg::Ptr(&buffers[2]),
                        Arg::Ptr(&reference),
                        Arg::U32(words.0),
                        Arg::U32(words.1),
                        Arg::U32(bits),
                        Arg::U32(words.2),
                    ],
                    None,
                )
                .unwrap();
            let mut args: Vec<Arg> = buffers.iter().map(Arg::Ptr).collect();
            args.push(Arg::Ptr(&fused));
            // the stream read whole and in order, each statistic by its channel
            args.extend([1, words.2, u32::MAX].map(Arg::U32));
            for _ in 0..4 {
                args.extend([words.0, words.1, u32::MAX].map(Arg::U32));
            }
            args.push(Arg::U32(words.2));
            chain
                .launch(config.grid, config.block, 0, &args, None)
                .unwrap();
            card.synchronize().unwrap();
            let (want, got) = (
                download(&reference, total + GUARD_BAND).unwrap(),
                download(&fused, total + GUARD_BAND).unwrap(),
            );
            let shape = format!("epsilon {epsilon}, {images} x {channels} x {plane}");
            for at in 0..total {
                assert_eq!(
                    got[at], want[at],
                    "{shape}: element {at}: the chain {:08x}, the kernel {:08x}",
                    got[at], want[at]
                );
                // the host's five rounded operations, wherever they give a number
                let c = (at / plane) % channels;
                let host = (x[at] - mean[c]) / (var[c] + epsilon).sqrt() * scale[c] + bias[c];
                assert!(
                    host.is_nan() && f32::from_bits(got[at]).is_nan() || host.to_bits() == got[at],
                    "{shape}: element {at}: the chain {:08x}, the host {:08x}",
                    got[at],
                    host.to_bits()
                );
            }
            assert!(
                got[total..].iter().all(|v| *v == GUARD.to_bits()),
                "{shape}: a store past the last element"
            );
        }
    }
}
