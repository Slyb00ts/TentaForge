// =============================================================================
// File: graph_conv_tail.rs
// Description: The matrix-unit Conv with an elementwise chain in its epilogue (`conv_mma` given a `ConvTail`) on a real card: the fused kernel answers,
//              bit for bit, the plain Conv followed by the chain kernel over the Conv's result, for every class of tail input (the Conv's result, a
//              tensor of the output's shape, one value a filter, one value) and chains of Add, Sub, Mul, Div and the hard sigmoid, over shapes whose pixel
//              and filter counts leave partial tiles and over batches; and each image of a batch is bit-equal to the same image alone. Ignored by default
//              (a GPU process on card 0); run by name with `--ignored`. The guard on the tail's loads of a partial tile (the elements past the last pixel
//              or filter) is held by `compute-sanitizer --tool memcheck` over the same test, not by the comparison: an unguarded load reads a byte past
//              the buffer, which the comparison does not see.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test graph_conv_tail -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
    CONV_MMA_BLOCK, ConvTail, TailInput, conv_mma, conv_mma_threads,
};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    ChainOp, ChainSrc, ChainStep, chain_f32, conv_depthwise3_f32, conv_depthwise3_threads,
    convtranspose_f32, convtranspose_threads, launch_config,
};
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

type R<T> = Result<T, Box<dyn std::error::Error>>;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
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

fn target_of(capability: (u32, u32)) -> Target {
    if capability.0 >= 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    }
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

/// One Conv of the served models: `(n, c, h, w, m, kernel, pad)`; pixel and filter counts that leave partial 64 x 64 tiles.
const SHAPES: [(u64, u64, u64, u64, u64, u64, u64); 5] = [
    (1, 17, 20, 23, 33, 3, 1),
    (3, 40, 14, 14, 70, 3, 1),
    (2, 96, 26, 26, 96, 1, 0),
    (1, 24, 31, 17, 130, 5, 2),
    (1, 3, 33, 33, 16, 3, 1),
];

/// A chain of the classes the tail kernel indexes: `acc = conv + per-filter`, `acc = scale * acc`, `acc = acc + offset`, then (second chain) a hard
/// sigmoid and a product with the Conv's own result, a subtraction of a tensor of the output's shape and a division by the per-filter value.
fn chains() -> Vec<(&'static str, Vec<TailInput>, Vec<ChainStep>)> {
    use TailInput::{Channel, Conv, Element, Scalar};
    let step = |op, lhs, rhs| ChainStep { op, lhs, rhs };
    vec![
        (
            "bias scale offset",
            vec![Conv, Channel, Scalar, Scalar],
            vec![
                step(ChainOp::Add, ChainSrc::In(0), ChainSrc::In(1)),
                step(ChainOp::Mul, ChainSrc::In(2), ChainSrc::Acc),
                step(ChainOp::Add, ChainSrc::Acc, ChainSrc::In(3)),
            ],
        ),
        (
            "hard swish, residual, division",
            vec![Conv, Element, Channel],
            vec![
                step(
                    ChainOp::HardSigmoid {
                        alpha: (1.0_f32 / 6.0).to_bits(),
                        beta: 0.5_f32.to_bits(),
                    },
                    ChainSrc::In(0),
                    ChainSrc::In(0),
                ),
                step(ChainOp::Mul, ChainSrc::In(0), ChainSrc::Acc),
                step(ChainOp::Sub, ChainSrc::Acc, ChainSrc::In(1)),
                step(ChainOp::Div, ChainSrc::Acc, ChainSrc::In(2)),
            ],
        ),
        (
            "affine hard swish affine, the sum read by two steps",
            vec![Conv, Channel, Scalar, Scalar, Scalar, Scalar],
            vec![
                step(ChainOp::Add, ChainSrc::In(0), ChainSrc::In(1)),
                step(ChainOp::Mul, ChainSrc::In(2), ChainSrc::Acc),
                step(ChainOp::Add, ChainSrc::Acc, ChainSrc::In(3)),
                step(
                    ChainOp::HardSigmoid {
                        alpha: (1.0_f32 / 6.0).to_bits(),
                        beta: 0.5_f32.to_bits(),
                    },
                    ChainSrc::Acc,
                    ChainSrc::Acc,
                ),
                step(ChainOp::Mul, ChainSrc::Acc, ChainSrc::Step(2)),
                step(ChainOp::Mul, ChainSrc::In(4), ChainSrc::Acc),
                step(ChainOp::Add, ChainSrc::Acc, ChainSrc::In(5)),
            ],
        ),
    ]
}

/// The chain evaluated on the host, each step one rounded IEEE operation (the hard sigmoid is the oracle's `max(0, min(1, (alpha * x) + beta))`),
/// for the inputs of one element: an independent reading of what the kernels' steps mean, including a step that reads an earlier step's result.
fn host_chain(steps: &[ChainStep], inputs: &[f32]) -> f32 {
    let mut results: Vec<f32> = Vec::new();
    for step in steps {
        let get = |src: ChainSrc| match src {
            ChainSrc::Acc => *results.last().unwrap(),
            ChainSrc::Step(at) => results[at],
            ChainSrc::In(which) => inputs[which],
        };
        let (a, b) = (get(step.lhs), get(step.rhs));
        results.push(match step.op {
            ChainOp::Add => a + b,
            ChainOp::Sub => a - b,
            ChainOp::Mul => a * b,
            ChainOp::Div => a / b,
            ChainOp::HardSigmoid { alpha, beta } => {
                let t = f32::from_bits(alpha) * a;
                let t = t + f32::from_bits(beta);
                if t.is_nan() || t > 1.0 {
                    1.0
                } else if t > 0.0 {
                    t
                } else {
                    0.0
                }
            }
            ChainOp::Erf => unreachable!("no erf in a tail"),
        });
    }
    *results.last().unwrap()
}

#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn check_shape(card: &Arc<Card>, shape: (u64, u64, u64, u64, u64, u64, u64)) -> R<()> {
    let target = target_of(card.info().compute_capability);
    let (n, c, h, w, m, k, pad) = shape;
    let (ho, wo) = (h + 2 * pad - k + 1, w + 2 * pad - k + 1);
    let hw = ho * wo;
    let mut keep = Vec::new();
    let plain = load(
        card,
        conv_mma(target, None).map_err(|e| format!("{e:?}"))?,
        &mut keep,
    )?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + m));
    let x: Vec<f32> = (0..n * c * h * w).map(|_| rng.unit() * 3.0).collect();
    let wt: Vec<f32> = (0..m * c * k * k).map(|_| rng.unit() * 0.2).collect();
    let bias: Vec<f32> = (0..m).map(|_| rng.unit()).collect();
    let channel: Vec<f32> = (0..m).map(|_| rng.unit() * 2.0 + 3.0).collect();
    let scalars = [0.1666667_f32, 0.5, 1.25, -0.3];
    for (name, classes, steps) in chains() {
        let tail = ConvTail {
            name: format!("graph_conv_mma_f16x3_tail_test_{}", classes.len()),
            inputs: classes.clone(),
            steps: steps.clone(),
        };
        let fused = load(
            card,
            conv_mma(target, Some(&tail)).map_err(|e| format!("{e:?}"))?,
            &mut keep,
        )?;
        let chain_kernel = load(
            card,
            chain_f32(target, "graph_chain_test", classes.len(), &steps)
                .map_err(|e| format!("{e:?}"))?,
            &mut keep,
        )?;
        let run = |n_run: u64, x_run: &[f32], residual: &[f32]| -> R<(Vec<u32>, Vec<u32>)> {
            let total = n_run * m * hw;
            let words = [
                c, h, w, m, c, m, k, k, ho, wo, pad, pad, 1, 1, 1, total, 1, 1,
            ];
            let (xb, wb, bb) = (
                upload(card, x_run)?,
                upload(card, &wt)?,
                upload(card, &bias)?,
            );
            let (chb, res) = (upload(card, &channel)?, upload(card, residual)?);
            let sc: Vec<DeviceBuffer> = scalars
                .iter()
                .map(|v| upload(card, &[*v]))
                .collect::<R<_>>()?;
            let threads = conv_mma_threads(total, m);
            let cfg = LaunchConfig {
                grid: [(threads / u64::from(CONV_MMA_BLOCK)) as u32, 1, 1],
                block: [CONV_MMA_BLOCK, 1, 1],
                dynamic_shared_bytes: 0,
            };
            // the unfused road: the plain Conv, then the chain kernel over its result
            let conv_out = card.alloc(total as usize * 4)?;
            let mut args = vec![
                Arg::Ptr(&xb),
                Arg::Ptr(&wb),
                Arg::Ptr(&bb),
                Arg::Ptr(&conv_out),
            ];
            args.extend(words.iter().map(|v| Arg::U32(*v as u32)));
            plain.launch(cfg.grid, cfg.block, 0, &args, None)?;
            let chain_out = card.alloc(total as usize * 4)?;
            let mut scalar_at = 0;
            let mut pointers: Vec<&DeviceBuffer> = Vec::new();
            let mut chain_words: Vec<u32> = Vec::new();
            for class in &classes {
                match class {
                    TailInput::Conv => {
                        pointers.push(&conv_out);
                        chain_words.extend([1, total as u32, u32::MAX]);
                    }
                    TailInput::Element => {
                        pointers.push(&res);
                        chain_words.extend([1, total as u32, u32::MAX]);
                    }
                    TailInput::Channel => {
                        pointers.push(&chb);
                        chain_words.extend([hw as u32, m as u32, u32::MAX]);
                    }
                    TailInput::Scalar => {
                        pointers.push(&sc[scalar_at]);
                        scalar_at += 1;
                        chain_words.extend([1, 1, u32::MAX]);
                    }
                }
            }
            let mut chain_args: Vec<Arg<'_>> = pointers.iter().map(|b| Arg::Ptr(b)).collect();
            chain_args.push(Arg::Ptr(&chain_out));
            chain_args.extend(chain_words.iter().map(|v| Arg::U32(*v)));
            chain_args.push(Arg::U32(total as u32));
            let chain_cfg = launch_config(total)?;
            chain_kernel.launch(chain_cfg.grid, chain_cfg.block, 0, &chain_args, None)?;
            // the fused road
            let fused_out = card.alloc(total as usize * 4)?;
            let mut fused_args = vec![
                Arg::Ptr(&xb),
                Arg::Ptr(&wb),
                Arg::Ptr(&bb),
                Arg::Ptr(&fused_out),
            ];
            let mut scalar_at = 0;
            for class in &classes {
                match class {
                    TailInput::Conv => {}
                    TailInput::Element => fused_args.push(Arg::Ptr(&res)),
                    TailInput::Channel => fused_args.push(Arg::Ptr(&chb)),
                    TailInput::Scalar => {
                        fused_args.push(Arg::Ptr(&sc[scalar_at]));
                        scalar_at += 1;
                    }
                }
            }
            fused_args.extend(words.iter().map(|v| Arg::U32(*v as u32)));
            fused.launch(cfg.grid, cfg.block, 0, &fused_args, None)?;
            card.synchronize()?;
            let conv_bits = download(&conv_out, total as usize)?;
            let chain_bits = download(&chain_out, total as usize)?;
            for at in 0..total as usize {
                let mut inputs = Vec::new();
                let mut scalar_at = 0;
                for class in &classes {
                    inputs.push(match class {
                        TailInput::Conv => f32::from_bits(conv_bits[at]),
                        TailInput::Element => residual[at],
                        TailInput::Channel => channel[(at / hw as usize) % m as usize],
                        TailInput::Scalar => {
                            scalar_at += 1;
                            scalars[scalar_at - 1]
                        }
                    });
                }
                let expected = host_chain(&steps, &inputs);
                assert!(
                    chain_bits[at] == expected.to_bits()
                        || (expected.is_nan() && f32::from_bits(chain_bits[at]).is_nan()),
                    "{name} {shape:?}: element {at}: the chain kernel {:08x}, the host {:08x}",
                    chain_bits[at],
                    expected.to_bits()
                );
            }
            Ok((download(&fused_out, total as usize)?, chain_bits))
        };
        let per_image = (m * hw) as usize;
        let residual: Vec<f32> = (0..n as usize * per_image)
            .map(|_| rng.unit() * 2.0)
            .collect();
        let (fused_bits, unfused_bits) = run(n, &x, &residual)?;
        let same =
            |a: u32, b: u32| a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan());
        for (at, (a, b)) in fused_bits.iter().zip(&unfused_bits).enumerate() {
            assert!(
                same(*a, *b),
                "{name} {shape:?}: element {at}: fused {a:08x}, plain Conv then chain {b:08x}"
            );
        }
        // each image of the batch is the same bits alone
        let image = (c * h * w) as usize;
        for ni in 0..n as usize {
            let (alone, _) = run(
                1,
                &x[ni * image..(ni + 1) * image],
                &residual[ni * per_image..(ni + 1) * per_image],
            )?;
            assert_eq!(
                alone,
                fused_bits[ni * per_image..(ni + 1) * per_image],
                "{name} {shape:?}: image {ni} alone against the batch"
            );
        }
    }
    Ok(())
}

/// **The Conv with a chain in its epilogue answers the Conv then the chain bit for bit**, and an image has the same bits alone and in a batch.
///
/// **Mutation.** Swap a step's operands, read a per-filter input at the wrong index, drop the guard on a partial tile's loads, or change a step's
/// operation: a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_fused_tail_answers_the_conv_then_the_chain() {
    let card = Driver::load().unwrap().open(0).unwrap();
    for shape in SHAPES {
        check_shape(&card, shape).unwrap();
    }
}

/// One kernel with a tail against its plain self: the kernel without a tail, then the chain kernel over its result, against the kernel with the tail
/// (`build` makes it), for every chain of [`chains`] (the Conv's `Channel` class is the output's filter, its pixels per filter are `hw`) over `outputs`
/// results of `filters` filters; and the chain kernel against the chain on the host.
#[allow(clippy::too_many_arguments, clippy::cast_possible_truncation)]
fn check_tail_kernel(
    card: &Arc<Card>,
    label: &str,
    plain: &Function,
    build: &dyn Fn(&ConvTail) -> PtxKernel,
    threads: u64,
    heads: &[&DeviceBuffer],
    words: &[u32],
    outputs: u64,
    hw: u64,
    filters: u64,
) -> R<()> {
    let target = target_of(card.info().compute_capability);
    let mut keep = Vec::new();
    let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ outputs);
    let cfg = launch_config(threads)?;
    let channel: Vec<f32> = (0..filters).map(|_| rng.unit() * 2.0 + 3.0).collect();
    let residual: Vec<f32> = (0..outputs).map(|_| rng.unit() * 2.0).collect();
    let scalars = [0.1666667_f32, 0.5, 1.25, -0.3];
    let (chb, res) = (upload(card, &channel)?, upload(card, &residual)?);
    let sc: Vec<DeviceBuffer> = scalars
        .iter()
        .map(|v| upload(card, &[*v]))
        .collect::<R<_>>()?;
    let conv_out = card.alloc(outputs as usize * 4)?;
    let mut args: Vec<Arg<'_>> = heads.iter().map(|b| Arg::Ptr(b)).collect();
    args.push(Arg::Ptr(&conv_out));
    args.extend(words.iter().map(|v| Arg::U32(*v)));
    plain.launch(cfg.grid, cfg.block, 0, &args, None)?;
    card.synchronize()?;
    let conv_bits = download(&conv_out, outputs as usize)?;
    for (name, classes, steps) in chains() {
        let tail = ConvTail {
            name: format!("graph_tail_test_{}", classes.len()),
            inputs: classes.clone(),
            steps: steps.clone(),
        };
        let fused = load(card, build(&tail), &mut keep)?;
        let chain_kernel = load(
            card,
            chain_f32(target, "graph_chain_test", classes.len(), &steps)
                .map_err(|e| format!("{e:?}"))?,
            &mut keep,
        )?;
        let chain_out = card.alloc(outputs as usize * 4)?;
        let mut scalar_at = 0;
        let mut pointers: Vec<&DeviceBuffer> = Vec::new();
        let mut chain_words: Vec<u32> = Vec::new();
        let mut fused_extra: Vec<&DeviceBuffer> = Vec::new();
        for class in &classes {
            match class {
                TailInput::Conv => {
                    pointers.push(&conv_out);
                    chain_words.extend([1, outputs as u32, u32::MAX]);
                }
                TailInput::Element => {
                    pointers.push(&res);
                    fused_extra.push(&res);
                    chain_words.extend([1, outputs as u32, u32::MAX]);
                }
                TailInput::Channel => {
                    pointers.push(&chb);
                    fused_extra.push(&chb);
                    chain_words.extend([hw as u32, filters as u32, u32::MAX]);
                }
                TailInput::Scalar => {
                    pointers.push(&sc[scalar_at]);
                    fused_extra.push(&sc[scalar_at]);
                    scalar_at += 1;
                    chain_words.extend([1, 1, u32::MAX]);
                }
            }
        }
        let mut chain_args: Vec<Arg<'_>> = pointers.iter().map(|b| Arg::Ptr(b)).collect();
        chain_args.push(Arg::Ptr(&chain_out));
        chain_args.extend(chain_words.iter().map(|v| Arg::U32(*v)));
        chain_args.push(Arg::U32(outputs as u32));
        let chain_cfg = launch_config(outputs)?;
        chain_kernel.launch(chain_cfg.grid, chain_cfg.block, 0, &chain_args, None)?;
        let fused_out = card.alloc(outputs as usize * 4)?;
        let mut fused_args: Vec<Arg<'_>> = heads.iter().map(|b| Arg::Ptr(b)).collect();
        fused_args.push(Arg::Ptr(&fused_out));
        fused_args.extend(fused_extra.iter().map(|b| Arg::Ptr(b)));
        fused_args.extend(words.iter().map(|v| Arg::U32(*v)));
        fused.launch(cfg.grid, cfg.block, 0, &fused_args, None)?;
        card.synchronize()?;
        let (fused_bits, chain_bits) = (
            download(&fused_out, outputs as usize)?,
            download(&chain_out, outputs as usize)?,
        );
        for at in 0..outputs as usize {
            let mut inputs = Vec::new();
            let mut scalar_at = 0;
            for class in &classes {
                inputs.push(match class {
                    TailInput::Conv => f32::from_bits(conv_bits[at]),
                    TailInput::Element => residual[at],
                    TailInput::Channel => channel[(at / hw as usize) % filters as usize],
                    TailInput::Scalar => {
                        scalar_at += 1;
                        scalars[scalar_at - 1]
                    }
                });
            }
            let expected = host_chain(&steps, &inputs).to_bits();
            let same = |a: u32, b: u32| {
                a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
            };
            assert!(
                same(chain_bits[at], expected),
                "{label} {name}: element {at}: the chain kernel {:08x}, the host {expected:08x}",
                chain_bits[at]
            );
            assert!(
                same(fused_bits[at], chain_bits[at]),
                "{label} {name}: element {at}: fused {:08x}, plain kernel then chain {:08x}",
                fused_bits[at],
                chain_bits[at]
            );
        }
    }
    Ok(())
}

/// **The depthwise Conv with a chain in its epilogue answers the plain depthwise Conv then the chain bit for bit**, over partial tiles, both strides and
/// padding on any side.
///
/// **Mutation.** Read a per-filter input at the element index, drop the last tile column's guard, or stage a padding position as anything but `+0.0`:
/// a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_depthwise_tail_answers_the_conv_then_the_chain() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(card.info().compute_capability);
    let mut keep = Vec::new();
    let plain = load(&card, conv_depthwise3_f32(target, None).unwrap(), &mut keep).unwrap();
    // (n, c, h, w, stride, pads [top, left, bottom, right])
    for (n, c, h, w, stride, pads) in [
        (1_u64, 3_u64, 20_u64, 23_u64, 1_u64, [1_u64, 1, 1, 1]),
        (2, 5, 37, 45, 1, [1, 1, 1, 1]),
        (2, 4, 71, 133, 2, [0, 1, 1, 0]),
        (1, 7, 9, 9, 2, [1, 1, 1, 1]),
        (3, 2, 8, 33, 1, [0, 0, 0, 0]),
    ] {
        let (ho, wo) = (
            (h + pads[0] + pads[2] - 3) / stride + 1,
            (w + pads[1] + pads[3] - 3) / stride + 1,
        );
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + h));
        let x: Vec<f32> = (0..n * c * h * w).map(|_| rng.unit() * 3.0).collect();
        let wt: Vec<f32> = (0..c * 9).map(|_| rng.unit() * 0.5).collect();
        let bias: Vec<f32> = (0..c).map(|_| rng.unit()).collect();
        let (xb, wb, bb) = (
            upload(&card, &x).unwrap(),
            upload(&card, &wt).unwrap(),
            upload(&card, &bias).unwrap(),
        );
        let outputs = n * c * ho * wo;
        let words: Vec<u32> = [
            c, h, w, c, 1, 1, 3, 3, ho, wo, pads[0], pads[1], stride, stride, 1, outputs, 1, 1,
        ]
        .iter()
        .map(|v| *v as u32)
        .collect();
        check_tail_kernel(
            &card,
            &format!("depthwise {n}x{c}x{h}x{w} stride {stride}"),
            &plain,
            &|tail| conv_depthwise3_f32(target, Some(tail)).unwrap(),
            conv_depthwise3_threads(n * c, ho, wo),
            &[&xb, &wb, &bb],
            &words,
            outputs,
            ho * wo,
            c,
        )
        .unwrap();
    }
}

/// **The ConvTranspose with a chain in its epilogue answers the plain ConvTranspose then the chain bit for bit**, for windows of 1, 4, 8, 9 and 16 taps
/// (a thread owns four taps, so the last group is partial).
///
/// **Mutation.** Store a tap the window does not have, read a per-filter input at the element index, or step the weight index by the wrong stride:
/// a comparison fails.
#[test]
#[ignore = "opens card 0"]
fn the_convtranspose_tail_answers_the_conv_then_the_chain() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(card.info().compute_capability);
    let mut keep = Vec::new();
    let plain = load(&card, convtranspose_f32(target, None).unwrap(), &mut keep).unwrap();
    // (n, channels, h, w, filters, kh, kw)
    for (n, c, h, w, m, kh, kw) in [
        (1_u64, 6_u64, 9_u64, 11_u64, 8_u64, 2_u64, 2_u64),
        (2, 5, 7, 3, 6, 1, 8),
        (1, 4, 5, 5, 3, 3, 3),
        (1, 3, 4, 6, 70, 4, 4),
        (2, 3, 3, 3, 4, 1, 1),
    ] {
        let (ho, wo) = (h * kh, w * kw);
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + h + kh));
        let x: Vec<f32> = (0..n * c * h * w).map(|_| rng.unit() * 3.0).collect();
        let wt: Vec<f32> = (0..c * m * kh * kw).map(|_| rng.unit() * 0.5).collect();
        let bias: Vec<f32> = (0..m).map(|_| rng.unit()).collect();
        let (xb, wb, bb) = (
            upload(&card, &x).unwrap(),
            upload(&card, &wt).unwrap(),
            upload(&card, &bias).unwrap(),
        );
        let outputs = n * m * ho * wo;
        let words: Vec<u32> = [c, h, w, m, kh, kw, ho, wo, 1, outputs]
            .iter()
            .map(|v| *v as u32)
            .collect();
        check_tail_kernel(
            &card,
            &format!("convtranspose {n}x{c}x{h}x{w} -> {m} {kh}x{kw}"),
            &plain,
            &|tail| convtranspose_f32(target, Some(tail)).unwrap(),
            convtranspose_threads(outputs, kh * kw),
            &[&xb, &wb, &bb],
            &words,
            outputs,
            ho * wo,
            m,
        )
        .unwrap();
    }
}
