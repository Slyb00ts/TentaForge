// =============================================================================
// File: graph_conv_split.rs
// Description: The split pointwise Conv (`conv_pointwise_split_f32` and `conv_split_combine_f32`) on a real card: every tile at every count
//              of parts answers the split's definition (each part the ordered sum of its channels from +0.0, the parts added in ascending
//              order, then the bias), over shapes whose last tile, last chunk and last parts are partial or empty, with and without a bias,
//              and with NaNs, infinities, signed zeros and subnormals planted; each image is the same bits alone and in a batch; every row
//              the card's table names at 1 to 4 images answers the definition; and the combine with a chain in its epilogue answers the plain
//              combine then the chain kernel; and every split holds the CPU backend's Conv, the oracle, within the class the NVIDIA
//              realization declares for Conv (`dot-bound`). Ignored by default (a GPU process on card 0).
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test graph_conv_split -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{ConvTail, TailInput};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    ChainOp, ChainSrc, ChainStep, PointwiseTile, chain_f32, conv_pointwise_split_f32,
    conv_split_combine_f32, launch_config, pointwise_split, pointwise_split_span,
    pointwise_split_tiles,
};
use tenta_backend_nvidia::kernel::Target;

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

/// The mark and the length of the band a result buffer carries past its last element.
const GUARD: f32 = -123_456.79;
const GUARD_BAND: usize = 4096;

/// One pointwise Conv: `(images, channels, height, width, filters)`.
type Shape = (u64, u64, u64, u64, u64);

/// Supertonic-3's split Convs, and shapes whose last tile, last chunk of 16 channels and last parts are partial or empty.
const SHAPES: [Shape; 6] = [
    (2, 2048, 1, 96, 512),
    (1, 1024, 1, 90, 256),
    (2, 512, 1, 96, 144),
    (3, 600, 3, 7, 70),
    (1, 513, 1, 17, 33),
    (2, 129, 4, 4, 5),
];

/// The counts of parts every tile is run at.
const PARTS: [u64; 6] = [2, 3, 4, 6, 8, 16];

/// The Conv's words (`CONV_WORDS`) for `n` images of `shape`.
#[allow(clippy::cast_possible_truncation)]
fn words_of(shape: Shape, has_bias: u64, n: u64) -> Vec<u32> {
    let (_, c, h, w, m) = shape;
    [
        c,
        h,
        w,
        m,
        c,
        m,
        1,
        1,
        h,
        w,
        0,
        0,
        1,
        1,
        has_bias,
        n * m * h * w,
        1,
        1,
    ]
    .iter()
    .map(|v| *v as u32)
    .collect()
}

/// The values a Conv is given: random, with every special planted where `special` asks.
fn operands(shape: Shape, special: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (n, c, h, w, m) = shape;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + h * 7 + m));
    let mut x: Vec<f32> = (0..n * c * h * w).map(|_| rng.unit() * 3.0).collect();
    let mut wt: Vec<f32> = (0..m * c).map(|_| rng.unit() * 0.2).collect();
    let bias: Vec<f32> = (0..m).map(|_| rng.unit()).collect();
    if special {
        let marks = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            1.0e-40,
            -1.0e-40,
            f32::MAX,
            f32::MIN_POSITIVE,
        ];
        for (at, mark) in marks.iter().cycle().take(4 * marks.len()).enumerate() {
            let xi = rng.next() as usize % x.len();
            x[xi] = *mark;
            if at % 3 == 0 {
                let wi = rng.next() as usize % wt.len();
                wt[wi] = *mark;
            }
        }
        // a filter of zeros and a filter of negative zeros: its parts are signed zeros
        let per = c as usize;
        for value in wt.iter_mut().take(per) {
            *value = 0.0;
        }
        if m > 1 {
            for value in wt.iter_mut().skip(per).take(per) {
                *value = -0.0;
            }
        }
    }
    (x, wt, bias)
}

/// **The split's definition** on the host: each part the ordered sum of its channels' rounded products from `+0.0`, the parts added in
/// ascending order, then the bias.
#[allow(clippy::cast_possible_truncation)]
fn definition(shape: Shape, parts: u64, x: &[f32], wt: &[f32], bias: Option<&[f32]>) -> Vec<f32> {
    let (n, c, h, w, m) = shape;
    let (c, plane, m) = (c as usize, (h * w) as usize, m as usize);
    let span = pointwise_split_span(c as u64, parts) as usize;
    let mut out = vec![0.0_f32; n as usize * m * plane];
    for image in 0..n as usize {
        for filter in 0..m {
            for pixel in 0..plane {
                let mut acc = 0.0_f32;
                for part in 0..parts as usize {
                    let mut sum = 0.0_f32;
                    for channel in (part * span).min(c)..((part + 1) * span).min(c) {
                        let product =
                            x[(image * c + channel) * plane + pixel] * wt[filter * c + channel];
                        sum += product;
                    }
                    acc = if part == 0 { sum } else { acc + sum };
                }
                if let Some(bias) = bias {
                    acc += bias[filter];
                }
                out[(image * m + filter) * plane + pixel] = acc;
            }
        }
    }
    out
}

fn same(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

/// The split and the combine for `n` images of `x`, with the bands past the parts and the result checked.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn run_split(
    card: &Arc<Card>,
    target: Target,
    (split, combine): (&Function, &Function),
    tile: PointwiseTile,
    parts: u64,
    shape: Shape,
    n: u64,
    x: &[f32],
    wb: &DeviceBuffer,
    bb: &DeviceBuffer,
    has_bias: u64,
    tail: &[&DeviceBuffer],
) -> R<Vec<u32>> {
    let (_, c, h, w, m) = shape;
    let total = (n * m * h * w) as usize;
    let xb = upload(card, x)?;
    let scratch = upload(card, &vec![GUARD; parts as usize * total + GUARD_BAND])?;
    let out = upload(card, &vec![GUARD; total + GUARD_BAND])?;
    let words = words_of(shape, has_bias, n);
    let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(wb), Arg::Ptr(&scratch)];
    args.extend(words.iter().map(|v| Arg::U32(*v)));
    args.push(Arg::U32(pointwise_split_span(c, parts) as u32));
    let (_, _, block) = tile.shape(target);
    let blocks = parts * tile.threads(target, total as u64, m) / u64::from(block);
    split.launch([blocks as u32, 1, 1], [block, 1, 1], 0, &args, None)?;
    let mut args = vec![Arg::Ptr(&scratch), Arg::Ptr(bb), Arg::Ptr(&out)];
    args.extend(tail.iter().map(|b| Arg::Ptr(b)));
    args.extend(words.iter().map(|v| Arg::U32(*v)));
    args.push(Arg::U32(parts as u32));
    let cfg = launch_config(total as u64)?;
    combine.launch(cfg.grid, cfg.block, 0, &args, None)?;
    card.synchronize()?;
    let written = download(&scratch, parts as usize * total + GUARD_BAND)?;
    assert!(
        written[parts as usize * total..]
            .iter()
            .all(|b| *b == GUARD.to_bits()),
        "{tile:?}/{parts} {shape:?}: a part stored past the last element"
    );
    let bits = download(&out, total + GUARD_BAND)?;
    assert!(
        bits[total..].iter().all(|b| *b == GUARD.to_bits()),
        "{tile:?}/{parts} {shape:?}: a store past the last element"
    );
    Ok(bits[..total].to_vec())
}

/// The images of `x` one at a time: each image's bits alone, in batch order.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn run_alone(
    card: &Arc<Card>,
    target: Target,
    kernels: (&Function, &Function),
    tile: PointwiseTile,
    parts: u64,
    shape: Shape,
    x: &[f32],
    wb: &DeviceBuffer,
    bb: &DeviceBuffer,
    has_bias: u64,
) -> R<Vec<u32>> {
    let (n, c, h, w, _) = shape;
    let per = (c * h * w) as usize;
    let mut bits = Vec::new();
    for image in 0..n as usize {
        let one = &x[image * per..(image + 1) * per];
        bits.extend(run_split(
            card,
            target,
            kernels,
            tile,
            parts,
            shape,
            1,
            one,
            wb,
            bb,
            has_bias,
            &[],
        )?);
    }
    Ok(bits)
}

/// Compares the card's result with the definition, NaN for NaN and every other value bit for bit.
fn assert_definition(label: &str, got: &[u32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{label}: the count of outputs");
    let wrong = got
        .iter()
        .zip(want)
        .filter(|(g, w)| !same(**g, w.to_bits()))
        .count();
    let first = got
        .iter()
        .zip(want)
        .position(|(g, w)| !same(*g, w.to_bits()));
    assert_eq!(
        wrong,
        0,
        "{label}: {wrong} outputs differ from the definition, first at {first:?} ({:?} against {:?})",
        first.map(|at| f32::from_bits(got[at])),
        first.map(|at| want[at])
    );
}

/// **Every tile at every count of parts answers the split's definition**, with and without a bias, specials planted, and each image has
/// the same bits alone and in its batch.
///
/// **Mutation.** Sum a part's channels in another order or from another start, fuse a product into its sum, cut the parts at another
/// span, add the parts in another order or start them from anything but the first part, add the bias before the last part, let an empty
/// part store anything but `+0.0`, or drop a guard of a part's or the result's stores: a comparison fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::cast_possible_truncation)]
fn every_split_answers_its_definition_alone_and_in_a_batch() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let mut keep = Vec::new();
    let combine = load(
        &card,
        conv_split_combine_f32(target, None, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    let splits: Vec<(PointwiseTile, Function)> = PointwiseTile::ALL
        .iter()
        .map(|&tile| {
            (
                tile,
                load(
                    &card,
                    conv_pointwise_split_f32(target, tile, &[]).unwrap(),
                    &mut keep,
                )
                .unwrap(),
            )
        })
        .collect();
    let mut checked = 0;
    for shape in SHAPES {
        for special in [false, true] {
            let (x, wt, bias) = operands(shape, special);
            let (wb, bb) = (upload(&card, &wt).unwrap(), upload(&card, &bias).unwrap());
            for parts in PARTS {
                for has_bias in [0, 1] {
                    let want = definition(
                        shape,
                        parts,
                        &x,
                        &wt,
                        (has_bias == 1).then_some(bias.as_slice()),
                    );
                    for (tile, split) in &splits {
                        let label =
                            format!("{tile:?}/{parts} {shape:?} special {special} bias {has_bias}");
                        let kernels = (split, &combine);
                        let got = run_split(
                            &card,
                            target,
                            kernels,
                            *tile,
                            parts,
                            shape,
                            shape.0,
                            &x,
                            &wb,
                            &bb,
                            has_bias,
                            &[],
                        )
                        .unwrap();
                        assert_definition(&label, &got, &want);
                        let alone = run_alone(
                            &card, target, kernels, *tile, parts, shape, &x, &wb, &bb, has_bias,
                        )
                        .unwrap();
                        assert_eq!(
                            alone, got,
                            "{label}: an image alone is not its bits in the batch"
                        );
                        checked += 1;
                    }
                }
            }
        }
    }
    println!("{checked} splits answer their definition alone and in a batch");
}

/// **Every split holds the CPU oracle within the Conv's declared class** (`dot-bound`, `tenta_ir::onnx_registry`'s NVIDIA realization):
/// `|y - y_ref| <= 2 gamma_n (sum |x w| + |b|) + 2 n 2^-149` with `n` the channels and one, `gamma_n = n u / (1 - n u)`, `u = 2^-24`, in
/// binary64, against `tenta_backend_cpu::graph_kernels::conv_f32`; a reference that is not finite is matched NaN for NaN and bit for bit
/// otherwise. Every tile at every count of parts, specials planted.
///
/// **Mutation.** Drop a part, add one twice, or read a channel of another part: the bound fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn every_split_holds_the_cpu_oracle_within_the_conv_class() {
    use tenta_backend_cpu::graph_kernels as cpu;
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let mut keep = Vec::new();
    let combine = load(
        &card,
        conv_split_combine_f32(target, None, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    let splits: Vec<(PointwiseTile, Function)> = PointwiseTile::ALL
        .iter()
        .map(|&tile| {
            (
                tile,
                load(
                    &card,
                    conv_pointwise_split_f32(target, tile, &[]).unwrap(),
                    &mut keep,
                )
                .unwrap(),
            )
        })
        .collect();
    let bytes = |values: &[f32]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>()
    };
    let (mut identical, mut elements, mut worst) = (0_usize, 0_usize, 0.0_f64);
    for shape in SHAPES {
        let (n, c, h, w, m) = shape;
        for special in [false, true] {
            let (x, wt, bias) = operands(shape, special);
            let mut want = vec![0_u8; (n * m * h * w) as usize * 4];
            cpu::conv_f32(
                &bytes(&x),
                cpu::Dims::of(&[n, c, h, w]).unwrap(),
                &bytes(&wt),
                cpu::Dims::of(&[m, c, 1, 1]).unwrap(),
                Some(&bytes(&bias)),
                cpu::ConvParams {
                    group: 1,
                    kernel: [1, 1],
                    pads: [0; 4],
                    strides: [1, 1],
                    dilations: [1, 1],
                },
                &mut want,
                cpu::Dims::of(&[n, m, h, w]).unwrap(),
            );
            let want: Vec<f32> = want
                .chunks(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect();
            // each output's bound from its own products, in binary64
            let plane = (h * w) as usize;
            let terms = c + 1;
            let u = 2_f64.powi(-24);
            let gamma = terms as f64 * u / (1.0 - terms as f64 * u);
            let floor = 2.0 * terms as f64 * 2_f64.powi(-149);
            let bound = |at: usize| {
                let (image, filter, pixel) = (
                    at / (m as usize * plane),
                    (at / plane) % m as usize,
                    at % plane,
                );
                let products: f64 = (0..c as usize)
                    .map(|channel| {
                        (f64::from(x[(image * c as usize + channel) * plane + pixel])
                            * f64::from(wt[filter * c as usize + channel]))
                        .abs()
                    })
                    .sum();
                2.0 * gamma * (products + f64::from(bias[filter]).abs()) + floor
            };
            let (wb, bb) = (upload(&card, &wt).unwrap(), upload(&card, &bias).unwrap());
            for parts in PARTS {
                for (tile, split) in &splits {
                    let got = run_split(
                        &card,
                        target,
                        (split, &combine),
                        *tile,
                        parts,
                        shape,
                        n,
                        &x,
                        &wb,
                        &bb,
                        1,
                        &[],
                    )
                    .unwrap();
                    for (at, (g, r)) in got.iter().zip(&want).enumerate() {
                        let y = f32::from_bits(*g);
                        elements += 1;
                        identical += usize::from(same(*g, r.to_bits()));
                        if !r.is_finite() {
                            assert!(
                                same(*g, r.to_bits()),
                                "{tile:?}/{parts} {shape:?} at {at}: {y} against {r}"
                            );
                            continue;
                        }
                        let limit = bound(at);
                        let error = (f64::from(y) - f64::from(*r)).abs();
                        assert!(
                            error <= limit,
                            "{tile:?}/{parts} {shape:?} special {special} at {at}: {y} against {r}, error {error:e} past {limit:e}"
                        );
                        if limit > 0.0 {
                            worst = worst.max(error / limit);
                        }
                    }
                }
            }
        }
    }
    println!(
        "{elements} outputs within the Conv's class, {identical} identical to the oracle, worst error {worst:.3e} of its bound"
    );
}

/// **Every row the card's table names answers the definition** at 1 to 4 images, for Supertonic-3's Convs and a grid of shapes around the
/// table's edges, and names a tile the load builds; the row is the same at every image count.
///
/// **Mutation.** Let the table read the images, name a tile the target does not build, or let its row break the definition: an assertion
/// fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::cast_possible_truncation)]
fn the_rows_the_table_names_answer_the_definition() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let mut keep = Vec::new();
    let combine = load(
        &card,
        conv_split_combine_f32(target, None, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    let splits: Vec<(PointwiseTile, Function)> = pointwise_split_tiles(target)
        .iter()
        .map(|&tile| {
            (
                tile,
                load(
                    &card,
                    conv_pointwise_split_f32(target, tile, &[]).unwrap(),
                    &mut keep,
                )
                .unwrap(),
            )
        })
        .collect();
    let mut named = 0;
    for (c, m, p) in [
        (2048, 512, 96),
        (1024, 256, 90),
        (512, 144, 96),
        (512, 2048, 96),
        (2048, 512, 576),
        (512, 256, 48),
        (768, 96, 64),
        (511, 64, 16),
        (4096, 32, 16),
    ] {
        let row = pointwise_split(target, c, m, p);
        for images in 1..=4 {
            let shape = (images, c, 1, p, m);
            assert_eq!(
                pointwise_split(target, c, m, p),
                row,
                "{shape:?}: the row is the same at every image count"
            );
            let Some((tile, parts)) = row else { continue };
            let split = splits
                .iter()
                .find(|(built, _)| *built == tile)
                .map(|(_, function)| function)
                .unwrap_or_else(|| {
                    panic!("{shape:?}: the table names {tile:?}, which the target does not build")
                });
            let (x, wt, bias) = operands(shape, true);
            let (wb, bb) = (upload(&card, &wt).unwrap(), upload(&card, &bias).unwrap());
            let want = definition(shape, parts, &x, &wt, Some(&bias));
            let kernels = (split, &combine);
            let got = run_split(
                &card,
                target,
                kernels,
                tile,
                parts,
                shape,
                images,
                &x,
                &wb,
                &bb,
                1,
                &[],
            )
            .unwrap();
            assert_definition(&format!("{tile:?}/{parts} {shape:?}"), &got, &want);
            let alone =
                run_alone(&card, target, kernels, tile, parts, shape, &x, &wb, &bb, 1).unwrap();
            assert_eq!(
                alone, got,
                "{shape:?}: an image alone is not its bits in the batch"
            );
            named += 1;
        }
    }
    println!("{named} rows the table names answer the definition");
}

/// **The combine with a chain in its epilogue answers the plain combine, then the chain kernel**, bit for bit, for a lone relu, silu, the erf GELU and a
/// chain over a per-filter, a scalar and a per-element input.
///
/// **Mutation.** Run the tail before the bias, read a tail input at another index or filter, or run a step out of order: a comparison fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn the_split_tail_answers_the_combine_then_the_chain() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let mut keep = Vec::new();
    let step = |op, lhs, rhs| ChainStep { op, lhs, rhs };
    let chains: Vec<(&str, Vec<TailInput>, Vec<ChainStep>)> = vec![
        (
            "a lone relu",
            vec![TailInput::Conv],
            vec![step(ChainOp::Relu, ChainSrc::In(0), ChainSrc::In(0))],
        ),
        (
            "silu",
            vec![TailInput::Conv],
            vec![
                step(ChainOp::Sigmoid, ChainSrc::In(0), ChainSrc::In(0)),
                step(ChainOp::Mul, ChainSrc::In(0), ChainSrc::Acc),
            ],
        ),
        (
            "the erf GELU",
            vec![
                TailInput::Conv,
                TailInput::Scalar,
                TailInput::Channel,
                TailInput::Scalar,
            ],
            vec![
                step(ChainOp::Div, ChainSrc::In(0), ChainSrc::In(1)),
                step(ChainOp::Erf, ChainSrc::Acc, ChainSrc::Acc),
                step(ChainOp::Add, ChainSrc::Acc, ChainSrc::In(2)),
                step(ChainOp::Mul, ChainSrc::In(0), ChainSrc::Acc),
                step(ChainOp::Mul, ChainSrc::Acc, ChainSrc::In(3)),
            ],
        ),
        (
            "per-filter sum, scale, residual",
            vec![
                TailInput::Conv,
                TailInput::Channel,
                TailInput::Scalar,
                TailInput::Element,
            ],
            vec![
                step(ChainOp::Add, ChainSrc::In(0), ChainSrc::In(1)),
                step(ChainOp::Mul, ChainSrc::In(2), ChainSrc::Acc),
                step(ChainOp::Sub, ChainSrc::Acc, ChainSrc::In(3)),
            ],
        ),
        (
            "a speech block's end: a per-filter scale, a residual, a mask over the frames twice",
            vec![
                TailInput::Conv,
                TailInput::Channel,
                TailInput::Element,
                TailInput::Position,
            ],
            vec![
                step(ChainOp::Mul, ChainSrc::In(1), ChainSrc::In(0)),
                step(ChainOp::Add, ChainSrc::In(2), ChainSrc::Acc),
                step(ChainOp::Mul, ChainSrc::Acc, ChainSrc::In(3)),
                step(ChainOp::Mul, ChainSrc::Acc, ChainSrc::In(3)),
            ],
        ),
    ];
    let combine = load(
        &card,
        conv_split_combine_f32(target, None, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    let (tile, parts) = (PointwiseTile::Half, 4);
    let split = load(
        &card,
        conv_pointwise_split_f32(target, tile, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    for shape in [SHAPES[2], SHAPES[3], SHAPES[5]] {
        let (n, _, h, w, m) = shape;
        let (x, wt, bias) = operands(shape, false);
        let (wb, bb) = (upload(&card, &wt).unwrap(), upload(&card, &bias).unwrap());
        let total = (n * m * h * w) as usize;
        let plain = run_split(
            &card,
            target,
            (&split, &combine),
            tile,
            parts,
            shape,
            n,
            &x,
            &wb,
            &bb,
            1,
            &[],
        )
        .unwrap();
        let plain_values: Vec<f32> = plain.iter().map(|b| f32::from_bits(*b)).collect();
        let conv_out = upload(&card, &plain_values).unwrap();
        let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ total as u64);
        let channel: Vec<f32> = (0..m).map(|_| rng.unit() * 2.0 + 3.0).collect();
        let residual: Vec<f32> = (0..total).map(|_| rng.unit() * 2.0).collect();
        // a mask over the frames, `[N, 1, H, W]`: a different value at each image's pixel
        let positions: Vec<f32> = (0..n * h * w)
            .map(|i| {
                (u32::try_from(i).unwrap().wrapping_mul(2_654_435_761) >> 20) as f32 / 4096.0 + 0.5
            })
            .collect();
        let (chb, res, scalar, pos) = (
            upload(&card, &channel).unwrap(),
            upload(&card, &residual).unwrap(),
            upload(&card, &[1.25]).unwrap(),
            upload(&card, &positions).unwrap(),
        );
        for (name, classes, steps) in &chains {
            let tail = ConvTail {
                name: "graph_conv_split_combine_tail_test".to_owned(),
                inputs: classes.clone(),
                steps: steps.clone(),
            };
            let fused = load(
                &card,
                conv_split_combine_f32(target, Some(&tail), &[]).unwrap(),
                &mut keep,
            )
            .unwrap();
            let chain_kernel = load(
                &card,
                chain_f32(target, "graph_chain_test", classes.len(), &[], steps, &[]).unwrap(),
                &mut keep,
            )
            .unwrap();
            let mut chain_args: Vec<Arg<'_>> = Vec::new();
            let mut chain_words: Vec<u32> = Vec::new();
            let mut extra: Vec<&DeviceBuffer> = Vec::new();
            for class in classes {
                let (buffer, words) = match class {
                    TailInput::Conv => (&conv_out, [1, total as u32, u32::MAX]),
                    TailInput::Element => (&res, [1, total as u32, u32::MAX]),
                    TailInput::Channel => (&chb, [(h * w) as u32, m as u32, u32::MAX]),
                    TailInput::Scalar => (&scalar, [1, 1, u32::MAX]),
                    TailInput::Position => (&pos, [1, (h * w) as u32, (m * h * w) as u32]),
                    TailInput::Pixel => (&pos, [1, (h * w) as u32, u32::MAX]),
                };
                chain_args.push(Arg::Ptr(buffer));
                chain_words.extend(words);
                if *class != TailInput::Conv {
                    extra.push(buffer);
                }
            }
            let chain_out = card.alloc(total * 4).unwrap();
            chain_args.push(Arg::Ptr(&chain_out));
            chain_args.extend(chain_words.iter().map(|v| Arg::U32(*v)));
            chain_args.push(Arg::U32(total as u32));
            let cfg = launch_config(total as u64).unwrap();
            chain_kernel
                .launch(cfg.grid, cfg.block, 0, &chain_args, None)
                .unwrap();
            card.synchronize().unwrap();
            let want = download(&chain_out, total).unwrap();
            let got = run_split(
                &card,
                target,
                (&split, &fused),
                tile,
                parts,
                shape,
                n,
                &x,
                &wb,
                &bb,
                1,
                &extra,
            )
            .unwrap();
            let wrong = got
                .iter()
                .zip(&want)
                .filter(|(g, w)| !same(**g, **w))
                .count();
            assert_eq!(
                wrong, 0,
                "{name} {shape:?}: {wrong} outputs differ from the combine then the chain"
            );
        }
    }
}
