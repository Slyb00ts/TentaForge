// =============================================================================
// File: graph_conv_tile3.rs
// Description: The tiled 3x3 Conv (`conv_tile3_f32`) on a real card: every row it builds (stride 1 and 2, one and two filters a thread,
//              every patch) answers the direct 3x3 kernel bit for bit, over maps that leave ragged last tiles, rows and filter groups,
//              channel counts that leave a partial stage, padding on any side, batches, with and without a bias, and with NaNs, infinities,
//              signed zeros and subnormals planted in the input and the weights; each image of a batch is the same bits alone; every row the
//              card's table names for a shape at 1 to 16 images answers the direct kernel; and the kernel with a chain in its epilogue answers
//              its plain self then the chain kernel. Ignored by default (a GPU process on card 0).
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test graph_conv_tile3 -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{ConvTail, TailInput};
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    ChainOp, ChainSrc, ChainStep, GRAPH_KERNEL_BLOCK, TILE3_PATCHES, Tile3, chain_f32,
    conv_direct3_f32, conv_tile3, conv_tile3_f32, conv_tile3_rows, conv_tile3_threads,
    launch_config,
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

/// The mark and the length of the band a result buffer carries past its last element.
const GUARD: f32 = -123_456.79;
const GUARD_BAND: usize = 4096;

/// Every row the kernel builds: both strides, one and two filters a thread, every patch.
fn every_row() -> Vec<(u32, u32, [u32; 2])> {
    let mut rows = Vec::new();
    for stride in [1, 2] {
        for filters in [1, 2] {
            for patch in TILE3_PATCHES {
                rows.push((stride, filters, patch));
            }
        }
    }
    rows
}

/// One Conv: `(n, c, h, w, m, pads [top, left, bottom, right])`; the stride is the tile's.
type Shape = (u64, u64, u64, u64, u64, [u64; 4]);

/// Maps of the served detectors and shapes whose last tile, last patch row and column, last filter group and last stage are partial.
const SHAPES: [Shape; 9] = [
    (1, 64, 80, 80, 64, [1, 1, 1, 1]),
    (1, 128, 20, 20, 128, [1, 1, 1, 1]),
    (2, 17, 21, 23, 33, [1, 1, 1, 1]),
    (3, 9, 9, 13, 5, [0, 0, 0, 0]),
    (1, 51, 40, 40, 51, [1, 1, 1, 1]),
    (2, 20, 7, 5, 70, [2, 0, 1, 2]),
    (1, 15, 3, 3, 1, [1, 1, 1, 1]),
    (1, 24, 33, 17, 31, [0, 1, 1, 0]),
    (1, 16, 160, 160, 16, [1, 1, 1, 1]),
];

/// The outputs of `shape` at `stride`, or none when the window does not fit.
fn outputs_of(shape: Shape, stride: u64) -> Option<(u64, u64)> {
    let (_, _, h, w, _, pads) = shape;
    let (hh, ww) = (h + pads[0] + pads[2], w + pads[1] + pads[3]);
    (hh >= 3 && ww >= 3).then(|| ((hh - 3) / stride + 1, (ww - 3) / stride + 1))
}

#[allow(clippy::cast_possible_truncation)]
fn words_of(shape: Shape, stride: u64, has_bias: u64, n: u64) -> Vec<u32> {
    let (_, c, h, w, m, pads) = shape;
    let (ho, wo) = outputs_of(shape, stride).unwrap();
    [
        c,
        h,
        w,
        m,
        c,
        m,
        3,
        3,
        ho,
        wo,
        pads[0],
        pads[1],
        stride,
        stride,
        has_bias,
        n * m * ho * wo,
        1,
        1,
    ]
    .iter()
    .map(|v| *v as u32)
    .collect()
}

/// The values a Conv is given: random, with every special planted where `special` asks.
fn operands(shape: Shape, special: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (n, c, h, w, m, _) = shape;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + h * 7 + m));
    let mut x: Vec<f32> = (0..n * c * h * w).map(|_| rng.unit() * 3.0).collect();
    let mut wt: Vec<f32> = (0..m * c * 9).map(|_| rng.unit() * 0.2).collect();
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
        // a filter of zeros and a filter of negative zeros: its sums are signed zeros
        let per = (c * 9) as usize;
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

fn same(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

/// The tiled kernel's result for `n` images of `x`, with the band past it checked.
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn run_tile(
    card: &Arc<Card>,
    kernel: &Function,
    tile: Tile3,
    shape: Shape,
    n: u64,
    x: &[f32],
    wb: &DeviceBuffer,
    bb: &DeviceBuffer,
    has_bias: u64,
) -> R<Vec<u32>> {
    let (_, _, _, _, m, _) = shape;
    let (ho, wo) = outputs_of(shape, u64::from(tile.stride)).unwrap();
    let total = (n * m * ho * wo) as usize;
    let xb = upload(card, x)?;
    let out = upload(card, &vec![GUARD; total + GUARD_BAND])?;
    let words = words_of(shape, u64::from(tile.stride), has_bias, n);
    let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(wb), Arg::Ptr(bb), Arg::Ptr(&out)];
    args.extend(words.iter().map(|v| Arg::U32(*v)));
    let threads = conv_tile3_threads(tile, n, m, ho, wo);
    let cfg = LaunchConfig {
        grid: [threads.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32, 1, 1],
        block: [GRAPH_KERNEL_BLOCK, 1, 1],
        dynamic_shared_bytes: 0,
    };
    kernel.launch(cfg.grid, cfg.block, 0, &args, None)?;
    card.synchronize()?;
    let bits = download(&out, total + GUARD_BAND)?;
    assert!(
        bits[total..].iter().all(|b| *b == GUARD.to_bits()),
        "{tile:?} {shape:?}: a store past the last element"
    );
    Ok(bits[..total].to_vec())
}

/// **Every row of the tile table answers the direct 3x3 kernel bit for bit**, and an image has the same bits alone and in a batch.
///
/// **Mutation.** Sum a tap's products in another order, fuse a product into its sum, stage a padding position as anything but `+0.0`, read a
/// thread's window one column off, run a channel past the last one, drop a guard of the last tile's stores, or let the table's row change a
/// sum: a comparison fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::cast_possible_truncation)]
fn every_tile_answers_the_direct_kernel_bit_for_bit() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(card.info().compute_capability);
    let mut keep = Vec::new();
    let direct = load(
        &card,
        conv_direct3_f32(target, None, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    let mut rows = 0;
    for (stride, filters, patch) in every_row() {
        let tile = Tile3 {
            stride,
            filters,
            patch,
        };
        let tiled = load(
            &card,
            conv_tile3_f32(target, tile, None, &[]).unwrap(),
            &mut keep,
        )
        .unwrap();
        for shape in SHAPES {
            let Some((ho, wo)) = outputs_of(shape, u64::from(stride)) else {
                continue;
            };
            let (n, c, h, w, m, _) = shape;
            for (special, has_bias) in [(false, 1_u64), (true, 1), (false, 0)] {
                let (x, wt, bias) = operands(shape, special);
                let (xb, wb, bb) = (
                    upload(&card, &x).unwrap(),
                    upload(&card, &wt).unwrap(),
                    upload(&card, &bias).unwrap(),
                );
                let total = (n * m * ho * wo) as usize;
                let out = card.alloc(total * 4).unwrap();
                let words = words_of(shape, u64::from(stride), has_bias, n);
                let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
                args.extend(words.iter().map(|v| Arg::U32(*v)));
                let cfg = launch_config(total as u64).unwrap();
                direct.launch(cfg.grid, cfg.block, 0, &args, None).unwrap();
                card.synchronize().unwrap();
                let expected = download(&out, total).unwrap();
                let got = run_tile(&card, &tiled, tile, shape, n, &x, &wb, &bb, has_bias).unwrap();
                for (at, (a, b)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        same(*a, *b),
                        "{tile:?} {shape:?} special {special} bias {has_bias}: element {at}: tiled {a:08x}, direct {b:08x}"
                    );
                }
                // each image of the batch is the same bits alone
                let (image, per) = ((c * h * w) as usize, (m * ho * wo) as usize);
                for ni in 0..n as usize {
                    let alone = run_tile(
                        &card,
                        &tiled,
                        tile,
                        shape,
                        1,
                        &x[ni * image..(ni + 1) * image],
                        &wb,
                        &bb,
                        has_bias,
                    )
                    .unwrap();
                    assert_eq!(
                        alone,
                        got[ni * per..(ni + 1) * per],
                        "{tile:?} {shape:?}: image {ni} alone against the batch"
                    );
                }
                rows += 1;
            }
        }
    }
    assert!(rows >= 12 * 3 * 7, "every row ran over the shapes: {rows}");
    // every row a target's table names is among those tested
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        for tile in conv_tile3_rows(target) {
            assert!(every_row().contains(&(tile.stride, tile.filters, tile.patch)));
        }
    }
}

/// The images a launch carries in [`the_rows_the_table_names_by_images_answer_the_direct_kernel`]: one, a pair, an odd few, and the bands of
/// the 3090's table up to sixteen.
const IMAGES: [u64; 7] = [1, 2, 3, 4, 7, 8, 16];

/// **The rows `conv_tile3` names for [`SHAPES`] at both strides and every count of [`IMAGES`]** on `target`, as
/// `(stride, filters a thread, patch)`.
fn rows_reached(target: Target) -> std::collections::BTreeSet<(u32, u32, [u32; 2])> {
    let mut named = std::collections::BTreeSet::new();
    for stride in [1_u64, 2] {
        for (_, c, h, w, m, pads) in SHAPES {
            for images in IMAGES {
                if let Some((ho, wo)) = outputs_of((images, c, h, w, m, pads), stride) {
                    let tile =
                        conv_tile3(target, 1, [3, 3], [stride, stride], c, ho * wo, m, images)
                            .unwrap();
                    named.insert((tile.stride, tile.filters, tile.patch));
                }
            }
        }
    }
    named
}

/// **`target`'s table** (`conv_tile3_rows`) as `(stride, filters a thread, patch)`.
fn table_rows(target: Target) -> std::collections::BTreeSet<(u32, u32, [u32; 2])> {
    conv_tile3_rows(target)
        .iter()
        .map(|tile| (tile.stride, tile.filters, tile.patch))
        .collect()
}

/// **The shapes reach every row of every target's table** (host only): the card test below holds each row it reaches to the direct
/// kernel's bits, so a row no shape reaches would go unchecked on that target.
///
/// **Mutation.** Drop the shapes that name a row, or add a row to a target's table that no shape reaches: the sets differ.
#[test]
fn the_shapes_reach_every_row_of_every_target() {
    for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
        assert_eq!(
            rows_reached(target),
            table_rows(target),
            "{target:?}: the rows the shapes reach, then its table"
        );
    }
}

/// **Every row the card's table names answers the direct 3x3 kernel bit for bit at the images it is named for** (`conv_tile3` picks a row by
/// the shape and the images of the launch; that is legal only because every row computes the same sums): each shape at both strides and
/// at 1 to 16 images, with specials planted, runs the row the table names for it, and that row is one the kernel builds. A row the table
/// gains that breaks the bits, or that the kernel does not build, fails here.
///
/// **Mutation.** Name a row of the table no kernel builds or the target's list lacks, let a row sum in another order, or add a row no shape
/// reaches: an assertion fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::cast_possible_truncation)]
fn the_rows_the_table_names_by_images_answer_the_direct_kernel() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(card.info().compute_capability);
    let mut keep = Vec::new();
    let direct = load(
        &card,
        conv_direct3_f32(target, None, &[]).unwrap(),
        &mut keep,
    )
    .unwrap();
    let mut kernels = std::collections::HashMap::new();
    let mut named = std::collections::BTreeSet::new();
    for stride in [1_u64, 2] {
        for (_, c, h, w, m, pads) in SHAPES {
            for images in IMAGES {
                let shape = (images, c, h, w, m, pads);
                let Some((ho, wo)) = outputs_of(shape, stride) else {
                    continue;
                };
                let tile =
                    conv_tile3(target, 1, [3, 3], [stride, stride], c, ho * wo, m, images).unwrap();
                assert!(
                    every_row().contains(&(tile.stride, tile.filters, tile.patch)),
                    "{target:?} names {tile:?}, a row the kernel does not build"
                );
                assert!(
                    conv_tile3_rows(target).contains(&tile),
                    "{target:?} names {tile:?}, a row its load does not build"
                );
                named.insert((tile.stride, tile.filters, tile.patch));
                let kernel = kernels.entry(tile).or_insert_with(|| {
                    load(
                        &card,
                        conv_tile3_f32(target, tile, None, &[]).unwrap(),
                        &mut keep,
                    )
                    .unwrap()
                });
                let (x, wt, bias) = operands(shape, true);
                let (xb, wb, bb) = (
                    upload(&card, &x).unwrap(),
                    upload(&card, &wt).unwrap(),
                    upload(&card, &bias).unwrap(),
                );
                let total = (images * m * ho * wo) as usize;
                let out = card.alloc(total * 4).unwrap();
                let words = words_of(shape, stride, 1, images);
                let mut args = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
                args.extend(words.iter().map(|v| Arg::U32(*v)));
                let cfg = launch_config(total as u64).unwrap();
                direct.launch(cfg.grid, cfg.block, 0, &args, None).unwrap();
                card.synchronize().unwrap();
                let expected = download(&out, total).unwrap();
                let got = run_tile(&card, kernel, tile, shape, images, &x, &wb, &bb, 1).unwrap();
                for (at, (a, b)) in got.iter().zip(&expected).enumerate() {
                    assert!(
                        same(*a, *b),
                        "{tile:?} named for {shape:?} at stride {stride}: element {at}: tiled {a:08x}, direct {b:08x}"
                    );
                }
            }
        }
    }
    // the shapes reach every row of the card's table, so none goes unchecked here; the loop is `rows_reached`'s, which the host test checks
    assert_eq!(
        named,
        rows_reached(target),
        "{target:?}: this loop, then rows_reached"
    );
    assert_eq!(
        named,
        table_rows(target),
        "{target:?}: the rows reached, then its table"
    );
}

/// **The tiled kernel with a chain in its epilogue answers its plain self then the chain kernel bit for bit**, for a lone Relu, a SiLU, the erf GELU and a
/// chain with a per-filter and a scalar operand, on every row of the table.
///
/// **Mutation.** Read a per-filter input at the thread's first filter, store the sum for the chain's result, or drop the branch past a sum
/// outside the tensor: a comparison fails.
#[test]
#[ignore = "opens card 0"]
#[allow(clippy::cast_possible_truncation, clippy::too_many_lines)]
fn the_tiled_tail_answers_the_conv_then_the_chain() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let target = target_of(card.info().compute_capability);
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
    ];
    for (stride, filters, patch) in every_row() {
        let tile = Tile3 {
            stride,
            filters,
            patch,
        };
        let plain = load(
            &card,
            conv_tile3_f32(target, tile, None, &[]).unwrap(),
            &mut keep,
        )
        .unwrap();
        for shape in [SHAPES[2], SHAPES[5], SHAPES[7]] {
            let Some((ho, wo)) = outputs_of(shape, u64::from(stride)) else {
                continue;
            };
            let (n, _, _, _, m, _) = shape;
            let (x, wt, bias) = operands(shape, false);
            let (wb, bb) = (upload(&card, &wt).unwrap(), upload(&card, &bias).unwrap());
            let total = (n * m * ho * wo) as usize;
            let conv_bits = run_tile(&card, &plain, tile, shape, n, &x, &wb, &bb, 1).unwrap();
            let conv_values: Vec<f32> = conv_bits.iter().map(|b| f32::from_bits(*b)).collect();
            let conv_out = upload(&card, &conv_values).unwrap();
            let mut rng = Rng(0x2545_f491_4f6c_dd1d ^ total as u64);
            let channel: Vec<f32> = (0..m).map(|_| rng.unit() * 2.0 + 3.0).collect();
            let residual: Vec<f32> = (0..total).map(|_| rng.unit() * 2.0).collect();
            let (chb, res, scalar) = (
                upload(&card, &channel).unwrap(),
                upload(&card, &residual).unwrap(),
                upload(&card, &[1.25]).unwrap(),
            );
            for (name, classes, steps) in &chains {
                let tail = ConvTail {
                    name: "graph_conv_tile3_tail_test".to_owned(),
                    inputs: classes.clone(),
                    steps: steps.clone(),
                };
                let fused = load(
                    &card,
                    conv_tile3_f32(target, tile, Some(&tail), &[]).unwrap(),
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
                        TailInput::Channel => (&chb, [(ho * wo) as u32, m as u32, u32::MAX]),
                        TailInput::Scalar => (&scalar, [1, 1, u32::MAX]),
                        // no chain of this test reads a mask over the frames (`graph_conv_tail.rs` holds that class)
                        TailInput::Position => unreachable!("a chain of this test reads no mask"),
                        TailInput::Pixel => {
                            unreachable!("a chain of this test reads no value a pixel")
                        }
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
                let xb = upload(&card, &x).unwrap();
                let fused_out = upload(&card, &vec![GUARD; total + GUARD_BAND]).unwrap();
                let words = words_of(shape, u64::from(stride), 1, n);
                let mut args = vec![
                    Arg::Ptr(&xb),
                    Arg::Ptr(&wb),
                    Arg::Ptr(&bb),
                    Arg::Ptr(&fused_out),
                ];
                args.extend(extra.iter().map(|b| Arg::Ptr(b)));
                args.extend(words.iter().map(|v| Arg::U32(*v)));
                let threads = conv_tile3_threads(tile, n, m, ho, wo);
                fused
                    .launch(
                        [threads.div_ceil(u64::from(GRAPH_KERNEL_BLOCK)) as u32, 1, 1],
                        [GRAPH_KERNEL_BLOCK, 1, 1],
                        0,
                        &args,
                        None,
                    )
                    .unwrap();
                card.synchronize().unwrap();
                let fused_bits = download(&fused_out, total + GUARD_BAND).unwrap();
                let chain_bits = download(&chain_out, total).unwrap();
                assert!(
                    fused_bits[total..].iter().all(|b| *b == GUARD.to_bits()),
                    "{tile:?} {shape:?} {name}: a store past the last element"
                );
                for at in 0..total {
                    assert!(
                        same(fused_bits[at], chain_bits[at]),
                        "{tile:?} {shape:?} {name}: element {at}: fused {:08x}, plain then chain {:08x}",
                        fused_bits[at],
                        chain_bits[at]
                    );
                }
            }
        }
    }
}
