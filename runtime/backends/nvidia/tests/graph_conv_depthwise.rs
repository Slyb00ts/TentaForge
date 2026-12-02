// =============================================================================
// File: graph_conv_depthwise.rs
// Description: The depthwise Conv of any kernel (`conv_depthwise_f32`) on a real card: every output is the general kernel's
//              (`conv_f32`) bits, over kernels of 1x5 to 7x7, strides of 1 to 3, dilations of 1 to 8 and padding on any side, with a weight of
//              infinity so that a padding tap the kernel skipped would show (`+0.0 * inf` is a NaN); and every image of a launch of three is
//              the same bits computed alone. Ignored by default (a GPU process on card 0); run by name with `--ignored`.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test graph_conv_depthwise -- --ignored --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::graph_program::{
    ConvVariant, conv_depthwise_f32, conv_depthwise_threads, conv_f32, conv_variant_dilated,
    launch_config,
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

fn load(card: &Arc<Card>, kernel: PtxKernel, keep: &mut Vec<Arc<LoadedModule>>) -> R<Function> {
    let module = card.load_ptx(kernel.image.text())?;
    let function = module.function(&kernel.descriptor.name)?;
    keep.push(module);
    Ok(function)
}

/// A depthwise Conv's shape: images, channels, input height and width, kernel, strides, dilations, pads `[top, left, bottom, right]`.
#[derive(Clone, Copy, Debug)]
struct Shape {
    n: u64,
    c: u64,
    h: u64,
    w: u64,
    kernel: [u64; 2],
    strides: [u64; 2],
    dilations: [u64; 2],
    pads: [u64; 4],
}

impl Shape {
    fn out(&self) -> (u64, u64) {
        let span = |extent: u64, before: u64, after: u64, k: u64, d: u64, s: u64| {
            (extent + before + after - (k - 1) * d - 1) / s + 1
        };
        (
            span(
                self.h,
                self.pads[0],
                self.pads[2],
                self.kernel[0],
                self.dilations[0],
                self.strides[0],
            ),
            span(
                self.w,
                self.pads[1],
                self.pads[3],
                self.kernel[1],
                self.dilations[1],
                self.strides[1],
            ),
        )
    }

    fn words(&self, n: u64) -> Vec<u32> {
        let (ho, wo) = self.out();
        [
            self.c,
            self.h,
            self.w,
            self.c,
            1,
            1,
            self.kernel[0],
            self.kernel[1],
            ho,
            wo,
            self.pads[0],
            self.pads[1],
            self.strides[0],
            self.strides[1],
            1,
            n * self.c * ho * wo,
            self.dilations[0],
            self.dilations[1],
        ]
        .iter()
        .map(|v| u32::try_from(*v).unwrap())
        .collect()
    }
}

/// Runs `function` over `n` images of `x` (the first `n` of the shape's) and returns the output's bits.
#[allow(clippy::too_many_arguments)]
fn run(
    card: &Arc<Card>,
    function: &Function,
    shape: &Shape,
    n: u64,
    x: &[f32],
    weights: &DeviceBuffer,
    bias: &DeviceBuffer,
    threads: u64,
) -> R<Vec<u32>> {
    let (ho, wo) = shape.out();
    let total = (n * shape.c * ho * wo) as usize;
    let xb = upload(card, &x[..(n * shape.c * shape.h * shape.w) as usize])?;
    let out = card.alloc(total * 4)?;
    let words = shape.words(n);
    let mut args = vec![
        Arg::Ptr(&xb),
        Arg::Ptr(weights),
        Arg::Ptr(bias),
        Arg::Ptr(&out),
    ];
    args.extend(words.iter().map(|v| Arg::U32(*v)));
    let cfg = launch_config(threads)?;
    function.launch(cfg.grid, cfg.block, 0, &args, None)?;
    card.synchronize()?;
    download(&out, total)
}

/// Bits equal, or both NaNs (a NaN's payload is the device's).
fn same(a: u32, b: u32) -> bool {
    a == b || (f32::from_bits(a).is_nan() && f32::from_bits(b).is_nan())
}

const SHAPES: [Shape; 12] = [
    // the 3x3 the old kernel ran, stride 1 and 2, partial tiles both ways
    Shape {
        n: 3,
        c: 5,
        h: 37,
        w: 45,
        kernel: [3, 3],
        strides: [1, 1],
        dilations: [1, 1],
        pads: [1, 1, 1, 1],
    },
    Shape {
        n: 3,
        c: 4,
        h: 71,
        w: 133,
        kernel: [3, 3],
        strides: [2, 2],
        dilations: [1, 1],
        pads: [0, 1, 1, 0],
    },
    // a stride of 3, outside the old kernel
    Shape {
        n: 3,
        c: 3,
        h: 40,
        w: 50,
        kernel: [3, 3],
        strides: [3, 3],
        dilations: [1, 1],
        pads: [1, 1, 1, 1],
    },
    // PP-OCR v5 detection's 5x5 at stride 1 and 2
    Shape {
        n: 3,
        c: 6,
        h: 60,
        w: 60,
        kernel: [5, 5],
        strides: [1, 1],
        dilations: [1, 1],
        pads: [2, 2, 2, 2],
    },
    Shape {
        n: 3,
        c: 6,
        h: 60,
        w: 60,
        kernel: [5, 5],
        strides: [2, 2],
        dilations: [1, 1],
        pads: [2, 2, 2, 2],
    },
    // a 7x7 with uneven padding and a rectangular kernel with unequal strides
    Shape {
        n: 3,
        c: 3,
        h: 29,
        w: 70,
        kernel: [7, 7],
        strides: [2, 2],
        dilations: [1, 1],
        pads: [3, 2, 4, 3],
    },
    Shape {
        n: 3,
        c: 4,
        h: 21,
        w: 33,
        kernel: [3, 5],
        strides: [1, 2],
        dilations: [1, 1],
        pads: [1, 2, 1, 2],
    },
    // padding past the kernel's reach: outputs whose every tap is padding
    Shape {
        n: 3,
        c: 2,
        h: 6,
        w: 9,
        kernel: [3, 3],
        strides: [1, 1],
        dilations: [1, 1],
        pads: [4, 5, 4, 5],
    },
    // the voice's one-row Convs: 1x5 and 1x7, dilations 1 to 8 (a served one-row output runs the general kernel, `depthwise_runs`; the kernel
    // answers its bits there too)
    Shape {
        n: 3,
        c: 8,
        h: 1,
        w: 300,
        kernel: [1, 5],
        strides: [1, 1],
        dilations: [1, 1],
        pads: [0, 2, 0, 2],
    },
    Shape {
        n: 3,
        c: 8,
        h: 1,
        w: 600,
        kernel: [1, 5],
        strides: [1, 1],
        dilations: [1, 8],
        pads: [0, 16, 0, 16],
    },
    Shape {
        n: 3,
        c: 8,
        h: 1,
        w: 582,
        kernel: [1, 7],
        strides: [1, 1],
        dilations: [1, 4],
        pads: [0, 12, 0, 12],
    },
    // a dilated 3x3 over a plane
    Shape {
        n: 3,
        c: 3,
        h: 30,
        w: 41,
        kernel: [3, 3],
        strides: [1, 1],
        dilations: [2, 3],
        pads: [2, 3, 2, 3],
    },
];

/// **The depthwise kernel answers the general kernel's bits, and each image of a launch of three answers its bits alone**, over
/// [`SHAPES`]. One weight of every filter of every second channel is infinite, so a padding tap whose `+0.0 * w` was skipped answers a number
/// where the general kernel answers a NaN; a `-0.0` input and a large value ride in the input.
///
/// **Mutation.** Skip a padding tap, sum the columns before the rows, read a tap at `j` instead of `j * dilation`, size the window by the
/// kernel's taps without the dilation, or index a weight by the tap's window position: a comparison fails. Each shape also asserts its variant is the
/// depthwise one, so a bound that stops admitting it fails here rather than passing vacuously.
#[test]
#[ignore = "opens card 0"]
fn the_depthwise_kernel_answers_the_general_kernel_alone_and_in_a_batch() -> R<()> {
    let card = Driver::load()?.open(0)?;
    let target = Target::of_capability(card.info().compute_capability)
        .expect("a card of a profile the backend has kernels for");
    let mut keep = Vec::new();
    let general = load(&card, conv_f32(target, None, &[]).unwrap(), &mut keep)?;
    for (at, shape) in SHAPES.iter().enumerate() {
        assert_eq!(
            conv_variant_dilated(
                shape.c,
                shape.kernel,
                shape.pads,
                shape.strides,
                shape.dilations,
                shape.c,
                shape.c
            ),
            ConvVariant::Depthwise,
            "{shape:?}"
        );
        let (ho, wo) = shape.out();
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (at as u64 * 7919 + 1));
        let mut x: Vec<f32> = (0..shape.n * shape.c * shape.h * shape.w)
            .map(|_| rng.unit() * 3.0)
            .collect();
        x[0] = -0.0;
        let last = x.len() - 1;
        x[last] = 1.0e30;
        let taps = shape.kernel[0] * shape.kernel[1];
        let mut weights: Vec<f32> = (0..shape.c * taps).map(|_| rng.unit() * 0.5).collect();
        for channel in (0..shape.c).step_by(2) {
            weights[(channel * taps) as usize] = f32::INFINITY;
        }
        let bias: Vec<f32> = (0..shape.c).map(|_| rng.unit()).collect();
        let (wb, bb) = (upload(&card, &weights)?, upload(&card, &bias)?);
        let total = shape.n * shape.c * ho * wo;
        let want = run(&card, &general, shape, shape.n, &x, &wb, &bb, total)?;
        assert!(
            want.iter().any(|bits| f32::from_bits(*bits).is_finite()),
            "{shape:?}: no finite output"
        );
        let kernel = [
            u32::try_from(shape.kernel[0])?,
            u32::try_from(shape.kernel[1])?,
        ];
        let function = load(
            &card,
            conv_depthwise_f32(target, kernel, None, &[]).unwrap(),
            &mut keep,
        )?;
        let got = run(
            &card,
            &function,
            shape,
            shape.n,
            &x,
            &wb,
            &bb,
            conv_depthwise_threads(shape.n * shape.c, ho, wo),
        )?;
        for (element, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!(
                same(*a, *b),
                "{shape:?}: element {element}: depthwise {a:08x}, general {b:08x}"
            );
        }
        let alone = run(
            &card,
            &function,
            shape,
            1,
            &x,
            &wb,
            &bb,
            conv_depthwise_threads(shape.c, ho, wo),
        )?;
        for (element, (a, b)) in alone.iter().zip(&got).enumerate() {
            assert!(
                a == b,
                "{shape:?}: element {element} of the first image: alone {a:08x}, in a launch of three {b:08x}"
            );
        }
        println!("{shape:?} -> {ho}x{wo}: equal, and the first image alone");
    }
    Ok(())
}
