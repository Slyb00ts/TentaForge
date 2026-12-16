// =============================================================================
// File: graph_kernel_check.rs
// Description: Runs the tensor-graph kernels (TF-P02-080 NV-1) on the card and holds each answer to the CPU backend's
//              `graph_kernels`, the oracle of the other backends: Conv, MaxPool, Resize, Add, Transpose, Relu bit for
//              bit (NaN, infinities, signed zeros, subnormals planted), Sigmoid within 4 ulp or flushed; times the
//              YuNet-sized shapes; the global average pool is held to the restatement of its fixed tree order, not to the CPU's
//              serial sum. Diagnostic harness.
// Example: cargo run --release -p tenta-backend-nvidia --example graph_kernel_check -- [--target sm86]
// =============================================================================

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[path = "../tests/support/globalavgpool_tree_reference.rs"]
mod reference;

#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::time::Instant;
    use tenta_backend_cpu::graph_kernels as cpu;
    use tenta_backend_nvidia::{
        driver::{Arg, DeviceBuffer as Buffer, Driver, Function},
        emitter::kernels::graph_program as g,
        kernel::Target,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let target = match args
        .windows(2)
        .find(|w| w[0] == "--target")
        .map(|w| w[1].as_str())
    {
        Some("sm121a") => Target::Sm121a,
        _ => Target::Sm86,
    };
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
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let load =
        |k: tenta_backend_nvidia::emitter::PtxKernel| -> Result<_, Box<dyn std::error::Error>> {
            let module = card.load_ptx(k.image.text())?;
            let f = module.function(&k.descriptor.name)?;
            Ok((module, f))
        };
    let (_m0, conv) = load(g::conv_f32(target, None, &[]).map_err(e)?)?;
    let (_mpw, conv_pw) =
        load(g::conv_pointwise_f32(target, g::PointwiseTile::Wide, None, &[]).map_err(e)?)?;
    let mut conv_tiles = Vec::new();
    for tile in g::PointwiseTile::ALL {
        conv_tiles.push((
            tile,
            load(g::conv_pointwise_f32(target, tile, None, &[]).map_err(e)?)?,
        ));
    }
    let (_mrw, conv_rw) = load(g::conv_row_f32(target, &[]).map_err(e)?)?;
    let (_mx3, conv_x3) = load(g::conv_direct3_f32(target, None, &[]).map_err(e)?)?;
    let (_mdn, conv_dn) = load(g::conv_dense_f32(target, None, &[]).map_err(e)?)?;
    // a depthwise Conv runs the kernel built for its size (the served road runs a one-row output on the general kernel; this checks the kernel)
    let depthwise = |kernel: [u64; 2]| {
        load(
            g::conv_depthwise_f32(target, [kernel[0] as u32, kernel[1] as u32], None, &[])
                .map_err(e)?,
        )
    };
    let (_m1, pool) = load(g::maxpool_f32(target, &[]).map_err(e)?)?;
    let (_m2, relu) = load(g::relu_f32(target, &[]).map_err(e)?)?;
    let (_m3, sigmoid) = load(g::sigmoid_f32(target, &[]).map_err(e)?)?;
    let (_m4, gather) = load(g::gather_f32(target, &[]).map_err(e)?)?;
    let (_m6, mul) = load(g::mul_f32(target, &[]).map_err(e)?)?;
    let (_m7, concat_copy) = load(g::concat_copy_f32(target, &[]).map_err(e)?)?;
    let (_m5, add) = load(g::add_f32(target, &[]).map_err(e)?)?;
    let (_mh, hardsigmoid) = load(g::hardsigmoid_f32(target, &[]).map_err(e)?)?;
    let (_mb, batchnorm) = load(g::batchnorm_f32(target, &[]).map_err(e)?)?;
    let (_mg, globalavgpool) = load(g::globalavgpool_f32(target, &[]).map_err(e)?)?;
    let (_mt, convtranspose) = load(g::convtranspose_f32(target, 1, None, &[]).map_err(e)?)?;
    let (_ms, sub) = load(g::sub_f32(target, &[]).map_err(e)?)?;
    let (_md, div) = load(g::div_f32(target, &[]).map_err(e)?)?;
    let (_mq, sqrt) = load(g::sqrt_f32(target, &[]).map_err(e)?)?;
    let (_mw, square) = load(g::square_f32(target, &[]).map_err(e)?)?;
    let (_mr, reducemean) = load(g::reducemean_f32(target, &[]).map_err(e)?)?;
    let (_mx, softmax) = load(g::softmax_f32(target, &[]).map_err(e)?)?;
    let (_mxr, softmax_rows) = load(g::softmax_rows_f32(target, &[]).map_err(e)?)?;
    let (_mm, matmul) = load(g::matmul_f32(target, None, &[]).map_err(e)?)?;
    let (_mmt, matmul_tiled) = load(g::matmul_tiled_f32(target, None, &[]).map_err(e)?)?;
    let (_ma, averagepool) = load(g::averagepool_f32(target, &[]).map_err(e)?)?;
    let bytes_of = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let up = |bytes: &[u8]| -> Result<Buffer, Box<dyn std::error::Error>> {
        let b = card.alloc(bytes.len().max(16))?;
        b.write(bytes)?;
        Ok(b)
    };
    let upu = |v: &[u32]| -> Result<Buffer, Box<dyn std::error::Error>> {
        up(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
    };
    let down = |b: &Buffer, len: usize| -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let mut out = vec![0u8; len];
        b.read(&mut out)?;
        Ok(out)
    };
    let time = |f: &Function,
                cfg: &tenta_backend_nvidia::kernel::LaunchConfig,
                a: &[Arg]|
     -> Result<f64, Box<dyn std::error::Error>> {
        f.launch(cfg.grid, cfg.block, 0, a, None)?;
        card.synchronize()?;
        let t = Instant::now();
        for _ in 0..20 {
            f.launch(cfg.grid, cfg.block, 0, a, None)?;
        }
        card.synchronize()?;
        Ok(t.elapsed().as_secs_f64() / 20.0 * 1e6)
    };
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut failures = 0usize;
    // values: mostly ordinary, some planted specials
    let value = |rng: &mut Rng, specials: bool| -> f32 {
        let r = rng.next();
        if specials {
            match r % 97 {
                0 => return f32::NAN,
                1 => return f32::INFINITY,
                2 => return f32::NEG_INFINITY,
                3 => return -0.0,
                4 => return 0.0,
                5 => return f32::from_bits(1 + (r >> 8) as u32 % 0x007f_ffff),
                6 => return f32::MAX,
                7 => return -f32::MAX,
                _ => {}
            }
        }
        rng.unit() * 2f32.powi((r >> 20) as i32 % 6 - 2)
    };
    let mismatch = |name: &str, got: &[u8], want: &[u8], failures: &mut usize| {
        let bad = got
            .chunks(4)
            .zip(want.chunks(4))
            .filter(|(a, b)| a != b)
            .count();
        let nan_equal = got
            .chunks(4)
            .zip(want.chunks(4))
            .filter(|(a, b)| {
                let (x, y) = (
                    f32::from_le_bytes((*a).try_into().unwrap()),
                    f32::from_le_bytes((*b).try_into().unwrap()),
                );
                a != b && !(x.is_nan() && y.is_nan())
            })
            .count();
        println!(
            "  {name}: {} of {} elements differ ({nan_equal} beyond NaN payload)",
            bad,
            got.len() / 4
        );
        if nan_equal != 0 {
            *failures += 1;
        }
    };

    // ---- Conv ----
    struct C {
        name: &'static str,
        n: u64,
        c: u64,
        h: u64,
        w: u64,
        m: u64,
        group: u64,
        k: [u64; 2],
        pads: [u64; 4],
        strides: [u64; 2],
        dilations: [u64; 2],
        bias: bool,
        specials: bool,
        time: bool,
    }
    let convs = [
        C {
            name: "dense 3x3 bias",
            n: 1,
            c: 5,
            h: 11,
            w: 9,
            m: 7,
            group: 1,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: false,
        },
        C {
            name: "edge values",
            n: 1,
            c: 4,
            h: 8,
            w: 8,
            m: 6,
            group: 1,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: true,
            time: false,
        },
        C {
            name: "depthwise",
            n: 2,
            c: 6,
            h: 10,
            w: 10,
            m: 6,
            group: 6,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [2, 2],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: false,
        },
        C {
            name: "depthwise, partial tiles, infinities and NaNs",
            n: 2,
            c: 5,
            h: 37,
            w: 45,
            m: 5,
            group: 5,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: true,
            time: false,
        },
        C {
            name: "depthwise stride 2, no padding on one side, partial tiles",
            n: 2,
            c: 3,
            h: 71,
            w: 133,
            m: 3,
            group: 3,
            k: [3, 3],
            pads: [0, 1, 1, 0],
            strides: [2, 2],
            dilations: [1, 1],
            bias: false,
            specials: true,
            time: false,
        },
        C {
            name: "group 2, 2x3, asymmetric pads and strides",
            n: 1,
            c: 4,
            h: 9,
            w: 11,
            m: 6,
            group: 2,
            k: [2, 3],
            pads: [0, 1, 2, 0],
            strides: [1, 2],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: false,
        },
        C {
            name: "1x1 no bias",
            n: 1,
            c: 16,
            h: 12,
            w: 12,
            m: 8,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: false,
            specials: false,
            time: false,
        },
        C {
            name: "kernel wider than the input",
            n: 1,
            c: 2,
            h: 2,
            w: 2,
            m: 3,
            group: 1,
            k: [5, 5],
            pads: [2, 2, 2, 2],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: false,
        },
        C {
            name: "64-term sum, batch 2",
            n: 2,
            c: 64,
            h: 4,
            w: 4,
            m: 3,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: false,
        },
        C {
            name: "YOLOX-like 3x3 96->96 26x26",
            n: 1,
            c: 96,
            h: 26,
            w: 26,
            m: 96,
            group: 1,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "YOLOX-like 3x3 192->192 13x13",
            n: 1,
            c: 192,
            h: 13,
            w: 13,
            m: 192,
            group: 1,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "YOLOX-like 3x3 48->96 52x52 s2",
            n: 1,
            c: 48,
            h: 52,
            w: 52,
            m: 96,
            group: 1,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [2, 2],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "YuNet stem 3->16 s2 640x640",
            n: 1,
            c: 3,
            h: 640,
            w: 640,
            m: 16,
            group: 1,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [2, 2],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "YuNet pointwise 16->64 160x160",
            n: 1,
            c: 16,
            h: 160,
            w: 160,
            m: 64,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "YuNet pointwise 64->64 80x80",
            n: 1,
            c: 64,
            h: 80,
            w: 80,
            m: 64,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "YuNet depthwise 64 80x80",
            n: 1,
            c: 64,
            h: 80,
            w: 80,
            m: 64,
            group: 64,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "YuNet depthwise 16 320x320",
            n: 1,
            c: 16,
            h: 320,
            w: 320,
            m: 16,
            group: 16,
            k: [3, 3],
            pads: [1, 1, 1, 1],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "pointwise odd 1->3 1x5 n=1",
            n: 1,
            c: 1,
            h: 1,
            w: 5,
            m: 3,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: true,
            time: false,
        },
        C {
            name: "pointwise odd 20->70 7x9 n=2 specials",
            n: 2,
            c: 20,
            h: 7,
            w: 9,
            m: 70,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: true,
            time: false,
        },
        C {
            name: "pointwise 17->65 1x33 no bias n=3",
            n: 3,
            c: 17,
            h: 1,
            w: 33,
            m: 65,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: false,
            specials: false,
            time: false,
        },
        C {
            name: "pointwise 64->64 1x32 exact tile",
            n: 1,
            c: 64,
            h: 1,
            w: 32,
            m: 64,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: false,
        },
        C {
            name: "pointwise Supertonic 256->1024 1x128",
            n: 1,
            c: 256,
            h: 1,
            w: 128,
            m: 1024,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "pointwise Supertonic 1024->256 1x128",
            n: 1,
            c: 1024,
            h: 1,
            w: 128,
            m: 256,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "pointwise Supertonic 512->2048 1x160",
            n: 1,
            c: 512,
            h: 1,
            w: 160,
            m: 2048,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "pointwise Supertonic 2048->512 1x160",
            n: 1,
            c: 2048,
            h: 1,
            w: 160,
            m: 512,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "pointwise Supertonic 144->512 1x256",
            n: 1,
            c: 144,
            h: 1,
            w: 256,
            m: 512,
            group: 1,
            k: [1, 1],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "vocoder head 512->2048 k1x3 on 1x162",
            n: 1,
            c: 512,
            h: 1,
            w: 162,
            m: 2048,
            group: 1,
            k: [1, 3],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "vocoder embed 24->512 k1x7 on 1x166",
            n: 1,
            c: 24,
            h: 1,
            w: 166,
            m: 512,
            group: 1,
            k: [1, 7],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "vocoder depthwise 512 k1x7 on 1x166",
            n: 1,
            c: 512,
            h: 1,
            w: 166,
            m: 512,
            group: 512,
            k: [1, 7],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "estimator depthwise 512 k1x5 d8 on 1x192",
            n: 1,
            c: 512,
            h: 1,
            w: 192,
            m: 512,
            group: 512,
            k: [1, 5],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 8],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "estimator depthwise 512 k1x5 d1 on 1x164",
            n: 1,
            c: 512,
            h: 1,
            w: 164,
            m: 512,
            group: 512,
            k: [1, 5],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "text encoder 256 k1x5 d4 on 1x136",
            n: 1,
            c: 256,
            h: 1,
            w: 136,
            m: 256,
            group: 256,
            k: [1, 5],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 4],
            bias: true,
            specials: false,
            time: true,
        },
        C {
            name: "row conv 40->70 k1x5 d3 on 1x43 n=2 specials",
            n: 2,
            c: 40,
            h: 1,
            w: 43,
            m: 70,
            group: 1,
            k: [1, 5],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 3],
            bias: true,
            specials: true,
            time: false,
        },
        C {
            name: "row conv 33->65 k1x3 no bias on 1x37",
            n: 1,
            c: 33,
            h: 1,
            w: 37,
            m: 65,
            group: 1,
            k: [1, 3],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: false,
            specials: false,
            time: false,
        },
        C {
            name: "vocoder 512->2048 k1x3 on 1x962",
            n: 1,
            c: 512,
            h: 1,
            w: 962,
            m: 2048,
            group: 1,
            k: [1, 3],
            pads: [0, 0, 0, 0],
            strides: [1, 1],
            dilations: [1, 1],
            bias: true,
            specials: false,
            time: true,
        },
    ];
    println!("Conv (bit for bit with conv_f32)");
    for t in &convs {
        let ho =
            (t.h + t.pads[0] + t.pads[2] - t.dilations[0] * (t.k[0] - 1) - 1) / t.strides[0] + 1;
        let wo =
            (t.w + t.pads[1] + t.pads[3] - t.dilations[1] * (t.k[1] - 1) - 1) / t.strides[1] + 1;
        let cg = t.c / t.group;
        let x: Vec<f32> = (0..t.n * t.c * t.h * t.w)
            .map(|_| value(&mut rng, t.specials))
            .collect();
        let w: Vec<f32> = (0..t.m * cg * t.k[0] * t.k[1])
            .map(|_| value(&mut rng, t.specials))
            .collect();
        let b: Vec<f32> = (0..t.m).map(|_| value(&mut rng, t.specials)).collect();
        let total = t.n * t.m * ho * wo;
        let mut want = vec![0u8; total as usize * 4];
        cpu::conv_f32(
            &bytes_of(&x),
            cpu::Dims::of(&[t.n, t.c, t.h, t.w]).unwrap(),
            &bytes_of(&w),
            cpu::Dims::of(&[t.m, cg, t.k[0], t.k[1]]).unwrap(),
            t.bias.then(|| bytes_of(&b)).as_deref(),
            cpu::ConvParams {
                group: t.group,
                kernel: t.k,
                pads: t.pads,
                strides: t.strides,
                dilations: t.dilations,
            },
            &mut want,
            cpu::Dims::of(&[t.n, t.m, ho, wo]).unwrap(),
        );
        let (xb, wb, bb) = (up(&bytes_of(&x))?, up(&bytes_of(&w))?, up(&bytes_of(&b))?);
        let out = card.alloc(total as usize * 4)?;
        let variant = g::conv_variant(t.group, t.k, t.pads, t.strides, t.c, t.m);
        let built = if variant == g::ConvVariant::Depthwise {
            Some(depthwise(t.k)?)
        } else {
            None
        };
        let function = match variant {
            g::ConvVariant::General => &conv,
            g::ConvVariant::Pointwise => &conv_pw,
            g::ConvVariant::Depthwise => &built.as_ref().ok_or("a depthwise kernel")?.1,
            g::ConvVariant::Dense => &conv_dn,
            g::ConvVariant::Direct3 => &conv_x3,
        };
        let threads = if variant == g::ConvVariant::Depthwise {
            g::conv_depthwise_threads(t.n * t.m, ho, wo)
        } else {
            g::conv_threads(variant, total, t.m)
        };
        let cfg = g::launch_config(threads)?;
        let general_cfg = g::launch_config(total)?;
        let words = [
            t.c,
            t.h,
            t.w,
            t.m,
            cg,
            t.m / t.group,
            t.k[0],
            t.k[1],
            ho,
            wo,
            t.pads[0],
            t.pads[1],
            t.strides[0],
            t.strides[1],
            u64::from(t.bias),
            total,
            t.dilations[0],
            t.dilations[1],
        ];
        let mut a = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
        a.extend(words.iter().map(|v| Arg::U32(*v as u32)));
        function.launch(cfg.grid, cfg.block, 0, &a, None)?;
        card.synchronize()?;
        let got = down(&out, total as usize * 4)?;
        let line = format!("{} [{} outputs] {variant:?}", t.name, total);
        mismatch(&line, &got, &want, &mut failures);
        if variant == g::ConvVariant::Pointwise {
            // every pointwise tile answers the same bits as the wide one
            for (tile, (_, function)) in &conv_tiles {
                let block = tile.block(target);
                let blocks = tile.threads(target, total, t.m) / u64::from(block);
                function.launch([blocks as u32, 1, 1], [block, 1, 1], 0, &a, None)?;
                card.synchronize()?;
                let same = down(&out, total as usize * 4)?;
                mismatch(
                    &format!("    (the {} pointwise tile)", tile.label()),
                    &same,
                    &want,
                    &mut failures,
                );
            }
        }
        if t.group == 1
            && t.k[0] == 1
            && t.k[1] >= 2
            && t.h == 1
            && t.pads == [0; 4]
            && t.strides == [1, 1]
        {
            // the row kernel (tiled, one-row input and kernel) answers the general kernel's bits
            let tiles = g::launch_config(g::pointwise_threads(total, t.m))?;
            conv_rw.launch(tiles.grid, tiles.block, 0, &a, None)?;
            card.synchronize()?;
            let same = down(&out, total as usize * 4)?;
            mismatch("    (the row conv kernel)", &same, &want, &mut failures);
            if t.time {
                let us = time(&conv_rw, &tiles, &a)?;
                println!("    row kernel {us:.0} us");
            }
        }
        if variant != g::ConvVariant::General {
            // the general kernel answers the same bits, so a variant is only ever a speed choice
            conv.launch(general_cfg.grid, general_cfg.block, 0, &a, None)?;
            card.synchronize()?;
            let same = down(&out, total as usize * 4)?;
            mismatch(
                "    (the general kernel, same shape)",
                &same,
                &want,
                &mut failures,
            );
        }
        if t.time {
            let us = time(function, &cfg, &a)?;
            let flops = 2.0 * total as f64 * (cg * t.k[0] * t.k[1]) as f64;
            let general = time(&conv, &general_cfg, &a)?;
            println!(
                "    {us:.0} us, {:.0} GFLOP/s (general kernel {general:.0} us)",
                flops / us / 1e3
            );
        }
    }

    // ---- MaxPool ----
    println!("MaxPool (bit for bit with maxpool_f32)");
    for (name, n, c, h, w, k, pads, strides, specials) in [
        (
            "2x2 s2",
            1u64,
            3u64,
            10u64,
            12u64,
            [2u64, 2],
            [0u64; 4],
            [2u64, 2],
            false,
        ),
        (
            "3x3 s2 p1 with NaN, infinities, +-0",
            2,
            4,
            9,
            9,
            [3, 3],
            [1, 1, 1, 1],
            [2, 2],
            true,
        ),
        (
            "YuNet 160x160",
            1,
            16,
            160,
            160,
            [2, 2],
            [0; 4],
            [2, 2],
            false,
        ),
    ] {
        let ho = (h + pads[0] + pads[2] - k[0]) / strides[0] + 1;
        let wo = (w + pads[1] + pads[3] - k[1]) / strides[1] + 1;
        let x: Vec<f32> = (0..n * c * h * w)
            .map(|_| {
                if specials {
                    value(&mut rng, true)
                } else {
                    rng.unit()
                }
            })
            .collect();
        let total = n * c * ho * wo;
        let mut want = vec![0u8; total as usize * 4];
        cpu::maxpool_f32(
            &bytes_of(&x),
            cpu::Dims::of(&[n, c, h, w]).unwrap(),
            k,
            pads,
            strides,
            &mut want,
            cpu::Dims::of(&[n, c, ho, wo]).unwrap(),
        );
        let xb = up(&bytes_of(&x))?;
        let out = card.alloc(total as usize * 4)?;
        let cfg = g::launch_config(total)?;
        let words = [
            h, w, ho, wo, k[0], k[1], pads[0], pads[1], strides[0], strides[1], total,
        ];
        let mut a = vec![Arg::Ptr(&xb), Arg::Ptr(&out)];
        a.extend(words.iter().map(|v| Arg::U32(*v as u32)));
        pool.launch(cfg.grid, cfg.block, 0, &a, None)?;
        card.synchronize()?;
        mismatch(name, &down(&out, total as usize * 4)?, &want, &mut failures);
    }

    // ---- gathers: Resize, Transpose, Add ----
    println!("Gather (Resize, Transpose, Add; bit for bit)");
    let run_gather = |src: &Buffer,
                      tables: &[Vec<u32>; 4],
                      out_dims: &[u64]|
     -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let (d, total) = g::gather_words(out_dims).map_err(|x| format!("{x:?}"))?;
        let out = card.alloc(total as usize * 4)?;
        let t: Vec<Buffer> = tables.iter().map(|t| upu(t)).collect::<Result<_, _>>()?;
        let cfg = g::launch_config(u64::from(total)).map_err(|x| format!("{x:?}"))?;
        gather.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(src),
                Arg::Ptr(&out),
                Arg::Ptr(&t[0]),
                Arg::Ptr(&t[1]),
                Arg::Ptr(&t[2]),
                Arg::Ptr(&t[3]),
                Arg::U32(d[0]),
                Arg::U32(d[1]),
                Arg::U32(d[2]),
                Arg::U32(total),
            ],
            None,
        )?;
        card.synchronize()?;
        down(&out, total as usize * 4)
    };
    for (name, scales, in_dims) in [
        ("resize x2 x2", [1.0f32, 1.0, 2.0, 2.0], [1u64, 8, 10, 12]),
        ("resize f32(0.7)", [1.0, 1.0, 0.7, 0.7], [1, 3, 20, 20]),
        ("resize 3.5 x 1.5", [1.0, 1.0, 3.5, 1.5], [1, 2, 7, 9]),
    ] {
        let od: Vec<u64> = in_dims
            .iter()
            .zip(scales)
            .map(|(&d, s)| (d as f64 * f64::from(s)).floor() as u64)
            .collect();
        let bits: Vec<u32> = scales.iter().map(|s| s.to_bits()).collect();
        let x: Vec<f32> = (0..in_dims.iter().product::<u64>())
            .map(|_| value(&mut rng, true))
            .collect();
        let mut want = vec![0u8; od.iter().product::<u64>() as usize * 4];
        cpu::resize_nearest(
            &bytes_of(&x),
            cpu::Dims::of(&in_dims).unwrap(),
            &bits,
            4,
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        let tables = g::resize_tables(&in_dims, &bits, &od).map_err(|x| format!("{x:?}"))?;
        let got = run_gather(&up(&bytes_of(&x))?, &tables, &od)?;
        mismatch(name, &got, &want, &mut failures);
    }
    for (name, in_dims, perm) in [
        (
            "transpose NCHW->NHWC",
            vec![2u64, 3, 5, 7],
            vec![0usize, 2, 3, 1],
        ),
        (
            "transpose [1,k,s,s]->[1,s,s,k]",
            vec![1, 10, 8, 8],
            vec![0, 2, 3, 1],
        ),
        ("transpose rank 3", vec![4, 5, 6], vec![2, 0, 1]),
    ] {
        let x: Vec<f32> = (0..in_dims.iter().product::<u64>())
            .map(|_| value(&mut rng, true))
            .collect();
        let (tables, od) = g::transpose_tables(&in_dims, &perm).map_err(|x| format!("{x:?}"))?;
        let mut want = vec![0u8; x.len() * 4];
        cpu::transpose(
            &bytes_of(&x),
            cpu::Dims::of(&in_dims).unwrap(),
            &perm,
            4,
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        let got = run_gather(&up(&bytes_of(&x))?, &tables, &od)?;
        mismatch(name, &got, &want, &mut failures);
    }
    for (name, ad, bd) in [
        ("add same shape", vec![2u64, 3, 4, 5], vec![2u64, 3, 4, 5]),
        ("add bias broadcast", vec![2, 3, 4, 5], vec![1, 3, 1, 1]),
        ("add two-sided broadcast", vec![4, 1, 6], vec![1, 5, 1]),
        ("add rank mismatch", vec![2, 3, 4, 5], vec![5]),
    ] {
        let rank = ad.len().max(bd.len());
        let od: Vec<u64> = (0..rank)
            .map(|i| {
                let a = if i + ad.len() >= rank {
                    ad[i + ad.len() - rank]
                } else {
                    1
                };
                let b = if i + bd.len() >= rank {
                    bd[i + bd.len() - rank]
                } else {
                    1
                };
                a.max(b)
            })
            .collect();
        let xa: Vec<f32> = (0..ad.iter().product::<u64>())
            .map(|_| value(&mut rng, true))
            .collect();
        let xb: Vec<f32> = (0..bd.iter().product::<u64>())
            .map(|_| value(&mut rng, true))
            .collect();
        let total = od.iter().product::<u64>();
        let mut want = vec![0u8; total as usize * 4];
        cpu::add(
            cpu::AddKind::F32,
            &bytes_of(&xa),
            cpu::Dims::of(&ad).unwrap(),
            &bytes_of(&xb),
            cpu::Dims::of(&bd).unwrap(),
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        let ta = g::broadcast_tables(&ad, &od).map_err(|x| format!("{x:?}"))?;
        let tb = g::broadcast_tables(&bd, &od).map_err(|x| format!("{x:?}"))?;
        let (d, total32) = g::gather_words(&od).map_err(|x| format!("{x:?}"))?;
        let (ab, bb) = (up(&bytes_of(&xa))?, up(&bytes_of(&xb))?);
        let out = card.alloc(total as usize * 4)?;
        let (ua, ub): (Vec<Buffer>, Vec<Buffer>) = (
            ta.iter().map(|t| upu(t)).collect::<Result<_, _>>()?,
            tb.iter().map(|t| upu(t)).collect::<Result<_, _>>()?,
        );
        let cfg = g::launch_config(u64::from(total32))?;
        add.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&ab),
                Arg::Ptr(&bb),
                Arg::Ptr(&out),
                Arg::Ptr(&ua[0]),
                Arg::Ptr(&ua[1]),
                Arg::Ptr(&ua[2]),
                Arg::Ptr(&ua[3]),
                Arg::Ptr(&ub[0]),
                Arg::Ptr(&ub[1]),
                Arg::Ptr(&ub[2]),
                Arg::Ptr(&ub[3]),
                Arg::U32(d[0]),
                Arg::U32(d[1]),
                Arg::U32(d[2]),
                Arg::U32(total32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(name, &down(&out, total as usize * 4)?, &want, &mut failures);
    }

    // ---- the entries of onnx-graph version 2, not yet registered: Mul, Concat, Slice ----
    println!("Version 2 (Mul, Concat, Slice; bit for bit with the CPU oracle)");
    for (name, ad, bd) in [
        ("mul same shape", vec![2u64, 3, 4, 5], vec![2u64, 3, 4, 5]),
        ("mul bias broadcast", vec![2, 3, 4, 5], vec![1, 3, 1, 1]),
        ("mul two-sided broadcast", vec![4, 1, 6], vec![1, 5, 1]),
        ("mul rank mismatch", vec![2, 3, 4, 5], vec![5]),
    ] {
        let rank = ad.len().max(bd.len());
        let od: Vec<u64> = (0..rank)
            .map(|i| {
                let a = if i + ad.len() >= rank {
                    ad[i + ad.len() - rank]
                } else {
                    1
                };
                let b = if i + bd.len() >= rank {
                    bd[i + bd.len() - rank]
                } else {
                    1
                };
                a.max(b)
            })
            .collect();
        let mut xa: Vec<f32> = (0..ad.iter().product::<u64>())
            .map(|_| value(&mut rng, true))
            .collect();
        let mut xb: Vec<f32> = (0..bd.iter().product::<u64>())
            .map(|_| value(&mut rng, true))
            .collect();
        // the cases the AMD review made hard requirements: an overflow, -0 * +0, a subnormal result
        if xa.len() > 3 && xb.len() > 3 {
            xa[0] = f32::MAX;
            xb[0] = 2.0;
            xa[1] = -0.0;
            xb[1] = 0.0;
            xa[2] = f32::MIN_POSITIVE;
            xb[2] = 0.25;
            xa[3] = 1e-45;
            xb[3] = 0.5;
        }
        let total = od.iter().product::<u64>();
        let mut want = vec![0u8; total as usize * 4];
        cpu::mul_f32(
            &bytes_of(&xa),
            cpu::Dims::of(&ad).unwrap(),
            &bytes_of(&xb),
            cpu::Dims::of(&bd).unwrap(),
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        let ta = g::broadcast_tables(&ad, &od).map_err(|x| format!("{x:?}"))?;
        let tb = g::broadcast_tables(&bd, &od).map_err(|x| format!("{x:?}"))?;
        let (d, total32) = g::gather_words(&od).map_err(|x| format!("{x:?}"))?;
        let (ab, bb) = (up(&bytes_of(&xa))?, up(&bytes_of(&xb))?);
        let out = card.alloc(total as usize * 4)?;
        let (ua, ub): (Vec<Buffer>, Vec<Buffer>) = (
            ta.iter().map(|t| upu(t)).collect::<Result<_, _>>()?,
            tb.iter().map(|t| upu(t)).collect::<Result<_, _>>()?,
        );
        let cfg = g::launch_config(u64::from(total32))?;
        mul.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&ab),
                Arg::Ptr(&bb),
                Arg::Ptr(&out),
                Arg::Ptr(&ua[0]),
                Arg::Ptr(&ua[1]),
                Arg::Ptr(&ua[2]),
                Arg::Ptr(&ua[3]),
                Arg::Ptr(&ub[0]),
                Arg::Ptr(&ub[1]),
                Arg::Ptr(&ub[2]),
                Arg::Ptr(&ub[3]),
                Arg::U32(d[0]),
                Arg::U32(d[1]),
                Arg::U32(d[2]),
                Arg::U32(total32),
            ],
            None,
        )?;
        card.synchronize()?;
        let got = down(&out, total as usize * 4)?;
        mismatch(name, &got, &want, &mut failures);
        // the subnormal and the overflow are exactly the CPU's, not merely numerically close
        if xa.len() > 3 && xb.len() > 3 && ad == bd {
            let (g0, g3) = (&got[0..4], &got[12..16]);
            let (w0, w3) = (&want[0..4], &want[12..16]);
            if g0 != w0 || g3 != w3 {
                println!("    the overflow or the subnormal product differs from the CPU");
                failures += 1;
            }
        }
    }
    for (name, shapes, axis) in [
        (
            "concat axis 1, two operands",
            vec![vec![2u64, 3, 4], vec![2, 2, 4]],
            1usize,
        ),
        (
            "concat axis 0, three operands",
            vec![vec![1u64, 5], vec![2, 5], vec![3, 5]],
            0,
        ),
        (
            "concat last axis",
            vec![vec![2u64, 3, 2], vec![2, 3, 1], vec![2, 3, 5]],
            2,
        ),
        ("concat of one operand", vec![vec![3u64, 4, 5]], 1),
        (
            "concat NCHW channels",
            vec![vec![1u64, 16, 8, 8], vec![1, 16, 8, 8]],
            1,
        ),
    ] {
        let mut od = shapes[0].clone();
        od[axis] = shapes.iter().map(|s| s[axis]).sum();
        let data: Vec<Vec<f32>> = shapes
            .iter()
            .map(|s| {
                (0..s.iter().product::<u64>())
                    .map(|_| value(&mut rng, true))
                    .collect()
            })
            .collect();
        let total = od.iter().product::<u64>();
        let mut want = vec![0u8; total as usize * 4];
        let host: Vec<Vec<u8>> = data.iter().map(|d| bytes_of(d)).collect();
        let operands: Vec<(&[u8], cpu::Dims)> = host
            .iter()
            .zip(&shapes)
            .map(|(h, s)| (h.as_slice(), cpu::Dims::of(s).unwrap()))
            .collect();
        cpu::concat(&operands, axis, 4, &mut want, cpu::Dims::of(&od).unwrap());
        let out = card.alloc(total as usize * 4)?;
        let mut before = 0u64;
        for (h, s) in host.iter().zip(&shapes) {
            let src = up(h)?;
            let w = g::concat_words(s, &od, axis, before).map_err(|x| format!("{x:?}"))?;
            let cfg = g::launch_config(u64::from(w[3]))?;
            concat_copy.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&src),
                    Arg::Ptr(&out),
                    Arg::U32(w[0]),
                    Arg::U32(w[1]),
                    Arg::U32(w[2]),
                    Arg::U32(w[3]),
                ],
                None,
            )?;
            before += s[axis];
        }
        card.synchronize()?;
        mismatch(name, &down(&out, total as usize * 4)?, &want, &mut failures);
    }
    for (name, in_dims, selection) in [
        (
            "slice step 1",
            vec![3u64, 4, 6],
            vec![(2usize, 1i64, 5i64, 1i64)],
        ),
        (
            "slice steps 2 and 3, two axes",
            vec![5, 7, 9],
            vec![(1, 0, 7, 2), (2, 1, 9, 3)],
        ),
        (
            "slice negative start and end",
            vec![4, 10],
            vec![(1, -3, i64::MAX, 1)],
        ),
        (
            "slice clamps (min / max)",
            vec![4, 10],
            vec![(1, i64::MIN, 6, 1), (0, 1, i64::MAX, 1)],
        ),
        (
            "slice negative step",
            vec![3, 10],
            vec![(1, -1, i64::MIN, -2)],
        ),
        (
            "slice negative step, wrap and clamp",
            vec![3, 10],
            vec![(1, 100, -4, -3)],
        ),
        (
            "slice YOLOX focus (stride 2 on h and w)",
            vec![1, 3, 16, 16],
            vec![(2, 0, i64::MAX, 2), (3, 1, i64::MAX, 2)],
        ),
        ("slice rank 1", vec![17], vec![(0, 3, 15, 4)]),
    ] {
        let x: Vec<f32> = (0..in_dims.iter().product::<u64>())
            .map(|_| value(&mut rng, true))
            .collect();
        let (tables, od) = g::slice_tables(&in_dims, &selection).map_err(|x| format!("{x:?}"))?;
        let mut want = vec![0u8; od.iter().product::<u64>() as usize * 4];
        cpu::slice(
            &bytes_of(&x),
            cpu::Dims::of(&in_dims).unwrap(),
            &selection,
            4,
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        let got = run_gather(&up(&bytes_of(&x))?, &tables, &od)?;
        mismatch(name, &got, &want, &mut failures);
    }

    // ---- Relu, Sigmoid ----
    println!(
        "Relu (bit for bit), Sigmoid (within 4 ulp of the reference, or flushed under 2^-126)"
    );
    {
        let x: Vec<f32> = (0..1_000_003).map(|_| value(&mut rng, true)).collect();
        let total = x.len() as u64;
        let mut want = vec![0u8; x.len() * 4];
        cpu::relu_f32(&bytes_of(&x), &mut want, x.len());
        let (xb, out) = (up(&bytes_of(&x))?, card.alloc(x.len() * 4)?);
        let cfg = g::launch_config(total)?;
        relu.launch(
            cfg.grid,
            cfg.block,
            0,
            &[Arg::Ptr(&xb), Arg::Ptr(&out), Arg::U32(total as u32)],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            "relu 1,000,003 values",
            &down(&out, x.len() * 4)?,
            &want,
            &mut failures,
        );
    }
    {
        // every 64th binary32 in [-110, 110] plus the specials: the sweep the AMD and Metal programs are held to
        let mut x: Vec<f32> = (0u32..=u32::MAX)
            .step_by(64)
            .map(f32::from_bits)
            .filter(|v| v.is_finite() && v.abs() <= 110.0)
            .collect();
        x.extend([
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            0.0,
            -0.0,
            88.7228,
            -88.7228,
            87.3365,
            -87.3365,
            103.0,
            -103.0,
        ]);
        let total = x.len() as u64;
        let mut want = vec![0u8; x.len() * 4];
        for (xs, ws) in x.chunks(1 << 20).zip(want.chunks_mut(4 << 20)) {
            cpu::sigmoid_f32(&bytes_of(xs), ws, xs.len());
        }
        let (xb, out) = (up(&bytes_of(&x))?, card.alloc(x.len() * 4)?);
        let cfg = g::launch_config(total)?;
        sigmoid.launch(
            cfg.grid,
            cfg.block,
            0,
            &[Arg::Ptr(&xb), Arg::Ptr(&out), Arg::U32(total as u32)],
            None,
        )?;
        card.synchronize()?;
        let got = down(&out, x.len() * 4)?;
        let key = |v: f32| -> i64 {
            let b = v.to_bits() as i32;
            i64::from(if b < 0 { i32::MIN.wrapping_sub(b) } else { b })
        };
        let (mut worst, mut flushed, mut bad, mut histogram) = (0i64, 0usize, 0usize, [0usize; 5]);
        for (i, (g4, w4)) in got.chunks(4).zip(want.chunks(4)).enumerate() {
            let (y, r) = (
                f32::from_le_bytes(g4.try_into().unwrap()),
                f32::from_le_bytes(w4.try_into().unwrap()),
            );
            if y.is_nan() || r.is_nan() {
                if !(y.is_nan() && r.is_nan()) {
                    bad += 1;
                    println!("    NaN mismatch at {} ({y} vs {r})", x[i]);
                }
                continue;
            }
            let d = (key(y) - key(r)).abs();
            if d <= 4 {
                worst = worst.max(d);
                histogram[d as usize] += 1;
            } else if y == 0.0 && r.abs() < f32::MIN_POSITIVE {
                flushed += 1;
            } else {
                bad += 1;
                if bad < 6 {
                    println!(
                        "    x = {} ({:#x}): {y:e} vs {r:e}, {d} ulp",
                        x[i],
                        x[i].to_bits()
                    );
                }
            }
        }
        println!(
            "  sigmoid sweep [{} values]: worst {worst} ulp, histogram 0..4 ulp {histogram:?}, {flushed} flushed, {bad} out of class",
            x.len()
        );
        if bad != 0 {
            failures += 1;
        }
        let us = time(
            &sigmoid,
            &cfg,
            &[Arg::Ptr(&xb), Arg::Ptr(&out), Arg::U32(total as u32)],
        )?;
        println!("    {us:.0} us for {} values", x.len());
    }
    // ---- version 3: HardSigmoid, BatchNormalization, GlobalAveragePool, ConvTranspose (bit for bit) ----
    println!("HardSigmoid, BatchNormalization, GlobalAveragePool, ConvTranspose (bit for bit)");
    for (alpha, beta) in [
        (0.16666667_f32, 0.5_f32),
        (0.1666667, 0.5),
        (0.2, 0.5),
        (0.0, -0.0),
    ] {
        let x: Vec<f32> = (0..1_000_003).map(|_| value(&mut rng, true)).collect();
        let total = x.len() as u64;
        let mut want = vec![0u8; x.len() * 4];
        cpu::hardsigmoid_f32(&bytes_of(&x), alpha, beta, &mut want, x.len());
        let (xb, out) = (up(&bytes_of(&x))?, card.alloc(x.len() * 4)?);
        let cfg = g::launch_config(total)?;
        hardsigmoid.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&out),
                Arg::U32(alpha.to_bits()),
                Arg::U32(beta.to_bits()),
                Arg::U32(total as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("hardsigmoid alpha {alpha} beta {beta}, 1,000,003 values"),
            &down(&out, x.len() * 4)?,
            &want,
            &mut failures,
        );
    }
    for (dims, epsilon) in [
        (vec![2_u64, 5, 7, 9], 1e-5_f32),
        (vec![1, 96, 40, 40], 1e-5),
        (vec![3, 4], 1e-3),
        (vec![1, 1, 1, 1], 1e-5),
    ] {
        let n: u64 = dims.iter().product();
        let channels = dims[1] as usize;
        let x: Vec<f32> = (0..n).map(|_| value(&mut rng, true)).collect();
        let scale: Vec<f32> = (0..channels).map(|_| value(&mut rng, false)).collect();
        let bias: Vec<f32> = (0..channels).map(|_| value(&mut rng, false)).collect();
        let mean: Vec<f32> = (0..channels).map(|_| value(&mut rng, false)).collect();
        let var: Vec<f32> = (0..channels)
            .map(|_| value(&mut rng, false).abs())
            .collect();
        let mut want = vec![0u8; n as usize * 4];
        cpu::batchnorm_f32(
            &bytes_of(&x),
            cpu::Dims::of(&dims).unwrap(),
            &bytes_of(&scale),
            &bytes_of(&bias),
            &bytes_of(&mean),
            &bytes_of(&var),
            epsilon,
            &mut want,
        );
        let plane: u64 = dims[2..].iter().product();
        let (xb, sb, bb, mb, vb, out) = (
            up(&bytes_of(&x))?,
            up(&bytes_of(&scale))?,
            up(&bytes_of(&bias))?,
            up(&bytes_of(&mean))?,
            up(&bytes_of(&var))?,
            card.alloc(n as usize * 4)?,
        );
        let cfg = g::launch_config(n)?;
        batchnorm.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&sb),
                Arg::Ptr(&bb),
                Arg::Ptr(&mb),
                Arg::Ptr(&vb),
                Arg::Ptr(&out),
                Arg::U32(plane as u32),
                Arg::U32(channels as u32),
                Arg::U32(epsilon.to_bits()),
                Arg::U32(n as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("batchnorm {dims:?}"),
            &down(&out, n as usize * 4)?,
            &want,
            &mut failures,
        );
    }
    for (dims, specials) in [
        (vec![2_u64, 7, 13, 11], true),
        (vec![1, 64, 40, 40], true),
        (vec![1, 3, 1, 1], true),
        (vec![1, 192, 80, 80], true),
        (vec![1, 64, 40, 40], false),
        (vec![1, 5, 301, 257], false),
        (vec![3, 40, 31, 17], false),
    ] {
        let n: u64 = dims.iter().product();
        let planes = dims[0] * dims[1];
        let plane = dims[2] * dims[3];
        let x: Vec<f32> = (0..n).map(|_| value(&mut rng, specials)).collect();
        let mut want = vec![0u8; planes as usize * 4];
        for (p, w) in want.chunks_mut(4).enumerate() {
            let at = p * plane as usize;
            w.copy_from_slice(&reference::tree_mean(&x[at..at + plane as usize]).to_le_bytes());
        }
        let (xb, out) = (up(&bytes_of(&x))?, card.alloc(planes as usize * 4)?);
        globalavgpool.launch(
            [planes as u32, 1, 1],
            [g::GLOBALAVGPOOL_THREADS, 1, 1],
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&out),
                Arg::U32(plane as u32),
                Arg::U32(planes as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("global average pool {dims:?}"),
            &down(&out, planes as usize * 4)?,
            &want,
            &mut failures,
        );
    }
    for (x_dims, w_dims, bias_on) in [
        (vec![1_u64, 16, 5, 6], vec![16_u64, 8, 2, 2], true),
        (vec![2, 4, 3, 3], vec![4, 5, 3, 3], false),
        (vec![1, 96, 40, 40], vec![96, 24, 2, 2], true),
        (vec![1, 24, 160, 160], vec![24, 1, 2, 2], true),
        (vec![1, 3, 2, 2], vec![3, 2, 1, 1], false),
        (vec![2, 5, 7, 3], vec![5, 6, 1, 8], true),
        (vec![1, 4, 5, 5], vec![4, 3, 4, 4], true),
        (vec![1, 7, 3, 4], vec![7, 2, 2, 5], false),
    ] {
        let (kh, kw) = (w_dims[2], w_dims[3]);
        let od = vec![x_dims[0], w_dims[1], x_dims[2] * kh, x_dims[3] * kw];
        let nx: u64 = x_dims.iter().product();
        let nw: u64 = w_dims.iter().product();
        let no: u64 = od.iter().product();
        let x: Vec<f32> = (0..nx).map(|_| value(&mut rng, false)).collect();
        let w: Vec<f32> = (0..nw).map(|_| value(&mut rng, false)).collect();
        let bias: Vec<f32> = (0..w_dims[1]).map(|_| value(&mut rng, false)).collect();
        let (xbytes, wbytes, bbytes) = (bytes_of(&x), bytes_of(&w), bytes_of(&bias));
        let mut want = vec![0u8; no as usize * 4];
        cpu::conv_transpose_f32(
            &xbytes,
            cpu::Dims::of(&x_dims).unwrap(),
            &wbytes,
            cpu::Dims::of(&w_dims).unwrap(),
            bias_on.then_some(bbytes.as_slice()),
            [kh, kw],
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        let (xb, wb, bb, out) = (
            up(&xbytes)?,
            up(&wbytes)?,
            up(&bbytes)?,
            card.alloc(no as usize * 4)?,
        );
        let cfg = g::launch_config(g::convtranspose_threads(no, w_dims[1], kh * kw, 1))?;
        convtranspose.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&wb),
                Arg::Ptr(&bb),
                Arg::Ptr(&out),
                Arg::U32(x_dims[1] as u32),
                Arg::U32(x_dims[2] as u32),
                Arg::U32(x_dims[3] as u32),
                Arg::U32(w_dims[1] as u32),
                Arg::U32(kh as u32),
                Arg::U32(kw as u32),
                Arg::U32(od[2] as u32),
                Arg::U32(od[3] as u32),
                Arg::U32(u32::from(bias_on)),
                Arg::U32(no as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("convtranspose x {x_dims:?} w {w_dims:?} bias {bias_on}"),
            &down(&out, no as usize * 4)?,
            &want,
            &mut failures,
        );
        if no > 100_000 {
            let us = time(
                &convtranspose,
                &cfg,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&wb),
                    Arg::Ptr(&bb),
                    Arg::Ptr(&out),
                    Arg::U32(x_dims[1] as u32),
                    Arg::U32(x_dims[2] as u32),
                    Arg::U32(x_dims[3] as u32),
                    Arg::U32(w_dims[1] as u32),
                    Arg::U32(kh as u32),
                    Arg::U32(kw as u32),
                    Arg::U32(od[2] as u32),
                    Arg::U32(od[3] as u32),
                    Arg::U32(u32::from(bias_on)),
                    Arg::U32(no as u32),
                ],
            )?;
            println!("    {us:.0} us");
        }
    }
    // ---- version 4: Sub, Div, Sqrt, Pow (x * x), ReduceMean, Softmax, MatMul, AveragePool (bit for bit) ----
    println!("Sub, Div, Sqrt, Pow, ReduceMean, Softmax, MatMul, AveragePool (bit for bit)");
    {
        // elementwise: two operands of one shape, the identity broadcast tables
        let dims = vec![2_u64, 3, 17, 19];
        let n: u64 = dims.iter().product();
        let a: Vec<f32> = (0..n).map(|_| value(&mut rng, true)).collect();
        let b: Vec<f32> = (0..n).map(|_| value(&mut rng, true)).collect();
        let tables = g::broadcast_tables(&dims, &dims).map_err(|x| format!("{x:?}"))?;
        let (words, total) = g::gather_words(&dims).map_err(|x| format!("{x:?}"))?;
        let (ab, bb) = (up(&bytes_of(&a))?, up(&bytes_of(&b))?);
        let ta: Vec<Buffer> = tables.iter().map(|t| upu(t)).collect::<Result<_, _>>()?;
        let tb: Vec<Buffer> = tables.iter().map(|t| upu(t)).collect::<Result<_, _>>()?;
        for (name, kernel, oracle) in [
            (
                "sub",
                &sub,
                cpu::sub_f32 as fn(&[u8], cpu::Dims, &[u8], cpu::Dims, &mut [u8], cpu::Dims),
            ),
            ("div", &div, cpu::div_f32),
        ] {
            let out = card.alloc(n as usize * 4)?;
            let mut want = vec![0u8; n as usize * 4];
            let d = cpu::Dims::of(&dims).unwrap();
            oracle(&bytes_of(&a), d, &bytes_of(&b), d, &mut want, d);
            let cfg = g::launch_config(u64::from(total))?;
            let mut args = vec![Arg::Ptr(&ab), Arg::Ptr(&bb), Arg::Ptr(&out)];
            args.extend(ta.iter().map(Arg::Ptr));
            args.extend(tb.iter().map(Arg::Ptr));
            args.extend(words.iter().map(|w| Arg::U32(*w)));
            args.push(Arg::U32(total));
            kernel.launch(cfg.grid, cfg.block, 0, &args, None)?;
            card.synchronize()?;
            mismatch(
                &format!("{name} {dims:?}"),
                &down(&out, n as usize * 4)?,
                &want,
                &mut failures,
            );
        }
    }
    for (name, kernel) in [("sqrt", &sqrt), ("pow 2 (x * x)", &square)] {
        let x: Vec<f32> = (0..1_000_003).map(|_| value(&mut rng, true)).collect();
        let total = x.len() as u64;
        let mut want = vec![0u8; x.len() * 4];
        if name == "sqrt" {
            cpu::sqrt_f32(&bytes_of(&x), &mut want, x.len());
        } else {
            cpu::square_f32(&bytes_of(&x), &mut want, x.len());
        }
        let (xb, out) = (up(&bytes_of(&x))?, card.alloc(x.len() * 4)?);
        let cfg = g::launch_config(total)?;
        kernel.launch(
            cfg.grid,
            cfg.block,
            0,
            &[Arg::Ptr(&xb), Arg::Ptr(&out), Arg::U32(total as u32)],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("{name}, 1,000,003 values"),
            &down(&out, x.len() * 4)?,
            &want,
            &mut failures,
        );
    }
    for dims in [
        vec![1_u64, 40, 120],
        vec![1, 8, 40, 40],
        vec![3, 5, 7],
        vec![1, 1, 1],
    ] {
        let n: u64 = dims.iter().product();
        let last = *dims.last().unwrap();
        let rows = n / last;
        let x: Vec<f32> = (0..n).map(|_| value(&mut rng, true)).collect();
        let d = cpu::Dims::of(&dims).unwrap();
        let (xb, rb, sb) = (
            up(&bytes_of(&x))?,
            card.alloc(rows as usize * 4)?,
            card.alloc(n as usize * 4)?,
        );
        // ReduceMean over the last axis
        let mut want = vec![0u8; rows as usize * 4];
        cpu::reduce_mean_last_f32(&bytes_of(&x), d, &mut want);
        let cfg = g::launch_config(rows)?;
        reducemean.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&rb),
                Arg::U32(last as u32),
                Arg::U32(rows as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("reduce mean {dims:?}"),
            &down(&rb, rows as usize * 4)?,
            &want,
            &mut failures,
        );
        // Softmax over the last axis
        let mut want = vec![0u8; n as usize * 4];
        cpu::softmax_last_f32(&bytes_of(&x), d, &mut want);
        softmax.launch(
            [rows as u32, 1, 1],
            [g::GRAPH_KERNEL_BLOCK, 1, 1],
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&sb),
                Arg::U32(last as u32),
                Arg::U32(rows as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("softmax {dims:?}"),
            &down(&sb, n as usize * 4)?,
            &want,
            &mut failures,
        );
        // the block-a-row kernel: the same bits
        let sb_rows = card.alloc(n as usize * 4)?;
        softmax_rows.launch(
            [rows as u32, 1, 1],
            [g::GRAPH_KERNEL_BLOCK, 1, 1],
            g::layernorm_rows_shared_bytes(last) as u32,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&sb_rows),
                Arg::U32(last as u32),
                Arg::U32(rows as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("softmax-rows {dims:?}"),
            &down(&sb_rows, n as usize * 4)?,
            &want,
            &mut failures,
        );
    }
    {
        // softmax on large magnitudes and on rows with infinities (the exponential's branches)
        let rows = 64_u64;
        let last = 33_u64;
        let mut x: Vec<f32> = Vec::new();
        for r in 0..rows {
            for i in 0..last {
                let scale = [1.0_f32, 30.0, 90.0, 1e4][(r % 4) as usize];
                x.push(
                    value(&mut rng, false) * scale
                        + if r == 7 && i == 3 {
                            f32::NEG_INFINITY
                        } else {
                            0.0
                        },
                );
            }
        }
        let d = cpu::Dims::of(&[rows, last]).unwrap();
        let n = rows * last;
        let mut want = vec![0u8; n as usize * 4];
        cpu::softmax_last_f32(&bytes_of(&x), d, &mut want);
        let (xb, sb) = (up(&bytes_of(&x))?, card.alloc(n as usize * 4)?);
        softmax.launch(
            [rows as u32, 1, 1],
            [g::GRAPH_KERNEL_BLOCK, 1, 1],
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&sb),
                Arg::U32(last as u32),
                Arg::U32(rows as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            "softmax wide range",
            &down(&sb, n as usize * 4)?,
            &want,
            &mut failures,
        );
        let sb_rows = card.alloc(n as usize * 4)?;
        softmax_rows.launch(
            [rows as u32, 1, 1],
            [g::GRAPH_KERNEL_BLOCK, 1, 1],
            g::layernorm_rows_shared_bytes(last) as u32,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&sb_rows),
                Arg::U32(last as u32),
                Arg::U32(rows as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            "softmax-rows wide range",
            &down(&sb_rows, n as usize * 4)?,
            &want,
            &mut failures,
        );
    }
    {
        // softmax rows of attention widths, a leading NaN, an infinity, a constant row and the longest row the block kernel takes
        for (rows, last) in [(5_u64, 1_u64), (130, 128), (9, 255), (4, 1000), (2, 8192)] {
            let mut x: Vec<f32> = (0..rows * last).map(|_| value(&mut rng, false)).collect();
            if rows > 2 {
                x[0] = f32::NAN;
                x[last as usize + 1] = f32::INFINITY;
                for v in &mut x[2 * last as usize..3 * last as usize] {
                    *v = 3.5;
                }
            }
            let d = cpu::Dims::of(&[rows, last]).unwrap();
            let n = rows * last;
            let mut want = vec![0u8; n as usize * 4];
            cpu::softmax_last_f32(&bytes_of(&x), d, &mut want);
            let (xb, sb) = (up(&bytes_of(&x))?, card.alloc(n as usize * 4)?);
            softmax_rows.launch(
                [rows as u32, 1, 1],
                [g::GRAPH_KERNEL_BLOCK, 1, 1],
                g::layernorm_rows_shared_bytes(last) as u32,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&sb),
                    Arg::U32(last as u32),
                    Arg::U32(rows as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("softmax-rows {rows}x{last} with NaN, infinity and a constant row"),
                &down(&sb, n as usize * 4)?,
                &want,
                &mut failures,
            );
        }
    }
    {
        // softmax rows past shared memory: the recognition head's width, a leading NaN, an infinity, a constant row, and one row alone against the same row among others
        for (rows, last) in [(3_u64, 8193_u64), (6, 18385), (1, 40000), (160, 18385)] {
            let mut x: Vec<f32> = (0..rows * last).map(|_| value(&mut rng, false)).collect();
            if rows > 2 {
                x[0] = f32::NAN;
                x[last as usize + 1] = f32::INFINITY;
                for v in &mut x[2 * last as usize..3 * last as usize] {
                    *v = 3.5;
                }
            }
            if rows == 160 {
                // the recognition head's shape: a wide range of low logits and one peak a row
                for (at, v) in x.iter_mut().enumerate() {
                    *v = *v * 3.0 - 25.0;
                    if at % 18385 == (at / 18385) * 97 {
                        *v += 40.0;
                    }
                }
            }
            let d = cpu::Dims::of(&[rows, last]).unwrap();
            let n = rows * last;
            let mut want = vec![0u8; n as usize * 4];
            cpu::softmax_last_f32(&bytes_of(&x), d, &mut want);
            let (xb, sb) = (up(&bytes_of(&x))?, card.alloc(n as usize * 4)?);
            softmax.launch(
                [rows as u32, 1, 1],
                [g::GRAPH_KERNEL_BLOCK, 1, 1],
                0,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&sb),
                    Arg::U32(last as u32),
                    Arg::U32(rows as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            let got = down(&sb, n as usize * 4)?;
            mismatch(
                &format!("softmax {rows}x{last} past shared memory"),
                &got,
                &want,
                &mut failures,
            );
            // the last row alone is the same bits as among the others
            let row_bytes = last as usize * 4;
            let tail = &x[(rows as usize - 1) * last as usize..];
            let (xs, ss) = (up(&bytes_of(tail))?, card.alloc(row_bytes)?);
            softmax.launch(
                [1, 1, 1],
                [g::GRAPH_KERNEL_BLOCK, 1, 1],
                0,
                &[
                    Arg::Ptr(&xs),
                    Arg::Ptr(&ss),
                    Arg::U32(last as u32),
                    Arg::U32(1),
                ],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("softmax {rows}x{last} last row alone"),
                &down(&ss, row_bytes)?,
                &got[got.len() - row_bytes..],
                &mut failures,
            );
        }
    }
    for (a_dims, b_dims) in [
        (vec![40_u64, 120], vec![120_u64, 360]),
        (vec![1, 8, 40, 15], vec![1, 8, 15, 40]),
        (vec![1, 40, 120], vec![120, 18385]),
        (vec![2, 3, 5, 7], vec![1, 3, 7, 4]),
        (vec![3, 1, 4, 6], vec![5, 6, 2]),
        (vec![2, 50, 37], vec![37, 70]),
        (vec![2, 3, 33, 19], vec![2, 1, 19, 41]),
    ] {
        let (ar, br) = (a_dims.len(), b_dims.len());
        let (m, k, n) = (a_dims[ar - 2], a_dims[ar - 1], b_dims[br - 1]);
        let batch = std::cmp::max(ar, br) - 2;
        let pad = |d: &[u64]| {
            let mut out = vec![1_u64; batch + 2 - d.len()];
            out.extend_from_slice(d);
            out
        };
        let (pa, pb) = (pad(&a_dims), pad(&b_dims));
        let mut od: Vec<u64> = (0..batch).map(|i| pa[i].max(pb[i])).collect();
        od.extend([m, n]);
        let no: u64 = od.iter().product();
        let a: Vec<f32> = (0..a_dims.iter().product::<u64>())
            .map(|_| value(&mut rng, false))
            .collect();
        let b: Vec<f32> = (0..b_dims.iter().product::<u64>())
            .map(|_| value(&mut rng, false))
            .collect();
        let mut want = vec![0u8; no as usize * 4];
        cpu::matmul_f32(
            &bytes_of(&a),
            cpu::Dims::of(&a_dims).unwrap(),
            &bytes_of(&b),
            cpu::Dims::of(&b_dims).unwrap(),
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        // the batch axes as two (the output's last two), a broadcast or missing axis with stride zero
        let at = |d: &[u64], from_end: usize| -> u64 {
            d.len().checked_sub(from_end).map_or(1, |i| d[i])
        };
        let (bd1, bd0) = (at(&od[..od.len() - 2], 2), at(&od[..od.len() - 2], 1));
        let _ = bd1;
        let strides_of = |d: &[u64], rows: u64, cols: u64| -> [u64; 2] {
            let own = &d[..d.len() - 2];
            let axis = |from_end: usize| -> u64 {
                let Some(i) = own.len().checked_sub(from_end) else {
                    return 0;
                };
                if own[i] == 1 {
                    return 0;
                }
                rows * cols * own[i + 1..].iter().product::<u64>()
            };
            [axis(2), axis(1)]
        };
        let [a1, a0] = strides_of(&a_dims, m, k);
        let [b1, b0] = strides_of(&b_dims, k, n);
        let (ab, bb, out) = (
            up(&bytes_of(&a))?,
            up(&bytes_of(&b))?,
            card.alloc(no as usize * 4)?,
        );
        let cfg = g::launch_config(no)?;
        matmul.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&ab),
                Arg::Ptr(&bb),
                Arg::Ptr(&out),
                Arg::U32(m as u32),
                Arg::U32(n as u32),
                Arg::U32(k as u32),
                Arg::U32(bd0 as u32),
                Arg::U32(a1 as u32),
                Arg::U32(a0 as u32),
                Arg::U32(b1 as u32),
                Arg::U32(b0 as u32),
                Arg::U32(no as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("matmul {a_dims:?} x {b_dims:?}"),
            &down(&out, no as usize * 4)?,
            &want,
            &mut failures,
        );
        // the tiled kernel (the right operand first), a block a tile of one batch
        let block = g::matmul_tiled_block();
        let blocks = g::matmul_tiled_blocks(m, n, no / (m * n));
        matmul_tiled.launch(
            [blocks as u32, 1, 1],
            [block, 1, 1],
            0,
            &[
                Arg::Ptr(&bb),
                Arg::Ptr(&ab),
                Arg::Ptr(&out),
                Arg::U32(m as u32),
                Arg::U32(n as u32),
                Arg::U32(k as u32),
                Arg::U32(bd0 as u32),
                Arg::U32(a1 as u32),
                Arg::U32(a0 as u32),
                Arg::U32(b1 as u32),
                Arg::U32(b0 as u32),
                Arg::U32(no as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("    (the tiled matmul) {a_dims:?} x {b_dims:?}"),
            &down(&out, no as usize * 4)?,
            &want,
            &mut failures,
        );
    }
    for (x_dims, kernel, strides) in [
        (vec![1_u64, 120, 3, 80], [3_u64, 2], [3_u64, 2]),
        (vec![2, 5, 9, 8], [3, 2], [3, 2]),
        (vec![1, 4, 6, 6], [2, 2], [1, 1]),
    ] {
        let od = vec![
            x_dims[0],
            x_dims[1],
            (x_dims[2] - kernel[0]) / strides[0] + 1,
            (x_dims[3] - kernel[1]) / strides[1] + 1,
        ];
        let nx: u64 = x_dims.iter().product();
        let no: u64 = od.iter().product();
        let x: Vec<f32> = (0..nx).map(|_| value(&mut rng, true)).collect();
        let mut want = vec![0u8; no as usize * 4];
        cpu::averagepool_f32(
            &bytes_of(&x),
            cpu::Dims::of(&x_dims).unwrap(),
            kernel,
            strides,
            &mut want,
            cpu::Dims::of(&od).unwrap(),
        );
        let (xb, out) = (up(&bytes_of(&x))?, card.alloc(no as usize * 4)?);
        let cfg = g::launch_config(no)?;
        averagepool.launch(
            cfg.grid,
            cfg.block,
            0,
            &[
                Arg::Ptr(&xb),
                Arg::Ptr(&out),
                Arg::U32(x_dims[2] as u32),
                Arg::U32(x_dims[3] as u32),
                Arg::U32(od[2] as u32),
                Arg::U32(od[3] as u32),
                Arg::U32(kernel[0] as u32),
                Arg::U32(kernel[1] as u32),
                Arg::U32(strides[0] as u32),
                Arg::U32(strides[1] as u32),
                Arg::U32(no as u32),
            ],
            None,
        )?;
        card.synchronize()?;
        mismatch(
            &format!("average pool {x_dims:?} kernel {kernel:?}"),
            &down(&out, no as usize * 4)?,
            &want,
            &mut failures,
        );
    }
    // ---- version 6 (ADR-0045 amendments of 2026-11-01, Supertonic-3) ----
    {
        println!(
            "Version 6 elementwise (bit for bit with the CPU oracle, `tenta-numerics` in binary64)"
        );
        let (_me, erf) = load(g::erf_f32(target, &[]).map_err(e)?)?;
        let (_mt2, tanh) = load(g::tanh_f32(target, &[]).map_err(e)?)?;
        let (_msn, sin) = load(g::sin_f32(target, &[]).map_err(e)?)?;
        let (_mcs, cos) = load(g::cos_f32(target, &[]).map_err(e)?)?;
        let (_mex, exp) = load(g::exp_f32(target, &[]).map_err(e)?)?;
        let (_msp, softplus) = load(g::softplus_f32(target, &[]).map_err(e)?)?;
        let (_mrc, reciprocal) = load(g::reciprocal_f32(target, &[]).map_err(e)?)?;
        // the inputs: a dense grid of ordinary values, the specials of `value`, and the boundaries of the definitions
        let mut xs: Vec<f32> = Vec::new();
        let mut v = -40.0_f32;
        while v < 40.0 {
            xs.push(v);
            v += 0.0123;
        }
        for _ in 0..20_000 {
            xs.push(value(&mut rng, true));
        }
        for edge in [
            0.0_f32,
            -0.0,
            0.0625,
            -0.0625,
            0.062_499_996,
            5.999_999,
            6.0,
            -6.0,
            6.000_001,
            19.999_998,
            20.0,
            -20.0,
            37.999_996,
            38.0,
            -39.999_996,
            -40.0,
            88.0,
            -88.0,
            89.0,
            -104.0,
            1e-30,
            -1e-30,
            1.0e6,
            1.1e6,
            1.0e12,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            xs.push(edge);
        }
        let n = xs.len() as u64;
        let xb = up(&bytes_of(&xs))?;
        let ob = card.alloc(n as usize * 4)?;
        let cfg = g::launch_config(n)?;
        type Oracle = fn(&[u8], &mut [u8], usize);
        let cases: [(&str, &Function, Oracle); 7] = [
            ("erf", &erf, cpu::erf_f32),
            ("tanh", &tanh, cpu::tanh_f32),
            ("sin", &sin, cpu::sin_f32),
            ("cos", &cos, cpu::cos_f32),
            ("exp", &exp, cpu::exp_f32),
            ("softplus", &softplus, cpu::softplus_f32),
            ("reciprocal", &reciprocal, cpu::reciprocal_f32),
        ];
        for (name, function, oracle) in cases {
            let mut want = vec![0u8; n as usize * 4];
            oracle(&bytes_of(&xs), &mut want, n as usize);
            function.launch(
                cfg.grid,
                cfg.block,
                0,
                &[Arg::Ptr(&xb), Arg::Ptr(&ob), Arg::U32(n as u32)],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("{name} [{n} values]"),
                &down(&ob, n as usize * 4)?,
                &want,
                &mut failures,
            );
        }
        // Clip with each bound present or absent
        let (_mcl, clip) = load(g::clip_f32(target, &[]).map_err(e)?)?;
        for (lo, hi) in [
            (Some(-1.5_f32), Some(2.5_f32)),
            (Some(0.0), None),
            (None, Some(-3.0)),
            (None, None),
            (Some(-0.0), Some(0.0)),
        ] {
            let mut want = vec![0u8; n as usize * 4];
            cpu::clip_f32(
                &bytes_of(&xs),
                lo.map(f32::to_bits),
                hi.map(f32::to_bits),
                &mut want,
                n as usize,
            );
            clip.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&ob),
                    Arg::U32(lo.map_or(0, f32::to_bits)),
                    Arg::U32(hi.map_or(0, f32::to_bits)),
                    Arg::U32(u32::from(lo.is_some())),
                    Arg::U32(u32::from(hi.is_some())),
                    Arg::U32(n as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("clip {lo:?} {hi:?}"),
                &down(&ob, n as usize * 4)?,
                &want,
                &mut failures,
            );
        }
        // the comparison, the choice and the cast, with a broadcast shape
        let (_mpr, prelu) = load(g::prelu_f32(target, &[]).map_err(e)?)?;
        let (_meq, equal) = load(g::equal_f32(target, &[]).map_err(e)?)?;
        let (_mwh, where_k) = load(g::where_f32(target, &[]).map_err(e)?)?;
        let (_mc0, cast_ff) = load(g::cast_f32(target, 66, 66, &[]).map_err(e)?)?;
        let (_mc1, cast_fu) = load(g::cast_f32(target, 66, 100, &[]).map_err(e)?)?;
        let (_mc2, cast_uf) = load(g::cast_f32(target, 100, 66, &[]).map_err(e)?)?;
        let (_mc3, cast_uu) = load(g::cast_f32(target, 100, 100, &[]).map_err(e)?)?;
        for (a_dims, b_dims, label) in [
            (vec![4_u64, 5, 6], vec![4_u64, 5, 6], "same shape"),
            (vec![2, 3, 4, 5], vec![1, 3, 1, 1], "a channel slope"),
            (vec![2, 1, 7], vec![3, 1], "both broadcast"),
        ] {
            let out_dims: Vec<u64> = {
                let rank = a_dims.len().max(b_dims.len());
                let pad = |d: &[u64]| -> Vec<u64> {
                    let mut p = vec![1; rank - d.len()];
                    p.extend_from_slice(d);
                    p
                };
                pad(&a_dims)
                    .iter()
                    .zip(pad(&b_dims))
                    .map(|(p, q)| *p.max(&q))
                    .collect()
            };
            let total = out_dims.iter().product::<u64>();
            let a: Vec<f32> = (0..a_dims.iter().product::<u64>())
                .map(|i| {
                    if i % 5 == 0 {
                        1.0
                    } else {
                        value(&mut rng, true)
                    }
                })
                .collect();
            let b: Vec<f32> = (0..b_dims.iter().product::<u64>())
                .map(|i| {
                    if i % 5 == 0 {
                        1.0
                    } else {
                        value(&mut rng, true)
                    }
                })
                .collect();
            let (ad, bd, od) = (
                cpu::Dims::of(&a_dims).unwrap(),
                cpu::Dims::of(&b_dims).unwrap(),
                cpu::Dims::of(&out_dims).unwrap(),
            );
            let (ab, bb) = (up(&bytes_of(&a))?, up(&bytes_of(&b))?);
            let out = card.alloc(total as usize * 4)?;
            let (d, t) = g::gather_words(&out_dims)?;
            let mut tables = Vec::new();
            for operand in [&a_dims, &b_dims] {
                for table in g::broadcast_tables(operand, &out_dims)? {
                    tables.push(upu(&table)?);
                }
            }
            let cfg = g::launch_config(total)?;
            for (name, function, bytes_out) in [("prelu", &prelu, 4_usize), ("equal", &equal, 1)] {
                let mut want = vec![0u8; total as usize * bytes_out];
                if name == "prelu" {
                    cpu::prelu_f32(&bytes_of(&a), ad, &bytes_of(&b), bd, &mut want, od);
                } else {
                    cpu::equal_f32(&bytes_of(&a), ad, &bytes_of(&b), bd, &mut want, od);
                }
                let mut args = vec![Arg::Ptr(&ab), Arg::Ptr(&bb), Arg::Ptr(&out)];
                args.extend(tables.iter().map(Arg::Ptr));
                args.extend(d.iter().map(|v| Arg::U32(*v)));
                args.push(Arg::U32(t));
                function.launch(cfg.grid, cfg.block, 0, &args, None)?;
                card.synchronize()?;
                let got = down(&out, total as usize * bytes_out)?;
                if name == "prelu" {
                    mismatch(&format!("prelu {label}"), &got, &want, &mut failures);
                } else {
                    let bad = got.iter().zip(&want).filter(|(p, q)| p != q).count();
                    println!("  equal {label}: {bad} of {total} bytes differ");
                    if bad != 0 {
                        failures += 1;
                    }
                }
            }
            // Where: a condition byte from an Equal, the two operands as above
            let cond: Vec<u8> = (0..a_dims.iter().product::<u64>())
                .map(|i| u8::from(i % 3 != 0))
                .collect();
            let cb = up(&cond)?;
            let mut want = vec![0u8; total as usize * 4];
            cpu::where_f32(
                &cond,
                ad,
                &bytes_of(&a),
                ad,
                &bytes_of(&b),
                bd,
                &mut want,
                od,
            );
            let mut tables3 = Vec::new();
            for operand in [&a_dims, &a_dims, &b_dims] {
                for table in g::broadcast_tables(operand, &out_dims)? {
                    tables3.push(upu(&table)?);
                }
            }
            let mut args = vec![Arg::Ptr(&cb), Arg::Ptr(&ab), Arg::Ptr(&bb), Arg::Ptr(&out)];
            args.extend(tables3.iter().map(Arg::Ptr));
            args.extend(d.iter().map(|v| Arg::U32(*v)));
            args.push(Arg::U32(t));
            where_k.launch(cfg.grid, cfg.block, 0, &args, None)?;
            card.synchronize()?;
            mismatch(
                &format!("where {label}"),
                &down(&out, total as usize * 4)?,
                &want,
                &mut failures,
            );
        }
        // Cast, the four directions
        let cond: Vec<u8> = (0..xs.len()).map(|i| u8::from(i % 4 != 1)).collect();
        let (cb, ub) = (up(&cond)?, card.alloc(xs.len().max(16))?);
        for (name, function, from, to) in [
            ("cast f32 to f32", &cast_ff, 66_u32, 66_u32),
            ("cast f32 to bool", &cast_fu, 66, 100),
            ("cast bool to f32", &cast_uf, 100, 66),
            ("cast bool to bool", &cast_uu, 100, 100),
        ] {
            let source: &[u8] = if from == 66 { &bytes_of(&xs) } else { &cond };
            let width = if to == 66 { 4 } else { 1 };
            let mut want = vec![0u8; n as usize * width];
            cpu::cast_f32_u8(source, from, to, &mut want, n as usize);
            let input = if from == 66 { &xb } else { &cb };
            let output = if to == 66 { &ob } else { &ub };
            function.launch(
                cfg.grid,
                cfg.block,
                0,
                &[Arg::Ptr(input), Arg::Ptr(output), Arg::U32(n as u32)],
                None,
            )?;
            card.synchronize()?;
            let got = down(output, n as usize * width)?;
            if width == 4 {
                mismatch(name, &got, &want, &mut failures);
            } else {
                let bad = got.iter().zip(&want).filter(|(p, q)| p != q).count();
                println!("  {name}: {bad} of {n} bytes differ");
                if bad != 0 {
                    failures += 1;
                }
            }
        }
    }
    {
        // the dilated Conv through the kernel its variant names (the shapes of the Supertonic graphs: depthwise k 5 and 7, dilations 1, 2, 4,
        // 8, on the depthwise kernel; a grouped one on the general kernel)
        println!("Dilated Conv (the variant's kernel, bit for bit with conv_f32)");
        for (n, c, m, group, kw, dilation, width, stride, bias) in [
            (
                1_u64, 8_u64, 8_u64, 8_u64, 5_u64, 1_u64, 40_u64, 1_u64, true,
            ),
            (1, 8, 8, 8, 5, 2, 40, 1, true),
            (1, 16, 16, 16, 5, 4, 53, 1, false),
            (1, 16, 16, 16, 5, 8, 64, 1, true),
            (2, 6, 6, 6, 7, 2, 33, 1, true),
            (1, 12, 12, 12, 7, 4, 70, 2, true),
            (1, 6, 9, 3, 3, 3, 31, 1, true),
        ] {
            let span = dilation * (kw - 1);
            let pad = span / 2;
            let (ho, wo) = (1_u64, (width + 2 * pad - span - 1) / stride + 1);
            let cg = c / group;
            let x: Vec<f32> = (0..n * c * width).map(|_| value(&mut rng, false)).collect();
            let w: Vec<f32> = (0..m * cg * kw).map(|_| value(&mut rng, false)).collect();
            let b: Vec<f32> = (0..m).map(|_| value(&mut rng, false)).collect();
            let total = n * m * ho * wo;
            let mut want = vec![0u8; total as usize * 4];
            cpu::conv_f32(
                &bytes_of(&x),
                cpu::Dims::of(&[n, c, 1, width]).unwrap(),
                &bytes_of(&w),
                cpu::Dims::of(&[m, cg, 1, kw]).unwrap(),
                bias.then(|| bytes_of(&b)).as_deref(),
                cpu::ConvParams {
                    group,
                    kernel: [1, kw],
                    pads: [0, pad, 0, pad],
                    strides: [1, stride],
                    dilations: [1, dilation],
                },
                &mut want,
                cpu::Dims::of(&[n, m, ho, wo]).unwrap(),
            );
            let (xb, wb, bb) = (up(&bytes_of(&x))?, up(&bytes_of(&w))?, up(&bytes_of(&b))?);
            let out = card.alloc(total as usize * 4)?;
            let variant = g::conv_variant_dilated(
                group,
                [1, kw],
                [0, pad, 0, pad],
                [1, stride],
                [1, dilation],
                c,
                m,
            );
            assert_eq!(
                variant,
                if group == c && group == m {
                    g::ConvVariant::Depthwise
                } else {
                    g::ConvVariant::General
                }
            );
            let words = [
                c,
                1,
                width,
                m,
                cg,
                m / group,
                1,
                kw,
                ho,
                wo,
                0,
                pad,
                1,
                stride,
                u64::from(bias),
                total,
                1,
                dilation,
            ];
            let mut a = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
            a.extend(words.iter().map(|v| Arg::U32(*v as u32)));
            let built = if variant == g::ConvVariant::Depthwise {
                Some(depthwise([1, kw])?)
            } else {
                None
            };
            let (function, threads) = if variant == g::ConvVariant::Depthwise {
                (
                    &built.as_ref().ok_or("a depthwise kernel")?.1,
                    g::conv_depthwise_threads(n * m, ho, wo),
                )
            } else {
                (&conv, total)
            };
            let cfg = g::launch_config(threads)?;
            function.launch(cfg.grid, cfg.block, 0, &a, None)?;
            card.synchronize()?;
            mismatch(
                &format!(
                    "depthwise-style k{kw} dilation {dilation} stride {stride} group {group} width {width}"
                ),
                &down(&out, total as usize * 4)?,
                &want,
                &mut failures,
            );
        }
    }
    {
        // version 7: Expand and Tile and Pad-edge (the gather kernel through their tables), Pad-constant, and the float fill
        println!("Expand, Tile, Pad and the fill (bit for bit with the CPU oracle)");
        let (_mg, gather) = load(g::gather_f32(target, &[]).map_err(e)?)?;
        let (_mp, pad_k) = load(g::pad_f32(target, &[]).map_err(e)?)?;
        let (_mf, fill_k) = load(g::fill_f32(target, &[]).map_err(e)?)?;
        // (input dims, output dims for Expand, repeats for Tile, before and after for Pad)
        for (in_dims, expand_to, repeats, before, after) in [
            (
                vec![1_u64, 4, 6],
                vec![2_u64, 4, 6],
                vec![2_u64, 1, 3],
                vec![0_u64, 1, 2],
                vec![0_u64, 2, 1],
            ),
            (
                vec![3, 1],
                vec![2, 3, 5],
                vec![1, 7],
                vec![2, 0],
                vec![1, 3],
            ),
            (
                vec![2, 3, 4, 5],
                vec![2, 3, 4, 5],
                vec![1, 2, 1, 2],
                vec![1, 1, 2, 0],
                vec![0, 2, 1, 3],
            ),
            (vec![17], vec![4, 17], vec![5], vec![9], vec![0]),
        ] {
            let count = in_dims.iter().product::<u64>();
            let x: Vec<f32> = (0..count)
                .map(|i| {
                    if i % 11 == 0 {
                        f32::NAN
                    } else {
                        value(&mut rng, true)
                    }
                })
                .collect();
            let xd = cpu::Dims::of(&in_dims).unwrap();
            let (xb_, xbytes) = (up(&bytes_of(&x))?, bytes_of(&x));
            let label = format!("{in_dims:?}");
            let mut run_gather = |tables: [Vec<u32>; 4],
                                  out_dims: &[u64],
                                  want: &[u8],
                                  what: &str|
             -> Result<(), Box<dyn std::error::Error>> {
                let total = out_dims.iter().product::<u64>();
                let out = card.alloc(total as usize * 4)?;
                let (d, t) = g::gather_words(out_dims)?;
                let mut args = vec![Arg::Ptr(&xb_), Arg::Ptr(&out)];
                let ups = tables
                    .iter()
                    .map(|table| upu(table))
                    .collect::<Result<Vec<_>, _>>()?;
                args.extend(ups.iter().map(Arg::Ptr));
                args.extend(d.iter().map(|v| Arg::U32(*v)));
                args.push(Arg::U32(t));
                let cfg = g::launch_config(total)?;
                gather.launch(cfg.grid, cfg.block, 0, &args, None)?;
                card.synchronize()?;
                mismatch(
                    &format!("{what} {label}"),
                    &down(&out, total as usize * 4)?,
                    want,
                    &mut failures,
                );
                Ok(())
            };
            // Expand: a rank-matched target (an extent of 1 stretches)
            if expand_to.len() >= in_dims.len() {
                let od = cpu::Dims::of(&expand_to).unwrap();
                let mut want = vec![0u8; expand_to.iter().product::<u64>() as usize * 4];
                if g::broadcast_tables(&in_dims, &expand_to).is_ok() {
                    cpu::expand_f32(&xbytes, xd, &mut want, od);
                    run_gather(
                        g::broadcast_tables(&in_dims, &expand_to)?,
                        &expand_to,
                        &want,
                        "expand",
                    )?;
                }
            }
            // Tile
            let tiled: Vec<u64> = in_dims.iter().zip(&repeats).map(|(d, r)| d * r).collect();
            if repeats.len() == in_dims.len() {
                let od = cpu::Dims::of(&tiled).unwrap();
                let mut want = vec![0u8; tiled.iter().product::<u64>() as usize * 4];
                cpu::tile_f32(&xbytes, xd, &mut want, od);
                run_gather(g::tile_tables(&in_dims, &tiled)?, &tiled, &want, "tile")?;
            }
            // Pad, both modes
            if before.len() == in_dims.len() {
                let padded: Vec<u64> = in_dims
                    .iter()
                    .zip(before.iter().zip(&after))
                    .map(|(d, (b, a))| d + b + a)
                    .collect();
                let od = cpu::Dims::of(&padded).unwrap();
                let total = padded.iter().product::<u64>();
                let mut want = vec![0u8; total as usize * 4];
                cpu::pad_f32(&xbytes, xd, &before, true, 0, &mut want, od);
                run_gather(
                    g::pad_edge_tables(&in_dims, &before, &padded)?,
                    &padded,
                    &want,
                    "pad edge",
                )?;
                for value_bits in [0_u32, 2.5_f32.to_bits(), f32::NEG_INFINITY.to_bits()] {
                    let mut want = vec![0u8; total as usize * 4];
                    let pads: Vec<u64> = before.iter().chain(&after).copied().collect();
                    cpu::pad_f32(&xbytes, xd, &pads, false, value_bits, &mut want, od);
                    let (offsets, masks) = g::pad_constant_tables(&in_dims, &before, &padded)?;
                    let out = card.alloc(total as usize * 4)?;
                    let (d, t) = g::gather_words(&padded)?;
                    let mut args = vec![Arg::Ptr(&xb_), Arg::Ptr(&out)];
                    let mut ups = Vec::new();
                    for table in offsets.iter().chain(&masks) {
                        ups.push(upu(table)?);
                    }
                    args.extend(ups.iter().map(Arg::Ptr));
                    args.extend(d.iter().map(|v| Arg::U32(*v)));
                    args.push(Arg::U32(t));
                    args.push(Arg::U32(value_bits));
                    let cfg = g::launch_config(total)?;
                    pad_k.launch(cfg.grid, cfg.block, 0, &args, None)?;
                    card.synchronize()?;
                    mismatch(
                        &format!("pad constant {value_bits:#x} {label}"),
                        &down(&out, total as usize * 4)?,
                        &want,
                        &mut failures,
                    );
                }
            }
        }
        for (total, value_bits) in [
            (1_u64, 0_u32),
            (300, 1.5_f32.to_bits()),
            (4099, f32::NAN.to_bits()),
        ] {
            let out = card.alloc(total as usize * 4)?;
            let mut want = vec![0u8; total as usize * 4];
            cpu::fill_f32(value_bits, &mut want, total as usize);
            let cfg = g::launch_config(total)?;
            fill_k.launch(
                cfg.grid,
                cfg.block,
                0,
                &[Arg::Ptr(&out), Arg::U32(value_bits), Arg::U32(total as u32)],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("fill {total} {value_bits:#x}"),
                &down(&out, total as usize * 4)?,
                &want,
                &mut failures,
            );
        }
    }
    {
        // the tiled Transpose that swaps the last two axes: every shape class (a tile edge, a prime extent, a batch, a long thin matrix)
        println!("Transpose swap (bit for bit with the CPU oracle)");
        let (_mt, swap_k) = load(g::transpose_swap_f32(target, &[]).map_err(e)?)?;
        for dims in [
            vec![1_u64, 512, 160],
            vec![3, 5, 7],
            vec![2, 33, 65],
            vec![4, 32, 32],
            vec![1, 2, 1000],
            vec![1, 1000, 2],
            vec![2, 3, 128, 40],
            vec![40, 129],
            vec![1, 31, 33],
        ] {
            let rank = dims.len();
            let mut perm: Vec<usize> = (0..rank).collect();
            perm.swap(rank - 2, rank - 1);
            let Some([n, a, b]) = g::swap_last_two(&dims, &perm) else {
                return Err(format!("{dims:?} is not a swap of the last two axes").into());
            };
            let mut out_dims = dims.clone();
            out_dims.swap(rank - 2, rank - 1);
            let total = dims.iter().product::<u64>();
            let x: Vec<f32> = (0..total).map(|_| value(&mut rng, true)).collect();
            let mut want = vec![0u8; total as usize * 4];
            cpu::transpose(
                &bytes_of(&x),
                cpu::Dims::of(&dims).unwrap(),
                &perm,
                4,
                &mut want,
                cpu::Dims::of(&out_dims).unwrap(),
            );
            let (xb, ob) = (up(&bytes_of(&x))?, card.alloc(total as usize * 4)?);
            let cfg = g::launch_config(g::transpose_swap_threads(n, a, b))?;
            swap_k.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&xb),
                    Arg::Ptr(&ob),
                    Arg::U32(a as u32),
                    Arg::U32(b as u32),
                    Arg::U32(b.div_ceil(32) as u32),
                    Arg::U32(a.div_ceil(32) as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("transpose swap {dims:?}"),
                &down(&ob, total as usize * 4)?,
                &want,
                &mut failures,
            );
        }
        assert_eq!(g::swap_last_two(&[2, 3, 4], &[0, 2, 1]), Some([2, 3, 4]));
        assert_eq!(g::swap_last_two(&[2, 3, 4], &[1, 0, 2]), None);
        assert_eq!(g::swap_last_two(&[2, 3, 4], &[2, 1, 0]), None);
    }
    {
        // the periodic binary kernels (no index tables): every operand pattern they take, against the oracle's broadcast
        println!("Periodic Add, Mul, Sub and Div (bit for bit with the CPU oracle)");
        let (_pa, add_p) = load(g::add_periodic_f32(target, &[]).map_err(e)?)?;
        let (_pm, mul_p) = load(g::mul_periodic_f32(target, &[]).map_err(e)?)?;
        let (_ps, sub_p) = load(g::sub_periodic_f32(target, &[]).map_err(e)?)?;
        let (_pd, div_p) = load(g::div_periodic_f32(target, &[]).map_err(e)?)?;
        let cases: [(&[u64], &[u64], &[u64]); 9] = [
            (&[3, 5, 7], &[3, 5, 7], &[3, 5, 7]),
            (&[3, 5, 7], &[7], &[3, 5, 7]),
            (&[3, 5, 7], &[1, 5, 1], &[3, 5, 7]),
            (&[1, 5, 1], &[3, 5, 7], &[3, 5, 7]),
            (&[3, 5, 7], &[3, 1, 1], &[3, 5, 7]),
            (&[1], &[2, 600, 33], &[2, 600, 33]),
            (&[2, 600, 33], &[1], &[2, 600, 33]),
            (&[1, 1, 1], &[1, 144, 160], &[1, 144, 160]),
            (&[1, 1, 160], &[1, 144, 160], &[1, 144, 160]),
        ];
        for (op, name) in [(0_u8, "add"), (1, "mul"), (2, "sub"), (3, "div")] {
            for (ad, bd, od) in cases {
                let (Some(pa), Some(pb)) = (g::periodic_words(ad, od), g::periodic_words(bd, od))
                else {
                    return Err(format!("{ad:?} by {bd:?} is not periodic").into());
                };
                let xa: Vec<f32> = (0..ad.iter().product::<u64>())
                    .map(|_| value(&mut rng, true))
                    .collect();
                let xb: Vec<f32> = (0..bd.iter().product::<u64>())
                    .map(|_| value(&mut rng, true))
                    .collect();
                let total = od.iter().product::<u64>();
                let mut want = vec![0u8; total as usize * 4];
                let (dad, dbd, dod) = (
                    cpu::Dims::of(ad).unwrap(),
                    cpu::Dims::of(bd).unwrap(),
                    cpu::Dims::of(od).unwrap(),
                );
                match op {
                    0 => cpu::add(
                        cpu::AddKind::F32,
                        &bytes_of(&xa),
                        dad,
                        &bytes_of(&xb),
                        dbd,
                        &mut want,
                        dod,
                    ),
                    1 => cpu::mul_f32(&bytes_of(&xa), dad, &bytes_of(&xb), dbd, &mut want, dod),
                    2 => cpu::sub_f32(&bytes_of(&xa), dad, &bytes_of(&xb), dbd, &mut want, dod),
                    _ => cpu::div_f32(&bytes_of(&xa), dad, &bytes_of(&xb), dbd, &mut want, dod),
                }
                let (ab, bb) = (up(&bytes_of(&xa))?, up(&bytes_of(&xb))?);
                let out = card.alloc(total as usize * 4)?;
                let cfg = g::launch_config(total)?;
                let kernel = match op {
                    0 => &add_p,
                    1 => &mul_p,
                    2 => &sub_p,
                    _ => &div_p,
                };
                kernel.launch(
                    cfg.grid,
                    cfg.block,
                    0,
                    &[
                        Arg::Ptr(&ab),
                        Arg::Ptr(&bb),
                        Arg::Ptr(&out),
                        Arg::U32(pa[0]),
                        Arg::U32(pa[1]),
                        Arg::U32(pb[0]),
                        Arg::U32(pb[1]),
                        Arg::U32(total as u32),
                    ],
                    None,
                )?;
                card.synchronize()?;
                mismatch(
                    &format!("periodic {name} {ad:?} by {bd:?}"),
                    &down(&out, total as usize * 4)?,
                    &want,
                    &mut failures,
                );
            }
        }
        // the patterns the kernels do not take
        assert_eq!(g::periodic_words(&[3, 1, 7], &[3, 5, 7]), None);
        assert_eq!(g::periodic_words(&[5, 7], &[3, 5, 7]), Some([1, 35]));
    }
    {
        // version 7: the embedding lookup, rows by int64 indices, negative and out-of-range ones included
        println!("Embedding (bit for bit with the CPU oracle)");
        let (_me, emb_k) = load(g::embedding_f32(target, &[]).map_err(e)?)?;
        for (rows, row, count) in [
            (1_u64, 1_u64, 1_u64),
            (7, 3, 9),
            (100, 64, 33),
            (4000, 256, 129),
        ] {
            let table: Vec<u32> = (0..rows * row)
                .map(|i| match i % 7 {
                    0 => 0x7fc0_0001,
                    1 => 0x8000_0000,
                    2 => f32::MIN_POSITIVE.to_bits() >> 2,
                    _ => ((i as f32) * 0.37 - 5.0).to_bits(),
                })
                .collect();
            let r = rows as i64;
            let awkward = [
                0,
                r - 1,
                -1,
                -r,
                r,
                -r - 1,
                i64::MAX,
                i64::MIN,
                1 << 40,
                -(1 << 40),
            ];
            let ids: Vec<i64> = (0..count as usize)
                .map(|i| {
                    if i % 3 == 0 {
                        awkward[i / 3 % awkward.len()]
                    } else {
                        (i as i64 * 5) % r
                    }
                })
                .collect();
            let table_bytes: Vec<u8> = table.iter().flat_map(|v| v.to_le_bytes()).collect();
            let id_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (tb, ib) = (up(&table_bytes)?, up(&id_bytes)?);
            let total = count * row;
            let out = card.alloc(total as usize * 4)?;
            let mut want = vec![0u8; total as usize * 4];
            cpu::embedding_f32(&table_bytes, rows, row as usize, &id_bytes, &mut want);
            let cfg = g::launch_config(total)?;
            emb_k.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&tb),
                    Arg::Ptr(&ib),
                    Arg::Ptr(&out),
                    Arg::U32(row as u32),
                    Arg::U32(rows as u32),
                    Arg::U32(total as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("embedding {rows}x{row} by {count} ids"),
                &down(&out, total as usize * 4)?,
                &want,
                &mut failures,
            );
        }
    }
    {
        // version 7: the list node, a table copied bit for bit (every bit pattern of the counting list a Cast gives, and awkward ones)
        println!("Constant list (bit for bit with the CPU oracle)");
        let (_mc, list_k) = load(g::constlist_f32(target, &[]).map_err(e)?)?;
        for total in [1_u64, 7, 256, 1000, 1024] {
            let values: Vec<u32> = (0..total)
                .map(|i| match i % 5 {
                    0 => (i as f32).to_bits(),
                    1 => (-(i as f32) * 0.25).to_bits(),
                    2 => f32::MIN_POSITIVE.to_bits() >> 3,
                    3 => 0x7f7f_ffff,
                    _ => 0x8000_0000,
                })
                .collect();
            let table = up(&values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>())?;
            let out = card.alloc(total as usize * 4)?;
            let mut want = vec![0u8; total as usize * 4];
            cpu::constant_list_f32(&values, &mut want);
            let cfg = g::launch_config(total)?;
            list_k.launch(
                cfg.grid,
                cfg.block,
                0,
                &[Arg::Ptr(&out), Arg::Ptr(&table), Arg::U32(total as u32)],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("constant list {total}"),
                &down(&out, total as usize * 4)?,
                &want,
                &mut failures,
            );
        }
    }
    {
        // version 7: the last-axis sum and LayerNormalization, bit for bit with the oracle
        println!("ReduceSum and LayerNormalization (bit for bit with the CPU oracle)");
        let (_ms, sum_k) = load(g::reducesum_f32(target, &[]).map_err(e)?)?;
        let (_ml, norm_k) = load(g::layernorm_f32(target, &[]).map_err(e)?)?;
        let (_mr, norm_rows_k) = load(g::layernorm_rows_f32(target, &[]).map_err(e)?)?;
        for (rows, n) in [
            (1_u64, 1_u64),
            (3, 7),
            (16, 64),
            (37, 512),
            (5, 100),
            (9, 255),
            (4, 1023),
            (2, 4096),
            (3, 8192),
        ] {
            let count = rows * n;
            let x: Vec<f32> = (0..count)
                .map(|i| match i % 29 {
                    0 => 0.0,
                    1 => f32::MIN_POSITIVE,
                    _ => value(&mut rng, false),
                })
                .collect();
            let scale: Vec<f32> = (0..n).map(|_| value(&mut rng, false)).collect();
            let bias: Vec<f32> = (0..n).map(|_| value(&mut rng, false)).collect();
            let (xb_, sb, bb) = (
                up(&bytes_of(&x))?,
                up(&bytes_of(&scale))?,
                up(&bytes_of(&bias))?,
            );
            let xd = cpu::Dims::of(&[rows, n]).unwrap();
            let cfg = g::launch_config(rows)?;
            // the sum
            let out = card.alloc(rows as usize * 4)?;
            let mut want = vec![0u8; rows as usize * 4];
            cpu::reduce_sum_last_f32(&bytes_of(&x), xd, &mut want);
            sum_k.launch(
                cfg.grid,
                cfg.block,
                0,
                &[
                    Arg::Ptr(&xb_),
                    Arg::Ptr(&out),
                    Arg::U32(n as u32),
                    Arg::U32(rows as u32),
                ],
                None,
            )?;
            card.synchronize()?;
            mismatch(
                &format!("reducesum {rows}x{n}"),
                &down(&out, rows as usize * 4)?,
                &want,
                &mut failures,
            );
            // the normalisation, with and without a bias, two epsilons
            for (with_bias, epsilon) in [(true, 1e-5_f32), (false, 1e-6), (true, 0.5)] {
                let out = card.alloc(count as usize * 4)?;
                let mut want = vec![0u8; count as usize * 4];
                let bias_bytes = bytes_of(&bias);
                cpu::layer_norm_f32(
                    &bytes_of(&x),
                    xd,
                    &bytes_of(&scale),
                    with_bias.then_some(bias_bytes.as_slice()),
                    epsilon.to_bits(),
                    &mut want,
                );
                norm_k.launch(
                    cfg.grid,
                    cfg.block,
                    0,
                    &[
                        Arg::Ptr(&xb_),
                        Arg::Ptr(&sb),
                        Arg::Ptr(&bb),
                        Arg::Ptr(&out),
                        Arg::U32(n as u32),
                        Arg::U32(rows as u32),
                        Arg::U32(epsilon.to_bits()),
                        Arg::U32(u32::from(with_bias)),
                    ],
                    None,
                )?;
                card.synchronize()?;
                mismatch(
                    &format!("layernorm {rows}x{n} bias {with_bias} epsilon {epsilon}"),
                    &down(&out, count as usize * 4)?,
                    &want,
                    &mut failures,
                );
                // the block-a-row kernel: the same bits
                let out = card.alloc(count as usize * 4)?;
                norm_rows_k.launch(
                    [rows as u32, 1, 1],
                    [g::GRAPH_KERNEL_BLOCK, 1, 1],
                    g::layernorm_rows_shared_bytes(n) as u32,
                    &[
                        Arg::Ptr(&xb_),
                        Arg::Ptr(&sb),
                        Arg::Ptr(&bb),
                        Arg::Ptr(&out),
                        Arg::U32(n as u32),
                        Arg::U32(rows as u32),
                        Arg::U32(epsilon.to_bits()),
                        Arg::U32(u32::from(with_bias)),
                    ],
                    None,
                )?;
                card.synchronize()?;
                mismatch(
                    &format!("layernorm-rows {rows}x{n} bias {with_bias} epsilon {epsilon}"),
                    &down(&out, count as usize * 4)?,
                    &want,
                    &mut failures,
                );
            }
        }
    }
    if std::env::var("TENTA_ERF_SWEEP").is_ok_and(|v| v == "1") {
        // `tenta-erf` v2 over EVERY binary32 pattern: the kernel against the CPU function bit for bit (NaN payloads included), and the positive patterns below the saturation
        // against the true function (a binary64 series, evaluated here) in ulps of the result
        println!("Erf v2: all 2^32 binary32 patterns (TENTA_ERF_SWEEP=1)");
        let (_me, erf_k) = load(g::erf_f32(target, &[]).map_err(e)?)?;
        let chunk: u64 = 1 << 26;
        let threads = std::thread::available_parallelism().map_or(8, std::num::NonZero::get);
        let (mut differing, mut worst_ulp, mut worst_at, mut sum_ulp, mut counted) =
            (0_u64, 0.0_f64, 0_u32, 0.0_f64, 0_u64);
        let started = std::time::Instant::now();
        let input = card.alloc(chunk as usize * 4)?;
        let out = card.alloc(chunk as usize * 4)?;
        for part in 0..(1_u64 << 32) / chunk {
            let first = part * chunk;
            let x: Vec<u8> = (0..chunk)
                .flat_map(|i| ((first + i) as u32).to_le_bytes())
                .collect();
            input.write(&x)?;
            let cfg = g::launch_config(chunk)?;
            erf_k.launch(
                cfg.grid,
                cfg.block,
                0,
                &[Arg::Ptr(&input), Arg::Ptr(&out), Arg::U32(chunk as u32)],
                None,
            )?;
            card.synchronize()?;
            let got = down(&out, chunk as usize * 4)?;
            let per = (chunk as usize).div_ceil(threads);
            let results: Vec<(u64, f64, u32, f64, u64)> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..threads)
                    .map(|t| {
                        let (x, got) = (&x, &got);
                        scope.spawn(move || {
                            let (mut diff, mut worst, mut at, mut sum, mut n) =
                                (0_u64, 0.0_f64, 0_u32, 0.0_f64, 0_u64);
                            for i in (t * per)..((t + 1) * per).min(chunk as usize) {
                                let bits = u32::from_le_bytes([
                                    x[4 * i],
                                    x[4 * i + 1],
                                    x[4 * i + 2],
                                    x[4 * i + 3],
                                ]);
                                let want = tenta_numerics::tenta_erf_f32(f32::from_bits(bits));
                                let have = u32::from_le_bytes([
                                    got[4 * i],
                                    got[4 * i + 1],
                                    got[4 * i + 2],
                                    got[4 * i + 3],
                                ]);
                                if want.to_bits() != have {
                                    diff += 1;
                                }
                                if bits != 0 && bits < 0x407A_E148 {
                                    let truth = erf_series(f64::from(f32::from_bits(bits)));
                                    let spacing = f64::from(
                                        f32::from_bits((truth as f32).to_bits() + 1) - truth as f32,
                                    )
                                    .abs()
                                    .max(f64::MIN_POSITIVE);
                                    let error = (f64::from(want) - truth).abs() / spacing;
                                    sum += error;
                                    n += 1;
                                    if error > worst {
                                        worst = error;
                                        at = bits;
                                    }
                                }
                            }
                            (diff, worst, at, sum, n)
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().unwrap_or_default())
                    .collect()
            });
            for (diff, worst, at, sum, n) in results {
                differing += diff;
                sum_ulp += sum;
                counted += n;
                if worst > worst_ulp {
                    worst_ulp = worst;
                    worst_at = at;
                }
            }
        }
        println!(
            "  kernel vs CPU function: {differing} of 4294967296 patterns differ; against the true function over {counted} patterns: worst {worst_ulp:.3} ulp at x = {:e} (bits {worst_at:#010x}), mean {:.3} ulp; {:.0} s",
            f32::from_bits(worst_at),
            sum_ulp / counted.max(1) as f64,
            started.elapsed().as_secs_f64()
        );
        if differing != 0 {
            failures += 1;
        }
    }
    // ---- ArgMax and ReduceMax over the last axis: the pick rule of GreedyPickRepr::of_row, bit for bit ----
    println!(
        "ArgMax and ReduceMax (conformance rows, random rows with specials, the recognition head, solo against among others)"
    );
    {
        use tenta_device::plugin::repr::GreedyPickRepr;
        let (_ma, argmax) = load(g::argmax_f32(target, &[]).map_err(e)?)?;
        let (_mr, reducemax) = load(g::reducemax_f32(target, &[]).map_err(e)?)?;
        // both kernels over `x` as `rows` rows of `last`: the indices (int64) and the values
        let pick = |x: &[f32],
                    rows: u64,
                    last: u64|
         -> Result<(Vec<u8>, Vec<u8>), Box<dyn std::error::Error>> {
            let xb = up(&bytes_of(x))?;
            let (ib, vb) = (
                card.alloc(rows as usize * 8)?,
                card.alloc(rows as usize * 4)?,
            );
            for (kernel, out) in [(&argmax, &ib), (&reducemax, &vb)] {
                kernel.launch(
                    [rows as u32, 1, 1],
                    [g::GRAPH_KERNEL_BLOCK, 1, 1],
                    0,
                    &[
                        Arg::Ptr(&xb),
                        Arg::Ptr(out),
                        Arg::U32(last as u32),
                        Arg::U32(rows as u32),
                    ],
                    None,
                )?;
            }
            card.synchronize()?;
            Ok((down(&ib, rows as usize * 8)?, down(&vb, rows as usize * 4)?))
        };
        let oracle = |x: &[f32], rows: u64, last: u64| -> (Vec<u8>, Vec<u8>) {
            let d = cpu::Dims::of(&[rows, last]).unwrap();
            let (mut i, mut v) = (vec![0u8; rows as usize * 8], vec![0u8; rows as usize * 4]);
            cpu::arg_max_last_f32(&bytes_of(x), d, &mut i);
            cpu::reduce_max_last_f32(&bytes_of(x), d, &mut v);
            (i, v)
        };
        // the conformance rows with their hand-derived answers, each alone
        for (n, (row, token, value)) in GreedyPickRepr::conformance_rows().iter().enumerate() {
            let (i, v) = pick(row, 1, row.len() as u64)?;
            mismatch(
                &format!("argmax conformance row {n}"),
                &i,
                &u64::from(*token).to_le_bytes(),
                &mut failures,
            );
            mismatch(
                &format!("reducemax conformance row {n}"),
                &v,
                &value.to_le_bytes(),
                &mut failures,
            );
        }
        // random rows, every width from 1 to 70 and the block edges (255 to 257, 511 to 513), NaN, infinities, signed zeros and ties planted, against the CPU oracle
        for last in (1..=70_u64).chain([100, 255, 256, 257, 511, 512, 513, 1000]) {
            let rows = 7_u64;
            let x: Vec<f32> = (0..rows * last)
                .map(|_| match rng.next() % 9 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => f32::NEG_INFINITY,
                    3 => 0.0,
                    4 => -0.0,
                    5 => (rng.next() % 3) as f32,
                    _ => rng.unit(),
                })
                .collect();
            let (gi, gv) = pick(&x, rows, last)?;
            let (wi, wv) = oracle(&x, rows, last);
            mismatch(
                &format!("argmax random {rows}x{last}"),
                &gi,
                &wi,
                &mut failures,
            );
            mismatch(
                &format!("reducemax random {rows}x{last}"),
                &gv,
                &wv,
                &mut failures,
            );
        }
        // the recognition head: 160 rows of 18385 with a wide range of low values and one peak a row (as the softmax output), a leading NaN, a
        // tie of two peaks, a constant row and a row of nothing but NaN; every row alone against the same row among the others
        let (rows, last) = (160_u64, 18385_u64);
        let mut x: Vec<f32> = (0..rows * last).map(|_| rng.unit() * 0.001).collect();
        for r in 0..rows as usize {
            x[r * last as usize + r * 97] = 0.5 + r as f32 * 1e-3;
        }
        x[1] = f32::NAN;
        x[last as usize + 5] = 0.9;
        x[last as usize + 18000] = 0.9;
        for v in &mut x[2 * last as usize..3 * last as usize] {
            *v = 0.25;
        }
        for v in &mut x[3 * last as usize..4 * last as usize] {
            *v = f32::NAN;
        }
        let (gi, gv) = pick(&x, rows, last)?;
        let (wi, wv) = oracle(&x, rows, last);
        mismatch("argmax recognition head", &gi, &wi, &mut failures);
        mismatch("reducemax recognition head", &gv, &wv, &mut failures);
        for r in [0_usize, 1, 2, 3, 4, 77, 159] {
            let row = &x[r * last as usize..(r + 1) * last as usize];
            let (si, sv) = pick(row, 1, last)?;
            mismatch(
                &format!("argmax row {r} alone"),
                &si,
                &gi[r * 8..r * 8 + 8],
                &mut failures,
            );
            mismatch(
                &format!("reducemax row {r} alone"),
                &sv,
                &gv[r * 4..r * 4 + 4],
                &mut failures,
            );
        }
        // the time of the pick on the card against the host's pick over the 11.7 MB the card would otherwise send back
        let xb = up(&bytes_of(&x))?;
        let (ib, vb) = (
            card.alloc(rows as usize * 8)?,
            card.alloc(rows as usize * 4)?,
        );
        let run_pick = || -> Result<(), Box<dyn std::error::Error>> {
            for (kernel, out) in [(&argmax, &ib), (&reducemax, &vb)] {
                kernel.launch(
                    [rows as u32, 1, 1],
                    [g::GRAPH_KERNEL_BLOCK, 1, 1],
                    0,
                    &[
                        Arg::Ptr(&xb),
                        Arg::Ptr(out),
                        Arg::U32(last as u32),
                        Arg::U32(rows as u32),
                    ],
                    None,
                )?;
            }
            card.synchronize()?;
            Ok(())
        };
        run_pick()?;
        let started = Instant::now();
        for _ in 0..200 {
            run_pick()?;
        }
        let device = started.elapsed().as_secs_f64() * 1e3 / 200.0;
        let started = Instant::now();
        for _ in 0..20 {
            let host = down(&xb, rows as usize * last as usize * 4)?;
            std::hint::black_box(&host);
        }
        let copy = started.elapsed().as_secs_f64() * 1e3 / 20.0;
        let started = Instant::now();
        let mut sink = 0_u32;
        for _ in 0..20 {
            for row in x.chunks_exact(last as usize) {
                sink ^= GreedyPickRepr::of_row(row).token;
            }
        }
        std::hint::black_box(sink);
        let host = started.elapsed().as_secs_f64() * 1e3 / 20.0;
        println!(
            "  pick of {rows} x {last}: both kernels {device:.3} ms on the card; the copy back of the row {copy:.3} ms and the host pick over it {host:.3} ms (GreedyPickRepr::of_row)"
        );
    }
    println!(
        "{}",
        if failures == 0 {
            "ALL KERNELS AGREE WITH THE CPU ORACLE"
        } else {
            "FAILURES"
        }
    );
    if failures != 0 {
        std::process::exit(1);
    }
    Ok(())
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn main() {}

#[cfg(any(target_os = "linux", target_os = "windows"))]
/// `erf(x)` for `0 < x < 6` in binary64: `2/sqrt(pi) exp(-x^2) sum x^(2n+1) 2^n / (1 3 ... (2n+1))`, positive terms, stopped at 2^-60 of the sum (accurate to a few
/// binary64 ulps: far below a binary32 ulp, so a reference for the sweep).
fn erf_series(x: f64) -> f64 {
    let (q, b) = (x * x, 2.0 * x * x);
    let (mut term, mut sum) = (x, x);
    for n in 0..200_u32 {
        term = term * b / f64::from(2 * n + 3);
        sum += term;
        if term <= sum * 8.673_617_379_884_035e-19 {
            break;
        }
    }
    (2.0 / core::f64::consts::PI.sqrt()) * tenta_numerics::tenta_exp(-q) * sum
}
