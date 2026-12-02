// =============================================================================
// File: sm86_graph_conv_mma.rs
// Description: The matrix-unit Conv (`graph_conv_mma_f16x3`) on a real sm_86 card: every output of the served vision models'
//              shapes within a small multiple of the exact `f32` kernel's own error against the binary64 sum of the original
//              operands, each image of a batch bit-equal to the same image run alone, and the frozen digests of its outputs
//              (the sm_86 goldens), on every tile of a block: a tile moves no bit. Ignored by default (a GPU process on card 0); run by
//              name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test sm86_graph_conv_mma -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::graph_conv_mma::{
    CONV_MMA_BLOCK, CONV_MMA_TILES, ConvMmaOperands, ConvMmaTile, conv_mma, conv_mma_threads,
};
use tenta_backend_nvidia::emitter::kernels::graph_program::{conv_f32, launch_config};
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

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The outputs past the last one a run keeps as a guard band.
const GUARD: u64 = 4096;

fn upload(card: &Arc<Card>, bytes: &[u8]) -> R<DeviceBuffer> {
    let buffer = card.alloc(bytes.len().max(16))?;
    buffer.write(bytes)?;
    Ok(buffer)
}

/// One Conv of the served models: `(name, n, c, h, w, m, kernel, pads, strides, dilations, bias)`.
type Shape = (
    &'static str,
    u64,
    u64,
    u64,
    u64,
    u64,
    [u64; 2],
    [u64; 4],
    [u64; 2],
    [u64; 2],
    bool,
);

const SHAPES: [Shape; 8] = [
    (
        "3x3 96-96 52x52",
        3,
        96,
        52,
        52,
        96,
        [3, 3],
        [1; 4],
        [1, 1],
        [1, 1],
        true,
    ),
    (
        "3x3 s2 48-96 70x70",
        2,
        48,
        70,
        70,
        96,
        [3, 3],
        [1; 4],
        [2, 2],
        [1, 1],
        true,
    ),
    (
        "1x1 192-96 26x26",
        2,
        192,
        26,
        26,
        96,
        [1, 1],
        [0; 4],
        [1, 1],
        [1, 1],
        true,
    ),
    (
        "1x1 384-192 13x13 no bias",
        2,
        384,
        13,
        13,
        192,
        [1, 1],
        [0; 4],
        [1, 1],
        [1, 1],
        false,
    ),
    (
        "3x3 12-48 stem 64x64",
        2,
        12,
        64,
        64,
        48,
        [3, 3],
        [1; 4],
        [1, 1],
        [1, 1],
        true,
    ),
    (
        "3x3 3-16 s2 odd 97x61",
        3,
        3,
        97,
        61,
        16,
        [3, 3],
        [1; 4],
        [2, 2],
        [1, 1],
        true,
    ),
    (
        "3x3 dilated 24-40",
        2,
        24,
        33,
        35,
        40,
        [3, 3],
        [2; 4],
        [1, 1],
        [2, 2],
        true,
    ),
    (
        "5x5 17-33",
        2,
        17,
        20,
        23,
        33,
        [5, 5],
        [2; 4],
        [1, 1],
        [1, 1],
        true,
    ),
];

/// The frozen digests of the outputs of [`SHAPES`], in order, **by compute capability**: the matrix unit's summation inside one
/// instruction is architecture-defined (two truncating groups of 8 on sm_86, one of 16 on sm_121a), so each architecture has its own
/// table. `None` is an architecture with no table yet: the test still holds it to the definition and to the batch, prints the digests,
/// and asserts nothing about them (it never compares them with another architecture's table). The RTX 4090 (8, 9) session fills in its
/// own row from the printed list.
fn golden(capability: (u32, u32)) -> Option<[u64; 8]> {
    match capability {
        (8, 6) => Some([
            0xa029_804e_74e4_a0a4,
            0x49ba_1bd9_b72b_adfe,
            0xd70e_d64f_36b1_1299,
            0xc994_2e97_9d38_ec38,
            0x6a4a_01ff_f365_dfa0,
            0xc89a_49e0_880f_2b9b,
            0x53e5_997c_e499_7b75,
            0xc95c_6562_e2f4_134f,
        ]),
        (12, 1) => Some([
            0xea3f_1357_ec13_a845,
            0x4778_0593_c8ef_9aa1,
            0xd0cb_8a99_6ce0_5027,
            0x2c60_4824_89bb_88a3,
            0x2577_ed42_ce12_4c91,
            0x0b9f_41c1_06d9_ecd9,
            0xb765_48fa_d0f6_5135,
            0x128d_72e3_b95d_804f,
        ]),
        _ => None,
    }
}

/// The target a card of this capability is built for (as the backend picks it).
/// The card's target by its compute capability, as a load takes it (`Target::of_capability`).
fn target_of(capability: (u32, u32)) -> Target {
    Target::of_capability(capability).expect("a card of a profile the backend has kernels for")
}

#[allow(clippy::too_many_lines, clippy::cast_possible_truncation)]
fn run_shapes(card: &Arc<Card>, tile: ConvMmaTile) -> R<Vec<u64>> {
    let kernel = conv_mma(
        target_of(card.info().compute_capability),
        ConvMmaOperands::HalfPair,
        tile,
        None,
        &[],
    )
    .map_err(|e| format!("{e:?}"))?;
    let module: Arc<LoadedModule> = card.load_ptx(kernel.image.text())?;
    let function: Function = module.function(&kernel.descriptor.name)?;
    let exact = conv_f32(target_of(card.info().compute_capability), None, &[])
        .map_err(|e| format!("{e:?}"))?;
    let exact_module: Arc<LoadedModule> = card.load_ptx(exact.image.text())?;
    let exact_function: Function = exact_module.function(&exact.descriptor.name)?;
    let mut digests = Vec::new();
    for (name, n, c, h, w, m, k, pads, strides, dil, bias) in SHAPES {
        let ho = (h + pads[0] + pads[2] - dil[0] * (k[0] - 1) - 1) / strides[0] + 1;
        let wo = (w + pads[1] + pads[3] - dil[1] * (k[1] - 1) - 1) / strides[1] + 1;
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15 ^ (c * 131 + m));
        let x: Vec<f32> = (0..n * c * h * w).map(|_| rng.unit() * 3.0).collect();
        let wt: Vec<f32> = (0..m * c * k[0] * k[1]).map(|_| rng.unit() * 0.2).collect();
        let b: Vec<f32> = (0..m).map(|_| rng.unit()).collect();
        let words_for = |total: u64| {
            [
                c,
                h,
                w,
                m,
                c,
                m,
                k[0],
                k[1],
                ho,
                wo,
                pads[0],
                pads[1],
                strides[0],
                strides[1],
                u64::from(bias),
                total,
                dil[0],
                dil[1],
            ]
        };
        let run = |exact_kernel: bool, n_run: u64, x_run: &[f32]| -> R<Vec<u8>> {
            let total = n_run * m * ho * wo;
            let (xb, wb, bb) = (
                upload(card, &floats(x_run))?,
                upload(card, &floats(&wt))?,
                upload(card, &floats(&b))?,
            );
            // every output starts as a marker, and a guard band past the outputs must keep it: an output a tile leaves unwritten
            // moves the digest, and a store past the last output is caught
            let out = upload(card, &vec![0xff_u8; (total + GUARD) as usize * 4])?;
            let mut a = vec![Arg::Ptr(&xb), Arg::Ptr(&wb), Arg::Ptr(&bb), Arg::Ptr(&out)];
            a.extend(words_for(total).iter().map(|v| Arg::U32(*v as u32)));
            if exact_kernel {
                let cfg = launch_config(total)?;
                exact_function.launch(cfg.grid, cfg.block, 0, &a, None)?;
            } else {
                let threads = conv_mma_threads(total, m, tile);
                let cfg = LaunchConfig {
                    grid: [(threads / u64::from(CONV_MMA_BLOCK)) as u32, 1, 1],
                    block: [CONV_MMA_BLOCK, 1, 1],
                    dynamic_shared_bytes: 0,
                };
                function.launch(cfg.grid, cfg.block, 0, &a, None)?;
            }
            card.synchronize()?;
            let mut got = vec![0u8; (total + GUARD) as usize * 4];
            out.read(&mut got)?;
            if got[total as usize * 4..].iter().any(|byte| *byte != 0xff) {
                return Err(format!("{name}: a store past the last output").into());
            }
            got.truncate(total as usize * 4);
            Ok(got)
        };
        let value = |bytes: &[u8], at: usize| -> f64 {
            f64::from(f32::from_le_bytes(
                bytes[at * 4..at * 4 + 4].try_into().unwrap(),
            ))
        };
        let got = run(false, n, &x)?;
        let exact_f32 = run(true, n, &x)?;
        // the binary64 sum of the original operands, and the error of each kernel against it
        let (cg, hh, ww) = (c as usize, h as usize, w as usize);
        let mut errors = Vec::new();
        let (mut worst_mma, mut worst_f32) = (0f64, 0f64);
        for ni in 0..n as usize {
            for mi in 0..m as usize {
                for oy in 0..ho as usize {
                    for ox in 0..wo as usize {
                        let mut sum = if bias { f64::from(b[mi]) } else { 0.0 };
                        for ci in 0..cg {
                            for i in 0..k[0] as usize {
                                for j in 0..k[1] as usize {
                                    let iy = (oy * strides[0] as usize + i * dil[0] as usize)
                                        as i64
                                        - pads[0] as i64;
                                    let ix = (ox * strides[1] as usize + j * dil[1] as usize)
                                        as i64
                                        - pads[1] as i64;
                                    if iy < 0 || ix < 0 || iy >= hh as i64 || ix >= ww as i64 {
                                        continue;
                                    }
                                    sum += f64::from(
                                        x[((ni * cg + ci) * hh + iy as usize) * ww + ix as usize],
                                    ) * f64::from(
                                        wt[((mi * cg + ci) * k[0] as usize + i) * k[1] as usize
                                            + j],
                                    );
                                }
                            }
                        }
                        let at = ((ni * m as usize + mi) * ho as usize + oy) * wo as usize + ox;
                        let (e_mma, e_f32) = (
                            (value(&got, at) - sum).abs(),
                            (value(&exact_f32, at) - sum).abs(),
                        );
                        worst_mma = worst_mma.max(e_mma);
                        worst_f32 = worst_f32.max(e_f32);
                        errors.push((at, e_mma, sum.abs()));
                    }
                }
            }
        }
        // the tensor unit adds with truncation inside a 16-step: within a small multiple of the exact kernel's worst error
        for (at, error, magnitude) in &errors {
            assert!(
                *error <= 16.0 * worst_f32 + f64::from(f32::EPSILON) * magnitude,
                "{name} output {at}: error {error:e} against the exact kernel's worst {worst_f32:e}"
            );
        }
        // each image of the batch is bit-equal to the same image alone
        let per_image_in = (c * h * w) as usize;
        let per_image_out = (m * ho * wo) as usize * 4;
        for image in 0..n as usize {
            let alone = run(
                false,
                1,
                &x[image * per_image_in..(image + 1) * per_image_in],
            )?;
            assert!(
                alone[..] == got[image * per_image_out..(image + 1) * per_image_out],
                "{name} on {tile:?}: image {image} of {n} differs from the image alone"
            );
        }
        digests.push(fnv(&got));
        println!(
            "{name} on {tile:?}: worst error mma {worst_mma:.3e}, exact kernel {worst_f32:.3e}, digest {:#018x}",
            fnv(&got)
        );
    }
    Ok(digests)
}

/// **The sm_86 goldens and the definition of the matrix-unit Conv, on every tile**: the digests move only if the unit's summation
/// order does; the outputs are held to the exact sum of the rounded operands and the batch to the image alone. Every tile answers the
/// wide tile's digests: a tile decides which outputs a block computes, never an output's sum.
///
/// **Mutation caught.** A tile whose warps read another warp's filters or pixels, sum its fragments in another order, drop a
/// filter past its tile's edge or store a padding row: its digests differ from the wide tile's.
#[test]
#[ignore = "opens card 0; the digests are those of the card's own architecture"]
fn the_matrix_unit_conv_keeps_its_definition_and_its_goldens() {
    let card = Driver::load().unwrap().open(0).unwrap();
    let capability = card.info().compute_capability;
    let wide = run_shapes(&card, ConvMmaTile::Wide).unwrap();
    println!("compute capability {capability:?}\n{wide:#x?}");
    for tile in CONV_MMA_TILES {
        let digests = run_shapes(&card, tile).unwrap();
        assert_eq!(
            digests, wide,
            "{tile:?} answers other bits than the wide tile"
        );
    }
    match golden(capability) {
        Some(frozen) => assert_eq!(wide, frozen, "the digests moved"),
        None => eprintln!(
            "compute capability {capability:?} has no golden table yet: the definition and the batch held, the digests above are not asserted"
        ),
    }
}
