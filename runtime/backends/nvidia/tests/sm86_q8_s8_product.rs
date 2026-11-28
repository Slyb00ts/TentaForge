// =============================================================================
// File: sm86_q8_s8_product.rs
// Description: The Q8 activation-block products of the encoders (`q8_quantize_f32`, `q8_gemm_s8_tiled` and the
//              small-token `q8_gemm_s8_small`) on a real sm_86 card against the CPU restatement of their definition,
//              bit for bit: the quantiser over every element, sampled outputs of every product, the small and the
//              large kernels byte for byte over the encoder families' shapes and token counts 1 to 64 and around the
//              small kernel's limit, and frozen digests of four products (the sm_86 goldens). Ignored by default
//              (a GPU process on card 0); run by name with `--ignored`.
// Example: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=<uuid> cargo test --release -p tenta-backend-nvidia
//          --test sm86_q8_s8_product -- --ignored --nocapture --test-threads=1
// =============================================================================
#![cfg(target_os = "linux")]

use std::sync::Arc;
use std::time::Instant;

use tenta_backend_nvidia::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
use tenta_backend_nvidia::emitter::kernels::q8_gemm::{
    S8_ENCODER_TILES, S8_SMALL_ROWS, S8_SMALL_TOKENS, encoder_token_tile, q8_gemm_s8_encoder,
    q8_gemm_s8_small, q8_gemm_s8_tiled, q8_quantize_f32, q8_tile_major_repack,
    quantize_launch_config, small_launch_config, tiled_launch_config, tiled_tokens_launch_config,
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

fn floats(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn upload(card: &Arc<Card>, bytes: &[u8]) -> R<DeviceBuffer> {
    let buffer = card.alloc(bytes.len().max(16))?;
    buffer.write(bytes)?;
    Ok(buffer)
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

/// The definition of the activation quantiser: a block of 32 has the scale `d = amax / 127` and the codes
/// `clamp(rint(x / d), -127, 127)` (`d = 0`: zero codes).
fn quantise(x: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut codes = vec![0i8; x.len()];
    let mut scales = vec![0f32; x.len() / 32];
    for (block, values) in x.chunks(32).enumerate() {
        let amax = values.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        scales[block] = d;
        for (i, v) in values.iter().enumerate() {
            let y = if amax == 0.0 { 0.0 } else { v / d };
            codes[block * 32 + i] = (y.round_ties_even() as i32).clamp(-127, 127) as i8;
        }
    }
    (codes, scales)
}

/// The definition of one output: exact integer block dots, `acc = fma(f32(dot), ws * xs, acc)` over the blocks ascending.
fn reference(
    w_codes: &[u8],
    w_scales: &[f32],
    x_codes: &[i8],
    x_scales: &[f32],
    k: usize,
    row: usize,
    token: usize,
) -> f32 {
    let steps = k / 32;
    let mut acc = 0f32;
    for s in 0..steps {
        let dot: i32 = (0..32)
            .map(|i| {
                i32::from(w_codes[row * k + s * 32 + i] as i8)
                    * i32::from(x_codes[token * k + s * 32 + i])
            })
            .sum();
        acc = (dot as f32).mul_add(w_scales[row * steps + s] * x_scales[token * steps + s], acc);
    }
    acc
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, b| {
        (h ^ u64::from(*b)).wrapping_mul(0x0100_0000_01b3)
    })
}

struct Product {
    k: usize,
    n: usize,
    w_codes: Vec<u8>,
    w_scales: Vec<f32>,
    weights: DeviceBuffer,
    scales: DeviceBuffer,
}

impl Product {
    fn new(card: &Arc<Card>, rng: &mut Rng, k: usize, n: usize) -> R<Self> {
        let w_codes: Vec<u8> = (0..n * k).map(|_| (rng.next() >> 40) as u8).collect();
        let w_scales: Vec<f32> = (0..n * k / 32)
            .map(|_| 0.002 + (rng.next() % 1000) as f32 * 1e-5)
            .collect();
        Ok(Self {
            k,
            n,
            weights: upload(card, &q8_tile_major_repack(&w_codes, n, k))?,
            scales: upload(card, &floats(&w_scales))?,
            w_codes,
            w_scales,
        })
    }
}

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    quantize: Function,
    large: Function,
    small: Function,
    encoder: Vec<Function>,
}

fn kernels(card: &Arc<Card>) -> R<Kernels> {
    let target = if card.info().compute_capability.0 == 12 {
        Target::Sm121a
    } else {
        Target::Sm86
    };
    let e = |x: tenta_backend_nvidia::emitter::EmitError| format!("{x:?}");
    let mut keep = Vec::new();
    let quantize = load(card, q8_quantize_f32(target).map_err(e)?, &mut keep)?;
    let large = load(card, q8_gemm_s8_tiled(target).map_err(e)?, &mut keep)?;
    let small = load(card, q8_gemm_s8_small(target).map_err(e)?, &mut keep)?;
    let mut encoder = Vec::new();
    for tokens in S8_ENCODER_TILES {
        encoder.push(load(
            card,
            q8_gemm_s8_encoder(target, tokens).map_err(e)?,
            &mut keep,
        )?);
    }
    Ok(Kernels {
        _modules: keep,
        quantize,
        large,
        small,
        encoder,
    })
}

fn product(
    card: &Arc<Card>,
    function: &Function,
    config: &LaunchConfig,
    p: &Product,
    x: (&DeviceBuffer, &DeviceBuffer),
    m: usize,
) -> R<Vec<u8>> {
    let out = card.alloc(m * p.n * 4)?;
    out.fill(0xa5)?;
    function.launch(
        config.grid,
        config.block,
        config.dynamic_shared_bytes,
        &[
            Arg::Ptr(&p.weights),
            Arg::Ptr(&p.scales),
            Arg::Ptr(x.0),
            Arg::Ptr(x.1),
            Arg::Ptr(&out),
            Arg::U32(p.k as u32),
            Arg::U32(p.n as u32),
            Arg::U32(m as u32),
        ],
        None,
    )?;
    card.synchronize()?;
    let mut bytes = vec![0u8; m * p.n * 4];
    out.read(&mut bytes)?;
    Ok(bytes)
}

/// The launch of the small kernel whatever the rule that chooses it says.
fn small_block(n: usize, m: usize) -> LaunchConfig {
    LaunchConfig {
        grid: [
            (m as u32).div_ceil(S8_SMALL_TOKENS),
            (n as u32).div_ceil(S8_SMALL_ROWS),
            1,
        ],
        block: [S8_SMALL_ROWS * 2, 1, 1],
        dynamic_shared_bytes: 0,
    }
}

/// The architectures the integer products' goldens are held on: sm_86, sm_89 (it runs the sm_86 profile) and the GB10
/// (sm_121a), whose four digests are those of sm_86 (checked on a GB10, 2026-11-04).
fn is_sm86(card: &Card) -> bool {
    matches!(card.info().compute_capability, (8, 6) | (8, 9) | (12, 1))
}

/// **Whether a wall-clock assertion can be decided on this machine**: the kernel choices under test are tuned on sm_86 (sm_89
/// runs the same profile; the GB10 runs the same kernels but its own rule is not tuned yet, so there the figures are printed and
/// not asserted), and launch timing needs a quiet host (a one-minute load below half the cores). `Err` names why not;
/// `TENTA_ASSERT_TIMING=1` asserts regardless, so a run on a machine known to be quiet cannot pass by skipping.
fn timing_is_decidable(capability: (u32, u32)) -> Result<(), String> {
    if std::env::var_os("TENTA_ASSERT_TIMING").is_some() {
        return Ok(());
    }
    if !matches!(capability, (8, 6) | (8, 9)) {
        return Err(format!(
            "the choice is tuned on sm_86, this card is {capability:?}"
        ));
    }
    let load: f64 = std::fs::read_to_string("/proc/loadavg")
        .ok()
        .and_then(|text| text.split_whitespace().next().and_then(|v| v.parse().ok()))
        .unwrap_or(0.0);
    let cores = std::thread::available_parallelism().map_or(1, usize::from) as f64;
    if load > cores / 2.0 {
        return Err(format!(
            "the machine is not quiet (load {load:.1} on {cores} cores)"
        ));
    }
    Ok(())
}

fn activations(rng: &mut Rng, m: usize, k: usize) -> Vec<f32> {
    (0..m * k)
        .map(|i| rng.unit() * if (i / 32) % 7 == 0 { 30.0 } else { 1.0 })
        .collect()
}

#[allow(clippy::chunks_exact_to_as_chunks)] // as_chunks is newer than the workspace's rustc
fn quantised(
    card: &Arc<Card>,
    kernels: &Kernels,
    x: &[f32],
    m: usize,
    k: usize,
) -> R<(DeviceBuffer, DeviceBuffer, Vec<i8>, Vec<f32>)> {
    let input = upload(card, &floats(x))?;
    let codes = card.alloc(m * k)?;
    let scales = card.alloc(m * k / 8)?;
    let config = quantize_launch_config(k as u32, m as u32).ok_or("quantize launch")?;
    kernels.quantize.launch(
        config.grid,
        config.block,
        0,
        &[
            Arg::Ptr(&input),
            Arg::Ptr(&codes),
            Arg::Ptr(&scales),
            Arg::U32(k as u32),
            Arg::U32(m as u32),
        ],
        None,
    )?;
    card.synchronize()?;
    let (want_codes, want_scales) = quantise(x);
    let mut got_codes = vec![0u8; m * k];
    codes.read(&mut got_codes)?;
    let mut got_scales = vec![0u8; m * k / 8];
    scales.read(&mut got_scales)?;
    assert!(
        got_codes
            .iter()
            .zip(&want_codes)
            .all(|(a, b)| *a as i8 == *b),
        "the quantiser's codes differ from its definition at {m}x{k}"
    );
    assert!(
        got_scales
            .chunks_exact(4)
            .zip(&want_scales)
            .all(|(a, b)| u32::from_le_bytes([a[0], a[1], a[2], a[3]]) == b.to_bits()),
        "the quantiser's scales differ from its definition at {m}x{k}"
    );
    Ok((codes, scales, want_codes, want_scales))
}

/// The large and the small kernel answer the definition, and each other, byte for byte, over the product shapes of the
/// encoder families and every token count a call can carry.
#[test]
#[ignore = "opens card 0"]
fn the_integer_products_are_the_definition_bit_for_bit() -> R<()> {
    let card = Driver::load()?.open(0)?;
    if !is_sm86(&card) {
        eprintln!("not an sm_86, sm_89 or sm_121a card: skipped");
        return Ok(());
    }
    let kernels = kernels(&card)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let shapes = [
        (1024usize, 2048usize),
        (1024, 1024),
        (2048, 1024),
        (1024, 3072),
        (3072, 1024),
        (2048, 2048),
        (2048, 8192),
        (8192, 2048),
        (768, 768),
        (768, 1152),
        (1152, 768),
        (768, 2048),
        (2560, 4096),
        (4096, 2560),
        (2560, 9728),
        (9728, 2560),
        (2560, 1024),
        (192, 144),
        (64, 16),
    ];
    let counts: Vec<usize> = (1..=64)
        .chain([
            65, 100, 127, 128, 129, 200, 255, 256, 257, 319, 320, 321, 400,
        ])
        .collect();
    let m_max = 400;
    let (mut launches, mut sampled) = (0usize, 0usize);
    for (k, n) in shapes {
        let p = Product::new(&card, &mut rng, k, n)?;
        let x = activations(&mut rng, m_max, k);
        let (codes, scales, x_codes, x_scales) = quantised(&card, &kernels, &x, m_max, k)?;
        for &m in &counts {
            let large_config = tiled_launch_config(k as u32, n as u32, m as u32).ok_or("large")?;
            let large = product(
                &card,
                &kernels.large,
                &large_config,
                &p,
                (&codes, &scales),
                m,
            )?;
            let small = if m <= 320 {
                let config = small_block(n, m);
                product(&card, &kernels.small, &config, &p, (&codes, &scales), m)?
            } else {
                assert!(
                    small_launch_config(k as u32, n as u32, m as u32).is_none(),
                    "a count past the limit has no small launch"
                );
                large.clone()
            };
            assert_eq!(
                large, small,
                "k {k} n {n} m {m}: the small-token product differs from the large one"
            );
            launches += 1;
            let rows = [0, 1, 7, 8, 15, 16, n / 3, n / 2, n - 1];
            for token in [0, m / 2, m - 1] {
                for &row in rows.iter().filter(|&&row| row < n) {
                    let want =
                        reference(&p.w_codes, &p.w_scales, &x_codes, &x_scales, k, row, token);
                    let at = (token * n + row) * 4;
                    let got = u32::from_le_bytes([
                        large[at],
                        large[at + 1],
                        large[at + 2],
                        large[at + 3],
                    ]);
                    assert_eq!(
                        got,
                        want.to_bits(),
                        "k {k} n {n} m {m}: output ({token}, {row}) differs from the definition"
                    );
                    sampled += 1;
                }
            }
        }
        println!(
            "k {k} n {n}: {} token counts, large = small = definition",
            counts.len()
        );
    }
    println!("{launches} products compared, {sampled} outputs checked against the definition");
    Ok(())
}

/// The frozen digests of four products on an sm_86 card: the definition is integer-exact but for the `fma` order, so a
/// digest moves only if the order does.
#[test]
#[ignore = "opens card 0"]
fn the_sm86_products_keep_their_goldens() -> R<()> {
    let card = Driver::load()?.open(0)?;
    if !is_sm86(&card) {
        eprintln!("not an sm_86, sm_89 or sm_121a card: skipped");
        return Ok(());
    }
    let kernels = kernels(&card)?;
    let golden: [(usize, usize, usize, u64); 4] = [
        (1024, 2048, 77, 0x0294_ea7a_526c_d85e),
        (768, 768, 5, 0xc7a8_213b_0aeb_1d68),
        (2048, 1024, 330, 0xde25_9fd3_59ed_c90a),
        (192, 144, 20, 0xb5f3_d407_f548_2a21),
    ];
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let mut wrong = Vec::new();
    for (k, n, m, want) in golden {
        let p = Product::new(&card, &mut rng, k, n)?;
        let x = activations(&mut rng, m, k);
        let (codes, scales, ..) = quantised(&card, &kernels, &x, m, k)?;
        let (function, config) = match small_launch_config(k as u32, n as u32, m as u32) {
            Some(config) => (&kernels.small, config),
            None => (
                &kernels.large,
                tiled_launch_config(k as u32, n as u32, m as u32).ok_or("large")?,
            ),
        };
        let out = product(&card, function, &config, &p, (&codes, &scales), m)?;
        let digest = fnv(&out);
        println!("({k}, {n}, {m}, {digest:#018x}),");
        if digest != want {
            wrong.push((k, n, m, digest));
        }
    }
    assert!(wrong.is_empty(), "digests that moved: {wrong:x?}");
    Ok(())
}

/// The median time of one launch over five runs of 100 launches.
fn launch_time(
    card: &Arc<Card>,
    function: &Function,
    config: &LaunchConfig,
    p: &Product,
    x: (&DeviceBuffer, &DeviceBuffer),
    m: usize,
) -> R<f64> {
    let out = card.alloc(m * p.n * 4)?;
    let mut runs = Vec::new();
    for _ in 0..5 {
        card.synchronize()?;
        let started = Instant::now();
        for _ in 0..100 {
            function.launch(
                config.grid,
                config.block,
                config.dynamic_shared_bytes,
                &[
                    Arg::Ptr(&p.weights),
                    Arg::Ptr(&p.scales),
                    Arg::Ptr(x.0),
                    Arg::Ptr(x.1),
                    Arg::Ptr(&out),
                    Arg::U32(p.k as u32),
                    Arg::U32(p.n as u32),
                    Arg::U32(m as u32),
                ],
                None,
            )?;
        }
        card.synchronize()?;
        runs.push(started.elapsed().as_secs_f64() / 100.0);
    }
    runs.sort_by(f64::total_cmp);
    Ok(runs[2])
}

/// A product whose last token tile is ragged runs the grid of the full tile, so it must not take longer than the full
/// tile: the rows past the last token do work whose result is never stored, and must not cost anything (from 17 tokens;
/// below a tile there are fewer live rows than the tile has rows to read).
#[test]
#[ignore = "opens card 0"]
fn a_ragged_last_token_tile_costs_no_more_than_a_full_one() -> R<()> {
    let card = Driver::load()?.open(0)?;
    if !is_sm86(&card) {
        eprintln!("not an sm_86, sm_89 or sm_121a card: skipped");
        return Ok(());
    }
    let kernels = kernels(&card)?;
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let (k, n) = (2048usize, 8192usize);
    let p = Product::new(&card, &mut rng, k, n)?;
    let x = activations(&mut rng, 384, k);
    let (codes, scales, ..) = quantised(&card, &kernels, &x, 384, k)?;
    let mut slow = Vec::new();
    // (the small kernel up to its limit, the large one above), ragged m against the full tile it shares a grid with
    for (ragged, full) in [(33usize, 48usize), (49, 64), (17, 32), (321, 384)] {
        let launch = |m: usize| {
            if m <= 320 {
                launch_time(
                    &card,
                    &kernels.small,
                    &small_block(n, m),
                    &p,
                    (&codes, &scales),
                    m,
                )
            } else {
                let config = tiled_launch_config(k as u32, n as u32, m as u32).ok_or("large")?;
                launch_time(&card, &kernels.large, &config, &p, (&codes, &scales), m)
            }
        };
        let (a, b) = (launch(ragged)?, launch(full)?);
        println!("m {ragged}: {:.1} us, m {full}: {:.1} us", a * 1e6, b * 1e6);
        if a > b * 1.1 + 4e-6 {
            slow.push((ragged, a * 1e6, full, b * 1e6));
        }
    }
    if let Err(why) = timing_is_decidable(card.info().compute_capability) {
        eprintln!("timing not asserted, {why}: {slow:?}");
        return Ok(());
    }
    assert!(
        slow.is_empty(),
        "ragged tiles slower than full ones: {slow:?}"
    );
    Ok(())
}

/// The block the encoders choose for a product (the small one by `small_launch_config`, else the large) must not be much
/// slower than the other one over the encoder families' shapes and token counts: a product that outgrows the small block
/// is moved to the large tile before the small block's time passes it.
#[test]
#[ignore = "opens card 0"]
fn the_chosen_block_is_not_slower_than_the_other() -> R<()> {
    let card = Driver::load()?.open(0)?;
    if !is_sm86(&card) {
        eprintln!("not an sm_86, sm_89 or sm_121a card: skipped");
        return Ok(());
    }
    let kernels = kernels(&card)?;
    let mut rng = Rng(0x0fed_cba9_8765_4321);
    let mut slow = Vec::new();
    for (k, n) in [
        (2560usize, 9728usize),
        (9728, 2560),
        (2560, 4096),
        (2048, 8192),
        (2048, 2048),
        (1024, 3072),
        (2048, 1024),
        (768, 768),
        (4096, 2560),
        (2048, 6144),
    ] {
        let p = Product::new(&card, &mut rng, k, n)?;
        let x = activations(&mut rng, 320, k);
        let (codes, scales, ..) = quantised(&card, &kernels, &x, 320, k)?;
        for m in [16usize, 32, 48, 64, 96, 128, 192, 256, 320] {
            let chosen_is_small = small_launch_config(k as u32, n as u32, m as u32).is_some();
            let large_config = tiled_launch_config(k as u32, n as u32, m as u32).ok_or("large")?;
            let small_config = small_block(n, m);
            let time = |small_kernel: bool| {
                if small_kernel {
                    launch_time(
                        &card,
                        &kernels.small,
                        &small_config,
                        &p,
                        (&codes, &scales),
                        m,
                    )
                } else {
                    launch_time(
                        &card,
                        &kernels.large,
                        &large_config,
                        &p,
                        (&codes, &scales),
                        m,
                    )
                }
            };
            let (mut chosen, mut other) = (time(chosen_is_small)?, time(!chosen_is_small)?);
            // a transient shows as one slow figure: a suspected miss is timed again, the fastest of the runs counts
            for _ in 0..4 {
                if chosen > other * 1.25 + 4e-6 {
                    chosen = chosen.min(time(chosen_is_small)?);
                    other = other.min(time(!chosen_is_small)?);
                }
            }
            if chosen > other * 1.25 + 4e-6 {
                slow.push((k, n, m, chosen * 1e6, other * 1e6));
            }
        }
    }
    if let Err(why) = timing_is_decidable(card.info().compute_capability) {
        eprintln!("timing not asserted, {why}: {slow:?}");
        return Ok(());
    }
    assert!(slow.is_empty(), "(k, n, m, chosen us, other us): {slow:?}");
    Ok(())
}

/// Every encoder token tile, over its two-stage ring, answers the three-stage 64-token kernel byte for byte, over shapes
/// whose row blocks end ragged and token counts around every tile boundary of the tiles.
#[test]
#[ignore = "opens card 0"]
fn the_encoder_token_tiles_answer_the_large_tile_byte_for_byte() -> R<()> {
    let card = Driver::load()?.open(0)?;
    if !is_sm86(&card) {
        eprintln!("not an sm_86, sm_89 or sm_121a card: skipped");
        return Ok(());
    }
    let kernels = kernels(&card)?;
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    let counts = [
        1usize, 7, 8, 9, 33, 39, 40, 41, 47, 48, 49, 55, 56, 57, 63, 64, 65, 79, 80, 81, 112, 113,
        120, 121, 128, 129, 191, 192, 193, 320, 321, 559, 560, 561, 600, 640, 641, 700, 704, 705,
        719, 720, 721, 768, 769, 1000,
    ];
    let m_max = 1000;
    for (k, n) in [
        (2048usize, 2048usize),
        (1024, 3072),
        (2560, 9728),
        (768, 1152),
        (192, 144),
        (64, 16),
    ] {
        let p = Product::new(&card, &mut rng, k, n)?;
        let x = activations(&mut rng, m_max, k);
        let (codes, scales, ..) = quantised(&card, &kernels, &x, m_max, k)?;
        for &m in &counts {
            let large_config = tiled_launch_config(k as u32, n as u32, m as u32).ok_or("large")?;
            let large = product(
                &card,
                &kernels.large,
                &large_config,
                &p,
                (&codes, &scales),
                m,
            )?;
            for (tokens, function) in S8_ENCODER_TILES.iter().zip(&kernels.encoder) {
                let config = tiled_tokens_launch_config(k as u32, n as u32, m as u32, *tokens)
                    .ok_or("encoder tile")?;
                let tile = product(&card, function, &config, &p, (&codes, &scales), m)?;
                assert_eq!(
                    large, tile,
                    "k {k} n {n} m {m}: the {tokens}-token tile differs from the 64-token kernel"
                );
            }
        }
    }
    Ok(())
}

/// The encoder's large-block product is never slower than the three-stage 64-token kernel it replaced and stays near
/// the best of its four tiles, over shapes the choice was not fitted on, and wins overall: a grid that crosses a
/// multiple of the card's multiprocessors in blocks (2,048 rows at 641 tokens: 160 blocks of 64 tokens, then 176)
/// must not pay a whole extra round for it.
#[test]
#[ignore = "opens card 0"]
fn the_chosen_token_tile_is_not_slower_than_the_other_tiles() -> R<()> {
    let card = Driver::load()?.open(0)?;
    if !is_sm86(&card) {
        eprintln!("not an sm_86, sm_89 or sm_121a card: skipped");
        return Ok(());
    }
    let multiprocessors = card.info().multiprocessors;
    let kernels = kernels(&card)?;
    let mut rng = Rng(0x0bad_cafe_1357_9bdf);
    let mut slow = Vec::new();
    let (mut chosen_total, mut old_total) = (0.0, 0.0);
    for (k, n) in [
        (2048usize, 2048usize),
        (8192, 2048),
        (1024, 1024),
        (1024, 4096),
        (1536, 3584),
        (3584, 1536),
        (4096, 2560),
        (2560, 4096),
        (2560, 9728),
        (768, 2304),
    ] {
        let p = Product::new(&card, &mut rng, k, n)?;
        let x = activations(&mut rng, 800, k);
        let (codes, scales, ..) = quantised(&card, &kernels, &x, 800, k)?;
        for m in [
            320usize, 384, 448, 512, 576, 600, 640, 641, 660, 704, 705, 720, 768, 769, 800,
        ] {
            let time_tile = |tokens: u32| -> R<f64> {
                let config = tiled_tokens_launch_config(k as u32, n as u32, m as u32, tokens)
                    .ok_or("launch")?;
                let at = S8_ENCODER_TILES
                    .iter()
                    .position(|t| *t == tokens)
                    .ok_or("tile")?;
                launch_time(
                    &card,
                    &kernels.encoder[at],
                    &config,
                    &p,
                    (&codes, &scales),
                    m,
                )
            };
            let old_config = tiled_launch_config(k as u32, n as u32, m as u32).ok_or("old")?;
            let time_old =
                || launch_time(&card, &kernels.large, &old_config, &p, (&codes, &scales), m);
            let tile = encoder_token_tile(n as u32, m as u32, multiprocessors);
            let (mut chosen, mut old) = (time_tile(tile)?, time_old()?);
            let mut best = chosen;
            for tokens in S8_ENCODER_TILES {
                best = best.min(time_tile(tokens)?);
            }
            // a transient on a shared card shows as one slow figure: a suspected miss is timed again, the fastest of
            // the runs counts
            for _ in 0..3 {
                if chosen > old * 1.05 + 3e-6 || chosen > best * 1.2 + 3e-6 {
                    old = old.min(time_old()?);
                    chosen = chosen.min(time_tile(tile)?);
                    best = best.min(chosen);
                }
            }
            chosen_total += chosen;
            old_total += old;
            if chosen > old * 1.05 + 3e-6 || chosen > best * 1.2 + 3e-6 {
                slow.push((k, n, m, tile, chosen * 1e6, old * 1e6, best * 1e6));
            }
        }
    }
    eprintln!(
        "sum of chosen {:.0} us, of the three-stage 64-token kernel {:.0} us",
        chosen_total * 1e6,
        old_total * 1e6
    );
    if let Err(why) = timing_is_decidable(card.info().compute_capability) {
        eprintln!("timing not asserted, {why}: {slow:?}");
        return Ok(());
    }
    assert!(
        slow.is_empty(),
        "(k, n, m, tile, chosen us, old us, best us): {slow:?}"
    );
    assert!(
        chosen_total < old_total * 0.97,
        "the choice must gain at least 3 % overall"
    );
    Ok(())
}
