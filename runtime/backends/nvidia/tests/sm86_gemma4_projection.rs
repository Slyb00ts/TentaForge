// =============================================================================
// File: sm86_gemma4_projection.rs
// Description: Gemma 4's F16 per-layer projection on a card answers the CPU Gemma 4 oracle's exact product bit for bit,
//              at every token count of the matrix-vector product, and the tiled prompt product answers the
//              matrix-vector product's bits at every token count, alone and in pieces of eight; a pass that projects
//              every token's rows before the cut and only each seat's last token's past it answers the whole
//              product's bits where it writes, and writes nowhere else.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test sm86_gemma4_projection -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use std::sync::Arc;

use tenta_backend_cpu::gemma4_oracle;
use tenta_backend_nvidia::driver::{
    Arg, Card, DeviceBuffer, DeviceView, Driver, Function, LoadedModule,
};
use tenta_backend_nvidia::emitter::PtxKernel;
use tenta_backend_nvidia::emitter::kernels::gemma4_projection::{
    GEMV_LANES, GEMV_MOST_ROWS, PROJECTION_MOST_TOKENS, ProjectionShape, TILED_FROM_TOKENS,
    gemma4_f16_gemm_tiled, gemma4_f16_gemv, gemv_build, gemv_launch_config, tiled_launch_config,
};
use tenta_backend_nvidia::kernel::{LaunchConfig, Target};

struct Draw(u32);

impl Draw {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    /// A value of either sign between 2^-6 and 4.
    fn value(&mut self) -> f32 {
        let bits = self.next();
        let magnitude =
            (1.0 + (bits & 0xffff) as f32 / 65_536.0) * 2f32.powi((bits >> 16) as i32 % 8 - 6);
        if bits >> 31 == 1 {
            -magnitude
        } else {
            magnitude
        }
    }

    /// A finite half of either sign between 2^-10 and 2 (the projection's weights are small).
    fn half(&mut self) -> u16 {
        let bits = self.next();
        let exponent = 5 + (bits >> 10) % 11;
        ((bits >> 31) as u16) << 15 | (exponent as u16) << 10 | (bits & 0x3ff) as u16
    }
}

/// The same bits, or a NaN on both sides: a NaN's payload is the device's.
fn same(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

/// **The projection is the oracle's exact product** (ignored: a card): E2B's 8,960 rows of 1,536, 3,000 rows of 2,560
/// (not a multiple of the block's rows), 515 rows of 1,600 (columns not whole blocks of 256, the CPU's other form) and
/// 300 rows of 64 (one turn); every token count, lanes and rows a thread at full and short `m`, a token holding a NaN
/// and one an infinity, and a row of zeros among the weights.
#[test]
#[ignore = "a card"]
fn the_projection_answers_the_oracle_bit_for_bit() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let mut draw = Draw(0x1357_9bdf);
    let upload = |data: &[u8]| {
        let buffer = card.alloc(data.len().max(4)).expect("alloc");
        buffer.write(data).expect("write");
        buffer
    };
    for (n, columns) in [
        (8_960_usize, 1536_usize),
        (3_000, 2560),
        (515, 1600),
        (300, 64),
    ] {
        let mut plane: Vec<u8> = (0..n * columns)
            .flat_map(|_| draw.half().to_le_bytes())
            .collect();
        plane[5 * columns * 2..6 * columns * 2].fill(0);
        let wb = upload(&plane);
        for (tokens, lanes, rows) in (1..=PROJECTION_MOST_TOKENS)
            .flat_map(|t| GEMV_LANES.map(move |l| (t, l)))
            .flat_map(|(t, l)| (1..=GEMV_MOST_ROWS).map(move |r| (t, l, r)))
        {
            let ptx = gemma4_f16_gemv(target, tokens, lanes, rows).expect("projection");
            let module = card.load_ptx(ptx.image.text()).expect("module");
            let function = module.function(&ptx.descriptor.name).expect("function");
            for m in std::collections::BTreeSet::from([tokens, tokens.div_ceil(2)]) {
                let m = m as usize;
                let mut inputs: Vec<f32> = (0..m * columns).map(|_| draw.value()).collect();
                if m >= 2 {
                    inputs[columns + 17] = f32::NAN;
                }
                if m >= 3 {
                    inputs[3 * columns - 3] = f32::INFINITY;
                }
                let xb = upload(
                    &inputs
                        .iter()
                        .flat_map(|v| v.to_le_bytes())
                        .collect::<Vec<u8>>(),
                );
                let out = upload(&vec![0xff_u8; tokens as usize * n * 4]);
                let config = gemv_launch_config(
                    ProjectionShape::packed(columns as u32, n as u32, m as u32),
                    tokens,
                    lanes,
                    rows,
                )
                .expect("launch");
                function
                    .launch(
                        config.grid,
                        config.block,
                        config.dynamic_shared_bytes,
                        &[
                            Arg::Ptr(&wb),
                            Arg::Ptr(&xb),
                            Arg::Ptr(&out),
                            Arg::U32(columns as u32),
                            Arg::U32(n as u32),
                            Arg::U32(m as u32),
                            Arg::U32(columns as u32),
                            Arg::U32(n as u32),
                        ],
                        None,
                    )
                    .expect("launch");
                card.synchronize().expect("sync");
                let mut got = vec![0_u8; tokens as usize * n * 4];
                out.read(&mut got).expect("read");
                let got: Vec<u32> = got
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|w| u32::from_le_bytes(*w))
                    .collect();
                let want =
                    gemma4_oracle::f16_product(&plane, n, columns, &inputs, m).expect("oracle");
                let differing: Vec<usize> = (0..m * n)
                    .filter(|&i| !same(f32::from_bits(got[i]), want[i]))
                    .collect();
                assert!(
                    differing.is_empty(),
                    "{n}x{columns} t{tokens} l{lanes} r{rows} m{m}: {} outputs differ, the first {} ({} against {})",
                    differing.len(),
                    differing[0],
                    f32::from_bits(got[differing[0]]),
                    want[differing[0]]
                );
                assert!(
                    got[m * n..].iter().all(|&w| w == u32::MAX),
                    "{n}x{columns} t{tokens} m{m}: a token past m was written"
                );
            }
        }
        println!("{n} rows of {columns}: every token count answers the oracle");
    }
}

/// The outputs of one launch of `function` over `m` tokens of `x`, `m * n` words.
fn product_of(
    card: &Arc<Card>,
    function: &Function,
    config: LaunchConfig,
    weights: &DeviceBuffer,
    x: &[f32],
    shape: (usize, usize, usize),
) -> Vec<u32> {
    let (n, columns, m) = shape;
    let xb = card.alloc(x.len() * 4).expect("alloc");
    xb.write(&x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
        .expect("write");
    // one row of sentinels past the outputs shows a token past `m` stays unwritten
    let out = card.alloc((m + 1) * n * 4).expect("alloc");
    out.write(&vec![0xff_u8; (m + 1) * n * 4]).expect("write");
    function
        .launch(
            config.grid,
            config.block,
            config.dynamic_shared_bytes,
            &[
                Arg::Ptr(weights),
                Arg::Ptr(&xb),
                Arg::Ptr(&out),
                Arg::U32(columns as u32),
                Arg::U32(n as u32),
                Arg::U32(m as u32),
                Arg::U32(columns as u32),
                Arg::U32(n as u32),
            ],
            None,
        )
        .expect("launch");
    card.synchronize().expect("sync");
    let mut got = vec![0_u8; (m + 1) * n * 4];
    out.read(&mut got).expect("read");
    let words: Vec<u32> = got
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect();
    assert!(
        words[m * n..].iter().all(|&w| w == u32::MAX),
        "{n}x{columns} m{m}: a token past m was written"
    );
    words[..m * n].to_vec()
}

/// The first output where two products differ, if any (a NaN on both sides is the same).
fn first_difference(got: &[u32], want: &[u32]) -> Option<(usize, usize)> {
    let differing = got
        .iter()
        .zip(want)
        .filter(|(g, w)| !same(f32::from_bits(**g), f32::from_bits(**w)))
        .count();
    got.iter()
        .zip(want)
        .position(|(g, w)| !same(f32::from_bits(*g), f32::from_bits(*w)))
        .map(|first| (first, differing))
}

/// **The tiled prompt product answers the matrix-vector product's bits** (ignored: a card): E2B's 8,960 rows of 1,536,
/// 515 rows of 1,600 (rows past a block's 64, columns not whole blocks of 256) and 300 rows of 64 (one turn), at 1, 7,
/// 8, 9, 16, 17, 31, 32, 33, 255 and 256 tokens (and 100 on the small shapes). Each tiled product equals the engine's
/// matrix-vector builds run over the same tokens in pieces of eight (the road it replaces), the one-token build run on
/// every token alone, and the CPU oracle; the tokens hold a NaN and an infinity, the weights a row of zeros.
#[test]
#[ignore = "a card"]
fn the_tiled_projection_answers_the_matrix_vector_bits() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let load = |ptx: PtxKernel| {
        let module = card.load_ptx(ptx.image.text()).expect("module");
        (
            module.function(&ptx.descriptor.name).expect("function"),
            module,
        )
    };
    let (tiled, _tiled_module) = load(gemma4_f16_gemm_tiled(target).expect("tiled"));
    let gemv: Vec<_> = (1..=PROJECTION_MOST_TOKENS)
        .map(|tokens| {
            let (lanes, rows) = gemv_build(target, tokens).expect("a build");
            let (function, module) =
                load(gemma4_f16_gemv(target, tokens, lanes, rows).expect("projection"));
            (tokens, lanes, rows, function, module)
        })
        .collect();
    let mut draw = Draw(0x2468_ace1);
    for (n, columns, counts) in [
        (
            8_960_usize,
            1536_usize,
            &[1_usize, 7, 8, 9, 16, 17, 31, 32, 33, 255, 256][..],
        ),
        (515, 1600, &[1, 9, 33, 100, 256][..]),
        (300, 64, &[1, 8, 9, 100, 255][..]),
    ] {
        let mut plane: Vec<u8> = (0..n * columns)
            .flat_map(|_| draw.half().to_le_bytes())
            .collect();
        plane[5 * columns * 2..6 * columns * 2].fill(0);
        let wb = card.alloc(plane.len()).expect("alloc");
        wb.write(&plane).expect("write");
        for &m in counts {
            let mut inputs: Vec<f32> = (0..m * columns).map(|_| draw.value()).collect();
            if m >= 2 {
                inputs[columns + 17] = f32::NAN;
            }
            if m >= 3 {
                inputs[3 * columns - 3] = f32::INFINITY;
            }
            let config =
                tiled_launch_config(ProjectionShape::packed(columns as u32, n as u32, m as u32))
                    .expect("tiled launch");
            let got = product_of(&card, &tiled, config, &wb, &inputs, (n, columns, m));
            let piece = |from: usize, count: usize| {
                let (tokens, lanes, rows, function, _) = &gemv[count - 1];
                let config = gemv_launch_config(
                    ProjectionShape::packed(columns as u32, n as u32, count as u32),
                    *tokens,
                    *lanes,
                    *rows,
                )
                .expect("launch");
                product_of(
                    &card,
                    function,
                    config,
                    &wb,
                    &inputs[from * columns..(from + count) * columns],
                    (n, columns, count),
                )
            };
            let eights: Vec<u32> = (0..m)
                .step_by(8)
                .flat_map(|from| piece(from, (m - from).min(8)))
                .collect();
            let alone: Vec<u32> = (0..m).flat_map(|token| piece(token, 1)).collect();
            let oracle: Vec<u32> = gemma4_oracle::f16_product(&plane, n, columns, &inputs, m)
                .expect("oracle")
                .iter()
                .map(|v| v.to_bits())
                .collect();
            for (road, want) in [
                ("pieces of eight", &eights),
                ("one token alone", &alone),
                ("the oracle", &oracle),
            ] {
                if let Some((first, count)) = first_difference(&got, want) {
                    panic!(
                        "{n}x{columns} m{m}: the tiled product differs from {road} in {count} outputs, the first {first} \
                         (token {}, row {}): {} against {}",
                        first / n,
                        first % n,
                        f32::from_bits(got[first]),
                        f32::from_bits(want[first])
                    );
                }
            }
        }
        println!("{n} rows of {columns}: the tiled product answers every road's bits");
    }
}

/// The bytes of `buffer` from byte `at`.
fn from(buffer: &DeviceBuffer, at: usize) -> DeviceView<'_> {
    buffer.view(at, buffer.len() - at).expect("view")
}

/// One road of the engine's projection (`dense_gemma4`'s `project`) over `shape`: the tiled product from
/// [`TILED_FROM_TOKENS`] tokens, the table's matrix-vector builds in launches of at most eight below;
/// `w`, `x` and `out` from their byte offsets.
fn project(
    tiled: &Function,
    gemv: &[(u32, u32, u32, Function, Arc<LoadedModule>)],
    (w, w_at): (&DeviceBuffer, usize),
    (x, x_at): (&DeviceBuffer, usize),
    (out, out_at): (&DeviceBuffer, usize),
    shape: ProjectionShape,
) {
    let run = |function: &Function, config: LaunchConfig, m: u32, x_at: usize, out_at: usize| {
        let (wv, xv, ov) = (from(w, w_at), from(x, x_at), from(out, out_at));
        function
            .launch(
                config.grid,
                config.block,
                config.dynamic_shared_bytes,
                &[
                    Arg::View(&wv),
                    Arg::View(&xv),
                    Arg::View(&ov),
                    Arg::U32(shape.k),
                    Arg::U32(shape.n),
                    Arg::U32(m),
                    Arg::U32(shape.x_pitch),
                    Arg::U32(shape.out_pitch),
                ],
                None,
            )
            .expect("launch");
    };
    if shape.m >= TILED_FROM_TOKENS {
        run(
            tiled,
            tiled_launch_config(shape).expect("tiled launch"),
            shape.m,
            x_at,
            out_at,
        );
        return;
    }
    for first in (0..shape.m).step_by(8) {
        let count = (shape.m - first).min(8);
        let (tokens, lanes, rows, function, _) = &gemv[count as usize - 1];
        let config = gemv_launch_config(
            ProjectionShape { m: count, ..shape },
            *tokens,
            *lanes,
            *rows,
        )
        .expect("launch");
        run(
            function,
            config,
            count,
            x_at + first as usize * shape.x_pitch as usize * 4,
            out_at + first as usize * shape.out_pitch as usize * 4,
        );
    }
}

/// **A pass projected up to the cut for every token and past it for each seat's last token answers the whole
/// product's bits, and writes nothing else** (ignored: a card): E2B's 8,960 rows of 1,536, cut after 15 layers of 256
/// rows (3,840 rows for every token, 5,120 for a seat's last), as `dense_gemma4` projects a prompt pass whose seats' last
/// rows are read. Seats of 1 to 20 and 2 to 40 tokens a seat, so each part runs on the tiled product and on the
/// matrix-vector launches (in one piece and in several), against the whole product of every row for every token; the
/// tokens hold a NaN and an infinity, the weights a row of zeros, and a row of sentinels past the outputs.
///
/// **Mutation caught:** the tiled product's outputs stored a token `n` apart instead of `out_pitch`, or a seat's last
/// token read at its first.
#[test]
#[ignore = "a card"]
fn a_pass_cut_after_its_shared_layers_answers_the_whole_products_bits() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let load = |ptx: PtxKernel| {
        let module = card.load_ptx(ptx.image.text()).expect("module");
        (
            module.function(&ptx.descriptor.name).expect("function"),
            module,
        )
    };
    let (tiled, _tiled_module) = load(gemma4_f16_gemm_tiled(target).expect("tiled"));
    let gemv: Vec<_> = (1..=PROJECTION_MOST_TOKENS)
        .map(|tokens| {
            let (lanes, rows) = gemv_build(target, tokens).expect("a build");
            let (function, module) =
                load(gemma4_f16_gemv(target, tokens, lanes, rows).expect("projection"));
            (tokens, lanes, rows, function, module)
        })
        .collect();
    let (n, columns, early) = (8_960_usize, 1536_usize, 3_840_usize);
    let mut draw = Draw(0x0c0f_fee5);
    let mut plane: Vec<u8> = (0..n * columns)
        .flat_map(|_| draw.half().to_le_bytes())
        .collect();
    plane[4_000 * columns * 2..4_001 * columns * 2].fill(0);
    let wb = card.alloc(plane.len()).expect("alloc");
    wb.write(&plane).expect("write");
    for (seats, per) in [
        (1_usize, 40_usize),
        (1, 16),
        (3, 24),
        (9, 2),
        (17, 2),
        (20, 3),
    ] {
        let m = seats * per;
        let mut inputs: Vec<f32> = (0..m * columns).map(|_| draw.value()).collect();
        inputs[(per - 1) * columns + 17] = f32::NAN;
        inputs[columns + 3] = f32::INFINITY;
        let xb = card.alloc(inputs.len() * 4).expect("alloc");
        xb.write(
            &inputs
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .expect("write");
        let outputs = |cut: bool| {
            let out = card.alloc((m + 1) * n * 4).expect("alloc");
            out.write(&vec![0xff_u8; (m + 1) * n * 4]).expect("write");
            let packed = ProjectionShape::packed(columns as u32, n as u32, m as u32);
            if cut {
                project(
                    &tiled,
                    &gemv,
                    (&wb, 0),
                    (&xb, 0),
                    (&out, 0),
                    ProjectionShape {
                        n: early as u32,
                        ..packed
                    },
                );
                project(
                    &tiled,
                    &gemv,
                    (&wb, early * columns * 2),
                    (&xb, (per - 1) * columns * 4),
                    (&out, ((per - 1) * n + early) * 4),
                    ProjectionShape {
                        k: columns as u32,
                        n: (n - early) as u32,
                        m: seats as u32,
                        x_pitch: (per * columns) as u32,
                        out_pitch: (per * n) as u32,
                    },
                );
            } else {
                project(&tiled, &gemv, (&wb, 0), (&xb, 0), (&out, 0), packed);
            }
            card.synchronize().expect("sync");
            let mut got = vec![0_u8; (m + 1) * n * 4];
            out.read(&mut got).expect("read");
            got.as_chunks::<4>()
                .0
                .iter()
                .map(|w| u32::from_le_bytes(*w))
                .collect::<Vec<u32>>()
        };
        let (whole, cut) = (outputs(false), outputs(true));
        let mut written = 0_usize;
        for (index, (&got, &want)) in cut.iter().zip(&whole).enumerate() {
            let (token, row) = (index / n, index % n);
            let read = token < m && (row < early || token % per == per - 1);
            if read {
                written += 1;
                assert!(
                    same(f32::from_bits(got), f32::from_bits(want)),
                    "{seats} seats of {per}: token {token}, row {row}: {} against the whole product's {}",
                    f32::from_bits(got),
                    f32::from_bits(want)
                );
            } else {
                assert_eq!(
                    got,
                    u32::MAX,
                    "{seats} seats of {per}: token {token}, row {row} was written"
                );
            }
        }
        assert_eq!(written, m * early + seats * (n - early));
        println!(
            "{seats} seats of {per} tokens: {written} outputs of the whole product's bits, the rest unwritten"
        );
    }
}
