// =============================================================================
// File: post_norm_kernels.rs
// Description: The post-norm encoder's kernels on a card: the three product tiles (`post_norm_linear_f32`, 16 r tokens by
//              128 outputs, `post_norm_linear_narrow_f32`, 16 r by 64, and `post_norm_linear_deep_f32`, 16 r by 64 in
//              stages of 32 columns), each built for 5 to 8 tokens a thread (r), give every output the same bits, so the
//              engine's choice of tile and of tokens a thread by a pass's rows (`linear_tile`, `linear_rows`) moves no bit;
//              the attention (`post_norm_attention_f32`)
//              answers an f64 definition of softmax attention and a sequence's rows are the same bits alone and packed
//              beside others.
// Example: cargo test --release -p tenta-backend-nvidia --features nvidia --test post_norm_kernels -- --ignored --test-threads=1
// =============================================================================

#![cfg(any(target_os = "linux", windows))]

use tenta_backend_nvidia::driver::{Arg, Driver};
use tenta_backend_nvidia::emitter::kernels::post_norm_kernels::{
    LINEAR_FEWEST_ROWS, LINEAR_GELU, LINEAR_MOST_ROWS, LINEAR_RESIDUAL, attention_launch_config,
    linear_deep_launch_config, linear_launch_config, linear_narrow_launch_config,
    post_norm_attention_f32, post_norm_linear_deep_f32, post_norm_linear_f32,
    post_norm_linear_narrow_f32,
};
use tenta_backend_nvidia::kernel::LaunchConfig;
use tenta_backend_nvidia::kernel::Target;

/// **Every tile at every count of tokens a thread answers the same bits** on ragged token counts, every epilogue (plain,
/// residual, GELU) and outputs split into three parts, with values of mixed signs and scales (ignored: a card).
///
/// **Mutation caught.** A tile whose sum runs in another order (columns split across threads, a second accumulator), an
/// epilogue that adds the residual before the bias, a quad written to the wrong part, or a token staged into another
/// thread's slot (a tile of fewer than eight tokens a thread) differs in some output.
#[test]
#[ignore = "a card"]
fn every_product_tile_answers_the_same_bits() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    // every tile at every count of tokens a thread: its module, its function and its launch for `(n, m)`
    type Launch = fn(u32, u32, u32) -> Option<LaunchConfig>;
    let mut tiles = Vec::new();
    for rows in LINEAR_FEWEST_ROWS..=LINEAR_MOST_ROWS {
        for (ptx, launch) in [
            (
                post_norm_linear_f32(target, rows).expect("wide"),
                linear_launch_config as Launch,
            ),
            (
                post_norm_linear_narrow_f32(target, rows).expect("narrow"),
                linear_narrow_launch_config as Launch,
            ),
            (
                post_norm_linear_deep_f32(target, rows).expect("deep"),
                linear_deep_launch_config as Launch,
            ),
        ] {
            let module = card.load_ptx(ptx.image.text()).expect("module");
            let function = module.function(&ptx.descriptor.name).expect("function");
            tiles.push((ptx.descriptor.name.clone(), rows, launch, module, function));
        }
    }
    let mut seed = 0x9e37_79b9_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let unit = f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5;
        // scales from 1/64 to 4, so sums cancel and round differently in any other order
        (unit * f64::from(1_u32 << (seed & 7)) / 32.0) as f32
    };
    // `(n, k, m, part, flags)`, `k` a multiple of the deep tile's 32-column stage
    let shapes = [
        (1, 32, 128, 128, 0),
        (127, 64, 256, 256, LINEAR_RESIDUAL),
        (129, 1024, 384, 128, 0),
        (300, 1024, 1024, 1024, LINEAR_RESIDUAL),
        (521, 1024, 4096, 4096, LINEAR_GELU),
        (777, 4096, 1024, 1024, LINEAR_RESIDUAL),
    ];
    for (n, k, m, part, flags) in shapes {
        let mut bytes =
            |count: u32| -> Vec<u8> { (0..count).flat_map(|_| value().to_le_bytes()).collect() };
        let (x, w, bias, res) = (bytes(n * k), bytes(m * k), bytes(m), bytes(n * m));
        let alloc = |data: &[u8]| {
            let buffer = card.alloc(data.len()).expect("alloc");
            buffer.write(data).expect("write");
            buffer
        };
        let (xb, wb, bb) = (alloc(&x), alloc(&w), alloc(&bias));
        let mut answers = Vec::new();
        for (_, rows, launch, _, function) in &tiles {
            let config = launch(n, m, *rows).expect("launch");
            // the residual is read from and written to the same buffer, as the engine does
            let out = alloc(&res);
            function
                .launch(
                    config.grid,
                    config.block,
                    config.dynamic_shared_bytes,
                    &[
                        Arg::Ptr(&xb),
                        Arg::Ptr(&wb),
                        Arg::Ptr(&bb),
                        Arg::Ptr(&out),
                        Arg::Ptr(&out),
                        Arg::U32(n),
                        Arg::U32(k),
                        Arg::U32(m),
                        Arg::U32(part),
                        Arg::U32(flags),
                    ],
                    None,
                )
                .expect("launch");
            card.synchronize().expect("sync");
            let mut got = vec![0_u8; res.len()];
            out.read(&mut got).expect("read");
            answers.push(got);
        }
        assert_ne!(answers[0], res, "{n}x{k}x{m}: the product wrote nothing");
        for ((name, ..), answer) in tiles.iter().zip(&answers) {
            assert!(
                *answer == answers[0],
                "{n}x{k}x{m} part {part} flags {flags}: {name} differs from {}",
                tiles[0].0
            );
        }
        println!(
            "{n} tokens, {k} to {m} (parts of {part}, flags {flags}): the same bits on {} tiles",
            tiles.len()
        );
    }
}

/// **The attention answers softmax attention, and a sequence's rows are its bits alone and packed beside others**
/// (ignored: a card).
///
/// - Every output (of magnitude to about 3) is within `2e-5` of an f64 definition (scores, softmax, weighted values) on
///   lengths around the 64-key tile (1, 63, 64, 65), a pass's usual 531 and 2,100 rows past the old kernel's 2,048, with
///   16 heads of 64; the error grows with the keys a sum takes (9.6e-6 at 2,100 on sm_86).
/// - Three sequences packed into one buffer, each launched over its own rows, answer each sequence's bits alone.
///
/// **Mutation caught.** A key past the sequence that is not masked, a tile whose maximum misses a lane, a value row
/// read from another key, or a stride that reads another head moves an output past the bound; a sum whose order follows
/// the buffer moves the packed bits.
#[test]
#[ignore = "a card"]
fn the_attention_answers_its_definition_and_a_sequence_alone_and_packed() {
    let card = Driver::load().expect("driver").open(0).expect("card");
    let target = Target::of_capability(card.info().compute_capability).expect("a known card");
    let ptx = post_norm_attention_f32(target).expect("attention");
    let module = card.load_ptx(ptx.image.text()).expect("module");
    let attention = module.function(&ptx.descriptor.name).expect("attention");
    let (heads, d) = (16_usize, 64_usize);
    let h = heads * d;
    let scale = 1.0 / (d as f32).sqrt();
    let mut seed = 0x2545_f491_u32;
    let mut value = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        // values to 3, so scores reach tens and the softmax is sharp on some rows
        (6.0 * (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5)) as f32
    };
    let run = |q: &[f32], k: &[f32], v: &[f32], spans: &[(usize, usize)]| -> Vec<f32> {
        let bytes =
            |values: &[f32]| -> Vec<u8> { values.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let alloc = |values: &[f32]| {
            let buffer = card.alloc(values.len() * 4).expect("alloc");
            buffer.write(&bytes(values)).expect("write");
            buffer
        };
        let (qb, kb, vb) = (alloc(q), alloc(k), alloc(v));
        let out = alloc(&vec![f32::NAN; q.len()]);
        for &(first, length) in spans {
            let (at, bytes) = (first * h * 4, length * h * 4);
            let (qv, kv, vv, ov) = (
                qb.view(at, bytes).expect("view"),
                kb.view(at, bytes).expect("view"),
                vb.view(at, bytes).expect("view"),
                out.view(at, bytes).expect("view"),
            );
            let c = attention_launch_config(length as u32, heads as u32).expect("launch");
            attention
                .launch(
                    c.grid,
                    c.block,
                    c.dynamic_shared_bytes,
                    &[
                        Arg::View(&qv),
                        Arg::View(&kv),
                        Arg::View(&vv),
                        Arg::View(&ov),
                        Arg::U32(length as u32),
                        Arg::U32(h as u32),
                        Arg::U32(scale.to_bits()),
                    ],
                    None,
                )
                .expect("launch");
        }
        card.synchronize().expect("sync");
        let mut got = vec![0_u8; q.len() * 4];
        out.read(&mut got).expect("read");
        got.as_chunks::<4>()
            .0
            .iter()
            .map(|w| f32::from_le_bytes(*w))
            .collect()
    };
    let mut alone = Vec::new();
    let lengths = [1_usize, 63, 64, 65, 531, 2100];
    for length in lengths {
        let (q, k, v): (Vec<f32>, Vec<f32>, Vec<f32>) = (
            (0..length * h).map(|_| value()).collect(),
            (0..length * h).map(|_| value()).collect(),
            (0..length * h).map(|_| value()).collect(),
        );
        let got = run(&q, &k, &v, &[(0, length)]);
        let mut worst = 0.0_f64;
        for head in 0..heads {
            for i in 0..length {
                let scores: Vec<f64> = (0..length)
                    .map(|j| {
                        (0..d)
                            .map(|e| {
                                f64::from(q[i * h + head * d + e])
                                    * f64::from(k[j * h + head * d + e])
                            })
                            .sum::<f64>()
                            * f64::from(scale)
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let total: f64 = weights.iter().sum();
                for e in 0..d {
                    let want = (0..length)
                        .map(|j| weights[j] * f64::from(v[j * h + head * d + e]))
                        .sum::<f64>()
                        / total;
                    worst = worst.max((f64::from(got[i * h + head * d + e]) - want).abs());
                }
            }
        }
        println!("length {length}: worst difference from the f64 definition {worst:.2e}");
        assert!(worst <= 2e-5, "length {length}: {worst}");
        alone.push((q, k, v, got));
    }
    // 63, 531 and 65 rows packed one after another, each launched over its own rows
    let picks = [1_usize, 4, 3];
    let (mut q, mut k, mut v, mut spans) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &pick in &picks {
        spans.push((q.len() / h, lengths[pick]));
        q.extend_from_slice(&alone[pick].0);
        k.extend_from_slice(&alone[pick].1);
        v.extend_from_slice(&alone[pick].2);
    }
    let packed = run(&q, &k, &v, &spans);
    for (&pick, &(first, length)) in picks.iter().zip(&spans) {
        let bits = |values: &[f32]| values.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            bits(&packed[first * h..(first + length) * h]),
            bits(&alone[pick].3),
            "a sequence of {length} rows moved beside others"
        );
    }
    println!("63, 531 and 65 rows packed: each sequence's bits alone");
}
