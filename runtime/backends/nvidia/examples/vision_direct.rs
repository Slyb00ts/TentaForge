// =============================================================================
// File: vision_direct.rs
// Description: The vision tower engine on a card against the CPU oracle and libmtmd's rows (ADR-0065): the real BF16
//              mmproj through `tenta-vision-tower`, one window (the retained test images or a synthetic grid) through the
//              card, per-row cosine and relative L2 against the references, and the tower's time per window.
// Example: TENTA_MMPROJ_BF16=<test models>/mmproj-dl/mmproj-Qwen3.8-27B-BF16.gguf cargo run --release -p tenta-backend-nvidia --example vision_direct -- 8x6
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_lines, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::path::PathBuf;
    use std::time::Instant;
    use tenta_backend_nvidia::driver::Driver;
    use tenta_backend_nvidia::engine::EngineError;
    use tenta_backend_nvidia::vision::{NvidiaVisionShape, VisionMatrix, VisionTensors};
    use tenta_backend_nvidia::vision_region::NvidiaVisionEngine;
    use tenta_vision_tower::{StoredMatrix, TowerParts, VisionTower};

    struct Source<'a>(&'a TowerParts);
    fn widen(matrix: &StoredMatrix) -> VisionMatrix {
        let (inputs, outputs) = (matrix.inputs(), matrix.outputs());
        let mut values = vec![0.0_f32; inputs * outputs];
        for o in 0..outputs {
            assert!(matrix.row_into(o, &mut values[o * inputs..(o + 1) * inputs]));
        }
        VisionMatrix {
            rows: outputs,
            columns: inputs,
            values,
        }
    }
    impl VisionTensors for Source<'_> {
        fn matrix(&mut self, name: &str) -> Result<VisionMatrix, EngineError> {
            let p = self.0;
            let hidden = p.shape.hidden;
            let rows = |values: &Vec<f32>, columns: usize| VisionMatrix {
                rows: values.len() / columns,
                columns,
                values: values.clone(),
            };
            let block = |name: &str| -> Option<(usize, String)> {
                let rest = name.strip_prefix("v.blk.")?;
                let (index, tensor) = rest.split_once('.')?;
                Some((index.parse().ok()?, tensor.to_owned()))
            };
            Ok(match name {
                "v.patch_embd.weight" => rows(&p.patch_weight0, p.shape.patch_values()),
                "v.patch_embd.weight.1" => rows(&p.patch_weight1, p.shape.patch_values()),
                "v.position_embd.weight" => rows(&p.position_table, hidden),
                "mm.0.weight" => widen(&p.merger_up),
                "mm.2.weight" => widen(&p.merger_down),
                other => {
                    let (l, tensor) =
                        block(other).ok_or_else(|| EngineError(format!("no tensor {other}")))?;
                    let b = p
                        .blocks
                        .get(l)
                        .ok_or_else(|| EngineError("no block".into()))?;
                    match tensor.as_str() {
                        "attn_qkv.weight" => widen(&b.qkv),
                        "attn_out.weight" => widen(&b.out),
                        "ffn_up.weight" => widen(&b.up),
                        "ffn_down.weight" => widen(&b.down),
                        _ => return Err(EngineError(format!("no tensor {other}"))),
                    }
                }
            })
        }
        fn vector(&mut self, name: &str) -> Result<Vec<f32>, EngineError> {
            let p = self.0;
            Ok(match name {
                "v.patch_embd.bias" => p.patch_bias.clone(),
                "v.post_ln.weight" => p.post_ln_weight.clone(),
                "v.post_ln.bias" => p.post_ln_bias.clone(),
                "mm.0.bias" => p.merger_up_bias.clone(),
                "mm.2.bias" => p.merger_down_bias.clone(),
                other => {
                    let rest = other
                        .strip_prefix("v.blk.")
                        .ok_or_else(|| EngineError(format!("no tensor {other}")))?;
                    let (index, tensor) = rest
                        .split_once('.')
                        .ok_or_else(|| EngineError("name".into()))?;
                    let b = p
                        .blocks
                        .get(
                            index
                                .parse::<usize>()
                                .map_err(|_| EngineError("index".into()))?,
                        )
                        .ok_or_else(|| EngineError("no block".into()))?;
                    match tensor {
                        "ln1.weight" => b.ln1_weight.clone(),
                        "ln1.bias" => b.ln1_bias.clone(),
                        "ln2.weight" => b.ln2_weight.clone(),
                        "ln2.bias" => b.ln2_bias.clone(),
                        "attn_qkv.bias" => b.qkv_bias.clone(),
                        "attn_out.bias" => b.out_bias.clone(),
                        "ffn_up.bias" => b.up_bias.clone(),
                        "ffn_down.bias" => b.down_bias.clone(),
                        _ => return Err(EngineError(format!("no tensor {other}"))),
                    }
                }
            })
        }
    }

    let read_f32 = |path: &str| -> Vec<f32> {
        std::fs::read(path)
            .unwrap_or_else(|e| panic!("{path}: {e}"))
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };
    let half = |bits: u16| -> f32 {
        let (sign, exponent, mantissa) = (
            u32::from(bits >> 15),
            u32::from((bits >> 10) & 0x1f),
            u32::from(bits & 0x3ff),
        );
        let value = match exponent {
            0 => mantissa as f32 * 2.0_f32.powi(-24),
            31 => f32::NAN,
            _ => (1.0 + mantissa as f32 / 1024.0) * 2.0_f32.powi(exponent as i32 - 15),
        };
        if sign == 1 { -value } else { value }
    };

    let mmproj = std::env::var("TENTA_MMPROJ_BF16")?;
    let grid = std::env::args().nth(1).unwrap_or_else(|| "8x6".into());
    let (gw, gh): (usize, usize) = {
        let (w, h) = grid.split_once('x').expect("WxH");
        (w.parse()?, h.parse()?)
    };
    let evidence = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-104/qwen-vl-reference");
    let (patch_file, oracle) = match grid.as_str() {
        "8x6" => (
            Some(evidence.join("patches-128x96.f32")),
            Some(evidence.join("emb-128x96.f32")),
        ),
        "10x6" => (
            Some(evidence.join("patches-150x110.f32")),
            Some(evidence.join("emb-150x110-tip.f32")),
        ),
        _ => (None, None),
    };
    let started = Instant::now();
    let tower = VisionTower::load(&mmproj)?;
    println!(
        "cpu tower loaded in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let shape = tower.shape();
    let engine_shape = NvidiaVisionShape {
        hidden: shape.hidden,
        heads: shape.heads,
        ffn: shape.ffn,
        blocks: shape.blocks,
        patch_values: shape.patch_values(),
        position_side: shape.position_side,
        projection: shape.output_width,
        epsilon: shape.layer_norm_eps,
        rope_theta: shape.rope_theta,
        max_rows: 4096,
    };
    let driver = Driver::load()?;
    let card = driver.open(0)?;
    println!("card {:?}", card.info().compute_capability);
    let started = Instant::now();
    let max_patches: usize = std::env::var("VISION_MAX_PATCHES")
        .ok()
        .map_or(Ok((gw * gh).max(48)), |v| v.parse())?;
    let mut engine = NvidiaVisionEngine::from_tensors(
        &card,
        engine_shape,
        &mut Source(tower.parts()),
        1,
        max_patches,
        (max_patches / 4).div_ceil(16),
    )?;
    let table: Vec<u32> = (0..(max_patches / 4).div_ceil(16) as u32).collect();
    engine.set_table(0, &table)?;
    println!(
        "device tower loaded in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let values = shape.patch_values();
    let patches: Vec<f32> = match &patch_file {
        Some(p) => read_f32(p.to_str().unwrap()),
        None => (0..gw * gh * values)
            .map(|i| ((i * 2_654_435_761) % 2001) as f32 / 1000.0 - 1.0)
            .collect(),
    };
    // A window without a budget runs whole.
    let rows = engine
        .encode_window(0, [gw, gh], &patches, None)?
        .ok_or("the window stopped")?;
    let width = shape.output_width;
    let mine: Vec<f32> = engine.read_rows(0)?.into_iter().map(half).collect();
    assert_eq!(mine.len(), rows * width);
    let digest = mine.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    });
    println!("rows digest {digest:016x}");
    let compare = |label: &str, theirs: &[f32]| {
        assert_eq!(theirs.len(), mine.len(), "{label} row count");
        let (mut worst_cos, mut worst_rel) = (1.0_f64, 0.0_f64);
        for (row, (a, b)) in mine.chunks(width).zip(theirs.chunks(width)).enumerate() {
            let (mut diff, mut norm, mut dot, mut sq) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
            for (x, y) in a.iter().zip(b) {
                let (x, y) = (f64::from(*x), f64::from(*y));
                diff += (x - y) * (x - y);
                norm += y * y;
                dot += x * y;
                sq += x * x;
            }
            let (rel, cos) = ((diff / norm).sqrt(), dot / (norm.sqrt() * sq.sqrt()));
            if rows <= 16 {
                println!("{label} row {row}: rel L2 {rel:.3e} cosine {cos:.7}");
            }
            worst_cos = worst_cos.min(cos);
            worst_rel = worst_rel.max(rel);
        }
        println!("{label}: {rows} rows, worst cosine {worst_cos:.7}, worst rel L2 {worst_rel:.3e}");
    };
    if let Some(path) = &oracle {
        compare("libmtmd", &read_f32(path.to_str().unwrap()));
    }
    if std::env::var("VISION_SKIP_CPU").is_err() {
        let started = Instant::now();
        let cpu = tower.forward(gw, gh, &patches)?;
        println!("cpu forward {:.1} s", started.elapsed().as_secs_f64());
        compare("cpu oracle", &cpu);
    }
    // timing: warm repeats
    let repeats = 10;
    let mut times = Vec::new();
    for _ in 0..repeats {
        engine.drop_region(0)?;
        engine.set_table(0, &table)?;
        let started = Instant::now();
        engine.encode_window(0, [gw, gh], &patches, None)?;
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    println!(
        "tower {gw}x{gh} patches ({rows} rows): median {:.2} ms, best {:.2} ms (host upload and synchronize included)",
        times[repeats / 2],
        times[0]
    );
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
