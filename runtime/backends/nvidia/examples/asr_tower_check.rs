// =============================================================================
// File: asr_tower_check.rs
// Description: The Qwen3-ASR audio tower on a card against the Hugging Face reference, stage by stage (TF-P02-104): the converted release's tower tensors through `NvidiaAsrTower`, one clip's window cut at its valid frames, and for each of the 31 captured stages the worst absolute error, the relative L2 error and the lowest per-row cosine; with `--solo-n N` the same window is encoded again after N other windows and the rows compared bit for bit.
// Example: TENTA_QWEN3ASR_GGUF=<test models>/qwen3-asr-tenta/Qwen3-ASR-1.7B-Q8_0-BF16.gguf cargo run --release -p tenta-backend-nvidia --example asr_tower_check -- ~/qwen3asr-ref/stages-15s-zero
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::too_many_lines, clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::asr_tower::NvidiaAsrTower;
    use tenta_backend_nvidia::driver::Driver;
    use tenta_backend_nvidia::engine::EngineError;
    use tenta_backend_nvidia::loader::{GGML_BF16, GgufFile};
    use tenta_backend_nvidia::vision::{VisionMatrix, VisionTensors};
    use tenta_execution_artifact::AsrMetadata;

    struct Source(GgufFile);
    impl Source {
        fn values(&mut self, name: &str) -> Result<(Vec<u64>, Vec<f32>), EngineError> {
            let ty = self
                .0
                .tensors
                .get(name)
                .ok_or_else(|| EngineError(format!("no tensor {name}")))?
                .clone();
            let bytes = self
                .0
                .read_tensor(name)
                .map_err(|error| EngineError(format!("{name}: {error}")))?;
            let values = if ty.ty == GGML_BF16 {
                bytes
                    .chunks_exact(2)
                    .map(|c| f32::from_bits(u32::from(u16::from_le_bytes([c[0], c[1]])) << 16))
                    .collect()
            } else {
                bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            };
            Ok((ty.dims, values))
        }
    }
    impl VisionTensors for Source {
        fn matrix(&mut self, name: &str) -> Result<VisionMatrix, EngineError> {
            let (dims, values) = self.values(name)?;
            let rows = *dims.last().ok_or_else(|| EngineError("a scalar".into()))? as usize;
            Ok(VisionMatrix {
                rows,
                columns: values.len() / rows,
                values,
            })
        }
        fn vector(&mut self, name: &str) -> Result<Vec<f32>, EngineError> {
            Ok(self.values(name)?.1)
        }
    }

    fn npy(path: &str) -> Vec<f32> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let header = usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
        bytes[10 + header..]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }
    fn half(bits: u16) -> f32 {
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
    }

    let reference = std::env::args().nth(1).ok_or("the stages directory")?;
    let solo: usize = std::env::args()
        .nth(2)
        .filter(|a| a == "--solo-n")
        .and_then(|_| std::env::args().nth(3))
        .map_or(Ok(0), |n| n.parse())?;
    let path = std::env::var("TENTA_QWEN3ASR_GGUF")?;
    let file = GgufFile::open(&path)?;
    let count = |key: &str| -> u32 {
        match file.metadata.get(key) {
            Some(tenta_backend_nvidia::loader::MetaValue::Unsigned(n)) => *n as u32,
            other => panic!("{key}: {other:?}"),
        }
    };
    let audio = AsrMetadata {
        mel_bins: count("qwen3asr.audio.num_mel_bins"),
        tower_layers: count("qwen3asr.audio.block_count"),
        tower_state: count("qwen3asr.audio.embedding_length"),
        tower_heads: count("qwen3asr.audio.attention.head_count"),
        tower_feed_forward: count("qwen3asr.audio.feed_forward_length"),
        conv_channels: count("qwen3asr.audio.conv_channels"),
        chunk_frames: count("qwen3asr.audio.chunk_frames"),
        window_chunks: count("qwen3asr.audio.window_chunks"),
        projection: count("qwen3asr.audio.projection_dim"),
        audio_start_token: count("qwen3asr.audio.start_token_id"),
        audio_end_token: count("qwen3asr.audio.end_token_id"),
        audio_pad_token: count("qwen3asr.audio.pad_token_id"),
        max_window_frames: count("qwen3asr.audio.max_window_frames"),
        epsilon_bits: 1.0e-5_f32.to_bits(),
    };
    let mel = npy(&format!("{reference}/mel.npy"));
    let bins = audio.mel_bins as usize;
    let frames = mel.len() / bins;
    let driver = Driver::load()?;
    let card = driver.open(
        std::env::var("TENTA_CARD")
            .ok()
            .map_or(Ok(0), |v| v.parse())?,
    )?;
    println!(
        "card {:?}, window {frames} frames",
        card.info().compute_capability
    );
    let backed_before = card.ledger().backed();
    let tower = NvidiaAsrTower::from_tensors(&card, &audio, &mut Source(file), 3000)?;
    let (weights_held, steps_held) = tower.held_on_card_bytes();
    println!(
        "tower held weights={weights_held} steps={steps_held} ledger_backed={}",
        card.ledger().backed() - backed_before
    );
    let mut stages = Vec::new();
    let started = std::time::Instant::now();
    let rows = tower.encode(&mel, frames, Some(&mut stages))?;
    println!(
        "encoded {rows} rows with capture in {:.2} s",
        started.elapsed().as_secs_f64()
    );
    let mut worst_total = 0.0_f32;
    for (name, ours) in &stages {
        let want = npy(&format!("{reference}/{name}.npy"));
        let per_row = if name.starts_with("conv2d") || name == "conv_out" {
            0
        } else {
            want.len().checked_div(rows).unwrap_or(0)
        };
        // convolution stages: the reference is [chunk][channel][h][w]; ours are [chunk][h][w][channel]
        let want = if name.starts_with("conv2d") {
            let c = audio.conv_channels as usize;
            let positions = want.len() / c;
            let chunks = frames.div_ceil(audio.chunk_frames as usize);
            let per_chunk = positions / chunks;
            let mut permuted = vec![0.0_f32; want.len()];
            for chunk in 0..chunks {
                for channel in 0..c {
                    for p in 0..per_chunk {
                        permuted[(chunk * per_chunk + p) * c + channel] =
                            want[(chunk * c + channel) * per_chunk + p];
                    }
                }
            }
            permuted
        } else {
            want
        };
        let n = ours.len().min(want.len());
        let (mut worst, mut sum_sq, mut ref_sq) = (0.0_f32, 0.0_f64, 0.0_f64);
        for i in 0..n {
            let diff = (ours[i] - want[i]).abs();
            worst = worst.max(diff);
            sum_sq += f64::from(diff) * f64::from(diff);
            ref_sq += f64::from(want[i]) * f64::from(want[i]);
        }
        let mut lowest_cosine = 1.0_f64;
        if let Some(row_count) = n.checked_div(per_row) {
            for r in 0..row_count {
                let (mut dot, mut a, mut b) = (0.0_f64, 0.0_f64, 0.0_f64);
                for i in r * per_row..(r + 1) * per_row {
                    dot += f64::from(ours[i]) * f64::from(want[i]);
                    a += f64::from(ours[i]) * f64::from(ours[i]);
                    b += f64::from(want[i]) * f64::from(want[i]);
                }
                lowest_cosine = lowest_cosine.min(dot / (a.sqrt() * b.sqrt()).max(1e-30));
            }
        }
        println!(
            "{name:10} compared {n:>9} (ours {}, reference {})  worst abs {worst:.3e}  rel L2 {:.3e}  lowest row cosine {lowest_cosine:.6}",
            ours.len(),
            want.len(),
            (sum_sq / ref_sq.max(1e-30)).sqrt()
        );
        worst_total = worst_total.max(worst);
    }
    let out = tower.read_output(rows)?;
    let want = npy(&format!("{reference}/proj2.npy"));
    let halves: Vec<f32> = out.iter().map(|b| half(*b)).collect();
    println!(
        "rows {rows}, output {} values, reference {} values",
        halves.len(),
        want.len()
    );
    if solo > 0 {
        let first = out.clone();
        for _ in 0..solo {
            tower.encode(&mel[..bins * 700.min(frames)], 700.min(frames), None)?;
        }
        tower.encode(&mel, frames, None)?;
        let again = tower.read_output(rows)?;
        println!(
            "solo against after {solo} other windows: {}",
            if first == again {
                "bit-identical"
            } else {
                "DIFFERENT"
            }
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
