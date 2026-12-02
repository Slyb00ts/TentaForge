// =============================================================================
// File: encoder_launch_profile.rs
// Description: The wall time, the per-kernel GPU time and the launches of one encoder pass over 5, 70 and 565 tokens of a
//              canonical encoder GGUF (the kernel table from the backend's kernel profile, turned on here): a diagnostic of where a short encode goes.
// Example: cargo run --release -p tenta-backend-nvidia --example encoder_launch_profile -- model.gguf x y qwen3 mean
// =============================================================================

#[cfg(target_os = "linux")]
#[allow(clippy::chunks_exact_to_as_chunks)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use tenta_backend_nvidia::{
        driver::Driver,
        encoder::{
            Activation, EncoderAttention, EncoderShape, LayerGeometry, NvidiaEncoderEngine,
            RopeKind,
        },
        engine::GgufSource,
        loader::GgufFile,
    };

    let mut arguments = std::env::args().skip(1);
    let (path, tokens, reference, family, _mode) = (
        arguments.next().ok_or("model")?,
        arguments.next().ok_or("tokens")?,
        arguments.next().ok_or("reference")?,
        arguments.next().ok_or("family")?,
        arguments.next().unwrap_or_else(|| "mean".into()),
    );
    let mut file = GgufFile::open(&path)?;
    let prefix = if family == "llama" { "llama" } else { "qwen3" };
    let u = |key: &str| -> Result<u32, Box<dyn std::error::Error>> {
        Ok(u32::try_from(file.unsigned(&format!("{prefix}.{key}"))?)?)
    };
    let head_dim = u("attention.key_length")?;
    let layer = LayerGeometry {
        q_heads: u("attention.head_count")?,
        kv_heads: u("attention.head_count_kv")?,
        head_dim,
        radius: tenta_backend_nvidia::emitter::kernels::encoder_attention::NO_RADIUS,
        rope: 0,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    let shape = EncoderShape {
        layers: u("block_count")? as usize,
        hidden: u("embedding_length")?,
        feed_forward: u("feed_forward_length")?,
        eps: file.float(&format!("{prefix}.attention.layer_norm_rms_epsilon"))?,
        vocabulary: u32::try_from(file.tensors["token_embd.weight"].dims[1])?,
        max_rows: 8192,
        max_positions: 8192,
        bidirectional: family == "llama",
        head_norms: family != "llama",
        adjacent_rotary: family == "llama",
        rope_divisors: file.tensors.contains_key("rope_freqs.weight"),
        tied_head: false,
        geometry: vec![layer; u("block_count")? as usize],
        ropes: vec![RopeKind {
            base: file.float(&format!("{prefix}.rope.freq_base"))?,
        }],
        gemma: None,
    };
    tenta_backend_nvidia::diagnostics::kernel_profile();
    let card = Driver::load()?.open(0)?;
    let mut engine = NvidiaEncoderEngine::from_source(
        &card,
        &shape,
        &mut GgufSource(&mut file),
        if std::env::args().any(|a| a == "--int8") {
            Activation::Q8Blocks
        } else {
            Activation::Half
        },
        EncoderAttention::Half,
    )?;
    let _ = (&tokens, &reference);
    for count in [5usize, 70, 200, 330, 565] {
        let ids: Vec<u32> = (0..count).map(|i| 1000 + (i as u32 * 37) % 5000).collect();
        for _ in 0..3 {
            engine.mean_hidden(&ids)?;
        }
        tenta_backend_nvidia::driver::profile::reset();
        let started = std::time::Instant::now();
        for _ in 0..20 {
            engine.mean_hidden(&ids)?;
        }
        let wall = started.elapsed().as_secs_f64() / 20.0 * 1e3;
        let report = tenta_backend_nvidia::driver::profile::report()?;
        let total: f64 = report.iter().map(|r| r.2).sum::<f64>() / 20.0;
        let launches: u64 = report.iter().map(|r| r.1).sum::<u64>() / 20;
        println!(
            "{count} tokens: wall {wall:.2} ms, GPU kernel time {total:.2} ms, {launches} launches"
        );
        for (name, n, ms) in report.iter().take(8) {
            println!(
                "   {:7.2} ms/encode  {:5} launches  {name}",
                ms / 20.0,
                n / 20
            );
        }
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
