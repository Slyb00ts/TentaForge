// =============================================================================
// File: encoder_direct.rs
// Description: The whole-input encoder on a canonical encoder GGUF without the serving stack: each `embed N ids` line of a
//              token file (evidence/TF-P02-079/tokens-v2) is run through `mean` or `last` pooling and its cosine to the
//              reference's pooled vector (the `pooled=` hex words of reference-v2*/) is printed. A diagnostic harness.
// Example: cargo run --release -p tenta-backend-nvidia --example encoder_direct -- model.gguf tokens.txt reference.txt llama|qwen3 mean|last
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
    let (path, tokens, reference, family, mode) = (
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
    let reference = std::fs::read_to_string(reference)?;
    for (line, want) in std::fs::read_to_string(tokens)?
        .lines()
        .zip(reference.lines().filter(|l| l.contains("pooled=")))
    {
        let ids: Vec<u32> = line
            .split_whitespace()
            .nth(2)
            .ok_or("ids")?
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        let got = if mode == "mean" {
            engine.mean_hidden(&ids)?
        } else {
            engine.last_hidden(&ids)?
        };
        let pooled: Vec<f32> = want
            .split("pooled=")
            .nth(1)
            .ok_or("pooled")?
            .split(',')
            .map(|h| f32::from_bits(u32::from_str_radix(h, 16).unwrap_or(0)))
            .collect();
        let dot: f64 = got
            .iter()
            .zip(&pooled)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum();
        let (na, nb): (f64, f64) = (
            got.iter()
                .map(|a| f64::from(*a).powi(2))
                .sum::<f64>()
                .sqrt(),
            pooled
                .iter()
                .map(|a| f64::from(*a).powi(2))
                .sum::<f64>()
                .sqrt(),
        );
        println!(
            "{} tokens {}: cosine {:.7} (norms {na:.3} / {nb:.3})",
            line.split_whitespace()
                .take(2)
                .collect::<Vec<_>>()
                .join(" "),
            ids.len(),
            dot / (na * nb)
        );
    }
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn main() {}
