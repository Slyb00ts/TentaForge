// =============================================================================
// File: voxcpm2-oracle.rs
// Description: VoxCPM2's CPU oracle end to end: a text (and an optional reference recording) to a 48 kHz WAV, each patch timed; a diagnostic, never a served figure.
// Example: cargo run --release -p tenta-tts --example voxcpm2-oracle -- <model.gguf> <tokenizer dir> "Dzień dobry." out.wav [seed] [reference.wav]
// =============================================================================

use std::path::Path;
use std::time::Instant;

use tenta_tts::voxcpm2::flow;
use tenta_tts::voxcpm2::layout::{SpeechPrompt, Voice};
use tenta_voxcpm2::oracle::{FlowRequest, Oracle};
use tenta_voxcpm2::tokenize::VoxTokenizer;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [model, tokenizer, text, out, rest @ ..] = args.as_slice() else {
        return Err(
            "usage: <model.gguf> <tokenizer dir> <text> <out.wav> [seed] [reference.wav]".into(),
        );
    };
    let seed: u64 = rest.first().map_or(Ok(1), |s| s.parse())?;
    let started = Instant::now();
    let oracle = Oracle::load(Path::new(model)).map_err(|e| e.to_string())?;
    let directory = Path::new(tokenizer);
    let vox = VoxTokenizer::open(
        &std::fs::read(directory.join("tokenizer.json"))?,
        &std::fs::read(directory.join("tokenizer_config.json"))?,
    )
    .map_err(|e| e.to_string())?;
    eprintln!("loaded in {:.2} s", started.elapsed().as_secs_f64());
    let ids = vox.encode(text).map_err(|e| e.to_string())?;
    eprintln!("tokens {ids:?}");
    let shape = &oracle.shape;
    let voice = match rest.get(1) {
        Some(path) => {
            let samples =
                tenta_voxcpm2::reference_16k(&std::fs::read(path)?).map_err(|e| e.to_string())?;
            Voice::Reference(oracle.encode_reference(&samples, false))
        }
        None => Voice::None,
    };
    let prompt = SpeechPrompt::build(&ids, &voice, shape.special, shape.patch_values());
    let request = FlowRequest {
        seed,
        cfg: flow::DEFAULT_CFG,
        steps: flow::DEFAULT_STEPS,
        min_patches: flow::DEFAULT_MIN_PATCHES,
        max_patches: flow::max_patches(ids.len(), 2000),
    };
    let begun = Instant::now();
    let mut seat = oracle
        .prefill(&prompt, &request)
        .map_err(|e| e.to_string())?;
    eprintln!(
        "prefill of {} positions in {:.2} s",
        prompt.positions.len(),
        begun.elapsed().as_secs_f64()
    );
    let mut samples = Vec::new();
    loop {
        let at = Instant::now();
        let Some(patch) = oracle.step(&mut seat) else {
            break;
        };
        samples.extend_from_slice(&patch.samples);
        eprintln!(
            "patch {:3} in {:.2} s, |latent| {:.3}, stop {}",
            samples.len() / shape.patch_samples() - 1,
            at.elapsed().as_secs_f64(),
            patch.latents.iter().map(|v| v * v).sum::<f32>().sqrt(),
            patch.stop
        );
        if patch.stop {
            break;
        }
    }
    let seconds = samples.len() as f64 / f64::from(shape.out_rate);
    let spent = begun.elapsed().as_secs_f64();
    eprintln!(
        "{seconds:.2} s of audio in {spent:.2} s, real-time factor {:.2}",
        spent / seconds.max(1e-9)
    );
    std::fs::write(out, tenta_tts::wav::encode_pcm16(&samples, shape.out_rate))?;
    Ok(())
}
