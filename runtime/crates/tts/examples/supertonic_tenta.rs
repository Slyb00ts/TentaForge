// =============================================================================
// File: supertonic_tenta.rs
// Description: Runs the host pipeline of `tenta_tts::supertonic` against the four real Supertonic-3 graphs by calling `tenta run --tensors` for every graph call (one process a call; a diagnostic, not the serving path).
// Example: cargo run -p tenta-tts --example supertonic_tenta -- target/debug/tenta nvidia <bundle dir> <style.json> "Hello." out.wav [seed]
// =============================================================================

use std::path::{Path, PathBuf};
use std::process::Command;
use tenta_tts::TtsRefusal;
use tenta_tts::supertonic::{
    CallShape, Graph, GraphRunner, SAMPLE_RATE, SynthesisOptions, Tensor, UnicodeIndexer,
    VoiceStyle, synthesize, tensor_frame,
};

/// The ADR-0045 dtype codes of the two element types a Supertonic call carries.
struct TentaRunner {
    tenta: PathBuf,
    backend: String,
    bundle: PathBuf,
    work: PathBuf,
    calls: usize,
}

fn word(bytes: &[u8], at: usize) -> Option<u32> {
    bytes
        .get(at..at + 4)
        .and_then(|b| <[u8; 4]>::try_from(b).ok())
        .map(u32::from_le_bytes)
}

/// The first tensor of an answer frame, as floats.
fn first_floats(bytes: &[u8]) -> Option<Vec<f32>> {
    let name = word(bytes, 16)? as usize;
    let mut at = (20 + name).div_ceil(8) * 8;
    let count = word(bytes, at)? as usize;
    at += 8;
    if count == 0 {
        return None;
    }
    let length =
        u64::from_le_bytes(<[u8; 8]>::try_from(bytes.get(at + 80..at + 88)?).ok()?) as usize;
    let payload = (at + 88 * count).div_ceil(8) * 8;
    Some(
        bytes
            .get(payload..payload + length)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
    )
}

impl GraphRunner for TentaRunner {
    fn run(
        &mut self,
        graph: Graph,
        shape: CallShape,
        inputs: &[Tensor],
    ) -> Result<Vec<f32>, TtsRefusal> {
        let (text, bucket) = (shape.text, shape.latent);
        let (file, symbols) = match graph {
            Graph::DurationPredictor => (
                "duration_predictor",
                format!("batch_size=1+text_length={text}"),
            ),
            Graph::TextEncoder => ("text_encoder", format!("batch_size=1+text_length={text}")),
            Graph::VectorEstimator => (
                "vector_estimator",
                format!("batch_size=1+text_length={text}+latent_length={bucket}"),
            ),
            Graph::Vocoder => ("vocoder", format!("batch_size=1+latent_length={bucket}")),
        };
        self.calls += 1;
        let input = self.work.join(format!("call{}.in", self.calls));
        let output = self.work.join(format!("call{}.out", self.calls));
        std::fs::write(&input, tensor_frame("m", inputs)).map_err(|e| TtsRefusal(e.to_string()))?;
        let model = self.bundle.join("onnx").join(format!("{file}.onnx"));
        let started = std::time::Instant::now();
        let status = Command::new(&self.tenta)
            .arg("--model")
            .arg(format!("m={}", model.display()))
            .arg("--diagnostics")
            .arg(format!("graph-symbols={symbols}"))
            .args(["run", "--backend", &self.backend, "--tensors"])
            .arg(&input)
            .arg("--out")
            .arg(&output)
            .env("LC_ALL", "C.UTF-8")
            .output()
            .map_err(|e| TtsRefusal(e.to_string()))?;
        if !status.status.success() {
            return Err(TtsRefusal(format!(
                "{file}: {}",
                String::from_utf8_lossy(&status.stderr)
            )));
        }
        eprintln!(
            "  {file} (bucket {bucket}): {:.2} s",
            started.elapsed().as_secs_f64()
        );
        let bytes = std::fs::read(&output).map_err(|e| TtsRefusal(e.to_string()))?;
        first_floats(&bytes)
            .ok_or_else(|| TtsRefusal(format!("{file}: an answer without a tensor")))
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [tenta, backend, bundle, style, text, wav, rest @ ..] = args.as_slice() else {
        return Err("usage: supertonic_tenta <tenta> <backend> <bundle dir> <style.json> <text> <out.wav> [seed]".into());
    };
    let seed: u64 = rest.first().map_or(Ok(1234), |s| s.parse())?;
    let min_bucket: usize = rest.get(1).map_or(Ok(0), |s| s.parse())?;
    let bundle = Path::new(bundle);
    let indexer = UnicodeIndexer::parse(&std::fs::read_to_string(
        bundle.join("onnx/unicode_indexer.json"),
    )?)?;
    let style = VoiceStyle::parse(&std::fs::read_to_string(style)?)?;
    let work = std::env::temp_dir().join("supertonic_tenta");
    std::fs::create_dir_all(&work)?;
    let mut runner = TentaRunner {
        tenta: PathBuf::from(tenta),
        backend: backend.clone(),
        bundle: bundle.to_path_buf(),
        work,
        calls: 0,
    };
    let audio = synthesize(
        &mut runner,
        &indexer,
        &style,
        text,
        &SynthesisOptions {
            seed,
            min_bucket,
            ..SynthesisOptions::default()
        },
    )?;
    let peak = audio.samples.iter().fold(0.0_f32, |p, v| p.max(v.abs()));
    let rms = (audio.samples.iter().map(|v| v * v).sum::<f32>()
        / audio.samples.len().max(1) as f32)
        .sqrt();
    println!(
        "{} samples ({:.2} s) from {} latent frames in the {} bucket; peak {peak:.3}, rms {rms:.4}",
        audio.samples.len(),
        audio.samples.len() as f64 / f64::from(SAMPLE_RATE),
        audio.frames,
        audio.bucket
    );
    std::fs::write(
        wav,
        tenta_tts::wav::encode_pcm16(&audio.samples, SAMPLE_RATE),
    )?;
    // the samples as they are, for a comparison that 16 bits would hide
    let raw: Vec<u8> = audio.samples.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(format!("{wav}.f32"), raw)?;
    Ok(())
}
