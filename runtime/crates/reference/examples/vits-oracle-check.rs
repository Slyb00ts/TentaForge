// =============================================================================
// File: vits-oracle-check.rs
// Description: Runs the reference VITS on the frozen onnxruntime cases (zero noise) and prints the largest sample difference of each.
// Example: cargo run --release -p tenta-reference --example vits-oracle-check -- en_US-lessac-low.onnx evidence/TF-P02-082/piper-lessac-low
// =============================================================================

use std::{env, fs, time::Instant};
use tenta_reference::vits::{VitsModel, ZeroNoise};

fn main() {
    let args: Vec<String> = env::args().collect();
    let model = VitsModel::from_onnx(&fs::read(&args[1]).expect("model")).expect("parse");
    let dir = &args[2];
    let cases: serde_like::FrozenCases =
        serde_like::read(&fs::read_to_string(format!("{dir}/cases.json")).expect("cases"));
    for (name, ids, samples) in cases.0 {
        let frozen: Vec<f32> = fs::read(format!("{dir}/ort_{name}.f32"))
            .expect("frozen")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let started = Instant::now();
        let (audio, _) = model
            .infer(&ids, [0.0, 1.0, 0.0], &mut ZeroNoise)
            .expect("infer");
        let seconds = started.elapsed().as_secs_f64();
        let n = audio.len().min(frozen.len());
        let worst = (0..n)
            .map(|i| (audio[i] - frozen[i]).abs())
            .fold(0.0_f32, f32::max);
        println!(
            "VITS {name}: ids {} samples {} (frozen {samples}/{}) max_abs_diff {worst:.3e} cpu {seconds:.2} s",
            ids.len(),
            audio.len(),
            frozen.len()
        );
    }
}

/// A just-enough reader of `cases.json` (name -> ids, samples), no dependency.
mod serde_like {
    pub struct FrozenCases(pub Vec<(String, Vec<usize>, usize)>);
    pub fn read(text: &str) -> FrozenCases {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(at) = rest.find("\"ids\"") {
            let head = &rest[..at];
            let name_end = head.rfind("\": {").expect("name");
            let name_start = head[..name_end].rfind('"').expect("name start") + 1;
            let name = head[name_start..name_end].to_owned();
            let open = rest[at..].find('[').expect("[") + at;
            let close = rest[open..].find(']').expect("]") + open;
            let ids = rest[open + 1..close]
                .split(',')
                .map(|v| v.trim().parse().expect("id"))
                .collect();
            let samples_at = rest[close..].find("\"samples\":").expect("samples") + close + 10;
            let end = rest[samples_at..].find(',').expect(",") + samples_at;
            let samples = rest[samples_at..end].trim().parse().expect("n");
            out.push((name, ids, samples));
            rest = &rest[end..];
        }
        FrozenCases(out)
    }
}
