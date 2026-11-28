// =============================================================================
// File: vits_tests.rs
// Description: The Piper VITS voice on Metal against the frozen onnxruntime outputs (zero noise): sample difference and speed.
// Example: cargo test --release -p tenta-backend-apple-gpu --features apple-gpu vits_matches_frozen_ort -- --ignored --nocapture
// =============================================================================

use std::time::Instant;

use crate::device::MetalDevice;
use crate::vits::VitsVoice;
use tenta_tts::weights::PiperWeights;

fn home(path: &str) -> String {
    format!("{}/{path}", std::env::var("HOME").unwrap_or_default())
}

/// `cases.json` is small and flat: name, ids, samples.
fn read_cases(text: &str) -> Vec<(String, Vec<usize>, usize)> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(at) = rest.find("\"ids\"") {
        let head = &rest[..at];
        let name_end = head.rfind("\": {").unwrap_or(0);
        let name_start = head[..name_end].rfind('"').map_or(0, |i| i + 1);
        let name = head[name_start..name_end].to_owned();
        let open = rest[at..].find('[').map_or(0, |i| i + at);
        let close = rest[open..].find(']').map_or(0, |i| i + open);
        let ids = rest[open + 1..close]
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let samples_at = rest[close..]
            .find("\"samples\":")
            .map_or(0, |i| i + close + 10);
        let end = rest[samples_at..].find(',').map_or(0, |i| i + samples_at);
        out.push((name, ids, rest[samples_at..end].trim().parse().unwrap_or(0)));
        rest = &rest[end..];
    }
    out
}

#[test]
#[ignore = "needs the Piper voice file and a Metal device"]
fn vits_matches_frozen_ort() {
    let model = home("models/tts/en_US-lessac-low.onnx");
    let dir = format!(
        "{}/../../../evidence/TF-P02-082/piper-lessac-low",
        env!("CARGO_MANIFEST_DIR")
    );
    let weights =
        PiperWeights::from_onnx(&std::fs::read(&model).expect("voice file")).expect("weights");
    let device = MetalDevice::open_default().expect("device");
    let started = Instant::now();
    let mut voice = VitsVoice::new(&device, &weights).expect("voice");
    println!("VITSLOAD {:.2} s", started.elapsed().as_secs_f64());
    let cases = read_cases(&std::fs::read_to_string(format!("{dir}/cases.json")).expect("cases"));
    assert!(!cases.is_empty());
    for (name, ids, samples) in cases {
        let frozen: Vec<f32> = std::fs::read(format!("{dir}/ort_{name}.f32"))
            .expect("frozen")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        // Zero noise: the draws are multiplied by zero scales.
        for run in 0..3 {
            let started = Instant::now();
            let (audio, gpu) = voice
                .synthesize(&device, &ids, [0.0, 1.0, 0.0], 7, 64)
                .expect("synthesize");
            let wall = started.elapsed().as_secs_f64();
            assert_eq!(
                audio.len(),
                frozen.len(),
                "{name}: {samples} samples frozen"
            );
            let worst = audio
                .iter()
                .zip(&frozen)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            let seconds = audio.len() as f64 / 16_000.0;
            println!(
                "VITS {name} run {run}: ids {} audio {seconds:.2} s max_abs_diff {worst:.3e} wall {wall:.3} s gpu {gpu:.3} s rtf {:.4} ({:.0}x real time)",
                ids.len(),
                wall / seconds,
                seconds / wall
            );
            assert!(worst < 2.0e-3, "{name}: difference {worst}");
        }
    }
}
