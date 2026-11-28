// =============================================================================
// File: delta-ab.rs
// Description: Diagnostic paired timing of the gated delta rule: source A's gated_delta_f32 with
//              one thread per value column against source B's with four, on Qwen 3.8's 16 key
//              heads, 48 value heads and width 128.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example delta-ab -- base.metal candidate.metal 512
// =============================================================================
//! **Diagnostic, not a gate result.** Both kernels first run once from identical states, and their
//! outputs are compared; then they run in alternating pairs, each on its own state, and the answer
//! is the median and quartiles of the per-pair time ratio A/B.

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline,
};

const PAIRS: usize = 31;
const TIMED_KEY_HEADS: u32 = 16;
const TIMED_VALUE_HEADS: u32 = 48;
const TIMED_STATE_WIDTH: u32 = 128;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("delta-ab: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), String> {
    let [base, candidate, tokens] = arguments else {
        return Err("usage: delta-ab BASE.metal CANDIDATE.metal TOKENS".into());
    };
    let tokens: u32 = tokens.parse().map_err(|_| "TOKENS is a number")?;
    let device = MetalDevice::open_default().map_err(|error| error.to_string())?;
    let compile = |path: &String| -> Result<MetalPipeline, String> {
        let source = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
        let library = device.compile(&source).map_err(|error| error.to_string())?;
        device
            .pipeline(&library, "gated_delta_f32")
            .map_err(|error| error.to_string())
    };
    let pipelines = [compile(base)?, compile(candidate)?];
    let threads = [TIMED_STATE_WIDTH as usize, TIMED_STATE_WIDTH as usize * 4];

    let (width, value_heads) = (TIMED_STATE_WIDTH as usize, TIMED_VALUE_HEADS as usize);
    let channels = (2 * TIMED_KEY_HEADS + TIMED_VALUE_HEADS) as usize * width;
    let filled = |values: &[f32]| -> Result<MetalBuffer, String> {
        let mut buffer = device
            .allocate(values.len() * 4)
            .map_err(|error| error.to_string())?;
        for (word, value) in buffer
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(values)
        {
            word.copy_from_slice(&value.to_le_bytes());
        }
        Ok(buffer)
    };
    let pattern = |count: usize, seed: usize, scale: f32| -> Vec<f32> {
        (0..count)
            .map(|index| (((index * 13 + seed) % 31) as f32 / 31.0 - 0.5) * scale)
            .collect()
    };
    let mixed = filled(&pattern(tokens as usize * channels, 1, 0.2))?;
    let alpha = filled(&pattern(tokens as usize * value_heads, 2, 4.0))?;
    let beta = filled(&pattern(tokens as usize * value_heads, 3, 4.0))?;
    let dt_bias = filled(&pattern(value_heads, 4, 1.0))?;
    let decay_scale = filled(&vec![-0.5f32; value_heads])?;
    let initial = pattern(value_heads * width * width, 5, 0.5);
    let mut states = [filled(&initial)?, filled(&initial)?];
    let output_bytes = tokens as usize * value_heads * width * 4;
    let mut outputs = [
        device
            .allocate(output_bytes)
            .map_err(|error| error.to_string())?,
        device
            .allocate(output_bytes)
            .map_err(|error| error.to_string())?,
    ];
    let words: Vec<u8> = [
        tokens,
        TIMED_KEY_HEADS,
        TIMED_VALUE_HEADS,
        TIMED_STATE_WIDTH,
        (1.0f32 / (TIMED_STATE_WIDTH as f32).sqrt()).to_bits(),
    ]
    .iter()
    .flat_map(|word| word.to_le_bytes())
    .collect();

    let mut seconds = [Vec::with_capacity(PAIRS), Vec::with_capacity(PAIRS)];
    let mut largest = 0.0f32;
    for pair in 0..=PAIRS {
        let order = if pair % 2 == 0 { [0, 1] } else { [1, 0] };
        for which in order {
            let (state, output) = (&mut states[which], &mut outputs[which]);
            // SAFETY: both kernels read `tokens` rows of the mixed, alpha and beta buffers and
            // the per-head parameters, update `value_heads` states of width × width and write
            // `tokens` × `value_heads` × width outputs: the buffers are sized for exactly that.
            #[allow(unsafe_code)]
            let dispatch = unsafe {
                MetalDispatch::unchecked(
                    &pipelines[which],
                    vec![
                        MetalBinding::Read(&mixed),
                        MetalBinding::Read(&alpha),
                        MetalBinding::Read(&beta),
                        MetalBinding::Read(&dt_bias),
                        MetalBinding::Read(&decay_scale),
                        MetalBinding::Write(state),
                        MetalBinding::Write(output),
                        MetalBinding::Inline(words.clone()),
                    ],
                    [value_heads, 1, 1],
                    [threads[which], 1, 1],
                )
            };
            let report = device.run(&[dispatch]).map_err(|error| error.to_string())?;
            if pair > 0 {
                seconds[which].push(report.gpu_seconds);
            }
        }
        if pair == 0 {
            // Both ran once from the same state: compare their outputs before timing.
            largest = outputs[0]
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .zip(outputs[1].as_bytes().as_chunks::<4>().0.iter())
                .map(|(a, b)| {
                    let a = f32::from_le_bytes(*a);
                    let b = f32::from_le_bytes(*b);
                    (a - b).abs() / a.abs().max(1e-6)
                })
                .fold(0.0f32, f32::max);
        }
    }
    let mut ratios: Vec<f64> = seconds[0]
        .iter()
        .zip(&seconds[1])
        .map(|(a, b)| a / b)
        .collect();
    ratios.sort_by(f64::total_cmp);
    let median = |values: &[f64]| {
        let mut sorted = values.to_vec();
        sorted.sort_by(f64::total_cmp);
        sorted[sorted.len() / 2]
    };
    println!(
        "delta tokens={tokens} median_a_ms={:.3} median_b_ms={:.3} ratio_a_over_b_median={:.3} \
         ratio_p25={:.3} ratio_p75={:.3} max_relative_output_difference={largest:.2e} \
         label=diagnostic",
        median(&seconds[0]) * 1e3,
        median(&seconds[1]) * 1e3,
        ratios[ratios.len() / 2],
        ratios[ratios.len() / 4],
        ratios[ratios.len() * 3 / 4],
    );
    Ok(())
}
