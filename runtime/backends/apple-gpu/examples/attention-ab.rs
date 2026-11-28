// =============================================================================
// File: attention-ab.rs
// Description: Diagnostic paired timing of prefill attention: one threadgroup per query row
//              (attention_f32 of source A) against the row-blocked kernel (attention_prefill_f32
//              of source B), on Qwen 3.8's 24 query heads, 4 key heads and width 256.
// Example: cargo run --release -p tenta-backend-apple-gpu --features apple-gpu --example attention-ab -- base.metal candidate.metal 512 0
// =============================================================================
//! **Diagnostic, not a gate result.** Both kernels run in alternating pairs on identical buffers in
//! one process; the answer is the median and quartiles of the per-pair time ratio A/B, and the
//! largest relative difference between their outputs.

use std::process::ExitCode;

use tenta_backend_apple_gpu::device::{
    MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline,
};

const PAIRS: usize = 31;
const WARMUP_PAIRS: usize = 3;
const TIMED_QUERY_HEADS: u32 = 24;
const TIMED_KV_HEADS: u32 = 4;
const TIMED_WIDTH: u32 = 256;
/// `PREFILL_ROWS` in the kernel source.
const PREFILL_ROWS: u32 = 8;

fn main() -> ExitCode {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match run(&arguments) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("attention-ab: {error}");
            ExitCode::FAILURE
        }
    }
}

fn run(arguments: &[String]) -> Result<(), String> {
    let [base, candidate, tokens, history] = arguments else {
        return Err("usage: attention-ab BASE.metal CANDIDATE.metal TOKENS HISTORY".into());
    };
    let tokens: u32 = tokens.parse().map_err(|_| "TOKENS is a number")?;
    let history: u32 = history.parse().map_err(|_| "HISTORY is a number")?;
    let device = MetalDevice::open_default().map_err(|error| error.to_string())?;
    let compile = |path: &String, name: &str| -> Result<MetalPipeline, String> {
        let source = std::fs::read_to_string(path).map_err(|error| format!("{path}: {error}"))?;
        let library = device.compile(&source).map_err(|error| error.to_string())?;
        device
            .pipeline(&library, name)
            .map_err(|error| error.to_string())
    };
    let pipelines = [
        compile(base, "attention_f32")?,
        compile(candidate, "attention_prefill_f32")?,
    ];

    let filled = |elements: usize, seed: usize| -> Result<MetalBuffer, String> {
        let mut buffer = device
            .allocate(elements * 4)
            .map_err(|error| error.to_string())?;
        for (index, word) in buffer
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .enumerate()
        {
            let value = (((index * 7 + seed) % 29) as f32 / 29.0 - 0.5) * 2.0;
            word.copy_from_slice(&value.to_le_bytes());
        }
        Ok(buffer)
    };
    let positions = (history + tokens) as usize;
    let query = filled((tokens * TIMED_QUERY_HEADS * TIMED_WIDTH) as usize, 1)?;
    let keys = filled(positions * (TIMED_KV_HEADS * TIMED_WIDTH) as usize, 2)?;
    let values = filled(positions * (TIMED_KV_HEADS * TIMED_WIDTH) as usize, 3)?;
    let output_bytes = (tokens * TIMED_QUERY_HEADS * TIMED_WIDTH) as usize * 4;
    let mut outputs = [
        device
            .allocate(output_bytes)
            .map_err(|error| error.to_string())?,
        device
            .allocate(output_bytes)
            .map_err(|error| error.to_string())?,
    ];
    let scale = 1.0f32 / (TIMED_WIDTH as f32).sqrt();
    let words: Vec<u8> = [
        TIMED_QUERY_HEADS,
        TIMED_KV_HEADS,
        TIMED_WIDTH,
        history,
        scale.to_bits(),
        tokens,
    ]
    .iter()
    .flat_map(|word| word.to_le_bytes())
    .collect();

    let mut seconds = [Vec::with_capacity(PAIRS), Vec::with_capacity(PAIRS)];
    for pair in 0..WARMUP_PAIRS + PAIRS {
        let order = if pair % 2 == 0 { [0, 1] } else { [1, 0] };
        for which in order {
            let grid = if which == 0 {
                [TIMED_QUERY_HEADS as usize, tokens as usize, 1]
            } else {
                [
                    TIMED_QUERY_HEADS as usize,
                    tokens.div_ceil(PREFILL_ROWS) as usize,
                    1,
                ]
            };
            // SAFETY: both kernels read query, keys and values for `tokens` rows after `history`
            // positions and write `tokens` output rows; the buffers are sized for exactly that,
            // and the parameter words are the kernels' `AttentionParams`.
            #[allow(unsafe_code)]
            let dispatch = unsafe {
                MetalDispatch::unchecked(
                    &pipelines[which],
                    vec![
                        MetalBinding::Read(&query),
                        MetalBinding::Read(&keys),
                        MetalBinding::Read(&values),
                        MetalBinding::Write(&mut outputs[which]),
                        MetalBinding::Inline(words.clone()),
                    ],
                    grid,
                    [256, 1, 1],
                )
            };
            let report = device.run(&[dispatch]).map_err(|error| error.to_string())?;
            if pair >= WARMUP_PAIRS {
                seconds[which].push(report.gpu_seconds);
            }
        }
    }
    let largest = outputs[0]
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
        "attention tokens={tokens} history={history} median_a_ms={:.2} median_b_ms={:.2} \
         ratio_a_over_b_median={:.3} ratio_p25={:.3} ratio_p75={:.3} max_relative_output_difference={:.2e} \
         label=diagnostic",
        median(&seconds[0]) * 1e3,
        median(&seconds[1]) * 1e3,
        ratios[ratios.len() / 2],
        ratios[ratios.len() / 4],
        ratios[ratios.len() * 3 / 4],
        largest,
    );
    Ok(())
}
