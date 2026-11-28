// =============================================================================
// File: qwen4-exp-teacher-forced.rs
// Description: The f32 oracle of Qwen3.8-Flash-Next over its converted file, teacher-forced (TF-P02-138 F3b, quality comparison A): each prompt's logits at every position and each layer's chosen experts, under one or more rules for the experts' inputs (f32, w4a8, w4a4) in one walk, a layer at a time, written as little-endian f32 rows (`oracle-<rule>-<prompt>.f32`) and u32 expert ids (`routes-<rule>-<prompt>.u32`, layer-major, top-k ids a position).
// Example: cargo run --release -p tenta-reference --example qwen4-exp-teacher-forced -- config.json frozen.gguf table.gguf prompts.txt out/ f32,w4a8,w4a4
// =============================================================================

use std::io::Write;
use std::path::Path;

use tenta_reference::qwen4_exp::{ExpertActivations, Qwen4ExpConfig, teacher_forced_runs};
use tenta_reference::qwen4_exp_stream::ConvertedFlashNext;
use tenta_reference::safetensors::Json;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let arguments: Vec<String> = std::env::args().collect();
    let (config, frozen, table, prompts, out, rules) = match arguments.as_slice() {
        [_, config, frozen, table, prompts, out] => (config, frozen, table, prompts, out, "f32"),
        [_, config, frozen, table, prompts, out, rules] => {
            (config, frozen, table, prompts, out, rules.as_str())
        }
        _ => {
            return Err(
                "usage: qwen4-exp-teacher-forced config.json frozen.gguf table.gguf prompts.txt \
                        out-dir [f32,w4a8,w4a4]"
                    .into(),
            );
        }
    };
    let rules = rules
        .split(',')
        .map(|name| {
            ExpertActivations::named(name)
                .ok_or_else(|| format!("expert activations {name:?}: f32, w4a8 or w4a4"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let config = Qwen4ExpConfig::from_json(&Json::parse(&std::fs::read_to_string(config)?)?)?;
    let store = ConvertedFlashNext::open(
        Path::new(frozen),
        Path::new(table),
        config.hidden,
        config.expert_width,
    )?;
    let sequences: Vec<Vec<u32>> = std::fs::read_to_string(prompts)?
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.split_whitespace()
                .map(str::parse)
                .collect::<Result<_, _>>()
        })
        .collect::<Result<_, _>>()?;
    let started = std::time::Instant::now();
    let runs = teacher_forced_runs(&config, &store, &sequences, &rules, &mut |layer| {
        println!(
            "oracle layer={layer} seconds={:.1}",
            started.elapsed().as_secs_f64()
        );
    })?;
    std::fs::create_dir_all(out)?;
    for run in &runs {
        let name = run.activations.name();
        let mut file = std::io::BufWriter::new(std::fs::File::create(
            Path::new(out).join(format!("oracle-{name}-{}.f32", run.sequence)),
        )?);
        for row in &run.logits {
            for value in row {
                file.write_all(&value.to_le_bytes())?;
            }
        }
        file.flush()?;
        let mut file = std::io::BufWriter::new(std::fs::File::create(
            Path::new(out).join(format!("routes-{name}-{}.u32", run.sequence)),
        )?);
        for layer in &run.routes {
            for experts in layer {
                for expert in experts {
                    file.write_all(&expert.to_le_bytes())?;
                }
            }
        }
        file.flush()?;
    }
    println!(
        "oracle runs={} positions={} seconds={:.1}",
        runs.len(),
        runs.iter().map(|run| run.logits.len()).sum::<usize>(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
