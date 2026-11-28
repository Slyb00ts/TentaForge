// =============================================================================
// File: qwen38-admission.rs
// Description: Admits the frozen Qwen 3.8 27B file and reports the two block layouts it carries, so the structure the native path has to implement is read from the bytes rather than assumed.
// Example: cargo run -p tenta-model-formats --example qwen38-admission
// =============================================================================

use std::collections::BTreeMap;
use std::io;
use tenta_model_formats::{FrozenGguf, FrozenModelProfile, GgufLimits, MetadataValue};
use tenta_model_formats::{FrozenGgufConstruction, FrozenOutcome};

fn model_file() -> &'static str {
    tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf")
}

/// The values the native path is allowed to depend on. Each is read from the file and compared,
/// because a shape taken from a configuration page is not the shape in the payload.
const EXPECTED: &[(&str, u64)] = &[
    ("qwen35.block_count", 64),
    ("qwen35.embedding_length", 5_120),
    ("qwen35.feed_forward_length", 17_408),
    ("qwen35.attention.head_count", 24),
    ("qwen35.attention.head_count_kv", 4),
    ("qwen35.attention.key_length", 256),
    ("qwen35.attention.value_length", 256),
    ("qwen35.rope.dimension_count", 64),
    ("qwen35.full_attention_interval", 4),
    ("qwen35.ssm.conv_kernel", 4),
    ("qwen35.ssm.state_size", 128),
    ("qwen35.ssm.group_count", 16),
    ("qwen35.ssm.time_step_rank", 48),
    ("qwen35.ssm.inner_size", 6_144),
];

fn unsigned(model: &FrozenGguf, key: &str) -> io::Result<u64> {
    match model.document().metadata(key) {
        Some(MetadataValue::Unsigned(value)) => Ok(*value),
        _ => Err(io::Error::other(format!(
            "{key} is missing or not an unsigned value"
        ))),
    }
}

fn main() -> io::Result<()> {
    let mut original = FrozenGgufConstruction::holding(
        model_file().into(),
        FrozenModelProfile::Qwen3827BQ4Km,
        GgufLimits::default(),
    );
    if FrozenGguf::open(&mut original, None).is_err() {
        if let Some(cause) = original.refusal() {
            eprintln!("{cause}");
        }
        return Err(io::Error::other("frozen GGUF open interrupted"));
    }
    let outcome = original.into_ready();
    let FrozenOutcome::Ready(model) = outcome else {
        return Err(io::Error::other("frozen GGUF open incomplete"));
    };
    println!(
        "qwen38_admission tensors={}",
        model.document().tensors().len()
    );

    for (key, expected) in EXPECTED {
        let found = unsigned(&model, key)?;
        if found != *expected {
            return Err(io::Error::other(format!(
                "{key} is {found} where the frozen contract holds {expected}"
            )));
        }
    }
    println!(
        "qwen38_admission metadata=matches_frozen_contract entries={}",
        EXPECTED.len()
    );

    // Which layout each block carries, taken from the tensors that are present rather than from
    // the declared interval, and only then checked against the interval.
    let mut layout: BTreeMap<usize, (bool, bool)> = BTreeMap::new();
    for tensor in model.document().tensors() {
        let Some(rest) = tensor.name.strip_prefix("blk.") else {
            continue;
        };
        let Some((index, suffix)) = rest.split_once('.') else {
            continue;
        };
        let index: usize = index.parse().map_err(|_| io::Error::other("block index"))?;
        let entry = layout.entry(index).or_insert((false, false));
        if suffix == "attn_q.weight" {
            entry.0 = true;
        }
        if suffix == "ssm_conv1d.weight" {
            entry.1 = true;
        }
    }
    let interval = unsigned(&model, "qwen35.full_attention_interval")? as usize;
    let mut attention = Vec::new();
    for (index, (full, recurrent)) in &layout {
        if full == recurrent {
            return Err(io::Error::other(format!(
                "block {index} carries both layouts or neither"
            )));
        }
        if *full {
            attention.push(*index);
        }
    }
    let expected_attention: Vec<usize> = (0..layout.len())
        .filter(|index| (index + 1) % interval == 0)
        .collect();
    println!(
        "qwen38_admission blocks={} full_attention={} recurrent={} attention_blocks={:?}",
        layout.len(),
        attention.len(),
        layout.len() - attention.len(),
        &attention[..attention.len().min(4)],
    );
    if attention != expected_attention {
        return Err(io::Error::other(format!(
            "the blocks carrying full attention are {attention:?}, which is not every {interval}th"
        )));
    }
    println!("qwen38_admission verdict=layout_matches_declared_interval");
    Ok(())
}
