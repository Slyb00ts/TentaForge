// =============================================================================
// File: muse_glimmer_oracle.rs
// Description: The Muse Glimmer f32 oracle on the real Muse Glimmer 1.5 30B releases: each GGUF's greedy continuation
//              of a short prompt, llama.cpp's on the same file, and the goldens of three chat prompts on Meta's INT4
//              GGUF, the BF16 release and unsloth's UD-Q4_K_XL GGUF (each step's token and its eight highest logits).
// Example: cargo test --release -p tenta-reference --test muse_glimmer_oracle -- --ignored --nocapture
// =============================================================================

//! **The goldens** (`evidence/TF-P02-141/muse-glimmer-oracle-goldens.txt`) are what a backend's port is checked
//! against. **The reference file is Meta's** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`: the quantization-aware-trained INT4
//! weights stored as `Q4_K` without loss. Five sets:
//!
//! - `int4-q4_k`: Meta's file, exact activations, the golden of a backend's exact road;
//! - `int4-q4_k-int8`: Meta's file under per-token INT8 activations (Meta's recipe, the owner's serving default);
//! - `int4-q4_k-int8-half-kv`: the same with the attention's queries, keys and values read in half precision, what a
//!   device whose attention reads half holds its INT8 road's greedy tokens to;
//! - `ud-q4_k_xl`: unsloth's `UD-Q4_K_XL`, which rounds the same scales again, a second file's check;
//! - `bf16`: the release, the teacher of the quantization-aware training: how far a quantized answer stands from it.
//!
//! On the GGUF a backend serves, its greedy tokens are held beside the oracle's and its logits within the oracle bound
//! of its products. Each line is `<release> <prompt> <step> <token> <id>:<logit> ...` (the eight highest capped logits,
//! highest first, to six decimals), step 0 the prompt's last position. The prompts are the release's chat template over
//! one user turn (`transformers` 5.26, `current_date=None`, `reasoning_effort="low"`): a capital, a Polish poem, a
//! Python function; they share the template's 135-token system turn.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::muse_glimmer::{
    ActivationReading, AttentionOperands, MuseGlimmerModel, ORACLE_STEPS, ORACLE_SYSTEM,
    ORACLE_TURNS, QUALITY_TEXTS,
};
use tenta_reference::safetensors::ReferenceSafetensors;

/// **The reference GGUF**, Meta's INT4 release as `Q4_K` (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, revision
/// `916bf4e6737f6e99751310a7d4c569f21da516aa`, 15,686,273,440 bytes, SHA-256
/// `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`).
fn meta_file() -> &'static str {
    tenta_test_models::path("muse-glimmer/meta-gguf/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf")
}

/// The UD-Q4_K_XL release (unsloth, revision `2f2d818a542e31d00203291df69713c8fbbf11bf`, 15,686,273,120 bytes).
fn unsloth_file() -> &'static str {
    tenta_test_models::path("muse-glimmer/gguf/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf")
}

/// The BF16 release (`meta-models/Muse-Glimmer-1.5-30B`, revision `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa`).
fn release_directory() -> &'static str {
    tenta_test_models::path("muse-glimmer/hf")
}

const GOLDENS: &str =
    include_str!("../../../../evidence/TF-P02-141/muse-glimmer-oracle-goldens.txt");

/// `<|begin_of_text|>The capital of France is`, as the release's `tokenizer.json` encodes it.
const PROMPT: [u32; 6] = [200_000, 954, 7963, 323, 11698, 373];

/// **The greedy continuation**, ` Paris. The capital of France is Paris`, on either GGUF: llama.cpp 8f3abefc's on the
/// same file (`llama-completion --temp 0 -n 8`) is the same text, token for token.
const GREEDY: [u32; 8] = [13_796, 26, 589, 7963, 323, 11_698, 373, 13_796];

/// The gap between a row's two highest logits.
fn margin(row: &[f32]) -> f32 {
    let mut sorted = row.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    sorted[0] - sorted[1]
}

fn argmax(row: &[f32]) -> u32 {
    let best = row
        .iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |best, (i, v)| {
            if *v > best.1 { (i, *v) } else { best }
        });
    u32::try_from(best.0).expect("a vocabulary row")
}

/// One golden line: the release, the prompt, the step, the token picked and the eight highest logits.
fn line(release: &str, prompt: usize, step: usize, logits: &[f32]) -> String {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|a, b| logits[*b].total_cmp(&logits[*a]).then(a.cmp(b)));
    let mut text = format!("{release} {prompt} {step} {}", argmax(logits));
    for id in &order[..8] {
        let _ = write!(text, " {id}:{:.6}", logits[*id]);
    }
    text
}

/// Every golden line of `release`: each prompt fed whole, then [`ORACLE_STEPS`] greedy tokens one at a time.
fn goldens(release: &str, model: &MuseGlimmerModel) -> Vec<String> {
    let mut lines = Vec::new();
    for (prompt, turn) in ORACLE_TURNS.iter().enumerate() {
        let start = Instant::now();
        let tokens: Vec<u32> = ORACLE_SYSTEM.iter().chain(turn.iter()).copied().collect();
        let mut session = model.session();
        let mut logits = session
            .feed(model, &tokens)
            .expect("the prompt")
            .pop()
            .expect("a step")
            .logits;
        for step in 0..=ORACLE_STEPS {
            lines.push(line(release, prompt, step, &logits));
            if step < ORACLE_STEPS {
                logits = session
                    .feed(model, &[argmax(&logits)])
                    .expect("a step")
                    .remove(0)
                    .logits;
            }
        }
        eprintln!(
            "{release} prompt {prompt}: {:.1} s",
            start.elapsed().as_secs_f64()
        );
    }
    lines
}

/// The lines of the golden file that name `release`.
fn golden_lines(release: &str) -> Vec<&'static str> {
    GOLDENS
        .lines()
        .filter(|line| line.split(' ').next() == Some(release))
        .collect()
}

/// Holds `computed` to the golden file: the tokens exactly, each logit within a unit of its sixth digit.
fn hold(release: &str, computed: &[String]) {
    for line in computed {
        println!("{line}");
    }
    let golden = golden_lines(release);
    assert_eq!(golden.len(), computed.len(), "{release}'s golden lines");
    for (golden, computed) in golden.iter().zip(computed) {
        let fields = |text: &str| text.split(' ').map(str::to_owned).collect::<Vec<_>>();
        let (golden, computed) = (fields(golden), fields(computed));
        assert_eq!(golden[..4], computed[..4], "the step's token");
        for (golden, computed) in golden[4..].iter().zip(&computed[4..]) {
            let value = |pair: &str| -> (u32, f64) {
                let (id, logit) = pair.split_once(':').expect("an id and a logit");
                (id.parse().expect("an id"), logit.parse().expect("a logit"))
            };
            let ((golden_id, golden_logit), (id, logit)) = (value(golden), value(computed));
            assert!(
                golden_id == id && (golden_logit - logit).abs() <= 2e-6,
                "{golden} against {computed}"
            );
        }
    }
}

/// Each GGUF's greedy continuation of [`PROMPT`], its products' inputs read as `activations`.
fn continuation(path: &str, activations: ActivationReading) -> Vec<u32> {
    let start = Instant::now();
    let file = ReferenceGguf::open(path).expect("the GGUF");
    let model = MuseGlimmerModel::load_gguf(&file)
        .expect("the model")
        .with_activations(activations);
    let mut session = model.session();
    let steps = session.feed(&model, &PROMPT).expect("the prompt");
    let last = &steps.last().expect("a step").logits;
    let mut token = argmax(last);
    let mut picked = vec![token];
    let mut margins = vec![margin(last)];
    for _ in 1..8 {
        let step = session.feed(&model, &[token]).expect("a step");
        token = argmax(&step[0].logits);
        picked.push(token);
        margins.push(margin(&step[0].logits));
    }
    eprintln!(
        "{path} ({activations:?}): greedy {picked:?}, top-two margins {margins:?}, after {:.1} s",
        start.elapsed().as_secs_f64()
    );
    picked
}

#[test]
#[ignore = "reads both 15.7 GB GGUFs and runs the 30B model on the CPU oracle; run with --ignored --release"]
fn the_oracle_continues_a_prompt_on_each_gguf() {
    assert_eq!(continuation(meta_file(), ActivationReading::Exact), GREEDY);
    assert_eq!(
        continuation(unsloth_file(), ActivationReading::Exact),
        GREEDY
    );
}

/// **Meta's recipe's continuation**, ` Paris. The capital of Italy is Rome`: the reference GGUF under per-token INT8
/// activations (the owner's serving default, 2026-12-19) parts from [`GREEDY`] at its sixth token, where the exact
/// reading's two highest logits stand 0.0175 apart (`France` before `Italy`); INT8's stand 0.112 apart the other way.
const GREEDY_INT8: [u32; 8] = [13_796, 26, 589, 7963, 323, 26_049, 373, 30_827];

/// **Meta's recipe continues as frozen** ([`GREEDY_INT8`]): a backend serving the INT8 road holds its greedy tokens to
/// these, the exact road's to [`GREEDY`].
#[test]
#[ignore = "reads the 15.7 GB GGUF and runs the 30B model on the CPU oracle; run with --ignored --release"]
fn the_int8_reading_continues_a_prompt_as_frozen() {
    assert_eq!(
        continuation(meta_file(), ActivationReading::Int8PerToken),
        GREEDY_INT8
    );
}

/// **The reference GGUF's goldens.**
#[test]
#[ignore = "reads the 15.7 GB GGUF and runs three prompts on the CPU oracle; run with --ignored --release"]
fn the_reference_ggufs_goldens_hold() {
    let file = ReferenceGguf::open(meta_file()).expect("the GGUF");
    let model = MuseGlimmerModel::load_gguf(&file).expect("the model");
    hold("int4-q4_k", &goldens("int4-q4_k", &model));
}

/// **The reference GGUF's goldens under Meta's recipe** (`int4-q4_k-int8`, [`ActivationReading::Int8PerToken`]): what a backend
/// serving the INT8 road, the owner's default, holds its logits to.
#[test]
#[ignore = "reads the 15.7 GB GGUF and runs three prompts on the CPU oracle; run with --ignored --release"]
fn the_int8_goldens_hold() {
    let file = ReferenceGguf::open(meta_file()).expect("the GGUF");
    let model = MuseGlimmerModel::load_gguf(&file)
        .expect("the model")
        .with_activations(ActivationReading::Int8PerToken);
    hold("int4-q4_k-int8", &goldens("int4-q4_k-int8", &model));
}

/// **The goldens of a device whose attention reads half precision, under Meta's recipe** (`int4-q4_k-int8-half-kv`,
/// [`AttentionOperands::Half`]): a half-precision attention moves the INT8 codes of every product after it, so such a
/// device holds its greedy tokens to these, a token admitted off them only where the golden's top two stand under 1.0
/// apart (the coordinator's ruling of 2026-12-19).
#[test]
#[ignore = "reads the 15.7 GB GGUF and runs three prompts on the CPU oracle; run with --ignored --release"]
fn the_int8_half_attention_goldens_hold() {
    let file = ReferenceGguf::open(meta_file()).expect("the GGUF");
    let model = MuseGlimmerModel::load_gguf(&file)
        .expect("the model")
        .with_activations(ActivationReading::Int8PerToken)
        .with_attention(AttentionOperands::Half);
    hold(
        "int4-q4_k-int8-half-kv",
        &goldens("int4-q4_k-int8-half-kv", &model),
    );
}

/// **The second GGUF's goldens**, unsloth's.
#[test]
#[ignore = "reads the 15.7 GB GGUF and runs three prompts on the CPU oracle; run with --ignored --release"]
fn the_unsloth_ggufs_goldens_hold() {
    let file = ReferenceGguf::open(unsloth_file()).expect("the GGUF");
    let model = MuseGlimmerModel::load_gguf(&file).expect("the model");
    hold("ud-q4_k_xl", &goldens("ud-q4_k_xl", &model));
}

/// **What the shared INT8 admission answers on each GGUF** (`tenta_quant::q4_k_plane_runs`, ADR-0050 amendment of
/// 2026-12-19, decision 4): every `Q4_K` plane of the file scanned, the planes it admits counted, and the first refusal
/// printed. Meta's file is on the trained grid; unsloth's re-rounds its runs' values but keeps every block one run, so
/// both are admitted whole.
#[test]
#[ignore = "reads both 15.7 GB GGUFs; run with --ignored --release"]
fn the_one_run_rule_on_each_gguf() {
    // (planes of Q4_K, planes admitted, the first refusal)
    let scan = |path: &str| {
        let file = ReferenceGguf::open(path).expect("the GGUF");
        let names: Vec<String> = file.tensor_names().map(str::to_owned).collect();
        let (mut planes, mut admitted, mut first) = (0_usize, 0_usize, None);
        for name in names {
            let tensor = file.tensor(&name).expect("the tensor");
            if tensor.quantization != tenta_reference::gguf::ReferenceQuantization::Q4K {
                continue;
            }
            let (rows, columns) = (
                tensor.rows().expect("rows"),
                tensor.columns().expect("columns"),
            );
            let bytes = file.read_rows(tensor, 0, rows).expect("the plane");
            planes += 1;
            match tenta_quant::q4_k_plane_runs(&bytes, rows, columns) {
                Ok(_) => admitted += 1,
                Err(refusal) => {
                    first.get_or_insert_with(|| format!("{name}: {refusal:?}"));
                }
            }
        }
        println!(
            "one-run {path}: {admitted} of {planes} Q4_K planes admitted; first refusal {first:?}"
        );
        (planes, admitted, first)
    };
    let (planes, admitted, _) = scan(meta_file());
    assert!(planes > 0);
    assert_eq!(admitted, planes, "Meta's file is on the trained grid");
    let (planes, admitted, _) = scan(unsloth_file());
    assert!(planes > 0);
    assert_eq!(
        admitted, planes,
        "unsloth's re-rounded runs are still one run a block"
    );
}
/// **The BF16 release's goldens** (about 62 GB of host memory: every matrix held as its BF16 words).
#[test]
#[ignore = "reads the 61 GB BF16 release and runs three prompts on the CPU oracle; run with --ignored --release"]
fn the_bf16_releases_goldens_hold() {
    let file = ReferenceSafetensors::open(Path::new(release_directory())).expect("the release");
    let model = MuseGlimmerModel::load(&file).expect("the model");
    hold("bf16", &goldens("bf16", &model));
}

/// The mean negative log-likelihood of each text's next token under `model`, the text fed whole (each position's capped
/// logits, the distribution a pick reads).
fn mean_nll(model: &MuseGlimmerModel) -> Vec<f64> {
    QUALITY_TEXTS
        .iter()
        .map(|text| {
            let steps = model.session().feed(model, text).expect("the text");
            let total: f64 = steps
                .iter()
                .zip(&text[1..])
                .map(|(step, next)| {
                    let most = step
                        .logits
                        .iter()
                        .copied()
                        .fold(f32::NEG_INFINITY, f32::max);
                    let sum: f64 = step
                        .logits
                        .iter()
                        .map(|logit| f64::from(logit - most).exp())
                        .sum();
                    f64::from(most) + sum.ln() - f64::from(step.logits[*next as usize])
                })
                .sum();
            total / (text.len() - 1) as f64
        })
        .collect()
}

/// **The oracle's quality figures** (the coordinator's ruling of 2026-12-19): each quality text's mean negative
/// log-likelihood, teacher forced, under the exact reading, Meta's INT8 recipe, and the INT8 recipe with a half-precision
/// attention; a device's INT8 road is judged beside these. Printed, not held: the bound is the coordinator's.
#[test]
#[ignore = "reads the 15.7 GB GGUF and runs three texts three ways on the CPU oracle; run with --ignored --release"]
fn the_quality_texts_mean_nll() {
    let file = ReferenceGguf::open(meta_file()).expect("the GGUF");
    for (name, activations, attention) in [
        ("exact", ActivationReading::Exact, AttentionOperands::Exact),
        (
            "int8",
            ActivationReading::Int8PerToken,
            AttentionOperands::Exact,
        ),
        (
            "int8-half-kv",
            ActivationReading::Int8PerToken,
            AttentionOperands::Half,
        ),
    ] {
        let model = MuseGlimmerModel::load_gguf(&file)
            .expect("the model")
            .with_activations(activations)
            .with_attention(attention);
        let start = Instant::now();
        let nll = mean_nll(&model);
        let mean = nll.iter().sum::<f64>() / nll.len() as f64;
        println!(
            "muse-glimmer quality oracle {name}: mean_nll english={:.5} polish={:.5} python={:.5} mean={mean:.5} ({:.1} s)",
            nll[0],
            nll[1],
            nll[2],
            start.elapsed().as_secs_f64()
        );
    }
}
