// =============================================================================
// File: muse_glimmer_oracle.rs
// Description: The Muse Glimmer f32 oracle on the real Muse Glimmer 1.5 30B releases: the UD-Q4_K_XL GGUF's greedy
//              continuation of a short prompt, llama.cpp's on the same file, and the goldens of three chat prompts on
//              the BF16 release and the GGUF (each step's token and its eight highest logits).
// Example: cargo test --release -p tenta-reference --test muse_glimmer_oracle -- --ignored --nocapture
// =============================================================================

//! **The goldens** (`evidence/TF-P02-141/muse-glimmer-oracle-goldens.txt`) are what a backend's port is checked
//! against: on the GGUF it serves, its greedy tokens beside the oracle's and its logits within the oracle bound of
//! its products; on the BF16 release, how far a quantized release's answer stands from the model's own. Each line is
//! `<release> <prompt> <step> <token> <id>:<logit> ...` (the eight highest capped logits, highest first, to six
//! significant digits), step 0 the prompt's last position. The prompts are the release's chat template over one user
//! turn (`transformers` 5.26, `current_date=None`, `reasoning_effort="low"`): a capital, a Polish poem, a Python
//! function; they share the template's 135-token system turn.

use std::fmt::Write as _;
use std::path::Path;
use std::time::Instant;

use tenta_reference::gguf::ReferenceGguf;
use tenta_reference::muse_glimmer::MuseGlimmerModel;
use tenta_reference::safetensors::ReferenceSafetensors;

/// The UD-Q4_K_XL release (unsloth, revision `2f2d818a542e31d00203291df69713c8fbbf11bf`, 15,686,273,120 bytes).
fn gguf_file() -> &'static str {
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

/// **The greedy continuation**, ` Paris. The capital of France is Paris`: llama.cpp 8f3abefc's on the same file
/// (`llama-completion --temp 0 -n 8`) is the same text, token for token.
const GREEDY: [u32; 8] = [13_796, 26, 589, 7963, 323, 11_698, 373, 13_796];

/// The template's system turn, which every chat prompt begins with.
const SYSTEM: [u32; 135] = [
    200_000, 200_022, 15_651, 200_023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29_328, 618,
    24_227, 101_712, 17_553, 71_234, 368, 111_198, 67_059, 38, 220, 837, 34, 25, 2974, 25, 1675,
    1574, 34_956, 300, 9762, 38, 220, 36, 1574, 7533, 290, 10_116, 41_712, 393, 1789, 3623, 4568,
    25, 392, 2540, 1217, 1566, 35_538, 341, 7935, 14_479, 335, 25, 392, 13_929, 811, 1217, 1941,
    130_639, 26_001, 18_870, 2467, 290, 43_910, 917, 6639, 6050, 24, 4414, 12_485, 4298, 328, 290,
    1941, 3020, 537, 1867, 7935, 13_915, 335, 25, 392, 1556, 1217, 12_485, 511, 1352, 290, 43_910,
    4651, 24, 2203, 486, 262, 13_544, 3495, 537, 113_026, 4097, 511, 110_118, 393, 290, 46_103,
    22_383, 39, 641, 702, 1161, 393, 853, 55_985, 18_870, 537, 10_453, 20_276, 1574, 15, 14_757,
    73_965, 38, 392, 2540, 706, 392, 13_929, 811, 706, 392, 1556, 4205, 200_008,
];

/// Each prompt's user turn after [`SYSTEM`], its generation prompt included.
const TURNS: [&[u32]; 3] = [
    &[
        200_022, 1556, 200_023, 3668, 373, 290, 7963, 323, 11_698, 43, 200_008, 200_022, 140_680,
    ],
    &[
        200_022, 1556, 200_023, 98_695, 23_206, 67_502, 96, 2625, 306, 16_208, 102, 289, 6148,
        10_555, 26, 200_008, 200_022, 140_680,
    ],
    &[
        200_022, 1556, 200_023, 10_064, 262, 13_940, 1023, 511, 23_766, 264, 262, 1768, 26,
        200_008, 200_022, 140_680,
    ],
];

/// Greedy steps after each prompt.
const STEPS: usize = 32;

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

/// Every golden line of `release`: each prompt fed whole, then [`STEPS`] greedy tokens one at a time.
fn goldens(release: &str, model: &MuseGlimmerModel) -> Vec<String> {
    let mut lines = Vec::new();
    for (prompt, turn) in TURNS.iter().enumerate() {
        let start = Instant::now();
        let tokens: Vec<u32> = SYSTEM.iter().chain(turn.iter()).copied().collect();
        let mut session = model.session();
        let mut logits = session
            .feed(model, &tokens)
            .expect("the prompt")
            .pop()
            .expect("a step")
            .logits;
        for step in 0..=STEPS {
            lines.push(line(release, prompt, step, &logits));
            if step < STEPS {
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

#[test]
#[ignore = "reads the 15.7 GB GGUF and runs the 30B model on the CPU oracle; run with --ignored --release"]
fn the_oracle_continues_a_prompt_on_the_gguf() {
    let start = Instant::now();
    let file = ReferenceGguf::open(gguf_file()).expect("the GGUF");
    let model = MuseGlimmerModel::load_gguf(&file).expect("the model");
    eprintln!("loaded in {:.1} s", start.elapsed().as_secs_f64());
    let mut session = model.session();
    let steps = session.feed(&model, &PROMPT).expect("the prompt");
    let mut token = argmax(&steps.last().expect("a step").logits);
    let mut picked = vec![token];
    for _ in 1..8 {
        let step = session.feed(&model, &[token]).expect("a step");
        token = argmax(&step[0].logits);
        picked.push(token);
    }
    eprintln!(
        "greedy {picked:?} after {:.1} s",
        start.elapsed().as_secs_f64()
    );
    assert_eq!(picked, GREEDY);
}

/// **The GGUF's goldens.**
#[test]
#[ignore = "reads the 15.7 GB GGUF and runs three prompts on the CPU oracle; run with --ignored --release"]
fn the_ggufs_goldens_hold() {
    let file = ReferenceGguf::open(gguf_file()).expect("the GGUF");
    let model = MuseGlimmerModel::load_gguf(&file).expect("the model");
    hold("ud-q4_k_xl", &goldens("ud-q4_k_xl", &model));
}

/// **The BF16 release's goldens** (about 62 GB of host memory: every matrix held as its BF16 words).
#[test]
#[ignore = "reads the 61 GB BF16 release and runs three prompts on the CPU oracle; run with --ignored --release"]
fn the_bf16_releases_goldens_hold() {
    let file = ReferenceSafetensors::open(Path::new(release_directory())).expect("the release");
    let model = MuseGlimmerModel::load(&file).expect("the model");
    hold("bf16", &goldens("bf16", &model));
}
