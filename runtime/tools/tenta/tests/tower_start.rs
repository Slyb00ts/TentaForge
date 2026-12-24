// =============================================================================
// File: tower_start.rs
// Description: A server of a text model beside its vision tower starts on this machine's card: both loads from the one
//              plan the options made, the tower attached, and the memory line closed.
// Example: cargo test --release -p tenta --test tower_start -- --ignored
// =============================================================================

#![cfg(all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"))]

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

/// Text models of two engines and their towers, and the cache each is served with.
const PAIRS: [[&str; 3]; 2] = [
    [
        "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        "fp8",
    ],
    [
        "bench/qwen38-27b-Q4_K_M.gguf",
        "bench/mmproj-Qwen3.8-27B-BF16.gguf",
        "f16",
    ],
];
/// The most a card's holding may differ from its named parts.
const GAP: i64 = 1 << 20;

/// What `tenta serve` prints until it is ready, the server ended behind it.
fn started([model, tower, cache]: [&str; 3]) -> String {
    let [model, tower] = [model, tower].map(tenta_test_models::path);
    let mut child = Command::new("sh")
        .args(["-c", "exec \"$0\" \"$@\" 2>&1", env!("CARGO_BIN_EXE_tenta")])
        .args(["serve", "--model", model, "--mmproj", tower])
        .args(["--kv-cache", cache, "--speculation", "off"])
        .args(["--bind", "127.0.0.1:0"])
        .stdout(Stdio::piped())
        .spawn()
        .expect("tenta starts");
    let mut said = String::new();
    for line in BufReader::new(child.stdout.take().expect("stdout")).lines() {
        let line = line.expect("a line of text");
        let ready = line.starts_with("tenta serve ready");
        said.push_str(&line);
        said.push('\n');
        if ready {
            break;
        }
    }
    child.kill().expect("the server ends");
    child.wait().expect("the server has ended");
    said
}

/// **A text model and its tower load from one plan.** The options' plan is the text model's, and the tower's load is sent
/// what `side_load_plan` leaves of it: a word that only a text model runs once stopped every start of NemoChonk Nano with
/// `--mmproj`, and no test saw it. The line of the card's memory closes with both loaded.
///
/// **Mutation.** Send a tower's load the text model's prompt word, or leave its window's buffers to the first picture.
#[test]
#[ignore = "opens the Metal device and loads two whole models, one after the other"]
fn a_text_model_and_its_tower_start_from_one_plan() {
    for pair in PAIRS {
        let said = started(pair);
        assert!(
            said.contains("tenta serve ready") && said.contains("tenta vision_tower attached=true"),
            "{pair:?}:\n{said}"
        );
        let gap = said
            .lines()
            .find(|line| line.contains(" vram_parts "))
            .and_then(|line| {
                line.split_whitespace()
                    .find_map(|word| word.strip_prefix("gap="))
            })
            .and_then(|gap| gap.parse::<i64>().ok())
            .unwrap_or_else(|| panic!("{pair:?}: no memory line:\n{said}"));
        assert!(gap.abs() <= GAP, "{pair:?}: the line is {gap} bytes off");
    }
}
