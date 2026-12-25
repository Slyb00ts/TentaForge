// =============================================================================
// File: tower_start.rs
// Description: A server of a text model beside its vision tower starts on this machine's cards: both loads from the one
//              plan the options made, the tower attached, and the memory line closed.
// Example: cargo test --release -p tenta --test tower_start -- --ignored
// =============================================================================

#![cfg(any(
    all(feature = "apple-gpu", target_os = "macos", target_arch = "aarch64"),
    all(any(feature = "nvidia", feature = "amd"), target_os = "linux")
))]

use std::io::{BufRead, BufReader};
use std::process::{Command, Stdio};

/// Text models of two engines and their towers, and what each is served with.
#[cfg(target_os = "macos")]
const PAIRS: [([&str; 2], &[&str]); 2] = [
    (
        [
            "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
            "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
        ],
        &["--kv-cache", "fp8"],
    ),
    (
        [
            "bench/qwen38-27b-Q4_K_M.gguf",
            "bench/mmproj-Qwen3.8-27B-BF16.gguf",
        ],
        &["--kv-cache", "f16"],
    ),
];
/// NemoChonk Nano whole on a card that shares the machine's memory.
#[cfg(all(target_os = "linux", target_arch = "aarch64"))]
const PAIRS: [([&str; 2], &[&str]); 1] = [(
    [
        "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
        "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    ],
    &["--backend", "nvidia", "--kv-cache", "fp8"],
)];

/// NemoChonk Nano as a tensor pair on two cards of 32 GB, its tower on the second.
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const AMD_PAIRS: [([&str; 2], &[&str]); 1] = [(
    [
        "whole/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf",
        "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    ],
    &[
        "--backend",
        "amd",
        "--devices",
        "0,1",
        "--span",
        "tensor",
        "--kv-cache",
        "fp8",
    ],
)];

/// NemoChonk Nano cut by its layers over three cards of 24 GB, its tower on the first.
#[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
const PAIRS: [([&str; 2], &[&str]); 1] = [(
    [
        "whole/NemoChonk-Nano-95B-A7B-Preview-UD-Q3_K_XL.gguf",
        "whole/mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf",
    ],
    &[
        "--backend",
        "nvidia",
        "--devices",
        "0,1,2",
        "--kv-cache",
        "fp8",
    ],
)];
/// How far a card's holding may lie from its named parts, below and above. Over CUDA the driver takes a part of its price only
/// behind the load, and a buffer is priced in steps of 2 MiB. A card that holds more than its parts refuses its start, because
/// the pool fills the tightest card.
const GAP: std::ops::RangeInclusive<i64> = if cfg!(target_os = "macos") {
    -(1 << 20)..=1 << 20
} else {
    -(24 << 20)..=0
};

/// What `tenta serve` prints until it is ready, the server ended behind it.
fn started(pair: [&str; 2], options: &[&str]) -> String {
    let [model, tower] = pair.map(tenta_test_models::path);
    let mut child = Command::new("sh")
        .args(["-c", "exec \"$0\" \"$@\" 2>&1", env!("CARGO_BIN_EXE_tenta")])
        .args(["serve", "--model", model, "--mmproj", tower])
        .args(options)
        .args(["--speculation", "off", "--bind", "127.0.0.1:0"])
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
/// `--mmproj`, and no test saw it. The line of every card's memory closes with both loaded.
///
/// **Mutation.** Send a tower's load the text model's prompt word, leave its window's buffers to the first picture, or
/// count the tower on another card than the one it loads on.
#[test]
#[ignore = "opens the machine's cards and loads whole models, one after the other"]
fn a_text_model_and_its_tower_start_from_one_plan() {
    #[cfg(not(all(target_os = "linux", not(target_arch = "aarch64"))))]
    let pairs = PAIRS;
    // the driver of AMD's cards names the machine that has them
    #[cfg(all(target_os = "linux", not(target_arch = "aarch64")))]
    let pairs = if std::path::Path::new("/dev/kfd").exists() {
        AMD_PAIRS
    } else {
        PAIRS
    };
    for (pair, options) in pairs {
        let said = started(pair, options);
        assert!(
            said.contains("tenta serve ready") && said.contains("tenta vision_tower attached=true"),
            "{pair:?}:\n{said}"
        );
        let gaps: Vec<i64> = said
            .lines()
            .filter(|line| line.contains(" vram_parts "))
            // the card without the tower holds more than its parts on AMD's pair, with a tower or without one
            .filter(|line| !options.contains(&"amd") || !line.contains(" tower=0 "))
            .filter_map(|line| {
                line.split_whitespace()
                    .find_map(|word| word.strip_prefix("gap="))
            })
            .filter_map(|gap| gap.parse().ok())
            .collect();
        assert!(!gaps.is_empty(), "{pair:?}: no memory line:\n{said}");
        for gap in gaps {
            assert!(
                GAP.contains(&gap),
                "{pair:?}: a line is {gap} bytes off:\n{said}"
            );
        }
    }
}
