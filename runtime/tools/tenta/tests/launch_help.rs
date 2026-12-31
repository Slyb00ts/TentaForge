// =============================================================================
// File: launch_help.rs
// Description: Exercise short launch instructions through the shipped executable.
// Example: cargo test -p tenta --test launch_help
// =============================================================================

use std::process::{Command, Output};

fn launch(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_tenta"))
        .args(args)
        .output()
        .expect("start the CLI")
}

fn page(args: &[&str]) -> String {
    let output = launch(args);
    assert!(output.status.success(), "{args:?}: {output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let text = String::from_utf8(output.stdout).expect("help is UTF-8");
    assert!((1..=10).contains(&text.lines().count()), "{text}");
    assert!(
        text.lines().all(|line| line.chars().count() <= 80),
        "{text}"
    );
    assert!(text.contains("  tenta "), "{text}");
    for internal in ["--diagnostics", "precision_plan", "TF-P02", "credential="] {
        assert!(!text.contains(internal), "{text}");
    }
    text
}

#[test]
fn the_first_screen_launches_a_real_catalogue_model() {
    let first = page(&["--help"]);
    assert_eq!(first, page(&["-h"]));
    assert_eq!(first, page(&[]));
    assert_eq!(first, page(&["help"]));
    assert_eq!(first.lines().count(), 8);
    assert!(first.contains("tenta models list --role chat"));
    assert!(first.contains("tenta --model qwen3.5-0.8b-q4km run --text \"Hello\""));
    assert!(first.contains("tenta --model qwen3.5-0.8b-q4km serve"));
    let listing = launch(&["models", "list", "--role", "chat", "--no-download"]);
    assert!(listing.status.success(), "{listing:?}");
    assert!(String::from_utf8_lossy(&listing.stdout).contains("qwen3.5-0.8b-q4km"));
}

#[test]
fn help_precedes_model_resolution_network_credentials_and_device_startup() {
    let serve = page(&["serve", "--help"]);
    assert!(serve.contains("--bind"));
    assert!(serve.contains("--no-ui"));
    assert!(serve.contains("http://127.0.0.1:8080/v1"));
    assert_eq!(
        page(&[
            "--no-download",
            "--model",
            "missing-file.gguf",
            "serve",
            "--bind",
            "invalid",
            "--credential-file",
            "missing-key",
            "--no-ui",
            "-h",
        ]),
        serve
    );
    let run = page(&["run", "--help"]);
    assert!(run.contains("--predict"));
    assert!(!run.contains("--bind"));
    assert_eq!(
        page(&["--model", "serve", "run", "--text", "serve", "-h"]),
        run
    );
    assert_eq!(
        page(&["models", "list", "--json", "-h"]),
        page(&["models", "--help"])
    );
    assert!(page(&["help", "precision"]).contains("--precision exact"));
}

#[test]
fn commands_have_their_own_short_examples() {
    let root = page(&["--help"]);
    for (name, example) in [
        (
            "run",
            r#"  tenta --model qwen3.5-0.8b-q4km run --text "What is a comet?""#,
        ),
        ("serve", "  tenta --model qwen3.5-0.8b-q4km serve"),
        ("models", "  tenta models list --role chat"),
        (
            "cache-server",
            r"  tenta cache-server --listen 127.0.0.1:7800 --dir ./cache \",
        ),
        ("placement", "  tenta placement --backend cpu"),
        (
            "bench",
            "  tenta --model qwen3.5-0.8b-q4km bench --prompt 512 --predict 64",
        ),
        (
            "agreement",
            "  tenta --model MODEL agreement --corpus FILE --predict 32 --emit OUT",
        ),
        (
            "quality",
            "  tenta --model MODEL quality --prompt 1,2,3,4 --prefill 2",
        ),
        ("gate", "  tenta --model MODEL gate --prompt 512"),
        (
            "gate-device",
            "  tenta --model MODEL gate-device --prompt 512",
        ),
        (
            "batch-device",
            "  tenta --model MODEL batch-device --prompt 1,2,3 --sequences 2",
        ),
    ] {
        let specific = page(&[name, "--help"]);
        assert_ne!(specific, root, "{name}");
        assert_eq!(specific, page(&["help", name]));
        assert_eq!(
            specific.lines().find(|line| line.starts_with("  tenta ")),
            Some(example),
            "{name}"
        );
    }
}

#[test]
fn ordinary_values_and_mistakes_never_claim_successful_help() {
    for args in [
        &["--text", "--help", "run"][..],
        &["run", "--text", "-h"],
        &["models", "info", "--drafter-cache", "--help"],
        &["cache-server", "--secret-file", "-h"],
        &["help", "misspelling"],
        &["help", "serve", "extra"],
        &["--help-all"],
    ] {
        let output = launch(args);
        assert!(!output.status.success(), "{args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{args:?}: {output:?}");
        let error = String::from_utf8_lossy(&output.stderr);
        assert!(
            (1..=12).contains(&error.lines().count()),
            "{args:?}: {error}"
        );
    }
}
