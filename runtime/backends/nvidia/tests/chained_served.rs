// =============================================================================
// File: chained_served.rs
// Description: The contract check of the NVIDIA ABI 44 group 41 words, run through the serving entry: the built `tenta serve`
//              of the change (which declares the group, so its host loop chains greedy seats) and of a base (a build that does
//              not) answer one request set with the same text request by request, one at a time and as concurrent waves in
//              which seats join, leave and are reused, short answers ending by EOS with a step in flight included. It runs
//              `evidence/TF-P02-104/scripts/chained_served_check.py` and fails on its exit status.
// Example: TENTA_CHAINED_CHANGE=<tenta> TENTA_CHAINED_BASE=<tenta-before-the-declaration> TENTA_CHAINED_MODEL=<gguf> cargo test --release -p tenta-backend-nvidia --test chained_served -- --ignored --nocapture
// =============================================================================
#![cfg(any(target_os = "linux", target_os = "windows"))]

use std::path::PathBuf;
use std::process::Command;

/// **Chained served text equals the unchained road, request by request.** Environment: `TENTA_CHAINED_CHANGE` (the tenta
/// binary that declares group 41), `TENTA_CHAINED_MODEL` (the model file), `TENTA_CHAINED_BASE` (a tenta binary that does
/// not declare it; without it the change binary's own solo pass is the reference) and the measurement window that holds the
/// card, `TENTA_CHAINED_HOLDER` or the `MEASURE_WINDOW_NAME` that `measure-window.sh run-in-window` exports. Without the
/// change binary, the model or a window the test says what is missing and passes without checking anything.
///
/// The command: `measure-window.sh run-in-window <name> 18 env TENTA_CHAINED_CHANGE=<tenta> TENTA_CHAINED_BASE=<tenta-base>
/// TENTA_CHAINED_MODEL=<gguf> cargo test --release -p tenta-backend-nvidia --test chained_served -- --ignored --nocapture`.
/// The check serves on the first card `nvidia-smi` lists; to serve on another, run the script directly with `--uuid <card>`.
/// A NaN row cannot be made through the host loop; `chained_greedy.rs`' `a_no_token_row_among_*` tests are that case.
#[test]
#[ignore = "starts tenta servers on a card inside a measurement window"]
fn chained_served_text_equals_the_unchained_road() {
    let Some(change) = std::env::var_os("TENTA_CHAINED_CHANGE") else {
        eprintln!(
            "skipped: TENTA_CHAINED_CHANGE (the tenta binary that declares group 41) is not set"
        );
        return;
    };
    let Some(model) = std::env::var_os("TENTA_CHAINED_MODEL") else {
        eprintln!("skipped: TENTA_CHAINED_MODEL (a model file) is not set");
        return;
    };
    let Some(holder) = std::env::var_os("TENTA_CHAINED_HOLDER")
        .or_else(|| std::env::var_os("MEASURE_WINDOW_NAME"))
    else {
        eprintln!(
            "skipped: no measurement window (run it through measure-window.sh run-in-window, or set TENTA_CHAINED_HOLDER)"
        );
        return;
    };
    let script = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../../evidence/TF-P02-104/scripts/chained_served_check.py");
    let mut command = Command::new("python3");
    command
        .arg("-I")
        .arg(&script)
        .arg("--change")
        .arg(&change)
        .arg("--model-file")
        .arg(&model)
        .arg("--holder")
        .arg(&holder);
    if let Some(base) = std::env::var_os("TENTA_CHAINED_BASE") {
        command.arg("--base").arg(base);
    }
    let output = command.output().expect("python3 runs the served check");
    eprintln!("{}", String::from_utf8_lossy(&output.stdout));
    eprintln!("{}", String::from_utf8_lossy(&output.stderr));
    assert!(
        output.status.success(),
        "the served check failed: {:?}",
        output.status
    );
}
