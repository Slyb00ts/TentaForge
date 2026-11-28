// =============================================================================
// File: checkpoint-converter.rs
// Description: The isolated converter process: reads one checkpoint as data and writes a report.
// Example: tenta-checkpoint-converter model.pkl float32 float16
// =============================================================================

//! This is the only process that ever looks at a pickle stream. It is a separate program rather
//! than a function so that a defect in the reader is contained by a process boundary, and it is
//! started with an empty environment and no stdin by [`tenta_model_runtime::IsolatedConverter`].
//!
//! It writes one report to stdout and nothing else. On any refusal it writes the refusal's own text
//! and exits non-zero; the checkpoint's bytes never leave this process.

use std::io::{Read as _, Write as _};
use std::process::ExitCode;
use tenta_model_runtime::{MAX_CHECKPOINT_BYTES, PickleScanner, report};
use tenta_security::ConversionAllowlist;

fn main() -> ExitCode {
    // The empty environment is a precondition, not a hope. `IsolatedConverter` clears it before
    // spawning; a converter started any other way — by hand, by a script, by something that
    // inherited a token in `AWS_SECRET_ACCESS_KEY` — refuses here, before the file is opened. That
    // also makes the isolation testable from outside: run it with an environment and it says no.
    if std::env::vars_os().next().is_some() {
        return emit(
            &report::refused("the converter runs only with an empty environment"),
            false,
        );
    }

    let mut arguments = std::env::args_os().skip(1);
    let Some(path) = arguments.next() else {
        return emit(&report::refused("no input path"), false);
    };
    let names: Vec<String> = arguments
        .map(|argument| argument.to_string_lossy().into_owned())
        .collect();
    if names.is_empty() {
        return emit(&report::refused("no conversion allowlist"), false);
    }
    let allowlist =
        ConversionAllowlist::of(&names.iter().map(String::as_str).collect::<Vec<&str>>());

    // Read-only, and bounded over the bytes that are actually read.
    //
    // The bound used to be `fs::metadata(path).len()`, checked once before an unbounded
    // `fs::read`. That is not a bound on anything a hostile input has to respect: `len()` is a
    // regular-file property, `metadata` follows symlinks, and a fifo, a character device or a
    // symlink to either reports zero and then hands over bytes forever. A regular file can also
    // grow between the stat and the read. Both gaps are closed here, and they are closed in the
    // order that makes the refusal say which one it was:
    //
    // 1. Open first, then `fstat` the *open handle* — `File::metadata` asks about the object that
    //    was actually opened, so a symlink cannot point the check at one thing and the read at
    //    another. Anything that is not a regular file is refused, because a checkpoint is a file.
    // 2. Read through `take`, so the number of bytes that reach memory is bounded by this build's
    //    limit whatever the source does, and refuse on the length that came back rather than on
    //    the length that was promised.
    let mut file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(error) => return emit(&report::refused(&error.kind().to_string()), false),
    };
    match file.metadata() {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => {
            return emit(
                &report::refused("the checkpoint is not a regular file"),
                false,
            );
        }
        Err(error) => return emit(&report::refused(&error.kind().to_string()), false),
    }
    let mut stream = Vec::new();
    // One past the bound, so that "exactly the bound" and "more than the bound" are distinguishable
    // from the length that came back, and nothing larger is ever held.
    let ceiling = MAX_CHECKPOINT_BYTES.saturating_add(1);
    if let Err(error) = std::io::Read::by_ref(&mut file)
        .take(ceiling)
        .read_to_end(&mut stream)
    {
        return emit(&report::refused(&error.kind().to_string()), false);
    }
    if stream.len() as u64 > MAX_CHECKPOINT_BYTES {
        return emit(
            &report::refused("checkpoint exceeds the admitted size"),
            false,
        );
    }

    match PickleScanner::bounded().convert(&stream, &allowlist) {
        Ok(checkpoint) => emit(&report::converted(&checkpoint), true),
        Err(refusal) => emit(&report::refused(&format!("{refusal:?}")), false),
    }
}

fn emit(report: &str, converted: bool) -> ExitCode {
    let mut stdout = std::io::stdout().lock();
    if stdout.write_all(report.as_bytes()).is_err() || stdout.flush().is_err() {
        return ExitCode::FAILURE;
    }
    if converted {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}
