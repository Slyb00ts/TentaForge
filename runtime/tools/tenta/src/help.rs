// =============================================================================
// File: help.rs
// Description: Short launch examples, available before model or device startup.
// Example: tenta serve --help
// =============================================================================

use std::ffi::OsString;

#[cfg(test)]
pub(super) fn reference() -> &'static str {
    static DOCUMENT: std::sync::LazyLock<String> = std::sync::LazyLock::new(|| {
        std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("REFERENCE.md"),
        )
        .expect("read the operator reference")
    });
    DOCUMENT.as_str()
}

const ROOT: &str = r#"TentaForge

  tenta models list --role chat
  tenta --model qwen3.5-0.8b-q4km run --text "Hello"
  tenta --model qwen3.5-0.8b-q4km serve

Use a model ID to download it on first use, or a local model path.
For options, run tenta run --help or tenta serve --help."#;

const RUN: &str = r#"Ask a question

  tenta --model qwen3.5-0.8b-q4km run --text "What is a comet?"

  --predict 128       Generate up to 128 tokens
  --no-download       Use local files only
  --backend cpu       Run on the CPU

For compute precision, run tenta help precision."#;

const SERVE: &str = r#"Start a local HTTP server

  tenta --model qwen3.5-0.8b-q4km serve

  --bind HOST:PORT       Change the listening address
  --credential-file FILE Use your own bearer token
  --no-ui                Start only the API
  --no-download          Use local files only

Use the startup token at http://127.0.0.1:8080/v1 by default."#;

pub(super) const MODELS: &str = r#"Choose a model

  tenta models list --role chat
  tenta models info qwen3.5-0.8b-q4km
  tenta models pull qwen3.5-0.8b-q4km
  tenta models verify qwen3.5-0.8b-q4km
  tenta models path

Use the ID after --model, or pass the path to your own model."#;

const PRECISION: &str = r#"Choose compute precision

  tenta --model qwen3.5-0.8b-q4km serve --precision exact

  --prompt-precision fp16   Use FP16 where supported
  --kv-cache f16            Use an FP16 cache where supported

Leave these options out for automatic selection."#;

pub(super) const CACHE: &str = r#"Start a prefix cache server

  tenta cache-server --listen 127.0.0.1:7800 --dir ./cache \
    --size 20GiB --secret-file ./cache.secret

Use a private secret file with 32 bytes or 64 hex digits."#;

const PLACEMENT: &str = r#"Show available memory and devices

  tenta placement --backend cpu
  tenta placement --backend amd"#;

const BENCH: &str = r#"Run a local timing check

  tenta --model qwen3.5-0.8b-q4km bench --prompt 512 --predict 64"#;

const AGREEMENT: &str = r#"Compare outputs on a corpus

  tenta --model MODEL agreement --corpus FILE --predict 32 --emit OUT
  tenta --model MODEL agreement --corpus FILE --predict 32 --against OUT"#;

const QUALITY: &str = r#"Score a sequence

  tenta --model MODEL quality --prompt 1,2,3,4 --prefill 2"#;

const GATE: &str = r#"Run the serving gate

  tenta --model MODEL gate --prompt 512"#;

const GATE_DEVICE: &str = r#"Measure a device pass

  tenta --model MODEL gate-device --prompt 512"#;

const BATCH_DEVICE: &str = r#"Check one device batch

  tenta --model MODEL batch-device --prompt 1,2,3 --sequences 2"#;

const UNKNOWN: &str = "Unknown help topic. Try tenta run --help or tenta serve --help.";

fn topic(name: &str) -> Option<&'static str> {
    Some(match name {
        "run" => RUN,
        "serve" => SERVE,
        "models" => MODELS,
        "precision" => PRECISION,
        "cache-server" => CACHE,
        "placement" => PLACEMENT,
        "bench" => BENCH,
        "agreement" => AGREEMENT,
        "quality" => QUALITY,
        "gate" => GATE,
        "gate-device" => GATE_DEVICE,
        "batch-device" => BATCH_DEVICE,
        _ => return None,
    })
}

/// Inspect the original argument list before the parser can fetch a model.
/// Value-taking options consume the following word even if it is "-h" or
/// "--help". A text prompt or a file name must not turn into a command.
pub(super) fn request(
    mut words: impl Iterator<Item = OsString>,
) -> Result<Option<&'static str>, &'static str> {
    let Some(first) = words.next() else {
        return Ok(Some(ROOT));
    };
    if first == "help" {
        let Some(name) = words.next() else {
            return Ok(Some(ROOT));
        };
        if words.next().is_some() {
            return Err("Use tenta help with one command, for example tenta help serve.");
        }
        return name.to_str().and_then(topic).map(Some).ok_or(UNKNOWN);
    }
    let models = first == "models";
    let mut page = None;
    let mut words = std::iter::once(first).chain(words);
    while let Some(word) = words.next() {
        let Some(name) = word.to_str() else {
            continue;
        };
        if matches!(name, "-h" | "--help") {
            return Ok(Some(page.unwrap_or(ROOT)));
        }
        if name.starts_with("--") {
            if !super::NON_COMPUTING_SWITCHES.contains(&name)
                && name != "--keep-alive"
                && !(models && matches!(name, "--json" | "--yes" | "--keep-source"))
            {
                words.next();
            }
        } else if page.is_none() {
            page = topic(name);
        }
    }
    Ok(None)
}
