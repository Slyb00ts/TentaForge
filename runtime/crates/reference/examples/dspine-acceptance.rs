// =============================================================================
// File: dspine-acceptance.rs
// Description: The DSpine drafter's greedy acceptance on captured target features (TF-P02-104 S2):
//              the CPU reference drafts every round of a recorded greedy answer from the target's
//              own residuals and counts the tokens each round would commit, for every load-time
//              quantization asked for.
// Example: cargo run --release -p tenta-reference --example dspine-acceptance -- \
//              --drafter <test models>/drafter-cache/tencent-qwen3.8-27b-dspine-b16 \
//              --target <test models>/bench/qwen38-27b-mxfp4-w4a4.gguf --dump <test models>/a49/dspine/p1 \
//              --formats all=exact --formats all=q8_0 --formats all=q8_0,mlp=mxfp4
// =============================================================================

//! A diagnostic: the figures are the reference's, not a serving measurement.
//!
//! **A round, as the serving loop runs it.** At a round's start the target has fed positions
//! `0 .. p` and picked `tokens[p]`, the anchor. The drafter, its context holding the features of
//! `0 .. p`, proposes `block - 1` tokens; the verify accepts the longest prefix equal to the
//! target's own `tokens[p + 1 ..]`, commits it and the target's next pick, and the context gains the
//! features of `p ..= p + accepted`. A round commits `accepted + 1` tokens. The dump
//! (`backends/amd/examples/dspine-features.rs`) holds `tokens.u32` (one more token than positions)
//! and `features.f32` (`positions × target layers × hidden`); the prompt's length is in `meta.txt`.
//!
//! **`--formats`**, repeated: a comma list of `class=format`, `class` one of `all`, `context`,
//! `attention`, `mlp`, `bridge` (later entries override earlier ones), `format` one of `exact`,
//! `q8_0`, `fp8` (E4M3, a 128 × 128 block scale), `mxfp4`, `mxfp4w4a4`.

use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::time::Instant;

use sha2::{Digest, Sha256};
use tenta_reference::dspine::{
    DSpineReferenceDrafter, PlaneFormat, PlaneFormats, TargetVocabulary,
};
use tenta_reference::gguf::ReferenceGguf;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Arguments {
    drafter: PathBuf,
    target: PathBuf,
    dumps: Vec<PathBuf>,
    formats: Vec<(String, PlaneFormats)>,
}

fn format_of(word: &str) -> Result<PlaneFormat> {
    Ok(match word {
        "exact" => PlaneFormat::Exact,
        "q8_0" => PlaneFormat::Q8_0,
        "fp8" => PlaneFormat::Fp8E4m3Block128,
        "mxfp4" => PlaneFormat::Mxfp4,
        "mxfp4w4a4" => PlaneFormat::Mxfp4W4a4,
        other => return Err(format!("unknown format `{other}`").into()),
    })
}

fn formats_of(text: &str) -> Result<PlaneFormats> {
    let mut formats = PlaneFormats::EXACT;
    for entry in text.split(',') {
        let (class, word) = entry
            .split_once('=')
            .ok_or_else(|| format!("`{entry}` is not class=format"))?;
        if class == "inputs" {
            formats.half_inputs = match word {
                "half" => true,
                "f32" => false,
                other => return Err(format!("unknown inputs `{other}`").into()),
            };
            continue;
        }
        let format = format_of(word)?;
        match class {
            "all" => {
                formats = PlaneFormats {
                    context: format,
                    attention: format,
                    mlp: format,
                    bridge: format,
                    half_inputs: formats.half_inputs,
                };
            }
            "context" => formats.context = format,
            "attention" => formats.attention = format,
            "mlp" => formats.mlp = format,
            "bridge" => formats.bridge = format,
            other => return Err(format!("unknown class `{other}`").into()),
        }
    }
    Ok(formats)
}

fn parse() -> Result<Arguments> {
    let mut arguments = Arguments {
        drafter: PathBuf::new(),
        target: PathBuf::new(),
        dumps: Vec::new(),
        formats: Vec::new(),
    };
    let mut rest = std::env::args().skip(1);
    while let Some(flag) = rest.next() {
        let value = rest
            .next()
            .ok_or_else(|| format!("`{flag}` needs a value"))?;
        match flag.as_str() {
            "--drafter" => arguments.drafter = PathBuf::from(value),
            "--target" => arguments.target = PathBuf::from(value),
            "--dump" => arguments.dumps.push(PathBuf::from(value)),
            "--formats" => {
                let formats = formats_of(&value)?;
                arguments.formats.push((value, formats));
            }
            other => return Err(format!("unknown argument `{other}`").into()),
        }
    }
    if arguments.formats.is_empty() {
        arguments
            .formats
            .push(("all=exact".to_owned(), PlaneFormats::EXACT));
    }
    if arguments.drafter.as_os_str().is_empty()
        || arguments.target.as_os_str().is_empty()
        || arguments.dumps.is_empty()
    {
        return Err(
            "usage: dspine-acceptance --drafter <dir> --target <gguf> --dump <dir>... \
                    [--formats class=format,...]..."
                .into(),
        );
    }
    Ok(arguments)
}

fn file_sha256(path: &Path) -> io::Result<String> {
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut chunk = vec![0_u8; 1 << 20];
    loop {
        let read = file.read(&mut chunk)?;
        if read == 0 {
            break;
        }
        hasher.update(&chunk[..read]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

/// One dump: its tokens, its prompt's length and its features.
struct Dump {
    tokens: Vec<u32>,
    prompt: usize,
    features: Vec<f32>,
}

/// A dump's file, read whole; a missing or unreadable one is named.
fn read_part(directory: &Path, name: &str) -> Result<Vec<u8>> {
    let path = directory.join(name);
    std::fs::read(&path).map_err(|error| {
        format!(
            "{}: {error} (is the dump complete? dspine-features writes tokens.u32 and meta.txt \
             only after the answer)",
            path.display()
        )
        .into()
    })
}

fn read_dump(directory: &Path, width: usize) -> Result<Dump> {
    let words = read_part(directory, "tokens.u32")?;
    let tokens: Vec<u32> = words
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| u32::from_le_bytes(*word))
        .collect();
    let meta = String::from_utf8(read_part(directory, "meta.txt")?)?;
    let prompt = meta
        .lines()
        .find_map(|line| line.strip_prefix("prompt_tokens="))
        .ok_or("meta.txt names no prompt_tokens")?
        .parse()?;
    let bytes = read_part(directory, "features.f32")?;
    let features: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    if tokens.is_empty() || features.len() != (tokens.len() - 1) * width {
        return Err(format!(
            "{}: {} tokens and {} features of width {width} do not agree",
            directory.display(),
            tokens.len(),
            features.len()
        )
        .into());
    }
    Ok(Dump {
        tokens,
        prompt,
        features,
    })
}

/// Rounds and committed tokens of one dump, and the histogram of accepted proposals.
fn replay(
    drafter: &DSpineReferenceDrafter,
    vocabulary: &TargetVocabulary,
    dump: &Dump,
) -> Result<(usize, usize, Vec<usize>)> {
    let width = drafter.shape().feature_width();
    let positions = dump.tokens.len() - 1;
    let mut context = drafter.context();
    for first in (0..dump.prompt).step_by(256) {
        let count = 256.min(dump.prompt - first);
        drafter.append(
            &mut context,
            &dump.features[first * width..(first + count) * width],
            count,
        )?;
    }
    let mut position = dump.prompt;
    let (mut rounds, mut committed) = (0, 0);
    let mut histogram = vec![0_usize; drafter.shape().block];
    while position < positions {
        let draft = drafter.draft(&context, dump.tokens[position], vocabulary)?;
        let ahead = &dump.tokens[position + 1..];
        let accepted = draft
            .proposals
            .iter()
            .zip(ahead)
            .take_while(|(proposal, token)| proposal == token)
            .count()
            .min(positions - position - 1);
        drafter.append(
            &mut context,
            &dump.features[position * width..(position + accepted + 1) * width],
            accepted + 1,
        )?;
        histogram[accepted] += 1;
        rounds += 1;
        committed += accepted + 1;
        position += accepted + 1;
    }
    Ok((rounds, committed, histogram))
}

fn main() -> Result<()> {
    let arguments = parse()?;
    let weights = arguments.drafter.join("model.safetensors");
    println!(
        "dspine-acceptance drafter={} sha256={} target={}",
        arguments.drafter.display(),
        file_sha256(&weights)?,
        arguments.target.display()
    );
    let started = Instant::now();
    let model = ReferenceGguf::open(&arguments.target)?;
    let vocabulary = TargetVocabulary::from_gguf(&model)?;
    drop(model);
    println!("target_vocabulary_s={:.1}", started.elapsed().as_secs_f64());
    for (name, formats) in &arguments.formats {
        let started = Instant::now();
        let drafter = DSpineReferenceDrafter::load(&arguments.drafter, *formats)?;
        println!(
            "formats={name} load_s={:.1}",
            started.elapsed().as_secs_f64()
        );
        let (mut all_rounds, mut all_committed) = (0, 0);
        for directory in &arguments.dumps {
            let dump = read_dump(directory, drafter.shape().feature_width())?;
            let started = Instant::now();
            let (rounds, committed, histogram) = replay(&drafter, &vocabulary, &dump)?;
            all_rounds += rounds;
            all_committed += committed;
            println!(
                "formats={name} dump={} prompt={} answer={} rounds={rounds} committed={committed} \
                 tokens_per_round={:.3} accepted_histogram={} replay_s={:.1}",
                directory.display(),
                dump.prompt,
                dump.tokens.len() - 1 - dump.prompt,
                committed as f64 / rounds.max(1) as f64,
                histogram
                    .iter()
                    .map(usize::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
                started.elapsed().as_secs_f64()
            );
        }
        println!(
            "formats={name} total_rounds={all_rounds} total_committed={all_committed} \
             tokens_per_round={:.3}",
            all_committed as f64 / all_rounds.max(1) as f64
        );
    }
    Ok(())
}
