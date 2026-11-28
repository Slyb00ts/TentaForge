// =============================================================================
// File: dspine-forward-dump.rs
// Description: The DSpine drafter's block forward on the CPU reference at chosen positions of dumped target features (TF-P02-104 S3): each block's output-norm rows and the last bridge write's pre-write state, written for the card test of the AMD draft pass to compare against without running the reference itself.
// Example: cargo run --release -p tenta-reference --example dspine-forward-dump -- \
//              --drafter <test models>/drafter-cache/tencent-qwen3.8-27b-dspine-b16 \
//              --target <test models>/bench/qwen38-27b-mxfp4-w4a4.gguf --dump <test models>/a49/dspine/p1 \
//              --positions 8192,8392 --formats all=q8_0,mlp=mxfp4w4a4 --out <test models>/a49/dspine/reference
// =============================================================================

//! A diagnostic producer: no figure here is a result. For each dump and position `P` the context
//! holds the features of `0 .. P` and the anchor is the target's token at `P`; the forward's rows
//! are written little-endian `f32` into `<out>/<dump name>-<P>/`: `normed.f32` (`16 x hidden`, the
//! output norm's rows), `raw.f32` (`16 x hidden`), `rms.f32` (`16`), `query.f32` (`16 x rank`),
//! `stages.f32` (`layers x 3 x 16 x hidden`: the residual after each layer's attention, MLP and bridge
//! write), and
//! `meta.txt` (the position, the anchor, the formats, the drafter's SHA-256).

use std::io::Read;
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use tenta_reference::dspine::{
    DSpineReferenceDrafter, PlaneFormat, PlaneFormats, TargetVocabulary,
};
use tenta_reference::gguf::ReferenceGguf;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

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

fn floats(path: &Path) -> Result<Vec<f32>> {
    Ok(std::fs::read(path)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect())
}

fn write_floats(path: &Path, values: impl Iterator<Item = f32>) -> Result<()> {
    let bytes: Vec<u8> = values.flat_map(f32::to_le_bytes).collect();
    std::fs::write(path, bytes)?;
    Ok(())
}

fn sha256(path: &Path) -> Result<String> {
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

fn main() -> Result<()> {
    let (mut drafter_dir, mut target, mut out) = (PathBuf::new(), PathBuf::new(), PathBuf::new());
    let (mut dumps, mut positions) = (Vec::new(), Vec::new());
    let mut formats = ("all=q8_0,mlp=mxfp4w4a4".to_owned(), PlaneFormats::EXACT);
    formats.1 = formats_of(&formats.0)?;
    let mut rest = std::env::args().skip(1);
    while let Some(flag) = rest.next() {
        let value = rest
            .next()
            .ok_or_else(|| format!("`{flag}` needs a value"))?;
        match flag.as_str() {
            "--drafter" => drafter_dir = PathBuf::from(value),
            "--target" => target = PathBuf::from(value),
            "--dump" => dumps.push(PathBuf::from(value)),
            "--out" => out = PathBuf::from(value),
            "--positions" => {
                positions = value
                    .split(',')
                    .map(str::parse)
                    .collect::<std::result::Result<Vec<usize>, _>>()?;
            }
            "--formats" => formats = (value.clone(), formats_of(&value)?),
            other => return Err(format!("unknown argument `{other}`").into()),
        }
    }
    positions.sort_unstable();
    if dumps.is_empty() || positions.is_empty() || out.as_os_str().is_empty() {
        return Err(
            "usage: dspine-forward-dump --drafter <dir> --target <gguf> --dump <dir>... \
                    --positions a,b,... --out <dir> [--formats class=format,...]"
                .into(),
        );
    }
    let drafter_sha = sha256(&drafter_dir.join("model.safetensors"))?;
    let model = ReferenceGguf::open(&target)?;
    let vocabulary = TargetVocabulary::from_gguf(&model)?;
    drop(model);
    let drafter = DSpineReferenceDrafter::load(&drafter_dir, formats.1)?;
    let width = drafter.shape().feature_width();
    for dump in &dumps {
        let name = dump
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or("a dump directory without a name")?
            .to_owned();
        let tokens: Vec<u32> = std::fs::read(dump.join("tokens.u32"))?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        let features = floats(&dump.join("features.f32"))?;
        let mut context = drafter.context();
        for &position in &positions {
            if position >= tokens.len() || position * width > features.len() {
                return Err(format!("{name}: position {position} is past the dump").into());
            }
            while context.positions() < position {
                let first = context.positions();
                let count = 256.min(position - first);
                drafter.append(
                    &mut context,
                    &features[first * width..(first + count) * width],
                    count,
                )?;
            }
            let anchor = tokens[position];
            let mut stages = Vec::new();
            let (normed, last) =
                drafter.forward_staged(&context, anchor, &vocabulary, Some(&mut stages))?;
            let directory = out.join(format!("{name}-{position}"));
            std::fs::create_dir_all(&directory)?;
            write_floats(&directory.join("normed.f32"), normed.iter().copied())?;
            write_floats(&directory.join("raw.f32"), last.raw.iter().copied())?;
            write_floats(
                &directory.join("rms.f32"),
                last.rms.iter().map(|value| *value as f32),
            )?;
            write_floats(&directory.join("query.f32"), last.query.iter().copied())?;
            write_floats(&directory.join("stages.f32"), stages.iter().copied())?;
            // the head and the walk: each row's sixteen candidates, their refined scores and the
            // proposals the walk chose
            let walked = drafter.draft(&context, anchor, &vocabulary)?;
            let words = |values: &mut dyn Iterator<Item = u32>| -> Vec<u8> {
                values.flat_map(u32::to_le_bytes).collect()
            };
            std::fs::write(
                directory.join("proposals.u32"),
                words(&mut walked.proposals.iter().copied()),
            )?;
            std::fs::write(
                directory.join("candidates.u32"),
                words(&mut walked.candidates.iter().flatten().copied()),
            )?;
            write_floats(
                &directory.join("scores.f32"),
                walked.scores.iter().flatten().map(|score| *score as f32),
            )?;
            std::fs::write(
                directory.join("meta.txt"),
                format!(
                    "position={position}\nanchor={anchor}\nformats={}\ndrafter_sha256={drafter_sha}\n",
                    formats.0
                ),
            )?;
            println!("dspine-forward-dump {name} position={position} anchor={anchor}");
        }
    }
    Ok(())
}
