// =============================================================================
// File: convert_asr.rs
// Description: Converts the pinned Qwen3-ASR 1.7B release into the GGUF the `qwen3-asr` profile loads (TF-P02-104, ADR-0016 amendment of 2026-11-05): the decoder to `Q8_0` under the dense `qwen3` names, the audio tower's matrices kept `BF16` as stored under `a.` names, its biases and norms widened to `F32`, the position table computed, the tokenizer built from vocab.json and merges.txt.
// Example: let report = convert_qwen3_asr(source_dir, &out)?;
// =============================================================================

//! **What is exact and what is not.** The decoder follows the dense `qwen3` conversion: every
//! matrix and the embedding `Q8_0` (the one lossy step, as for every text decoder served), every
//! norm `F32` widened exactly, the head tied to the embedding (the release stores a head and it is
//! checked equal to the embedding byte for byte). The tower's matrices are the release's `BF16`
//! bytes; its convolutions are the same bytes declared as `[out, in * 9]` matrices (a `[out, in, 3,
//! 3]` weight is already one row of `in * 9` values per output channel, in the order the im2col
//! rows have: channel, then kernel row, then kernel column); its biases and norms widen exactly.
//! `a.position_embd.weight` is the reference's sinusoid table, computed once in `f64` and rounded
//! to `f32`: the release stores none.
//!
//! **The tokenizer** has no `tokenizer.json` in this release: `vocab.json`, `merges.txt` and the
//! added tokens of `tokenizer_config.json` make the GGUF vocabulary, with the `qwen2` split pattern.

use std::path::Path;
use std::sync::OnceLock;

use tenta_core_types::{
    PinnedSourceFile, WeightLineage, WeightQualityProfile, WeightTransformation,
};
use tenta_model_formats::{
    PlannedTensor, QuantizationType, WrittenValue, read_hf_bpe_files, read_hf_qwen3_asr_config,
    read_hf_tokenizer_config,
};

use crate::convert::{
    ConversionReport, Encoding, FamilyMetadata, QWEN2_SPLIT, SourceTensor, family_metadata,
    qwen3_plan, raw_type, read_source, refused, stored_bytes, verify_pinned_release,
    write_converted,
};
use crate::error::ServingResult;

/// The release this converter takes: `Qwen/Qwen3-ASR-1.7B` at its pinned revision, every file with
/// its length and SHA-256 (`evidence/TF-P02-104/asr-weights-and-vllm-pins-20261105.md`).
const FILES: [(&str, u64, &str); 12] = [
    (
        ".gitattributes",
        1_519,
        "11ad7efa24975ee4b0c3c3a38ed18737f0658a5f75a0a96787b576a78a023361",
    ),
    (
        "README.md",
        57_456,
        "5058416891bc47a2051557765997e8c42f8eb78a0e33c3e775bd17d4b0ba4d50",
    ),
    (
        "chat_template.json",
        1_161,
        "75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff",
    ),
    (
        "config.json",
        6_194,
        "2e74a751548b8ad7d7526d29365ad8144c345d8b412b1152d25dc6698452712f",
    ),
    (
        "generation_config.json",
        142,
        "1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c",
    ),
    (
        "merges.txt",
        1_671_853,
        "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5",
    ),
    (
        "model-00001-of-00002.safetensors",
        4_220_320_824,
        "a4cd1f1a04d90b757dc7f7dd26254e69a013b19e80efe590a83c6a3bde8608d6",
    ),
    (
        "model-00002-of-00002.safetensors",
        478_200_688,
        "6e0b9d9e09e2e0238e7ef3cc8a484ab387e91b90f1900bedf88bc92d7929ccfc",
    ),
    (
        "model.safetensors.index.json",
        64_821,
        "f994739fe38e5210b9e3e8ce6c6307315e2ceac3cb630e7b7414d69dce520f60",
    ),
    (
        "preprocessor_config.json",
        330,
        "45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d",
    ),
    (
        "tokenizer_config.json",
        12_487,
        "4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c",
    ),
    (
        "vocab.json",
        2_776_833,
        "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910",
    ),
];

/// The GGUF name stem of each tower layer tensor, by the release's name.
const LAYER_PARTS: [(&str, &str); 16] = [
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.q_proj.bias", "attn_q.bias"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.k_proj.bias", "attn_k.bias"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.v_proj.bias", "attn_v.bias"),
    ("self_attn.out_proj.weight", "attn_out.weight"),
    ("self_attn.out_proj.bias", "attn_out.bias"),
    ("fc1.weight", "ffn_up.weight"),
    ("fc1.bias", "ffn_up.bias"),
    ("fc2.weight", "ffn_down.weight"),
    ("fc2.bias", "ffn_down.bias"),
    ("self_attn_layer_norm.weight", "ln1.weight"),
    ("self_attn_layer_norm.bias", "ln1.bias"),
    ("final_layer_norm.weight", "ln2.weight"),
    ("final_layer_norm.bias", "ln2.bias"),
];

fn digest(hex: &str) -> [u8; 32] {
    let mut out = [0_u8; 32];
    for (slot, pair) in out.iter_mut().zip(hex.as_bytes().chunks(2)) {
        *slot = pair.iter().fold(0, |value, digit| {
            (value << 4) | (*digit as char).to_digit(16).unwrap_or(0) as u8
        });
    }
    out
}

/// The recorded history of the converted weights.
pub fn qwen3_asr_lineage() -> &'static WeightLineage {
    static LINEAGE: OnceLock<WeightLineage> = OnceLock::new();
    LINEAGE.get_or_init(|| {
        let files: Vec<PinnedSourceFile> = FILES
            .iter()
            .map(|(path, bytes, hex)| PinnedSourceFile {
                path,
                bytes: *bytes,
                sha256: digest(hex),
            })
            .collect();
        WeightLineage {
            repository: "Qwen/Qwen3-ASR-1.7B",
            revision: "7278e1e70fe206f11671096ffdd38061171dd6e5",
            files: Box::leak(files.into_boxed_slice()),
            transformation: WeightTransformation::Q8_0FromSixteenBit,
            quality: WeightQualityProfile {
                evaluation: "LibriSpeech test-clean, every 54th utterance (49 utterances, 351 s)",
                rule: "word error rate on utterances of 30 s or less no worse than the Hugging Face CPU reference's, whose figure in percent is the one recorded; token agreement reported",
                measured_worst: 1.97,
                evidence: "evidence/TF-P02-104/qwen3-asr/README.md",
            },
        }
    })
}

/// The reference's sinusoid table: `[rows][2 * half]`, the sines of `t * w_k` then the cosines,
/// `w_k = exp(-ln(10000) / (half - 1) * k)`, computed in `f64` and rounded once.
#[must_use]
pub fn sinusoid_table(rows: usize, half: usize) -> Vec<f32> {
    let increment = 10_000_f64.ln() / (half - 1) as f64;
    let mut table = Vec::with_capacity(rows * 2 * half);
    for t in 0..rows {
        for k in 0..half {
            table.push(((t as f64) * (-increment * k as f64).exp()).sin() as f32);
        }
        for k in 0..half {
            table.push(((t as f64) * (-increment * k as f64).exp()).cos() as f32);
        }
    }
    table
}

/// **The converter's golden** (ADR-0070: a download and a conversion check it, admission never does). The
/// converted release file's length: the identity of `Qwen/Qwen3-ASR-1.7B` at revision
/// `7278e1e70fe206f11671096ffdd38061171dd6e5` converted by `convert_qwen3_asr` (decoder `Q8_0`,
/// tower `BF16` as stored).
pub const QWEN3_ASR_LENGTH: u64 = 2_470_107_744;
/// The converted release file's SHA-256 (`dc520158…9f40`).
pub const QWEN3_ASR_SHA256: [u8; 32] = [
    0xdc, 0x52, 0x01, 0x58, 0xb2, 0x4d, 0x22, 0x0b, 0x1f, 0x64, 0xf2, 0x42, 0x44, 0x64, 0x87, 0x6f,
    0x18, 0x2a, 0xb5, 0x7d, 0xd1, 0x4e, 0xa9, 0x63, 0x3d, 0xca, 0x20, 0x3e, 0xe7, 0xb1, 0x9f, 0x40,
];

/// **Converts the pinned release in `source` into `output`.** Every source file is proven against
/// the lineage first; the file is written beside `output` and renamed into place when complete.
/// The report's `matches_profile` says whether the written file is the identity
/// [`QWEN3_ASR_SHA256`] pins (the converter's golden; admission compares no digest).
///
/// # Errors
///
/// A source that is not the pinned release, a tensor the map does not name or whose shape or
/// storage differs, or a write that fails.
pub fn convert_qwen3_asr(source: &Path, output: &Path) -> ServingResult<ConversionReport> {
    let lineage = qwen3_asr_lineage();
    verify_pinned_release(lineage, source)?;
    let config = read_hf_qwen3_asr_config(&read_source(source, "config.json")?)
        .map_err(|error| refused(format!("config.json: {error}")))?;
    let text = &config.text;
    if text.model_type != "qwen3" {
        return Err(refused(format!(
            "config.json declares a `{}` text model, the profile is `qwen3`",
            text.model_type
        )));
    }
    let tokenizer = read_hf_bpe_files(
        &read_source(source, "vocab.json")?,
        &read_source(source, "merges.txt")?,
        &read_source(source, "tokenizer_config.json")?,
        QWEN2_SPLIT,
        text.vocab_size,
    )
    .map_err(|error| refused(format!("tokenizer: {error}")))?;
    let tokenizer_config = read_hf_tokenizer_config(&read_source(source, "tokenizer_config.json")?)
        .map_err(|error| refused(format!("tokenizer_config.json: {error}")))?;
    let chat_template = read_hf_tokenizer_config(&read_source(source, "chat_template.json")?)
        .map_err(|error| refused(format!("chat_template.json: {error}")))?
        .chat_template;
    let id_of = |spelling: &Option<String>, name: &str| {
        spelling
            .as_deref()
            .and_then(|text| tokenizer.id_of(text))
            .ok_or_else(|| refused(format!("no {name} token")))
    };
    let eos = id_of(&tokenizer_config.eos_token, "end")?;
    let padding = id_of(&tokenizer_config.pad_token, "padding")?;
    // the release declares no beginning token; an ASR prompt adds none (`add_bos_token` false)
    let bos = padding;

    let sources = crate::convert::source_tensors(lineage, source)?;
    let find = |name: &str| {
        sources
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, tensor)| tensor)
    };
    let mut planned: Vec<PlannedTensor> = Vec::new();
    let mut used: Vec<Option<(&SourceTensor, Encoding)>> = Vec::new();
    let mut mapped: Vec<String> = Vec::new();
    let mut push = |gguf: String,
                    published: String,
                    encoding: Encoding,
                    stored_shape: &[u64],
                    declared_shape: &[u64]|
     -> ServingResult<()> {
        let tensor = find(&published).ok_or_else(|| refused(format!("no tensor `{published}`")))?;
        if tensor.shape != stored_shape {
            return Err(refused(format!(
                "`{published}` is {:?}, the configuration makes it {stored_shape:?}",
                tensor.shape
            )));
        }
        if let Encoding::Raw(raw) = encoding
            && raw_type(tensor.dtype) != Some(raw)
        {
            return Err(refused(format!(
                "`{published}` is stored as {:?}, which {raw:?} does not spell",
                tensor.dtype
            )));
        }
        planned.push(PlannedTensor {
            name: gguf,
            dimensions: declared_shape.iter().rev().copied().collect(),
            quantization: match encoding {
                Encoding::Q8_0 | Encoding::Q8_0Rope(_) => QuantizationType::Q8_0,
                Encoding::F32 => QuantizationType::F32,
                Encoding::Raw(raw) => raw,
            },
        });
        used.push(Some((tensor, encoding)));
        mapped.push(published);
        Ok(())
    };
    for (gguf, published, encoding, shape) in qwen3_plan(text)? {
        push(
            gguf,
            format!("thinker.model.{published}"),
            encoding,
            &shape,
            &shape,
        )?;
    }
    let (d, f, c, p) = (
        config.tower_state,
        config.tower_feed_forward,
        config.conv_channels,
        config.output_dim,
    );
    let bf16 = Encoding::Raw(QuantizationType::Bf16);
    let tower = |name: &str| format!("thinker.audio_tower.{name}");
    for layer in 0..config.tower_layers {
        for (part, gguf) in LAYER_PARTS {
            let (encoding, shape): (Encoding, Vec<u64>) = match gguf {
                "attn_q.weight" | "attn_k.weight" | "attn_v.weight" | "attn_out.weight" => {
                    (bf16, vec![d, d])
                }
                "ffn_up.weight" => (bf16, vec![f, d]),
                "ffn_down.weight" => (bf16, vec![d, f]),
                "ffn_up.bias" => (Encoding::F32, vec![f]),
                _ => (Encoding::F32, vec![d]),
            };
            push(
                format!("a.blk.{layer}.{gguf}"),
                tower(&format!("layers.{layer}.{part}")),
                encoding,
                &shape,
                &shape,
            )?;
        }
    }
    for (index, input) in [1, c, c].into_iter().enumerate() {
        let n = index + 1;
        push(
            format!("a.conv{n}.weight"),
            tower(&format!("conv2d{n}.weight")),
            bf16,
            &[c, input, 3, 3],
            &[c, input * 9],
        )?;
        push(
            format!("a.conv{n}.bias"),
            tower(&format!("conv2d{n}.bias")),
            Encoding::F32,
            &[c],
            &[c],
        )?;
    }
    let frequency = config.mel_bins.div_ceil(2).div_ceil(2).div_ceil(2);
    for (gguf, published, encoding, shape) in [
        (
            "a.conv_out.weight",
            "conv_out.weight",
            bf16,
            vec![d, c * frequency],
        ),
        ("a.ln_post.weight", "ln_post.weight", Encoding::F32, vec![d]),
        ("a.ln_post.bias", "ln_post.bias", Encoding::F32, vec![d]),
        ("a.proj1.weight", "proj1.weight", bf16, vec![d, d]),
        ("a.proj1.bias", "proj1.bias", Encoding::F32, vec![d]),
        ("a.proj2.weight", "proj2.weight", bf16, vec![p, d]),
        ("a.proj2.bias", "proj2.bias", Encoding::F32, vec![p]),
    ] {
        push(gguf.to_owned(), tower(published), encoding, &shape, &shape)?;
    }
    // the reference's position table: one chunk's rows
    let chunk_rows = config.n_window * 2;
    let rows = (0..3).fold(chunk_rows, |length, _| length.div_ceil(2));
    planned.push(PlannedTensor {
        name: "a.position_embd.weight".to_owned(),
        dimensions: vec![d, rows],
        quantization: QuantizationType::F32,
    });
    used.push(None);
    let computed = vec![sinusoid_table(rows as usize, (d / 2) as usize)];

    // the release stores a head; it is the embedding when the configuration ties them
    for (name, tensor) in &sources {
        if mapped.contains(name) {
            continue;
        }
        if name == "thinker.lm_head.weight" && text.tie_word_embeddings {
            let embedding = find("thinker.model.embed_tokens.weight")
                .ok_or_else(|| refused("no embedding tensor"))?;
            if tensor.shape != embedding.shape || stored_bytes(tensor)? != stored_bytes(embedding)?
            {
                return Err(refused("the release's head is not its tied embedding"));
            }
            continue;
        }
        return Err(refused(format!(
            "a tensor the qwen3-asr map does not name: `{name}`"
        )));
    }

    let mut metadata = family_metadata(&FamilyMetadata {
        architecture: "qwen3",
        config: text,
        tokenizer: &tokenizer,
        pre: "qwen2",
        eos,
        padding,
        bos,
        add_bos_token: false,
        lineage,
        transformation: "q8_0-from-16-bit/1: decoder matrices and embedding to Q8_0 (lossy); audio tower matrices BF16 as stored, biases and norms widened to f32 (exact); position table computed (f64, rounded once)",
    })?;
    if let Some(template) = chat_template {
        let at = metadata
            .iter()
            .position(|(key, _)| key == "tokenizer.ggml.add_bos_token")
            .map_or(metadata.len(), |index| index + 1);
        metadata.insert(
            at,
            (
                "tokenizer.chat_template".to_owned(),
                WrittenValue::String(template),
            ),
        );
    }
    let audio = |suffix: &str| format!("qwen3asr.audio.{suffix}");
    let uint = |suffix: &str, value: u64| -> ServingResult<(String, WrittenValue)> {
        Ok((
            audio(suffix),
            WrittenValue::Uint32(
                u32::try_from(value)
                    .map_err(|_| refused(format!("{suffix} does not fit 32 bits")))?,
            ),
        ))
    };
    let chunk_frames = config.n_window * 2;
    metadata.extend([
        uint("num_mel_bins", config.mel_bins)?,
        uint("block_count", config.tower_layers)?,
        uint("embedding_length", config.tower_state)?,
        uint("attention.head_count", config.tower_heads)?,
        uint("feed_forward_length", config.tower_feed_forward)?,
        uint("conv_channels", config.conv_channels)?,
        uint("chunk_frames", chunk_frames)?,
        uint("window_chunks", config.n_window_infer / chunk_frames)?,
        uint("projection_dim", config.output_dim)?,
        uint("start_token_id", config.audio_start_token)?,
        uint("end_token_id", config.audio_end_token)?,
        uint("pad_token_id", config.audio_pad_token)?,
        // the feature extractor's 30 s window: `nb_max_frames` of preprocessor_config.json
        uint("max_window_frames", 3_000)?,
        // PyTorch's LayerNorm default, which the configuration does not state
        (audio("layer_norm_epsilon"), WrittenValue::Float32(1.0e-5)),
    ]);
    let mut report = write_converted(output, &metadata, &planned, &used, &computed)?;
    report.matches_profile = report.bytes == QWEN3_ASR_LENGTH && report.sha256 == QWEN3_ASR_SHA256;
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::sinusoid_table;

    /// The table is the reference's: sines then cosines, position 0 is `0` then `1`, and the
    /// first frequency is 1 (so position 1 is `sin 1` then `cos 1`).
    #[test]
    fn the_sinusoid_table_is_the_references() {
        let table = sinusoid_table(13, 512);
        assert_eq!(table.len(), 13 * 1024);
        assert!(table[..512].iter().all(|value| *value == 0.0));
        assert!(table[512..1024].iter().all(|value| *value == 1.0));
        assert_eq!(table[1024], 1.0_f64.sin() as f32);
        assert_eq!(table[1024 + 512], 1.0_f64.cos() as f32);
        // the last frequency is 1/10000
        assert!((f64::from(table[1024 + 511]) - 1.0e-4_f64.sin()).abs() < 1e-9);
    }
}
