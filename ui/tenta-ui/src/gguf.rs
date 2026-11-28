// =============================================================================
// File: gguf.rs
// Description: Reads the metadata block of a GGUF file (v2/v3) without touching the tensors.
// Example: let info = read_info(Path::new("model.gguf"))?; println!("{}", info.quantization);
// =============================================================================

//! The model library shows what a file is (architecture, quantization, trained context, whether it
//! is a chat model or an embedding model) from the file itself, never from its name. Every length
//! in the file is untrusted: counts and sizes are bounded before anything is allocated, and values
//! the UI does not need are skipped with a seek, not read.

use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const MAX_KV: u64 = 20_000;
const MAX_TENSORS: u64 = 200_000;
const MAX_KEY: u64 = 1024;
const MAX_KEPT_STRING: u64 = 256 * 1024;

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufInfo {
    pub version: u32,
    pub tensors: u64,
    pub architecture: String,
    pub name: String,
    pub size_label: String,
    pub quantization: String,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub block_count: Option<u64>,
    pub has_chat_template: bool,
    /// The chat template mentions `<think>`: the model separates reasoning from its answer.
    pub template_thinks: bool,
    /// The file declares a pooling type: an embedding / reranking encoder, not a text generator.
    pub pooling: bool,
    /// `<arch>.attention.causal`: false means every position sees the whole input (an encoder).
    pub causal: Option<bool>,
    /// The file carries a sequence-classification head (`cls.output.weight`): a reranker.
    pub score_head: bool,
    /// The file carries a separate output projection (`output.weight`); tied-head models have none.
    pub lm_head: bool,
}

#[derive(Debug)]
pub enum GgufError {
    Io(io::Error),
    Invalid(&'static str),
}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        GgufError::Io(e)
    }
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "{e}"),
            GgufError::Invalid(m) => write!(f, "not a readable GGUF file: {m}"),
        }
    }
}

enum Value {
    U(u64),
    S(String),
    Skipped,
}

fn u32le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn u64le<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn scalar_size(kind: u32) -> Option<u64> {
    Some(match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// Reads one value of `kind`, keeping it only when `keep` (small integers and bounded strings).
fn value<R: Read + Seek>(r: &mut R, kind: u32, keep: bool, depth: u8) -> Result<Value, GgufError> {
    if let Some(size) = scalar_size(kind) {
        if keep && matches!(kind, 0 | 2 | 4 | 10 | 1 | 3 | 5 | 11 | 7) {
            let mut b = [0u8; 8];
            r.read_exact(&mut b[..size as usize])?;
            return Ok(Value::U(u64::from_le_bytes(b)));
        }
        r.seek(SeekFrom::Current(size as i64))?;
        return Ok(Value::Skipped);
    }
    match kind {
        8 => {
            let len = u64le(r)?;
            if keep && len <= MAX_KEPT_STRING {
                let mut buf = vec![0u8; len as usize];
                r.read_exact(&mut buf)?;
                Ok(Value::S(String::from_utf8_lossy(&buf).into_owned()))
            } else {
                r.seek(SeekFrom::Current(i64::try_from(len).map_err(|_| GgufError::Invalid("string length"))?))?;
                // A string we did not keep is still a string of that length; remember only that it exists.
                Ok(if keep { Value::S(String::new()) } else { Value::Skipped })
            }
        }
        9 => {
            if depth > 1 {
                return Err(GgufError::Invalid("nested arrays"));
            }
            let element = u32le(r)?;
            let count = u64le(r)?;
            if let Some(size) = scalar_size(element) {
                let bytes = count.checked_mul(size).ok_or(GgufError::Invalid("array size"))?;
                r.seek(SeekFrom::Current(i64::try_from(bytes).map_err(|_| GgufError::Invalid("array size"))?))?;
            } else {
                for _ in 0..count {
                    value(r, element, false, depth + 1)?;
                }
            }
            Ok(Value::Skipped)
        }
        _ => Err(GgufError::Invalid("unknown value type")),
    }
}

pub fn quantization_name(file_type: u64) -> String {
    match file_type {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        32 => "BF16",
        38 => "MXFP4",
        39 => "NVFP4",
        other => return format!("ftype {other}"),
    }
    .to_owned()
}

pub fn read_info(path: &Path) -> Result<GgufInfo, GgufError> {
    let mut r = BufReader::new(File::open(path)?);
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(GgufError::Invalid("bad magic"));
    }
    let version = u32le(&mut r)?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::Invalid("unsupported version"));
    }
    let tensors = u64le(&mut r)?;
    let kv_count = u64le(&mut r)?;
    if kv_count > MAX_KV {
        return Err(GgufError::Invalid("implausible metadata count"));
    }
    let mut info = GgufInfo { version, tensors, ..Default::default() };
    let mut file_type = None;
    let mut ints: Vec<(String, u64)> = Vec::new();
    for _ in 0..kv_count {
        let key_len = u64le(&mut r)?;
        if key_len > MAX_KEY {
            return Err(GgufError::Invalid("key too long"));
        }
        let mut key = vec![0u8; key_len as usize];
        r.read_exact(&mut key)?;
        let key = String::from_utf8_lossy(&key).into_owned();
        let kind = u32le(&mut r)?;
        let wanted = matches!(key.as_str(), "general.architecture" | "general.name" | "general.size_label" | "general.file_type" | "tokenizer.chat_template")
            || key.ends_with(".context_length")
            || key.ends_with(".embedding_length")
            || key.ends_with(".block_count")
            || key.ends_with(".pooling_type")
            || key.ends_with(".attention.causal");
        match (key.as_str(), value(&mut r, kind, wanted, 0)?) {
            ("general.architecture", Value::S(s)) => info.architecture = s,
            ("general.name", Value::S(s)) => info.name = s,
            ("general.size_label", Value::S(s)) => info.size_label = s,
            ("general.file_type", Value::U(n)) => file_type = Some(n),
            ("tokenizer.chat_template", Value::S(s)) => {
                info.has_chat_template = true;
                info.template_thinks = s.contains("<think>");
            }
            (k, Value::U(n)) if wanted => {
                if k.ends_with(".pooling_type") {
                    info.pooling = true;
                }
                if k.ends_with(".attention.causal") {
                    info.causal = Some(n != 0);
                }
                ints.push((k.to_owned(), n));
            }
            _ => {}
        }
    }
    let arch_key = |suffix: &str| ints.iter().find(|(k, _)| *k == format!("{}.{suffix}", info.architecture)).map(|(_, n)| *n);
    info.context_length = arch_key("context_length");
    info.embedding_length = arch_key("embedding_length");
    info.block_count = arch_key("block_count");
    info.quantization = file_type.map(quantization_name).unwrap_or_default();
    // The tensor table follows the metadata: name, dimensions, type, offset. Only names matter here.
    for _ in 0..tensors.min(MAX_TENSORS) {
        let len = u64le(&mut r)?;
        if len > MAX_KEY {
            return Err(GgufError::Invalid("tensor name too long"));
        }
        let mut name = vec![0u8; len as usize];
        r.read_exact(&mut name)?;
        match name.as_slice() {
            b"cls.output.weight" => info.score_head = true,
            b"output.weight" => info.lm_head = true,
            _ => {}
        }
        let dims = u32le(&mut r)?;
        if dims > 8 {
            return Err(GgufError::Invalid("tensor rank"));
        }
        r.seek(SeekFrom::Current(i64::from(dims) * 8 + 4 + 8))?;
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn string(buf: &mut Vec<u8>, s: &str) {
        buf.extend((s.len() as u64).to_le_bytes());
        buf.extend(s.as_bytes());
    }

    fn kv_str(buf: &mut Vec<u8>, key: &str, v: &str) {
        string(buf, key);
        buf.extend(8u32.to_le_bytes());
        string(buf, v);
    }

    fn kv_u32(buf: &mut Vec<u8>, key: &str, v: u32) {
        string(buf, key);
        buf.extend(4u32.to_le_bytes());
        buf.extend(v.to_le_bytes());
    }

    fn sample(extra_kv: impl FnOnce(&mut Vec<u8>) -> u64) -> Vec<u8> {
        let mut body = Vec::new();
        kv_str(&mut body, "general.architecture", "llama");
        kv_str(&mut body, "general.name", "Tiny");
        kv_u32(&mut body, "general.file_type", 15);
        kv_u32(&mut body, "llama.context_length", 8192);
        kv_u32(&mut body, "llama.block_count", 22);
        // An array of strings, like a tokenizer vocabulary: must be skipped, not kept.
        string(&mut body, "tokenizer.ggml.tokens");
        body.extend(9u32.to_le_bytes());
        body.extend(8u32.to_le_bytes());
        body.extend(3u64.to_le_bytes());
        for t in ["a", "bb", "ccc"] {
            string(&mut body, t);
        }
        let more = extra_kv(&mut body);
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend(7u64.to_le_bytes()); // tensors
        out.extend((6 + more).to_le_bytes());
        out.extend(body);
        // The tensor table: seven entries, one of which is a classification head.
        for name in ["token_embd.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.ffn_up.weight", "output_norm.weight", "cls.output.weight"] {
            string(&mut out, name);
            out.extend(2u32.to_le_bytes());
            out.extend(8u64.to_le_bytes());
            out.extend(8u64.to_le_bytes());
            out.extend(0u32.to_le_bytes());
            out.extend(0u64.to_le_bytes());
        }
        out
    }

    fn read(bytes: &[u8]) -> Result<GgufInfo, GgufError> {
        let path = std::env::temp_dir().join(format!("tenta-gguf-{}-{:?}.gguf", std::process::id(), std::thread::current().id()));
        File::create(&path).unwrap().write_all(bytes).unwrap();
        let result = read_info(&path);
        std::fs::remove_file(path).ok();
        result
    }

    #[test]
    fn reads_the_fields_the_library_shows_and_skips_the_vocabulary() {
        let info = read(&sample(|_| 0)).unwrap();
        assert_eq!((info.architecture.as_str(), info.name.as_str(), info.quantization.as_str()), ("llama", "Tiny", "Q4_K_M"));
        assert_eq!((info.context_length, info.block_count, info.tensors), (Some(8192), Some(22), 7));
        assert!(!info.pooling && !info.has_chat_template);
        assert!(info.score_head && !info.lm_head, "tensor names are read from the table after the metadata");
    }

    #[test]
    fn a_pooling_type_marks_an_encoder_and_a_think_template_marks_a_reasoner() {
        let enc = read(&sample(|b| {
            kv_u32(b, "llama.pooling_type", 1);
            1
        }))
        .unwrap();
        assert!(enc.pooling);
        let bidirectional = read(&sample(|b| {
            string(b, "llama.attention.causal");
            b.extend(7u32.to_le_bytes());
            b.push(0);
            1
        }))
        .unwrap();
        assert_eq!(bidirectional.causal, Some(false));
        let think = read(&sample(|b| {
            kv_str(b, "tokenizer.chat_template", "{{ '<think>' }} hi");
            1
        }))
        .unwrap();
        assert!(think.has_chat_template && think.template_thinks);
    }

    #[test]
    fn hostile_files_are_refused_without_allocating_what_they_claim() {
        assert!(read(b"NOPE").is_err());
        let mut huge_count = b"GGUF".to_vec();
        huge_count.extend(3u32.to_le_bytes());
        huge_count.extend(0u64.to_le_bytes());
        huge_count.extend(u64::MAX.to_le_bytes());
        assert!(matches!(read(&huge_count), Err(GgufError::Invalid(_))));
        let mut huge_key = b"GGUF".to_vec();
        huge_key.extend(3u32.to_le_bytes());
        huge_key.extend(0u64.to_le_bytes());
        huge_key.extend(1u64.to_le_bytes());
        huge_key.extend(u64::MAX.to_le_bytes());
        assert!(matches!(read(&huge_key), Err(GgufError::Invalid(_))));
    }
}
