// =============================================================================
// File: safetensors.rs
// Description: The reference's own reader of a Hugging Face model directory — `config.json`, one `model.safetensors` or a sharded set behind `model.safetensors.index.json` — answering tensors as f32 from BF16, F16 or F32 storage.
// Example: let model = ReferenceSafetensors::open(Path::new("<test models>/hf-embed/jinaai__jina-reranker-v3"))?; let norm = model.vector("model.norm.weight", 1024)?;
// =============================================================================

//! **Independent by construction (ADR-0002).** This reader shares no code with the engine's
//! `tenta-model-formats` safetensors reader: it parses the eight-byte header length, the JSON
//! header and the byte ranges itself, with a small JSON parser of its own, and widens BF16 and F16
//! to `f32` by their published bit layouts. A disagreement between the reference and the engine is
//! therefore not a shared misreading of the container.
//!
//! **What it reads.** A safetensors file is `u64` little-endian header length, a JSON object
//! mapping each tensor name to `{ "dtype", "shape", "data_offsets": [begin, end] }` (offsets
//! relative to the end of the header) and an optional `__metadata__`, then the bytes. A sharded
//! model names, in `model.safetensors.index.json`'s `weight_map`, the file each tensor lives in.
//!
//! **What it is for.** It reads the pinned releases the reference is run on, whose every byte is
//! checked against its recorded SHA-256 before a run (`evidence/TF-P02-079/hf-embed-manifest.tsv`),
//! and nothing else. It is not an admission path: it accepts any `__metadata__`, as the engine's
//! reader now accepts `null` too (ADR-0012 amendment of 2026-10-06). It does refuse what would make it read
//! the wrong bytes — a range that disagrees with its shape or leaves its file, a size that
//! overflows, and two tensors that overlap (TF-P02-079 review L-7).

use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// The largest header this reader accepts: the largest of the downloaded models' is under 1 MiB.
const MAX_HEADER_BYTES: u64 = 64 << 20;

/// A JSON value, as this reader's parser answers it.
#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Text(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    /// Parses one JSON document, refusing trailing content.
    pub fn parse(text: &str) -> Result<Self, ReferenceSafetensorsError> {
        let mut parser = Parser {
            bytes: text.as_bytes(),
            at: 0,
            depth: 0,
        };
        let value = parser.value()?;
        parser.blank();
        if parser.at != parser.bytes.len() {
            return Err(ReferenceSafetensorsError::Json("trailing content"));
        }
        Ok(value)
    }

    #[must_use]
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Self::Object(map) => map.get(key),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(value) => Some(*value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_usize(&self) -> Option<usize> {
        self.as_f64()
            .filter(|value| *value >= 0.0 && value.fract() == 0.0 && *value < 9.0e15)
            .map(|value| value as usize)
    }

    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    at: usize,
    depth: usize,
}

impl Parser<'_> {
    fn blank(&mut self) {
        while self
            .bytes
            .get(self.at)
            .is_some_and(|byte| matches!(byte, b' ' | b'\t' | b'\n' | b'\r'))
        {
            self.at += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), ReferenceSafetensorsError> {
        self.blank();
        if self.bytes.get(self.at) == Some(&byte) {
            self.at += 1;
            Ok(())
        } else {
            Err(ReferenceSafetensorsError::Json(
                "an expected delimiter is missing",
            ))
        }
    }

    fn value(&mut self) -> Result<Json, ReferenceSafetensorsError> {
        self.blank();
        self.depth += 1;
        if self.depth > 64 {
            return Err(ReferenceSafetensorsError::Json("nesting deeper than 64"));
        }
        let value = match self.bytes.get(self.at) {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => self.text().map(Json::Text),
            Some(b't') => self.word("true", Json::Bool(true)),
            Some(b'f') => self.word("false", Json::Bool(false)),
            Some(b'n') => self.word("null", Json::Null),
            Some(_) => self.number(),
            None => Err(ReferenceSafetensorsError::Json("a value is missing")),
        };
        self.depth -= 1;
        value
    }

    fn word(&mut self, word: &str, value: Json) -> Result<Json, ReferenceSafetensorsError> {
        if self.bytes[self.at..].starts_with(word.as_bytes()) {
            self.at += word.len();
            Ok(value)
        } else {
            Err(ReferenceSafetensorsError::Json("an unknown literal"))
        }
    }

    fn number(&mut self) -> Result<Json, ReferenceSafetensorsError> {
        let start = self.at;
        while self
            .bytes
            .get(self.at)
            .is_some_and(|byte| matches!(byte, b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9'))
        {
            self.at += 1;
        }
        std::str::from_utf8(&self.bytes[start..self.at])
            .ok()
            .and_then(|text| text.parse::<f64>().ok())
            .map(Json::Number)
            .ok_or(ReferenceSafetensorsError::Json("a malformed number"))
    }

    fn text(&mut self) -> Result<String, ReferenceSafetensorsError> {
        self.expect(b'"')?;
        let mut out = String::new();
        loop {
            let byte = *self
                .bytes
                .get(self.at)
                .ok_or(ReferenceSafetensorsError::Json("an unterminated string"))?;
            self.at += 1;
            match byte {
                b'"' => return Ok(out),
                b'\\' => {
                    let escape = *self
                        .bytes
                        .get(self.at)
                        .ok_or(ReferenceSafetensorsError::Json("an unterminated escape"))?;
                    self.at += 1;
                    match escape {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let mut code = self.hex4()?;
                            if (0xd800..0xdc00).contains(&code)
                                && self.bytes[self.at..].starts_with(b"\\u")
                            {
                                self.at += 2;
                                let low = self.hex4()?;
                                // A high surrogate followed by anything but a low one is not a
                                // character (review L-7: it underflowed before).
                                if !(0xdc00..0xe000).contains(&low) {
                                    return Err(ReferenceSafetensorsError::Json(
                                        "a high surrogate without its low half",
                                    ));
                                }
                                code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                            }
                            out.push(char::from_u32(code).unwrap_or('\u{fffd}'));
                        }
                        _ => return Err(ReferenceSafetensorsError::Json("an unknown escape")),
                    }
                }
                _ => {
                    // the rest of a multi-byte character is copied as it stands
                    let start = self.at - 1;
                    let mut end = self.at;
                    while self
                        .bytes
                        .get(end)
                        .is_some_and(|next| (next & 0xc0) == 0x80)
                    {
                        end += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.bytes[start..end]).map_err(|_| {
                        ReferenceSafetensorsError::Json("a string that is not UTF-8")
                    })?);
                    self.at = end;
                }
            }
        }
    }

    fn hex4(&mut self) -> Result<u32, ReferenceSafetensorsError> {
        let digits = self
            .bytes
            .get(self.at..self.at + 4)
            .and_then(|digits| std::str::from_utf8(digits).ok())
            .and_then(|digits| u32::from_str_radix(digits, 16).ok())
            .ok_or(ReferenceSafetensorsError::Json(
                "a malformed unicode escape",
            ))?;
        self.at += 4;
        Ok(digits)
    }

    fn array(&mut self) -> Result<Json, ReferenceSafetensorsError> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.blank();
        if self.bytes.get(self.at) == Some(&b']') {
            self.at += 1;
            return Ok(Json::Array(items));
        }
        loop {
            items.push(self.value()?);
            self.blank();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b']') => {
                    self.at += 1;
                    return Ok(Json::Array(items));
                }
                _ => return Err(ReferenceSafetensorsError::Json("an unterminated array")),
            }
        }
    }

    fn object(&mut self) -> Result<Json, ReferenceSafetensorsError> {
        self.expect(b'{')?;
        let mut map = BTreeMap::new();
        self.blank();
        if self.bytes.get(self.at) == Some(&b'}') {
            self.at += 1;
            return Ok(Json::Object(map));
        }
        loop {
            self.blank();
            let key = self.text()?;
            self.expect(b':')?;
            let value = self.value()?;
            if map.insert(key, value).is_some() {
                return Err(ReferenceSafetensorsError::Json("a key named twice"));
            }
            self.blank();
            match self.bytes.get(self.at) {
                Some(b',') => self.at += 1,
                Some(b'}') => {
                    self.at += 1;
                    return Ok(Json::Object(map));
                }
                _ => return Err(ReferenceSafetensorsError::Json("an unterminated object")),
            }
        }
    }
}

/// The storage of one tensor, as its header names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredType {
    Bf16,
    F16,
    F32,
    /// The packed codes of an MLX quantized weight (TF-P02-079, MLX).
    U32,
    /// An MX mode's scales; read only to be named, never as values.
    U8,
    /// An integer table a model carries beside its weights (Whisper's `alignment_heads`); named,
    /// never read as values.
    I64,
}

impl StoredType {
    const fn width(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::U32 => 4,
            Self::I64 => 8,
        }
    }
}

/// One tensor: its file, storage, shape and absolute byte range.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StoredTensor {
    pub file: PathBuf,
    pub stored: StoredType,
    pub shape: Vec<usize>,
    pub begin: u64,
    pub end: u64,
}

/// A Hugging Face model directory: its configuration and every tensor of its safetensors files.
pub struct ReferenceSafetensors {
    directory: PathBuf,
    config: Json,
    tensors: BTreeMap<String, StoredTensor>,
}

impl ReferenceSafetensors {
    /// Opens `directory`: `config.json`, and `model.safetensors` or the files
    /// `model.safetensors.index.json` names.
    pub fn open(directory: &Path) -> Result<Self, ReferenceSafetensorsError> {
        let config = Json::parse(&read_text(&directory.join("config.json"))?)?;
        let index = directory.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if index.exists() {
            let index = Json::parse(&read_text(&index)?)?;
            let Some(Json::Object(map)) = index.get("weight_map") else {
                return Err(ReferenceSafetensorsError::Json(
                    "an index with no weight map",
                ));
            };
            let mut files: Vec<PathBuf> = map
                .values()
                .filter_map(Json::as_text)
                .map(|name| directory.join(name))
                .collect();
            files.sort();
            files.dedup();
            files
        } else {
            vec![directory.join("model.safetensors")]
        };
        let mut tensors = BTreeMap::new();
        for file in files {
            for (name, tensor) in read_header(&file)? {
                if tensors.insert(name.clone(), tensor).is_some() {
                    return Err(ReferenceSafetensorsError::TensorNamedTwice(name));
                }
            }
        }
        Ok(Self {
            directory: directory.to_path_buf(),
            config,
            tensors,
        })
    }

    /// Opens one more safetensors file beside the model's — a projector shipped apart, say —
    /// whose tensors are added under their own names.
    pub fn with_file(mut self, file: &Path) -> Result<Self, ReferenceSafetensorsError> {
        for (name, tensor) in read_header(file)? {
            if self.tensors.insert(name.clone(), tensor).is_some() {
                return Err(ReferenceSafetensorsError::TensorNamedTwice(name));
            }
        }
        Ok(self)
    }

    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    #[must_use]
    pub const fn config(&self) -> &Json {
        &self.config
    }

    /// A configuration number, refused when absent.
    pub fn config_usize(&self, key: &'static str) -> Result<usize, ReferenceSafetensorsError> {
        self.config
            .get(key)
            .and_then(Json::as_usize)
            .ok_or(ReferenceSafetensorsError::ConfigMissing(key))
    }

    /// A configuration number as `f64`, refused when absent.
    pub fn config_f64(&self, key: &'static str) -> Result<f64, ReferenceSafetensorsError> {
        self.config
            .get(key)
            .and_then(Json::as_f64)
            .ok_or(ReferenceSafetensorsError::ConfigMissing(key))
    }

    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor(&self, name: &str) -> Result<&StoredTensor, ReferenceSafetensorsError> {
        self.tensors
            .get(name)
            .ok_or_else(|| ReferenceSafetensorsError::TensorMissing(name.to_owned()))
    }

    /// Every tensor name, in order.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// A tensor of exactly `shape`, widened to `f32`, row-major as stored. An MLX quantized weight
    /// — packed `U32` codes with `.scales` and `.biases` beside them — is dequantized
    /// ([`crate::mlx`]), with its bits and group read off `shape`, the model's declared width, and
    /// held to `config.json`'s `quantization` when it has one.
    pub fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ReferenceSafetensorsError> {
        let tensor = self.tensor(name)?;
        if tensor.stored == StoredType::U32 {
            return self.read_mlx(name, shape);
        }
        if matches!(tensor.stored, StoredType::U8 | StoredType::I64) {
            return Err(ReferenceSafetensorsError::Quantization(format!(
                "`{name}` is stored as bytes, which this reader does not read as values"
            )));
        }
        if tensor.shape != shape {
            return Err(ReferenceSafetensorsError::ShapeMismatch {
                name: name.to_owned(),
                expected: shape.to_vec(),
                found: tensor.shape.clone(),
            });
        }
        let mut file = File::open(&tensor.file)?;
        file.seek(SeekFrom::Start(tensor.begin))?;
        let length = usize::try_from(tensor.end - tensor.begin)
            .map_err(|_| ReferenceSafetensorsError::Header("a tensor longer than memory"))?;
        let mut bytes = vec![0u8; length];
        file.read_exact(&mut bytes)?;
        Ok(widen(tensor.stored, &bytes))
    }

    /// **The shape a tensor holds as values**: its stored shape, or for an MLX quantized weight —
    /// packed into `u32` words, whose stored width is not the model's — its rows by the declared
    /// width `columns`, which reading it then holds to the stored shapes.
    pub fn logical_shape(
        &self,
        name: &str,
        columns: usize,
    ) -> Result<Vec<usize>, ReferenceSafetensorsError> {
        let tensor = self.tensor(name)?;
        Ok(match (tensor.stored, tensor.shape.as_slice()) {
            (StoredType::U32, [rows, _]) => vec![*rows, columns],
            _ => tensor.shape.clone(),
        })
    }

    /// The stored bytes of a tensor, whatever its storage.
    pub fn bytes(&self, name: &str) -> Result<Vec<u8>, ReferenceSafetensorsError> {
        let tensor = self.tensor(name)?;
        let mut file = File::open(&tensor.file)?;
        file.seek(SeekFrom::Start(tensor.begin))?;
        let length = usize::try_from(tensor.end - tensor.begin)
            .map_err(|_| ReferenceSafetensorsError::Header("a tensor longer than memory"))?;
        let mut bytes = vec![0u8; length];
        file.read_exact(&mut bytes)?;
        Ok(bytes)
    }

    /// **The affine quantization of an MLX weight `[rows, columns]`**: from its stored shapes and
    /// the declared width, and equal to what `config.json` declares for it — its own override, or
    /// the file's `bits` and `group_size` — when it declares one. A weight with no biases is an MX
    /// mode, which this reader does not dequantize.
    pub fn mlx_affine(
        &self,
        name: &str,
        rows: usize,
        columns: usize,
    ) -> Result<crate::mlx::Affine, ReferenceSafetensorsError> {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let words = self.tensor(name)?;
        let scales = self.tensor(&format!("{base}.scales"))?;
        if !self.has(&format!("{base}.biases")) {
            return Err(ReferenceSafetensorsError::Quantization(format!(
                "`{name}` has no biases: an MX mode, not the affine one"
            )));
        }
        let (word_columns, scale_columns) = match (words.shape.as_slice(), scales.shape.as_slice())
        {
            ([word_rows, word_columns], [scale_rows, scale_columns])
                if *word_rows == rows && *scale_rows == rows =>
            {
                (*word_columns, *scale_columns)
            }
            _ => {
                return Err(ReferenceSafetensorsError::ShapeMismatch {
                    name: name.to_owned(),
                    expected: vec![rows, columns],
                    found: words.shape.clone(),
                });
            }
        };
        let affine = crate::mlx::Affine::of_shapes(columns, word_columns, scale_columns)
            .map_err(|error| ReferenceSafetensorsError::Quantization(error.to_string()))?;
        if let Some(declared) = self.config.get("quantization") {
            let own = declared.get(base);
            if own.and_then(Json::as_bool) == Some(false) {
                return Err(ReferenceSafetensorsError::Quantization(format!(
                    "`{name}` is quantized while `config.json` says its module is not"
                )));
            }
            let source = own
                .filter(|value| matches!(value, Json::Object(_)))
                .unwrap_or(declared);
            let bits = source.get("bits").and_then(Json::as_usize);
            let group = source.get("group_size").and_then(Json::as_usize);
            let mode = source
                .get("mode")
                .and_then(Json::as_text)
                .unwrap_or("affine");
            if mode != "affine"
                || bits.is_some_and(|bits| bits != affine.bits() as usize)
                || group.is_some_and(|group| group != affine.group())
            {
                return Err(ReferenceSafetensorsError::Quantization(format!(
                    "`{name}` stores {} bits at group {}, and `config.json` declares {bits:?} at \
                     {group:?} in mode {mode}",
                    affine.bits(),
                    affine.group()
                )));
            }
        }
        Ok(affine)
    }

    fn read_mlx(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, ReferenceSafetensorsError> {
        let [rows, columns] = shape else {
            return Err(ReferenceSafetensorsError::Quantization(format!(
                "`{name}` is a quantized weight read as {} dimensions",
                shape.len()
            )));
        };
        let affine = self.mlx_affine(name, *rows, *columns)?;
        let base = name.strip_suffix(".weight").unwrap_or(name);
        let words: Vec<u32> = self
            .bytes(name)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect();
        let groups = columns / affine.group();
        let scales = self.read(&format!("{base}.scales"), &[*rows, groups])?;
        let biases = self.read(&format!("{base}.biases"), &[*rows, groups])?;
        crate::mlx::dequantize(&words, &scales, &biases, affine, *rows, *columns)
            .map_err(|error| ReferenceSafetensorsError::Quantization(error.to_string()))
    }

    /// A one-dimensional tensor of `length` values.
    pub fn vector(&self, name: &str, length: usize) -> Result<Vec<f32>, ReferenceSafetensorsError> {
        self.read(name, &[length])
    }
}

/// Widens stored values to `f32`: BF16 is the high half of an `f32`; F16 by its published layout.
#[must_use]
pub fn widen(stored: StoredType, bytes: &[u8]) -> Vec<f32> {
    match stored {
        StoredType::F32 => bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect(),
        StoredType::Bf16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| f32::from_bits(u32::from(u16::from_le_bytes([half[0], half[1]])) << 16))
            .collect(),
        StoredType::F16 => bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| f16_to_f32(u16::from_le_bytes([half[0], half[1]])))
            .collect(),
        // Integer storage is never read as values: `read` dequantizes the one it reads.
        StoredType::U32 | StoredType::U8 | StoredType::I64 => Vec::new(),
    }
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    sign * match exponent {
        0 => mantissa * 2.0_f32.powi(-24),
        31 if mantissa == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + mantissa / 1024.0) * 2.0_f32.powi(exponent - 15),
    }
}

fn read_text(path: &Path) -> Result<String, ReferenceSafetensorsError> {
    Ok(std::fs::read_to_string(path)?)
}

fn read_header(path: &Path) -> Result<Vec<(String, StoredTensor)>, ReferenceSafetensorsError> {
    let mut file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut length = [0u8; 8];
    file.read_exact(&mut length)?;
    let header_len = u64::from_le_bytes(length);
    if header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
        return Err(ReferenceSafetensorsError::Header(
            "a header longer than its file or the bound",
        ));
    }
    let mut header = vec![0u8; header_len as usize];
    file.read_exact(&mut header)?;
    let header = Json::parse(
        std::str::from_utf8(&header)
            .map_err(|_| ReferenceSafetensorsError::Header("a header not UTF-8"))?,
    )?;
    let Json::Object(map) = header else {
        return Err(ReferenceSafetensorsError::Header(
            "a header that is not an object",
        ));
    };
    let data_start = 8 + header_len;
    let mut tensors = Vec::new();
    for (name, entry) in map {
        if name == "__metadata__" {
            continue;
        }
        let stored = match entry.get("dtype").and_then(Json::as_text) {
            Some("BF16") => StoredType::Bf16,
            Some("F16") => StoredType::F16,
            Some("F32") => StoredType::F32,
            Some("U32") => StoredType::U32,
            Some("U8") => StoredType::U8,
            Some("I64") => StoredType::I64,
            other => {
                return Err(ReferenceSafetensorsError::UnsupportedType(
                    name,
                    other.unwrap_or("none").to_owned(),
                ));
            }
        };
        let shape: Vec<usize> = match entry.get("shape") {
            Some(Json::Array(dims)) => dims
                .iter()
                .map(Json::as_usize)
                .collect::<Option<_>>()
                .ok_or(ReferenceSafetensorsError::Header("a malformed shape"))?,
            _ => return Err(ReferenceSafetensorsError::Header("a tensor with no shape")),
        };
        let (begin, end) = match entry.get("data_offsets") {
            Some(Json::Array(offsets)) if offsets.len() == 2 => (
                offsets[0]
                    .as_usize()
                    .ok_or(ReferenceSafetensorsError::Header("an offset"))? as u64,
                offsets[1]
                    .as_usize()
                    .ok_or(ReferenceSafetensorsError::Header("an offset"))? as u64,
            ),
            _ => {
                return Err(ReferenceSafetensorsError::Header(
                    "a tensor with no offsets",
                ));
            }
        };
        // **Checked arithmetic** (review L-7): a shape whose product, or whose byte count, does not
        // fit is refused rather than wrapped.
        let bytes = shape
            .iter()
            .try_fold(1_usize, |product, extent| product.checked_mul(*extent))
            .and_then(|elements| elements.checked_mul(stored.width()))
            .ok_or(ReferenceSafetensorsError::Header(
                "a shape whose size overflows",
            ))?;
        if end < begin
            || usize::try_from(end - begin).ok() != Some(bytes)
            || data_start
                .checked_add(end)
                .is_none_or(|last| last > file_len)
        {
            return Err(ReferenceSafetensorsError::Header(
                "a byte range that disagrees with its shape or leaves its file",
            ));
        }
        tensors.push((
            name,
            StoredTensor {
                file: path.to_path_buf(),
                stored,
                shape,
                begin: data_start + begin,
                end: data_start + end,
            },
        ));
    }
    // **No two tensors share a byte** (review L-7): in order of their first byte, each starts at or
    // after the one before ends.
    let mut ranges: Vec<(u64, u64)> = tensors
        .iter()
        .map(|(_, tensor)| (tensor.begin, tensor.end))
        .collect();
    ranges.sort_unstable();
    if ranges.windows(2).any(|pair| pair[1].0 < pair[0].1) {
        return Err(ReferenceSafetensorsError::Header(
            "two tensors whose bytes overlap",
        ));
    }
    Ok(tensors)
}

/// Why the reference's safetensors reader refused.
#[derive(Debug)]
pub enum ReferenceSafetensorsError {
    Io(std::io::Error),
    Json(&'static str),
    Header(&'static str),
    ConfigMissing(&'static str),
    TensorMissing(String),
    TensorNamedTwice(String),
    UnsupportedType(String, String),
    /// An MLX quantized weight this reader cannot dequantize as declared.
    Quantization(String),
    ShapeMismatch {
        name: String,
        expected: Vec<usize>,
        found: Vec<usize>,
    },
}

impl fmt::Display for ReferenceSafetensorsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "safetensors I/O: {error}"),
            Self::Json(why) => write!(formatter, "JSON: {why}"),
            Self::Header(why) => write!(formatter, "safetensors header: {why}"),
            Self::ConfigMissing(key) => write!(formatter, "config.json has no `{key}`"),
            Self::TensorMissing(name) => write!(formatter, "no tensor `{name}`"),
            Self::TensorNamedTwice(name) => write!(formatter, "tensor `{name}` is named twice"),
            Self::Quantization(reason) => write!(formatter, "MLX quantization: {reason}"),
            Self::UnsupportedType(name, stored) => {
                write!(
                    formatter,
                    "tensor `{name}` is stored as {stored}, which this reads not"
                )
            }
            Self::ShapeMismatch {
                name,
                expected,
                found,
            } => write!(
                formatter,
                "tensor `{name}` is {found:?}, and {expected:?} was expected"
            ),
        }
    }
}

impl std::error::Error for ReferenceSafetensorsError {}

impl From<std::io::Error> for ReferenceSafetensorsError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(test)]
mod tests {
    use super::{Json, ReferenceSafetensorsError, StoredType, read_header, widen};

    /// One safetensors file of the given header and `bytes` bytes of data, in the system's
    /// temporary directory under `name`.
    fn file_of(name: &str, header: &str, bytes: usize) -> std::path::PathBuf {
        let path = std::env::temp_dir().join(format!(
            "tenta-reference-{}-{name}.safetensors",
            std::process::id()
        ));
        let mut contents = (header.len() as u64).to_le_bytes().to_vec();
        contents.extend_from_slice(header.as_bytes());
        contents.resize(contents.len() + bytes, 0);
        std::fs::write(&path, contents).expect("a temporary file");
        path
    }

    /// **The header is refused where it would make the reader read the wrong bytes** (TF-P02-079
    /// review L-7): a range that disagrees with its shape, two tensors that share bytes, and a
    /// shape whose size overflows. Two well-formed neighbours are read.
    ///
    /// Mutation caught: removing the range-against-shape clause, the overlap rule or the checked
    /// product.
    #[test]
    fn the_header_is_refused_where_it_would_read_the_wrong_bytes() {
        let read = |name: &str, header: &str, bytes: usize| {
            let path = file_of(name, header, bytes);
            let answer = read_header(&path);
            std::fs::remove_file(&path).expect("removed");
            answer
        };
        let good = r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F16", "shape": [2, 2], "data_offsets": [8, 16]}}"#;
        assert_eq!(read("good", good, 16).expect("two neighbours").len(), 2);
        for (name, header) in [
            (
                "short",
                r#"{"a": {"dtype": "F32", "shape": [3], "data_offsets": [0, 8]}}"#,
            ),
            (
                "overlap",
                r#"{"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}, "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}"#,
            ),
            (
                "overflow",
                r#"{"a": {"dtype": "F32", "shape": [4294967296, 4294967296, 4], "data_offsets": [0, 8]}}"#,
            ),
        ] {
            assert!(
                matches!(
                    read(name, header, 16),
                    Err(ReferenceSafetensorsError::Header(_))
                ),
                "{name} was read"
            );
        }
    }

    /// A high surrogate escape with no low half is refused, not a panic (review L-7).
    #[test]
    fn a_lone_high_surrogate_is_refused() {
        assert!(Json::parse(r#"{"a": "\ud800\u0041"}"#).is_err());
        assert_eq!(
            Json::parse(r#"{"a": "\ud83d\ude00"}"#)
                .expect("a pair")
                .get("a")
                .and_then(Json::as_text),
            Some("\u{1f600}")
        );
    }

    #[test]
    fn json_reads_the_shapes_a_config_and_a_header_use() {
        let value =
            Json::parse(r#"{"a": [1, 2.5, -3e2], "b": {"c": "x\"éy"}, "d": true, "e": null}"#)
                .expect("a document");
        assert_eq!(
            value.get("a"),
            Some(&Json::Array(vec![
                Json::Number(1.0),
                Json::Number(2.5),
                Json::Number(-300.0)
            ]))
        );
        assert_eq!(
            value
                .get("b")
                .and_then(|b| b.get("c"))
                .and_then(Json::as_text),
            Some("x\"éy")
        );
        assert_eq!(value.get("d").and_then(Json::as_bool), Some(true));
        assert!(Json::parse("{\"a\": 1} x").is_err());
        assert!(Json::parse("{\"a\": 1, \"a\": 2}").is_err());
    }

    #[test]
    fn stored_halves_widen_by_their_published_layouts() {
        // BF16 0x3f80 is 1.0; F16 0x3c00 is 1.0 and 0x0001 the smallest subnormal
        assert_eq!(widen(StoredType::Bf16, &[0x80, 0x3f]), vec![1.0]);
        assert_eq!(widen(StoredType::Bf16, &[0x00, 0xc0]), vec![-2.0]);
        assert_eq!(widen(StoredType::F16, &[0x00, 0x3c]), vec![1.0]);
        assert_eq!(
            widen(StoredType::F16, &[0x01, 0x00]),
            vec![2.0_f32.powi(-24)]
        );
        assert_eq!(widen(StoredType::F32, &1.5_f32.to_le_bytes()), vec![1.5]);
    }
}
