//! **A deterministic GGUF v3 writer** (TF-P02-079 slice 4).
//!
//! It writes what the PM's decision of 2026-10-06 needs and nothing more: a pinned 16-bit
//! safetensors model is converted once into a `Q8_0` GGUF whose bytes are a pure function of its
//! source files, so the converted file can be pinned by SHA-256 and admitted on the same path as
//! every other frozen model. The same metadata and tensors in the same order always give the same
//! bytes: entries are written in the order given, tensor data follows the directory at the
//! default 32-byte alignment, or at the `general.alignment` the metadata declares (a power of two
//! up to the reader's 4,096), and padding is zero.
//!
//! The writer checks what it writes against the reader's rules — a tensor's byte length must
//! equal what its dimensions and storage code occupy — so a file it writes is one the reader
//! admits.

use std::io::{self, Write};

use super::{DEFAULT_ALIGNMENT, GGUF_MAGIC, MAX_ALIGNMENT, QuantizationType, ValueType};

/// One metadata value the writer can emit.
#[derive(Clone, Debug, PartialEq)]
pub enum WrittenValue {
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    StringArray(Vec<String>),
    Int32Array(Vec<i32>),
    Float32Array(Vec<f32>),
    BoolArray(Vec<bool>),
    /// An array of `u64` (llama.cpp's `qwen4exp.ple.*` hash buffers).
    Uint64Array(Vec<u64>),
}

/// One tensor as the directory declares it: `dimensions` innermost first, as GGUF stores them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PlannedTensor {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub quantization: QuantizationType,
}

impl PlannedTensor {
    /// The bytes the tensor occupies, or `None` for a storage code this writer does not size or a
    /// row that is not a whole number of blocks.
    #[must_use]
    pub fn byte_len(&self) -> Option<u64> {
        let (block, bytes) = match self.quantization {
            // `I32` carries an MLX affine weight's `u32` code words byte for byte (ADR-0016
            // amendment of 2026-10-07, MLX serving).
            QuantizationType::F32 | QuantizationType::I32 => (1, 4),
            QuantizationType::F16 | QuantizationType::Bf16 => (1, 2),
            QuantizationType::Q8_0 => (32, 34),
            // The K-quants are copied whole when a file keeps them (the UD files, TF-P02-089).
            QuantizationType::Q4K => (256, 144),
            QuantizationType::Q5K => (256, 176),
            QuantizationType::Q6K => (256, 210),
            // ggml `MXFP4`, carried code for code from the Quark export (TF-P02-095).
            QuantizationType::Mxfp4 => (32, 17),
            // ggml `NVFP4`, carried code for code from a compressed-tensors export (TF-P02-139).
            QuantizationType::Nvfp4 => (64, 36),
            // The Flash-Next file (TF-P02-138 F2b): its n-gram table's `Q4_0` rows, its expert
            // units as raw bytes and the PLE's three `I64` buffers.
            QuantizationType::Q4_0 => (32, 18),
            QuantizationType::I8 => (1, 1),
            QuantizationType::I64 => (1, 8),
            _ => return None,
        };
        let row = *self.dimensions.first()?;
        if row % block != 0 {
            return None;
        }
        self.dimensions
            .iter()
            .skip(1)
            .try_fold(row / block * bytes, |total, dimension| {
                total.checked_mul(*dimension)
            })
    }
}

/// Why a file was not written.
#[derive(Debug)]
pub enum GgufWriteError {
    Io(io::Error),
    /// A tensor whose length the writer cannot size, named.
    UnsizedTensor(String),
    /// The bytes produced for a tensor were not the length its directory entry declares.
    WrongLength {
        name: String,
        expected: u64,
        actual: u64,
    },
    /// The producer of a tensor's bytes refused, with its reason.
    Producer(String),
    /// A `general.alignment` that is not a `u32` power of two of at most 4,096 bytes.
    Alignment,
}

impl std::fmt::Display for GgufWriteError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(error) => write!(formatter, "{error}"),
            Self::UnsizedTensor(name) => write!(formatter, "tensor `{name}` cannot be sized"),
            Self::WrongLength {
                name,
                expected,
                actual,
            } => write!(
                formatter,
                "tensor `{name}` produced {actual} bytes, its directory entry declares {expected}"
            ),
            Self::Producer(reason) => write!(formatter, "{reason}"),
            Self::Alignment => write!(
                formatter,
                "general.alignment must be a u32 power of two of at most {MAX_ALIGNMENT}"
            ),
        }
    }
}

impl std::error::Error for GgufWriteError {}

impl From<io::Error> for GgufWriteError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

fn string(out: &mut impl Write, text: &str) -> io::Result<()> {
    out.write_all(&(text.len() as u64).to_le_bytes())?;
    out.write_all(text.as_bytes())
}

fn value(out: &mut impl Write, written: &WrittenValue) -> io::Result<()> {
    let kind = |out: &mut dyn Write, kind: ValueType| out.write_all(&(kind as u32).to_le_bytes());
    match written {
        WrittenValue::Uint32(number) => {
            kind(out, ValueType::Uint32)?;
            out.write_all(&number.to_le_bytes())
        }
        WrittenValue::Int32(number) => {
            kind(out, ValueType::Int32)?;
            out.write_all(&number.to_le_bytes())
        }
        WrittenValue::Float32(number) => {
            kind(out, ValueType::Float32)?;
            out.write_all(&number.to_le_bytes())
        }
        WrittenValue::Bool(flag) => {
            kind(out, ValueType::Bool)?;
            out.write_all(&[u8::from(*flag)])
        }
        WrittenValue::String(text) => {
            kind(out, ValueType::String)?;
            string(out, text)
        }
        WrittenValue::StringArray(texts) => {
            kind(out, ValueType::Array)?;
            kind(out, ValueType::String)?;
            out.write_all(&(texts.len() as u64).to_le_bytes())?;
            texts.iter().try_for_each(|text| string(out, text))
        }
        WrittenValue::Int32Array(numbers) => {
            kind(out, ValueType::Array)?;
            kind(out, ValueType::Int32)?;
            out.write_all(&(numbers.len() as u64).to_le_bytes())?;
            numbers
                .iter()
                .try_for_each(|number| out.write_all(&number.to_le_bytes()))
        }
        WrittenValue::Float32Array(numbers) => {
            kind(out, ValueType::Array)?;
            kind(out, ValueType::Float32)?;
            out.write_all(&(numbers.len() as u64).to_le_bytes())?;
            numbers
                .iter()
                .try_for_each(|number| out.write_all(&number.to_le_bytes()))
        }
        WrittenValue::BoolArray(flags) => {
            kind(out, ValueType::Array)?;
            kind(out, ValueType::Bool)?;
            out.write_all(&(flags.len() as u64).to_le_bytes())?;
            flags
                .iter()
                .try_for_each(|flag| out.write_all(&[u8::from(*flag)]))
        }
        WrittenValue::Uint64Array(numbers) => {
            kind(out, ValueType::Array)?;
            kind(out, ValueType::Uint64)?;
            out.write_all(&(numbers.len() as u64).to_le_bytes())?;
            numbers
                .iter()
                .try_for_each(|number| out.write_all(&number.to_le_bytes()))
        }
    }
}

/// A counting writer, so the directory's length is known without a second pass.
struct Counted<W> {
    inner: W,
    written: u64,
}

impl<W: Write> Write for Counted<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let written = self.inner.write(bytes)?;
        self.written += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

fn pad(out: &mut Counted<impl Write>, alignment: u64) -> io::Result<()> {
    let padding = (alignment - out.written % alignment) % alignment;
    out.write_all(&vec![0_u8; padding as usize])
}

/// The alignment the metadata declares (`general.alignment`, which the reader honours), else the
/// default 32 bytes.
fn declared_alignment(metadata: &[(String, WrittenValue)]) -> Result<u64, GgufWriteError> {
    match metadata.iter().find(|(key, _)| key == "general.alignment") {
        None => Ok(DEFAULT_ALIGNMENT),
        Some((_, WrittenValue::Uint32(value)))
            if value.is_power_of_two() && u64::from(*value) <= MAX_ALIGNMENT =>
        {
            Ok(u64::from(*value))
        }
        Some(_) => Err(GgufWriteError::Alignment),
    }
}

/// **Writes one GGUF v3 file**: `metadata` in order, the directory of `tensors`, then each
/// tensor's bytes as `produce(index, &mut buffer)` fills them, in directory order. Returns the
/// number of bytes written.
pub fn write_gguf(
    out: impl Write,
    metadata: &[(String, WrittenValue)],
    tensors: &[PlannedTensor],
    mut produce: impl FnMut(usize, &mut Vec<u8>) -> Result<(), String>,
) -> Result<u64, GgufWriteError> {
    let alignment = declared_alignment(metadata)?;
    let mut out = Counted {
        inner: out,
        written: 0,
    };
    out.write_all(&GGUF_MAGIC)?;
    out.write_all(&3_u32.to_le_bytes())?;
    out.write_all(&(tensors.len() as u64).to_le_bytes())?;
    out.write_all(&(metadata.len() as u64).to_le_bytes())?;
    for (key, written) in metadata {
        string(&mut out, key)?;
        value(&mut out, written)?;
    }
    let mut lengths = Vec::with_capacity(tensors.len());
    let mut offset = 0_u64;
    for tensor in tensors {
        let length = tensor
            .byte_len()
            .ok_or_else(|| GgufWriteError::UnsizedTensor(tensor.name.clone()))?;
        string(&mut out, &tensor.name)?;
        out.write_all(&(tensor.dimensions.len() as u32).to_le_bytes())?;
        for dimension in &tensor.dimensions {
            out.write_all(&dimension.to_le_bytes())?;
        }
        out.write_all(&(tensor.quantization as u32).to_le_bytes())?;
        out.write_all(&offset.to_le_bytes())?;
        lengths.push(length);
        offset += length.div_ceil(alignment) * alignment;
    }
    pad(&mut out, alignment)?;
    let mut buffer = Vec::new();
    for (index, (tensor, length)) in tensors.iter().zip(&lengths).enumerate() {
        buffer.clear();
        produce(index, &mut buffer).map_err(GgufWriteError::Producer)?;
        if buffer.len() as u64 != *length {
            return Err(GgufWriteError::WrongLength {
                name: tensor.name.clone(),
                expected: *length,
                actual: buffer.len() as u64,
            });
        }
        out.write_all(&buffer)?;
        pad(&mut out, alignment)?;
    }
    out.flush()?;
    Ok(out.written)
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use super::{PlannedTensor, WrittenValue, write_gguf};
    use crate::{GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, MetadataValue};
    use crate::{QuantizationType, ValueType};

    #[test]
    fn retained_float_and_bool_arrays_preserve_bits_and_element_types() {
        let expected = [0x80000000_u32, 0xc47a0000, 0x7fc12345];
        let metadata = vec![
            (
                "scores".into(),
                WrittenValue::Float32Array(expected.into_iter().map(f32::from_bits).collect()),
            ),
            (
                "window".into(),
                WrittenValue::BoolArray(vec![true, false, true]),
            ),
        ];
        let mut bytes = Vec::new();
        write_gguf(&mut bytes, &metadata, &[], |_, _| Ok(())).unwrap();
        let length = bytes.len() as u64;
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: length,
            },
            GgufLimits::default(),
        );
        let _ = GgufDocument::read(&mut original, None);
        let document = original.document().unwrap();
        let Some(crate::MetadataArray::Float32(values)) = document.array("scores") else {
            panic!("float32 array");
        };
        assert_eq!(
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            expected
        );
        assert_eq!(
            document.array("window"),
            Some(&crate::MetadataArray::Bool(vec![true, false, true]))
        );
    }

    fn written() -> Vec<u8> {
        let metadata = vec![
            (
                "general.architecture".to_owned(),
                WrittenValue::String("qwen3".to_owned()),
            ),
            ("qwen3.block_count".to_owned(), WrittenValue::Uint32(28)),
            (
                "qwen3.rope.freq_base".to_owned(),
                WrittenValue::Float32(1e6),
            ),
            (
                "tokenizer.ggml.add_bos_token".to_owned(),
                WrittenValue::Bool(false),
            ),
            (
                "tokenizer.ggml.tokens".to_owned(),
                WrittenValue::StringArray(vec!["a".to_owned(), "Ġb".to_owned()]),
            ),
            (
                "tokenizer.ggml.token_type".to_owned(),
                WrittenValue::Int32Array(vec![1, 3]),
            ),
        ];
        let tensors = vec![
            PlannedTensor {
                name: "norm.weight".to_owned(),
                dimensions: vec![3],
                quantization: QuantizationType::F32,
            },
            PlannedTensor {
                name: "blk.0.attn_q.weight".to_owned(),
                dimensions: vec![64, 2],
                quantization: QuantizationType::Q8_0,
            },
        ];
        let mut bytes = Vec::new();
        write_gguf(&mut bytes, &metadata, &tensors, |index, buffer| {
            buffer.resize([12, 136][index], index as u8 + 1);
            Ok(())
        })
        .expect("written");
        bytes
    }

    /// **What the writer writes, the reader admits, with every value and offset as written**, and
    /// the same input writes the same bytes. The F32 tensor of 12 bytes is padded to 32, so the
    /// Q8_0 tensor (2 rows × 2 blocks × 34 bytes) starts at relative offset 32.
    ///
    /// Mutation caught: forgetting the alignment padding between tensors (the second offset is
    /// 12, which the reader refuses); writing a count in the wrong width (the reader fails).
    #[test]
    fn a_written_file_reads_back_as_written() {
        let bytes = written();
        assert_eq!(bytes, written(), "the same input writes the same bytes");
        let length = bytes.len() as u64;
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: length,
            },
            GgufLimits::default(),
        );
        let _ = GgufDocument::read(&mut original, None);
        let document = original.document().expect("the reader admits the file");
        assert_eq!(
            document.metadata("general.architecture"),
            Some(&MetadataValue::String("qwen3".to_owned()))
        );
        assert_eq!(
            document.metadata("qwen3.block_count"),
            Some(&MetadataValue::Unsigned(28))
        );
        assert_eq!(
            document
                .metadata("qwen3.rope.freq_base")
                .and_then(MetadataValue::as_f64),
            Some(1e6)
        );
        assert_eq!(
            document.metadata("tokenizer.ggml.tokens"),
            Some(&MetadataValue::Array {
                element_type: ValueType::String,
                elements: 2
            })
        );
        let tensors = document.tensors();
        assert_eq!(tensors.len(), 2);
        assert_eq!(tensors[1].quantization, QuantizationType::Q8_0);
        assert_eq!(tensors[1].byte_len, 136);
        assert_eq!(tensors[1].relative_offset, 32);
    }

    /// **A declared `general.alignment` places every tensor and the data section on it**, the reader
    /// admits the file at that alignment, and an alignment the reader would refuse is refused before
    /// a byte is written. The Flash-Next file declares 4,096 so each expert unit starts on a page.
    ///
    /// Mutation caught: padding at 32 while declaring 4,096 (the second offset is 32 and the data
    /// section is not page-aligned); sizing `Q4_0`, `I8` or `I64` wrongly (the reader refuses).
    #[test]
    fn a_declared_alignment_places_every_tensor_on_it() {
        let metadata = vec![("general.alignment".to_owned(), WrittenValue::Uint32(4096))];
        let tensors = vec![
            PlannedTensor {
                name: "units".to_owned(),
                dimensions: vec![5000],
                quantization: QuantizationType::I8,
            },
            PlannedTensor {
                name: "rows".to_owned(),
                dimensions: vec![160, 3],
                quantization: QuantizationType::Q4_0,
            },
            PlannedTensor {
                name: "buffer".to_owned(),
                dimensions: vec![3],
                quantization: QuantizationType::I64,
            },
        ];
        let mut bytes = Vec::new();
        write_gguf(&mut bytes, &metadata, &tensors, |index, buffer| {
            buffer.resize([5000, 270, 24][index], index as u8 + 1);
            Ok(())
        })
        .expect("written");
        let length = bytes.len() as u64;
        let mut original = GgufReadConstruction::holding(
            GgufReadInput::Reader {
                reader: Cursor::new(bytes),
                file_len: length,
            },
            GgufLimits::default(),
        );
        let _ = GgufDocument::read(&mut original, None);
        let document = original.document().expect("the reader admits the file");
        assert_eq!(document.data_offset() % 4096, 0);
        let offsets: Vec<u64> = document
            .tensors()
            .iter()
            .map(|tensor| tensor.relative_offset)
            .collect();
        assert_eq!(offsets, vec![0, 8192, 12288]);
        for refused in [0_u32, 96, 8192] {
            let metadata = vec![(
                "general.alignment".to_owned(),
                WrittenValue::Uint32(refused),
            )];
            let mut written = Vec::new();
            assert!(matches!(
                write_gguf(&mut written, &metadata, &tensors, |_, _| Ok(())),
                Err(super::GgufWriteError::Alignment)
            ));
            assert!(written.is_empty(), "nothing is written before the refusal");
        }
    }

    /// A producer that answers a length other than the directory's is refused, naming the tensor.
    #[test]
    fn a_tensor_of_the_wrong_length_is_refused() {
        let tensors = vec![PlannedTensor {
            name: "x".to_owned(),
            dimensions: vec![4],
            quantization: QuantizationType::F32,
        }];
        let refused = write_gguf(Vec::new(), &[], &tensors, |_, buffer| {
            buffer.resize(12, 0);
            Ok(())
        });
        assert!(matches!(
            refused,
            Err(super::GgufWriteError::WrongLength {
                expected: 16,
                actual: 12,
                ..
            })
        ));
        let partial_block = PlannedTensor {
            name: "q".to_owned(),
            dimensions: vec![33],
            quantization: QuantizationType::Q8_0,
        };
        assert_eq!(partial_block.byte_len(), None);
    }
}
