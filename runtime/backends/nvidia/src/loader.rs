// =============================================================================
// File: loader.rs
// Description: The weight-residency loader of the NVIDIA engine: reads a GGUF file's metadata and tensors and
//              turns a `MXFP4` tensor (ggml blocks of 17 bytes) into the two resident arrays the kernels read,
//              the code bytes and the scale bytes of each row, so that every device load is aligned; GGUF K-quant
//              tensors (`Q4_K`, `Q5_K`, `Q6_K`) are read as their stored ggml blocks.
// Example: let mut file = GgufFile::open(path)?; let (data, scale) = split_mxfp4(&file.read_tensor("blk.0.ffn_up.weight")?);
// =============================================================================

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, Read, Seek, SeekFrom},
    path::Path,
};

/// ggml tensor type codes this loader knows the size of.
pub const GGML_F32: u32 = 0;
pub const GGML_BF16: u32 = 30;
pub const GGML_Q8_0: u32 = 8;
pub const GGML_Q4_K: u32 = 12;
pub const GGML_Q5_K: u32 = 13;
pub const GGML_Q6_K: u32 = 14;
pub const GGML_MXFP4: u32 = 39;
pub const GGML_NVFP4: u32 = 40;

/// A metadata value the engine reads: unsigned or float numbers and strings; every other kind is skipped.
#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    Unsigned(u64),
    Float(f32),
    Text(String),
    Other,
}

/// Where one tensor lives: its dimensions (fastest first), ggml type and absolute byte offset.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GgufTensor {
    pub dims: Vec<u64>,
    pub ty: u32,
    pub offset: u64,
}

/// An open GGUF v3 file.
#[derive(Debug)]
pub struct GgufFile {
    file: File,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: BTreeMap<String, GgufTensor>,
}

fn bad(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn bytes(file: &mut File, n: usize) -> io::Result<Vec<u8>> {
    let mut b = vec![0u8; n];
    file.read_exact(&mut b)?;
    Ok(b)
}

fn read_u32(file: &mut File) -> io::Result<u32> {
    Ok(u32::from_le_bytes(
        bytes(file, 4)?.try_into().map_err(|_| bad("u32"))?,
    ))
}

fn read_u64(file: &mut File) -> io::Result<u64> {
    Ok(u64::from_le_bytes(
        bytes(file, 8)?.try_into().map_err(|_| bad("u64"))?,
    ))
}

fn read_string(file: &mut File) -> io::Result<String> {
    let n = usize::try_from(read_u64(file)?).map_err(|_| bad("string length"))?;
    Ok(String::from_utf8_lossy(&bytes(file, n)?).into_owned())
}

fn read_value(file: &mut File, ty: u32) -> io::Result<MetaValue> {
    Ok(match ty {
        0 | 1 | 7 => MetaValue::Unsigned(u64::from(bytes(file, 1)?[0])),
        2 | 3 => {
            let b = bytes(file, 2)?;
            MetaValue::Unsigned(u64::from(u16::from_le_bytes([b[0], b[1]])))
        }
        4 | 5 => MetaValue::Unsigned(u64::from(read_u32(file)?)),
        6 => MetaValue::Float(f32::from_bits(read_u32(file)?)),
        8 => MetaValue::Text(read_string(file)?),
        10 | 11 => MetaValue::Unsigned(read_u64(file)?),
        12 => {
            read_u64(file)?;
            MetaValue::Other
        }
        9 => {
            let (element, count) = (read_u32(file)?, read_u64(file)?);
            for _ in 0..count {
                read_value(file, element)?;
            }
            MetaValue::Other
        }
        _ => return Err(bad(format!("GGUF value type {ty}"))),
    })
}

impl GgufFile {
    /// Opens `path` and reads its header.
    ///
    /// # Errors
    /// An I/O error, or `InvalidData` for a file that is not GGUF v3.
    pub fn open(path: impl AsRef<Path>) -> io::Result<Self> {
        let mut file = File::open(path)?;
        if bytes(&mut file, 4)? != b"GGUF" {
            return Err(bad("not a GGUF file"));
        }
        if read_u32(&mut file)? != 3 {
            return Err(bad("only GGUF version 3"));
        }
        let (tensor_count, kv_count) = (read_u64(&mut file)?, read_u64(&mut file)?);
        let mut metadata = BTreeMap::new();
        let mut alignment = 32u64;
        for _ in 0..kv_count {
            let key = read_string(&mut file)?;
            let ty = read_u32(&mut file)?;
            let value = read_value(&mut file, ty)?;
            if let ("general.alignment", MetaValue::Unsigned(a)) = (key.as_str(), &value) {
                alignment = *a;
            }
            metadata.insert(key, value);
        }
        let mut listed = Vec::new();
        for _ in 0..tensor_count {
            let name = read_string(&mut file)?;
            let n_dims = read_u32(&mut file)?;
            let dims = (0..n_dims)
                .map(|_| read_u64(&mut file))
                .collect::<io::Result<Vec<_>>>()?;
            let ty = read_u32(&mut file)?;
            let offset = read_u64(&mut file)?;
            listed.push((name, GgufTensor { dims, ty, offset }));
        }
        if alignment == 0 {
            return Err(bad("alignment zero"));
        }
        let data_start = file.stream_position()?.div_ceil(alignment) * alignment;
        let tensors = listed
            .into_iter()
            .map(|(name, mut t)| {
                t.offset += data_start;
                (name, t)
            })
            .collect();
        Ok(Self {
            file,
            metadata,
            tensors,
        })
    }

    /// An unsigned metadata value.
    ///
    /// # Errors
    /// `InvalidData` when the key is absent or not an unsigned number.
    pub fn unsigned(&self, key: &str) -> io::Result<u64> {
        match self.metadata.get(key) {
            Some(MetaValue::Unsigned(v)) => Ok(*v),
            _ => Err(bad(format!("metadata {key} missing or not unsigned"))),
        }
    }

    /// A float metadata value.
    ///
    /// # Errors
    /// `InvalidData` when the key is absent or not a float.
    pub fn float(&self, key: &str) -> io::Result<f32> {
        match self.metadata.get(key) {
            Some(MetaValue::Float(v)) => Ok(*v),
            _ => Err(bad(format!("metadata {key} missing or not a float"))),
        }
    }

    /// The stored bytes of tensor `name`.
    ///
    /// # Errors
    /// `InvalidData` for an unknown tensor or a type whose size is not known, or an I/O error.
    pub fn read_tensor(&mut self, name: &str) -> io::Result<Vec<u8>> {
        let t = self
            .tensors
            .get(name)
            .ok_or_else(|| bad(format!("no tensor {name}")))?
            .clone();
        let elements: u64 = t.dims.iter().product();
        let len = match t.ty {
            GGML_F32 => elements * 4,
            GGML_BF16 => elements * 2,
            GGML_MXFP4 if elements.is_multiple_of(32) => elements / 32 * 17,
            GGML_Q8_0 if elements.is_multiple_of(32) => elements / 32 * 34,
            GGML_Q4_K if elements.is_multiple_of(256) => elements / 256 * 144,
            GGML_Q5_K if elements.is_multiple_of(256) => elements / 256 * 176,
            GGML_Q6_K if elements.is_multiple_of(256) => elements / 256 * 210,
            GGML_NVFP4 if elements.is_multiple_of(64) => elements / 64 * 36,
            _ => {
                return Err(bad(format!(
                    "tensor {name}: type {} has no known size",
                    t.ty
                )));
            }
        };
        self.file.seek(SeekFrom::Start(t.offset))?;
        bytes(
            &mut self.file,
            usize::try_from(len).map_err(|_| bad("tensor too large"))?,
        )
    }
}

/// Splits ggml `MXFP4` blocks (E8M0 scale byte, then sixteen code bytes) into the code bytes and the scale bytes,
/// each in block order.
#[must_use]
pub fn split_mxfp4(blocks: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (mut data, mut scale) = (
        Vec::with_capacity(blocks.len() / 17 * 16),
        Vec::with_capacity(blocks.len() / 17),
    );
    for block in blocks.as_chunks::<17>().0 {
        scale.push(block[0]);
        data.extend_from_slice(&block[1..]);
    }
    (data, scale)
}

/// Splits ggml `NVFP4` blocks (64 elements: four E4M3 scale bytes, then thirty-two code bytes, element `j` of a
/// sixteen-element group in the low nibble of byte `j` and element `j + 8` in its high nibble) into the code bytes
/// (`k / 2` a row, group `g` the eight bytes `8 g ..`) and the scale bytes (`k / 16` a row).
#[must_use]
pub fn split_nvfp4(blocks: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let (mut data, mut scale) = (
        Vec::with_capacity(blocks.len() / 36 * 32),
        Vec::with_capacity(blocks.len() / 36 * 4),
    );
    for block in blocks.as_chunks::<36>().0 {
        scale.extend_from_slice(&block[..4]);
        data.extend_from_slice(&block[4..]);
    }
    (data, scale)
}

/// The value of an IEEE half-precision number given as its bits.
#[must_use]
pub fn f16_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 31);
    let fraction = f32::from(bits & 1023);
    match exponent {
        0 => sign * fraction * 2f32.powi(-24),
        31 => {
            if fraction == 0.0 {
                sign * f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => sign * (1.0 + fraction / 1024.0) * 2f32.powi(exponent - 15),
    }
}

/// Splits ggml `Q8_0` blocks (an `f16` scale, then thirty-two `s8` codes) into the code bytes and the scales as `f32`,
/// each in block order.
#[must_use]
pub fn split_q8_0(blocks: &[u8]) -> (Vec<u8>, Vec<f32>) {
    let (mut codes, mut scales) = (
        Vec::with_capacity(blocks.len() / 34 * 32),
        Vec::with_capacity(blocks.len() / 34),
    );
    for block in blocks.as_chunks::<34>().0 {
        scales.push(f16_value(u16::from_le_bytes([block[0], block[1]])));
        codes.extend_from_slice(&block[2..]);
    }
    (codes, scales)
}

/// The raw little-endian `f32` values of an `F32` tensor's bytes.
#[must_use]
pub fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mxfp4_blocks_split_into_codes_and_scales() {
        let mut blocks = Vec::new();
        for b in 0..3u8 {
            blocks.push(100 + b);
            blocks.extend((0..16).map(|i| b * 16 + i));
        }
        let (data, scale) = split_mxfp4(&blocks);
        assert_eq!(scale, vec![100, 101, 102]);
        assert_eq!(data.len(), 48);
        assert_eq!(&data[16..18], &[16, 17]);
    }

    #[test]
    fn f32_values_decode_little_endian() {
        assert_eq!(f32_values(&1.5f32.to_le_bytes()), vec![1.5]);
    }
}
