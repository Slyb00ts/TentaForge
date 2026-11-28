// =============================================================================
// File: tensor_frame.rs
// Description: The canonical ADR-0047 v1 tensor frame with allocation-free borrowed admission and one fallible exact-size writer.
// Example: let frame = TensorFrame::decode(&body)?; let same_bytes = frame.encode()?;
// =============================================================================

use tenta_execution_artifact::{ONNX_GRAPH_TRANSPORT_BOUND, onnx_graph_dtype_width};

const MAGIC: &[u8; 8] = b"TFTRFRM1";
const VERSION: u32 = 1;
const MAX_MODEL_NAME_BYTES: usize = 256;
/// The most tensors one frame carries (ADR-0047).
pub(crate) const MAX_TENSORS: usize = 32;
const DESCRIPTOR_BYTES: usize = 88;

/// Malformed or non-canonical tensor-frame content; no ownership or model authority was granted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorFrameRefusal;

impl core::fmt::Display for TensorFrameRefusal {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        formatter.write_str("invalid tensor frame")
    }
}

impl std::error::Error for TensorFrameRefusal {}

/// One row-major little-endian payload and its ADR-0045 descriptor. Fields supplied by a caller
/// are admitted by [`TensorFrame::from_parts`]; they confer no loaded-port or model authority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameTensor<'a> {
    /// Zero-based position in the frame's port list.
    pub port: u32,
    /// Existing ADR-0045 tensor dtype code.
    pub dtype: u32,
    /// Active dimensions, 0–8. Rank zero is one scalar.
    pub rank: u32,
    /// The active extents, followed only by zero unused slots.
    pub shape: [u64; 8],
    /// Exact opaque payload bytes, with no numeric conversion.
    pub bytes: &'a [u8],
}

/// A validated canonical frame, borrowing its name and payloads with fixed bounded bookkeeping.
/// The catalog and graph-port checks remain separate; zero tensors and an empty name are
/// structurally legal and grant no executable model identity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorFrame<'a> {
    model: &'a str,
    tensors: [Option<FrameTensor<'a>>; MAX_TENSORS],
    count: usize,
    encoded_len: usize,
}

fn align8(length: usize) -> Result<usize, TensorFrameRefusal> {
    length
        .checked_add(7)
        .map(|length| length & !7)
        .ok_or(TensorFrameRefusal)
}

fn fits(length: usize) -> Result<(), TensorFrameRefusal> {
    if u64::try_from(length).map_err(|_| TensorFrameRefusal)? > ONNX_GRAPH_TRANSPORT_BOUND {
        return Err(TensorFrameRefusal);
    }
    Ok(())
}

fn tensor_bytes(dtype: u32, rank: u32, shape: &[u64; 8]) -> Result<usize, TensorFrameRefusal> {
    if rank > 8 {
        return Err(TensorFrameRefusal);
    }
    let mut length = onnx_graph_dtype_width(dtype).ok_or(TensorFrameRefusal)?;
    for (index, extent) in shape.iter().enumerate() {
        if index < rank as usize {
            length = length.checked_mul(*extent).ok_or(TensorFrameRefusal)?;
        } else if *extent != 0 {
            return Err(TensorFrameRefusal);
        }
    }
    usize::try_from(length).map_err(|_| TensorFrameRefusal)
}

struct Reader<'a> {
    remaining: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self {
            remaining: bytes,
            position: 0,
        }
    }

    fn take(&mut self, length: usize) -> Result<&'a [u8], TensorFrameRefusal> {
        let bytes = self.remaining.get(..length).ok_or(TensorFrameRefusal)?;
        self.remaining = self.remaining.get(length..).ok_or(TensorFrameRefusal)?;
        self.position = self
            .position
            .checked_add(length)
            .ok_or(TensorFrameRefusal)?;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, TensorFrameRefusal> {
        let bytes = self.take(4)?.try_into().map_err(|_| TensorFrameRefusal)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn u64(&mut self) -> Result<u64, TensorFrameRefusal> {
        let bytes = self.take(8)?.try_into().map_err(|_| TensorFrameRefusal)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn padding(&mut self) -> Result<(), TensorFrameRefusal> {
        let length = align8(self.position)? - self.position;
        if self.take(length)?.iter().any(|byte| *byte != 0) {
            return Err(TensorFrameRefusal);
        }
        Ok(())
    }
}

/// The longest name a frame carries (ADR-0047 §1).
pub const MAX_FRAME_MODEL_NAME_BYTES: usize = MAX_MODEL_NAME_BYTES;

/// The longest frame prefix: magic, version, name length, a 256-byte name, its padding, the tensor
/// count and its reserved word (ADR-0047 §1, 32–288 B).
pub const MAX_FRAME_PREFIX_BYTES: usize = 288;

/// **The largest canonical frame with a `name_len`-byte name and payloads of at most `payloads`
/// bytes each** (S4d E4: the per-model body bound): its prefix, one 88-byte descriptor per tensor
/// and every payload rounded up to the next 8-byte boundary. An upper bound — the last payload
/// carries no padding — and `None` on overflow, a name past 256 bytes or more than 32 tensors.
#[must_use]
pub fn canonical_frame_bound(
    name_len: usize,
    payloads: impl ExactSizeIterator<Item = u64>,
) -> Option<u64> {
    if name_len > MAX_MODEL_NAME_BYTES || payloads.len() > MAX_TENSORS {
        return None;
    }
    let prefix = align8(20 + name_len).ok()?.checked_add(8)?;
    let table = payloads.len().checked_mul(DESCRIPTOR_BYTES)?;
    let envelope = u64::try_from(prefix.checked_add(table)?).ok()?;
    payloads.into_iter().try_fold(envelope, |total, payload| {
        total.checked_add(payload.checked_add(7)? & !7)
    })
}

fn pad(bytes: &mut Vec<u8>) {
    while !bytes.len().is_multiple_of(8) {
        bytes.push(0);
    }
}

impl<'a> TensorFrame<'a> {
    /// Admits the entire canonical envelope before allocating or copying any payload.
    ///
    /// # Errors
    /// `TensorFrameRefusal` for magic/version, extent, UTF-8, descriptor, padding or cover errors.
    pub fn decode(body: &'a [u8]) -> Result<Self, TensorFrameRefusal> {
        fits(body.len())?;
        let mut reader = Reader::new(body);
        if reader.take(8)? != MAGIC || reader.u32()? != VERSION || reader.u32()? != 0 {
            return Err(TensorFrameRefusal);
        }
        let name_len = reader.u32()? as usize;
        if name_len > MAX_MODEL_NAME_BYTES {
            return Err(TensorFrameRefusal);
        }
        let model = core::str::from_utf8(reader.take(name_len)?).map_err(|_| TensorFrameRefusal)?;
        reader.padding()?;
        let count = reader.u32()? as usize;
        if count > MAX_TENSORS || reader.u32()? != 0 {
            return Err(TensorFrameRefusal);
        }
        let table_len = count
            .checked_mul(DESCRIPTOR_BYTES)
            .ok_or(TensorFrameRefusal)?;
        let mut descriptors = Reader::new(reader.take(table_len)?);
        let mut tensors = [None; MAX_TENSORS];
        for (index, destination) in tensors.iter_mut().take(count).enumerate() {
            let port = descriptors.u32()?;
            let dtype = descriptors.u32()?;
            let rank = descriptors.u32()?;
            if port != index as u32 || descriptors.u32()? != 0 {
                return Err(TensorFrameRefusal);
            }
            let mut shape = [0; 8];
            for extent in &mut shape {
                *extent = descriptors.u64()?;
            }
            let length = tensor_bytes(dtype, rank, &shape)?;
            if descriptors.u64()? != length as u64 {
                return Err(TensorFrameRefusal);
            }
            reader.padding()?;
            let bytes = reader.take(length)?;
            *destination = Some(FrameTensor {
                port,
                dtype,
                rank,
                shape,
                bytes,
            });
        }
        if !reader.remaining.is_empty() {
            return Err(TensorFrameRefusal);
        }
        Ok(Self {
            model,
            tensors,
            count,
            encoded_len: body.len(),
        })
    }

    /// Admits caller-owned parts without allocation. Model names and tensors retain their
    /// original bytes; a generic valid frame is not an authenticated or loaded graph request.
    ///
    /// # Errors
    /// `TensorFrameRefusal` if the name, count, port, dtype, shape or complete encoded size fails.
    pub fn from_parts(
        model: &'a str,
        parts: &[FrameTensor<'a>],
    ) -> Result<Self, TensorFrameRefusal> {
        if model.len() > MAX_MODEL_NAME_BYTES || parts.len() > MAX_TENSORS {
            return Err(TensorFrameRefusal);
        }
        let prefix = align8(
            20_usize
                .checked_add(model.len())
                .ok_or(TensorFrameRefusal)?,
        )?
        .checked_add(8)
        .ok_or(TensorFrameRefusal)?;
        let mut encoded_len = parts
            .len()
            .checked_mul(DESCRIPTOR_BYTES)
            .and_then(|table| prefix.checked_add(table))
            .ok_or(TensorFrameRefusal)?;
        let mut tensors = [None; MAX_TENSORS];
        for ((index, part), destination) in parts.iter().enumerate().zip(&mut tensors) {
            if part.port != index as u32
                || tensor_bytes(part.dtype, part.rank, &part.shape)? != part.bytes.len()
            {
                return Err(TensorFrameRefusal);
            }
            encoded_len = align8(encoded_len)?
                .checked_add(part.bytes.len())
                .ok_or(TensorFrameRefusal)?;
            fits(encoded_len)?;
            *destination = Some(*part);
        }
        Ok(Self {
            model,
            tensors,
            count: parts.len(),
            encoded_len,
        })
    }

    /// The exact borrowed model-name bytes interpreted as UTF-8, without normalization.
    #[must_use]
    pub const fn model(&self) -> &'a str {
        self.model
    }

    /// The admitted tensors in descriptor/port order.
    pub fn tensors(&self) -> impl Iterator<Item = &FrameTensor<'a>> {
        self.tensors
            .iter()
            .take(self.count)
            .filter_map(Option::as_ref)
    }

    /// Number of admitted descriptors.
    #[must_use]
    pub const fn tensor_count(&self) -> usize {
        self.count
    }

    /// Exact canonical output size, checked before the writer reserves its one buffer.
    #[must_use]
    pub const fn encoded_len(&self) -> usize {
        self.encoded_len
    }

    /// **The model a frame names, read from its first bytes alone** (S4d E4): magic, version,
    /// reserved word, name length and the UTF-8 name, before the rest of the body is received.
    /// `prefix` is the body's first `min(body, 288)` bytes. Admits nothing else: the whole body is
    /// still decoded by [`Self::decode`] once it has arrived.
    ///
    /// # Errors
    /// `TensorFrameRefusal` when the first bytes are not a v1 frame head or the name does not fit
    /// in `prefix`.
    pub fn prefix_model(prefix: &'a [u8]) -> Result<&'a str, TensorFrameRefusal> {
        let mut reader = Reader::new(prefix);
        if reader.take(8)? != MAGIC || reader.u32()? != VERSION || reader.u32()? != 0 {
            return Err(TensorFrameRefusal);
        }
        let name_len = reader.u32()? as usize;
        if name_len > MAX_MODEL_NAME_BYTES {
            return Err(TensorFrameRefusal);
        }
        core::str::from_utf8(reader.take(name_len)?).map_err(|_| TensorFrameRefusal)
    }

    /// **Writes `head` and then this frame's canonical bytes to `sink` without building the frame**
    /// (S4d E3): the prefix and descriptors are written into one fixed stack buffer (at most
    /// 288 + 32 × 88 B), and the payloads are written from the borrowed tensors as they are, with
    /// the zero padding between them, in one vectored stream. Nothing is allocated. The bytes on
    /// the wire equal [`Self::encode`]'s.
    ///
    /// # Errors
    /// The sink's error; a sink that accepts zero bytes is `WriteZero`.
    pub fn write_after<W: std::io::Write>(&self, head: &[u8], sink: &mut W) -> std::io::Result<()> {
        use std::io::IoSlice;
        const ZEROS: [u8; 8] = [0; 8];
        let mut envelope = [0_u8; MAX_FRAME_PREFIX_BYTES + MAX_TENSORS * DESCRIPTOR_BYTES];
        let mut at = 0;
        let mut put = |bytes: &[u8]| {
            if let Some(slot) = envelope.get_mut(at..at + bytes.len()) {
                slot.copy_from_slice(bytes);
            }
            at += bytes.len();
        };
        put(MAGIC);
        put(&VERSION.to_le_bytes());
        put(&0_u32.to_le_bytes());
        put(&(self.model.len() as u32).to_le_bytes());
        put(self.model.as_bytes());
        let padded = (20 + self.model.len() + 7) & !7;
        put(ZEROS
            .get(..padded - 20 - self.model.len())
            .unwrap_or_default());
        put(&(self.count as u32).to_le_bytes());
        put(&0_u32.to_le_bytes());
        for tensor in self.tensors() {
            put(&tensor.port.to_le_bytes());
            put(&tensor.dtype.to_le_bytes());
            put(&tensor.rank.to_le_bytes());
            put(&0_u32.to_le_bytes());
            for extent in tensor.shape {
                put(&extent.to_le_bytes());
            }
            put(&(tensor.bytes.len() as u64).to_le_bytes());
        }
        let envelope = envelope.get(..at).unwrap_or_default();
        // Every part borrows `head`, `envelope`, `ZEROS` or a payload; all outlive the write.
        let mut parts: [&[u8]; 2 + 2 * MAX_TENSORS] = [&[]; 2 + 2 * MAX_TENSORS];
        if let Some(first) = parts.get_mut(..2) {
            first.copy_from_slice(&[head, envelope]);
        }
        let mut count = 2;
        let mut position = envelope.len();
        for tensor in self.tensors() {
            let aligned = (position + 7) & !7;
            if let Some(pair) = parts.get_mut(count..count + 2) {
                pair.copy_from_slice(&[
                    ZEROS.get(..aligned - position).unwrap_or_default(),
                    tensor.bytes,
                ]);
            }
            count += 2;
            position = aligned + tensor.bytes.len();
        }
        let mut slices = parts.map(IoSlice::new);
        let mut pending = slices.get_mut(..count).unwrap_or_default();
        while !pending.is_empty() {
            match sink.write_vectored(pending) {
                Ok(0) => return Err(std::io::ErrorKind::WriteZero.into()),
                Ok(written) => IoSlice::advance_slices(&mut pending, written),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
                Err(error) => return Err(error),
            }
        }
        sink.flush()
    }

    /// Writes the unique canonical representation into one exactly reserved buffer.
    ///
    /// # Errors
    /// The original `TryReserveError`, separately from the constructor's content refusal.
    pub fn encode(&self) -> Result<Vec<u8>, std::collections::TryReserveError> {
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(self.encoded_len)?;
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&VERSION.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&(self.model.len() as u32).to_le_bytes());
        bytes.extend_from_slice(self.model.as_bytes());
        pad(&mut bytes);
        bytes.extend_from_slice(&(self.count as u32).to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        for tensor in self.tensors() {
            bytes.extend_from_slice(&tensor.port.to_le_bytes());
            bytes.extend_from_slice(&tensor.dtype.to_le_bytes());
            bytes.extend_from_slice(&tensor.rank.to_le_bytes());
            bytes.extend_from_slice(&0_u32.to_le_bytes());
            for extent in tensor.shape {
                bytes.extend_from_slice(&extent.to_le_bytes());
            }
            bytes.extend_from_slice(&(tensor.bytes.len() as u64).to_le_bytes());
        }
        for tensor in self.tensors() {
            pad(&mut bytes);
            bytes.extend_from_slice(tensor.bytes);
        }
        Ok(bytes)
    }
}
