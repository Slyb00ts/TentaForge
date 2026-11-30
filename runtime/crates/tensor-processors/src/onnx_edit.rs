// =============================================================================
// File: onnx_edit.rs
// Description: The protobuf reading and writing the edits of an ONNX model share: fields with their whole encodings, varints, length-delimited fields and the default operator set.
// Example: let model = fields(onnx)?; let opset = default_opset(&model);
// =============================================================================

//! An edit of a model ([`crate::pick_graph`], [`crate::byte_graph`]) copies every field it does not change by its whole encoding, so the
//! bytes it leaves are the file's own.

/// `ModelProto.graph`.
pub(crate) const MODEL_GRAPH: u64 = 7;
/// `ModelProto.opset_import`.
pub(crate) const MODEL_OPSET_IMPORT: u64 = 8;
/// `GraphProto.node`.
pub(crate) const GRAPH_NODE: u64 = 1;

/// The version of the model's default-domain (`""` or `ai.onnx`) operator set import: `None` for none, for more than one (the model says two
/// things), and for an import that does not parse.
pub(crate) fn default_opset(model: &[ModelField<'_>]) -> Option<u64> {
    let mut found = None;
    for import in model
        .iter()
        .filter(|f| f.number == MODEL_OPSET_IMPORT && f.wire == 2)
    {
        let parts = fields(import.bytes)?;
        let domain = parts.iter().find(|f| f.number == 1 && f.wire == 2);
        if domain.is_some_and(|d| !d.bytes.is_empty() && d.bytes != b"ai.onnx") {
            continue;
        }
        let version = parts.iter().find(|f| f.number == 2 && f.wire == 0)?;
        let mut at = 0;
        read_varint(version.whole, &mut at)?;
        let version = read_varint(version.whole, &mut at)?;
        if found.replace(version).is_some() {
            return None;
        }
    }
    found
}

pub(crate) fn varint(mut value: u64, out: &mut Vec<u8>) {
    loop {
        let byte = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(byte);
            return;
        }
        out.push(byte | 0x80);
    }
}

pub(crate) fn read_varint(bytes: &[u8], at: &mut usize) -> Option<u64> {
    let mut value = 0_u64;
    for shift in (0..70).step_by(7) {
        let byte = *bytes.get(*at)?;
        *at += 1;
        let part = u64::from(byte & 0x7f);
        if shift == 63 && part > 1 {
            return None;
        }
        value |= part.checked_shl(shift)?;
        if byte < 0x80 {
            return Some(value);
        }
    }
    None
}

/// One protobuf field: its number, wire type, payload (a length-delimited field's bytes) and its whole encoding.
pub(crate) struct ModelField<'a> {
    pub(crate) number: u64,
    pub(crate) wire: u64,
    pub(crate) bytes: &'a [u8],
    pub(crate) whole: &'a [u8],
}

pub(crate) fn fields(bytes: &[u8]) -> Option<Vec<ModelField<'_>>> {
    let mut at = 0;
    let mut out = Vec::new();
    while at < bytes.len() {
        let start = at;
        let key = read_varint(bytes, &mut at)?;
        let (number, wire) = (key >> 3, key & 7);
        let mut payload: &[u8] = &[];
        match wire {
            0 => {
                read_varint(bytes, &mut at)?;
            }
            1 => {
                payload = bytes.get(at..at.checked_add(8)?)?;
                at += 8;
            }
            2 => {
                let length = usize::try_from(read_varint(bytes, &mut at)?).ok()?;
                payload = bytes.get(at..at.checked_add(length)?)?;
                at += length;
            }
            5 => {
                payload = bytes.get(at..at.checked_add(4)?)?;
                at += 4;
            }
            _ => return None,
        }
        out.push(ModelField {
            number,
            wire,
            bytes: payload,
            whole: bytes.get(start..at)?,
        });
    }
    Some(out)
}

/// The value of a varint field (`wire` 0).
pub(crate) fn varint_of(field: &ModelField<'_>) -> Option<u64> {
    let mut at = 0;
    read_varint(field.whole, &mut at)?;
    read_varint(field.whole, &mut at)
}

pub(crate) fn length_delimited(number: u64, payload: &[u8], out: &mut Vec<u8>) {
    varint(number << 3 | 2, out);
    varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

pub(crate) fn varint_field(number: u64, value: u64, out: &mut Vec<u8>) {
    varint(number << 3, out);
    varint(value, out);
}
