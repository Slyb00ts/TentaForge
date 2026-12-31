// =============================================================================
// File: startup_output.rs
// Description: Facts a console can show about the source held by a live session.
// Example: let weights = tenta_serving::startup_output::weights(&model);
// =============================================================================

use crate::{AdmittedModel, QuantizationType};
pub use tenta_device::startup_output::{compact, use_compact_status};
use tenta_model_formats::MetadataValue;

/// Presentation data only. It never selects a model family, device or precision.
#[derive(Debug)]
pub struct WeightDisplay<'a> {
    /// Free text supplied by the producer. Escape controls before displaying it.
    pub name: Option<&'a str>,
    /// Whether the admitted source is a safetensors release.
    pub safetensors: bool,
    /// Optional file preset, distinct from the encoding of any one tensor.
    pub gguf_file_type: Option<u32>,
    /// Distinct encodings of the admitted matrix descriptors in name order.
    pub matrices: Vec<QuantizationType>,
}

/// Read the frozen descriptors. The path could refer to a different file now.
#[must_use]
pub fn weights(model: &AdmittedModel) -> WeightDisplay<'_> {
    let source = model.source();
    let safetensors = source.is_release();
    let name = match source.metadata("general.name") {
        Some(MetadataValue::String(value)) if !value.trim().is_empty() => Some(value.trim()),
        _ => None,
    };
    let gguf_file_type = match source.metadata("general.file_type") {
        Some(MetadataValue::Unsigned(code)) if !safetensors => u32::try_from(*code).ok(),
        _ => None,
    };
    let mut matrices = Vec::new();
    for tensor in source.document().tensors() {
        if tensor.dimensions.len() >= 2 && !matrices.contains(&tensor.quantization) {
            matrices.push(tensor.quantization);
        }
    }
    matrices.sort_unstable_by_key(|encoding| encoding.name());
    WeightDisplay {
        name,
        safetensors,
        gguf_file_type,
        matrices,
    }
}
