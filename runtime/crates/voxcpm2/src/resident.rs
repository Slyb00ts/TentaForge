// =============================================================================
// File: resident.rs
// Description: VoxCPM2's planes laid out for a GPU backend's resident products (ADR-0071): every 256-wide Q8_0 matrix transcoded to ADR-0016's interleaved Q8 step, the rest as the release keeps it, a layer's q, k, v and gate, up planes side by side.
// Example: let arena = ResidentArena::of_gguf(&mut GgufTensors::open(path)?)?;
// =============================================================================

use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{INTERLEAVE_ROWS, ResidentMetadataSource, write_resident_tensor};
use tenta_model_formats::QuantizationType;
use tenta_quant::{Q8_0_BLOCK_BYTES, Q8_0_ELEMENTS};
use tenta_tts::TtsRefusal;

use crate::weights::GgufTensors;

/// ADR-0016's rows a group of the interleaved step (`1 << GROUP_SHIFT`), the shared transcode's.
pub const GROUP_SHIFT: u32 = INTERLEAVE_ROWS.trailing_zeros();
/// A Q8 step is eight `Q8_0` blocks: their eight half scales, then their 256 codes, the same bytes.
const STEP_BLOCKS: usize = 8;
const STEP_COLUMNS: usize = STEP_BLOCKS * Q8_0_ELEMENTS;
const STEP_BYTES: usize = STEP_BLOCKS * Q8_0_BLOCK_BYTES;
/// Every plane starts on this boundary.
const ALIGNMENT: usize = 256;
/// The ADR-0016 codes of the transcode: `Q8_0` in, the Q8 step out.
const SOURCE_Q8_0: u32 = 9;
const DESTINATION_Q8_STEP: u32 = 6;

/// **How a plane is held.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentForm {
    /// ADR-0016's Q8 step, rows interleaved by `1 << GROUP_SHIFT` and padded to whole groups.
    Q8Step,
    /// The release's own `Q8_0` blocks (no whole 256-wide step).
    Q8_0,
    F16,
    F32,
}

/// **One plane of the arena**: its name in the release, its bytes, its form and its matrix shape (`rows × cols`, the
/// file's first axis the columns).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentPlane {
    pub name: String,
    pub offset: usize,
    pub bytes: usize,
    pub form: ResidentForm,
    pub rows: usize,
    pub cols: usize,
}

/// **Every plane of a release in one arena.**
pub struct ResidentArena {
    pub bytes: Vec<u8>,
    pub planes: Vec<ResidentPlane>,
}

fn refused(reason: String) -> TtsRefusal {
    TtsRefusal(reason)
}

/// The planes a backend runs as one product lie together: a layer's `q`, `k`, `v`, then its `gate`, `up`.
fn placement_order(mut names: Vec<String>) -> Vec<String> {
    let rank = |name: &str| -> (String, usize) {
        let joined = [
            ("attn_q.weight", 0),
            ("attn_k.weight", 1),
            ("attn_v.weight", 2),
            ("ffn_gate.weight", 3),
            ("ffn_up.weight", 4),
        ];
        for (suffix, order) in joined {
            if let Some(stem) = name.strip_suffix(suffix) {
                return (stem.to_owned(), order);
            }
        }
        (name.to_owned(), 0)
    };
    names.sort_by_key(|name| rank(name));
    names
}

impl ResidentArena {
    /// **Lays out every tensor of `file`.**
    ///
    /// # Errors
    ///
    /// A tensor of an encoding no plane keeps, or a transcode the shared writer refuses.
    pub fn of_gguf(file: &mut GgufTensors) -> Result<Self, TtsRefusal> {
        let hash = ContentHash::new(
            SchemaId::new("voxcpm2-resident-plane", 1)
                .map_err(|error| refused(error.to_string()))?,
            [0; 32],
        );
        let mut bytes = Vec::new();
        let mut planes = Vec::new();
        for name in placement_order(file.names()) {
            let (quantization, dimensions, source) = file.raw(&name)?;
            let cols = usize::try_from(dimensions.first().copied().unwrap_or(1))
                .map_err(|_| refused(format!("`{name}` is past this host")))?;
            let count: u64 = dimensions.iter().product();
            let rows = usize::try_from(count)
                .map_err(|_| refused(format!("`{name}` is past this host")))?
                / cols.max(1);
            let offset = bytes.len().next_multiple_of(ALIGNMENT);
            bytes.resize(offset, 0);
            let form = match quantization {
                QuantizationType::Q8_0 if cols.is_multiple_of(STEP_COLUMNS) => {
                    let padded = rows.next_multiple_of(INTERLEAVE_ROWS);
                    let steps = cols / STEP_COLUMNS;
                    let length = padded * steps * STEP_BYTES;
                    let record = ResidentMetadataSource {
                        name: name.clone(),
                        source_artifact_hash: hash.clone(),
                        source_byte_offset: 0,
                        source_byte_length: source.len() as u64,
                        source_dimensions: dimensions.clone(),
                        source_encoding: SOURCE_Q8_0,
                        source_content_hash: hash.clone(),
                        destination_span: 0,
                        destination_offset: 0,
                        destination_length: length as u64,
                        destination_rows: padded as u32,
                        destination_columns: cols as u32,
                        destination_groups: steps as u32,
                        destination_encoding: DESTINATION_Q8_STEP,
                        destination_group_shift: GROUP_SHIFT,
                        destination_row_padding: (padded - rows) as u32,
                        destination_block_bytes: STEP_BYTES as u32,
                        destination_alignment: ALIGNMENT as u64,
                    };
                    bytes.resize(offset + length, 0);
                    let destination = bytes
                        .get_mut(offset..)
                        .ok_or_else(|| refused(format!("`{name}` lies past the arena")))?;
                    write_resident_tensor(&record, &source, destination).map_err(|error| {
                        refused(format!("`{name}` is not transcoded: {error:?}"))
                    })?;
                    ResidentForm::Q8Step
                }
                other => {
                    bytes.extend_from_slice(&source);
                    match other {
                        QuantizationType::Q8_0 => ResidentForm::Q8_0,
                        QuantizationType::F16 => ResidentForm::F16,
                        QuantizationType::F32 => ResidentForm::F32,
                        _ => {
                            return Err(refused(format!(
                                "`{name}` is {other:?}, which no plane keeps"
                            )));
                        }
                    }
                }
            };
            planes.push(ResidentPlane {
                name,
                offset,
                bytes: bytes.len() - offset,
                form,
                rows,
                cols,
            });
        }
        Ok(Self { bytes, planes })
    }
}

#[cfg(test)]
mod tests {
    use super::placement_order;

    #[test]
    fn a_layers_joined_planes_lie_together() {
        let names = [
            "tslm.blk.0.ffn_up.weight",
            "tslm.blk.0.attn_v.weight",
            "tslm.blk.1.attn_q.weight",
            "tslm.blk.0.attn_q.weight",
            "tslm.blk.0.ffn_gate.weight",
            "tslm.blk.0.attn_k.weight",
        ]
        .map(str::to_owned)
        .to_vec();
        let order = placement_order(names);
        let at = |name: &str| order.iter().position(|n| n == name).expect("placed");
        assert_eq!(
            at("tslm.blk.0.attn_k.weight"),
            at("tslm.blk.0.attn_q.weight") + 1
        );
        assert_eq!(
            at("tslm.blk.0.attn_v.weight"),
            at("tslm.blk.0.attn_k.weight") + 1
        );
        assert_eq!(
            at("tslm.blk.0.ffn_up.weight"),
            at("tslm.blk.0.ffn_gate.weight") + 1
        );
    }
}
