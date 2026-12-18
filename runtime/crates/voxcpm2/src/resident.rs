// =============================================================================
// File: resident.rs
// Description: VoxCPM2's planes laid out for a GPU backend's resident products (ADR-0071): every 256-wide Q8_0 matrix transcoded to ADR-0016's interleaved Q8 step, every Q4_K matrix to the interleaved Q4_K step and every 128-wide MLX affine matrix to the affine layout (its sidecars owning no bytes), the rest as the release keeps it, a layer's q, k, v and gate, up planes side by side.
// Example: let arena = ResidentArena::of_gguf(&mut GgufTensors::open(path)?)?;
// =============================================================================

use std::collections::HashMap;

use tenta_core_types::{ContentHash, SchemaId};
use tenta_execution_artifact::{
    AffineResident, AffineScaleEncoding, INTERLEAVE_ROWS, ResidentMetadataSource, VOX_AFFINE,
    VOX_AFFINE_CODES, VOX_F16, VOX_F32, VOX_PLANE_ALIGNMENT, VOX_Q4_0, VOX_Q4_K, VOX_Q8_0,
    VoxPlacement, WEIGHTS_SPAN_KIND, affine_setting, affine_sidecar_names, is_affine_sidecar,
    vox_affine_placement, vox_placement, vox_plane_offset, vox_sidecar_placement,
    write_resident_tensor, write_vox_affine,
};
use tenta_model_formats::{GgufMetadata, QuantizationType, TensorDescriptor};
use tenta_tts::TtsRefusal;

use crate::weights::GgufTensors;

/// ADR-0016's rows a group of the interleaved step (`1 << GROUP_SHIFT`), the shared transcode's.
pub const GROUP_SHIFT: u32 = INTERLEAVE_ROWS.trailing_zeros();

/// **How a plane is held**: the artifact's one reading of a source's encodings.
pub use tenta_execution_artifact::VoxPlaneForm as ResidentForm;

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

/// **One plane as the arena lays it**: the plane, and the resident record the `voxcpm2` profile's metadata carries for
/// it (the tensor's range in the file, where it lands in the weights span, its destination encoding and geometry). A
/// resident affine matrix's sidecar is a record with no plane: its pairs are written into its codes' steps.
#[derive(Clone, Debug, PartialEq)]
pub struct PlannedPlane {
    pub plane: Option<ResidentPlane>,
    pub record: ResidentMetadataSource,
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

/// The profile's code of a tensor type a plane keeps.
fn encoding_of(name: &str, quantization: QuantizationType) -> Result<u32, TtsRefusal> {
    match quantization {
        QuantizationType::Q8_0 => Ok(VOX_Q8_0),
        QuantizationType::Q4K => Ok(VOX_Q4_K),
        QuantizationType::Q4_0 => Ok(VOX_Q4_0),
        QuantizationType::F16 => Ok(VOX_F16),
        QuantizationType::F32 => Ok(VOX_F32),
        // an MLX release's affine code words, as the release door names them
        QuantizationType::I32 => Ok(VOX_AFFINE_CODES),
        other => Err(refused(format!(
            "`{name}` is {other:?}, which no plane keeps"
        ))),
    }
}

impl ResidentArena {
    /// **The layout of a release's tensors**: `tensors` is the file's directory, its tensor data at `data_offset`. Every
    /// tensor becomes a plane in the placement order (a layer's joined planes side by side), each on the next 256-byte
    /// boundary, its destination decided by the `voxcpm2` profile's one placement rule
    /// (`tenta_execution_artifact::vox_placement`, an MLX affine matrix's `vox_affine_placement`); a resident affine
    /// matrix's `.scales` and `.biases` follow it as records at its offset with no plane. Each record names `artifact` as
    /// its source and `content(index)` (the index into `tensors`) as its payload's hash; the source range is the tensor's
    /// own bytes in the file.
    ///
    /// # Errors
    ///
    /// A tensor of an encoding no plane keeps, a tensor the placement rule refuses, an affine matrix without its two
    /// sidecars, or a hash `content` refuses.
    pub fn plan(
        tensors: &[TensorDescriptor],
        data_offset: u64,
        artifact: &ContentHash,
        content: impl Fn(usize) -> Result<ContentHash, TtsRefusal>,
    ) -> Result<Vec<PlannedPlane>, TtsRefusal> {
        let mut by_offset: Vec<(u64, &str)> = tensors
            .iter()
            .map(|tensor| (tensor.relative_offset, tensor.name.as_str()))
            .collect();
        by_offset.sort_unstable();
        let index: HashMap<&str, usize> = tensors
            .iter()
            .enumerate()
            .map(|(at, tensor)| (tensor.name.as_str(), at))
            .collect();
        let names = by_offset
            .into_iter()
            .map(|(_, name)| name.to_owned())
            .collect();
        let tensor_of = |name: &str| -> Result<(usize, &TensorDescriptor), TtsRefusal> {
            index
                .get(name)
                .and_then(|at| tensors.get(*at).map(|tensor| (*at, tensor)))
                .ok_or_else(|| refused(format!("`{name}` is not in the directory")))
        };
        let record = |name: &str,
                      at: usize,
                      tensor: &TensorDescriptor,
                      source_encoding: u32,
                      placement: &VoxPlacement,
                      offset: u64|
         -> Result<ResidentMetadataSource, TtsRefusal> {
            Ok(ResidentMetadataSource {
                name: name.to_owned(),
                source_artifact_hash: artifact.clone(),
                source_byte_offset: data_offset
                    .checked_add(tensor.relative_offset)
                    .ok_or_else(|| refused(format!("`{name}` lies past the file")))?,
                source_byte_length: tensor.byte_len,
                source_dimensions: tensor.dimensions.clone(),
                source_encoding,
                source_content_hash: content(at)?,
                destination_span: WEIGHTS_SPAN_KIND,
                destination_offset: offset,
                destination_length: placement.length,
                destination_rows: placement.rows,
                destination_columns: placement.columns,
                destination_groups: placement.groups,
                destination_encoding: placement.encoding,
                destination_group_shift: placement.group_shift,
                destination_row_padding: placement.row_padding,
                destination_block_bytes: placement.block_bytes,
                destination_alignment: VOX_PLANE_ALIGNMENT,
            })
        };
        // the resident affine matrices, by their codes' names: their setting and their two sidecars, which own no plane
        let mut resident_affine: HashMap<String, (VoxPlacement, AffineResident, [String; 2])> =
            HashMap::new();
        for tensor in tensors
            .iter()
            .filter(|tensor| tensor.quantization == QuantizationType::I32)
        {
            let name = tensor.name.as_str();
            let (scales, biases) = affine_sidecar_names(name).ok_or_else(|| {
                refused(format!("`{name}` is affine codes not named `<m>.weight`"))
            })?;
            let (_, scale) = tensor_of(&scales)?;
            let (_, bias) = tensor_of(&biases)?;
            if scale.quantization != bias.quantization || scale.dimensions != bias.dimensions {
                return Err(refused(format!(
                    "`{name}`'s scales and biases are not of one type and shape"
                )));
            }
            let scale_encoding = encoding_of(&scales, scale.quantization)?;
            let header = match scale_encoding {
                VOX_F16 => AffineScaleEncoding::F16,
                _ => {
                    return Err(refused(format!(
                        "`{scales}` is {:?}: the profile keeps half pairs",
                        scale.quantization
                    )));
                }
            };
            let resident = vox_affine_placement(
                &tensor.dimensions,
                tensor.byte_len,
                &scale.dimensions,
                scale_encoding,
            )
            .map_err(|error| refused(format!("`{name}` has no plane: {error}")))?;
            if let Some(placement) = resident {
                let setting = affine_setting(
                    u64::from(placement.columns),
                    &tensor.dimensions,
                    &scale.dimensions,
                )
                .map_err(|error| refused(format!("`{name}` has no setting: {error}")))?
                .with_header(header);
                resident_affine.insert(name.to_owned(), (placement, setting, [scales, biases]));
            }
        }
        let sidecar_of_a_resident: std::collections::HashSet<&str> = resident_affine
            .values()
            .flat_map(|(_, _, sidecars)| sidecars.iter().map(String::as_str))
            .collect();
        let mut cursor = 0_u64;
        let mut planned = Vec::with_capacity(tensors.len());
        for name in placement_order(names) {
            if sidecar_of_a_resident.contains(name.as_str()) {
                continue;
            }
            let (at, tensor) = tensor_of(&name)?;
            let source_encoding = encoding_of(&name, tensor.quantization)?;
            let affine = resident_affine.get(&name);
            let placement = match affine {
                Some((placement, _, _)) => *placement,
                None => vox_placement(source_encoding, &tensor.dimensions, tensor.byte_len)
                    .map_err(|error| refused(format!("`{name}` has no plane: {error}")))?,
            };
            let offset = vox_plane_offset(cursor).map_err(|error| refused(error.to_string()))?;
            let host = |value: u64| {
                usize::try_from(value).map_err(|_| refused(format!("`{name}` is past this host")))
            };
            let plane = ResidentPlane {
                name: name.clone(),
                offset: host(offset)?,
                bytes: host(placement.length)?,
                form: ResidentForm::of(
                    placement.encoding,
                    source_encoding,
                    affine.map(|(_, setting, _)| *setting),
                ),
                rows: host(u64::from(placement.rows - placement.row_padding))?,
                cols: host(u64::from(placement.columns))?,
            };
            planned.push(PlannedPlane {
                plane: Some(plane),
                record: record(&name, at, tensor, source_encoding, &placement, offset)?,
            });
            for sidecar in affine.iter().flat_map(|(_, _, sidecars)| sidecars) {
                let (at, tensor) = tensor_of(sidecar)?;
                let encoding = encoding_of(sidecar, tensor.quantization)?;
                planned.push(PlannedPlane {
                    plane: None,
                    record: record(
                        sidecar,
                        at,
                        tensor,
                        encoding,
                        &vox_sidecar_placement(),
                        offset,
                    )?,
                });
            }
            cursor = offset
                .checked_add(placement.length)
                .ok_or_else(|| refused(format!("`{name}` lies past the arena")))?;
        }
        Ok(planned)
    }

    /// **Lays out every tensor of `file`** by [`Self::plan`] and writes each through the shared ADR-0016 transcode.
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
        let planned = Self::plan(file.header().tensors(), file.data_offset(), &hash, |_| {
            Ok(hash.clone())
        })?;
        let length = planned
            .iter()
            .filter_map(|planned| planned.plane.as_ref())
            .map(|plane| plane.offset + plane.bytes)
            .max()
            .unwrap_or(0);
        let records: HashMap<&str, &ResidentMetadataSource> = planned
            .iter()
            .map(|planned| (planned.record.name.as_str(), &planned.record))
            .collect();
        let mut bytes = vec![0_u8; length];
        let mut planes = Vec::with_capacity(planned.len());
        for PlannedPlane { plane, record } in &planned {
            let Some(plane) = plane else {
                continue;
            };
            let (_, _, source) = file.raw(&plane.name)?;
            let destination = bytes
                .get_mut(plane.offset..plane.offset + plane.bytes)
                .ok_or_else(|| refused(format!("`{}` lies past the arena", plane.name)))?;
            let written = if record.destination_encoding == VOX_AFFINE {
                let (scales, biases) = affine_sidecar_names(&plane.name)
                    .ok_or_else(|| refused(format!("`{}` has no sidecars", plane.name)))?;
                let sidecar = records
                    .get(scales.as_str())
                    .filter(|sidecar| is_affine_sidecar(sidecar))
                    .ok_or_else(|| refused(format!("`{scales}` is not placed")))?;
                let (_, _, scales) = file.raw(&scales)?;
                let (_, _, biases) = file.raw(&biases)?;
                write_vox_affine(record, sidecar, (&source, &scales, &biases), destination)
            } else {
                write_resident_tensor(record, &source, destination)
            };
            written.map_err(|error| {
                refused(format!("`{}` is not transcoded: {error:?}", plane.name))
            })?;
            planes.push(plane.clone());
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
