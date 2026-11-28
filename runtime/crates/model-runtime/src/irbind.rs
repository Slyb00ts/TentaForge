// =============================================================================
// File: irbind.rs
// Description: Canonical encodings for the specification types this crate borrows from `tenta-ir`
//              rather than declaring a second time.
// Example: encode_output_pipeline(&manifest.output_transforms, &mut writer)?;
// =============================================================================

//! Four of the fields chapter 19 lists for `ModelBundleManifest` are types `tenta-ir` already
//! owns — the output transform pipeline, the multimodal sequence assembly, the position encoding
//! and the state schema reference. This crate uses those types; it does not declare its own.
//!
//! What it does declare is how they turn into bytes *in this crate's domains*. `tenta-plan` has its
//! own encoding of three of them for the stateful plan-variant fingerprint. The two encodings are
//! not required to agree and must not be derived from each other: they hash into different domains
//! for different questions, and a change that has to invalidate a plan variant is not necessarily a
//! change that has to invalidate a bundle's identity. What *is* required is that no field escapes
//! either one, and `output_pipeline_hashes_every_field` and its siblings hold this side to that by
//! mutating one field at a time and demanding a different digest.

use crate::canonical::CanonicalWrite;
use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use tenta_ir::{
    LayerAssignment, LayeredPositionEncoding, ModelOutputTransformPipeline,
    MultimodalSequenceAssemblySpec, PositionEncodingSpec, PositionScaling, RotaryInterleave,
    RotaryPositionSpec, StateSchemaRef,
};
use tenta_quant::RegisteredSemanticId;
use tenta_security::CanonicalWriter;

fn unencodable<T>(subject: &'static str) -> ModelRuntimeResult<T> {
    Err(ModelRuntimeRefusal::UnencodableSpecification { subject })
}

/// A registry identity: namespace, name, version and the schema hash that pins its meaning.
pub(crate) fn encode_semantic(id: &RegisteredSemanticId, writer: &mut CanonicalWriter) {
    writer.text(id.namespace().as_str());
    writer.text(id.name().as_str());
    writer.u32(id.version().get());
    writer.digest(id.schema_hash());
}

pub(crate) fn encode_state_schema(schema: &StateSchemaRef, writer: &mut CanonicalWriter) {
    encode_semantic(&schema.schema, writer);
    writer.u32(schema.version.get());
}

fn encode_rotary(
    rotary: &RotaryPositionSpec,
    writer: &mut CanonicalWriter,
) -> ModelRuntimeResult<()> {
    writer.u32(rotary.rotary_dim());
    writer.u64(rotary.base().to_bits());
    writer.u32(match rotary.interleave() {
        RotaryInterleave::Interleaved => 1,
        RotaryInterleave::Halved => 2,
        _ => return unencodable("rotary interleave"),
    });
    writer.u32(rotary.original_context());
    match rotary.scaling() {
        PositionScaling::None => writer.u32(1),
        PositionScaling::Linear { factor } => {
            writer.u32(2);
            writer.u64(factor.to_bits());
        }
        PositionScaling::Ntk { factor } => {
            writer.u32(3);
            writer.u64(factor.to_bits());
        }
        _ => return unencodable("position scaling"),
    }
    Ok(())
}

fn encode_position_spec(
    spec: &PositionEncodingSpec,
    writer: &mut CanonicalWriter,
) -> ModelRuntimeResult<()> {
    match spec {
        PositionEncodingSpec::Rotary(rotary) => {
            writer.u32(1);
            encode_rotary(rotary, writer)?;
        }
        PositionEncodingSpec::PartialRotary(partial) => {
            writer.u32(2);
            encode_rotary(&partial.rotary, writer)?;
            writer.u32(partial.fraction.numerator());
            writer.u32(partial.fraction.denominator());
        }
        PositionEncodingSpec::MultiAxisRotary(multi) => {
            writer.u32(3);
            encode_rotary(&multi.rotary, writer)?;
            writer.list(multi.sections.len());
            for section in &multi.sections {
                writer.text(section.name().as_str());
                writer.u32(section.width());
            }
            let entries = multi.axis_mapping.entries();
            writer.list(entries.len());
            for (axis, section) in entries {
                writer.text(axis.as_str());
                writer.text(section.as_str());
            }
        }
        PositionEncodingSpec::Yarn(yarn) => {
            writer.u32(4);
            encode_rotary(&yarn.rotary, writer)?;
            writer.u64(yarn.factor.to_bits());
            writer.u64(yarn.beta_fast.to_bits());
            writer.u64(yarn.beta_slow.to_bits());
            writer.u64(yarn.attention_factor.to_bits());
        }
        PositionEncodingSpec::Relative(relative) => {
            writer.u32(5);
            writer.u32(relative.buckets);
            writer.u32(relative.max_distance);
        }
        PositionEncodingSpec::None => writer.u32(6),
        PositionEncodingSpec::Custom(custom) => {
            writer.u32(7);
            encode_semantic(custom.id(), writer);
        }
        // `PositionEncodingSpec` is `#[non_exhaustive]` upstream, so this arm is reachable only
        // from a build linked against a newer `tenta-ir`. It refuses; it does not fold the unknown
        // variant into a neighbouring tag.
        _ => return unencodable("position encoding"),
    }
    Ok(())
}

/// The layered position encoding of a bundle: the spec plus which layers carry it.
pub(crate) fn encode_position_encodings(
    encodings: &[LayeredPositionEncoding],
    writer: &mut CanonicalWriter,
) -> ModelRuntimeResult<()> {
    writer.list(encodings.len());
    for layered in encodings {
        encode_position_spec(&layered.encoding, writer)?;
        match &layered.layers {
            LayerAssignment::AllLayers => writer.u32(1),
            LayerAssignment::Layers(layers) => {
                writer.u32(2);
                writer.list(layers.len());
                for layer in layers {
                    writer.u32(*layer);
                }
            }
            _ => return unencodable("layer assignment"),
        }
    }
    Ok(())
}

/// The ordered output transform pipeline: both of its fields.
pub(crate) fn encode_output_pipeline(
    pipeline: &ModelOutputTransformPipeline,
    writer: &mut CanonicalWriter,
) {
    // `stages` is a list, and the order of the list *is* the contract chapter 19 says invalidates
    // the fingerprint. It is written positionally and never sorted.
    writer.sequence(&pipeline.stages, |writer, stage| {
        writer.text(stage.kind.as_str());
        encode_semantic(&stage.transform, writer);
    });
    writer.optional(pipeline.ordering_version.as_ref(), |writer, version| {
        writer.u32(version.get());
    });
}

/// The multimodal sequence assembly: all six fields.
pub(crate) fn encode_sequence_assembly(
    assembly: Option<&MultimodalSequenceAssemblySpec>,
    writer: &mut CanonicalWriter,
) {
    writer.optional(assembly, |writer, spec| {
        writer.sequence(&spec.modalities, |writer, modality| {
            writer.text(modality.modality.as_str());
            encode_semantic(&modality.encoder, writer);
        });
        writer.sequence(&spec.placeholders, |writer, placeholder| {
            writer.text(placeholder.modality.as_str());
            writer.u32(placeholder.token);
        });
        writer.sequence(spec.patch_layout.dims(), |writer, dim| writer.u64(*dim));
        writer.optional(spec.spatial_merge.as_ref(), |writer, merge| {
            writer.u32(merge.factor);
        });
        writer.optional(spec.temporal_mapping.as_ref(), |writer, temporal| {
            writer.text(temporal.axis.as_str());
            writer.u32(temporal.stride);
        });
        // The key type is `tenta_tensor::AxisName`, which this crate does not depend on; the
        // pair is collected without naming it so no dependency is added for a type only used here.
        let entries: Vec<_> = spec.position_mapping.entries().iter().collect();
        writer.sequence(&entries, |writer, (axis, section)| {
            writer.text(axis.as_str());
            writer.text(section.as_str());
        });
    });
}
