// =============================================================================
// File: lib.rs
// Description: Exact model-profile builders for the frozen Bielik and Qwen P01 High IR graphs.
// Example: P01Architecture::from_gguf(&document, profile, &mut construction, &mut budget)
// =============================================================================
#![forbid(unsafe_code)]

//! `from_gguf` and `build_high_graph` write every intermediate value into a retained construction
//! ([`P01ArchitectureConstruction`], [`P01HighGraphConstruction`]) and charge every step to the
//! caller's construction budget before it runs (ADR-0012 amendment of 2026-10-03, original
//! model-load stage ownership; the charge table of
//! `evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/`). A refusal, a budget stop or a
//! panic leaves the partial metadata, layers, lookup names, shapes and nodes in the construction
//! with the original typed `ArchitectureError` or the raw panic payload; the budget cause stays in
//! the lender. The original check order, lookup order and refusals are unchanged.

use std::any::Any;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use tenta_graph::{
    ChargeAmount, ConstructionChargeEvent, ConstructionChargeRequest, ConstructionChargeSite,
    ConstructionCharges, ConstructionInterrupted, ConstructionPhase, GraphError,
    HighGraphConstruction, RetainedPanicView, ValidatedHighGraph, charge_at,
};
use tenta_ir::{
    ElementType, HighNode, HighOperation, NodeId, PositionEncoding, ProjectionRole, StateKind,
    TensorSpec, WeightEncoding, state_effect,
};
use tenta_model_formats::{
    FrozenModelProfile, GgufDocument, MetadataValue, ProfileError, QuantizationType, ValueType,
    validate_frozen_profile,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelFamily {
    Bielik,
    Qwen36,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionWeights {
    pub query: WeightEncoding,
    pub key: WeightEncoding,
    pub value: WeightEncoding,
    pub output: WeightEncoding,
    pub gate: Option<WeightEncoding>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltaWeights {
    pub qkv: WeightEncoding,
    pub alpha: WeightEncoding,
    pub beta: WeightEncoding,
    pub output: WeightEncoding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerMixer {
    Attention(AttentionWeights),
    GatedDeltaNet(DeltaWeights),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlpWeights {
    pub gate: WeightEncoding,
    pub up: WeightEncoding,
    pub down: WeightEncoding,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerSpec {
    pub mixer: LayerMixer,
    pub mlp: MlpWeights,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NumericalParameters {
    rms_norm_epsilon_bits: u32,
    rope_frequency_base_bits: u32,
    pub rotary_dimension: u32,
}

impl NumericalParameters {
    pub fn rms_norm_epsilon(self) -> f32 {
        f32::from_bits(self.rms_norm_epsilon_bits)
    }

    pub fn rope_frequency_base(self) -> f32 {
        f32::from_bits(self.rope_frequency_base_bits)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct P01Architecture {
    pub family: ModelFamily,
    pub source_sha256: [u8; 32],
    pub context_length: u32,
    pub embedding_length: u32,
    pub feed_forward_length: u32,
    pub attention_heads: u32,
    pub kv_heads: u32,
    pub key_length: u32,
    pub value_length: u32,
    pub vocabulary_size: u32,
    pub position_encoding: PositionEncoding,
    pub numerical_parameters: NumericalParameters,
    pub auxiliary_nextn_layers: u32,
    pub token_embedding: WeightEncoding,
    pub output: WeightEncoding,
    pub layers: Vec<LayerSpec>,
}

// =================================================================================================
// from_gguf and its retained construction
// =================================================================================================

/// Every scalar `from_gguf` has read so far, in the order it reads them. `None` is "not read yet".
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ArchitectureMetadataProgress {
    pub total_layers: Option<u32>,
    pub auxiliary_nextn_layers: Option<u32>,
    pub main_layers: Option<u32>,
    pub vocabulary_size: Option<u32>,
    pub position_encoding: Option<PositionEncoding>,
    pub full_attention_interval: Option<u32>,
    pub key_length: Option<u32>,
    pub rotary_dimension: Option<u32>,
    pub rms_norm_epsilon_bits: Option<u32>,
    pub rope_frequency_base_bits: Option<u32>,
    pub context_length: Option<u32>,
    pub embedding_length: Option<u32>,
    pub feed_forward_length: Option<u32>,
    pub attention_heads: Option<u32>,
    pub kv_heads: Option<u32>,
    pub value_length: Option<u32>,
    pub token_embedding: Option<WeightEncoding>,
    pub output: Option<WeightEncoding>,
}

/// The fields of the layer `from_gguf` is reading, before it is pushed as a [`LayerSpec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PartialLayer {
    pub layer: Option<u32>,
    pub has_attention: Option<bool>,
    pub has_delta: Option<bool>,
    pub query: Option<WeightEncoding>,
    pub key: Option<WeightEncoding>,
    pub value: Option<WeightEncoding>,
    pub attention_output: Option<WeightEncoding>,
    pub gate: Option<Option<WeightEncoding>>,
    pub qkv: Option<WeightEncoding>,
    pub alpha: Option<WeightEncoding>,
    pub beta: Option<WeightEncoding>,
    pub delta_output: Option<WeightEncoding>,
    pub mlp_gate: Option<WeightEncoding>,
    pub mlp_up: Option<WeightEncoding>,
    pub mlp_down: Option<WeightEncoding>,
}

/// The retained destination of [`P01Architecture::from_gguf`]. Neither `Clone` nor `Copy`.
#[derive(Debug, Default)]
pub struct P01ArchitectureConstruction {
    state: ArchitectureState,
    completed: Option<P01Architecture>,
    entered: bool,
    stop: Option<ConstructionInterrupted>,
    refusal: Option<ArchitectureError>,
    panic: Option<Box<dyn Any + Send>>,
}

#[derive(Debug, Default)]
struct ArchitectureState {
    metadata: ArchitectureMetadataProgress,
    lookup_names: Vec<String>,
    layer_bases: Vec<String>,
    layers: Vec<LayerSpec>,
    current: PartialLayer,
    lookups: u64,
    progress: Option<ConstructionChargeSite>,
}

impl P01ArchitectureConstruction {
    /// An initialized, empty destination.
    pub fn new() -> Self {
        Self::default()
    }

    pub fn metadata(&self) -> &ArchitectureMetadataProgress {
        &self.state.metadata
    }

    /// Every metadata key and tensor name built for a lookup, in lookup order. A name that a
    /// refusal took over is in that refusal instead.
    pub fn lookup_names(&self) -> &[String] {
        &self.state.lookup_names
    }

    /// The `blk.{layer}` base string of every layer entered.
    pub fn layer_bases(&self) -> &[String] {
        &self.state.layer_bases
    }

    /// The layers pushed so far, or after success the completed architecture's layers.
    pub fn layers(&self) -> &[LayerSpec] {
        match &self.completed {
            Some(architecture) => &architecture.layers,
            None => &self.state.layers,
        }
    }

    /// The reserved layer capacity, once `ReserveLayers` ran.
    pub fn reserved_layers(&self) -> usize {
        self.state.layers.capacity()
    }

    pub fn current_layer(&self) -> &PartialLayer {
        &self.state.current
    }

    /// The site of the last event this construction requested.
    pub fn progress(&self) -> Option<ConstructionChargeSite> {
        self.state.progress
    }

    pub fn interruption(&self) -> Option<ConstructionInterrupted> {
        self.stop
    }

    pub fn refusal(&self) -> Option<&ArchitectureError> {
        self.refusal.as_ref()
    }

    pub fn panic_payload(&self) -> Option<RetainedPanicView<'_>> {
        self.panic.as_deref().map(RetainedPanicView::new)
    }

    pub fn architecture(&self) -> Option<&P01Architecture> {
        self.completed.as_ref()
    }

    /// Moves the completed architecture out, or returns the whole construction when there is none.
    #[expect(
        clippy::result_large_err,
        reason = "The whole original construction returns intact when there is no completed child."
    )]
    pub fn into_architecture(self) -> Result<P01Architecture, Self> {
        match self.completed {
            Some(architecture) => Ok(architecture),
            None => Err(self),
        }
    }
}

enum Halt {
    Charge(ConstructionInterrupted),
    Refused(ArchitectureError),
}

impl From<ConstructionInterrupted> for Halt {
    fn from(stop: ConstructionInterrupted) -> Self {
        Self::Charge(stop)
    }
}

impl From<ArchitectureError> for Halt {
    fn from(error: ArchitectureError) -> Self {
        Self::Refused(error)
    }
}

/// The document, the lender and the lookup-name destination of one `from_gguf` call.
struct Lookups<'call> {
    document: &'call GgufDocument,
    charges: &'call mut dyn ConstructionCharges,
    names: &'call mut Vec<String>,
    ordinal: &'call mut u64,
    progress: &'call mut Option<ConstructionChargeSite>,
    metadata_entries: ChargeAmount,
    tensors: ChargeAmount,
}

impl Lookups<'_> {
    fn charge(
        &mut self,
        event: ConstructionChargeEvent,
        item: u64,
        request: ConstructionChargeRequest,
    ) -> Result<(), Halt> {
        charge_at(
            self.progress,
            self.charges,
            ConstructionChargeSite::new(ConstructionPhase::Architecture, event, item),
            request,
        )?;
        Ok(())
    }

    /// One `MetadataLookup` or `TensorLookup` event: `(1, q, q + scan(n, q), 0)`, then the `q`-byte
    /// name is built into the construction, where the following lookup borrows it.
    fn name(&mut self, event: ConstructionChargeEvent, parts: &[&str]) -> Result<(), Halt> {
        let q = parts.iter().map(|part| part.len()).sum::<usize>();
        let q_units = ChargeAmount::count(q);
        let n = match event {
            ConstructionChargeEvent::TensorLookup => self.tensors,
            _ => self.metadata_entries,
        };
        let ordinal = *self.ordinal;
        *self.ordinal += 1;
        self.charge(
            event,
            ordinal,
            ConstructionChargeRequest::bundle(
                ChargeAmount::of(1),
                q_units,
                q_units + ChargeAmount::scan(n, q_units),
                ChargeAmount::ZERO,
            ),
        )?;
        let mut name = String::with_capacity(q);
        for part in parts {
            name.push_str(part);
        }
        self.names.push(name);
        Ok(())
    }

    fn u32(&mut self, parts: &[&str]) -> Result<u32, Halt> {
        self.name(ConstructionChargeEvent::MetadataLookup, parts)?;
        Ok(required_u32(self.document, self.names)?)
    }

    fn positive_f32_bits(&mut self, parts: &[&str]) -> Result<u32, Halt> {
        self.name(ConstructionChargeEvent::MetadataLookup, parts)?;
        Ok(required_positive_f32_bits(self.document, self.names)?)
    }

    fn array_count(&mut self, parts: &[&str], element_type: ValueType) -> Result<u64, Halt> {
        self.name(ConstructionChargeEvent::MetadataLookup, parts)?;
        Ok(required_array_count(
            self.document,
            self.names,
            element_type,
        )?)
    }

    fn has_tensor(&mut self, parts: &[&str]) -> Result<bool, Halt> {
        self.name(ConstructionChargeEvent::TensorLookup, parts)?;
        Ok(has_tensor(self.document, self.names))
    }

    fn tensor(&mut self, parts: &[&str]) -> Result<WeightEncoding, Halt> {
        self.name(ConstructionChargeEvent::TensorLookup, parts)?;
        Ok(tensor_encoding(self.document, self.names)?)
    }

    fn optional_tensor(&mut self, parts: &[&str]) -> Result<Option<WeightEncoding>, Halt> {
        self.name(ConstructionChargeEvent::TensorLookup, parts)?;
        Ok(optional_tensor_encoding(self.document, self.names)?)
    }
}

impl P01Architecture {
    /// Reads the frozen profile's architecture from `document` into `original`, charging
    /// `charges` before every step. The original check and lookup order is unchanged.
    pub fn from_gguf(
        document: &GgufDocument,
        profile: FrozenModelProfile,
        original: &mut P01ArchitectureConstruction,
        charges: &mut dyn ConstructionCharges,
    ) -> Result<(), ConstructionInterrupted> {
        const PHASE: ConstructionPhase = ConstructionPhase::Architecture;
        if original.entered {
            return Err(ConstructionInterrupted::Protocol { phase: PHASE });
        }
        original.entered = true;
        let state = &mut original.state;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            read_architecture(document, profile, state, charges)
        }));
        let stop = match outcome {
            Ok(Ok(architecture)) => {
                original.completed = Some(architecture);
                return Ok(());
            }
            Ok(Err(Halt::Charge(stop))) => stop,
            Ok(Err(Halt::Refused(error))) => {
                original.refusal = Some(error);
                ConstructionInterrupted::Semantic { phase: PHASE }
            }
            Err(payload) => {
                original.panic = Some(payload);
                ConstructionInterrupted::Panic { phase: PHASE }
            }
        };
        original.stop = Some(stop);
        Err(stop)
    }

    /// Builds this architecture's High graph into `original`, charging `charges` before every
    /// shape and node, and validates it with the same lender.
    pub fn build_high_graph(
        &self,
        sequence_length: u32,
        original: &mut P01HighGraphConstruction,
        charges: &mut dyn ConstructionCharges,
    ) -> Result<(), ConstructionInterrupted> {
        const PHASE: ConstructionPhase = ConstructionPhase::HighGraph;
        if original.entered {
            return Err(ConstructionInterrupted::Protocol { phase: PHASE });
        }
        original.entered = true;
        let state = &mut original.state;
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            self.build_nodes(sequence_length, state, charges)
        }));
        let stop = match outcome {
            Ok(Ok(())) => None,
            Ok(Err(BuildHalt::Charge(stop))) => Some(stop),
            Ok(Err(BuildHalt::Refused(error))) => {
                original.refusal = Some(error);
                Some(ConstructionInterrupted::Semantic { phase: PHASE })
            }
            Ok(Err(BuildHalt::Protocol)) => {
                Some(ConstructionInterrupted::Protocol { phase: PHASE })
            }
            Err(payload) => {
                original.panic = Some(payload);
                Some(ConstructionInterrupted::Panic { phase: PHASE })
            }
        };
        if let Some(stop) = stop {
            original.stop = Some(stop);
            return Err(stop);
        }
        validate_built(original, charges)
    }

    fn build_nodes(
        &self,
        sequence_length: u32,
        state: &mut HighBuildState,
        charges: &mut dyn ConstructionCharges,
    ) -> Result<(), BuildHalt> {
        use ShapeSlot::{Hidden, Logits, Token};
        if sequence_length == 0 || sequence_length > self.context_length {
            return Err(BuildHalt::Refused(
                ArchitectureError::InvalidSequenceLength(sequence_length),
            ));
        }
        let sequence = u64::from(sequence_length);
        state.make_shape(Token, ElementType::U32, &[1, sequence], charges)?;
        state.make_shape(
            Hidden,
            ElementType::F32,
            &[1, sequence, u64::from(self.embedding_length)],
            charges,
        )?;
        let tokens = state.push(
            HighOperation::TokenInput,
            &[],
            NodeOutput::Move(Token),
            &[],
            charges,
        )?;
        let mut current = state.push(
            HighOperation::TokenEmbedding {
                weights: self.token_embedding,
            },
            &[tokens],
            NodeOutput::Clone(Hidden),
            &[],
            charges,
        )?;
        for layer in &self.layers {
            let normalized = state.push(
                HighOperation::RmsNorm,
                &[current],
                NodeOutput::Clone(Hidden),
                &[],
                charges,
            )?;
            let mixed = match layer.mixer {
                LayerMixer::Attention(weights) => {
                    self.build_attention(state, normalized, weights, charges)?
                }
                LayerMixer::GatedDeltaNet(weights) => state.push(
                    HighOperation::GatedDeltaNet {
                        qkv: weights.qkv,
                        alpha: weights.alpha,
                        beta: weights.beta,
                        output: weights.output,
                    },
                    &[normalized],
                    NodeOutput::Clone(Hidden),
                    &[StateKind::Convolution, StateKind::Recurrent],
                    charges,
                )?,
            };
            let residual = state.push(
                HighOperation::ResidualAdd,
                &[current, mixed],
                NodeOutput::Clone(Hidden),
                &[],
                charges,
            )?;
            let ffn_normalized = state.push(
                HighOperation::RmsNorm,
                &[residual],
                NodeOutput::Clone(Hidden),
                &[],
                charges,
            )?;
            let ffn = state.push(
                HighOperation::GatedSiluMlp {
                    gate: layer.mlp.gate,
                    up: layer.mlp.up,
                    down: layer.mlp.down,
                },
                &[ffn_normalized],
                NodeOutput::Clone(Hidden),
                &[],
                charges,
            )?;
            current = state.push(
                HighOperation::ResidualAdd,
                &[residual, ffn],
                NodeOutput::Clone(Hidden),
                &[],
                charges,
            )?;
        }
        let normalized = state.push(
            HighOperation::RmsNorm,
            &[current],
            NodeOutput::Move(Hidden),
            &[],
            charges,
        )?;
        state.make_shape(
            Logits,
            ElementType::F32,
            &[1, sequence, u64::from(self.vocabulary_size)],
            charges,
        )?;
        state.push(
            HighOperation::LogitsProjection {
                weights: self.output,
            },
            &[normalized],
            NodeOutput::Move(Logits),
            &[],
            charges,
        )?;
        Ok(())
    }

    fn build_attention(
        &self,
        state: &mut HighBuildState,
        input: NodeId,
        weights: AttentionWeights,
        charges: &mut dyn ConstructionCharges,
    ) -> Result<NodeId, BuildHalt> {
        use ShapeSlot::{Hidden, Key, Query, Value};
        let sequence = state
            .shapes
            .hidden
            .as_ref()
            .and_then(|hidden| hidden.dimensions.get(1).copied())
            .ok_or(BuildHalt::Protocol)?;
        state.make_shape(
            Query,
            ElementType::F32,
            &[
                1,
                sequence,
                u64::from(self.attention_heads) * u64::from(self.key_length),
            ],
            charges,
        )?;
        state.make_shape(
            Key,
            ElementType::F32,
            &[
                1,
                sequence,
                u64::from(self.kv_heads) * u64::from(self.key_length),
            ],
            charges,
        )?;
        state.make_shape(
            Value,
            ElementType::F32,
            &[
                1,
                sequence,
                u64::from(self.kv_heads) * u64::from(self.value_length),
            ],
            charges,
        )?;
        let query = state.push(
            HighOperation::Projection {
                role: ProjectionRole::Query,
                weights: weights.query,
            },
            &[input],
            NodeOutput::Clone(Query),
            &[],
            charges,
        )?;
        let key = state.push(
            HighOperation::Projection {
                role: ProjectionRole::Key,
                weights: weights.key,
            },
            &[input],
            NodeOutput::Clone(Key),
            &[],
            charges,
        )?;
        let value = state.push(
            HighOperation::Projection {
                role: ProjectionRole::Value,
                weights: weights.value,
            },
            &[input],
            NodeOutput::Move(Value),
            &[],
            charges,
        )?;
        let query = state.push(
            HighOperation::Rotary {
                encoding: self.position_encoding,
            },
            &[query],
            NodeOutput::Clone(Query),
            &[],
            charges,
        )?;
        let key = state.push(
            HighOperation::Rotary {
                encoding: self.position_encoding,
            },
            &[key],
            NodeOutput::Move(Key),
            &[],
            charges,
        )?;
        let attention = state.push(
            HighOperation::CausalAttention { gate: weights.gate },
            &[query, key, value],
            NodeOutput::Move(Query),
            &[StateKind::KvCache],
            charges,
        )?;
        state.push(
            HighOperation::Projection {
                role: ProjectionRole::AttentionOutput,
                weights: weights.output,
            },
            &[attention],
            NodeOutput::Clone(Hidden),
            &[],
            charges,
        )
    }
}

/// Hands the built nodes to the nested High validation child. A refusal stays in the child, where
/// `P01HighGraphConstruction::graph_refusal` borrows it; the parent keeps no copy.
fn validate_built(
    original: &mut P01HighGraphConstruction,
    charges: &mut dyn ConstructionCharges,
) -> Result<(), ConstructionInterrupted> {
    let nodes = std::mem::take(&mut original.state.nodes);
    let validation = original
        .validation
        .insert(HighGraphConstruction::holding(nodes));
    if let Err(stop) = ValidatedHighGraph::new(validation, charges) {
        original.stop = Some(stop);
        return Err(stop);
    }
    Ok(())
}

/// **The small Qwen3.5 hybrids carry no P01 contract** (TF-P02-077): their head is tied to the
/// embedding, which the P01 architecture contract (a separate `output.weight`) does not describe;
/// they are served through the resident profile `qwen35-hybrid` alone.
/// OLMoE (ADR-0066) is served through the execution path; it has no P01 generation contract.
const OLMOE_HAS_NO_P01_CONTRACT: &str =
    "the OLMoE profile has no P01 generation contract (ADR-0066)";
/// Gemma 4 (ADR-0016 amendment of 2026-12-02) is served through its resident profile `gemma4-text` alone.
const GEMMA4_HAS_NO_P01_CONTRACT: &str =
    "the Gemma 4 text profile has no P01 generation contract (ADR-0016 amendment of 2026-12-02)";
const QWEN35_SMALL_HAS_NO_P01_CONTRACT: &str =
    "the small Qwen3.5 hybrids are served through their resident profile and carry no P01 contract";

/// The refusal of the P01 architecture contract for the dense `qwen3` encoder identities
/// (TF-P02-079): the contract describes the two P01 generator families, and an encoder's typed
/// contract is not written. Refused by name rather than read as either family.
const QWEN3_ENCODER_HAS_NO_P01_CONTRACT: &str = "the encoder identities (qwen3, Llama bidirectional and RoBERTa) have no P01 architecture contract";

/// The original `from_gguf` statement order, each lookup charged before it runs.
fn read_architecture(
    document: &GgufDocument,
    profile: FrozenModelProfile,
    state: &mut ArchitectureState,
    charges: &mut dyn ConstructionCharges,
) -> Result<P01Architecture, Halt> {
    use ConstructionChargeEvent as Event;
    let tensors = document.tensors();
    let mut lookups = Lookups {
        document,
        charges,
        names: &mut state.lookup_names,
        ordinal: &mut state.lookups,
        progress: &mut state.progress,
        metadata_entries: ChargeAmount::count(document.metadata_entries().len()),
        tensors: ChargeAmount::count(tensors.len()),
    };
    let metadata = &mut state.metadata;

    // ProfileSizing: one pass over the tensor names, sizing the opaque profile call.
    let t = lookups.tensors;
    lookups.charge(
        Event::ProfileSizing,
        0,
        ConstructionChargeRequest::bundle(
            ChargeAmount::ZERO,
            ChargeAmount::ZERO,
            t + 1,
            ChargeAmount::ZERO,
        ),
    )?;
    let mut name_bytes = ChargeAmount::ZERO;
    let mut longest = 0_usize;
    for tensor in tensors {
        name_bytes = name_bytes + ChargeAmount::count(tensor.name.len());
        longest = longest.max(tensor.name.len());
    }
    // ProfileCall: the opaque validate_frozen_profile, with the (1, Lmax) reservation of the
    // name an UnexpectedTensor would clone.
    let m = lookups.metadata_entries;
    let architecture_key = ChargeAmount::count("general.architecture".len());
    let prefix_length = ChargeAmount::count(profile.architecture().len());
    let rotary_key = ChargeAmount::count(profile.rope_frequency_base_key().len());
    lookups.charge(
        Event::ProfileCall,
        0,
        ConstructionChargeRequest::bundle(
            ChargeAmount::of(1),
            ChargeAmount::count(longest),
            ChargeAmount::of(36)
                + ChargeAmount::scan(m, architecture_key)
                + ChargeAmount::equal(prefix_length, prefix_length)
                + ChargeAmount::scan(m, rotary_key)
                + (t + name_bytes) * 2,
            ChargeAmount::ZERO,
        ),
    )?;
    validate_frozen_profile(document, profile).map_err(ArchitectureError::Profile)?;

    let prefix = profile.architecture();
    let total_layers = lookups.u32(&[prefix, ".block_count"])?;
    metadata.total_layers = Some(total_layers);
    let auxiliary_nextn_layers = match profile {
        FrozenModelProfile::EmbeddingGemma2Q8
        | FrozenModelProfile::EmbeddingGemma2UdQ4KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ5KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple
        | FrozenModelProfile::EmbeddingGemma2Bf16Q8
        | FrozenModelProfile::EmbeddingGemma2SafetensorsQ8
        | FrozenModelProfile::EmbeddingGemma2Mlx4Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx5Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx6Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx8Bit => {
            return Err(ArchitectureError::InvalidConfig(
                "the Gemma embedding encoder has no P01 generation contract",
            )
            .into());
        }
        FrozenModelProfile::BielikQ4Km | FrozenModelProfile::Bielik7BQ4Km => 0,
        // this file carries no multi-token prediction block, so none of its blocks are auxiliary
        FrozenModelProfile::Qwen3827BQ4Km
        | FrozenModelProfile::Qwen3827BMxfp4
        | FrozenModelProfile::Qwen3827BNvfp4 => 0,
        FrozenModelProfile::Qwen36Nvfp4 => lookups.u32(&["qwen35.nextn_predict_layers"])?,
        FrozenModelProfile::JinaV5SmallQ5Km
        | FrozenModelProfile::Qwen3Reranker06BQ5Km
        | FrozenModelProfile::JinaV5SmallRetrievalQ8
        | FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
        | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit
        | FrozenModelProfile::Qwen3Reranker06BQ8
        | FrozenModelProfile::JinaV5SmallTextMatchingQ8
        | FrozenModelProfile::JinaRerankerV3Q8
        | FrozenModelProfile::JinaRerankerV3MlxQ8
        | FrozenModelProfile::Qwen3Reranker4BQ8
        | FrozenModelProfile::Qwen3Reranker4BBf16
        | FrozenModelProfile::NemotronEmbed1bQ8
        | FrozenModelProfile::NemotronRerank1bQ8
        | FrozenModelProfile::PolishRerankerRobertaV3F32 => {
            return Err(ArchitectureError::InvalidConfig(QWEN3_ENCODER_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Qwen35_08BQ4Km
        | FrozenModelProfile::Qwen35_4BQ4Km
        | FrozenModelProfile::Qwen3827BStockQ4Km => {
            return Err(ArchitectureError::InvalidConfig(QWEN35_SMALL_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Olmoe1b7bQ4Km => {
            return Err(ArchitectureError::InvalidConfig(OLMOE_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Gemma4E2bQatQ4_0 | FrozenModelProfile::Gemma4E4bQatQ4_0 => {
            return Err(ArchitectureError::InvalidConfig(GEMMA4_HAS_NO_P01_CONTRACT).into());
        }
    };
    metadata.auxiliary_nextn_layers = Some(auxiliary_nextn_layers);
    let main_layers = total_layers
        .checked_sub(auxiliary_nextn_layers)
        .ok_or(ArchitectureError::InvalidConfig("nextn layer count"))?;
    if main_layers == 0 {
        return Err(ArchitectureError::InvalidConfig("main layer count").into());
    }
    metadata.main_layers = Some(main_layers);
    let vocabulary_size = match profile {
        FrozenModelProfile::EmbeddingGemma2Q8
        | FrozenModelProfile::EmbeddingGemma2UdQ4KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ5KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple
        | FrozenModelProfile::EmbeddingGemma2Bf16Q8
        | FrozenModelProfile::EmbeddingGemma2SafetensorsQ8
        | FrozenModelProfile::EmbeddingGemma2Mlx4Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx5Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx6Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx8Bit => {
            return Err(ArchitectureError::InvalidConfig(
                "the Gemma embedding encoder has no P01 generation contract",
            )
            .into());
        }
        FrozenModelProfile::BielikQ4Km | FrozenModelProfile::Bielik7BQ4Km => {
            lookups.u32(&["llama.vocab_size"])?
        }
        FrozenModelProfile::Qwen36Nvfp4
        | FrozenModelProfile::Qwen3827BQ4Km
        | FrozenModelProfile::Qwen3827BMxfp4
        | FrozenModelProfile::Qwen3827BNvfp4 => {
            u32::try_from(lookups.array_count(&["tokenizer.ggml.tokens"], ValueType::String)?)
                .map_err(|_| ArchitectureError::InvalidConfig("vocabulary size"))?
        }
        FrozenModelProfile::JinaV5SmallQ5Km
        | FrozenModelProfile::Qwen3Reranker06BQ5Km
        | FrozenModelProfile::JinaV5SmallRetrievalQ8
        | FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
        | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit
        | FrozenModelProfile::Qwen3Reranker06BQ8
        | FrozenModelProfile::JinaV5SmallTextMatchingQ8
        | FrozenModelProfile::JinaRerankerV3Q8
        | FrozenModelProfile::JinaRerankerV3MlxQ8
        | FrozenModelProfile::Qwen3Reranker4BQ8
        | FrozenModelProfile::Qwen3Reranker4BBf16
        | FrozenModelProfile::NemotronEmbed1bQ8
        | FrozenModelProfile::NemotronRerank1bQ8
        | FrozenModelProfile::PolishRerankerRobertaV3F32 => {
            return Err(ArchitectureError::InvalidConfig(QWEN3_ENCODER_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Qwen35_08BQ4Km
        | FrozenModelProfile::Qwen35_4BQ4Km
        | FrozenModelProfile::Qwen3827BStockQ4Km => {
            return Err(ArchitectureError::InvalidConfig(QWEN35_SMALL_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Olmoe1b7bQ4Km => {
            return Err(ArchitectureError::InvalidConfig(OLMOE_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Gemma4E2bQatQ4_0 | FrozenModelProfile::Gemma4E4bQatQ4_0 => {
            return Err(ArchitectureError::InvalidConfig(GEMMA4_HAS_NO_P01_CONTRACT).into());
        }
    };
    metadata.vocabulary_size = Some(vocabulary_size);
    let position_encoding = match profile {
        FrozenModelProfile::EmbeddingGemma2Q8
        | FrozenModelProfile::EmbeddingGemma2UdQ4KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ5KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple
        | FrozenModelProfile::EmbeddingGemma2Bf16Q8
        | FrozenModelProfile::EmbeddingGemma2SafetensorsQ8
        | FrozenModelProfile::EmbeddingGemma2Mlx4Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx5Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx6Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx8Bit => {
            return Err(ArchitectureError::InvalidConfig(
                "the Gemma embedding encoder has no P01 generation contract",
            )
            .into());
        }
        FrozenModelProfile::BielikQ4Km | FrozenModelProfile::Bielik7BQ4Km => {
            PositionEncoding::FullRotary
        }
        FrozenModelProfile::Qwen36Nvfp4
        | FrozenModelProfile::Qwen3827BQ4Km
        | FrozenModelProfile::Qwen3827BMxfp4
        | FrozenModelProfile::Qwen3827BNvfp4 => {
            let sections =
                lookups.array_count(&["qwen35.rope.dimension_sections"], ValueType::Int32)?;
            if sections != 4 {
                return Err(ArchitectureError::InvalidConfig("rotary sections").into());
            }
            PositionEncoding::SectionedRotary {
                sections: [11, 11, 10, 0],
            }
        }
        FrozenModelProfile::JinaV5SmallQ5Km
        | FrozenModelProfile::Qwen3Reranker06BQ5Km
        | FrozenModelProfile::JinaV5SmallRetrievalQ8
        | FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
        | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit
        | FrozenModelProfile::Qwen3Reranker06BQ8
        | FrozenModelProfile::JinaV5SmallTextMatchingQ8
        | FrozenModelProfile::JinaRerankerV3Q8
        | FrozenModelProfile::JinaRerankerV3MlxQ8
        | FrozenModelProfile::Qwen3Reranker4BQ8
        | FrozenModelProfile::Qwen3Reranker4BBf16
        | FrozenModelProfile::NemotronEmbed1bQ8
        | FrozenModelProfile::NemotronRerank1bQ8
        | FrozenModelProfile::PolishRerankerRobertaV3F32 => {
            return Err(ArchitectureError::InvalidConfig(QWEN3_ENCODER_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Qwen35_08BQ4Km
        | FrozenModelProfile::Qwen35_4BQ4Km
        | FrozenModelProfile::Qwen3827BStockQ4Km => {
            return Err(ArchitectureError::InvalidConfig(QWEN35_SMALL_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Olmoe1b7bQ4Km => {
            return Err(ArchitectureError::InvalidConfig(OLMOE_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Gemma4E2bQatQ4_0 | FrozenModelProfile::Gemma4E4bQatQ4_0 => {
            return Err(ArchitectureError::InvalidConfig(GEMMA4_HAS_NO_P01_CONTRACT).into());
        }
    };
    metadata.position_encoding = Some(position_encoding);
    let full_attention_interval = match profile {
        FrozenModelProfile::EmbeddingGemma2Q8
        | FrozenModelProfile::EmbeddingGemma2UdQ4KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ5KXl
        | FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple
        | FrozenModelProfile::EmbeddingGemma2Bf16Q8
        | FrozenModelProfile::EmbeddingGemma2SafetensorsQ8
        | FrozenModelProfile::EmbeddingGemma2Mlx4Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx5Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx6Bit
        | FrozenModelProfile::EmbeddingGemma2Mlx8Bit => {
            return Err(ArchitectureError::InvalidConfig(
                "the Gemma embedding encoder has no P01 generation contract",
            )
            .into());
        }
        FrozenModelProfile::BielikQ4Km | FrozenModelProfile::Bielik7BQ4Km => 1,
        FrozenModelProfile::Qwen36Nvfp4
        | FrozenModelProfile::Qwen3827BQ4Km
        | FrozenModelProfile::Qwen3827BMxfp4
        | FrozenModelProfile::Qwen3827BNvfp4 => lookups.u32(&["qwen35.full_attention_interval"])?,
        FrozenModelProfile::JinaV5SmallQ5Km
        | FrozenModelProfile::Qwen3Reranker06BQ5Km
        | FrozenModelProfile::JinaV5SmallRetrievalQ8
        | FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
        | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit
        | FrozenModelProfile::Qwen3Reranker06BQ8
        | FrozenModelProfile::JinaV5SmallTextMatchingQ8
        | FrozenModelProfile::JinaRerankerV3Q8
        | FrozenModelProfile::JinaRerankerV3MlxQ8
        | FrozenModelProfile::Qwen3Reranker4BQ8
        | FrozenModelProfile::Qwen3Reranker4BBf16
        | FrozenModelProfile::NemotronEmbed1bQ8
        | FrozenModelProfile::NemotronRerank1bQ8
        | FrozenModelProfile::PolishRerankerRobertaV3F32 => {
            return Err(ArchitectureError::InvalidConfig(QWEN3_ENCODER_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Qwen35_08BQ4Km
        | FrozenModelProfile::Qwen35_4BQ4Km
        | FrozenModelProfile::Qwen3827BStockQ4Km => {
            return Err(ArchitectureError::InvalidConfig(QWEN35_SMALL_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Olmoe1b7bQ4Km => {
            return Err(ArchitectureError::InvalidConfig(OLMOE_HAS_NO_P01_CONTRACT).into());
        }
        FrozenModelProfile::Gemma4E2bQatQ4_0 | FrozenModelProfile::Gemma4E4bQatQ4_0 => {
            return Err(ArchitectureError::InvalidConfig(GEMMA4_HAS_NO_P01_CONTRACT).into());
        }
    };
    metadata.full_attention_interval = Some(full_attention_interval);
    if full_attention_interval == 0 {
        return Err(ArchitectureError::InvalidConfig("full attention interval").into());
    }
    let key_length = lookups.u32(&[prefix, ".attention.key_length"])?;
    metadata.key_length = Some(key_length);
    let rotary_dimension = lookups.u32(&[prefix, ".rope.dimension_count"])?;
    metadata.rotary_dimension = Some(rotary_dimension);
    if rotary_dimension == 0 || rotary_dimension % 2 != 0 || rotary_dimension > key_length {
        return Err(ArchitectureError::InvalidConfig("rotary dimension").into());
    }
    let rms_norm_epsilon_bits =
        lookups.positive_f32_bits(&[prefix, ".attention.layer_norm_rms_epsilon"])?;
    metadata.rms_norm_epsilon_bits = Some(rms_norm_epsilon_bits);
    let rope_frequency_base_bits = lookups.positive_f32_bits(&[prefix, ".rope.freq_base"])?;
    metadata.rope_frequency_base_bits = Some(rope_frequency_base_bits);
    let numerical_parameters = NumericalParameters {
        rms_norm_epsilon_bits,
        rope_frequency_base_bits,
        rotary_dimension,
    };

    let reserved = ChargeAmount::of(u64::from(main_layers));
    lookups.charge(
        Event::ReserveLayers,
        0,
        ConstructionChargeRequest::bundle(
            reserved,
            ChargeAmount::ZERO,
            ChargeAmount::of(1),
            ChargeAmount::ZERO,
        ),
    )?;
    state.layers = Vec::with_capacity(main_layers as usize);
    for layer in 0..main_layers {
        state.current = PartialLayer {
            layer: Some(layer),
            ..PartialLayer::default()
        };
        let base_length = ChargeAmount::of(4 + u64::from(layer.checked_ilog10().unwrap_or(0) + 1));
        lookups.charge(
            Event::LayerBase,
            u64::from(layer),
            ConstructionChargeRequest::bundle(
                ChargeAmount::of(1),
                base_length,
                base_length,
                ChargeAmount::ZERO,
            ),
        )?;
        state.layer_bases.push(format!("blk.{layer}"));
        let base = state.layer_bases.last().map(String::as_str).unwrap_or("");
        let current = &mut state.current;
        let has_attention = lookups.has_tensor(&[base, ".attn_q.weight"])?;
        current.has_attention = Some(has_attention);
        let has_delta = lookups.has_tensor(&[base, ".ssm_a"])?;
        current.has_delta = Some(has_delta);
        let expected_attention = (layer + 1) % full_attention_interval == 0;
        if has_attention == has_delta || has_attention != expected_attention {
            return Err(ArchitectureError::InvalidLayerSchedule(layer).into());
        }
        let mixer = if has_attention {
            let query = lookups.tensor(&[base, ".attn_q.weight"])?;
            current.query = Some(query);
            let key = lookups.tensor(&[base, ".attn_k.weight"])?;
            current.key = Some(key);
            let value = lookups.tensor(&[base, ".attn_v.weight"])?;
            current.value = Some(value);
            let output = lookups.tensor(&[base, ".attn_output.weight"])?;
            current.attention_output = Some(output);
            let gate = lookups.optional_tensor(&[base, ".attn_gate.weight"])?;
            current.gate = Some(gate);
            LayerMixer::Attention(AttentionWeights {
                query,
                key,
                value,
                output,
                gate,
            })
        } else {
            let qkv = lookups.tensor(&[base, ".attn_qkv.weight"])?;
            current.qkv = Some(qkv);
            let alpha = lookups.tensor(&[base, ".ssm_alpha.weight"])?;
            current.alpha = Some(alpha);
            let beta = lookups.tensor(&[base, ".ssm_beta.weight"])?;
            current.beta = Some(beta);
            let output = lookups.tensor(&[base, ".ssm_out.weight"])?;
            current.delta_output = Some(output);
            LayerMixer::GatedDeltaNet(DeltaWeights {
                qkv,
                alpha,
                beta,
                output,
            })
        };
        let gate = lookups.tensor(&[base, ".ffn_gate.weight"])?;
        current.mlp_gate = Some(gate);
        let up = lookups.tensor(&[base, ".ffn_up.weight"])?;
        current.mlp_up = Some(up);
        let down = lookups.tensor(&[base, ".ffn_down.weight"])?;
        current.mlp_down = Some(down);
        lookups.charge(
            Event::PushLayer,
            u64::from(layer),
            ConstructionChargeRequest::bundle(
                ChargeAmount::ZERO,
                ChargeAmount::ZERO,
                ChargeAmount::of(1),
                ChargeAmount::ZERO,
            ),
        )?;
        state.layers.push(LayerSpec {
            mixer,
            mlp: MlpWeights { gate, up, down },
        });
    }

    // The final fields, in struct-literal order.
    let context_length = lookups.u32(&[prefix, ".context_length"])?;
    metadata.context_length = Some(context_length);
    let embedding_length = lookups.u32(&[prefix, ".embedding_length"])?;
    metadata.embedding_length = Some(embedding_length);
    let feed_forward_length = lookups.u32(&[prefix, ".feed_forward_length"])?;
    metadata.feed_forward_length = Some(feed_forward_length);
    let attention_heads = lookups.u32(&[prefix, ".attention.head_count"])?;
    metadata.attention_heads = Some(attention_heads);
    let kv_heads = lookups.u32(&[prefix, ".attention.head_count_kv"])?;
    metadata.kv_heads = Some(kv_heads);
    let value_length = lookups.u32(&[prefix, ".attention.value_length"])?;
    metadata.value_length = Some(value_length);
    let token_embedding = lookups.tensor(&["token_embd.weight"])?;
    metadata.token_embedding = Some(token_embedding);
    let output = lookups.tensor(&["output.weight"])?;
    metadata.output = Some(output);

    Ok(P01Architecture {
        family: match profile {
            FrozenModelProfile::EmbeddingGemma2Q8
            | FrozenModelProfile::EmbeddingGemma2UdQ4KXl
            | FrozenModelProfile::EmbeddingGemma2UdQ5KXl
            | FrozenModelProfile::EmbeddingGemma2UdQ6KXlQ8Ple
            | FrozenModelProfile::EmbeddingGemma2Bf16Q8
            | FrozenModelProfile::EmbeddingGemma2SafetensorsQ8
            | FrozenModelProfile::EmbeddingGemma2Mlx4Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx5Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx6Bit
            | FrozenModelProfile::EmbeddingGemma2Mlx8Bit => {
                return Err(ArchitectureError::InvalidConfig(
                    "the Gemma embedding encoder has no P01 generation contract",
                )
                .into());
            }
            FrozenModelProfile::BielikQ4Km | FrozenModelProfile::Bielik7BQ4Km => {
                ModelFamily::Bielik
            }
            FrozenModelProfile::Qwen36Nvfp4
            | FrozenModelProfile::Qwen3827BQ4Km
            | FrozenModelProfile::Qwen3827BMxfp4
            | FrozenModelProfile::Qwen3827BNvfp4 => ModelFamily::Qwen36,
            FrozenModelProfile::JinaV5SmallQ5Km
            | FrozenModelProfile::Qwen3Reranker06BQ5Km
            | FrozenModelProfile::JinaV5SmallRetrievalQ8
            | FrozenModelProfile::JinaV5SmallRetrievalMlx4Bit
            | FrozenModelProfile::JinaV5SmallRetrievalMlx8Bit
            | FrozenModelProfile::Qwen3Reranker06BQ8
            | FrozenModelProfile::JinaV5SmallTextMatchingQ8
            | FrozenModelProfile::JinaRerankerV3Q8
            | FrozenModelProfile::JinaRerankerV3MlxQ8
            | FrozenModelProfile::Qwen3Reranker4BQ8
            | FrozenModelProfile::Qwen3Reranker4BBf16
            | FrozenModelProfile::NemotronEmbed1bQ8
            | FrozenModelProfile::NemotronRerank1bQ8
            | FrozenModelProfile::PolishRerankerRobertaV3F32 => {
                return Err(
                    ArchitectureError::InvalidConfig(QWEN3_ENCODER_HAS_NO_P01_CONTRACT).into(),
                );
            }
            FrozenModelProfile::Qwen35_08BQ4Km
            | FrozenModelProfile::Qwen35_4BQ4Km
            | FrozenModelProfile::Qwen3827BStockQ4Km => {
                return Err(
                    ArchitectureError::InvalidConfig(QWEN35_SMALL_HAS_NO_P01_CONTRACT).into(),
                );
            }
            FrozenModelProfile::Olmoe1b7bQ4Km => {
                return Err(ArchitectureError::InvalidConfig(OLMOE_HAS_NO_P01_CONTRACT).into());
            }
            FrozenModelProfile::Gemma4E2bQatQ4_0 | FrozenModelProfile::Gemma4E4bQatQ4_0 => {
                return Err(ArchitectureError::InvalidConfig(GEMMA4_HAS_NO_P01_CONTRACT).into());
            }
        },
        source_sha256: document.sha256(),
        context_length,
        embedding_length,
        feed_forward_length,
        attention_heads,
        kv_heads,
        key_length,
        value_length,
        vocabulary_size,
        position_encoding,
        numerical_parameters,
        auxiliary_nextn_layers,
        token_embedding,
        output,
        layers: std::mem::take(&mut state.layers),
    })
}

// =================================================================================================
// build_high_graph and its retained construction
// =================================================================================================

/// The shapes `build_high_graph` has made and not yet moved into a node. A shape moved into a node
/// is retained inside that node.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct P01PendingShapes {
    pub token: Option<TensorSpec>,
    pub hidden: Option<TensorSpec>,
    pub query: Option<TensorSpec>,
    pub key: Option<TensorSpec>,
    pub value: Option<TensorSpec>,
    pub logits: Option<TensorSpec>,
}

/// The retained destination of [`P01Architecture::build_high_graph`]: the original private
/// GraphBuilder backing, the pending shapes, the pending node's input and effect lists, and the
/// nested High validation child. Neither `Clone` nor `Copy`.
#[derive(Debug, Default)]
pub struct P01HighGraphConstruction {
    state: HighBuildState,
    validation: Option<HighGraphConstruction>,
    entered: bool,
    stop: Option<ConstructionInterrupted>,
    refusal: Option<ArchitectureError>,
    panic: Option<Box<dyn Any + Send>>,
}

#[derive(Debug, Default)]
struct HighBuildState {
    nodes: Vec<HighNode>,
    shapes: P01PendingShapes,
    pending_inputs: Vec<NodeId>,
    pending_effects: Vec<tenta_ir::StateEffect>,
    shape_ordinal: u64,
    progress: Option<ConstructionChargeSite>,
}

impl P01HighGraphConstruction {
    /// An initialized, empty destination.
    pub fn new() -> Self {
        Self::default()
    }

    /// The nodes pushed so far, wherever they are now held: here, or in the validation child.
    pub fn nodes(&self) -> &[HighNode] {
        match &self.validation {
            Some(validation) => validation.nodes(),
            None => &self.state.nodes,
        }
    }

    pub fn shapes(&self) -> &P01PendingShapes {
        &self.state.shapes
    }

    /// The input list of the node being pushed.
    pub fn pending_inputs(&self) -> &[NodeId] {
        &self.state.pending_inputs
    }

    /// The state-effect list of the node being pushed.
    pub fn pending_effects(&self) -> &[tenta_ir::StateEffect] {
        &self.state.pending_effects
    }

    /// The site of the last event this construction (not its validation child) requested.
    pub fn progress(&self) -> Option<ConstructionChargeSite> {
        self.state.progress
    }

    pub fn validation(&self) -> Option<&HighGraphConstruction> {
        self.validation.as_ref()
    }

    pub fn validated(&self) -> Option<&ValidatedHighGraph> {
        self.validation
            .as_ref()
            .and_then(HighGraphConstruction::validated)
    }

    pub fn interruption(&self) -> Option<ConstructionInterrupted> {
        self.stop
    }

    /// The build's own original refusal (sequence length, shape, node id). A refusal of the nested
    /// High validation is not copied here; [`Self::graph_refusal`] borrows it from the child.
    pub fn refusal(&self) -> Option<&ArchitectureError> {
        self.refusal.as_ref()
    }

    /// The `GraphError` of the nested High validation, borrowed from the child that holds it.
    pub fn graph_refusal(&self) -> Option<&GraphError> {
        self.validation
            .as_ref()
            .and_then(HighGraphConstruction::refusal)
    }

    /// A raw panic payload caught while building; a panic inside High validation stays in
    /// [`Self::validation`].
    pub fn panic_payload(&self) -> Option<RetainedPanicView<'_>> {
        self.panic.as_deref().map(RetainedPanicView::new)
    }

    /// Moves the validated graph out, or returns the whole construction when there is none.
    #[expect(
        clippy::result_large_err,
        reason = "The whole original construction returns intact when there is no completed child."
    )]
    pub fn into_validated(self) -> Result<ValidatedHighGraph, Self> {
        let Some(validation) = self.validation else {
            return Err(Self {
                validation: None,
                ..self
            });
        };
        match validation.into_validated() {
            Ok(graph) => Ok(graph),
            Err(validation) => Err(Self {
                validation: Some(validation),
                ..self
            }),
        }
    }
}

enum BuildHalt {
    Charge(ConstructionInterrupted),
    Refused(ArchitectureError),
    /// A pending shape the original code would hold was absent: a broken internal invariant.
    Protocol,
}

impl From<ConstructionInterrupted> for BuildHalt {
    fn from(stop: ConstructionInterrupted) -> Self {
        Self::Charge(stop)
    }
}

#[derive(Clone, Copy)]
enum ShapeSlot {
    Token,
    Hidden,
    Query,
    Key,
    Value,
    Logits,
}

/// How a pushed node gets its output shape: a clone of a pending shape, or the shape itself.
#[derive(Clone, Copy)]
enum NodeOutput {
    Clone(ShapeSlot),
    Move(ShapeSlot),
}

impl HighBuildState {
    fn slot(&mut self, slot: ShapeSlot) -> &mut Option<TensorSpec> {
        match slot {
            ShapeSlot::Token => &mut self.shapes.token,
            ShapeSlot::Hidden => &mut self.shapes.hidden,
            ShapeSlot::Query => &mut self.shapes.query,
            ShapeSlot::Key => &mut self.shapes.key,
            ShapeSlot::Value => &mut self.shapes.value,
            ShapeSlot::Logits => &mut self.shapes.logits,
        }
    }

    /// `MakeShape (0, 0, 5 + r, r)`: allocates the dimensions into the pending slot, then runs the
    /// original `TensorSpec::validate`.
    fn make_shape(
        &mut self,
        slot: ShapeSlot,
        element_type: ElementType,
        dimensions: &[u64],
        charges: &mut dyn ConstructionCharges,
    ) -> Result<(), BuildHalt> {
        let r = ChargeAmount::count(dimensions.len());
        let ordinal = self.shape_ordinal;
        self.shape_ordinal += 1;
        charge_at(
            &mut self.progress,
            charges,
            ConstructionChargeSite::new(
                ConstructionPhase::HighGraph,
                ConstructionChargeEvent::MakeShape,
                ordinal,
            ),
            ConstructionChargeRequest::bundle(ChargeAmount::ZERO, ChargeAmount::ZERO, r + 5, r),
        )?;
        let shape = self.slot(slot).insert(TensorSpec {
            element_type,
            dimensions: dimensions.to_vec(),
        });
        shape
            .validate()
            .map_err(|error| BuildHalt::Refused(ArchitectureError::Ir(error)))?;
        Ok(())
    }

    /// `PushNode (1 + k + e, 0, 2 + k + e + [clone]·r, [clone]·r)`: the original
    /// `GraphBuilder::push` on the retained backing. The input and effect lists are built in the
    /// pending destination, then the id test, then the node is committed.
    fn push(
        &mut self,
        operation: HighOperation,
        inputs: &[NodeId],
        output: NodeOutput,
        effects: &[StateKind],
        charges: &mut dyn ConstructionCharges,
    ) -> Result<NodeId, BuildHalt> {
        let (slot, cloned) = match output {
            NodeOutput::Clone(slot) => (slot, true),
            NodeOutput::Move(slot) => (slot, false),
        };
        let rank = self
            .slot(slot)
            .as_ref()
            .map(|shape| shape.dimensions.len())
            .ok_or(BuildHalt::Protocol)?;
        let copied = if cloned {
            ChargeAmount::count(rank)
        } else {
            ChargeAmount::ZERO
        };
        let k = ChargeAmount::count(inputs.len());
        let e = ChargeAmount::count(effects.len());
        let item = u64::try_from(self.nodes.len()).unwrap_or(u64::MAX);
        charge_at(
            &mut self.progress,
            charges,
            ConstructionChargeSite::new(
                ConstructionPhase::HighGraph,
                ConstructionChargeEvent::PushNode,
                item,
            ),
            ConstructionChargeRequest::bundle(
                k + e + 1,
                ChargeAmount::ZERO,
                k + e + copied + 2,
                copied,
            ),
        )?;
        self.pending_inputs.clear();
        self.pending_inputs.extend_from_slice(inputs);
        self.pending_effects.clear();
        self.pending_effects
            .extend(effects.iter().map(|kind| state_effect(*kind)));
        let id = NodeId(
            u32::try_from(self.nodes.len())
                .map_err(|_| BuildHalt::Refused(ArchitectureError::NodeIdOverflow))?,
        );
        let output = if cloned {
            self.slot(slot).clone()
        } else {
            self.slot(slot).take()
        }
        .ok_or(BuildHalt::Protocol)?;
        self.nodes.push(HighNode {
            id,
            operation,
            inputs: std::mem::take(&mut self.pending_inputs),
            output,
            state_effects: std::mem::take(&mut self.pending_effects),
        });
        Ok(id)
    }
}

// =================================================================================================
// The original lookup helpers. A refusal moves the name the lookup event built (the last entry of
// `names`) into the typed error instead of copying it a second time (charge table, m-8).
// =================================================================================================

fn take_name(names: &mut Vec<String>) -> String {
    names.pop().unwrap_or_default()
}

fn required_u32(
    document: &GgufDocument,
    names: &mut Vec<String>,
) -> Result<u32, ArchitectureError> {
    let entry = names.last().and_then(|key| document.metadata_entry(key));
    let Some(entry) = entry else {
        return Err(ArchitectureError::MissingMetadata(take_name(names)));
    };
    match (&entry.value_type, &entry.value) {
        (ValueType::Uint32, MetadataValue::Unsigned(value)) => u32::try_from(*value)
            .map_err(|_| ArchitectureError::InvalidMetadataType(take_name(names))),
        _ => Err(ArchitectureError::InvalidMetadataType(take_name(names))),
    }
}

fn required_positive_f32_bits(
    document: &GgufDocument,
    names: &mut Vec<String>,
) -> Result<u32, ArchitectureError> {
    let entry = names.last().and_then(|key| document.metadata_entry(key));
    let Some(entry) = entry else {
        return Err(ArchitectureError::MissingMetadata(take_name(names)));
    };
    match (&entry.value_type, &entry.value) {
        (ValueType::Float32, MetadataValue::Float32Bits(bits)) => {
            let value = f32::from_bits(*bits);
            if value.is_finite() && value > 0.0 {
                Ok(value.to_bits())
            } else {
                Err(ArchitectureError::InvalidConfig(
                    "positive finite F32 metadata",
                ))
            }
        }
        _ => Err(ArchitectureError::InvalidMetadataType(take_name(names))),
    }
}

fn required_array_count(
    document: &GgufDocument,
    names: &mut Vec<String>,
    element_type: ValueType,
) -> Result<u64, ArchitectureError> {
    let entry = names.last().and_then(|key| document.metadata_entry(key));
    let Some(entry) = entry else {
        return Err(ArchitectureError::MissingMetadata(take_name(names)));
    };
    match (&entry.value_type, &entry.value) {
        (
            ValueType::Array,
            MetadataValue::Array {
                element_type: actual,
                elements,
            },
        ) if *actual == element_type => Ok(*elements),
        _ => Err(ArchitectureError::InvalidMetadataType(take_name(names))),
    }
}

fn has_tensor(document: &GgufDocument, names: &[String]) -> bool {
    let Some(name) = names.last() else {
        return false;
    };
    document.tensors().iter().any(|tensor| tensor.name == *name)
}

fn tensor_encoding(
    document: &GgufDocument,
    names: &mut Vec<String>,
) -> Result<WeightEncoding, ArchitectureError> {
    match optional_tensor_encoding(document, names)? {
        Some(encoding) => Ok(encoding),
        None => Err(ArchitectureError::MissingTensor(take_name(names))),
    }
}

fn optional_tensor_encoding(
    document: &GgufDocument,
    names: &mut Vec<String>,
) -> Result<Option<WeightEncoding>, ArchitectureError> {
    let found = names.last().and_then(|name| {
        document
            .tensors()
            .iter()
            .find(|tensor| tensor.name == *name)
    });
    match found.map(|tensor| tensor.quantization) {
        None => Ok(None),
        Some(QuantizationType::Q4K) => Ok(Some(WeightEncoding::Q4K)),
        Some(QuantizationType::Q6K) => Ok(Some(WeightEncoding::Q6K)),
        Some(QuantizationType::Q8_0) => Ok(Some(WeightEncoding::Q8_0)),
        Some(QuantizationType::Nvfp4) => Ok(Some(WeightEncoding::Nvfp4)),
        Some(_) => Err(ArchitectureError::InvalidWeightType(take_name(names))),
    }
}

#[derive(Debug)]
pub enum ArchitectureError {
    Profile(ProfileError),
    MissingMetadata(String),
    InvalidMetadataType(String),
    MissingTensor(String),
    InvalidWeightType(String),
    InvalidConfig(&'static str),
    InvalidLayerSchedule(u32),
    InvalidSequenceLength(u32),
    NodeIdOverflow,
    Ir(tenta_ir::IrError),
}

impl fmt::Display for ArchitectureError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for ArchitectureError {}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_graph::{ConstructionBudget, ConstructionCharge, ConstructionChargeRefusal};

    pub(super) fn synthetic_architecture(mixer: LayerMixer) -> P01Architecture {
        P01Architecture {
            family: ModelFamily::Qwen36,
            source_sha256: [1; 32],
            context_length: 16,
            embedding_length: 32,
            feed_forward_length: 64,
            attention_heads: 4,
            kv_heads: 2,
            key_length: 8,
            value_length: 8,
            vocabulary_size: 128,
            position_encoding: PositionEncoding::SectionedRotary {
                sections: [1, 1, 0, 0],
            },
            numerical_parameters: NumericalParameters {
                rms_norm_epsilon_bits: 1e-5f32.to_bits(),
                rope_frequency_base_bits: 1_000_000.0f32.to_bits(),
                rotary_dimension: 8,
            },
            auxiliary_nextn_layers: 0,
            token_embedding: WeightEncoding::Q8_0,
            output: WeightEncoding::Q8_0,
            layers: vec![LayerSpec {
                mixer,
                mlp: MlpWeights {
                    gate: WeightEncoding::Nvfp4,
                    up: WeightEncoding::Nvfp4,
                    down: WeightEncoding::Nvfp4,
                },
            }],
        }
    }

    pub(super) fn attention() -> P01Architecture {
        synthetic_architecture(LayerMixer::Attention(AttentionWeights {
            query: WeightEncoding::Nvfp4,
            key: WeightEncoding::Nvfp4,
            value: WeightEncoding::Nvfp4,
            output: WeightEncoding::Nvfp4,
            gate: Some(WeightEncoding::Q8_0),
        }))
    }

    pub(super) fn delta() -> P01Architecture {
        synthetic_architecture(LayerMixer::GatedDeltaNet(DeltaWeights {
            qkv: WeightEncoding::Nvfp4,
            alpha: WeightEncoding::Q8_0,
            beta: WeightEncoding::Q8_0,
            output: WeightEncoding::Q8_0,
        }))
    }

    fn build(
        architecture: &P01Architecture,
        sequence_length: u32,
        charges: &mut dyn ConstructionCharges,
    ) -> (
        P01HighGraphConstruction,
        Result<(), ConstructionInterrupted>,
    ) {
        let mut original = P01HighGraphConstruction::new();
        let outcome = architecture.build_high_graph(sequence_length, &mut original, charges);
        (original, outcome)
    }

    #[test]
    fn attention_and_delta_graphs_are_structurally_valid() {
        for architecture in [attention(), delta()] {
            let mut budget = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
            let (original, outcome) = build(&architecture, 4, &mut budget);
            assert_eq!(outcome, Ok(()));
            assert!(original.validated().is_some());
        }
    }

    #[test]
    fn sequence_length_is_bounded_by_the_profile() {
        let mut budget = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let (original, outcome) = build(&delta(), 17, &mut budget);
        assert_eq!(
            outcome,
            Err(ConstructionInterrupted::Semantic {
                phase: ConstructionPhase::HighGraph
            })
        );
        assert!(matches!(
            original.refusal(),
            Some(ArchitectureError::InvalidSequenceLength(17))
        ));
    }

    #[test]
    fn a_profile_refusal_is_deposited_after_its_two_paid_events() {
        let source =
            super::gguf_source_projection_tests::document(1.0_f32.to_bits(), QuantizationType::Q4K);
        // One metadata entry, one tensor named `weight`: M = 1, T = 1, Nt = Lmax = 6. ProfileSizing
        // (0,0,2,0); ProfileCall for Bielik 7B (1, 6, 36 + scan(1,20) + equal(5,5) + scan(1,20)
        // + 2·(1 + 6), 0) = (1, 6, 100, 0).
        let mut budget = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut original = P01ArchitectureConstruction::new();
        assert_eq!(
            P01Architecture::from_gguf(
                source.document(),
                FrozenModelProfile::Bielik7BQ4Km,
                &mut original,
                &mut budget,
            ),
            Err(ConstructionInterrupted::Semantic {
                phase: ConstructionPhase::Architecture
            })
        );
        assert!(matches!(
            original.refusal(),
            Some(ArchitectureError::Profile(ProfileError::IdentityMismatch))
        ));
        assert_eq!(budget.usage(), ConstructionCharge::new(1, 6, 102, 0));
        assert!(original.lookup_names().is_empty());
        assert!(original.architecture().is_none());

        // One work unit short: the opaque call never runs and nothing is deposited.
        let mut budget = ConstructionBudget::new(ConstructionCharge {
            work: 101,
            ..ConstructionBudget::DEFAULT_LIMITS
        });
        let mut original = P01ArchitectureConstruction::new();
        assert_eq!(
            P01Architecture::from_gguf(
                source.document(),
                FrozenModelProfile::Bielik7BQ4Km,
                &mut original,
                &mut budget,
            ),
            Err(ConstructionInterrupted::Budget {
                phase: ConstructionPhase::Architecture
            })
        );
        assert!(original.refusal().is_none());
        assert_eq!(
            budget.cause().map(ConstructionChargeRefusal::site),
            Some(ConstructionChargeSite::new(
                ConstructionPhase::Architecture,
                ConstructionChargeEvent::ProfileCall,
                0
            ))
        );
        // Re-entry is a protocol stop with no effect.
        assert_eq!(
            P01Architecture::from_gguf(
                source.document(),
                FrozenModelProfile::Bielik7BQ4Km,
                &mut original,
                &mut budget,
            ),
            Err(ConstructionInterrupted::Protocol {
                phase: ConstructionPhase::Architecture
            })
        );
        assert_eq!(budget.usage(), ConstructionCharge::new(0, 0, 2, 0));
    }
}

/// The B1 corpus controls of `build_high_graph` (corpus.md sections 3, 4.2 and 4.3) and of
/// `from_gguf` on the two authentic frozen files (section 4.5). Inline because the synthetic
/// architecture's `NumericalParameters` fields are private; the expected node lists are read from
/// this crate's own copy of the packet fixtures in `tests/fixtures/b1/`.
#[cfg(test)]
mod b1_corpus_tests {
    use super::tests::{attention, delta};
    use super::*;
    use std::path::PathBuf;
    use tenta_graph::{
        ConstructionBudget, ConstructionCharge, ConstructionChargeCategory,
        ConstructionChargeRefusal, ConstructionChargeRequest,
    };

    /// Counts the charge calls of a budget.
    struct Counting {
        inner: ConstructionBudget,
        calls: u64,
    }

    impl Counting {
        fn new(limits: ConstructionCharge) -> Self {
            Self {
                inner: ConstructionBudget::new(limits),
                calls: 0,
            }
        }
    }

    impl ConstructionCharges for Counting {
        fn charge(
            &mut self,
            site: ConstructionChargeSite,
            request: ConstructionChargeRequest,
        ) -> Result<(), ConstructionInterrupted> {
            self.calls += 1;
            self.inner.charge(site, request)
        }
        fn usage(&self) -> ConstructionCharge {
            self.inner.usage()
        }
        fn limits(&self) -> ConstructionCharge {
            self.inner.limits()
        }
        fn cause(&self) -> Option<&ConstructionChargeRefusal> {
            self.inner.cause()
        }
    }

    /// The test-local panic injector of charge-contract.md section 3.4.
    struct PanicAt {
        inner: Counting,
        site: ConstructionChargeSite,
        occurrence: u64,
        seen: u64,
        tag: u64,
        /// The data address of the payload box raised, recorded before unwinding.
        raised: Option<usize>,
    }

    impl PanicAt {
        fn new(site: ConstructionChargeSite, tag: u64) -> Self {
            Self {
                inner: Counting::new(ConstructionBudget::DEFAULT_LIMITS),
                site,
                occurrence: 1,
                seen: 0,
                tag,
                raised: None,
            }
        }
    }

    impl ConstructionCharges for PanicAt {
        fn charge(
            &mut self,
            site: ConstructionChargeSite,
            request: ConstructionChargeRequest,
        ) -> Result<(), ConstructionInterrupted> {
            if site == self.site {
                self.seen += 1;
                if self.seen == self.occurrence {
                    self.inner.calls += 1;
                    let payload: Box<dyn std::any::Any + Send> = Box::new(self.tag);
                    self.raised = Some(std::ptr::from_ref(payload.as_ref()).cast::<()>() as usize);
                    std::panic::resume_unwind(payload)
                }
            }
            self.inner.charge(site, request)
        }
        fn usage(&self) -> ConstructionCharge {
            self.inner.usage()
        }
        fn limits(&self) -> ConstructionCharge {
            self.inner.limits()
        }
        fn cause(&self) -> Option<&ConstructionChargeRefusal> {
            self.inner.cause()
        }
    }

    fn usage(objects: u64, text: u64, work: u64, shape: u64) -> ConstructionCharge {
        ConstructionCharge::new(objects, text, work, shape)
    }

    const BUILD: ConstructionPhase = ConstructionPhase::HighGraph;

    // ---- the expected node lists, from this crate's fixture copy --------------------------------

    fn weight(text: &str) -> WeightEncoding {
        match text {
            "Q4K" => WeightEncoding::Q4K,
            "Q6K" => WeightEncoding::Q6K,
            "Q8_0" => WeightEncoding::Q8_0,
            "Nvfp4" => WeightEncoding::Nvfp4,
            other => panic!("unknown weight encoding {other}"),
        }
    }

    fn weights(text: &str) -> Vec<WeightEncoding> {
        text.split(',').map(weight).collect()
    }

    fn high_operation(text: &str) -> HighOperation {
        let (name, arguments) = text.split_once(':').unwrap_or((text, ""));
        match name {
            "TokenInput" => HighOperation::TokenInput,
            "TokenEmbedding" => HighOperation::TokenEmbedding {
                weights: weight(arguments),
            },
            "RmsNorm" => HighOperation::RmsNorm,
            "Projection" => {
                let (role, w) = arguments.split_once(':').expect("role:weights");
                HighOperation::Projection {
                    role: match role {
                        "Query" => ProjectionRole::Query,
                        "Key" => ProjectionRole::Key,
                        "Value" => ProjectionRole::Value,
                        "AttentionOutput" => ProjectionRole::AttentionOutput,
                        other => panic!("unknown role {other}"),
                    },
                    weights: weight(w),
                }
            }
            "Rotary" => {
                let sections = arguments.strip_prefix("Sectioned:").expect("sectioned");
                let sections: Vec<u32> = sections
                    .split(',')
                    .map(|v| v.parse().expect("section"))
                    .collect();
                HighOperation::Rotary {
                    encoding: PositionEncoding::SectionedRotary {
                        sections: sections.try_into().expect("four sections"),
                    },
                }
            }
            "CausalAttention" => HighOperation::CausalAttention {
                gate: (arguments != "none").then(|| weight(arguments)),
            },
            "ResidualAdd" => HighOperation::ResidualAdd,
            "GatedSiluMlp" => {
                let w = weights(arguments);
                HighOperation::GatedSiluMlp {
                    gate: w[0],
                    up: w[1],
                    down: w[2],
                }
            }
            "GatedDeltaNet" => {
                let w = weights(arguments);
                HighOperation::GatedDeltaNet {
                    qkv: w[0],
                    alpha: w[1],
                    beta: w[2],
                    output: w[3],
                }
            }
            "LogitsProjection" => HighOperation::LogitsProjection {
                weights: weight(arguments),
            },
            other => panic!("unknown High operation {other}"),
        }
    }

    fn expected_nodes(name: &str) -> Vec<HighNode> {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/b1")
            .join(format!("{name}.graph"));
        let text = std::fs::read_to_string(path).expect("fixture");
        let list = |text: &str| -> Vec<u64> {
            if text == "-" {
                Vec::new()
            } else {
                text.split(',')
                    .map(|v| v.parse().expect("number"))
                    .collect()
            }
        };
        text.lines()
            .filter_map(|line| line.strip_prefix("node "))
            .map(|rest| {
                let words: Vec<&str> = rest.split_whitespace().collect();
                HighNode {
                    id: NodeId(words[0].parse().expect("id")),
                    operation: high_operation(words[1]),
                    inputs: list(words[2])
                        .into_iter()
                        .map(|v| NodeId(u32::try_from(v).expect("id")))
                        .collect(),
                    output: TensorSpec {
                        element_type: match words[3] {
                            "U32" => ElementType::U32,
                            _ => ElementType::F32,
                        },
                        dimensions: list(words[4]),
                    },
                    state_effects: if words[5] == "-" {
                        Vec::new()
                    } else {
                        words[5]
                            .split(',')
                            .map(|kind| {
                                state_effect(match kind {
                                    "KvCache" => StateKind::KvCache,
                                    "Convolution" => StateKind::Convolution,
                                    _ => StateKind::Recurrent,
                                })
                            })
                            .collect()
                    },
                }
            })
            .collect()
    }

    // ---- build_high_graph -----------------------------------------------------------------------

    #[test]
    fn a01_a02_build_exactly_the_fixture_nodes_with_the_golden_charge() {
        for (architecture, fixture, events, golden) in [
            (
                attention(),
                "a01-architecture-attention-seq4",
                185,
                usage(152, 0, 1920, 47),
            ),
            (
                delta(),
                "a02-architecture-delta-seq4",
                114,
                usage(96, 0, 1007, 29),
            ),
        ] {
            let mut lender = Counting::new(ConstructionBudget::DEFAULT_LIMITS);
            let mut original = P01HighGraphConstruction::new();
            architecture
                .build_high_graph(4, &mut original, &mut lender)
                .expect("builds");
            let graph = original.validated().expect("validated child");
            assert_eq!(
                graph.nodes(),
                expected_nodes(fixture).as_slice(),
                "{fixture}"
            );
            assert_eq!(lender.usage(), golden, "{fixture}");
            assert_eq!(lender.calls, events, "{fixture}");
            assert_eq!(original.refusal().map(ToString::to_string), None);
        }
    }

    #[test]
    fn b13_b13b_the_free_sequence_test_precedes_the_first_event() {
        for sequence in [0, 17] {
            let mut lender = ConstructionBudget::new(usage(0, 0, 0, 0));
            let mut original = P01HighGraphConstruction::new();
            assert_eq!(
                attention().build_high_graph(sequence, &mut original, &mut lender),
                Err(ConstructionInterrupted::Semantic { phase: BUILD })
            );
            assert!(matches!(
                original.refusal(),
                Some(ArchitectureError::InvalidSequenceLength(s)) if *s == sequence
            ));
            assert_eq!(lender.usage(), ConstructionCharge::default());
            assert_eq!(lender.cause(), None);
            assert_eq!(original.progress(), None);
        }
    }

    fn wide_attention(vocabulary_size: u32) -> P01Architecture {
        let mut architecture = attention();
        architecture.context_length = 1 << 20;
        architecture.vocabulary_size = vocabulary_size;
        architecture
    }

    #[test]
    fn h2b_the_logits_shape_is_refused_after_real_progress() {
        let mut lender = Counting::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut original = P01HighGraphConstruction::new();
        assert_eq!(
            wide_attention(1 << 21).build_high_graph(1 << 20, &mut original, &mut lender),
            Err(ConstructionInterrupted::Semantic { phase: BUILD })
        );
        assert!(matches!(
            original.refusal(),
            Some(ArchitectureError::Ir(tenta_ir::IrError::ElementCountLimit(
                2_199_023_255_552
            )))
        ));
        assert_eq!(lender.usage(), usage(34, 0, 126, 47));
        assert_eq!(lender.calls, 21);
        assert_eq!(
            original.progress(),
            Some(ConstructionChargeSite::new(
                BUILD,
                ConstructionChargeEvent::MakeShape,
                5
            ))
        );
        // Nodes 0–14 hold the token, hidden, q, k and v shapes they were given; the logits shape
        // is initialized in its pending slot; no logits node and no validation child.
        let ids: Vec<u32> = original.nodes().iter().map(|node| node.id.0).collect();
        assert_eq!(ids, (0..15).collect::<Vec<_>>());
        assert_eq!(
            original
                .shapes()
                .logits
                .as_ref()
                .map(|s| s.dimensions.clone()),
            Some(vec![1, 1 << 20, 1 << 21])
        );
        assert!(original.validation().is_none());

        // With a vocabulary of 2^20 the same architecture builds.
        let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut original = P01HighGraphConstruction::new();
        assert_eq!(
            wide_attention(1 << 20).build_high_graph(1 << 20, &mut original, &mut lender),
            Ok(())
        );
    }

    #[test]
    fn h2c_one_short_the_budget_wins_over_the_shape_refusal() {
        let mut lender = ConstructionBudget::new(ConstructionCharge {
            work: 125,
            ..ConstructionBudget::DEFAULT_LIMITS
        });
        let mut original = P01HighGraphConstruction::new();
        assert_eq!(
            wide_attention(1 << 21).build_high_graph(1 << 20, &mut original, &mut lender),
            Err(ConstructionInterrupted::Budget { phase: BUILD })
        );
        assert_eq!(
            lender.cause(),
            Some(&ConstructionChargeRefusal::LimitExceeded {
                site: ConstructionChargeSite::new(BUILD, ConstructionChargeEvent::MakeShape, 5),
                category: ConstructionChargeCategory::Work,
                used: 118,
                requested: 8,
                limit: 125,
            })
        );
        assert!(original.refusal().is_none());
        assert!(original.shapes().logits.is_none());
    }

    #[test]
    fn x04_a_panic_in_push_node_keeps_the_nodes_and_shapes() {
        let at = ConstructionChargeSite::new(BUILD, ConstructionChargeEvent::PushNode, 5);
        let mut lender = PanicAt::new(at, 0x0004);
        let mut original = P01HighGraphConstruction::new();
        assert_eq!(
            attention().build_high_graph(4, &mut original, &mut lender),
            Err(ConstructionInterrupted::Panic { phase: BUILD })
        );
        assert_eq!(lender.inner.calls, 11);
        assert_eq!(lender.usage(), usage(9, 0, 65, 26));
        assert_eq!(
            original.panic_payload().map(|payload| payload.address()),
            lender.raised
        );
        assert!(lender.raised.is_some());
        let ids: Vec<u32> = original.nodes().iter().map(|node| node.id.0).collect();
        assert_eq!(ids, vec![0, 1, 2, 3, 4]);
        // The token shape is retained inside node 0; hidden, q, k and v are still pending. The
        // panic fired inside node 5's charge, before its input and effect lists were built
        // (review n-8), so those lists are empty.
        let shapes = original.shapes();
        assert!(shapes.token.is_none());
        assert_eq!(original.nodes()[0].output.dimensions, vec![1, 4]);
        assert!(shapes.hidden.is_some() && shapes.query.is_some());
        assert!(shapes.key.is_some() && shapes.value.is_some());
        assert!(original.pending_inputs().is_empty() && original.pending_effects().is_empty());
        assert_eq!(original.progress(), Some(at));
        assert!(original.validation().is_none());
    }

    #[test]
    fn reentry_is_a_protocol_stop_with_no_effect() {
        let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        let mut original = P01HighGraphConstruction::new();
        let architecture = delta();
        architecture
            .build_high_graph(4, &mut original, &mut lender)
            .expect("builds");
        let used = lender.usage();
        assert_eq!(
            architecture.build_high_graph(4, &mut original, &mut lender),
            Err(ConstructionInterrupted::Protocol { phase: BUILD })
        );
        assert_eq!(lender.usage(), used);
        let graph = original.into_validated().expect("validated graph");
        assert_eq!(graph.nodes().len(), 10);
    }

    /// Review L2: a nested High validation refusal has one owner, the child. The real builder
    /// cannot produce an invalid graph, so the built nodes (corpus `g13-wrong-dtype`) are placed
    /// directly before the real validation step.
    #[test]
    fn a_nested_validation_refusal_is_borrowed_from_the_child_not_copied() {
        let mut original = P01HighGraphConstruction::new();
        original.entered = true;
        original.state.nodes = vec![HighNode {
            id: NodeId(0),
            operation: HighOperation::TokenInput,
            inputs: Vec::new(),
            output: TensorSpec {
                element_type: ElementType::F32,
                dimensions: vec![1, 4],
            },
            state_effects: Vec::new(),
        }];
        let mut lender = ConstructionBudget::new(ConstructionBudget::DEFAULT_LIMITS);
        assert_eq!(
            validate_built(&mut original, &mut lender),
            Err(ConstructionInterrupted::Semantic {
                phase: ConstructionPhase::HighValidation
            })
        );
        assert!(original.refusal().is_none(), "the parent holds no copy");
        let child = original
            .validation()
            .and_then(HighGraphConstruction::refusal)
            .expect("the child keeps the refusal");
        let borrowed = original.graph_refusal().expect("borrowed refusal");
        assert!(std::ptr::eq(borrowed, child));
        assert_eq!(borrowed, &GraphError::IllegalTensor(NodeId(0)));
        assert_eq!(original.nodes().len(), 1);
    }

    // ---- from_gguf on the authentic frozen files (A1, A2a, A2b, A3) ------------------------------

    struct Authentic {
        path: &'static str,
        profile: FrozenModelProfile,
        events: u64,
        golden: ConstructionCharge,
        reserve_before: ConstructionCharge,
        reserve_objects_limit: u64,
        last_lookup: u64,
        last_before: ConstructionCharge,
        panic_call: u64,
        panic_before: ConstructionCharge,
        layers: usize,
        schedule: &'static str,
    }

    fn read(path: &str) -> tenta_model_formats::GgufReadReady<std::io::Empty> {
        let mut original = tenta_model_formats::GgufReadConstruction::holding(
            tenta_model_formats::GgufReadInput::Path {
                path: PathBuf::from(path),
            },
            tenta_model_formats::GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("the authentic frozen file");
        match original.into_ready() {
            tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
            tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                panic!("interrupted: {:?}", original.refusal())
            }
        }
    }

    fn authentic_controls(case: &Authentic) {
        let owner = read(case.path);
        let document = owner.document();
        let architecture_events = |lender: &mut dyn ConstructionCharges| {
            let mut original = P01ArchitectureConstruction::new();
            let outcome = P01Architecture::from_gguf(document, case.profile, &mut original, lender);
            (original, outcome)
        };

        // A1: the healthy golden.
        let mut lender = Counting::new(ConstructionBudget::DEFAULT_LIMITS);
        let (original, outcome) = architecture_events(&mut lender);
        assert_eq!(outcome, Ok(()));
        assert_eq!(lender.usage(), case.golden);
        assert_eq!(lender.calls, case.events);
        let architecture = original.architecture().expect("completed architecture");
        assert_eq!(architecture.layers.len(), case.layers);
        let schedule: String = architecture
            .layers
            .iter()
            .map(|layer| match layer.mixer {
                LayerMixer::Attention(_) => 'A',
                LayerMixer::GatedDeltaNet(_) => 'D',
            })
            .collect();
        assert_eq!(schedule, case.schedule);
        assert_eq!(architecture.source_sha256, case.profile.sha256());
        // Every lookup name stays owned by the construction.
        assert_eq!(
            original.lookup_names().len() as u64,
            case.last_lookup + 1,
            "one retained name per lookup"
        );
        assert_eq!(original.layer_bases().len(), case.layers);

        // A2a: budget at ReserveLayers after every metadata lookup.
        let mut lender = Counting::new(ConstructionCharge {
            objects: case.reserve_objects_limit,
            ..ConstructionBudget::DEFAULT_LIMITS
        });
        let (original, outcome) = architecture_events(&mut lender);
        assert_eq!(
            outcome,
            Err(ConstructionInterrupted::Budget {
                phase: ConstructionPhase::Architecture
            })
        );
        let reserve = ConstructionChargeSite::new(
            ConstructionPhase::Architecture,
            ConstructionChargeEvent::ReserveLayers,
            0,
        );
        assert_eq!(
            lender.cause().map(ConstructionChargeRefusal::site),
            Some(reserve)
        );
        assert_eq!(lender.usage(), case.reserve_before);
        // Objects so far: the ProfileCall reservation plus one per metadata lookup.
        assert_eq!(
            original.lookup_names().len() as u64,
            case.reserve_before.objects - 1,
            "every metadata lookup and its owned key string"
        );
        assert_eq!(original.reserved_layers(), 0);
        assert!(original.metadata().rope_frequency_base_bits.is_some());

        // A2b: budget at the very last event, the output.weight lookup.
        let mut lender = Counting::new(ConstructionCharge {
            work: case.golden.work - 1,
            ..ConstructionBudget::DEFAULT_LIMITS
        });
        let (original, outcome) = architecture_events(&mut lender);
        assert!(matches!(
            outcome,
            Err(ConstructionInterrupted::Budget { .. })
        ));
        assert_eq!(
            lender.cause().map(ConstructionChargeRefusal::site),
            Some(ConstructionChargeSite::new(
                ConstructionPhase::Architecture,
                ConstructionChargeEvent::TensorLookup,
                case.last_lookup
            ))
        );
        assert_eq!(lender.usage(), case.last_before);
        assert_eq!(original.layers().len(), case.layers);
        let metadata = original.metadata();
        assert!(metadata.value_length.is_some() && metadata.token_embedding.is_some());
        assert!(metadata.output.is_none());
        assert!(original.architecture().is_none());

        // A3: a panic at the 21st PushLayer, after 20 pushed layers.
        let at = ConstructionChargeSite::new(
            ConstructionPhase::Architecture,
            ConstructionChargeEvent::PushLayer,
            20,
        );
        let mut lender = PanicAt::new(at, 0x00A3);
        let (original, outcome) = architecture_events(&mut lender);
        assert_eq!(
            outcome,
            Err(ConstructionInterrupted::Panic {
                phase: ConstructionPhase::Architecture
            })
        );
        assert_eq!(lender.inner.calls, case.panic_call);
        assert_eq!(lender.usage(), case.panic_before);
        assert_eq!(original.layers().len(), 20);
        let current = original.current_layer();
        assert_eq!(current.layer, Some(20));
        assert!(
            current.mlp_gate.is_some() && current.mlp_up.is_some() && current.mlp_down.is_some()
        );
        assert!(current.query.is_some() || current.qkv.is_some());
        assert_eq!(
            original.panic_payload().map(|payload| payload.address()),
            lender.raised
        );
        assert!(lender.raised.is_some());
        // Objects before the panic: the ProfileCall reservation, the reserved layer slots, 21 layer
        // bases and one owned name per lookup.
        assert_eq!(
            original.lookup_names().len() as u64,
            case.panic_before.objects - 1 - case.layers as u64 - 21
        );
    }

    #[test]
    #[ignore = "requires the original frozen Bielik 7B model file"]
    fn authentic_bielik_7b_from_gguf_controls() {
        authentic_controls(&Authentic {
            path: tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf"),
            profile: FrozenModelProfile::Bielik7BQ4Km,
            events: 497,
            golden: usage(495, 8638, 3_122_808, 0),
            reserve_before: usage(7, 168, 24_741, 0),
            reserve_objects_limit: 46,
            last_lookup: 413,
            last_before: usage(494, 8625, 3_117_712, 0),
            panic_call: 261,
            panic_before: usage(278, 4468, 1_624_294, 0),
            layers: 40,
            schedule: "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
        });
    }

    /// Packet revision 3 adds this file's golden (`tools/charge-goldens.txt`, `from_gguf qwen36`).
    #[test]
    #[ignore = "requires the original frozen Qwen 3.6 27B NVFP4 model file"]
    fn authentic_qwen_36_nvfp4_from_gguf_controls() {
        authentic_controls(&Authentic {
            path: tenta_test_models::path("bench/qwen36-27b-NVFP4.gguf"),
            profile: FrozenModelProfile::Qwen36Nvfp4,
            events: 740,
            golden: usage(738, 12_840, 17_498_664, 0),
            reserve_before: usage(10, 276, 77_733, 0),
            reserve_objects_limit: 73,
            last_lookup: 608,
            last_before: usage(737, 12_827, 17_479_358, 0),
            panic_call: 248,
            panic_before: usage(289, 4264, 5_684_884, 0),
            layers: 64,
            schedule: "DDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDA",
        });
    }

    #[test]
    #[ignore = "requires the original frozen Qwen 3.8 27B model file"]
    fn authentic_qwen_38_from_gguf_controls() {
        authentic_controls(&Authentic {
            path: tenta_test_models::path("bench/qwen38-27b-Q4_K_M.gguf"),
            profile: FrozenModelProfile::Qwen3827BQ4Km,
            events: 739,
            golden: usage(737, 12_810, 10_816_551, 0),
            reserve_before: usage(9, 246, 50_576, 0),
            reserve_objects_limit: 72,
            last_lookup: 607,
            last_before: usage(736, 12_797, 10_804_623, 0),
            panic_call: 247,
            panic_before: usage(288, 4234, 3_514_945, 0),
            layers: 64,
            schedule: "DDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDADDDA",
        });
    }
}

#[cfg(test)]
mod gguf_source_projection_tests {
    use super::*;

    pub(super) fn document(
        bits: u32,
        storage: QuantizationType,
    ) -> tenta_model_formats::GgufReadReady<std::io::Cursor<Vec<u8>>> {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let mut bytes = b"GGUF".to_vec();
        bytes.extend_from_slice(&3_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        bytes.extend_from_slice(&1_u64.to_le_bytes());
        text(&mut bytes, "parameter");
        bytes.extend_from_slice(&6_u32.to_le_bytes());
        bytes.extend_from_slice(&bits.to_le_bytes());
        text(&mut bytes, "weight");
        bytes.extend_from_slice(&1_u32.to_le_bytes());
        let (elements, stored) = storage.storage();
        bytes.extend_from_slice(&elements.to_le_bytes());
        bytes.extend_from_slice(&storage.ggml_type().to_le_bytes());
        bytes.extend_from_slice(&0_u64.to_le_bytes());
        bytes.resize(bytes.len().next_multiple_of(32), 0);
        bytes.resize(bytes.len() + stored as usize, 0);
        let file_len = bytes.len() as u64;
        let mut original = tenta_model_formats::GgufReadConstruction::holding(
            tenta_model_formats::GgufReadInput::Reader {
                reader: std::io::Cursor::new(bytes),
                file_len,
            },
            tenta_model_formats::GgufLimits::default(),
        );
        GgufDocument::read(&mut original, None).expect("actual GGUF source");
        match original.into_ready() {
            tenta_model_formats::GgufReadOutcome::Ready(ready) => ready,
            tenta_model_formats::GgufReadOutcome::Interrupted(original) => {
                panic!("actual GGUF source interrupted: {:?}", original.refusal())
            }
        }
    }

    #[test]
    fn original_positive_f32_projection_materializes_exact_source_bits_and_refuses_nonpositive_or_nonfinite()
     {
        for bits in [
            1.0_f32.to_bits(),
            1e-5_f32.to_bits(),
            1_000_000.0_f32.to_bits(),
            1_u32,
        ] {
            let source = document(bits, QuantizationType::F32);
            assert_eq!(
                required_positive_f32_bits(source.document(), &mut vec!["parameter".to_owned()])
                    .expect("positive finite original value"),
                bits
            );
        }
        for bits in [
            0_u32,
            0x8000_0000,
            (-1.0_f32).to_bits(),
            f32::INFINITY.to_bits(),
            0x7f80_0001,
        ] {
            let source = document(bits, QuantizationType::F32);
            assert!(matches!(
                required_positive_f32_bits(source.document(), &mut vec!["parameter".to_owned()]),
                Err(ArchitectureError::InvalidConfig(
                    "positive finite F32 metadata"
                ))
            ));
        }
    }

    #[test]
    fn original_closed_weight_projection_preserves_four_encodings_and_refuses_unimplemented_storage()
     {
        for (storage, expected) in [
            (QuantizationType::Q4K, WeightEncoding::Q4K),
            (QuantizationType::Q6K, WeightEncoding::Q6K),
            (QuantizationType::Q8_0, WeightEncoding::Q8_0),
            (QuantizationType::Nvfp4, WeightEncoding::Nvfp4),
        ] {
            let source = document(1.0_f32.to_bits(), storage);
            assert_eq!(
                optional_tensor_encoding(source.document(), &mut vec!["weight".to_owned()])
                    .expect("original supported encoding"),
                Some(expected)
            );
        }
        for storage in [
            QuantizationType::F32,
            QuantizationType::F16,
            QuantizationType::Q4_0,
            QuantizationType::Q4_1,
            QuantizationType::Q5_0,
            QuantizationType::Q5_1,
            QuantizationType::Q8_1,
            QuantizationType::Q2K,
            QuantizationType::Q3K,
            QuantizationType::Q5K,
            QuantizationType::Q8K,
            QuantizationType::Iq2Xxs,
            QuantizationType::Iq2Xs,
            QuantizationType::Iq3Xxs,
            QuantizationType::Iq1S,
            QuantizationType::Iq4Nl,
            QuantizationType::Iq3S,
            QuantizationType::Iq2S,
            QuantizationType::Iq4Xs,
            QuantizationType::I8,
            QuantizationType::I16,
            QuantizationType::I32,
            QuantizationType::I64,
            QuantizationType::F64,
            QuantizationType::Iq1M,
            QuantizationType::Bf16,
            QuantizationType::Tq1_0,
            QuantizationType::Tq2_0,
            QuantizationType::Mxfp4,
            QuantizationType::Q1_0,
            QuantizationType::Q2_0,
        ] {
            let source = document(1.0_f32.to_bits(), storage);
            assert!(
                matches!(optional_tensor_encoding(source.document(), &mut vec!["weight".to_owned()]), Err(ArchitectureError::InvalidWeightType(name)) if name == "weight")
            );
        }
    }

    /// Review L1 (charge table m-8): a refusal moves the name its lookup event built into the typed
    /// error. The name leaves the construction's list and the error owns the same heap buffer, so
    /// no second copy was made.
    #[test]
    fn a_refused_lookup_moves_its_retained_name_into_the_error() {
        let source = document(1.0_f32.to_bits(), QuantizationType::F32);
        let document = source.document();
        type Lookup = fn(&GgufDocument, &mut Vec<String>) -> Result<(), ArchitectureError>;
        let cases: [(&str, Lookup, &str); 6] = [
            (
                "absent.key",
                |d, n| required_u32(d, n).map(drop),
                "MissingMetadata",
            ),
            (
                "parameter",
                |d, n| required_u32(d, n).map(drop),
                "InvalidMetadataType",
            ),
            (
                "absent.key",
                |d, n| required_positive_f32_bits(d, n).map(drop),
                "MissingMetadata",
            ),
            (
                "parameter",
                |d, n| required_array_count(d, n, ValueType::String).map(drop),
                "InvalidMetadataType",
            ),
            (
                "absent.weight",
                |d, n| tensor_encoding(d, n).map(drop),
                "MissingTensor",
            ),
            (
                "weight",
                |d, n| optional_tensor_encoding(d, n).map(drop),
                "InvalidWeightType",
            ),
        ];
        for (name, lookup, kind) in cases {
            let mut names = vec!["earlier.name".to_owned(), name.to_owned()];
            let retained = names[1].as_ptr();
            let error = lookup(document, &mut names).expect_err("a refusal");
            let moved = match &error {
                ArchitectureError::MissingMetadata(moved)
                | ArchitectureError::InvalidMetadataType(moved)
                | ArchitectureError::MissingTensor(moved)
                | ArchitectureError::InvalidWeightType(moved) => moved,
                other => panic!("unexpected refusal {other:?}"),
            };
            assert!(format!("{error:?}").starts_with(kind), "{name}: {error:?}");
            assert_eq!(moved, name);
            assert_eq!(
                moved.as_ptr(),
                retained,
                "{name}: the same buffer, not a copy"
            );
            assert_eq!(
                names,
                vec!["earlier.name".to_owned()],
                "{name}: moved out of the list"
            );
        }
    }
}
