// =============================================================================
// File: auxiliary.rs
// Description: What an auxiliary model promises the target: role, ABI, hidden-state taps, accepted
//              output semantics and the quantization combinations it is allowed in.
// Example: AuxiliaryModelContract::new(role, component, fingerprint, input, output, taps, ..)
// =============================================================================

use crate::canonical::CanonicalWrite;
use crate::component::ModelComponentRef;
use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use crate::irbind::{encode_position_encodings, encode_state_schema};
use crate::role::AuxiliaryModelRole;
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_ir::{LayeredPositionEncoding, StateSchemaRef};
use tenta_model_formats::QuantizationType;
use tenta_security::CanonicalWriter;

/// The shape facts about a target that an auxiliary has to have been fitted to.
///
/// These are the numbers chapter 19 makes the loader check — "input/output dimensions", "vocab", the
/// context the position encoding was built for. They live in the manifest body, so the signature
/// covers them, and the fingerprint below is derived from them rather than declared beside them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TargetModelProfile {
    hidden_size: u32,
    layers: u32,
    vocabulary_size: u32,
    context_length: u32,
    weight_quantization: QuantizationType,
}

impl TargetModelProfile {
    #[must_use]
    pub const fn new(
        hidden_size: u32,
        layers: u32,
        vocabulary_size: u32,
        context_length: u32,
        weight_quantization: QuantizationType,
    ) -> Self {
        Self {
            hidden_size,
            layers,
            vocabulary_size,
            context_length,
            weight_quantization,
        }
    }

    #[must_use]
    pub const fn hidden_size(self) -> u32 {
        self.hidden_size
    }

    #[must_use]
    pub const fn layers(self) -> u32 {
        self.layers
    }

    #[must_use]
    pub const fn vocabulary_size(self) -> u32 {
        self.vocabulary_size
    }

    #[must_use]
    pub const fn context_length(self) -> u32 {
        self.context_length
    }

    #[must_use]
    pub const fn weight_quantization(self) -> QuantizationType {
        self.weight_quantization
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.hidden_size);
        writer.u32(self.layers);
        writer.u32(self.vocabulary_size);
        writer.u32(self.context_length);
        writer.text(self.weight_quantization.name());
    }
}

/// What an auxiliary claims about the target it was fitted to.
///
/// Computed, never declared by a caller. [`TargetCompatibilityFingerprint::of`] is the only
/// constructor, so a contract cannot carry a fingerprint that describes a different target than the
/// one the manifest names — the loader recomputes it and compares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetCompatibilityFingerprint(ContentHash);

impl TargetCompatibilityFingerprint {
    /// Derives the fingerprint from the target's identity, shape, position encoding and state
    /// schema.
    pub fn of(
        target: &ModelComponentRef,
        profile: &TargetModelProfile,
        position_encoding: &[LayeredPositionEncoding],
        state_schema: &[StateSchemaRef],
    ) -> ModelRuntimeResult<Self> {
        let domain =
            SchemaId::new("model-target-compatibility", 1).map_err(ModelRuntimeRefusal::Core)?;
        let mut writer = CanonicalWriter::new();
        // The target's *semantic* identity, not its bytes: an auxiliary stays compatible across a
        // weight format swap, which is the whole point of the split in chapter 19.
        target.encode_semantic(&mut writer);
        profile.encode(&mut writer);
        encode_position_encodings(position_encoding, &mut writer)?;
        writer.sequence(state_schema, |writer, schema| {
            encode_state_schema(schema, writer);
        });
        Ok(Self(
            writer.hash(domain).map_err(ModelRuntimeRefusal::Security)?,
        ))
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.0);
    }
}

impl fmt::Display for TargetCompatibilityFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// What a component takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentInputAbi {
    hidden_size: u32,
    max_sequence: u32,
    element: QuantizationType,
}

impl ComponentInputAbi {
    #[must_use]
    pub const fn new(hidden_size: u32, max_sequence: u32, element: QuantizationType) -> Self {
        Self {
            hidden_size,
            max_sequence,
            element,
        }
    }

    #[must_use]
    pub const fn hidden_size(self) -> u32 {
        self.hidden_size
    }

    #[must_use]
    pub const fn max_sequence(self) -> u32 {
        self.max_sequence
    }

    #[must_use]
    pub const fn element(self) -> QuantizationType {
        self.element
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.hidden_size);
        writer.u32(self.max_sequence);
        writer.text(self.element.name());
    }
}

/// What a component's output is, semantically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComponentOutputKind {
    Logits,
    HiddenStates,
    Embeddings,
    AudioFrames,
    AcceptedTokens,
}

impl ComponentOutputKind {
    pub const ALL: &'static [Self] = &[
        Self::Logits,
        Self::HiddenStates,
        Self::Embeddings,
        Self::AudioFrames,
        Self::AcceptedTokens,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Logits => "logits",
            Self::HiddenStates => "hidden-states",
            Self::Embeddings => "embeddings",
            Self::AudioFrames => "audio-frames",
            Self::AcceptedTokens => "accepted-tokens",
        }
    }

    /// Whether an output of this kind proposes tokens the target has to verify.
    #[must_use]
    pub const fn proposes_tokens(self) -> bool {
        matches!(self, Self::Logits | Self::AcceptedTokens)
    }
}

impl fmt::Display for ComponentOutputKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a component produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ComponentOutputAbi {
    kind: ComponentOutputKind,
    width: u32,
    element: QuantizationType,
}

impl ComponentOutputAbi {
    #[must_use]
    pub const fn new(kind: ComponentOutputKind, width: u32, element: QuantizationType) -> Self {
        Self {
            kind,
            width,
            element,
        }
    }

    #[must_use]
    pub const fn kind(self) -> ComponentOutputKind {
        self.kind
    }

    /// The trailing extent: vocabulary for logits, hidden size for hidden states, and so on.
    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    #[must_use]
    pub const fn element(self) -> QuantizationType {
        self.element
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.kind.as_str());
        writer.u32(self.width);
        writer.text(self.element.name());
    }
}

/// Where in a layer a hidden state is taken from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum HiddenStateTapPoint {
    /// After the attention or recurrence, before the MLP.
    AfterMixer,
    /// After the MLP, before the residual add.
    AfterMlp,
    /// After the layer's residual add: the value the next layer sees.
    LayerOutput,
}

impl HiddenStateTapPoint {
    pub const ALL: &'static [Self] = &[Self::AfterMixer, Self::AfterMlp, Self::LayerOutput];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::AfterMixer => "after-mixer",
            Self::AfterMlp => "after-mlp",
            Self::LayerOutput => "layer-output",
        }
    }
}

impl fmt::Display for HiddenStateTapPoint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One hidden-state tap: which layer, taken where, at what width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct HiddenStateTapContract {
    layer: u32,
    point: HiddenStateTapPoint,
    width: u32,
}

impl HiddenStateTapContract {
    #[must_use]
    pub const fn new(layer: u32, point: HiddenStateTapPoint, width: u32) -> Self {
        Self {
            layer,
            point,
            width,
        }
    }

    #[must_use]
    pub const fn layer(self) -> u32 {
        self.layer
    }

    #[must_use]
    pub const fn point(self) -> HiddenStateTapPoint {
        self.point
    }

    #[must_use]
    pub const fn width(self) -> u32 {
        self.width
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.u32(self.layer);
        writer.text(self.point.as_str());
        writer.u32(self.width);
    }
}

/// What accepting this component's tokens does to the target's distribution.
///
/// Chapter 25: `Lossless` keeps the target's sampling distribution by rejection sampling, and a
/// lossy mode is admissible only as an explicit configuration that enters the execution
/// fingerprint. So the lossy arms carry their parameter, and there is no arm meaning "unspecified".
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcceptedOutputSemantics {
    /// The target's distribution is preserved exactly.
    LosslessRejectionSampling,
    /// A draft token is accepted when it is inside the target's top `k`. Lossy, and declared so.
    LossyTopKAgreement { k: u32 },
    /// A draft token is accepted when the target gives it at least this probability, in millionths.
    LossyProbabilityThreshold { probability_millionths: u32 },
    /// The component does not propose tokens at all. A vision projector has no accept semantics,
    /// and giving it "lossless" would be a claim nobody checked.
    NotAProposer,
}

impl AcceptedOutputSemantics {
    /// Whether this value is a claim about token acceptance.
    #[must_use]
    pub const fn proposes_tokens(self) -> bool {
        !matches!(self, Self::NotAProposer)
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LosslessRejectionSampling => "lossless-rejection-sampling",
            Self::LossyTopKAgreement { .. } => "lossy-top-k-agreement",
            Self::LossyProbabilityThreshold { .. } => "lossy-probability-threshold",
            Self::NotAProposer => "not-a-proposer",
        }
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.as_str());
        match self {
            Self::LosslessRejectionSampling | Self::NotAProposer => writer.u32(0),
            Self::LossyTopKAgreement { k } => writer.u32(*k),
            Self::LossyProbabilityThreshold {
                probability_millionths,
            } => writer.u32(*probability_millionths),
        }
    }
}

impl fmt::Display for AcceptedOutputSemantics {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One combination of target and component quantization that this component is allowed in.
///
/// An allowlist of pairs rather than a compatibility function: which quantizations of a drafter go
/// with which quantizations of a target is a measured fact about a particular pair of models, and a
/// rule that derived it would be a guess.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantizationCompatibilityRule {
    target: QuantizationType,
    component: QuantizationType,
}

impl QuantizationCompatibilityRule {
    #[must_use]
    pub const fn new(target: QuantizationType, component: QuantizationType) -> Self {
        Self { target, component }
    }

    #[must_use]
    pub const fn target(self) -> QuantizationType {
        self.target
    }

    #[must_use]
    pub const fn component(self) -> QuantizationType {
        self.component
    }

    /// Whether this rule admits a particular pair.
    #[must_use]
    pub fn admits(self, target: QuantizationType, component: QuantizationType) -> bool {
        self.target == target && self.component == component
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.target.name());
        writer.text(self.component.name());
    }
}

/// Everything the bundle says about one auxiliary component.
///
/// Chapter 19 lists these eight fields, and all eight are hashed. A component "without a complete
/// contract" is not expressible: there is no constructor that leaves one out and no `Default`.
#[derive(Clone, Debug, PartialEq)]
pub struct AuxiliaryModelContract {
    role: AuxiliaryModelRole,
    component: ModelComponentRef,
    target_compatibility: TargetCompatibilityFingerprint,
    input_abi: ComponentInputAbi,
    output_abi: ComponentOutputAbi,
    hidden_state_taps: Vec<HiddenStateTapContract>,
    accepted_output_semantics: AcceptedOutputSemantics,
    quantization_compatibility: Vec<QuantizationCompatibilityRule>,
}

impl AuxiliaryModelContract {
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn new(
        role: AuxiliaryModelRole,
        component: ModelComponentRef,
        target_compatibility: TargetCompatibilityFingerprint,
        input_abi: ComponentInputAbi,
        output_abi: ComponentOutputAbi,
        hidden_state_taps: Vec<HiddenStateTapContract>,
        accepted_output_semantics: AcceptedOutputSemantics,
        quantization_compatibility: Vec<QuantizationCompatibilityRule>,
    ) -> Self {
        Self {
            role,
            component,
            target_compatibility,
            input_abi,
            output_abi,
            hidden_state_taps,
            accepted_output_semantics,
            quantization_compatibility,
        }
    }

    #[must_use]
    pub const fn role(&self) -> &AuxiliaryModelRole {
        &self.role
    }

    #[must_use]
    pub const fn component(&self) -> &ModelComponentRef {
        &self.component
    }

    #[must_use]
    pub const fn target_compatibility(&self) -> &TargetCompatibilityFingerprint {
        &self.target_compatibility
    }

    #[must_use]
    pub const fn input_abi(&self) -> ComponentInputAbi {
        self.input_abi
    }

    #[must_use]
    pub const fn output_abi(&self) -> ComponentOutputAbi {
        self.output_abi
    }

    #[must_use]
    pub fn hidden_state_taps(&self) -> &[HiddenStateTapContract] {
        &self.hidden_state_taps
    }

    #[must_use]
    pub const fn accepted_output_semantics(&self) -> AcceptedOutputSemantics {
        self.accepted_output_semantics
    }

    #[must_use]
    pub fn quantization_compatibility(&self) -> &[QuantizationCompatibilityRule] {
        &self.quantization_compatibility
    }

    /// The same contract with a different physical artifact behind the component.
    #[must_use]
    pub fn re_carried(&self, component: ModelComponentRef) -> Self {
        let mut next = self.clone();
        next.component = component;
        next
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        self.role.encode(writer);
        self.component.encode(writer);
        self.target_compatibility.encode(writer);
        self.input_abi.encode(writer);
        self.output_abi.encode(writer);
        writer.sequence(&self.hidden_state_taps, |writer, tap| tap.encode(writer));
        self.accepted_output_semantics.encode(writer);
        writer.sequence(&self.quantization_compatibility, |writer, rule| {
            rule.encode(writer);
        });
    }

    /// The part of the contract that is the bundle's semantic identity.
    ///
    /// Chapter 19 makes a hidden-state tap change the bundle fingerprint, so the taps are here; the
    /// artifact bytes are not, so a re-export of the same drafter does not invalidate a cache.
    pub(crate) fn encode_semantic(&self, writer: &mut CanonicalWriter) {
        self.role.encode(writer);
        self.component.encode_semantic(writer);
        self.input_abi.encode(writer);
        self.output_abi.encode(writer);
        writer.sequence(&self.hidden_state_taps, |writer, tap| tap.encode(writer));
        self.accepted_output_semantics.encode(writer);
    }
}
