// =============================================================================
// File: frozen.rs
// Description: The closed P01 High and Core IR contracts, kept exactly as the two AMD model paths
//              left them, and re-exported from the crate root so `tenta-graph` and
//              `tenta-compiler` keep compiling against the paths they were written against.
// Example: HighNode::new(NodeId(1), HighOperation::RmsNorm, vec![NodeId(0)], shape)
// =============================================================================

//! This module is the P01 subset. It is not the model the rest of this crate builds: it enumerates
//! operators, which is exactly what chapter 9.1 says a High IR must not do. It stays because the
//! two P01 model paths, `tenta-graph` and `tenta-compiler` are written against it, and rewriting
//! them is `TF-P02-008`'s work, not this card's. Nothing in the new modules depends on anything
//! here, and nothing here depends on the new modules.

use std::fmt;

pub const MAX_TENSOR_ELEMENTS: u64 = 1 << 40;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElementType {
    U32,
    F32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum WeightEncoding {
    Q4K,
    Q6K,
    Q8_0,
    Nvfp4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProjectionRole {
    Query,
    Key,
    Value,
    QueryKeyValue,
    AttentionOutput,
    FeedForwardGate,
    FeedForwardUp,
    FeedForwardDown,
    DeltaAlpha,
    DeltaBeta,
    DeltaOutput,
    Logits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum PositionEncoding {
    FullRotary,
    SectionedRotary { sections: [u32; 4] },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum StateKind {
    KvCache,
    Convolution,
    Recurrent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateAccess {
    ReadAppend,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateEffect {
    pub kind: StateKind,
    pub access: StateAccess,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Capability {
    QuantizedProjection,
    Rotary,
    KvState,
    CausalAttention,
    GatedSilu,
    DeltaConvolution,
    DeltaRecurrence,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorSpec {
    pub element_type: ElementType,
    pub dimensions: Vec<u64>,
}

impl TensorSpec {
    pub fn new(element_type: ElementType, dimensions: Vec<u64>) -> Result<Self, IrError> {
        let tensor = Self {
            element_type,
            dimensions,
        };
        tensor.validate()?;
        Ok(tensor)
    }

    pub fn validate(&self) -> Result<u64, IrError> {
        if self.dimensions.is_empty() || self.dimensions.len() > 4 {
            return Err(IrError::InvalidRank(self.dimensions.len()));
        }
        self.dimensions
            .iter()
            .try_fold(1u64, |elements, dimension| {
                if *dimension == 0 {
                    return Err(IrError::ZeroDimension);
                }
                let elements = elements
                    .checked_mul(*dimension)
                    .ok_or(IrError::ElementCountOverflow)?;
                if elements > MAX_TENSOR_ELEMENTS {
                    return Err(IrError::ElementCountLimit(elements));
                }
                Ok(elements)
            })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HighOperation {
    TokenInput,
    TokenEmbedding {
        weights: WeightEncoding,
    },
    RmsNorm,
    Projection {
        role: ProjectionRole,
        weights: WeightEncoding,
    },
    Rotary {
        encoding: PositionEncoding,
    },
    CausalAttention {
        gate: Option<WeightEncoding>,
    },
    ResidualAdd,
    GatedSiluMlp {
        gate: WeightEncoding,
        up: WeightEncoding,
        down: WeightEncoding,
    },
    GatedDeltaNet {
        qkv: WeightEncoding,
        alpha: WeightEncoding,
        beta: WeightEncoding,
        output: WeightEncoding,
    },
    LogitsProjection {
        weights: WeightEncoding,
    },
}

impl HighOperation {
    pub const fn required_inputs(self) -> usize {
        match self {
            Self::TokenInput => 0,
            Self::ResidualAdd => 2,
            Self::CausalAttention { .. } => 3,
            _ => 1,
        }
    }

    pub fn required_capabilities(self) -> &'static [Capability] {
        match self {
            Self::TokenInput | Self::RmsNorm | Self::ResidualAdd => &[],
            Self::TokenEmbedding { .. }
            | Self::Projection { .. }
            | Self::LogitsProjection { .. } => &[Capability::QuantizedProjection],
            Self::Rotary { .. } => &[Capability::Rotary],
            Self::CausalAttention { .. } => &[Capability::KvState, Capability::CausalAttention],
            Self::GatedSiluMlp { .. } => &[Capability::QuantizedProjection, Capability::GatedSilu],
            Self::GatedDeltaNet { .. } => &[
                Capability::QuantizedProjection,
                Capability::DeltaConvolution,
                Capability::DeltaRecurrence,
            ],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreOperation {
    TokenInput,
    EmbeddingGather {
        weights: WeightEncoding,
    },
    RmsNorm,
    QuantizedProjection {
        role: ProjectionRole,
        weights: WeightEncoding,
    },
    Rotary {
        encoding: PositionEncoding,
    },
    KvCausalAttention {
        gate: Option<WeightEncoding>,
    },
    Add,
    GatedSilu {
        gate: WeightEncoding,
        up: WeightEncoding,
        down: WeightEncoding,
    },
    DeltaConvolution,
    DeltaRecurrentUpdate {
        qkv: WeightEncoding,
        alpha: WeightEncoding,
        beta: WeightEncoding,
        output: WeightEncoding,
    },
    LogitsProjection {
        weights: WeightEncoding,
    },
}

impl CoreOperation {
    pub const fn required_inputs(self) -> usize {
        match self {
            Self::TokenInput => 0,
            Self::Add => 2,
            Self::KvCausalAttention { .. } => 3,
            _ => 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HighNode {
    pub id: NodeId,
    pub operation: HighOperation,
    pub inputs: Vec<NodeId>,
    pub output: TensorSpec,
    pub state_effects: Vec<StateEffect>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreNode {
    pub id: NodeId,
    pub operation: CoreOperation,
    pub inputs: Vec<NodeId>,
    pub output: TensorSpec,
    pub state_effects: Vec<StateEffect>,
}

pub const fn state_effect(kind: StateKind) -> StateEffect {
    StateEffect {
        kind,
        access: StateAccess::ReadAppend,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IrError {
    InvalidRank(usize),
    ZeroDimension,
    ElementCountOverflow,
    ElementCountLimit(u64),
}

impl fmt::Display for IrError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for IrError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tensor_bounds_fail_closed() {
        assert_eq!(
            TensorSpec::new(ElementType::F32, vec![0]),
            Err(IrError::ZeroDimension)
        );
        assert!(matches!(
            TensorSpec::new(ElementType::F32, vec![MAX_TENSOR_ELEMENTS, 2]),
            Err(IrError::ElementCountLimit(_))
        ));
    }

    #[test]
    fn capability_sets_are_closed() {
        assert_eq!(
            HighOperation::CausalAttention { gate: None }.required_capabilities(),
            &[Capability::KvState, Capability::CausalAttention]
        );
        assert_eq!(HighOperation::TokenInput.required_capabilities(), &[]);
    }
}
