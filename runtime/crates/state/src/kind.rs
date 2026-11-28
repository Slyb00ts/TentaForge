// =============================================================================
// File: kind.rs
// Description: What a state *is*. Ten named kinds and one that must be registered before it exists.
// Example: registry.resolve(StateKind::Custom(id))?
// =============================================================================

use crate::error::{StateRefusal, StateResult, VariantSubject};
use crate::identity::StateTypeId;
use std::collections::BTreeMap;
use std::fmt;

/// The kind of one logical state.
///
/// Ten named kinds, from chapter 17, and `Custom`. A `Custom` identity is not a kind until somebody
/// registers what it means: [`StateSemanticRegistry::resolve`] refuses an unregistered one, and it
/// refuses it *before* anything is allocated, because an unregistered semantic is a state nobody
/// can say the shape, the encoding or the lifetime of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum StateKind {
    KvCache,
    SsmState,
    RecurrentState,
    ConvolutionState,
    AttentionIndexState,
    EncoderOutputState,
    CalibrationState,
    VisionState,
    AudioState,
    DiffusionState,
    Custom(StateTypeId),
}

impl StateKind {
    /// Every named kind, in the order chapter 17 declares them. `Custom` is not here: it has no
    /// single value.
    pub const NAMED: [Self; 10] = [
        Self::KvCache,
        Self::SsmState,
        Self::RecurrentState,
        Self::ConvolutionState,
        Self::AttentionIndexState,
        Self::EncoderOutputState,
        Self::CalibrationState,
        Self::VisionState,
        Self::AudioState,
        Self::DiffusionState,
    ];

    /// The name this kind has wherever it crosses a boundary or enters a fingerprint.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::KvCache => "kv-cache",
            Self::SsmState => "ssm-state",
            Self::RecurrentState => "recurrent-state",
            Self::ConvolutionState => "convolution-state",
            Self::AttentionIndexState => "attention-index-state",
            Self::EncoderOutputState => "encoder-output-state",
            Self::CalibrationState => "calibration-state",
            Self::VisionState => "vision-state",
            Self::AudioState => "audio-state",
            Self::DiffusionState => "diffusion-state",
            Self::Custom(_) => "custom",
        }
    }

    /// Reads a named kind back from text. `Custom` is deliberately not parseable: an identity that
    /// came from text is an identity nobody registered.
    pub fn parse(text: &str) -> StateResult<Self> {
        for kind in Self::NAMED {
            if kind.as_str() == text {
                return Ok(kind);
            }
        }
        Err(StateRefusal::UnknownVariant {
            subject: VariantSubject::StateKind,
        })
    }
}

impl fmt::Display for StateKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Custom(id) => write!(formatter, "custom({id})"),
            other => formatter.write_str(other.as_str()),
        }
    }
}

/// One registered custom semantic.
///
/// The version is part of the identity of what was registered, not a hint: two versions of one
/// semantic are two semantics, and a state produced under one is not readable as the other.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredSemantic {
    id: StateTypeId,
    name: String,
    version: u32,
}

impl RegisteredSemantic {
    pub fn new(id: StateTypeId, name: &str, version: u32) -> StateResult<Self> {
        if name.is_empty() || !name.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(StateRefusal::MalformedSemanticName);
        }
        Ok(Self {
            id,
            name: name.to_owned(),
            version,
        })
    }

    #[must_use]
    pub const fn id(&self) -> StateTypeId {
        self.id
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

/// What a `Custom` kind may mean.
///
/// Empty by default and never permissive: a registry that answered "probably fine" for an
/// unregistered identity would be the silent fallback this crate exists to refuse.
#[derive(Clone, Debug, Default)]
pub struct StateSemanticRegistry {
    semantics: BTreeMap<u64, RegisteredSemantic>,
}

impl StateSemanticRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers a semantic, refusing a second registration of one identity.
    pub fn register(&mut self, semantic: RegisteredSemantic) -> StateResult<()> {
        if self.semantics.contains_key(&semantic.id().get()) {
            return Err(StateRefusal::DuplicateSemantic { id: semantic.id() });
        }
        self.semantics.insert(semantic.id().get(), semantic);
        Ok(())
    }

    /// Admits a kind, or refuses it.
    ///
    /// A named kind is always admitted; a `Custom` one only if it was registered. The refusal names
    /// the identity so an operator can see which semantic a deployment is missing.
    pub fn resolve(&self, kind: StateKind) -> StateResult<StateKind> {
        match kind {
            StateKind::Custom(id) => {
                if self.semantics.contains_key(&id.get()) {
                    Ok(kind)
                } else {
                    Err(StateRefusal::UnregisteredSemantic { id })
                }
            }
            named => Ok(named),
        }
    }

    /// What a registered identity means, for a diagnostic that has to print it.
    #[must_use]
    pub fn semantic(&self, id: StateTypeId) -> Option<&RegisteredSemantic> {
        self.semantics.get(&id.get())
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.semantics.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.semantics.is_empty()
    }
}
