// =============================================================================
// File: window.rs
// Description: The context window policy, declared per layer, and the part of it that enters the
//              semantic fingerprint.
// Example: policy.covers(position, range)?
// =============================================================================

//! Chapter 17.1 says three things and each is a rule here rather than a paragraph.
//!
//! **The policy is per layer.** Architectures mix attention ranges — some layers sliding, some
//! global — so [`LayerWindowPolicies`] holds one policy per layer index and a state whose layers
//! disagree is a state whose layers disagree, not an average.
//!
//! **Window movement is an explicit versioned operation.** Chapter 17.1 names three — shifting,
//! evicting and context shifting — and this card implements two: `StateRuntime::shift_window` and
//! `StateRuntime::evict_before`, each publishing a new [`WindowShift`] with its own generation.
//! Context shifting — re-basing the positions a state holds so a shifted window keeps its position
//! encoding — is *not* one of them and is not subsumed by either: it rewrites positions rather than
//! moving a boundary, and it needs the position-encoding contract this card does not own. It is
//! recorded as absent in `TF-P02-012`'s Known issues rather than claimed here. What is true of both
//! operations that do exist is that nothing here is reachable from a kernel, which is the point — a
//! kernel that moved the window as a side effect would move it without a version.
//!
//! **The policy enters the semantic fingerprint.** A prefix that was trimmed and a prefix that was
//! shifted are not the same as a full prefix with the same tokens, and
//! [`LayerWindowPolicies::fingerprint`] is what makes a cache unable to confuse them. This card
//! produces the fingerprint; `TF-P02-015` is what consumes it.

use crate::canonical::CanonicalWriter;
use crate::error::{StateRefusal, StateResult, VariantSubject, WindowSubject};
use crate::identity::StateRange;
use std::fmt;
use tenta_core_types::ContentHash;

/// How much of the past a layer attends to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ContextWindowPolicy {
    /// Everything from the beginning.
    Full,
    /// The last `window` positions.
    SlidingWindow { window: u64 },
    /// The first `sinks` positions and the last `window` ones. The gap in the middle is the point:
    /// a fingerprint that ignored it would call two different prefixes one.
    SinkPlusWindow { sinks: u64, window: u64 },
    /// The window is compressed rather than dropped, under a named, versioned specification.
    Compressive { spec: CompressionSpec },
}

/// The identity of a compression specification.
///
/// This card carries it and compares it; what it means — the algorithm, the error contract, the
/// quality profile — is `TF-P02-013`'s. Two states compressed under different specifications are
/// different states, which is the whole reason it is part of the identity here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CompressionSpec {
    id: u64,
    version: u32,
}

impl CompressionSpec {
    #[must_use]
    pub const fn new(id: u64, version: u32) -> Self {
        Self { id, version }
    }

    #[must_use]
    pub const fn id(self) -> u64 {
        self.id
    }

    #[must_use]
    pub const fn version(self) -> u32 {
        self.version
    }
}

impl fmt::Display for CompressionSpec {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "compression/{}/v{}", self.id, self.version)
    }
}

impl ContextWindowPolicy {
    /// The name this policy has in a fingerprint and in a diagnostic.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Full => "full",
            Self::SlidingWindow { .. } => "sliding-window",
            Self::SinkPlusWindow { .. } => "sink-plus-window",
            Self::Compressive { .. } => "compressive",
        }
    }

    /// Reads the shape of a policy back from text. The numbers are not in the text: a policy is its
    /// name *and* its sizes, and a parser that invented the sizes would produce a policy nobody
    /// declared.
    pub fn parse_shape(text: &str) -> StateResult<&'static str> {
        for name in ["full", "sliding-window", "sink-plus-window", "compressive"] {
            if name == text {
                return Ok(name);
            }
        }
        Err(StateRefusal::UnknownVariant {
            subject: VariantSubject::ContextWindowPolicy,
        })
    }

    /// Refuses a policy whose numbers do not describe a window.
    ///
    /// A zero window keeps nothing and would make every position evictable; sinks that overlap the
    /// window make the two halves one, which is a different policy wearing this one's name.
    pub fn admit(self) -> StateResult<Self> {
        match self {
            Self::Full => Ok(self),
            Self::SlidingWindow { window } => {
                if window == 0 {
                    return Err(StateRefusal::WindowPolicyViolated {
                        subject: WindowSubject::Window,
                    });
                }
                Ok(self)
            }
            Self::SinkPlusWindow { sinks, window } => {
                if window == 0 {
                    return Err(StateRefusal::WindowPolicyViolated {
                        subject: WindowSubject::Window,
                    });
                }
                if sinks == 0 {
                    return Err(StateRefusal::WindowPolicyViolated {
                        subject: WindowSubject::Sinks,
                    });
                }
                Ok(self)
            }
            Self::Compressive { spec } => {
                if spec.version() == 0 {
                    return Err(StateRefusal::WindowPolicyViolated {
                        subject: WindowSubject::Compression,
                    });
                }
                Ok(self)
            }
        }
    }

    /// Whether a position is still attended to, given the range the state covers.
    ///
    /// The answer for `Compressive` is `true`: a compressed position is still attended to, through
    /// its compressed form. Saying `false` would make eviction look legal for something the layer
    /// still reads.
    pub fn attends(self, position: u64, range: StateRange) -> StateResult<bool> {
        if position < range.start() || position >= range.end() {
            return Err(StateRefusal::OutsideRange { position });
        }
        Ok(match self {
            Self::Full | Self::Compressive { .. } => true,
            Self::SlidingWindow { window } => position >= range.end().saturating_sub(window),
            Self::SinkPlusWindow { sinks, window } => {
                position < range.start().saturating_add(sinks)
                    || position >= range.end().saturating_sub(window)
            }
        })
    }

    /// The lowest position this layer still attends to over a range.
    ///
    /// Everything below it is attended by nobody in this layer, so everything below it is what an
    /// eviction may take. For `Full` and `Compressive` that is the start of the range — a
    /// compressed position is still read, through its compressed form — and for `SinkPlusWindow` it
    /// is also the start, because the sinks live there and are never dropped.
    ///
    /// This and [`Self::attends`] are the same rule read from two directions, and
    /// `every_position_below_the_first_attended_one_is_unattended` holds them together.
    #[must_use]
    pub fn first_attended(self, range: StateRange) -> u64 {
        match self {
            Self::Full | Self::Compressive { .. } | Self::SinkPlusWindow { .. } => range.start(),
            Self::SlidingWindow { window } => range
                .end()
                .saturating_sub(window)
                .max(range.start())
                .min(range.end()),
        }
    }

    /// Whether this policy has a bounded window that shifting could move.
    ///
    /// `Full` has none: there is no boundary to slide, so a shift asked of it is
    /// [`StateRefusal::NoWindowToShift`] rather than a published no-op.
    #[must_use]
    pub const fn has_window(self) -> bool {
        match self {
            Self::Full => false,
            Self::SlidingWindow { .. } | Self::SinkPlusWindow { .. } | Self::Compressive { .. } => {
                true
            }
        }
    }

    /// Writes the policy into a canonical encoding, whole.
    ///
    /// Every field, including the numbers. A fingerprint that carried only the name would call a
    /// 512-position window and a 4096-position one the same policy.
    pub(crate) fn encode(self, writer: &mut CanonicalWriter) {
        writer.text(self.as_str());
        match self {
            Self::Full => {}
            Self::SlidingWindow { window } => writer.u64(window),
            Self::SinkPlusWindow { sinks, window } => {
                writer.u64(sinks);
                writer.u64(window);
            }
            Self::Compressive { spec } => {
                writer.u64(spec.id());
                writer.u32(spec.version());
            }
        }
    }
}

impl fmt::Display for ContextWindowPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Full => formatter.write_str("full"),
            Self::SlidingWindow { window } => write!(formatter, "sliding-window({window})"),
            Self::SinkPlusWindow { sinks, window } => {
                write!(formatter, "sink-plus-window({sinks}, {window})")
            }
            Self::Compressive { spec } => write!(formatter, "compressive({spec})"),
        }
    }
}

/// The window policy of every layer of one state.
///
/// A list rather than one value, because chapter 17.1 says architectures mix ranges. Two states
/// whose layers differ anywhere are different states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerWindowPolicies {
    layers: Vec<ContextWindowPolicy>,
}

impl LayerWindowPolicies {
    /// Takes the per-layer policies, refusing an empty list and any policy that is not a window.
    pub fn new(layers: Vec<ContextWindowPolicy>) -> StateResult<Self> {
        if layers.is_empty() {
            return Err(StateRefusal::WindowPolicyViolated {
                subject: WindowSubject::Window,
            });
        }
        let mut admitted = Vec::with_capacity(layers.len());
        for policy in layers {
            admitted.push(policy.admit()?);
        }
        Ok(Self { layers: admitted })
    }

    /// One policy for every layer.
    pub fn uniform(policy: ContextWindowPolicy, layers: usize) -> StateResult<Self> {
        Self::new(vec![policy; layers.max(1)])
    }

    #[must_use]
    pub fn layers(&self) -> &[ContextWindowPolicy] {
        &self.layers
    }

    /// The policy of one layer, refusing an index the state does not have.
    pub fn layer(&self, index: usize) -> StateResult<ContextWindowPolicy> {
        self.layers
            .get(index)
            .copied()
            .ok_or(StateRefusal::OutsideRange {
                position: index as u64,
            })
    }

    /// The first position no layer of this state attends to any more — the eviction boundary.
    ///
    /// One layer that still reads a position is enough to keep it, so this is the minimum over the
    /// layers. A state whose layers are all `Full` answers with the start of the range, which is
    /// what makes `evict_before` refuse: there is nothing outside the window because every layer's
    /// window is the whole range.
    pub fn evictable_before(&self, range: StateRange) -> StateResult<u64> {
        let mut boundary = range.end();
        for index in 0..self.layers.len() {
            boundary = boundary.min(self.layer(index)?.first_attended(range));
        }
        Ok(boundary.max(range.start()))
    }

    /// Whether any layer has a bounded window a shift could move.
    #[must_use]
    pub fn has_window(&self) -> bool {
        self.layers.iter().any(|policy| policy.has_window())
    }

    /// The part of the semantic fingerprint this policy contributes.
    ///
    /// Whole: every layer, in order, with its numbers. This is what stops a trimmed prefix from
    /// being taken for a full one that happens to hold the same tokens.
    pub fn fingerprint(&self, range: StateRange, shift: WindowShift) -> StateResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("layer-window-policies");
        writer.u64(self.layers.len() as u64);
        for policy in &self.layers {
            policy.encode(&mut writer);
        }
        writer.u64(range.start());
        writer.u64(range.end());
        writer.u64(shift.evicted_before());
        writer.u64(shift.shifted_by());
        writer.u64(shift.generation());
        writer.hash(crate::canonical::schema("state-window-fingerprint", 1)?)
    }
}

/// How far a state's window has actually moved.
///
/// Two numbers and a generation, and the generation is why this is a value rather than a pair of
/// counters: shifting the window is a versioned operation, so the fingerprint has to be able to
/// tell "shifted once by four" from "shifted four times by one" when the runtime says they differ.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WindowShift {
    evicted_before: u64,
    shifted_by: u64,
    generation: u64,
}

impl WindowShift {
    /// A state whose window has not moved.
    #[must_use]
    pub const fn none() -> Self {
        Self {
            evicted_before: 0,
            shifted_by: 0,
            generation: 0,
        }
    }

    #[must_use]
    pub const fn evicted_before(self) -> u64 {
        self.evicted_before
    }

    #[must_use]
    pub const fn shifted_by(self) -> u64 {
        self.shifted_by
    }

    /// How many explicit window operations have been applied.
    #[must_use]
    pub const fn generation(self) -> u64 {
        self.generation
    }

    /// Evicts everything before a position, refusing a move backwards.
    ///
    /// A window that could move backwards would let a state that dropped a prefix claim to hold it
    /// again, which is the fingerprint collision this whole module exists to prevent.
    pub fn evict_before(self, position: u64) -> StateResult<Self> {
        if position < self.evicted_before {
            return Err(StateRefusal::WindowPolicyViolated {
                subject: WindowSubject::Shift,
            });
        }
        Ok(Self {
            evicted_before: position,
            shifted_by: self.shifted_by,
            generation: self
                .generation
                .checked_add(1)
                .ok_or(StateRefusal::RangeOverflow {
                    at: self.generation,
                })?,
        })
    }

    /// Shifts the window forward by a positive amount.
    pub fn shift_by(self, count: u64) -> StateResult<Self> {
        if count == 0 {
            return Err(StateRefusal::WindowPolicyViolated {
                subject: WindowSubject::Shift,
            });
        }
        let shifted_by = self
            .shifted_by
            .checked_add(count)
            .ok_or(StateRefusal::RangeOverflow {
                at: self.shifted_by,
            })?;
        Ok(Self {
            evicted_before: self.evicted_before,
            shifted_by,
            generation: self
                .generation
                .checked_add(1)
                .ok_or(StateRefusal::RangeOverflow {
                    at: self.generation,
                })?,
        })
    }
}
