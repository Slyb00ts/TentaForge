// =============================================================================
// File: identity.rs
// Description: The graph-local identities — operations, values, regions and dependency tokens —
//              and the dialects a module can be written in.
// Example: let value = ValueId::new(3); let dialect = Dialect::Core;
// =============================================================================

use std::fmt;

macro_rules! graph_identity {
    ($name:ident, $prefix:literal, $doc:literal) => {
        #[doc = $doc]
        ///
        /// Graph-local, not a runtime identity: it means something inside one module and nothing
        /// outside it. The identities that cross process boundaries live in `tenta-core-types` and
        /// are a different kind of thing, which is why this is not one of them.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(u32);

        impl $name {
            #[must_use]
            pub const fn new(raw: u32) -> Self {
                Self(raw)
            }

            #[must_use]
            pub const fn get(self) -> u32 {
                self.0
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}{}", $prefix, self.0)
            }
        }
    };
}

graph_identity!(OpId, "%op", "One operation inside a module.");
graph_identity!(ValueId, "%", "One SSA value inside a module.");
graph_identity!(RegionId, "^region", "One region inside a module.");
graph_identity!(
    TokenId,
    "!tok",
    "One dependency token: the completion of an asynchronous operation, as a value the graph can \
     order against."
);
graph_identity!(
    ParticipantId,
    "@rank",
    "One participant of a collective, as the graph names it."
);
graph_identity!(
    CommunicatorId,
    "@comm",
    "One communicator: the membership a collective executes against."
);
graph_identity!(
    StateSlot,
    "$state",
    "One logical state a module reads or writes. The runtime identity of that state, its physical \
     representation and its location are not here; a slot is what the graph can say."
);
graph_identity!(
    ExpertId,
    "#expert",
    "One expert of a mixture-of-experts layer."
);

/// Which level of the stack a module is written at.
///
/// Not a chain: a target dialect is not "more" than a Core dialect, and lowering is not a
/// promotion. What the level decides is which operations may appear at all.
///
/// Deliberately **not** `#[non_exhaustive]`. Chapter 9 names four levels and this is that list; a
/// downstream wildcard arm would let a fifth default to whatever the reader's `_` branch does, and
/// the whole point of a level is that it decides what may appear at all.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DialectLevel {
    High,
    Core,
    Mid,
    Target,
}

impl DialectLevel {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::High => "high",
            Self::Core => "core",
            Self::Mid => "mid",
            Self::Target => "target",
        }
    }
}

impl fmt::Display for DialectLevel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A domain dialect of the High IR.
///
/// These are the families chapter 9.1 names. What they do *not* do is enumerate operators: an
/// operation is a registered semantics, and the dialect says which domain it belongs to.
///
/// Closed for the same reason as [`DialectLevel`]: a domain nobody has handled must break a build,
/// not fall into a wildcard.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DomainDialect {
    Language,
    Vision,
    Audio,
    Diffusion,
    Multimodal,
}

impl DomainDialect {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Language => "language",
            Self::Vision => "vision",
            Self::Audio => "audio",
            Self::Diffusion => "diffusion",
            Self::Multimodal => "multimodal",
        }
    }
}

impl fmt::Display for DomainDialect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A target dialect family.
///
/// Chapter 9.4 says outright that no single instruction-level IR fits every device, so these are
/// disjoint families rather than variants of one Low IR. A GPU SIMT operation in a CPU vector
/// module is a refusal, not a lowering opportunity.
///
/// Closed: chapter 9.4's whole claim is that these families are disjoint, which is only checkable
/// if the list of families is fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TargetDialect {
    CpuVector,
    GpuSimt,
    NpuGraph,
    Transport,
    Collective,
}

impl TargetDialect {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::CpuVector => "cpu-vector",
            Self::GpuSimt => "gpu-simt",
            Self::NpuGraph => "npu-graph",
            Self::Transport => "transport",
            Self::Collective => "collective",
        }
    }
}

impl fmt::Display for TargetDialect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The dialect one module is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Dialect {
    High(DomainDialect),
    Core,
    Mid,
    Target(TargetDialect),
}

impl Dialect {
    #[must_use]
    pub const fn level(self) -> DialectLevel {
        match self {
            Self::High(_) => DialectLevel::High,
            Self::Core => DialectLevel::Core,
            Self::Mid => DialectLevel::Mid,
            Self::Target(_) => DialectLevel::Target,
        }
    }
}

impl fmt::Display for Dialect {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::High(domain) => write!(formatter, "high/{domain}"),
            Self::Core => formatter.write_str("core"),
            Self::Mid => formatter.write_str("mid"),
            Self::Target(target) => write!(formatter, "target/{target}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The refusal messages are read through these prefixes, so they are pinned here.
    ///
    /// That the identities do not *interconvert* is a compilation that must fail, not an assertion:
    /// see the `compile_fail` doctests on `crate::graph_identities_do_not_interconvert`.
    #[test]
    fn graph_identities_display_with_their_own_prefix() {
        assert_eq!(ValueId::new(3).to_string(), "%3");
        assert_eq!(OpId::new(3).to_string(), "%op3");
        assert_eq!(StateSlot::new(1).to_string(), "$state1");
    }

    #[test]
    fn a_dialect_knows_its_level() {
        assert_eq!(
            Dialect::High(DomainDialect::Vision).level(),
            DialectLevel::High
        );
        assert_eq!(
            Dialect::Target(TargetDialect::NpuGraph).level(),
            DialectLevel::Target
        );
    }
}
