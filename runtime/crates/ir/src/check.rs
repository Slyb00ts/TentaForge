// =============================================================================
// File: check.rs
// Description: The closed enumeration of verifier check classes derived from chapter 9.6, and the
//              rule each class cites. One list, generated once, read by the verifier and by the
//              rejection corpus alike.
// Example: for class in CheckClass::ALL { assert!(!class.rules().is_empty()); }
// =============================================================================

use std::fmt;

/// Where a check class comes from. A class that cites nothing is not a check; it is an opinion.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RuleCitation {
    /// A section of `ARCHITECTURE.md`.
    Section(&'static str),
    /// A numbered system invariant from chapter 41.
    Invariant(u16),
}

impl fmt::Display for RuleCitation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Section(section) => write!(formatter, "§{section}"),
            Self::Invariant(number) => write!(formatter, "invariant {number}"),
        }
    }
}

/// Defines the class enumeration, the array every consumer iterates and the citations, from one
/// list.
///
/// The point of the macro is that there is no way to add a class without adding it to `ALL`: the
/// two are the same list. The card's `## Contracts and invariants` calls two independently
/// maintained lists a repeatedly demonstrated way to open a silent gap, and this is the mechanism
/// that closes it rather than the sentence that promises to.
macro_rules! check_classes {
    ($( $(#[$meta:meta])* $variant:ident => [$($rule:expr),+ $(,)?] ),+ $(,)?) => {
        /// The classes of check a dialect verifier runs.
        ///
        /// The first eight are the eight bullets of chapter 9.6, in the order they appear there.
        /// The last four are checks 9.6 requires in prose rather than in its bullet list, and each
        /// carries the citation that puts it here.
        ///
        /// `#[non_exhaustive]`, with no `Default`: a class nobody has named must not decode as one
        /// somebody already handles, and "which check failed" has no sensible default.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[non_exhaustive]
        pub enum CheckClass {
            $( $(#[$meta])* $variant ),+
        }

        impl CheckClass {
            /// Every class, in verification order. Generated from the same list as the enum.
            pub const ALL: &'static [Self] = &[ $( Self::$variant ),+ ];

            /// The rules this class enforces.
            #[must_use]
            pub const fn rules(self) -> &'static [RuleCitation] {
                match self {
                    $( Self::$variant => &[ $($rule),+ ] ),+
                }
            }

            /// The stable textual name, for evidence tables and refusal messages.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($variant) ),+
                }
            }
        }
    };
}

check_classes! {
    /// Node count, operand arity, region depth and value count against declared limits. A graph
    /// arriving from outside the process is untrusted data, so its size is checked before anything
    /// walks it.
    GraphBounds => [RuleCitation::Invariant(16)],
    /// Value dominance and SSA correctness: one definition per value, no cycle, no use before
    /// definition, no use of a value defined in a region that does not dominate the use.
    ValueDominanceAndSsa => [RuleCitation::Section("9.6")],
    /// Element types, ranks, axis extents, dynamic and ragged shapes, and layouts against the
    /// signature the operation's registered semantics declares.
    TypesShapesLayouts => [RuleCitation::Section("9.6")],
    /// Declared effects against what the operation's semantics say it does, and two unordered
    /// writes to one resource.
    EffectsAndAliasing => [RuleCitation::Section("9.5"), RuleCitation::Section("9.6")],
    /// Sharding legality and collective participant agreement.
    ShardingAndCollectives => [RuleCitation::Section("9.6")],
    /// Capabilities an operation requires against the profile of the target it is being verified
    /// for.
    RequiredCapabilities => [RuleCitation::Section("9.6"), RuleCitation::Invariant(9)],
    /// State representation: the phase and encoding a kernel demands against the phase and
    /// encoding the state actually has, and every change of encoding as an explicit edge.
    StateRepresentation => [RuleCitation::Section("9.6"), RuleCitation::Invariant(57)],
    /// The numeric contract: a lossy edge without a pinned error contract and lineage.
    NumericContract => [
        RuleCitation::Section("9.6"),
        RuleCitation::Invariant(6),
        RuleCitation::Invariant(58),
    ],
    /// Asynchronous dependency completeness: the token that closes happens-before, and a
    /// completion nothing in the region's outputs can reach.
    AsyncDependencyCompleteness => [RuleCitation::Section("9.6")],
    /// `Custom` as a registered, versioned semantics with a verifier, a reference, effects, a
    /// serialization and a lowering — and nothing else.
    RegisteredSemantics => [RuleCitation::Invariant(76), RuleCitation::Section("9.1")],
    /// What may appear in this dialect at all: an operation of another level, a high-level
    /// operation with no way to reach the target, and the typed model semantics of chapter 9.1.
    DialectLegality => [RuleCitation::Section("9.1"), RuleCitation::Section("9.6")],
    /// A pass preserves the semantics it declared. Checked on the result of a lowering against its
    /// source, in addition to the full verification of the resulting dialect.
    SemanticPreservation => [RuleCitation::Section("9.6"), RuleCitation::Invariant(16)],
}

impl fmt::Display for CheckClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_class_list_has_no_duplicates() {
        let mut seen: Vec<CheckClass> = CheckClass::ALL.to_vec();
        seen.sort_unstable();
        seen.dedup();
        assert_eq!(seen.len(), CheckClass::ALL.len());
    }

    /// The enumeration and `ALL` are the same list, so this matches exhaustively rather than
    /// counting: adding a variant outside the macro is the thing that cannot happen, and adding
    /// one inside it extends `ALL` in the same expansion. The match has no wildcard arm on
    /// purpose — a thirteenth class stops this test compiling, which is a louder failure than a
    /// count that quietly moves.
    #[test]
    fn all_holds_every_variant() {
        for class in CheckClass::ALL {
            let named = match class {
                CheckClass::GraphBounds => "GraphBounds",
                CheckClass::ValueDominanceAndSsa => "ValueDominanceAndSsa",
                CheckClass::TypesShapesLayouts => "TypesShapesLayouts",
                CheckClass::EffectsAndAliasing => "EffectsAndAliasing",
                CheckClass::ShardingAndCollectives => "ShardingAndCollectives",
                CheckClass::RequiredCapabilities => "RequiredCapabilities",
                CheckClass::StateRepresentation => "StateRepresentation",
                CheckClass::NumericContract => "NumericContract",
                CheckClass::AsyncDependencyCompleteness => "AsyncDependencyCompleteness",
                CheckClass::RegisteredSemantics => "RegisteredSemantics",
                CheckClass::DialectLegality => "DialectLegality",
                CheckClass::SemanticPreservation => "SemanticPreservation",
            };
            assert_eq!(named, class.as_str());
        }
    }
}
