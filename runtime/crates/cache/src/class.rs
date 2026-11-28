// =============================================================================
// File: class.rs
// Description: The seven cache classes and the dependency each one's key is allowed to name.
// Example: CacheClass::StateKv.dependencies()
// =============================================================================

//! Chapter 18 is explicit that there is no single fingerprint for the cache runtime, and the reason
//! is not tidiness. One fingerprint over everything means a sampling change throws away a computed
//! key/value cache, and a weights change that happens to leave the fingerprint alone produces a hit
//! that is wrong. Both failures come from the same move: putting a dependency in a key that does
//! not depend on it.
//!
//! So each class declares its own dependencies, once, in [`CacheClass::dependencies`], and a key
//! that is missing one or carries an extra one is refused rather than hashed. That turns three
//! statements chapter 18 makes into properties of the type rather than behaviour of a function:
//!
//! - a sampling change does not invalidate a computed key/value cache, because
//!   [`KeyDependency::SamplingParameters`] is in no class's list and cannot enter a key at all;
//! - a chat template change invalidates the token prefix cache and not the compiled kernels,
//!   because [`KeyDependency::ChatTemplate`] is in exactly one list;
//! - a driver update invalidates the final modules and not the state, because
//!   [`KeyDependency::DriverVersion`] is in the module and autotune lists and in neither state one.

use std::fmt;

/// Generates a closed set of names together with its wire code, its text and the full list.
///
/// One declaration produces all four, so a variant cannot be added to the enum and forgotten in the
/// table — which is the failure this crate is otherwise full of guards against.
macro_rules! named_set {
    (
        $(#[$meta:meta])*
        $name:ident { $( $variant:ident => $text:literal ),+ $(,)? }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[non_exhaustive]
        pub enum $name {
            $( $variant, )+
        }

        impl $name {
            /// Every variant, in declaration order. The order is the wire code.
            pub const ALL: &'static [Self] = &[ $( Self::$variant, )+ ];

            /// The text a refusal prints.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                match self {
                    $( Self::$variant => $text, )+
                }
            }

            /// The wire code: the index in [`Self::ALL`].
            #[must_use]
            pub const fn code(self) -> u32 {
                let mut index = 0u32;
                $(
                    if matches!(self, Self::$variant) {
                        return index;
                    }
                    index += 1;
                )+
                index
            }

            /// The variant a wire code names, or nothing.
            ///
            /// Nothing is the answer for an unknown code. It is never a default: an entry written
            /// by a build that knew a class this one does not is not an entry to guess about.
            #[must_use]
            pub fn from_code(code: u32) -> Option<Self> {
                Self::ALL.get(code as usize).copied()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(self.as_str())
            }
        }
    };
}

named_set! {
    /// The seven spaces a cached thing can live in.
    ///
    /// They are separate spaces rather than tags on one space: an entry of one class is never
    /// compared against, evicted for, or confused with an entry of another, and their keys are
    /// hashed in different domains so two digests cannot collide across classes even by accident.
    CacheClass {
        Preprocessing => "preprocessing",
        TokenPrefix => "token prefix",
        StateKv => "state/kv",
        CompiledGraph => "compiled graph",
        KernelModule => "kernel module",
        Autotune => "autotune",
        Grammar => "grammar",
    }
}

named_set! {
    /// Everything a cache key can be made to depend on.
    ///
    /// The list is deliberately wider than any one class needs. A dependency that exists here and
    /// appears in no class's list — [`Self::SamplingParameters`] — is a statement: it is not a
    /// cache key input anywhere, and the type refuses to let it become one.
    KeyDependency {
        Weights => "the weights",
        Architecture => "the architecture",
        Tokenizer => "the tokenizer",
        ChatTemplate => "the chat template",
        PreprocessorConfig => "the preprocessor configuration",
        AdapterSet => "the adapter set",
        PositionEncoding => "the position encoding",
        EncodingPolicyRoot => "the encoding policy, profile and instance-map root",
        NumericalLineageRoot => "the numerical lineage root",
        ErrorContract => "the error contract",
        StateSchemaVersion => "the state schema version",
        ContextWindowPolicy => "the context window policy",
        GraphShape => "the graph shape",
        CompilerVersion => "the compiler version",
        TargetFingerprint => "the target fingerprint",
        DriverVersion => "the driver version",
        FirmwareVersion => "the firmware version",
        KernelSource => "the kernel source",
        AutotuneWorkload => "the autotune workload",
        GrammarDefinition => "the normalised grammar definition",
        RuntimeSchemaVersion => "the runtime schema version",
        SamplingParameters => "the sampling parameters",
        PromptContent => "the prompt content",
        InputHash => "the input hash",
        CompileOptions => "the compile options",
        CodegenArtifact => "the codegen artifact descriptor",
        ShapeClass => "the shape class",
        DataLayout => "the dtype, quantisation and layout",
        ExecutionMode => "the execution mode",
    }
}

impl CacheClass {
    /// Exactly what this class's key is built from.
    ///
    /// The match is exhaustive and there is no wildcard arm, so a new class does not silently
    /// inherit somebody else's dependency list.
    #[must_use]
    pub const fn dependencies(self) -> &'static [KeyDependency] {
        use KeyDependency as D;
        match self {
            // What the text of a prompt becomes before it is a token: the configuration that does
            // it, and the runtime schema, because the block format of what is stored is not stable
            // across versions of this system.
            Self::Preprocessing => &[D::PreprocessorConfig, D::InputHash, D::RuntimeSchemaVersion],
            // Chapter 18's cell is tokenizer, chat template and the content of the prompt. The
            // content is in the key rather than only on the lookup path, because the namespace
            // indexes by the key digest alone: without it two different prompts under one tokenizer
            // and one template are one slot, and the second lookup answers with the first prompt's
            // entry. The preprocessor configuration is here for the same reason the tokenizer is —
            // it is part of how those tokens were produced.
            Self::TokenPrefix => &[
                D::Tokenizer,
                D::ChatTemplate,
                D::PromptContent,
                D::PreprocessorConfig,
            ],
            // Chapter 18's list, in its order. No compiler version and no driver version: a state
            // computed by one build of the kernels is the same state, and a driver update that
            // invalidated every request's cache would be a denial of service with a changelog.
            Self::StateKv => &[
                D::Weights,
                D::Architecture,
                D::Tokenizer,
                D::AdapterSet,
                D::PositionEncoding,
                D::EncodingPolicyRoot,
                D::NumericalLineageRoot,
                D::ErrorContract,
                D::StateSchemaVersion,
                D::ContextWindowPolicy,
            ],
            // Chapter 18: the region's IR, the target, the emitter and backend version, and the
            // compile options. Two graphs lowered from one IR under different options are two
            // graphs, so the options are in the key and not beside it.
            Self::CompiledGraph => &[
                D::Architecture,
                D::GraphShape,
                D::CompilerVersion,
                D::TargetFingerprint,
                D::CompileOptions,
            ],
            // The final module is the one thing a driver or firmware update genuinely invalidates:
            // it is code for a machine those two describe. Chapter 18 keys this class on the
            // `CodegenArtifactDescriptor` of chapter 13, and [`KeyDependency::CodegenArtifact`] is
            // that descriptor's canonical hash — which is what carries the module format, the
            // kernel ABI, the instruction set version, the required capabilities and the compile
            // options into the key. Without it two modules built from one source under different
            // options are one key.
            Self::KernelModule => &[
                D::KernelSource,
                D::CodegenArtifact,
                D::CompilerVersion,
                D::TargetFingerprint,
                D::DriverVersion,
                D::FirmwareVersion,
            ],
            // A measurement is a measurement of a machine, so the driver enters. The compiler does
            // not: what was measured is the module, and the module's own key carries it. Chapter 18
            // also names what the measurement was taken *for*: the shape class, the
            // dtype/quantisation/layout and the execution mode. A result measured for one shape
            // class answers for no other, so all three are in the key.
            Self::Autotune => &[
                D::KernelSource,
                D::TargetFingerprint,
                D::DriverVersion,
                D::ShapeClass,
                D::DataLayout,
                D::ExecutionMode,
                D::AutotuneWorkload,
            ],
            Self::Grammar => &[D::GrammarDefinition, D::RuntimeSchemaVersion],
        }
    }

    /// Whether this class's key may name `dependency`.
    #[must_use]
    pub fn admits(self, dependency: KeyDependency) -> bool {
        self.dependencies().contains(&dependency)
    }

    /// The hash domain this class's keys live in.
    ///
    /// One per class, so two keys of different classes cannot compare equal even if every
    /// dependency digest they carry happens to match.
    #[must_use]
    pub const fn domain(self) -> &'static str {
        match self {
            Self::Preprocessing => "cache-key-preprocessing",
            Self::TokenPrefix => "cache-key-token-prefix",
            Self::StateKv => "cache-key-state-kv",
            Self::CompiledGraph => "cache-key-compiled-graph",
            Self::KernelModule => "cache-key-kernel-module",
            Self::Autotune => "cache-key-autotune",
            Self::Grammar => "cache-key-grammar",
        }
    }
}
