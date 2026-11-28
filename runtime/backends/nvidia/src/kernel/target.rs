// =============================================================================
// File: target.rs
// Description: The architecture profiles a PTX kernel is written for (ADR-0059, decision 5).
// Example: Target::Sm121a.name() == "sm_121a"
// =============================================================================

/// One NVIDIA architecture profile. A kernel names the profile it exists for; a card without it
/// refuses the kernel at load, it never falls back to another form.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Target {
    /// Ampere (RTX 3090): `mma.sync` f16/bf16/tf32/int8, no FP8, no FP4.
    Sm86,
    /// Ada (RTX 4090): the Ampere profile's PTX (`.target sm_86`), a target of its own so that a rule keyed by architecture
    /// (the attention's split table) can differ from the 3090's without moving a kernel's text.
    Sm89,
    /// Blackwell GB10 (DGX Spark). The `a` suffix is required by the block-scaled FP4 `mma` forms.
    Sm121a,
}

impl Target {
    /// The PTX `.target` operand.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sm86 | Self::Sm89 => "sm_86",
            Self::Sm121a => "sm_121a",
        }
    }

    /// The PTX `.version` the profile's instruction forms need.
    #[must_use]
    pub const fn ptx_version(self) -> (u32, u32) {
        match self {
            Self::Sm86 | Self::Sm89 => (8, 0),
            Self::Sm121a => (8, 8),
        }
    }

    /// The profile of a card of this compute capability, or none where the backend has no kernels.
    #[must_use]
    pub const fn of_capability(capability: (u32, u32)) -> Option<Self> {
        match capability {
            (8, 6) => Some(Self::Sm86),
            (8, 9) => Some(Self::Sm89),
            (12, 1) => Some(Self::Sm121a),
            _ => None,
        }
    }

    /// Whether the card's memory is the host's own (the GB10's one LPDDR pool); every other profile is a discrete card.
    #[must_use]
    pub const fn shares_host_memory(self) -> bool {
        matches!(self, Self::Sm121a)
    }

    /// `mma.sync` with `e4m3`/`e5m2` operands.
    #[must_use]
    pub const fn supports_fp8_mma(self) -> bool {
        matches!(self, Self::Sm89 | Self::Sm121a)
    }

    /// `mma.sync ... kind::mxf4nvf4.block_scale` (MXFP4 and NVFP4).
    #[must_use]
    pub const fn supports_block_scaled_fp4_mma(self) -> bool {
        matches!(self, Self::Sm121a)
    }
}
