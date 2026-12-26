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
    /// Every profile, in the order of the enum.
    pub const ALL: [Self; 3] = [Self::Sm86, Self::Sm89, Self::Sm121a];

    /// **The profile's key in a table keyed by target** (the host's per-target tables, spelt as the golden files name an
    /// architecture): one key a profile, sm_89 apart from sm_86 although their PTX is one ([`Self::name`] is not a key).
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Sm86 => "sm86",
            Self::Sm89 => "sm89",
            Self::Sm121a => "sm121a",
        }
    }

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

    /// The most shared memory a block may take, as a kernel's static array and as its launch's dynamic one. The driver of
    /// an sm_86 card refuses a module past the first. The GB10's loads one of 64,512 bytes, though the card names the same
    /// 48 KB, and none of our programs asks it for more.
    #[must_use]
    pub const fn most_shared(self) -> [u32; 2] {
        const DYNAMIC: u32 = 99 << 10;
        match self {
            Self::Sm86 | Self::Sm89 => [48 << 10, DYNAMIC],
            Self::Sm121a => [64_512, DYNAMIC],
        }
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

#[cfg(test)]
mod tests {
    use super::Target;

    /// **A profile's key is its own and every profile is listed**: the three keys differ, and every capability the backend has
    /// kernels for names a profile [`Target::ALL`] lists, keyed as the golden files name it.
    ///
    /// **Mutation.** Key sm_89 by its PTX name `sm_86`, or leave a profile out of `ALL`: an assertion fails.
    #[test]
    fn a_profiles_key_is_its_own_and_every_profile_is_listed() {
        for (capability, key) in [((8, 6), "sm86"), ((8, 9), "sm89"), ((12, 1), "sm121a")] {
            let target = Target::of_capability(capability).expect("a profile");
            assert_eq!(target.key(), key);
            assert!(Target::ALL.contains(&target), "{key} is listed");
        }
        assert_eq!(Target::ALL.len(), 3);
    }
}
