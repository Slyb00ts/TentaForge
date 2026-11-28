// =============================================================================
// File: workload.rs
// Description: The single definition of the deterministic workload the allocation traces and the
//              block-allocator unit test both run: seed, block geometry, cycle count, the declared
//              internal-padding ceiling, and the generator itself.
// Example: let mut random = TraceGenerator::seeded(); let length = 1 + random.next_u64() % 8;
// =============================================================================

//! The numbers in `evidence/TF-P02-006/allocation-traces.md` are only evidence for the unit test if
//! the unit test runs the same workload. They used to be two copies — a seed, a block size, a block
//! count, a cycle count, a ceiling and an xorshift body written out once in `allocator.rs`'s test
//! module and once in `examples/allocation-trace.rs` — and either copy could be edited without the
//! other, at which point the measured figure in the evidence would stop describing what the test
//! asserts while both kept compiling. This module is the one place they come from.
//!
//! Nothing here allocates. It is a workload description, and it is public because the example that
//! produces the evidence is a separate crate target and can only reach the library's public API.

/// The seed of the trace generator. Written into the trace header, so a reader can reproduce it.
pub const TRACE_SEED: u64 = 0x2026_0820_0000_0006;

/// The block size of the `state` block pool under the trace workload.
pub const TRACE_BLOCK_BYTES: u64 = 4096;

/// How many blocks the traced pool holds.
pub const TRACE_TOTAL_BLOCKS: u32 = 256;

/// How many allocate/release cycles the traced workload runs.
pub const TRACE_CYCLES: u32 = 1000;

/// The internal-padding ceiling declared for the `state` class under *this* block size and *this*
/// length distribution.
///
/// It is 250 because the trace measured 235. It is not a property of the allocator, and
/// `internal_padding_is_a_property_of_the_workload` is the test that says so by breaking it with a
/// different length distribution.
pub const STATE_CEILING_PER_MILLE: u32 = 250;

/// The worst internal padding the traced workload reaches, in per mille.
///
/// This is the measured figure [`STATE_CEILING_PER_MILLE`] was set from. It is here rather than
/// written out in the test and again in the trace because it is the one number that binds the two
/// runs: the unit test asserts it, and `examples/allocation-trace.rs` refuses to emit a trace that
/// does not reproduce it, so a drift in either loop is a failure rather than a quiet disagreement
/// between the evidence and the assertion.
pub const TRACE_WORST_INTERNAL_PER_MILLE: u32 = 235;

/// The deterministic generator behind the trace, so the workload is reproducible and its digest can
/// go into the evidence. No external crate, and no clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TraceGenerator(u64);

impl TraceGenerator {
    /// The generator at [`TRACE_SEED`], which is the only seed the evidence describes.
    #[must_use]
    pub const fn seeded() -> Self {
        Self(TRACE_SEED)
    }

    /// The next value of the xorshift64 sequence.
    pub const fn next_u64(&mut self) -> u64 {
        let mut value = self.0;
        value ^= value << 13;
        value ^= value >> 7;
        value ^= value << 17;
        self.0 = value;
        value
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_generator_is_the_declared_sequence() {
        // A trace is reproducible only if the generator is pinned. If somebody changes the shift
        // sequence or the seed, the evidence stops describing the run and this fails first.
        let mut random = TraceGenerator::seeded();
        let drawn: Vec<u64> = (0..4).map(|_| random.next_u64()).collect();
        assert_eq!(
            drawn,
            vec![
                0x7880_cc31_c30c_c186,
                0x92b5_0eac_0880_7985,
                0xae40_b1dc_0fd3_b836,
                0x3587_ae0f_91a8_d2c6,
            ],
            "the xorshift sequence behind every trace number moved"
        );
    }
}
