// =============================================================================
// File: halved_pass.rs
// Description: A tensor-group rank's wide prompt pass in two halves of rows: each half's row products on the pass's
//              stream and each half's exchange on a side stream, so that one half's exchange runs beside the other
//              half's products; the mixer's core stays one launch over every row. The rule of which groups take it.
// Example: if let Some(halved) = halved.as_ref() { halved.hand_to_side(stream, 0)?; /* exchange */ halved.side_done(0)?; }
// =============================================================================

//! **Why the bits are the wide pass's.** A row product's bits are a function of its row alone (the choices a pass's row
//! count makes among the product kernels are held to one bit pattern by the products' permanent tests), and the
//! reduce-scatter by rows adds every element by the rank tree whoever owns its row. The halves change which rank owns a
//! row and which launch computes it, never an operation on it. The attention, the delta rule, the convolution and the
//! cache writes run once over all the rows, as in the wide pass.
//!
//! **The order of a layer** (`in` the mixer's input products, `out` its output product, `ffn` the feed-forward's three,
//! `X` a half's exchange: the reduce-scatter, the owner's residual add, norm and quantiser, and the gather):
//! `in(H1)` beside the layer before's `ffnX(H2)`, `in(H2)`, the core, `out(H1)`, `mixX(H1)` beside `out(H2)`, `mixX(H2)`
//! beside `ffn(H1)`, `ffnX(H1)` beside `ffn(H2)`, `ffnX(H2)` beside the next layer's `in(H1)`.
//!
//! **What each stream may touch while the other runs.** The side writes only its half's rows of the residual (`x`),
//! of the gathered codes (`qd`/`qs`) and of the reduced partials (`proj`, `tmp`). The pass's stream reads a half's codes
//! only after it waited for that half's exchange, and writes its own quantisers' codes and block scales into `q8c` and
//! `q8s` (no `Q8` product runs on this road, and the products read the decoded BF16 operands, so the codes are dead
//! there), never into `qd`/`qs`. Those two are sized by the rank's widest contraction ([`half_codes_fit`]).

use std::sync::Arc;

use super::{R, fail};
use crate::driver::{Card, Event, Stream, StreamKind};
use crate::kernel::Target;

/// The rows of a pass that runs in halves: the widest prompt pass, cut at 512 rows, a multiple of the 256-row prompt
/// grid. Every narrower pass keeps the wide road.
pub(crate) const HALVED_PASS_ROWS: u32 = 1024;

/// **The priority of a halved pass's side stream**, the stream its exchanges run on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SidePriority {
    /// The card's default priority: a half's exchange starts as blocks of the other half's products retire.
    Ordinary,
    /// The card's greatest priority (`cuStreamCreateWithPriority`, as the Gemma 4 pair's `ExchangeOverlap`): a half's
    /// exchange starts beside the other half's products rather than after their last block.
    Urgent,
}

/// **Whether a tensor group of `ranks` on `target` runs its passes of [`HALVED_PASS_ROWS`] in two halves, and the
/// priority of their side stream.**
///
/// - sm_86, four ranks: on, ordinary. The probe (`evidence/TF-P02-104/nvidia-tp4-overlap-probe-20261128.md`, diagnostic)
///   reads the exchange as 35 % of a wide pass, slowed by about as much beside a product (x1.3 to x1.4) as the product is
///   beside it. The urgent side is not measured there.
/// - sm_86, two ranks: on, urgent. The probe read the exchange as 18 % of a wide pass, slowed 2.7 times beside a product,
///   and projected -6 to +1 %; served over HTTP on the 27B MXFP4 pair, four alternated rounds, the halves and the urgent
///   side together brought the first token 1.7 % (2K), 1.9 % (8K) and 1.4 % (32K) sooner, every text byte-identical
///   (the two were not measured apart)
///   (`evidence/TF-P02-104/nvidia-27b-pair-halves-sm86-20261215.md`).
/// - sm_86, three ranks, and every other architecture: off until measured.
#[must_use]
pub(crate) const fn halved_pass_rule(target: Target, ranks: usize) -> Option<SidePriority> {
    match (target, ranks) {
        (Target::Sm86, 2) => Some(SidePriority::Urgent),
        (Target::Sm86, 4) => Some(SidePriority::Ordinary),
        _ => None,
    }
}

/// **The bytes a half's MXFP4 codes and block scales take**: `rows` rows of `k` elements, a byte two codes and a byte a
/// 32-element block.
#[must_use]
pub(crate) const fn half_code_bytes(k: u32, rows: u32) -> (usize, usize) {
    let elements = k as usize * rows as usize;
    (elements / 2, elements / 32)
}

/// **Whether a half's codes of a `k`-wide contraction fit the areas they are written to**, `(codes, scales)` bytes:
/// `q8c` and `q8s`, sized by the rank's widest contraction (`widest_k`) at the pass's rows and priced at the load. A pass
/// takes the halves only where every layer's quantised contraction fits, so a rank whose mixer is wider than its share
/// of the feed-forward never writes past them.
#[must_use]
pub(crate) const fn half_codes_fit(k: u32, rows: u32, (codes, scales): (usize, usize)) -> bool {
    let (code_bytes, scale_bytes) = half_code_bytes(k, rows);
    code_bytes <= codes && scale_bytes <= scales
}

/// A rank's side stream and the events that hand a half between it and the pass's stream.
pub(super) struct HalvedPass {
    side: Stream,
    /// Recorded on the pass's stream behind a half's products; the side waits for it.
    products: [Event; 2],
    /// Recorded on the side behind a half's exchange; the pass's stream waits for it.
    exchanged: [Event; 2],
    /// The passes that ran in halves.
    pub(super) passes: u64,
}

impl HalvedPass {
    pub(super) fn new(card: &Arc<Card>, priority: SidePriority) -> R<Self> {
        let event = || card.create_sync_event().map_err(fail);
        let kind = match priority {
            SidePriority::Ordinary => StreamKind::blocking(),
            SidePriority::Urgent => StreamKind::blocking().urgent(),
        };
        Ok(Self {
            side: card.create_stream(kind).map_err(fail)?,
            products: [event()?, event()?],
            exchanged: [event()?, event()?],
            passes: 0,
        })
    }

    /// The stream the halves' exchanges run on.
    pub(super) const fn side(&self) -> &Stream {
        &self.side
    }

    /// Makes the side wait for everything queued on `main` so far: half `half`'s products.
    pub(super) fn hand_to_side(&self, main: &Stream, half: usize) -> R<()> {
        self.products[half].record(Some(main)).map_err(fail)?;
        self.side.wait_event(&self.products[half]).map_err(fail)
    }

    /// Marks the end of half `half`'s exchange, queued on the side just before.
    pub(super) fn side_done(&self, half: usize) -> R<()> {
        self.exchanged[half].record(Some(&self.side)).map_err(fail)
    }

    /// Makes `main` wait for half `half`'s exchange last marked by [`Self::side_done`].
    pub(super) fn wait_side(&self, main: &Stream, half: usize) -> R<()> {
        main.wait_event(&self.exchanged[half]).map_err(fail)
    }
}

#[cfg(test)]
mod tests {
    use super::{SidePriority, Target, halved_pass_rule};

    #[test]
    fn two_and_four_ranks_on_sm86_take_the_halves() {
        assert_eq!(
            halved_pass_rule(Target::Sm86, 2),
            Some(SidePriority::Urgent)
        );
        assert_eq!(
            halved_pass_rule(Target::Sm86, 4),
            Some(SidePriority::Ordinary)
        );
        for ranks in [1, 3, 5, 8] {
            assert_eq!(halved_pass_rule(Target::Sm86, ranks), None, "{ranks} ranks");
        }
        for target in [Target::Sm89, Target::Sm121a] {
            for ranks in [2, 4] {
                assert_eq!(halved_pass_rule(target, ranks), None, "{target:?}");
            }
        }
    }
}
