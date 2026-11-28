// =============================================================================
// File: pass_cost.rs
// Description: What a pass costs on a card, by its rows and the context they attend (ADR-0069 step 6, the stated pass
//              cost, slice S6-1d; first written for the adaptive verify width, TF-P02-104, owner decision of
//              2026-11-12, "adaptive"): the one definition every backend states its card's row in and the host's
//              planner reads.
// Example: let cost = PassCost { base_per_k: 0.0011, row: 0.0, row_per_k: 0.0002 };
// =============================================================================

//! Backend-free, as [`crate::dspine_walk`] is: the AMD, NVIDIA and Apple GPU backends state their cards' rows in these
//! types without depending on the serving crate or the planner, and `tenta-schedule`'s planner prices a prompt's
//! remainder against the hold ([`PassCostRow`]) and a drafting request's verified prefix (`adaptive_verify_rows`, over a
//! [`PassCost`]) with them.
//!
//! **One name for one thing.** The verify round's cost (`VerifyWidthCost` until S6-1d) and every other pass's cost are
//! the same three figures in the same units, so they are one type, [`PassCost`]: a verify round's cost is the
//! [`PassCostRow::verify`] of a card's row, the one figure a drafting request's adaptive width reads (the DSpine fits of
//! AMD's pair and the Apple GPU are that part of their rows; the planner's `BackendRules::drafter_verify_cost`, its twin, is gone).

use std::time::Duration;

/// **What a pass costs on a card, by its rows and the context they attend**, in units of the call's fixed part (a pass
/// of no rows at no context: weights, the host's submission, an attached drafter's): a pass of `w` rows at `k` thousand
/// positions costs `1 + base_per_k · k + w · (row + row_per_k · k)` of it. A per-card Rust table the backend states; no
/// measured price enters it, so what it prices is a function of the rows and their contexts alone.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassCost {
    /// The fixed part's growth a thousand positions (the decode attention of a verify round's anchor row).
    pub base_per_k: f64,
    /// A row's cost at no context.
    pub row: f64,
    /// A row's growth a thousand positions (its attention over the request's cache).
    pub row_per_k: f64,
}

impl PassCost {
    /// **What one row adds at `context` positions**, in units of the call's fixed part: `row + row_per_k · k`.
    #[must_use]
    pub fn row_units(&self, context: u64) -> f64 {
        self.row + self.row_per_k * thousands(context)
    }

    /// **What the fixed part grows to at `context` positions**, in its own units: `1 + base_per_k · k`.
    #[must_use]
    pub fn base_units(&self, context: u64) -> f64 {
        1.0 + self.base_per_k * thousands(context)
    }

    /// **A pass of `rows` rows, each at `context` positions**, in units of the call's fixed part:
    /// `1 + base_per_k · k + rows · (row + row_per_k · k)`.
    #[must_use]
    pub fn units(&self, rows: usize, context: u64) -> f64 {
        self.base_units(context) + rows as f64 * self.row_units(context)
    }
}

/// `context` positions in thousands, as every figure of a [`PassCost`] reads them.
fn thousands(context: u64) -> f64 {
    context as f64 / 1000.0
}

/// **A card's stated cost of each kind of pass** (ADR-0069 step 6, the design note's §2 `cost(word) = base + Σ (row +
/// row_per_k · k) + call`, slice S6-1d): a prompt pass (a batched prefill call's rows), a step (a batched decode step's
/// rows, one a seat) and a verify round (its runs' rows), each a [`PassCost`] in units of [`Self::call`], the call's
/// fixed part in milliseconds.
///
/// **Each part is stated or absent, and an absent part claims nothing** (the coordinator's ruling after S6-1d: one
/// source, no twins): a backend states the parts it fitted on its card and leaves the rest `None`, never a guess. The
/// planner prices a prompt by [`Self::prompt`] only where it and [`Self::call`] are both stated
/// ([`Self::prices_prompts`]), else by what ran (`ObservedCost`); a drafting request's verify width reads
/// [`Self::verify`] alone, in units of the round's own fixed part, so it needs no [`Self::call`] (AMD's pair and the
/// Apple GPU state a verify part and nothing else today).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PassCostRow {
    pub prompt: Option<PassCost>,
    pub step: Option<PassCost>,
    pub verify: Option<PassCost>,
    /// The call's fixed part, in milliseconds: what one unit of a [`PassCost`] is; read only beside a stated
    /// [`Self::prompt`] or [`Self::step`].
    pub call: Option<f64>,
}

impl PassCostRow {
    /// **A row that states nothing**: every part absent.
    pub const NOTHING: Self = Self {
        prompt: None,
        step: None,
        verify: None,
        call: None,
    };

    /// **Whether the row states any part** (a row stating nothing is not handed on: the backend answers `None`).
    #[must_use]
    pub const fn states_anything(&self) -> bool {
        self.prompt.is_some() || self.step.is_some() || self.verify.is_some() || self.call.is_some()
    }

    /// **Whether the row prices a prompt pass**: its [`Self::prompt`] part and its [`Self::call`] are both stated.
    #[must_use]
    pub const fn prices_prompts(&self) -> bool {
        self.prompt.is_some() && self.call.is_some()
    }

    /// **`units` of the call's fixed part as time**, or `None` where the row states no [`Self::call`] or the units are
    /// not a finite, non-negative time (a row whose figures are not numbers states nothing).
    #[must_use]
    pub fn time(&self, units: f64) -> Option<Duration> {
        let milliseconds = self.call? * units;
        (milliseconds.is_finite() && milliseconds >= 0.0)
            .then(|| Duration::try_from_secs_f64(milliseconds / 1000.0).ok())
            .flatten()
    }

    /// **One prompt pass of the chunks `chunks`** (each its rows and the position one past its last row, the context
    /// its last row attends): one fixed part, grown by the widest context, and every chunk's rows at its own context:
    /// `call · (1 + base_per_k · k_max + Σ rows_i · (row + row_per_k · k_i))`. `None` for no chunks, or where the row
    /// does not price prompts ([`Self::prices_prompts`]).
    #[must_use]
    pub fn prompt_call(&self, chunks: impl IntoIterator<Item = (usize, u64)>) -> Option<Duration> {
        let prompt = self.prompt?;
        self.call?;
        let mut widest = None;
        let mut rows = 0.0;
        for (width, end) in chunks {
            widest = Some(widest.map_or(end, |seen: u64| seen.max(end)));
            rows += width as f64 * prompt.row_units(end);
        }
        widest.and_then(|widest| self.time(prompt.base_units(widest) + rows))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The arithmetic, by hand**: a pass of `w` rows at `k` thousand positions is `1 + base_per_k k + w (row +
    /// row_per_k k)` of the fixed part, and a row's time is that times the fixed part's milliseconds.
    #[test]
    fn a_pass_costs_its_fixed_part_and_its_rows() {
        let cost = PassCost {
            base_per_k: 0.0011,
            row: 0.0,
            row_per_k: 0.0002,
        };
        assert_eq!(cost.units(0, 0), 1.0);
        // 16 rows at 128,000 positions: 1 + 0.1408 + 16 * 0.0256
        let units = cost.units(16, 128_000);
        assert!((units - (1.0 + 0.1408 + 0.4096)).abs() < 1e-12, "{units}");
        let row = PassCostRow {
            prompt: Some(PassCost {
                base_per_k: 0.0,
                row: 0.5,
                row_per_k: 0.01,
            }),
            step: Some(cost),
            verify: Some(cost),
            call: Some(20.0),
        };
        assert_eq!(row.time(1.0), Some(Duration::from_millis(20)));
        assert_eq!(row.time(f64::NAN), None);
        assert_eq!(row.time(-1.0), None);
        // one call of 256 rows at 1,000 positions and 128 rows at 3,000: 20 ms · (1 + 256 · 0.51 + 128 · 0.53)
        let call = row
            .prompt_call([(256, 1_000), (128, 3_000)])
            .expect("priced");
        let expected = 20.0 * (1.0 + 256.0 * 0.51 + 128.0 * 0.53);
        assert!(
            (call.as_secs_f64() * 1000.0 - expected).abs() < 1e-6,
            "{call:?} against {expected} ms"
        );
        assert_eq!(row.prompt_call(std::iter::empty()), None);
        // the fixed part grows by the widest context, not by each chunk's
        let grown = PassCostRow {
            prompt: Some(PassCost {
                base_per_k: 0.5,
                row: 0.0,
                row_per_k: 0.0,
            }),
            ..row
        };
        assert_eq!(
            grown.prompt_call([(1, 2_000), (1, 4_000)]),
            Some(Duration::from_millis(60))
        );
    }

    /// **An absent part claims nothing**: a row stating only a verify part prices no prompt and no time (no `call`), a
    /// row with a prompt part and no `call` prices no prompt, and [`PassCostRow::NOTHING`] states nothing.
    #[test]
    fn an_absent_part_claims_nothing() {
        let cost = PassCost {
            base_per_k: 0.0011,
            row: 0.0,
            row_per_k: 0.0002,
        };
        let verify_only = PassCostRow {
            verify: Some(cost),
            ..PassCostRow::NOTHING
        };
        assert!(verify_only.states_anything());
        assert!(!verify_only.prices_prompts());
        assert_eq!(verify_only.prompt_call([(256, 1_000)]), None);
        assert_eq!(verify_only.time(1.0), None);
        let no_call = PassCostRow {
            prompt: Some(cost),
            ..PassCostRow::NOTHING
        };
        assert!(!no_call.prices_prompts());
        assert_eq!(no_call.prompt_call([(256, 1_000)]), None);
        assert!(!PassCostRow::NOTHING.states_anything());
    }
}
