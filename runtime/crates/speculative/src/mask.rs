// =============================================================================
// File: mask.rs
// Description: The single door from logits to a token. Both the path with speculation and the path
//              without it go through this function, so there is no second place a mask is applied.
// Example: let drawn = draw_at(&config, position, &mut logits, &history, &mut rng, None, &state)?;
// =============================================================================

//! The card names this as the second-biggest risk and the tree's oldest injury: *"This tree has been
//! hit five times by two places that had to agree from memory."*
//!
//! So verification does **not** have a selection of its own. [`draw_at`] is the only function in
//! this crate that turns logits into a token, and it is called by
//! [`crate::driver::NonSpeculativeDriver`] and by [`crate::verify::StandardVerifier`] alike. What
//! it does is call [`tenta_processors::SamplingPipeline::sample`], which is `TF-P02-022`'s and
//! `TF-P02-034`'s selection and not this crate's.
//!
//! ## One mask per position, not one per caller
//!
//! The constraint's [`TokenConstraint::allowed_tokens`] is called **once** here, and the mask it
//! returns is handed to the pipeline through [`CachedMask`] *and* returned to the caller. So the
//! mask the selection narrowed with and the mask verification checks the proposed token against
//! are the same value, not two values computed the same way. `mask_source_is_shared` observes this
//! by counting the calls an instrumented constraint records: one call per position, from both
//! paths, with the same digest.

use crate::config::SpeculationConfig;
use crate::error::SpeculationResult;
use tenta_processors::{LogicalRng, Logits, SamplingContext, SamplingDraw};
use tenta_request_runtime::TokenId;
use tenta_structured_output::{
    ConstraintKind, ConstraintResult, ConstraintSnapshot, GenerationState, TokenConstraint,
    TokenMask,
};

/// What one position's selection produced, together with the mask it was narrowed by.
#[derive(Clone, Debug)]
pub struct PositionDraw {
    draw: SamplingDraw,
    mask: Option<TokenMask>,
}

impl PositionDraw {
    /// The token the target would produce at this position on its own.
    #[must_use]
    pub const fn token(&self) -> TokenId {
        self.draw.token()
    }

    #[must_use]
    pub const fn draw(&self) -> &SamplingDraw {
        &self.draw
    }

    /// The constraint mask in force at this position, if the request carries a constraint.
    #[must_use]
    pub const fn mask(&self) -> Option<&TokenMask> {
        self.mask.as_ref()
    }

    /// Whether the constraint in force allows one token.
    ///
    /// With no constraint the answer is `true`: an unconstrained request allows every token in the
    /// vocabulary, and this is the only place that sentence is written.
    pub fn allows(&self, token: TokenId) -> ConstraintResult<bool> {
        match &self.mask {
            None => Ok(true),
            Some(mask) => mask.is_allowed(token),
        }
    }
}

/// Turns one position's logits into one token.
///
/// The generator is seeked into the position's slot before the selection and checked against it
/// after, so which random value this position used is decided by the position and not by the order
/// of calls that reached here.
pub fn draw_at(
    config: &SpeculationConfig,
    position: u64,
    logits: &mut Logits,
    history: &[TokenId],
    rng: &mut LogicalRng,
    constraint: Option<&mut (dyn TokenConstraint + '_)>,
    state: &GenerationState,
) -> SpeculationResult<PositionDraw> {
    let policy = config.rng();
    policy.enter(rng, position)?;

    let draw = match constraint {
        None => {
            let mut context = SamplingContext::new(history, rng, None, state);
            let draw = config.pipeline().sample(logits, &mut context)?;
            PositionDraw { draw, mask: None }
        }
        Some(inner) => {
            let mask = inner.allowed_tokens(state)?;
            let mut cached = CachedMask {
                mask: mask.clone(),
                inner,
            };
            let mut context = SamplingContext::new(history, rng, Some(&mut cached), state);
            let draw = config.pipeline().sample(logits, &mut context)?;
            PositionDraw {
                draw,
                mask: Some(mask),
            }
        }
    };

    policy.check_slot(rng, position)?;
    Ok(draw)
}

/// A constraint that answers with a mask already computed for this position.
///
/// It exists so that the mask the pipeline narrows with is *the same value* the caller holds,
/// rather than a second call that would produce an equal mask today and a different one the first
/// time a constraint becomes sensitive to something other than its committed tokens.
struct CachedMask<'ctx> {
    mask: TokenMask,
    inner: &'ctx mut (dyn TokenConstraint + 'ctx),
}

impl TokenConstraint for CachedMask<'_> {
    /// The state argument is deliberately not read.
    ///
    /// Not an ignored parameter: [`draw_at`] called `self.inner.allowed_tokens(state)` with exactly
    /// this state one statement earlier, and this type exists to hand that answer on. Consulting
    /// the constraint a second time is the second mask the card forbids, so the correct behaviour
    /// here is to return the first one.
    fn allowed_tokens(&mut self, _state: &GenerationState) -> ConstraintResult<TokenMask> {
        Ok(self.mask.clone())
    }

    fn update(&mut self, token: TokenId) -> ConstraintResult<()> {
        self.inner.update(token)
    }

    fn snapshot(&self) -> ConstraintResult<ConstraintSnapshot> {
        self.inner.snapshot()
    }

    fn kind(&self) -> ConstraintKind {
        self.inner.kind()
    }

    fn is_accepting(&self) -> bool {
        self.inner.is_accepting()
    }
}
