// =============================================================================
// File: driver.rs
// Description: The decode loop without speculation — the other half of the equivalence test, and
//              the only other caller of the shared selection.
// Example: let tokens = PlainDecoder::open(config, state)?.run(&target, 16)?;
// =============================================================================

//! The card's first acceptance criterion compares the path with speculation against the path
//! without it, token for token, and requires **equality of the whole sequence**. That needs a real
//! second path, so this is one: no proposal, no draft blocks, no verification. What it shares with
//! [`crate::session::SpeculationSession`] is [`crate::mask::draw_at`] and the state type, which is
//! exactly what the comparison is about — if the two ever disagree, they disagree about the target
//! and not about which selection code ran.

use crate::config::SpeculationConfig;
use crate::error::SpeculationResult;
use crate::mask::draw_at;
use crate::state::DecodeState;
use crate::target::TargetModel;
use tenta_request_runtime::TokenId;

/// The decode loop with speculation switched off.
pub struct PlainDecoder {
    config: SpeculationConfig,
    state: DecodeState,
}

impl PlainDecoder {
    pub fn open(config: SpeculationConfig, mut state: DecodeState) -> SpeculationResult<Self> {
        state.settle_rng(&config.rng())?;
        Ok(Self { config, state })
    }

    #[must_use]
    pub const fn state(&self) -> &DecodeState {
        &self.state
    }

    /// One token: one target forward pass, one selection, one commit.
    pub fn step(&mut self, target: &dyn TargetModel) -> SpeculationResult<TokenId> {
        let position = self.state.position();
        let history = self.state.history();
        let mut logits = target.logits(&history)?;
        let generation = self.state.generation_state().clone();
        let mut rng = self.state.rng();
        let config = self.config.clone();
        let drawn = draw_at(
            &config,
            position,
            &mut logits,
            &history,
            &mut rng,
            self.state.constraint_mut(),
            &generation,
        )?;
        let token = drawn.token();
        self.state.commit(&[token], 0)?;
        self.state.settle_rng(&self.config.rng())?;
        Ok(token)
    }

    /// `steps` tokens.
    pub fn run(
        &mut self,
        target: &dyn TargetModel,
        steps: usize,
    ) -> SpeculationResult<Vec<TokenId>> {
        let mut tokens = Vec::with_capacity(steps);
        for _ in 0..steps {
            tokens.push(self.step(target)?);
        }
        Ok(tokens)
    }
}
