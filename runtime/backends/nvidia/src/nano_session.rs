// =============================================================================
// File: nano_session.rs
// Description: A serialized Nano target seat across an expert and KV grid.
// Example: let (hidden, logits) = session.step(token, true)?;
// =============================================================================

use super::super::{NanoArenas, error};
use super::{MODEL, NanoOperators, Projection, context::SparseContext};
use crate::engine::EngineError;
use crate::nano_state::NanoState;
use std::cell::RefCell;
use std::sync::Arc;
use tenta_device::plugin::repr::PrecisionRoleRepr;
use tenta_execution_artifact::ExecutionManifest;
use tenta_tensor_parallel::nemochonk::NanoGdpLayout;

fn invalid() -> EngineError {
    EngineError::from("invalid Nano target step")
}

/// One seat, one checkpoint if funded. Only a complete step publishes a
/// new prefix. Invalid tokens and positions fail before any submission.
pub struct NanoSession {
    ops: NanoOperators,
    gdp: NanoState,
    cache: SparseContext,
    capacity: usize,
    position: usize,
    verification: bool,
    saved: Option<usize>,
    failed: bool,
}

impl NanoSession {
    pub fn bind(
        weights: Arc<NanoArenas>,
        m: &ExecutionManifest,
        device: &[u64],
        host: u64,
        capacity: usize,
        verification: bool,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
    ) -> Result<(Self, Vec<u64>, u64), EngineError> {
        if !(1..=MODEL.context).contains(&capacity) {
            return Err(invalid());
        }
        let (ops, mut left, host) = NanoOperators::bind(weights, m, device, host)?;
        let cache = SparseContext::bind(&ops, capacity, precision, &mut left)?;
        let layout = NanoGdpLayout::for_ranks(1)
            .map_err(error)?
            .pop()
            .ok_or_else(invalid)?;
        let (gdp, remaining) =
            NanoState::allocate(ops.weights.buffers[0].card(), layout, verification, left[0])?;
        left[0] = remaining;
        Ok((
            Self {
                ops,
                gdp,
                cache,
                capacity,
                position: 0,
                verification,
                saved: None,
                failed: false,
            },
            left,
            host,
        ))
    }

    fn fence(&mut self) {
        self.failed = true;
        self.gdp.invalidate();
        for b in &self.ops.weights.buffers {
            let _ = b.card().synchronize();
        }
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn save(&mut self) -> Result<(), EngineError> {
        if self.failed || !self.verification || self.saved.is_some() {
            return Err(invalid());
        }
        if let Err(e) = self.gdp.save(self.position) {
            self.fence();
            return Err(e);
        }
        self.saved = Some(self.position);
        Ok(())
    }

    pub fn finish_verification(&mut self, accepted_all: bool) -> Result<(), EngineError> {
        if self.failed {
            return Err(invalid());
        }
        let pos = self.saved.ok_or_else(invalid)?;
        let result = if accepted_all {
            self.gdp.accept_all(pos)
        } else {
            self.gdp.restore(pos)
        };
        if let Err(e) = result {
            self.fence();
            return Err(e);
        }
        if !accepted_all {
            self.position = pos;
        }
        self.saved = None;
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        if self.failed || self.saved.is_some() {
            return Err(invalid());
        }
        if let Err(e) = self.gdp.reset() {
            self.fence();
            return Err(e);
        }
        self.position = 0;
        Ok(())
    }

    pub fn step(
        &mut self,
        token: usize,
        logits: bool,
    ) -> Result<([f32; MODEL.hidden], Option<Vec<f32>>), EngineError> {
        if self.failed || self.position >= self.capacity || token >= MODEL.vocabulary {
            return Err(invalid());
        }
        let result = self.evaluate(token, logits);
        if result.is_err() {
            self.fence();
        } else {
            self.position += 1;
        }
        result
    }

    fn evaluate(
        &mut self,
        token: usize,
        logits: bool,
    ) -> Result<([f32; MODEL.hidden], Option<Vec<f32>>), EngineError> {
        let row = self.ops.embedding(token)?;
        let vectors = self.ops.gains.clone();
        let ops = RefCell::new(&mut self.ops);
        let hidden = tenta_schedule::nemochonk::target_hidden(
            &row,
            |layer, key| {
                vectors
                    .get(layer.unwrap_or(MODEL.layers))
                    .and_then(|v| v.get(key))
                    .map(Vec::as_slice)
                    .ok_or_else(invalid)
            },
            |id, sparse, x| {
                let mut op = ops.try_borrow_mut().map_err(error)?;
                if sparse {
                    self.cache.attend(&mut op, id, self.position, x)
                } else {
                    op.recurrent(id, &mut self.gdp, x)
                }
            },
            |id, x, route| {
                Ok(ops
                    .try_borrow_mut()
                    .map_err(error)?
                    .feed_forward(id, x, route)?
                    .to_vec())
            },
            invalid,
        )?;
        let scores = if logits {
            Some(
                ops.into_inner()
                    .products
                    .project(MODEL.layers, Projection::Logits, &hidden)?
                    .pop()
                    .filter(|v| v.len() == MODEL.vocabulary)
                    .ok_or_else(invalid)?,
            )
        } else {
            None
        };
        Ok((hidden, scores))
    }
}
