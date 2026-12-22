// =============================================================================
// File: nano_session.rs
// Description: A serialized Nano target seat across an expert and KV grid.
// Example: let (hidden, logits) = session.step(token, true)?;
// =============================================================================

use super::super::{NanoArenas, error, products::BLOCK_ROWS};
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
    pending: Vec<u32>,
    committed_boundary: Option<usize>,
}

impl NanoSession {
    /// Remaining payload allowances after one serialized seat. Call only
    /// with the authenticated target manifest. Arena, code, transient host
    /// copies and allocator metadata are priced separately by the caller.
    pub(crate) fn workspace(
        m: &ExecutionManifest,
        device: &[u64],
        mut host: u64,
        capacity: usize,
        verification: bool,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
    ) -> Result<(Vec<u64>, u64), EngineError> {
        use super::{context, debit, gain, recurrence};
        use crate::driver::CLASS_GRANULE;
        use std::collections::BTreeSet;
        use tenta_tensor_parallel::nemochonk::sparse_backing;

        let ranks = device.len();
        if !(1..=MODEL.context).contains(&capacity) || !(1..=512).contains(&ranks) {
            return Err(invalid());
        }
        let planes = sparse_backing(capacity, 0, &vec![CLASS_GRANULE; ranks], precision, None)
            .map_err(error)?;
        let mut left = device.to_vec();
        let mut routed = BTreeSet::new();
        let mut coordinator = BTreeSet::new();
        let mut lookup = None;
        for t in &m.tensors {
            let g = t.nano_row_geometry().map_err(error)?;
            let code = g.ggml_type;
            if gain(g.rows, &t.name) {
                let bytes = g
                    .rows
                    .checked_mul(g.columns)
                    .and_then(|n| n.checked_mul(4))
                    .ok_or_else(invalid)?;
                host = host
                    .checked_sub(bytes)
                    .ok_or("Nano vector budget exhausted")?;
            } else if t.name == "token_embd.weight" {
                lookup = Some(code);
            } else if (12..=23).contains(&code) {
                if t.name.ends_with("_exps.weight") {
                    routed.insert(code);
                } else {
                    coordinator.insert(code);
                }
            }
        }
        // Three independent map caches. A format shared between caches
        // still needs one allocation in each.
        let registry = tenta_quant::NumericRegistry::with_standard_formats().map_err(error)?;
        let table = |code| {
            tenta_quant::packed_lanes::compile(&registry, code)
                .map(|v| v.len())
                .ok_or_else(invalid)
        };
        let expert_maps = routed
            .into_iter()
            .map(table)
            .collect::<Result<Vec<_>, _>>()?;
        for (i, free) in left.iter_mut().enumerate() {
            *free = planes[i].0.debit(*free).map_err(error)?;
            debit(free, context::scratch(capacity, i, ranks))?;
            debit(free, super::super::routed::WORK)?;
            for &bytes in &expert_maps {
                debit(free, bytes)?;
            }
        }
        let first = &mut left[0];
        debit(first, recurrence::WORK)?;
        debit(first, 4 * MODEL.hidden)?;
        if lookup.ok_or_else(invalid)? == 12 {
            debit(first, table(12)?)?;
        }
        // The vocabulary projection has the widest combined input and
        // output of all groups in this profile.
        debit(first, 4 * (MODEL.hidden + MODEL.vocabulary))?;
        debit(first, super::super::products::BLOCK_WORK)?;
        for code in coordinator {
            debit(first, table(code)?)?;
        }
        *first = NanoGdpLayout::for_ranks(1)
            .map_err(error)?
            .pop()
            .ok_or_else(invalid)?
            .debit(*first, CLASS_GRANULE, 1, u64::from(verification))
            .map_err(error)?;
        Ok((left, host))
    }

    pub(in crate::nano_arena) fn bind(
        weights: Arc<NanoArenas>,
        m: &ExecutionManifest,
        device: &[u64],
        host: u64,
        capacity: usize,
        verification: bool,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
    ) -> Result<(Self, Vec<u64>, u64), EngineError> {
        if weights.buffers.len() != device.len()
            || m.content_address().map_err(error)? != weights.address
        {
            return Err(invalid());
        }
        let expected = Self::workspace(m, device, host, capacity, verification, precision)?;
        let (ops, mut left, host) = NanoOperators::bind(weights, m, device, host)?;
        let cache = SparseContext::bind(&ops, capacity, precision, &mut left)?;
        let layout = NanoGdpLayout::for_ranks(1)
            .map_err(error)?
            .pop()
            .ok_or_else(invalid)?;
        let (gdp, remaining) =
            NanoState::allocate(ops.weights.buffers[0].card(), layout, verification, left[0])?;
        left[0] = remaining;
        if expected.0 != left || expected.1 != host {
            return Err("Nano workspace does not match the bound allocations".into());
        }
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
                pending: Vec::new(),
                committed_boundary: None,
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
        self.committed_boundary.unwrap_or(self.position)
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
        if self.failed || !self.pending.is_empty() {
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

    /// One target verification run. The caller retains the rows for the
    /// proposal comparison. Only a singleton advances without a commit.
    pub fn verify_run(
        &mut self,
        first: usize,
        tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, EngineError> {
        if self.failed
            || self.saved.is_some()
            || !self.verification
            || first != self.position
            || !(1..=crate::engine::VERIFY_MAX_TOKENS).contains(&tokens.len())
            || tokens.len() > self.capacity - first
            || tokens.iter().any(|&t| t as usize >= MODEL.vocabulary)
        {
            return Err(invalid());
        }
        let mut rows = Vec::with_capacity(tokens.len());
        if tokens.len() > 1 {
            self.save()?;
            self.committed_boundary = Some(first);
        }
        for &token in tokens {
            let (_, row) = self.step(token as usize, true)?;
            let Some(row) = row else {
                self.fence();
                return Err(invalid());
            };
            rows.push(row);
        }
        if tokens.len() > 1 {
            self.pending.extend_from_slice(tokens);
        }
        Ok(rows)
    }

    /// Keep a prefix, including the anchor when retained. A partial commit
    /// restores GDP and KV visibility together, then recomputes only the
    /// accepted rows. Input IDs come exclusively from the verified run.
    pub fn commit_run(&mut self, keep: usize) -> Result<(), EngineError> {
        if self.failed || self.pending.is_empty() || keep > self.pending.len() {
            return Err(invalid());
        }
        let tokens = std::mem::take(&mut self.pending);
        self.finish_verification(keep == tokens.len())?;
        if keep < tokens.len() {
            for &id in &tokens[..keep] {
                self.step(id as usize, false)?;
            }
        }
        self.committed_boundary = None;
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
        if self.failed
            || !self.pending.is_empty()
            || self.position >= self.capacity
            || token >= MODEL.vocabulary
        {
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
impl NanoSession {
    fn accepts_pass(&self, count: usize) -> bool {
        !self.failed && self.saved.is_none() && count > 0 && count <= self.capacity - self.position
    }

    /// Consume consecutive prompt tokens. Only the final cut produces scores
    /// when requested. A failed submission fences the seat.
    ///
    /// # Errors
    /// Reject invalid positions, token IDs and active verification before submission.
    /// Propagate execution and state errors from every layer.
    pub fn prompt_block(
        &mut self,
        tokens: &[u32],
        last: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        if !self.accepts_pass(tokens.len())
            || self.committed_boundary.is_some()
            || !self.pending.is_empty()
            || tokens.iter().any(|&t| t as usize >= MODEL.vocabulary)
        {
            return Err(invalid());
        }
        let start = self.position;
        let end = start + tokens.len();
        // Every row may select a disjoint set. Reserve every selection until
        // both products complete, even on a minimally funded cached seat.
        let width = self
            .ops
            .weights
            .experts
            .as_ref()
            .map_or(BLOCK_ROWS, |store| {
                BLOCK_ROWS.min(store.placement.slots / crate::nano_cache::MIN_SLOTS)
            });
        let cuts = tenta_schedule::nemochonk::prompt_cuts(start..end, width).ok_or_else(invalid)?;
        let mut logits = None;
        for cut in cuts.flat_map(super::context::split_selection) {
            match self.prompt_slice(
                &tokens[cut.start - start..cut.end - start],
                last && cut.end == end,
            ) {
                Ok(row) => {
                    self.position = cut.end;
                    logits = row;
                }
                Err(e) => {
                    self.fence();
                    return Err(e);
                }
            }
        }
        Ok(logits)
    }

    fn prompt_slice(
        &mut self,
        tokens: &[u32],
        last: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        const H: usize = MODEL.hidden;
        if let [token] = *tokens {
            return Ok(self.evaluate(token as usize, last)?.1);
        }
        let embeddings = self.ops.embedding_rows(tokens)?;
        let vectors = self.ops.gains.clone();
        let ops = RefCell::new(&mut self.ops);
        let hidden = tenta_schedule::nemochonk::target_rows(
            &embeddings,
            tokens.len() - usize::from(last)..tokens.len(),
            |layer, key| {
                vectors
                    .get(layer.unwrap_or(MODEL.layers))
                    .and_then(|v| v.get(key))
                    .map(Vec::as_slice)
                    .ok_or_else(invalid)
            },
            |id, sparse, x, wanted| {
                let mut op = ops.try_borrow_mut().map_err(error)?;
                if wanted != (0..tokens.len()) || x.len() != tokens.len() * H {
                    return Err(invalid());
                }
                if sparse {
                    self.cache.attend_rows(&mut op, id, self.position, x)
                } else {
                    op.recurrent_rows(id, &mut self.gdp, x)
                }
            },
            |id, x, route| {
                if x.len() != tokens.len() * H {
                    return Err(invalid());
                }
                ops.try_borrow_mut()
                    .map_err(error)?
                    .feed_forward_rows(id, x, route)
            },
            invalid,
        )?;
        if !last {
            return Ok(None);
        }
        let mut scores =
            ops.into_inner()
                .products
                .project(MODEL.layers, Projection::Logits, &hidden)?;
        if scores.len() != 1 || scores[0].len() != MODEL.vocabulary {
            return Err(invalid());
        }
        Ok(scores.pop())
    }
}
