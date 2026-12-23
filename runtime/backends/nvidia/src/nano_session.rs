// =============================================================================
// File: nano_session.rs
// Description: A serialized Nano target seat across an expert and KV grid.
// Example: session.step(token, true)?; let record = session.greedy()?;
// =============================================================================

use super::super::{
    NanoArenas, error,
    products::{PromptShape, handoff_bytes},
};
use super::{MODEL, NanoOperators, context::SparseContext, picks::CardPicks};
#[path = "nano_recorded.rs"]
mod recorded;
use crate::engine::EngineError;
use crate::nano_sparse::prediction::host_scratch;
use crate::nano_state::NanoState;
use recorded::RowPart;
use std::sync::Arc;
use tenta_device::plugin::repr::{PrecisionRoleRepr, SamplingParamsRepr};
use tenta_execution_artifact::{ExecutionManifest, nemochonk_branches};
use tenta_tensor_parallel::nemochonk::NanoGdpLayout;

fn invalid() -> EngineError {
    EngineError::from("invalid Nano target step")
}

/// One seat, one checkpoint if funded. Only a complete step publishes a
/// new prefix. Invalid tokens and positions fail before any submission.
pub struct NanoSession {
    ops: NanoOperators,
    parts: Vec<RowPart>,
    gdp: NanoState,
    cache: SparseContext,
    capacity: usize,
    position: usize,
    verification: bool,
    saved: Option<usize>,
    failed: bool,
    pending: Vec<u32>,
    committed_boundary: Option<usize>,
    /// Whether the last pass left scores.
    scored: bool,
}

impl NanoSession {
    /// Remaining payload allowances after one serialized seat. Call only
    /// with the authenticated target manifest. Arena, code, non-sparse transient host
    /// copies and allocator metadata are priced separately by the caller.
    pub(in crate::nano_arena) fn workspace(
        m: &ExecutionManifest,
        device: &[u64],
        mut host: u64,
        capacity: usize,
        verification: bool,
        precision: (&[PrecisionRoleRepr], &[PrecisionRoleRepr]),
        prompt: PromptShape,
    ) -> Result<(Vec<u64>, u64), EngineError> {
        use super::{context, debit, gain, picks, recurrence};
        use crate::driver::CLASS_GRANULE;
        use std::collections::BTreeSet;
        use tenta_tensor_parallel::nemochonk::sparse_backing;

        let ranks = device.len();
        if !(1..=MODEL.context).contains(&capacity) || !(1..=512).contains(&ranks) {
            return Err(invalid());
        }
        host = host
            .checked_sub(host_scratch(capacity, ranks, prompt.lanes, prompt.rows))
            .and_then(|host| host.checked_sub(handoff_bytes(prompt.rows) as u64))
            .ok_or("Nano sparse host budget exhausted")?;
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
            debit(free, context::scratch(capacity, i, ranks, prompt.lanes))?;
            debit(free, super::super::routed::work(prompt.rows))?;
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
        debit(first, super::super::products::block_work(prompt))?;
        debit(first, picks::WORK)?;
        if ranks == 1 {
            debit(first, recorded::WORK)?;
        }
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
        let prompt = weights.prompt();
        let expected = Self::workspace(m, device, host, capacity, verification, precision, prompt)?;
        let (mut ops, mut left, host) = NanoOperators::bind(weights, m, device, host)?;
        let host = host
            .checked_sub(host_scratch(
                capacity,
                device.len(),
                prompt.lanes,
                prompt.rows,
            ))
            .and_then(|host| host.checked_sub(handoff_bytes(prompt.rows) as u64))
            .ok_or("Nano sparse host budget exhausted")?;
        let cache = SparseContext::bind(&ops, capacity, precision, &mut left)?;
        let layout = NanoGdpLayout::for_ranks(1)
            .map_err(error)?
            .pop()
            .ok_or_else(invalid)?;
        let (gdp, remaining) =
            NanoState::allocate(ops.weights.buffers[0].card(), layout, verification, left[0])?;
        left[0] = remaining;
        if device.len() == 1 {
            super::debit(&mut left[0], recorded::WORK)?;
        }
        if expected.0 != left || expected.1 != host {
            return Err("Nano workspace does not match the bound allocations".into());
        }
        let parts = RowPart::all(&mut ops, &gdp, &cache, &(0..MODEL.layers))?;
        Ok((
            Self {
                ops,
                parts,
                gdp,
                cache,
                capacity,
                position: 0,
                verification,
                saved: None,
                failed: false,
                pending: Vec::new(),
                committed_boundary: None,
                scored: false,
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
            self.step(token as usize, true)?;
            rows.push(self.scores().inspect_err(|_| self.fence())?);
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

    /// The tokens that no later pick answers.
    pub fn suppress(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        self.ops.picks.suppress(tokens)
    }

    /// Wait for what the last pass left of its last row, and refuse a pass whose attention met a nonfinite value.
    fn answer<T>(
        &self,
        read: impl FnOnce(&CardPicks) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        if self.failed || !self.scored {
            return Err("no scores of a Nano pass".into());
        }
        let answer = read(&self.ops.picks)?;
        self.cache.close()?;
        Ok(answer)
    }

    /// The scores of the last row, the suppressed tokens at negative infinity.
    pub fn scores(&self) -> Result<Vec<f32>, EngineError> {
        self.answer(CardPicks::read)
    }

    /// The greedy pick of the last row, as the words of `GreedyPickRepr`. The row does not cross to the host.
    pub fn greedy(&self) -> Result<[u32; 4], EngineError> {
        self.answer(CardPicks::greedy)
    }

    /// The draw from the last row, as the words of `SampledPickRepr`. The row does not cross to the host.
    pub fn sampled(&self, params: SamplingParamsRepr) -> Result<[u32; 4], EngineError> {
        self.answer(|picks| picks.sampled(params))
    }

    /// Run one row. With `scores` it returns before the card is done, and an answer above waits for it.
    pub fn step(&mut self, token: usize, scores: bool) -> Result<(), EngineError> {
        if self.failed
            || !self.pending.is_empty()
            || self.position >= self.capacity
            || token >= MODEL.vocabulary
        {
            return Err(invalid());
        }
        let result = self.evaluate(token, scores);
        if result.is_err() {
            self.fence();
        } else {
            self.position += 1;
        }
        result
    }

    fn evaluate(&mut self, token: usize, scores: bool) -> Result<(), EngineError> {
        self.scored = false;
        self.cache.open(self.position, 1)?;
        self.ops.look_up(token)?;
        for part in &self.parts {
            part.run(&mut self.ops, &self.gdp, &self.cache)?;
            if let Some(id) = part.attention {
                self.cache.attend(&mut self.ops, id, self.position)?;
            }
        }
        self.ops.close(scores)?;
        self.end(scores)
    }

    /// A pass with scores is checked with them.
    fn end(&mut self, scores: bool) -> Result<(), EngineError> {
        self.scored = scores;
        if scores { Ok(()) } else { self.cache.close() }
    }
}
impl NanoSession {
    fn accepts_pass(&self, count: usize) -> bool {
        !self.failed && self.saved.is_none() && count > 0 && count <= self.capacity - self.position
    }

    /// The most rows of a prompt that run as one block.
    #[must_use]
    pub fn block_rows(&self) -> usize {
        self.ops.weights.prompt().rows
    }

    /// Consume consecutive prompt tokens. Only the final cut leaves scores,
    /// when requested. A failed submission fences the seat.
    ///
    /// # Errors
    /// Reject invalid positions, token IDs and active verification before submission.
    /// Propagate execution and state errors from every layer.
    pub fn prompt_block(&mut self, tokens: &[u32], scores: bool) -> Result<(), EngineError> {
        if !self.accepts_pass(tokens.len())
            || self.committed_boundary.is_some()
            || !self.pending.is_empty()
            || tokens.iter().any(|&t| t as usize >= MODEL.vocabulary)
        {
            return Err(invalid());
        }
        let start = self.position;
        let end = start + tokens.len();
        // Rows may select disjoint experts. A cached seat runs those that its
        // slots cannot hold together in turns, so no slot count cuts a block.
        let width = self.block_rows();
        let cuts = tenta_schedule::nemochonk::prompt_cuts(start..end, width).ok_or_else(invalid)?;
        for cut in cuts.flat_map(super::context::split_selection) {
            let slice = &tokens[cut.start - start..cut.end - start];
            if let Err(e) = self.prompt_slice(slice, scores && cut.end == end) {
                self.fence();
                return Err(e);
            }
            self.position = cut.end;
        }
        Ok(())
    }

    /// `evaluate` for the consecutive rows of one cut, layer by layer. A row
    /// alone takes the decode road, unless the prompt has arithmetic of its own.
    fn prompt_slice(&mut self, tokens: &[u32], scores: bool) -> Result<(), EngineError> {
        if let [token] = *tokens
            && !self.ops.weights.prompt().coded
        {
            return self.evaluate(token as usize, scores);
        }
        self.scored = false;
        let rows = tokens.len();
        self.cache.open(self.position, rows)?;
        self.ops.open_rows(tokens)?;
        for id in 0..MODEL.layers {
            let (sparse, branch) = nemochonk_branches(id).ok_or_else(invalid)?;
            self.ops.advance((id, false), |ops| {
                if branch == 2 {
                    ops.queue_router_rows(id, rows)?;
                }
                if sparse {
                    self.cache.attend_rows(ops, id, self.position, rows)
                } else {
                    ops.queue_recurrent_rows(id, &self.gdp, rows)
                }
            })?;
            if branch != 0 {
                self.ops
                    .advance((id, true), |ops| ops.queue_feed_forward_rows(id, rows))?;
            }
        }
        self.ops.close_rows(scores)?;
        self.end(scores)
    }
}
