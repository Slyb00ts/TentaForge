// =============================================================================
// File: pipeline.rs
// Description: A prompt run as a pipeline over the layers of a tensor-parallel group's two cards (the dense engine): the first card runs the first half of the layers over a chunk and hands the rows over, the second runs the rest while the first starts the next chunk; each card's cache then receives the layers the other computed.
// Example: let peer = engine.pipeline_prepare(&other_card)?;
// =============================================================================

//! **Why a group has this road beside tensor parallelism.** A chunk of a prompt is compute-bound and
//! every layer of tensor parallelism all-reduces 4 MB across a link that moves about 27 GB/s, so the
//! pair runs a prompt only 1.2-1.3 times as fast as one card. A pipeline moves 4 MB a chunk: the first
//! card runs layers `0..half` over chunk `k` and hands the rows to the second, which runs `half..`
//! over them while the first runs chunk `k + 1`. Both cards hold the whole model, so nothing is
//! loaded for it; what it costs is the cache — after the prompt each card holds the keys and values
//! of the layers it ran and none of the others', and tensor-parallel decode needs both caches whole,
//! so the layers move across once, in rounds, through a staging buffer on the receiving card.
//!
//! The rows a layer range produces are the rows the whole model's layers produce, because each layer
//! runs the same program over the same bits; only where it runs differs. So a prompt run this way
//! leaves the cache and answers the logits of a prompt run on one card, bit for bit.

use super::*;
use crate::kernels::stage::copy;
use std::mem::ManuallyDrop;
use std::ops::Range;
use std::sync::{Condvar, Mutex, PoisonError};

/// Seam slots: chunks in flight between the two cards.
pub const PIPELINE_SLOTS: usize = 3;
/// Bytes one handoff signal takes (the same line the tensor-parallel signals use).
const SIGNAL_STRIDE: usize = 64;
/// `AMD_SIGNAL_KIND_USER`.
const SIGNAL_KIND_USER: u64 = 1;
/// Bytes of the staging buffer a card receives the other's layers through.
const STAGING_BYTES: usize = 128 << 20;
/// How long a card waits for the other before it gives a prompt up.
const LINK_TIMEOUT: Duration = Duration::from_secs(120);

/// The addresses a card gives the other (plain values, as [`TensorPeer`]'s are).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelinePeer {
    /// The receiving ring of seam slots, in the other card's memory.
    pub slots: u64,
    /// The first of the other card's handoff signals, one a slot.
    pub signals: u64,
    /// The other card's staging buffer.
    pub staging: u64,
    /// Bytes of that staging buffer.
    pub staging_bytes: usize,
}

/// A card's half of a pipeline: what it receives rows and layers into, and what it raises signals in.
pub(super) struct PipelineState {
    slots: ManuallyDrop<MemoryBuffer>,
    signals: ManuallyDrop<MemoryBuffer>,
    staging: ManuallyDrop<MemoryBuffer>,
    peer: Option<PipelinePeer>,
}

impl Drop for PipelineState {
    fn drop(&mut self) {
        // SAFETY: each field is taken once, here, and never used again.
        unsafe {
            keep_mapped(ManuallyDrop::take(&mut self.slots));
            keep_mapped(ManuallyDrop::take(&mut self.signals));
            keep_mapped(ManuallyDrop::take(&mut self.staging));
        }
    }
}

/// Which half of the layers a card runs in a pipelined prompt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelineRole {
    /// The first card: embeds, runs the layers before the split, hands the rows over.
    First,
    /// The second card: takes the rows, runs the rest, answers the head.
    Second,
}

/// **What one pass of a pipelined prompt does beyond the layers it runs**: the layers, and the seam.
#[derive(Clone, Debug)]
pub(super) struct PassMode {
    /// The layers of this pass.
    pub(super) range: Range<usize>,
    /// Copy the rows into the other card's slot behind this handoff signal when the layers are done.
    pub(super) export: Option<(u64, u64)>,
    /// Wait on the other card's signal, then copy the rows from this card's slot.
    pub(super) import: Option<(u64, u64)>,
}

#[derive(Debug, Default)]
struct Progress {
    armed: usize,
    consumed: usize,
    broken: bool,
}

/// **The host's side of the handshake between the two threads of a pipelined prompt**: a card arms
/// slot `k`'s signal before the other enqueues the pass that waits on it, and a slot is written again
/// only after the pass that read it has finished.
#[derive(Debug, Default)]
pub struct PipelineLink {
    state: Mutex<Progress>,
    changed: Condvar,
}

impl PipelineLink {
    /// A link at the start of a prompt.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Gives the prompt up: every wait, now and later, answers an error.
    pub fn break_up(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.broken = true;
        self.changed.notify_all();
    }

    fn wait_for(&self, ready: impl Fn(&Progress) -> bool, what: &str) -> io::Result<()> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let deadline = Instant::now() + LINK_TIMEOUT;
        loop {
            if state.broken {
                return Err(io::Error::other("the pipelined prompt was given up"));
            }
            if ready(&state) {
                return Ok(());
            }
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                state.broken = true;
                self.changed.notify_all();
                return Err(io::Error::other(format!(
                    "the other card did not {what} in a pipelined prompt"
                )));
            }
            state = self
                .changed
                .wait_timeout(state, left)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    fn arm(&self, chunk: usize) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.armed = chunk + 1;
        self.changed.notify_all();
    }

    fn consume(&self, chunk: usize) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.consumed = chunk + 1;
        self.changed.notify_all();
    }
}

/// The widths a prompt of `count` tokens is cut into, exactly as `prefill_span` cuts it.
fn chunk_widths(count: usize) -> Vec<usize> {
    let mut widths = Vec::new();
    let mut first = 0;
    while first < count {
        let width = CHUNK_TOKENS.min(count - first).max(HEAD_TOKENS);
        let width = width.next_power_of_two().clamp(HEAD_TOKENS, CHUNK_TOKENS);
        widths.push(width);
        first += width;
    }
    widths
}

impl NativePrefillEngine {
    /// **Cuts this card's receiving buffers for pipelined prompts** and answers where the other card
    /// writes. Asked after the tensor-parallel shards are cut; the buffers are mapped into the other
    /// card.
    ///
    /// # Errors
    ///
    /// Refused when the engine holds a tensor-group rank's shards alone (a pipelined pass runs
    /// whole layers, ADR-0049 slice S24-5), the card cannot allocate them or the other card refuses
    /// the mapping.
    pub fn pipeline_prepare(
        &mut self,
        other: &crate::submit::NativeContext,
    ) -> io::Result<PipelinePeer> {
        if self.sharded {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a pipelined prompt runs whole layers on each card, and this card holds its shards \
                 of the feed-forward alone",
            ));
        }
        if self.pool.table.has_store() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a pipelined prompt maps its rows on each card as its stages run, and this card's \
                 pool keeps a host store, whose passes make their room before their first row",
            ));
        }
        let context = self.runner.context().clone();
        let slot_bytes = CHUNK_TOKENS * HIDDEN * 4;
        let slots = ManuallyDrop::new(MemoryBuffer::allocate(
            &context,
            (PIPELINE_SLOTS * slot_bytes) as u64,
            MemoryKind::DeviceData,
        )?);
        let mut signals = ManuallyDrop::new(MemoryBuffer::allocate(
            &context,
            (PIPELINE_SLOTS * SIGNAL_STRIDE) as u64,
            MemoryKind::HostData,
        )?);
        let staging = ManuallyDrop::new(MemoryBuffer::allocate(
            &context,
            STAGING_BYTES as u64,
            MemoryKind::DeviceData,
        )?);
        signals.zero()?;
        for slot in 0..PIPELINE_SLOTS {
            signals.write_u64_volatile(slot * SIGNAL_STRIDE, SIGNAL_KIND_USER)?;
        }
        // two rank engines on one card (emulation, S24-E) map nothing
        for buffer in [&*slots, &*signals, &*staging] {
            crate::kernels::group::map_into_card(buffer, &context, other)?;
        }
        let answer = PipelinePeer {
            slots: slots.va(),
            signals: signals.va(),
            staging: staging.va(),
            staging_bytes: STAGING_BYTES,
        };
        self.pipeline = Some(PipelineState {
            slots,
            signals,
            staging,
            peer: None,
        });
        Ok(answer)
    }

    /// Connects this card to the other with the addresses it answered.
    ///
    /// # Errors
    ///
    /// Refused when [`Self::pipeline_prepare`] has not run.
    pub fn pipeline_connect(&mut self, peer: PipelinePeer) -> io::Result<()> {
        let state = self
            .pipeline
            .as_mut()
            .ok_or_else(|| io::Error::other("pipeline_prepare has not run on this engine"))?;
        state.peer = Some(peer);
        Ok(())
    }

    /// Whether this engine can run a pipelined prompt.
    #[must_use]
    pub fn is_pipelined(&self) -> bool {
        self.pipeline
            .as_ref()
            .is_some_and(|state| state.peer.is_some())
    }

    /// **Runs a prompt as this card's half of a pipeline**: the rows of the last position's logits
    /// from the second card, `None` from the first. Both cards must run it at once over the same
    /// tokens; `link` is the one both share. The cache of the layers each card ran is complete on
    /// that card only, and [`Self::pipeline_send`] / [`Self::pipeline_receive`] finish the job.
    ///
    /// # Errors
    ///
    /// Refused when the engine is not pipelined, a token is outside the vocabulary, or the other
    /// card does not keep up.
    pub fn pipeline_prefill(
        &mut self,
        role: PipelineRole,
        tokens: &[u32],
        base: usize,
        decide_next_token: bool,
        link: &PipelineLink,
    ) -> io::Result<(Option<Vec<f32>>, Duration)> {
        let Some(last) = tokens.len().checked_sub(1) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prefill chunk covers at least one position",
            ));
        };
        let vocabulary = self.vocabulary();
        if tokens.iter().any(|token| *token as usize >= vocabulary) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a prompt token is outside the vocabulary",
            ));
        }
        let (peer, own_slots, own_signals) = {
            let state = self
                .pipeline
                .as_ref()
                .ok_or_else(|| io::Error::other("this engine is not pipelined"))?;
            let peer = state
                .peer
                .ok_or_else(|| io::Error::other("this engine's pipeline is not connected"))?;
            (peer, state.slots.va(), state.signals.va())
        };
        let layers_total = self
            .program
            .bielik()
            .resident
            .as_ref()
            .ok_or_else(|| io::Error::other("no model is resident in this engine"))?
            .layers
            .len();
        let split = layers_total / 2;
        let slot_bytes = CHUNK_TOKENS * HIDDEN * 4;
        let widths = chunk_widths(tokens.len());
        let mut elapsed = Duration::ZERO;
        let mut row = None;
        let mut first = 0_usize;
        for (chunk, width) in widths.iter().copied().enumerate() {
            let slot = chunk % PIPELINE_SLOTS;
            let at = u32::try_from(base + first).map_err(|_| {
                io::Error::other("a prompt position exceeds what the device can name")
            })?;
            let started = Instant::now();
            match role {
                PipelineRole::First => {
                    // The slot is free once the second card has finished the chunk that used it.
                    link.wait_for(
                        |state| state.consumed + PIPELINE_SLOTS > chunk,
                        "finish a chunk",
                    )?;
                    let mut slice = Vec::with_capacity(width);
                    for index in 0..width {
                        let position = (first + index).min(last);
                        slice.push(*tokens.get(position).ok_or_else(|| {
                            io::Error::other("a prompt index left the chunk it was taken from")
                        })?);
                    }
                    if let Some(state) = self.pipeline.as_mut() {
                        state
                            .signals
                            .write_u64_volatile(slot * SIGNAL_STRIDE + 8, 1)?;
                    }
                    link.arm(chunk);
                    self.embed_tokens(&slice)?;
                    self.pass_mode = Some(PassMode {
                        range: 0..split,
                        export: Some((
                            peer.slots + (slot * slot_bytes) as u64,
                            own_signals + (slot * SIGNAL_STRIDE) as u64,
                        )),
                        import: None,
                    });
                    self.run(at)?;
                }
                PipelineRole::Second => {
                    link.wait_for(|state| state.armed > chunk, "raise a chunk's signal")?;
                    self.tokens = width;
                    self.pass_mode = Some(PassMode {
                        range: split..layers_total,
                        export: None,
                        import: Some((
                            own_slots + (slot * slot_bytes) as u64,
                            peer.signals + (slot * SIGNAL_STRIDE) as u64,
                        )),
                    });
                    self.run(at)?;
                    link.consume(chunk);
                    if decide_next_token && first + width > last {
                        let head = Instant::now();
                        row = Some(self.run_output_head_logits(last - first)?);
                        elapsed += head.elapsed();
                    }
                }
            }
            elapsed += started.elapsed();
            first += width;
        }
        Ok((row, elapsed))
    }

    /// The layers this card ran in a pipelined prompt: the first half for the first card, the rest
    /// for the second.
    #[must_use]
    pub fn pipeline_layers(&self, role: PipelineRole) -> Range<usize> {
        let total = self.key_cache.len();
        match role {
            PipelineRole::First => 0..total / 2,
            PipelineRole::Second => total / 2..total,
        }
    }

    /// **The blocks `positions` positions from `first_position` span**, rounded out to whole blocks.
    fn pipeline_blocks(&self, first_position: usize, positions: usize) -> (usize, usize) {
        let block = self.geometry.block_positions();
        let start = first_position / block * block;
        let end = (first_position + positions).div_ceil(block) * block;
        (start, end - start)
    }

    /// **Positions one round of cache movement carries**: as many whole blocks of `layers` layers as
    /// the staging buffer holds.
    fn pipeline_round(&self, layers: usize) -> io::Result<usize> {
        let block = self.geometry.block_positions();
        let (key, value) = self.layer_prefix_bytes(block)?;
        let per_block = (key + value) * layers;
        let staging = self
            .pipeline
            .as_ref()
            .and_then(|state| state.peer.map(|peer| peer.staging_bytes.min(STAGING_BYTES)))
            .ok_or_else(|| io::Error::other("this engine's pipeline is not connected"))?;
        Ok((staging / per_block.max(1)).max(1) * block)
    }

    /// **The rounds a cache movement of `positions` positions from `first_position` takes.**
    ///
    /// # Errors
    ///
    /// Refused when the pipeline is not connected or the cache's blocks cannot be sized.
    pub fn pipeline_rounds(
        &self,
        first_position: usize,
        positions: usize,
        layers: usize,
    ) -> io::Result<Vec<(usize, usize)>> {
        let (mut at, mut left) = self.pipeline_blocks(first_position, positions);
        let round = self.pipeline_round(layers)?;
        let mut rounds = Vec::new();
        while left > 0 {
            let take = round.min(left);
            rounds.push((at, take));
            at += take;
            left -= take;
        }
        Ok(rounds)
    }

    /// **Copies this card's `layers` of one round of the cache into the other card's staging
    /// buffer.** The runs of blocks are returned so the other card can check its own table agrees.
    ///
    /// # Errors
    ///
    /// Refused when the pipeline is not connected, the round does not fit the staging buffer, or the
    /// copy fails.
    pub fn pipeline_send(
        &mut self,
        first_position: usize,
        positions: usize,
        layers: Range<usize>,
    ) -> io::Result<Vec<(u32, usize)>> {
        let peer = self
            .pipeline
            .as_ref()
            .and_then(|state| state.peer)
            .ok_or_else(|| io::Error::other("this engine's pipeline is not connected"))?;
        self.pipeline_move(
            first_position,
            positions,
            layers,
            PrefixDirection::Out,
            peer.staging,
            peer.staging_bytes,
        )
    }

    /// **Writes the other card's `layers` of one round into this card's cache from its own staging
    /// buffer.**
    ///
    /// # Errors
    ///
    /// Refused when the pipeline is not connected, the round does not fit, or the runs of blocks are
    /// not the ones the other card sent (the two block tables disagree).
    pub fn pipeline_receive(
        &mut self,
        first_position: usize,
        positions: usize,
        layers: Range<usize>,
        sent: &[(u32, usize)],
    ) -> io::Result<()> {
        let (staging, bytes) = {
            let state = self
                .pipeline
                .as_ref()
                .ok_or_else(|| io::Error::other("this engine is not pipelined"))?;
            (state.staging.va(), state.staging.size())
        };
        let runs = self.pipeline_move(
            first_position,
            positions,
            layers,
            PrefixDirection::In,
            staging,
            bytes,
        )?;
        if runs != sent {
            return Err(io::Error::other(
                "the two cards' block tables disagree about where a prompt's blocks are",
            ));
        }
        Ok(())
    }

    fn pipeline_move(
        &mut self,
        first_position: usize,
        positions: usize,
        layers: Range<usize>,
        direction: PrefixDirection,
        host_va: u64,
        host_bytes: usize,
    ) -> io::Result<Vec<(u32, usize)>> {
        let block = self.geometry.block_positions();
        if !first_position.is_multiple_of(block) || !positions.is_multiple_of(block) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a cache movement is a whole number of blocks",
            ));
        }
        let claimed = self.claim_runs(first_position, positions, direction)?;
        let (key_bytes, value_bytes) = self.layer_prefix_bytes(block)?;
        let all = self.layer_cache_vas();
        let vas = all
            .get(layers.clone())
            .ok_or_else(|| io::Error::other("a cache movement names layers the engine lacks"))?;
        let plan = prefix_copy_plan(vas, &claimed, (key_bytes, value_bytes), host_va)?;
        if plan.host_bytes > host_bytes {
            return Err(io::Error::other(
                "a cache movement does not fit the staging buffer",
            ));
        }
        if plan.dispatches.is_empty() {
            return Err(io::Error::other("a cache movement of no dispatches"));
        }
        self.submit(&plan.dispatches)?;
        Ok(claimed.runs().to_vec())
    }

    /// Takes the pass mode a pipelined prompt armed, if any.
    pub(super) fn take_pass_mode(&mut self) -> Option<PassMode> {
        self.pass_mode.take()
    }

    /// The seam copy of a pass: this card's rows into the other card's slot.
    pub(super) fn seam_export(&self, destination: u64, rows: usize) -> Dispatch {
        copy(
            destination,
            self.program.bielik().working.hidden.va(),
            rows * HIDDEN * 4,
        )
    }

    /// The seam copy of a pass: the rows the other card handed over, into this card's hidden state.
    pub(super) fn seam_import(&self, source: u64, rows: usize) -> Dispatch {
        copy(
            self.program.bielik().working.hidden.va(),
            source,
            rows * HIDDEN * 4,
        )
    }
}
