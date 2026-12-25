// =============================================================================
// File: mtp.rs
// Description: The model's own multi-token-prediction head as a drafter on the hybrid Metal engine (TF-P02-096 S4a): the head's weights, each seat's cache of the head's keys and values and its pending hidden state, the fill that follows every target pass, and the draft chain.
// Example: engine.attach_mtp_image(&device, &image_bytes)?;
// =============================================================================

//! **What the head computes** (Qwen 3.5/3.8's `nextn` block, read from MTPLX's `mtp_patch.py`):
//! for the position `i` whose post-norm hidden state `h_i` the target has just made and the token
//! `t_{i+1}` that follows it, `x = eh_proj([rms(embedding(t_{i+1}), enorm) | rms(h_i, hnorm)])`;
//! one gated full-attention layer and its feed-forward over `x` (its own key/value cache, one entry
//! per position, rotary at the position); `y = rms(x', shared_head_norm)`; the target's own head
//! on `y` answers the token after `t_{i+1}`. The next depth feeds `y` and that token back.
//!
//! **The cache follows the target.** After every target pass the head's keys and values are
//! appended for the pairs the pass completed: the pending pair (the last fed position's hidden
//! state, kept from the pass before, with the pass's first token) and the pass's rows but its last
//! (whose next token is not yet chosen). The pass's last row's hidden state becomes the seat's
//! pending state. A verify pass appends tentatively and a commit keeps what its prefix made valid.
//! A draft appends its own tentative entries past the committed ones; the next pass overwrites
//! them. Nothing here is exact: the target's verify decides every token.

use super::*;
use crate::shape::{PickRecord, PickShape};
use tenta_device::plugin::repr::GreedyPickRepr;

/// Where a matrix of the head sits in [`MtpWeights::store`] (past the store's base) and what it is.
#[derive(Clone, Copy, Debug)]
pub(crate) struct MtpPlane {
    pub(crate) offset: usize,
    pub(crate) bytes: usize,
    pub(crate) rows: u32,
    pub(crate) columns: u32,
    pub(crate) format: BlockFormat,
}

/// The head's tensors as the file stores them: the eight matrices row-major in their block
/// formats, and the seven vectors widened to `f32`.
pub(crate) struct MtpWeights {
    /// **The matrices**: read in place from the sealed drafter's arena (the image's own payload offsets past its base)
    /// where it is one buffer and the payloads start on words, else copied into a buffer of their own (the memory
    /// contract's C5: no second copy of what the card already holds).
    store: super::dflash::WeightStore,
    vectors: MetalBuffer,
    eh_proj: MtpPlane,
    query: MtpPlane,
    key: MtpPlane,
    value: MtpPlane,
    output: MtpPlane,
    gate: MtpPlane,
    up: MtpPlane,
    down: MtpPlane,
    /// Float offsets in `vectors`.
    enorm: usize,
    hnorm: usize,
    attn_norm: usize,
    q_norm: usize,
    k_norm: usize,
    post_norm: usize,
    head_norm: usize,
}

impl MtpWeights {
    /// **Builds the head's weights from a parsed drafter image**: the matrices read in place from `shared` (the sealed
    /// drafter's arena and the image's offset in it) where it is one buffer and every payload starts on a word, else
    /// copied into one buffer; the vectors widened into one vector arena; the image's shape must be this engine's.
    pub(crate) fn from_image(
        device: &MetalDevice,
        widths: &Widths,
        image: &tenta_execution_artifact::MtpImageView<'_>,
        shared: Option<(
            &std::sync::Arc<
                tenta_pool_runtime::weights::StreamArena<crate::platform::PlatformBuffer>,
            >,
            usize,
        )>,
    ) -> AppleResult<Self> {
        use tenta_execution_artifact::{MtpFormat, MtpRole};
        let shape = image.shape;
        if shape.hidden as usize != widths.hidden
            || shape.query_heads as usize != widths.query_heads
            || shape.kv_heads as usize != widths.kv_heads
            || shape.head_dim as usize != widths.head_dim
            || shape.feed_forward as usize != widths.feed_forward
            || shape.rotary_dim as usize != widths.rotary_dim
            || shape.gated != widths.gated
        {
            return Err(malformed(
                "the MTP image was cut for another model shape".to_owned(),
            ));
        }
        let mut total = 0_usize;
        let mut planes: Vec<MtpPlane> = Vec::with_capacity(8);
        let mut in_place: Vec<usize> = Vec::with_capacity(8);
        for role in [
            MtpRole::EhProj,
            MtpRole::Query,
            MtpRole::Key,
            MtpRole::Value,
            MtpRole::Output,
            MtpRole::FfnGate,
            MtpRole::FfnUp,
            MtpRole::FfnDown,
        ] {
            let record = image
                .record(role)
                .ok_or_else(|| malformed(format!("the MTP image has no {role:?} record")))?;
            let format = match record.format {
                MtpFormat::Q4K => BlockFormat::Q4K,
                MtpFormat::Q6K => BlockFormat::Q6K,
                MtpFormat::F32 => {
                    return Err(malformed(format!(
                        "the MTP matrix {role:?} is not a K-quant"
                    )));
                }
            };
            planes.push(MtpPlane {
                offset: total,
                bytes: record.len,
                rows: record.rows,
                columns: record.columns,
                format,
            });
            in_place.push(record.offset);
            total += record.len.next_multiple_of(64);
        }
        let store = match shared {
            Some((arena, base))
                if arena.stream().is_none()
                    && in_place
                        .iter()
                        .all(|offset| (base + offset).is_multiple_of(4)) =>
            {
                for (plane, offset) in planes.iter_mut().zip(&in_place) {
                    plane.offset = *offset;
                }
                super::dflash::WeightStore::Shared {
                    arena: std::sync::Arc::clone(arena),
                    base,
                }
            }
            _ => {
                let mut buffer =
                    device.allocate_as(crate::device::HeldAs::Weights, total.max(4))?;
                for (index, role) in [
                    MtpRole::EhProj,
                    MtpRole::Query,
                    MtpRole::Key,
                    MtpRole::Value,
                    MtpRole::Output,
                    MtpRole::FfnGate,
                    MtpRole::FfnUp,
                    MtpRole::FfnDown,
                ]
                .into_iter()
                .enumerate()
                {
                    let payload = image.payload(role).ok_or_else(|| {
                        malformed(format!("the MTP image has no {role:?} payload"))
                    })?;
                    let plane = planes[index];
                    buffer.as_bytes_mut()[plane.offset..plane.offset + payload.len()]
                        .copy_from_slice(payload);
                }
                super::dflash::WeightStore::Owned(buffer)
            }
        };
        let mut vector_values: Vec<f32> = Vec::new();
        let mut vector = |role: MtpRole, length: usize| -> AppleResult<usize> {
            let record = image
                .record(role)
                .ok_or_else(|| malformed(format!("the MTP image has no {role:?} record")))?;
            let payload = image
                .payload(role)
                .ok_or_else(|| malformed(format!("the MTP image has no {role:?} payload")))?;
            if record.format != MtpFormat::F32 || payload.len() != length * 4 {
                return Err(malformed(format!(
                    "the MTP vector {role:?} is not {length} floats"
                )));
            }
            let at = vector_values.len();
            vector_values.extend(
                payload
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|word| f32::from_le_bytes(*word)),
            );
            Ok(at)
        };
        let enorm = vector(MtpRole::Enorm, widths.hidden)?;
        let hnorm = vector(MtpRole::Hnorm, widths.hidden)?;
        let attn_norm = vector(MtpRole::AttnNorm, widths.hidden)?;
        let q_norm = vector(MtpRole::QueryNorm, widths.head_dim)?;
        let k_norm = vector(MtpRole::KeyNorm, widths.head_dim)?;
        let post_norm = vector(MtpRole::PostNorm, widths.hidden)?;
        let head_norm = vector(MtpRole::HeadNorm, widths.hidden)?;
        let vectors = uploaded(device, &floats(&vector_values))?;
        Ok(Self {
            store,
            vectors,
            eh_proj: planes[0],
            query: planes[1],
            key: planes[2],
            value: planes[3],
            output: planes[4],
            gate: planes[5],
            up: planes[6],
            down: planes[7],
            enorm,
            hnorm,
            attn_norm,
            q_norm,
            k_norm,
            post_norm,
            head_norm,
        })
    }

    /// A matrix of the head as a view of its store.
    fn view(&self, plane: MtpPlane) -> AppleResult<MetalView<'_>> {
        let (buffer, base) = self.store.buffer();
        Ok(MetalView::new(buffer, base + plane.offset, plane.bytes)?)
    }

    /// A vector of `length` floats at float offset `at`.
    fn vector(&self, at: usize, length: usize) -> AppleResult<MetalView<'_>> {
        Ok(MetalView::new(&self.vectors, at * 4, length * 4)?)
    }
}

/// What the head keeps for one seat.
#[derive(Default)]
struct SeatMtp {
    /// The head's keys and values, `f32`, one row of the target's key-value width a position.
    keys: Option<MetalBuffer>,
    values: Option<MetalBuffer>,
    /// **The bytes the two are charged as a record of the pool's budget** (`OneBudget(P)`, the memory contract's C2:
    /// cut for the rows the seat reaches, [`MTP_CACHE_ROWS`] at a time, and given back at a reset); zero without a
    /// budget, where they are cut for the whole window and the host prices them a seat.
    charged: u64,
    /// The position the cache's physical row zero holds: a seat that was attached or imported
    /// starts the head at the position it stands at, as if its window had slid past everything
    /// before it (as `dflash_start_at` does for the DFlash drafter), so a position's row is
    /// `position - base`. Zero for a seat the head followed from its first position.
    base: usize,
    /// Positions whose entries are valid: `base..len`.
    len: usize,
    /// The post-norm hidden state of the last fed position, when the seat's history is known.
    pending: Option<Vec<f32>>,
    /// The post-norm hidden rows of a verify pass not yet committed, and its first position.
    verify_rows: Option<(usize, Vec<f32>)>,
}

/// The head and its seats, attached to an engine.
pub(crate) struct MtpState {
    weights: MtpWeights,
    seats: Vec<SeatMtp>,
    /// **What the target's last pass chose after each row of each seat**, `(position, token)`: a
    /// greedy request's next anchor is the token its last committed row chose, which is how a
    /// round of seats drafts in one pass before they ask.
    pub(super) selected: Vec<Vec<(usize, u32)>>,
    /// A draft made ahead for a seat: where it stands, its anchor and the proposals.
    prefetched: Vec<Option<(usize, u32, Vec<u32>)>>,
    /// Whether a seat has asked for a draft lately, and the passes made since it last asked.
    drafting: Vec<bool>,
    quiet: Vec<usize>,
}

/// **The rows a seat's head cache is cut in** under the one byte budget: a seat's keys and values are cut for the rows it
/// reaches (at least twice what they held, so the growths of a long prompt copy about as many rows as it writes), rounded
/// up to this, never past the window (`f32`, 16 MiB a buffer at the 27B's key-value width of 1,024).
const MTP_CACHE_ROWS: usize = 4096;

/// Draft passes a seat may go without asking before it is no longer fed ahead.
const QUIET_ROUNDS: usize = 16;

/// The most seats one draft pass carries.
const MOST_SEATS: usize = 8;

/// One run the cache follows: the seat, the position its tokens start at, the tokens, and the row
/// of the pass's post-norm rows the run's first token has.
pub(crate) struct FollowRun<'t> {
    pub(crate) seat: usize,
    pub(crate) first: usize,
    pub(crate) tokens: &'t [u32],
    pub(crate) row: usize,
}

impl HybridEngine {
    /// **Attaches the head**: every seat must hold nothing.
    pub(crate) fn attach_mtp(&mut self, weights: MtpWeights) -> AppleResult<()> {
        if (0..self.pool.seats()).any(|seat| self.pool.held(seat) != 0) {
            return Err(AppleRefusal::StillHeld(AppleHandleKind::Model));
        }
        // a head attached before gives its seats' caches and charges back first
        self.detach_mtp();
        let seats = self.pool.seats();
        self.mtp = Some(Box::new(MtpState {
            weights,
            seats: (0..seats).map(|_| SeatMtp::default()).collect(),
            selected: vec![Vec::new(); seats],
            prefetched: vec![None; seats],
            drafting: vec![false; seats],
            quiet: vec![0; seats],
        }));
        Ok(())
    }

    /// **Attaches the head from a drafter image**: bytes it copies, or the sealed MTP drafter's arena it reads the
    /// matrices from in place.
    pub(crate) fn attach_mtp_image(
        &mut self,
        device: &MetalDevice,
        source: super::DflashImage<'_>,
        declared: &tenta_execution_artifact::MtpShape,
    ) -> AppleResult<()> {
        let (image, shared): (&[u8], _) = match &source {
            super::DflashImage::Bytes(bytes) => (bytes, None),
            super::DflashImage::Shared(arena, (offset, length)) => (
                arena
                    .bytes(*offset as u64, *length as u64)
                    .ok_or(AppleRefusal::OutOfRange)?,
                Some((*arena, *offset)),
            ),
        };
        let view = tenta_execution_artifact::parse_image(image)
            .map_err(|error| malformed(error.to_string()))?;
        if view.shape != *declared {
            return Err(malformed(
                "the drafter's image and its metadata describe different shapes".to_owned(),
            ));
        }
        let weights = MtpWeights::from_image(device, &self.widths, &view, shared)?;
        self.attach_mtp(weights)
    }

    /// The shape of the head a model of this engine's widths carries.
    #[cfg(test)]
    pub(crate) fn mtp_shape(&self) -> tenta_execution_artifact::MtpShape {
        tenta_execution_artifact::MtpShape {
            hidden: self.widths.hidden as u32,
            query_heads: self.widths.query_heads as u32,
            kv_heads: self.widths.kv_heads as u32,
            head_dim: self.widths.head_dim as u32,
            feed_forward: self.widths.feed_forward as u32,
            rotary_dim: self.widths.rotary_dim as u32,
            gated: self.widths.gated,
        }
    }

    /// `seat`'s head cache: the bytes the device allocated for it and the bytes the budget charges it (tests).
    #[cfg(test)]
    pub(crate) fn mtp_cache_bytes(&self, seat: usize) -> (u64, u64) {
        self.mtp
            .as_ref()
            .and_then(|state| state.seats.get(seat))
            .map_or((0, 0), |own| {
                let allocated = own
                    .keys
                    .iter()
                    .chain(&own.values)
                    .map(MetalBuffer::allocated_bytes)
                    .sum::<usize>() as u64;
                (allocated, own.charged)
            })
    }

    /// Takes the head away, its seats' caches and their charges with it.
    pub(crate) fn detach_mtp(&mut self) {
        if let Some(state) = self.mtp.take() {
            let charged: u64 = state.seats.iter().map(|own| own.charged).sum();
            if charged > 0 {
                let _ = self.pool.release_record(charged);
            }
        }
    }

    /// **Makes `seat`'s head cache hold `rows` rows** (keys and values, `f32`, a row of the key-value width a position),
    /// before a pass writes them. Under the one byte budget the two buffers are cut for the rows (at least twice what
    /// they held) rounded up to [`MTP_CACHE_ROWS`] and never past the window, grown with every kept row copied, and charged as records of the
    /// pool's budget (the memory contract's C2); a growth the budget or the device cannot hold is refused with the cache
    /// as it was, and the caller forgets the seat (the target is none the worse). Without a budget they are cut once for
    /// the whole window, as the host prices them.
    fn mtp_cache_room(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        rows: usize,
    ) -> AppleResult<()> {
        let kv = self.widths.kv();
        let window = self.pool.window();
        let budgeted = self.pool.budget().is_some();
        let state = self.mtp.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let own = state.seats.get_mut(seat).ok_or(AppleRefusal::OutOfRange)?;
        // a cache a failed pass lost gives its charge back before anything is cut again
        if (own.keys.is_none() || own.values.is_none()) && own.charged > 0 {
            // the rows went with the cache: the head no longer knows the seat's history either
            let lost = std::mem::take(&mut own.charged);
            own.keys = None;
            own.values = None;
            own.len = 0;
            own.base = 0;
            own.pending = None;
            own.verify_rows = None;
            self.pool.release_record(lost)?;
        }
        let state = self.mtp.as_ref().ok_or(AppleRefusal::OutOfRange)?;
        let own = state.seats.get(seat).ok_or(AppleRefusal::OutOfRange)?;
        let held_rows = match (&own.keys, &own.values) {
            (Some(keys), Some(values)) => keys.byte_len().min(values.byte_len()) / (kv * 4).max(1),
            _ => 0,
        };
        if held_rows >= rows.max(1) {
            return Ok(());
        }
        // at least twice what it holds, so a long prompt's growths copy about as many rows as it writes; where the
        // budget or the device cannot hold that, the rows it needs alone
        let cuts: Vec<usize> = if budgeted {
            let exact = rows
                .max(1)
                .next_multiple_of(MTP_CACHE_ROWS)
                .min(window)
                .max(rows);
            let doubled = rows
                .max(2 * held_rows)
                .max(1)
                .next_multiple_of(MTP_CACHE_ROWS)
                .min(window)
                .max(rows);
            if doubled > exact {
                vec![doubled, exact]
            } else {
                vec![exact]
            }
        } else {
            vec![window]
        };
        let mut refusal = AppleRefusal::OutOfRange;
        for cut in cuts {
            match self.mtp_cut_cache(device, seat, cut) {
                Ok(()) => return Ok(()),
                Err(error) => refusal = error,
            }
        }
        Err(refusal)
    }

    /// **Cuts `seat`'s head cache for `cut` rows**, the kept rows copied, the growth charged ([`Self::mtp_cache_room`]);
    /// a refusal leaves the cache and its charge as they were.
    fn mtp_cut_cache(&mut self, device: &MetalDevice, seat: usize, cut: usize) -> AppleResult<()> {
        let kv = self.widths.kv();
        let bytes = (cut * kv * 4).max(4);
        let charge = self.ring_charge(2, bytes);
        let held = self
            .mtp
            .as_ref()
            .and_then(|state| state.seats.get(seat))
            .ok_or(AppleRefusal::OutOfRange)?
            .charged;
        let grown = charge.saturating_sub(held);
        self.room_for_record(device, grown)?;
        // a growth past what the device can give is refused before it is made (plan 3.5): the old cache lives while the
        // new one is cut, so the new one's whole charge is the peak, and the budget shrinks by the growth
        let free = || crate::seats::device_can_give(device);
        if let Some(can_give) = self.pool.past_device(charge, free) {
            return Err(self.pool.refuse_map(grown, can_give));
        }
        let state = self.mtp.as_ref().ok_or(AppleRefusal::OutOfRange)?;
        let own = state.seats.get(seat).ok_or(AppleRefusal::OutOfRange)?;
        let cut_one = |old: Option<&MetalBuffer>| -> AppleResult<MetalBuffer> {
            match old {
                Some(old) => crate::seats::regrown(device, self.pool.holding(), old, bytes),
                None => device
                    .allocate_as(self.pool.holding(), bytes)
                    .map_err(AppleRefusal::from),
            }
        };
        let made =
            cut_one(own.keys.as_ref()).and_then(|keys| Ok((keys, cut_one(own.values.as_ref())?)));
        // a map the device refused shrinks the budget (plan 3.5)
        let (keys, values) = self.pool.backed(grown, free, made)?;
        self.pool.hold_record(grown)?;
        let state = self.mtp.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        let own = state.seats.get_mut(seat).ok_or(AppleRefusal::OutOfRange)?;
        own.keys = Some(keys);
        own.values = Some(values);
        own.charged = charge;
        Ok(())
    }

    /// **Lets the head follow a pass that just ran**, from the post-norm rows the pass kept; a
    /// head that cannot (it lost the seat's history, or a command failed) forgets the seats and the
    /// target is none the worse. `runs` are `(seat, first position, tokens, first row)`.
    pub(super) fn follow_mtp(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[(usize, usize, &[u32], usize)],
        verify: bool,
    ) {
        // a seat the gate let go is followed by no MTP head: its cache goes at this pass
        let gone = if self.mtp.is_some() {
            self.heads_let_go_at_pass(runs.iter().map(|run| (run.0, run.1)))
        } else {
            Vec::new()
        };
        let kept: Vec<(usize, usize, &[u32], usize)>;
        let runs = if gone.is_empty() {
            runs
        } else {
            kept = runs
                .iter()
                .copied()
                .filter(|run| !gone.contains(&run.0))
                .collect();
            kept.as_slice()
        };
        let Some(post) = self.post_hidden.take() else {
            return;
        };
        if self.mtp.is_some() {
            let follow: Vec<FollowRun<'_>> = runs
                .iter()
                .map(|&(seat, first, tokens, row)| FollowRun {
                    seat,
                    first,
                    tokens,
                    row,
                })
                .collect();
            if self
                .mtp_follow(device, arena, &follow, &post, verify)
                .is_err()
            {
                for &(seat, ..) in runs {
                    self.mtp_reset(seat);
                }
            }
        }
        // the rows go back to the pass's scratch for the next pass
        self.scratch_keep(super::POST_HIDDEN, post);
    }

    /// Forgets everything the head knows of `seat`; under the one byte budget its cache and the cache's charge go back
    /// too.
    pub(crate) fn mtp_reset(&mut self, seat: usize) {
        let budgeted = self.pool.budget().is_some();
        let mut released = 0;
        if let Some(state) = self.mtp.as_mut()
            && let Some(own) = state.seats.get_mut(seat)
        {
            if budgeted || own.charged > 0 {
                own.keys = None;
                own.values = None;
                released = std::mem::take(&mut own.charged);
            }
            own.len = 0;
            own.base = 0;
            own.pending = None;
            own.verify_rows = None;
            state.selected[seat].clear();
            state.prefetched[seat] = None;
            state.drafting[seat] = false;
        }
        if released > 0 {
            let _ = self.pool.release_record(released);
        }
    }

    /// Tests: whether the MTP head holds a draft made ahead for `seat`, and the positions its cache follows.
    #[cfg(test)]
    pub(crate) fn mtp_seat_view(&self, seat: usize) -> Option<(bool, usize)> {
        let state = self.mtp.as_ref()?;
        Some((
            state.prefetched.get(seat)?.is_some(),
            state.seats.get(seat)?.len,
        ))
    }

    /// **The host's gate let `seat` go** (ABI 86): the MTP head's proposals made ahead, its record of the target's
    /// choices and its asking are dropped; its cache goes at the next pass that carries it
    /// (`HybridEngine::heads_let_go_at_pass`).
    pub(crate) fn mtp_let_go(&mut self, seat: usize) {
        if let Some(state) = self.mtp.as_mut() {
            if let Some(record) = state.selected.get_mut(seat) {
                record.clear();
            }
            if let Some(slot) = state.prefetched.get_mut(seat) {
                *slot = None;
            }
            if let Some(drafting) = state.drafting.get_mut(seat) {
                *drafting = false;
            }
        }
    }

    /// **Starts the head's cache for `seat` at `position`**, for a seat attached to a snapshot or
    /// imported from an image, whose positions below `position` were never run through this
    /// engine's passes: the head knows nothing before it and follows the seat from there. The head
    /// drafts once the next pass has given it a pending state; a draft only proposes.
    pub(crate) fn mtp_start_at(&mut self, seat: usize, position: usize) {
        self.mtp_reset(seat);
        if let Some(state) = self.mtp.as_mut()
            && let Some(own) = state.seats.get_mut(seat)
        {
            own.base = position;
            own.len = position;
        }
    }

    /// **The head's cache of `seat`, for a test**: its base, its valid length and the rows from
    /// `base` to `len` of the keys and of the values, as `f32`.
    #[cfg(test)]
    pub(crate) fn mtp_rows(&self, seat: usize) -> Option<(usize, usize, Vec<f32>, Vec<f32>)> {
        let own = self.mtp.as_ref()?.seats.get(seat)?;
        let kv = self.widths.kv();
        let rows = own.len.checked_sub(own.base)?;
        let read = |buffer: &MetalBuffer| -> Vec<f32> {
            buffer.as_bytes()[..rows * kv * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        };
        Some((
            own.base,
            own.len,
            read(own.keys.as_ref()?),
            read(own.values.as_ref()?),
        ))
    }

    /// **Poisons the head's cache of `seat` from physical row `row` on, for a test**: a draft that
    /// reads past the rows it should read draws a different proposal.
    #[cfg(test)]
    pub(crate) fn mtp_poison_from(&mut self, seat: usize, row: usize) {
        let kv = self.widths.kv();
        if let Some(own) = self
            .mtp
            .as_mut()
            .and_then(|state| state.seats.get_mut(seat))
        {
            for buffer in [own.keys.as_mut(), own.values.as_mut()]
                .into_iter()
                .flatten()
            {
                for word in buffer.as_bytes_mut()[row * kv * 4..].as_chunks_mut::<4>().0 {
                    *word = f32::NAN.to_le_bytes();
                }
            }
        }
    }

    /// Whether the head can draft for `seat` now: it knows the seat's history to its last position.
    pub(crate) fn mtp_can_draft(&self, seat: usize) -> bool {
        // a seat the gate let go is drafted for by no head (ABI 86)
        if self.drafting_let_go_of(seat) {
            return false;
        }
        let held = self.pool.held(seat);
        self.mtp
            .as_ref()
            .and_then(|state| state.seats.get(seat))
            .is_some_and(|own| {
                own.pending.is_some()
                    && own.verify_rows.is_none()
                    && held >= 1
                    && own.len + 1 == held
            })
    }

    /// **Ends a verify's tentative entries keeping `kept` rows**: the entries valid are those below
    /// the last fed position; its hidden state becomes the pending one.
    pub(crate) fn mtp_commit(&mut self, seat: usize, kept: usize) {
        let hidden = self.widths.hidden;
        if let Some(state) = self.mtp.as_mut()
            && let Some(own) = state.seats.get_mut(seat)
            && let Some((first, rows)) = own.verify_rows.take()
            && kept >= 1
            && rows.len() >= kept * hidden
        {
            own.len = first + kept - 1;
            own.pending = Some(rows[(kept - 1) * hidden..kept * hidden].to_vec());
        }
    }

    /// **Appends the head's keys and values for what a target pass over `runs` completed**, one
    /// command buffer for every run: `hp` holds the pass's post-norm hidden rows, row after row.
    /// With `verify` the entries are tentative and the pending state waits for the commit.
    pub(crate) fn mtp_follow(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        runs: &[FollowRun<'_>],
        hp: &MetalBuffer,
        verify: bool,
    ) -> AppleResult<()> {
        let hidden = self.widths.hidden;
        let kv = self.widths.kv();
        let window = self.pool.window();
        // The pairs: for each run, the pending pair then one per row but the last.
        struct Planned {
            seat: usize,
            position: usize,
            base: usize,
            pairs: usize,
            offset: usize,
        }
        let mut planned: Vec<Planned> = Vec::new();
        let mut hidden_rows: Vec<f32> = Vec::new();
        let mut pair_tokens: Vec<u32> = Vec::new();
        let mut positions: Vec<u32> = Vec::new();
        let post = hp.as_bytes();
        let row_of = |row: usize| -> AppleResult<Vec<f32>> {
            let bytes = post
                .get(row * hidden * 4..(row + 1) * hidden * 4)
                .ok_or(AppleRefusal::OutOfRange)?;
            Ok(bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect())
        };
        {
            let state = self.mtp.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            for run in runs {
                let own = state
                    .seats
                    .get_mut(run.seat)
                    .ok_or(AppleRefusal::OutOfRange)?;
                let count = run.tokens.len();
                if run.first == 0 {
                    own.len = 0;
                    own.base = 0;
                    own.pending = None;
                    own.verify_rows = None;
                }
                let pending = own.pending.take();
                // A seat the head was started at (`mtp_start_at`) has no pending pair: its first
                // pass begins at the position the cache begins.
                let started = pending.is_none() && own.base > 0 && own.len == run.first;
                // **Known history only**: the pending pair sits at the last fed position and the
                // cache holds everything below it; anything else is a seat the head lost.
                let known = if run.first == 0 {
                    own.len == 0
                } else {
                    started || (pending.is_some() && own.len + 1 == run.first)
                };
                if !known || run.first + count > window {
                    own.len = 0;
                    own.base = 0;
                    own.pending = None;
                    own.verify_rows = None;
                    continue;
                }
                let start = positions.len();
                let first_position = run.first - usize::from(pending.is_some());
                if let Some(pending) = pending {
                    hidden_rows.extend_from_slice(&pending);
                    pair_tokens.push(run.tokens[0]);
                    positions.push(narrow(
                        super::rotary_at(&self.ropes, run.seat, first_position),
                        "position",
                    )?);
                }
                for j in 0..count - 1 {
                    hidden_rows.extend(row_of(run.row + j)?);
                    pair_tokens.push(run.tokens[j + 1]);
                    positions.push(narrow(
                        super::rotary_at(&self.ropes, run.seat, run.first + j),
                        "position",
                    )?);
                }
                let pairs = positions.len() - start;
                planned.push(Planned {
                    seat: run.seat,
                    position: first_position,
                    base: own.base,
                    pairs,
                    offset: start,
                });
                if verify {
                    let mut rows = Vec::with_capacity(count * hidden);
                    for j in 0..count {
                        rows.extend(row_of(run.row + j)?);
                    }
                    own.verify_rows = Some((run.first, rows));
                } else {
                    own.pending = Some(row_of(run.row + count - 1)?);
                    own.len = run.first + count - 1;
                }
            }
        }
        let total = positions.len();
        if total == 0 {
            return Ok(());
        }
        // a seat started at a position (`mtp_start_at`) whose run is one token has no pair to append yet: it rides
        // nowhere, so a batch beside it is not refused for an empty append
        planned.retain(|item| item.pairs > 0);
        let widths = self.widths;
        let epsilon = self.epsilon;
        let rows = narrow(total, "pairs")?;
        let hidden_u = narrow(hidden, "width")?;
        let head_dim = narrow(widths.head_dim, "head width")?;
        let kv_heads = narrow(widths.kv_heads, "key-value heads")?;
        let query_rotary = RotaryShape::new(
            rows,
            kv_heads,
            head_dim,
            narrow(widths.rotary_dim, "rotary width")?,
            RotaryPairing::Split,
        )?;
        let table = floats(&query_rotary.table(self.rope_base, &positions)?);
        // Every seat's cache holds the rows the fill writes before any is taken: a cache the budget cannot grow refuses
        // the fill with nothing taken, and the caller forgets the seats.
        for item in &planned {
            self.mtp_cache_room(device, item.seat, item.position - item.base + item.pairs)?;
        }
        // The caches of every seat the fill appends to, taken out of the state for the batch.
        let mut caches: Vec<(MetalBuffer, MetalBuffer)> = Vec::new();
        for item in &planned {
            let state = self.mtp.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            let own = &mut state.seats[item.seat];
            let (Some(keys), Some(values)) = (own.keys.take(), own.values.take()) else {
                return Err(AppleRefusal::OutOfRange);
            };
            caches.push((keys, values));
        }
        let mut set: Vec<MetalBuffer> = Vec::new();
        for (keys, values) in caches.drain(..) {
            set.push(keys);
            set.push(values);
        }
        let cache_slots = set.len();
        let tokens_bytes: Vec<u8> = pair_tokens
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        let embedding_format = format_of(self.plan.embedding_kind)?;
        let gather = GatherShape::new(
            embedding_format,
            narrow(widths.vocabulary, "vocabulary")?,
            hidden_u,
            rows,
        )?
        .with_group_shift(self.embedding_group_shift)?;
        let hidden_bytes = floats(&hidden_rows);
        // Slots after the caches.
        const TOKENS: usize = 0;
        const ROTARY_TABLE: usize = 1;
        const HIDDEN_ROWS: usize = 2;
        const EMBEDDED: usize = 3;
        const E_NORMED: usize = 4;
        const H_NORMED: usize = 5;
        const JOINED: usize = 6;
        const PROJECTED: usize = 7;
        const NORMED: usize = 8;
        const KEYS: usize = 9;
        const VALUES: usize = 10;
        const KEYS_NORMED: usize = 11;
        const HALF: usize = 12;
        let sizes = [
            tokens_bytes.len(),
            table.len(),
            hidden_bytes.len(),
            total * hidden * 4,
            total * hidden * 4,
            total * hidden * 4,
            total * 2 * hidden * 4,
            total * hidden * 4,
            total * hidden * 4,
            total * kv * 4,
            total * kv * 4,
            total * kv * 4,
            total * 2 * hidden * 2,
        ];
        set.push(uploaded(device, &tokens_bytes)?);
        set.push(uploaded(device, &table)?);
        set.push(uploaded(device, &hidden_bytes)?);
        for size in &sizes[3..] {
            set.push(device.allocate((*size).max(4))?);
        }
        let base = cache_slots;
        let slot = |role: usize| base + role;
        let embedding_offset = self.weights_base
            + usize::try_from(self.plan.embedding_offset).map_err(|_| AppleRefusal::OutOfRange)?;
        let embedding = arena.view(embedding_offset, gather.table_bytes())?;
        let kv_u32 = narrow(kv, "key-value width")?;
        let outcome = (|| -> AppleResult<()> {
            let this: &Self = self;
            let state = this.mtp.as_ref().ok_or(AppleRefusal::OutOfRange)?;
            let weights = &state.weights;
            let kernels = &this.kernels;
            let norm_hidden = RmsNormShape::new(rows, hidden_u, epsilon)?;
            let norm_keys = RmsNormShape::new(rows * kv_heads, head_dim, epsilon)?;
            let (enorm, hnorm, attn_norm, k_norm) = (
                weights.vector(weights.enorm, hidden)?,
                weights.vector(weights.hnorm, hidden)?,
                weights.vector(weights.attn_norm, hidden)?,
                weights.vector(weights.k_norm, widths.head_dim)?,
            );
            let mut batch = device.batch(&mut set)?;
            batch.encode(move |set| {
                let ([tokens], [out]) = set.slots([slot(TOKENS)], [slot(EMBEDDED)])?;
                kernels.gather_rows_f32(gather, embedding, tokens, out)
            })?;
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([slot(EMBEDDED)], [slot(E_NORMED)])?;
                kernels.rms_norm_f32(norm_hidden, input, enorm, out)
            })?;
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([slot(HIDDEN_ROWS)], [slot(H_NORMED)])?;
                kernels.rms_norm_f32(norm_hidden, input, hnorm, out)
            })?;
            batch.encode(move |set| {
                let ([e, h], [out]) =
                    set.slots([slot(E_NORMED), slot(H_NORMED)], [slot(JOINED)])?;
                kernels.concat_rows_f32(rows, hidden_u, e, h, out)
            })?;
            let eh = weights.eh_proj;
            this.encode_product_view(
                &mut batch,
                weights.view(eh)?,
                eh.format,
                (eh.rows, eh.columns, 0),
                rows,
                slot(JOINED),
                slot(PROJECTED),
                slot(HALF),
                true,
            )?;
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([slot(PROJECTED)], [slot(NORMED)])?;
                kernels.rms_norm_f32(norm_hidden, input, attn_norm, out)
            })?;
            for (plane, output) in [(weights.key, slot(KEYS)), (weights.value, slot(VALUES))] {
                this.encode_product_view(
                    &mut batch,
                    weights.view(plane)?,
                    plane.format,
                    (plane.rows, plane.columns, 0),
                    rows,
                    slot(NORMED),
                    output,
                    slot(HALF),
                    true,
                )?;
            }
            batch.encode(move |set| {
                let ([input], [out]) = set.slots([slot(KEYS)], [slot(KEYS_NORMED)])?;
                kernels.rms_norm_f32(norm_keys, input, k_norm, out)
            })?;
            batch.encode(move |set| {
                let ([table], [values]) = set.slots([slot(ROTARY_TABLE)], [slot(KEYS_NORMED)])?;
                kernels.rotary_f32(query_rotary, values, table)
            })?;
            for (index, item) in planned.iter().enumerate() {
                let append = AppendShape::new(
                    kv_u32,
                    narrow(item.position - item.base, "position")?,
                    narrow(item.pairs, "pairs")?,
                )?;
                let (at, length) = (item.offset * kv * 4, item.pairs * kv * 4);
                for (source, cache) in [
                    (slot(KEYS_NORMED), 2 * index),
                    (slot(VALUES), 2 * index + 1),
                ] {
                    batch.encode(move |set| {
                        let ([source], [cache]) = set.slots([source], [cache])?;
                        let source = MetalView::new(source, at, length)?;
                        kernels.kv_append_f32(append, source, cache)
                    })?;
                }
            }
            batch.finish()?;
            Ok(())
        })();
        // The caches go back to their seats, appended to or not.
        let mut returned = set.into_iter();
        let state = self.mtp.as_mut().ok_or(AppleRefusal::OutOfRange)?;
        for item in &planned {
            if let (Some(keys), Some(values)) = (returned.next(), returned.next()) {
                state.seats[item.seat].keys = Some(keys);
                state.seats[item.seat].values = Some(values);
            }
        }
        if outcome.is_err() {
            for item in &planned {
                let own = &mut state.seats[item.seat];
                own.len = 0;
                own.base = 0;
                own.pending = None;
                own.verify_rows = None;
            }
        } else if !verify {
            for item in &planned {
                state.seats[item.seat].len = item.position + item.pairs;
            }
        }
        outcome
    }

    /// **Drafts up to `depth` tokens for `seat`** following `last_token`, the committed token at the
    /// seat's next position, and in the same pass for every other seat that has been drafting and
    /// whose next anchor its last pass already chose, so a round of concurrent requests reads the
    /// head's weights once a depth rather than once a request. A draft made ahead is answered when
    /// its seat asks for the same position and anchor.
    pub(crate) fn mtp_draft(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        seat: usize,
        last_token: u32,
        depth: usize,
    ) -> AppleResult<Vec<u32>> {
        // a seat the gate let go asks nothing and is answered no proposal (ABI 86)
        if self.drafting_let_go_of(seat) {
            return Ok(Vec::new());
        }
        if !self.mtp_can_draft(seat) {
            return Err(AppleRefusal::NotComputed(
                "the MTP head does not know this seat's history".to_owned(),
            ));
        }
        let window = self.pool.window();
        let position = self.pool.held(seat);
        let depth = depth.min(window.saturating_sub(position - 1));
        if depth == 0 {
            return Ok(Vec::new());
        }
        let seats = self.pool.seats();
        {
            let state = self.mtp.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            state.drafting[seat] = true;
            state.quiet[seat] = 0;
            if let Some((at, token, tokens)) = state.prefetched[seat].take()
                && at == position
                && token == last_token
                && tokens.len() >= depth
            {
                return Ok(tokens);
            }
        }
        let mut requests = vec![(seat, last_token)];
        for other in 0..seats {
            if requests.len() >= MOST_SEATS {
                break;
            }
            if other == seat || !self.mtp_can_draft(other) {
                continue;
            }
            let held = self.pool.held(other);
            let fits = held >= 1 && held - 1 + depth <= window;
            let Some(state) = self.mtp.as_mut() else {
                break;
            };
            if !state.drafting[other] || !fits {
                continue;
            }
            state.quiet[other] += 1;
            if state.quiet[other] > QUIET_ROUNDS {
                state.drafting[other] = false;
                continue;
            }
            let predicted = state.selected[other]
                .iter()
                .find(|(at, _)| *at + 1 == held)
                .map(|(_, token)| *token);
            let already = state.prefetched[other]
                .as_ref()
                .is_some_and(|(at, token, tokens)| {
                    Some(*token) == predicted && *at == held && tokens.len() >= depth
                });
            if let (Some(token), false) = (predicted, already)
                && (token as usize) < self.widths.vocabulary
            {
                requests.push((other, token));
            }
        }
        let proposals = self.mtp_draft_rows(device, arena, &requests, depth)?;
        let mut answers = proposals.into_iter();
        let mine = answers.next().unwrap_or_default();
        for (&(other, token), tokens) in requests.iter().skip(1).zip(answers) {
            let at = self.pool.held(other);
            if let Some(state) = self.mtp.as_mut() {
                state.prefetched[other] = Some((at, token, tokens));
            }
        }
        Ok(mine)
    }

    /// **Notes what the target chose after each row of a pass**, per seat, replacing the seat's
    /// last record (see [`MtpState::selected`]).
    pub(super) fn mtp_note_selected(&mut self, chosen: &[(usize, Vec<(usize, u32)>)]) {
        let Some(state) = self.mtp.as_mut() else {
            return;
        };
        for (seat, record) in chosen {
            if let Some(slot) = state.selected.get_mut(*seat) {
                slot.clone_from(record);
            }
        }
    }

    /// **Drafts `depth` tokens for each of `requests` (`(seat, committed token)`) in one command
    /// buffer**: the head runs `depth` times over one row a seat, each depth's greedy pick the next
    /// depth's token and its post-norm output the next depth's hidden state. Every row is the row
    /// that seat alone would give (the products are row-independent). The seats are not changed;
    /// the head's tentative entries past its committed ones are overwritten by the next fill.
    pub(crate) fn mtp_draft_rows(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        requests: &[(usize, u32)],
        depth: usize,
    ) -> AppleResult<Vec<Vec<u32>>> {
        if requests.is_empty() || depth == 0 {
            return Ok(vec![Vec::new(); requests.len()]);
        }
        // **A seat whose cache the budget cannot grow for the draft proposes nothing** (the memory contract's C2: a seat
        // that finds no room does not draft, never a fence); the others draft as they would alone
        let mut roomy = Vec::with_capacity(requests.len());
        for &(seat, token) in requests {
            let first = self.pool.held(seat).saturating_sub(1);
            let base = self
                .mtp
                .as_ref()
                .and_then(|state| state.seats.get(seat))
                .map_or(0, |own| own.base);
            // a seat whose lost cache made it forget its history drafts nothing either, so it never refuses the others
            let room = self
                .mtp_cache_room(device, seat, (first + depth).saturating_sub(base))
                .is_ok()
                && self.mtp_can_draft(seat);
            roomy.push(room.then_some((seat, token)));
        }
        let drafted: Vec<(usize, u32)> = roomy.iter().flatten().copied().collect();
        let mut proposals = if drafted.is_empty() {
            Vec::new()
        } else {
            self.mtp_draft_rows_with_room(device, arena, &drafted, depth)?
        }
        .into_iter();
        Ok(roomy
            .into_iter()
            .map(|request| request.and_then(|_| proposals.next()).unwrap_or_default())
            .collect())
    }

    /// [`Self::mtp_draft_rows`] over seats whose caches hold the draft's rows.
    fn mtp_draft_rows_with_room(
        &mut self,
        device: &MetalDevice,
        arena: &ArenaView<'_>,
        requests: &[(usize, u32)],
        depth: usize,
    ) -> AppleResult<Vec<Vec<u32>>> {
        let rows = requests.len();
        if rows == 0 || depth == 0 {
            return Ok(vec![Vec::new(); rows]);
        }
        let widths = self.widths;
        let window = self.pool.window();
        let kv = widths.kv();
        let hidden = widths.hidden;
        let epsilon = self.epsilon;
        let hidden_u = narrow(hidden, "width")?;
        let head_dim = narrow(widths.head_dim, "head width")?;
        let query_heads = narrow(widths.query_heads, "query heads")?;
        let kv_heads = narrow(widths.kv_heads, "key-value heads")?;
        let rotary_dim = narrow(widths.rotary_dim, "rotary width")?;
        let rows_u = narrow(rows, "seats")?;
        let query_row = widths.query_heads * widths.head_dim;
        // Where each seat's draft starts, its head caches and its pending hidden state.
        let mut firsts = Vec::with_capacity(rows);
        let mut shifts: Vec<usize> = Vec::with_capacity(rows);
        let mut bases: Vec<usize> = Vec::with_capacity(rows);
        let mut pending_rows: Vec<f32> = Vec::with_capacity(rows * hidden);
        let mut first_tokens: Vec<u8> = Vec::with_capacity(rows * 4);
        let mut set: Vec<MetalBuffer> = Vec::with_capacity(2 * rows);
        for &(seat, token) in requests {
            if !self.mtp_can_draft(seat) {
                return Err(AppleRefusal::NotComputed(
                    "the MTP head does not know this seat's history".to_owned(),
                ));
            }
            if token as usize >= widths.vocabulary {
                return Err(AppleRefusal::NotComputed(format!(
                    "token {token} is outside a {}-token vocabulary",
                    widths.vocabulary
                )));
            }
            let first = self.pool.held(seat) - 1;
            if first + depth > window {
                return Err(AppleRefusal::NotComputed(
                    "the draft is longer than the head's window".to_owned(),
                ));
            }
            firsts.push(first);
            shifts.push(self.rotary_position(seat, first) - first);
            first_tokens.extend_from_slice(&token.to_le_bytes());
            let state = self.mtp.as_mut().ok_or(AppleRefusal::OutOfRange)?;
            let own = &mut state.seats[seat];
            bases.push(own.base);
            pending_rows.extend_from_slice(own.pending.as_ref().ok_or(AppleRefusal::OutOfRange)?);
            let (Some(keys), Some(values)) = (own.keys.take(), own.values.take()) else {
                return Err(AppleRefusal::OutOfRange);
            };
            set.push(keys);
            set.push(values);
        }
        // One rotary table over every depth: rows of this depth's positions, depth after depth.
        let mut table: Vec<u8> = Vec::new();
        let table_shape =
            RotaryShape::new(rows_u, kv_heads, head_dim, rotary_dim, RotaryPairing::Split)?;
        for d in 0..depth {
            let positions: Vec<u32> = firsts
                .iter()
                .zip(&shifts)
                .map(|(first, shift)| narrow(first + shift + d, "position"))
                .collect::<AppleResult<_>>()?;
            table.extend(floats(&table_shape.table(self.rope_base, &positions)?));
        }
        let table_row = table.len() / depth;
        let query_rotary = RotaryShape::new(
            rows_u,
            query_heads,
            head_dim,
            rotary_dim,
            RotaryPairing::Split,
        )?;
        let key_rotary = table_shape;
        let embedding_format = format_of(self.plan.embedding_kind)?;
        let gather = GatherShape::new(
            embedding_format,
            narrow(widths.vocabulary, "vocabulary")?,
            hidden_u,
            rows_u,
        )?
        .with_group_shift(self.embedding_group_shift)?;
        let embedding_offset = self.weights_base
            + usize::try_from(self.plan.embedding_offset).map_err(|_| AppleRefusal::OutOfRange)?;
        let embedding = arena.view(embedding_offset, gather.table_bytes())?;
        // The set: the caches, two a seat, then these roles.
        const PENDING: usize = 0;
        const ROTARY_TABLE: usize = 1;
        const E: usize = 2;
        const E_NORMED: usize = 3;
        const H_NORMED: usize = 4;
        const JOINED: usize = 5;
        const X: usize = 6;
        const NORMED: usize = 7;
        const QUERY_PROJECTION: usize = 8;
        const KEY: usize = 9;
        const VALUE: usize = 10;
        const QUERY: usize = 11;
        const KEY_NORMED: usize = 12;
        const ATTENDED: usize = 13;
        const OUT: usize = 14;
        const X1: usize = 15;
        const NORMED2: usize = 16;
        const GATE: usize = 17;
        const UP: usize = 18;
        const ACTIVATED: usize = 19;
        const DOWN: usize = 20;
        const X2: usize = 21;
        const LOGITS: usize = 22;
        const HALF: usize = 23;
        const TOKENS: usize = 24; // depth + 1 slots of one token a seat
        let outputs_at = TOKENS + depth + 1; // depth post-norm hidden slots of one row a seat
        let base = 2 * rows;
        // the draft chain computes the whole head: a pruned draft vocabulary lost speed on the 27B
        // (evidence/TF-P02-096/s4a-mtp/README.md), so the width is the head's
        let draft_rows = widths.vocabulary;
        set.push(uploaded(device, &floats(&pending_rows))?);
        set.push(uploaded(device, &table)?);
        // E .. LOGITS, in role order.
        for elements in [
            hidden,              // E
            hidden,              // E_NORMED
            hidden,              // H_NORMED
            2 * hidden,          // JOINED
            hidden,              // X
            hidden,              // NORMED
            widths.query_rows(), // QUERY_PROJECTION
            kv,                  // KEY
            kv,                  // VALUE
            query_row,           // QUERY
            kv,                  // KEY_NORMED
            query_row,           // ATTENDED
            hidden,              // OUT
            hidden,              // X1
            hidden,              // NORMED2
            widths.feed_forward, // GATE
            widths.feed_forward, // UP
            widths.feed_forward, // ACTIVATED
            hidden,              // DOWN
            hidden,              // X2
            widths.vocabulary,   // LOGITS
        ] {
            set.push(device.allocate((rows * elements * 4).max(4))?);
        }
        // HALF: the half copy of the widest input any product of the head reads.
        set.push(device.allocate((rows * widths.feed_forward.max(2 * hidden) * 2).max(4))?);
        set.push(uploaded(device, &first_tokens)?);
        for _ in 0..depth {
            set.push(device.allocate((rows * 4).max(4))?);
        }
        for _ in 0..depth {
            set.push(device.allocate((rows * hidden * 4).max(4))?);
        }
        // The rows each depth's pick reads: every row of the head's logits, in order.
        let picked_rows = outputs_at + depth;
        set.push(uploaded(
            device,
            &(0..narrow(rows, "rows")?)
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>(),
        )?);
        let slot = |role: usize| base + role;
        let outcome = (|| -> AppleResult<Vec<Vec<u32>>> {
            let this: &Self = self;
            let state = this.mtp.as_ref().ok_or(AppleRefusal::OutOfRange)?;
            let weights = &state.weights;
            let kernels = &this.kernels;
            let norm_hidden = RmsNormShape::new(rows_u, hidden_u, epsilon)?;
            let norm_query = RmsNormShape::new(rows_u * query_heads, head_dim, epsilon)?
                .with_input_stride(if widths.gated { 2 * head_dim } else { head_dim })?;
            let norm_key = RmsNormShape::new(rows_u * kv_heads, head_dim, epsilon)?;
            let gate_shape = GateShape::new(query_heads, head_dim, 2 * head_dim)?;
            let residual = ElementwiseShape::new(narrow(rows * hidden, "rows")?)?;
            let activation = ElementwiseShape::new(narrow(rows * widths.feed_forward, "rows")?)?;
            let pick = PickShape::new(
                rows_u,
                narrow(draft_rows, "draft vocabulary")?,
                PickRecord::Token,
            )?;
            let (enorm, hnorm, attn_norm, q_norm, k_norm, post_norm, head_norm) = (
                weights.vector(weights.enorm, hidden)?,
                weights.vector(weights.hnorm, hidden)?,
                weights.vector(weights.attn_norm, hidden)?,
                weights.vector(weights.q_norm, widths.head_dim)?,
                weights.vector(weights.k_norm, widths.head_dim)?,
                weights.vector(weights.post_norm, hidden)?,
                weights.vector(weights.head_norm, hidden)?,
            );
            let mut batch = device.batch_with(&mut set, true)?;
            let scale = (widths.head_dim as f32).sqrt().recip();
            let kv_row = kv * 4;
            let query_row_bytes = query_row * 4;
            let projection_row = widths.query_rows() * 4;
            let logits_row = draft_rows * 4;
            for d in 0..depth {
                let hidden_in = if d == 0 {
                    slot(PENDING)
                } else {
                    slot(outputs_at + d - 1)
                };
                let token_in = slot(TOKENS + d);
                let token_out = slot(TOKENS + d + 1);
                let table_at = d * table_row;
                batch.encode(move |set| {
                    let ([tokens], [out]) = set.slots([token_in], [slot(E)])?;
                    kernels.gather_rows_f32(gather, embedding, tokens, out)
                })?;
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(E)], [slot(E_NORMED)])?;
                    kernels.rms_norm_f32(norm_hidden, input, enorm, out)
                })?;
                batch.encode_unordered(move |set| {
                    let ([input], [out]) = set.slots([hidden_in], [slot(H_NORMED)])?;
                    kernels.rms_norm_f32(norm_hidden, input, hnorm, out)
                })?;
                batch.encode(move |set| {
                    let ([e, h], [out]) =
                        set.slots([slot(E_NORMED), slot(H_NORMED)], [slot(JOINED)])?;
                    kernels.concat_rows_f32(rows_u, hidden_u, e, h, out)
                })?;
                let eh = weights.eh_proj;
                this.encode_product_view(
                    &mut batch,
                    weights.view(eh)?,
                    eh.format,
                    (eh.rows, eh.columns, 0),
                    rows_u,
                    slot(JOINED),
                    slot(X),
                    slot(HALF),
                    true,
                )?;
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(X)], [slot(NORMED)])?;
                    kernels.rms_norm_f32(norm_hidden, input, attn_norm, out)
                })?;
                for (index, (plane, output)) in [
                    (weights.query, slot(QUERY_PROJECTION)),
                    (weights.key, slot(KEY)),
                    (weights.value, slot(VALUE)),
                ]
                .into_iter()
                .enumerate()
                {
                    this.encode_product_view(
                        &mut batch,
                        weights.view(plane)?,
                        plane.format,
                        (plane.rows, plane.columns, 0),
                        rows_u,
                        slot(NORMED),
                        output,
                        slot(HALF),
                        index == 0,
                    )?;
                }
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(QUERY_PROJECTION)], [slot(QUERY)])?;
                    kernels.rms_norm_f32(norm_query, input, q_norm, out)
                })?;
                batch.encode_unordered(move |set| {
                    let ([input], [out]) = set.slots([slot(KEY)], [slot(KEY_NORMED)])?;
                    kernels.rms_norm_f32(norm_key, input, k_norm, out)
                })?;
                batch.encode(move |set| {
                    let ([table], [values]) = set.slots([slot(ROTARY_TABLE)], [slot(QUERY)])?;
                    let table = MetalView::new(table, table_at, table_row)?;
                    kernels.rotary_f32(query_rotary, values, table)
                })?;
                batch.encode_unordered(move |set| {
                    let ([table], [values]) =
                        set.slots([slot(ROTARY_TABLE)], [slot(KEY_NORMED)])?;
                    let table = MetalView::new(table, table_at, table_row)?;
                    kernels.rotary_f32(key_rotary, values, table)
                })?;
                // The seats' appends, attention and gates are independent of one another.
                let mut first_dispatch = true;
                for (row, &first) in firsts.iter().enumerate() {
                    let append = AppendShape::new(
                        narrow(kv, "key-value width")?,
                        narrow(first + d - bases[row], "position")?,
                        1,
                    )?;
                    for (source, cache) in [(slot(KEY_NORMED), 2 * row), (slot(VALUE), 2 * row + 1)]
                    {
                        encode_grouped!(batch, first_dispatch, |set| {
                            let ([source], [cache]) = set.slots([source], [cache])?;
                            let source = MetalView::new(source, row * kv_row, kv_row)?;
                            kernels.kv_append_f32(append, source, cache)
                        });
                    }
                }
                let mut first_dispatch = true;
                for (row, &first) in firsts.iter().enumerate() {
                    let attention = AttentionShape::new(
                        query_heads,
                        kv_heads,
                        head_dim,
                        1,
                        narrow(first + d - bases[row], "position")?,
                        scale,
                    )?;
                    encode_grouped!(batch, first_dispatch, |set| {
                        let ([query, keys, values], [out]) =
                            set.slots([slot(QUERY), 2 * row, 2 * row + 1], [slot(ATTENDED)])?;
                        let query = MetalView::new(query, row * query_row_bytes, query_row_bytes)?;
                        let out = MetalViewMut::new(out, row * query_row_bytes, query_row_bytes)?;
                        kernels.attention_f32(attention, query, keys, values, out)
                    });
                }
                if widths.gated {
                    let mut first_dispatch = true;
                    for row in 0..rows {
                        encode_grouped!(batch, first_dispatch, |set| {
                            let ([projection], [values]) =
                                set.slots([slot(QUERY_PROJECTION)], [slot(ATTENDED)])?;
                            let gates = MetalView::new(
                                projection,
                                row * projection_row + widths.head_dim * 4,
                                gate_shape.gate_bytes(),
                            )?;
                            let values =
                                MetalViewMut::new(values, row * query_row_bytes, query_row_bytes)?;
                            kernels.sigmoid_gate_f32(gate_shape, gates, values)
                        });
                    }
                }
                this.encode_product_view(
                    &mut batch,
                    weights.view(weights.output)?,
                    weights.output.format,
                    (weights.output.rows, weights.output.columns, 0),
                    rows_u,
                    slot(ATTENDED),
                    slot(OUT),
                    slot(HALF),
                    true,
                )?;
                batch.encode(move |set| {
                    let ([left, right], [out]) = set.slots([slot(X), slot(OUT)], [slot(X1)])?;
                    kernels.residual_add_f32(residual, left, right, out)
                })?;
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(X1)], [slot(NORMED2)])?;
                    kernels.rms_norm_f32(norm_hidden, input, post_norm, out)
                })?;
                for (index, (plane, output)) in [(weights.gate, slot(GATE)), (weights.up, slot(UP))]
                    .into_iter()
                    .enumerate()
                {
                    this.encode_product_view(
                        &mut batch,
                        weights.view(plane)?,
                        plane.format,
                        (plane.rows, plane.columns, 0),
                        rows_u,
                        slot(NORMED2),
                        output,
                        slot(HALF),
                        index == 0,
                    )?;
                }
                batch.encode(move |set| {
                    let ([gate, up], [out]) =
                        set.slots([slot(GATE), slot(UP)], [slot(ACTIVATED)])?;
                    kernels.gated_silu_f32(activation, gate, up, out)
                })?;
                this.encode_product_view(
                    &mut batch,
                    weights.view(weights.down)?,
                    weights.down.format,
                    (weights.down.rows, weights.down.columns, 0),
                    rows_u,
                    slot(ACTIVATED),
                    slot(DOWN),
                    slot(HALF),
                    true,
                )?;
                batch.encode(move |set| {
                    let ([left, right], [out]) = set.slots([slot(X1), slot(DOWN)], [slot(X2)])?;
                    kernels.residual_add_f32(residual, left, right, out)
                })?;
                let post = slot(outputs_at + d);
                batch.encode(move |set| {
                    let ([input], [out]) = set.slots([slot(X2)], [post])?;
                    kernels.rms_norm_f32(norm_hidden, input, head_norm, out)
                })?;
                this.encode_product(
                    &mut batch,
                    (arena, crate::engine::LayerSource::Arena),
                    this.plan.head,
                    draft_rows,
                    rows_u,
                    post,
                    slot(LOGITS),
                    slot(HALF),
                    true,
                )?;
                // Each row's next token is its greedy pick (`GreedyPickRepr::of_row`); a row of
                // nothing but NaN names no token, and the host cuts the draft there.
                batch.encode(move |set| {
                    let ([logits, indices], [out]) =
                        set.slots([slot(LOGITS), slot(picked_rows)], [token_out])?;
                    let logits = MetalView::new(logits, 0, rows * logits_row)?;
                    kernels.picks.pick_rows_f32(pick, logits, indices, out)
                })?;
            }
            batch.finish()?;
            let mut drafted = vec![Vec::with_capacity(depth); rows];
            let mut ended = vec![false; rows];
            for d in 0..depth {
                let bytes = set[slot(TOKENS + d + 1)].as_bytes();
                for ((tokens, word), ended) in drafted
                    .iter_mut()
                    .zip(bytes.as_chunks::<4>().0)
                    .zip(ended.iter_mut())
                {
                    // A depth whose logits held no number names no token: the draft ends there.
                    let token = u32::from_le_bytes(*word);
                    *ended |= token == GreedyPickRepr::NONE_TOKEN;
                    if !*ended {
                        tokens.push(token);
                    }
                }
            }
            Ok(drafted)
        })();
        let mut returned = set.into_iter();
        if let Some(state) = self.mtp.as_mut() {
            for &(seat, _) in requests {
                if let (Some(keys), Some(values)) = (returned.next(), returned.next()) {
                    state.seats[seat].keys = Some(keys);
                    state.seats[seat].values = Some(values);
                }
            }
        }
        outcome
    }
}
