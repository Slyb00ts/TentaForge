// =============================================================================
// File: stream/dflash.rs
// Description: The DFlash 2 drafter of NVIDIA's `Stream` engine (RadixArk's drafter of Qwen4-35B-A3B, TF-P02-140): the
//              shared drafter of the dense program (`dense::LayeredDrafter`, its contexts on the shared plan's rings, its
//              convolutions and its selector) as a child of the stream program: its taps captured inside every pass
//              and its recorded graphs, its appends queued behind the pass, its draft over the program's own word
//              table and `Q8_0` head, the selector's paths walked on the host.
// Example: engine.attach_shared_drafter(&shape, &image)?; let drafted = engine.stream_draft(seat, position, anchor, 7)?;
// =============================================================================

//! **Its taps.** Tap `k` of the drafter's `target_layers` (19, 23, 27, 31, 35) is layer `k + 1`'s attention read: the
//! gated residual's mixed rows that layer's mixer takes (`b.x` after the layer's `read`, SGLang's capture), copied by
//! [`LayeredDrafter::capture`] where the pass's launches stand, so a decode pass's recorded graph carries the copies and a
//! replay captures what a plain pass does. A wide pass (a chunk run's) captures its rows whole: the drafter's capture
//! holds [`drafter_rows`] rows, the widest pass the engine runs, so a prompt's append is the same rows in the same slot's
//! half taps whether its chunks ran alone or as one wide pass (the append's products are a row's own bits at every row
//! count, the dense drafter's rule).
//!
//! **Its draft.** The block is the anchor then the drafter's mask tokens, each row the program's own embedding (the word
//! table's `Q8_0` row decoded on the host, one branch); the drafter's layers run on the card
//! ([`LayeredDrafter::queue_draft_layers`]: each layer's two-tap convolutions, its causal paged attention over the seat's
//! ring under the layer's radius); its proposal rows are normed by the drafter's output norm, quantised as the program's
//! head reads its rows, and run through the program's `Q8_0` head; the selector projects them and its kernel keeps the
//! sixteen largest logits of each, and the host walks the paths from the anchor (`tenta_pool_runtime::selector`,
//! every backend's one walk). A proposal is a function of its seat's context and its block alone: a pass of several seats answers
//! each seat's draft alone.

use std::sync::Arc;

use crate::driver::{Arg, DeviceBuffer};
use crate::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineError, StepRow, fail, held};
use crate::row_staging::RowStaging;
use tenta_execution_artifact::DFlashShape;
use tenta_pool_runtime::draft_contexts::{DRAFT_REQUESTS, DraftPlan};

use super::{NvidiaStreamEngine, R, STREAM_WIDE_ROWS};
use crate::dense::LayeredDrafter;

/// **The rows a drafter beside the stream program captures and appends at once**: the widest pass the engine runs (a
/// chunk run's wide pass), at least the floor's `max_rows`.
#[must_use]
pub(crate) const fn drafter_rows(max_rows: usize) -> usize {
    if STREAM_WIDE_ROWS > max_rows {
        STREAM_WIDE_ROWS
    } else {
        max_rows
    }
}

/// **The step this engine's draft pass rounds a context's first position up to** (`DraftContexts::reads_from_base`; the dense
/// program's is one): zero, so a request that begins behind a cached prefix drafts with the shared drafter only once it has
/// written a whole window, as before 2026-12-25. With one, Qwen4-35B-A3B on one RTX 3090 drafts from the first rows of a chat's
/// second turn, 172 to 271 against 117 to 150 tokens a second, but a request whose first draft loses its second token is held
/// undrafted by its own acceptance, two trials, and first turns lost up to a quarter
/// (`evidence/TF-P02-104/a-request-starts-its-drafter-20261225.md`). The row is one when the gate reads such an opening beside
/// what the requests before it accepted.
const CONTEXT_BASE_STEP: usize = 0;

/// **The bytes of the head's activations of a draft pass's proposal rows** (`Q8_0` codes and their `f32` scales),
/// `[codes, scales]`: what the stream program adds to the drafter's own allocations.
const fn head_activation_bytes(shape_model_dim: usize, block: usize) -> [usize; 2] {
    let rows = DRAFT_REQUESTS * (block - 1);
    [rows * shape_model_dim, rows * shape_model_dim / 32 * 4]
}

/// **The device bytes a shared DFlash 2 drafter takes beside the `Stream` program**: the drafter's own allocations
/// (`dense::drafter_allocations`, for [`drafter_rows`] rows over `seats` seats and a `window`, its contexts left out
/// where `contexts_in_p`) and the head's activations of its proposal rows, at what the card's allocations take. `None`
/// for a shape the layout refuses.
#[must_use]
pub(crate) fn stream_drafter_device_bytes(
    shape: &DFlashShape,
    (seats, rows, window): (usize, usize, usize),
    integrated: bool,
    contexts_in_p: bool,
) -> Option<u64> {
    let mut sizes = crate::dense::drafter_allocations(
        shape,
        crate::dense::DrafterProducts::Q8,
        (seats, drafter_rows(rows), window),
        (0, 1),
        contexts_in_p,
    )
    .ok()?;
    sizes.extend(
        head_activation_bytes(shape.model_dim, shape.block_size)
            .into_iter()
            .map(|bytes| bytes as u64),
    );
    // the drafter's own staging of its appends' uploads: two pinned regions, the process's host memory a one-memory
    // device charges inside its one budget
    let region = crate::row_staging::region_bytes(
        drafter_rows(rows),
        window.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize),
        1,
    ) as u64;
    sizes.extend([region, region]);
    // (the rotary tables are mapped host memory, [`crate::dense::drafter_table_bytes`]: their registration's page
    // tables)
    Some(
        held::held_bytes(sizes, integrated)
            + crate::dense::drafter_table_registration_bytes(shape, window, integrated),
    )
}

/// **The drafter of a stream program**: the shared drafter, its own staging of the appends' uploads, and the head's
/// activations of its proposal rows.
pub(crate) struct StreamDrafter {
    pub(crate) drafter: LayeredDrafter,
    staging: RowStaging,
    head_codes: DeviceBuffer,
    head_scale: DeviceBuffer,
}

impl NvidiaStreamEngine {
    /// **Attaches a shared DFlash 2 drafter** (`draft_contexts::shared_drafter_shape`, a selector and every layer
    /// sliding): its width, vocabulary and taps checked against the program's (the highest tap's next layer is one of the
    /// program's), the drafter before it given up, the new one cut for the engine's seats, its widest pass and its
    /// window, its contexts drawn on the card's ledger where the engine joined it. The recorded decode graphs are dropped
    /// (they record no capture).
    ///
    /// # Errors
    /// A drafter this program does not draft beside (by name), or a driver refusal.
    pub(crate) fn attach_shared_drafter(&mut self, shape: &DFlashShape, image: &[u8]) -> R<()> {
        let e = &self.shape.engine;
        let Some(head) = self
            .head
            .as_ref()
            .filter(|_| self.shape.first_stage() && self.shape.last_stage())
        else {
            return Err(EngineError(
                "a span by layers drafts with no drafter: the drafter reads the whole program"
                    .into(),
            ));
        };
        if shape.selector.is_none() || !shape.every_layer_slides() {
            return Err(EngineError(
                "the stream engine drafts with a DFlash 2 drafter whose every layer slides and that selects its paths"
                    .into(),
            ));
        }
        if shape.model_dim != e.hidden as usize
            || shape.vocabulary != e.vocabulary
            || head.n != e.vocabulary
            || head.k != e.hidden
            || shape
                .target_layers
                .iter()
                .any(|layer| *layer as usize + 1 >= self.layers.len())
        {
            return Err(EngineError(
                "the drafter's width, vocabulary or taps are not this stream program's (a tap is the next layer's read)"
                    .into(),
            ));
        }
        // the old drafter stands until the new one is whole (`replace_whole`, the review of 4c2748e3a, its H1)
        let card = Arc::clone(&self._card);
        let rows = drafter_rows(self.limits.max_rows);
        let window = self.limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        // a replacement holds both drafters while the new one is built: admitted before any effect
        if self.drafter.is_some() {
            let new_bytes = stream_drafter_device_bytes(
                shape,
                (self.limits.seats, self.limits.max_rows, window),
                card.info().integrated,
                self.ledger.is_some(),
            )
            .ok_or_else(|| EngineError("the drafter's layout refuses its shape".into()))?;
            crate::dense::replacement_fits(
                true,
                new_bytes,
                crate::dense::replacement_room(&card, self.ledger.as_ref())?,
            )?;
        }
        let built: R<Box<StreamDrafter>> = (|| {
            let mut drafter = LayeredDrafter::new(
                &card,
                shape,
                (image, crate::dense::DrafterProducts::Q8),
                (self.limits.seats, rows, window),
                (0, 1),
            )?;
            drafter.contexts_mut().reads_from_base(CONTEXT_BASE_STEP);
            drafter.draw_contexts_on(&card, self.ledger.as_ref())?;
            let [codes, scales] = head_activation_bytes(shape.model_dim, shape.block_size);
            let staging = RowStaging::new(
                &card,
                crate::row_staging::region_bytes(rows, self.limits.max_blocks, 1),
            )
            .map_err(fail)?;
            Ok(Box::new(StreamDrafter {
                drafter,
                staging,
                head_codes: held::drafter_alloc(&card, codes)?,
                head_scale: held::drafter_alloc(&card, scales)?,
            }))
        })();
        let (graphs, verify_graphs) = (&mut self.graph_set, &mut self.verify_graphs);
        crate::dense::replace_whole(
            built,
            || {
                graphs.clear();
                verify_graphs.clear();
            },
            &mut self.drafter,
        )
    }

    /// Gives up the drafter (its seats' contexts with it); the recorded graphs, which capture its taps, are dropped.
    pub(crate) fn detach_shared_drafter(&mut self) {
        if self.drafter.take().is_some() {
            self.graph_set.clear();
            self.verify_graphs.clear();
        }
    }

    /// The attached drafter.
    pub(crate) fn shared_drafter(&self) -> Option<&LayeredDrafter> {
        self.drafter.as_deref().map(|child| &child.drafter)
    }

    /// The attached drafter, to change.
    pub(crate) fn shared_drafter_mut(&mut self) -> Option<&mut LayeredDrafter> {
        self.drafter.as_deref_mut().map(|child| &mut child.drafter)
    }

    /// **Where the pass of `rows` about to be queued captures its taps** (`LayeredDrafter::before_pass`): a prompt pass
    /// into a prompt slot, a narrow pass none of whose seats asked a draft into the narrow capture (its append waits), any
    /// other behind every waiting append. Nothing without a drafter.
    ///
    /// # Errors
    /// A driver refusal of a waiting append queued.
    pub(super) fn drafter_before_pass(&mut self, rows: &[StepRow], prompt: bool) -> R<()> {
        let Self {
            drafter, stream, ..
        } = self;
        match drafter.as_deref_mut() {
            Some(child) => child.drafter.before_pass(stream, rows, prompt),
            None => Ok(()),
        }
    }

    /// **Where a decode graph of `rows` rows being recorded captures its taps** (`LayeredDrafter::before_recording`):
    /// where a decode pass of as many rows captures, behind every waiting append. Nothing without a drafter.
    ///
    /// # Errors
    /// A driver refusal of a waiting append queued.
    pub(super) fn drafter_before_recording(&mut self, rows: usize) -> R<()> {
        let Self {
            drafter, stream, ..
        } = self;
        match drafter.as_deref_mut() {
            Some(child) => child.drafter.before_recording(stream, rows),
            None => Ok(()),
        }
    }

    /// **Tap `layer`'s capture inside the pass's launches** (`layer` the layer whose read just ran: tap `layer - 1`).
    /// Nothing without a drafter or at layer zero.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn drafter_capture(&self, layer: usize, m: u32) -> R<()> {
        match (self.drafter.as_deref(), layer.checked_sub(1)) {
            (Some(child), Some(ordinal)) => {
                child
                    .drafter
                    .capture(ordinal, &self.buffers.x, m, &self.stream)
            }
            _ => Ok(()),
        }
    }

    /// **The drafter's append of the pass just queued** (`rows` in its order), queued behind it on the engine's stream;
    /// the seats' steps noted (`chained` a chained round's, the shared chain rule's count). Nothing without a drafter.
    ///
    /// # Errors
    /// A driver refusal.
    pub(super) fn drafter_follow(&mut self, rows: &[StepRow], chained: bool) -> R<()> {
        let Self {
            drafter, stream, ..
        } = self;
        match drafter.as_deref_mut() {
            Some(child) => child
                .drafter
                .follow(rows, chained, &mut child.staging, stream),
            None => Ok(()),
        }
    }

    /// **One draft** for `seat` at `position` after `anchor`: `want` proposals (at most the block less its anchor). A
    /// draft the plan already answers is answered; the others are drafted in passes of at most [`DRAFT_REQUESTS`].
    ///
    /// # Errors
    /// No drafter, or a driver refusal.
    pub(crate) fn stream_draft(
        &mut self,
        seat: usize,
        position: usize,
        anchor: u32,
        want: usize,
    ) -> R<Vec<u32>> {
        let block = self
            .shared_drafter()
            .ok_or_else(|| EngineError("no drafter is attached to the stream engine".into()))?
            .shape()
            .block_size;
        let want = want.clamp(1, block - 1);
        let requests = [(seat, position, anchor)];
        let mut plan = self.stream_draft_plan(&requests, want)?;
        let drafting = std::mem::take(&mut plan.drafting);
        for pass in drafting.chunks(DRAFT_REQUESTS) {
            let picked = self.stream_draft_pass(pass, want)?;
            if let Some(drafter) = self.shared_drafter_mut() {
                drafter.drafted(&requests, pass, picked, &mut plan.answers);
            }
        }
        Ok(plan.answers.into_iter().next().unwrap_or_default())
    }

    /// **The plan of a draft** (`DraftContexts::plan_draft`), the waiting appends queued first (the draft reads their
    /// contexts).
    pub(crate) fn stream_draft_plan(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> R<DraftPlan> {
        let Self {
            drafter, stream, ..
        } = self;
        let child = drafter
            .as_deref_mut()
            .ok_or_else(|| EngineError("no drafter is attached to the stream engine".into()))?;
        child.drafter.queue_waiting(stream)?;
        Ok(child.drafter.plan(requests, want))
    }

    /// **One draft pass** over `drafting` (`(seat, position, anchor)`, each seat's context standing at its position):
    /// `want` proposals each, in order, the selector's paths. Waited for.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn stream_draft_pass(
        &mut self,
        drafting: &[(usize, usize, u32)],
        want: usize,
    ) -> R<Vec<Vec<u32>>> {
        let hidden = self.shape.engine.hidden as usize;
        let mask = self
            .shared_drafter()
            .ok_or_else(|| EngineError("no drafter is attached to the stream engine".into()))?
            .shape()
            .mask_token;
        let block = self.shared_drafter().map_or(0, |d| d.shape().block_size);
        // the block's rows: the anchor then the mask tokens, each the program's own embedding
        let mut rows = Vec::with_capacity(drafting.len() * block * hidden * 4);
        let mut values = vec![0_f32; hidden];
        for &(_, _, anchor) in drafting {
            for token in std::iter::once(anchor).chain(std::iter::repeat_n(mask, block - 1)) {
                self.embedding_row(token, &mut values)?;
                rows.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            }
        }
        let launch = {
            let child = self
                .drafter
                .as_deref_mut()
                .ok_or_else(|| EngineError("the drafter left its program".into()))?;
            let launch = child.drafter.prepare_draft(drafting)?;
            child.drafter.write_hidden(&rows)?;
            launch
        };
        let child = self
            .drafter
            .as_deref()
            .ok_or_else(|| EngineError("the drafter left its program".into()))?;
        let drafter = &child.drafter;
        let stream = &self.stream;
        drafter.queue_draft_layers(stream, &launch, &|_, _, _| Ok(()))?;
        // the proposal rows side by side, normed by the drafter's output norm, then the program's head over them as its
        // own head reads a row: quantised to `Q8_0`, the `Q8_0` product
        drafter.compact(stream, drafting.len(), want)?;
        let read = (drafting.len() * want) as u32;
        let normed = drafter.norm_proposals(stream, read)?;
        let logits = drafter.logits()?;
        let head = self
            .head
            .as_ref()
            .ok_or_else(|| EngineError("the head is the span's last stage's".into()))?;
        self.quantise(
            Arg::Ptr(normed),
            &child.head_codes,
            &child.head_scale,
            head.k,
            read,
        )?;
        self.q8(
            &head.whole(),
            [Arg::Ptr(&child.head_codes), Arg::Ptr(&child.head_scale)],
            Arg::Ptr(logits),
            read,
        )?;
        drafter.queue_selector(stream, (normed, logits), read, self.shape.engine.vocabulary)?;
        stream.synchronize().map_err(fail)?;
        let anchors: Vec<u32> = drafting.iter().map(|&(_, _, anchor)| anchor).collect();
        drafter.walk(&anchors, want)
    }
}
