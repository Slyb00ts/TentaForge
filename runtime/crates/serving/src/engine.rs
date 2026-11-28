// =============================================================================
// File: engine.rs
// Description: What a resident model can be asked to do — the contract a backend's engine answers,
//              stated by the core rather than by the binary that happens to drive it.
// Example: fn tokens(engine: &mut dyn ModelEngine) -> io::Result<(usize, Duration)> { engine.prefill(&[1]) }
// =============================================================================

//! **The engine contract, moved out of the binary.**
//!
//! This trait lived in `runtime/tools/tenta/src/session.rs`. It is the seam every backend's engine
//! answers — prefill a chunk, decode a step, hand back what a seat holds — and a seam that lives in
//! one program's `main` is a seam only that program can have. `PLAN.md` phase B moves it here, to
//! the core the measured path already goes through, so that a second backend implements a published
//! contract rather than reverse-engineering a binary.
//!
//! **Two things had to move with it and did:** `Seat` and `BatchStream`, which were the only two
//! backend types among these twenty-four signatures. They are in `tenta-core-types` now, which both
//! the core and every backend already depend on, so nothing converts on the way to a kernel.
//!
//! **What still has to happen before this is a real boundary**, said here so the move is not read as
//! more than it is: the engines that implement it are still built by the binary from
//! `tenta-backend-amd`'s concrete types, and `crates/serving` reaches an engine through
//! `ModelStepExecutor` above it. Publishing the contract is the step that makes the next ones
//! possible, not the one that finishes them.

use crate::model::AdmittedModel;
use std::io;
use std::rc::Rc;
use std::time::Duration;
use tenta_core_types::seat::{BatchStream, Seat};

/// **What a resident model can be asked to do, and the only thing a caller outside this file sees.**
///
/// This was an `enum` of two session types until `TF-P02-055` step six part eleven, and every one of
/// the twenty-two calls below was a two-arm `match` that named both engines. That shape does not
/// survive the tree's own plan: embeddings, speech, and image models are coming, and an enum grows
/// a variant and twenty-two arms for each of them. A trait grows an `impl`.
///
/// **The defaults are misses, not refusals.** A model with no prefix store answers `Ok(false)` and
/// `Ok(None)` — *kept nothing*, which the caller acts on — and a commit that turned eleven of these
/// into errors broke a Qwen run with prefix sharing on, because the caller took the error rather
/// than prefilling. `has_prefix_store` is read *before* the operations, not inside them, because
/// `DeviceExecutor::seat` selects a seat on the way in: an engine with no store used to have its
/// selected seat moved by an operation it was then going to decline.
pub trait ModelEngine {
    /// The admitted file, shared. Step 20 detokenizes with the same admission residency used.
    fn model_handle(&self) -> Rc<AdmittedModel>;

    /// The admitted file itself.
    fn model(&self) -> &AdmittedModel;

    /// How many tokens the output head can name.
    fn vocabulary(&self) -> usize;

    /// How many independent streams the cache was cut for.
    fn seats(&self) -> usize;

    /// How many blocks the file carries.
    fn layers(&self) -> usize;

    /// Point the engine at one seat's regions. A seat outside what was opened is a refusal.
    fn select_seat(&mut self, seat: Seat) -> io::Result<()>;

    /// **Give back what `seat` holds above `positions`, answering how many blocks went back.**
    ///
    /// Zero by default, and that is the truth for an engine whose cache is not pooled: the mixed
    /// engine still addresses through an identity table, so every block of a seat is that seat's
    /// for the life of the process and there is nothing to give back.
    fn truncate_seat(&mut self, _seat: Seat, _positions: usize) -> io::Result<usize> {
        Ok(0)
    }

    /// **Whether this engine's cache is a pool that gives blocks back.** `false` by default, the
    /// truth for the mixed engine. Declared so a probe can tell "the pool did not recycle" from
    /// "there is no pool": `.campaign/seat-agreement.sh` voided every mixed-engine run that reused a
    /// prefix, because nothing came back from an engine that has nothing to give.
    fn recycles_blocks(&self) -> bool {
        false
    }

    /// **Promise `seat` room for `positions`, or answer the shortfall** — `(blocks wanted, room)`.
    /// `Ok(None)` by default, the truth for an engine with no pool: every seat already holds every
    /// position it can reach. Zero positions releases.
    fn reserve_seat(
        &mut self,
        _seat: Seat,
        _positions: usize,
    ) -> io::Result<Option<(usize, usize)>> {
        Ok(None)
    }

    /// How many blocks `seat` holds now. Zero by default: an engine with no pool holds nothing it
    /// could give back to make room.
    fn held_blocks(&self, _seat: Seat) -> usize {
        0
    }

    /// How many blocks the pool holds in all, or `None` for an engine with no pool.
    fn pool_blocks(&self) -> Option<usize> {
        None
    }

    /// A whole prompt, answering the token it decides and the time the device spent.
    fn prefill(&mut self, tokens: &[usize]) -> io::Result<(usize, Duration)>;

    /// `count` continuation steps through the cache the prompt left.
    fn decode(
        &mut self,
        token: usize,
        position: usize,
        count: usize,
    ) -> io::Result<(Vec<usize>, Duration)>;

    /// One prefill chunk — the serving path's step 11.
    fn prefill_span(
        &mut self,
        tokens: &[u32],
        base: usize,
        decide_next_token: bool,
    ) -> io::Result<(Option<Vec<f32>>, Duration)>;

    /// One decode step answering the whole row, which is what host-side sampling needs.
    fn decode_logits(&mut self, token: u32, position: u32) -> io::Result<(Vec<f32>, Duration)>;

    /// One decode step over several seats at once.
    fn decode_batch_logits(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
    ) -> io::Result<(Vec<Vec<f32>>, Duration)>;

    /// **Whether this engine has a prefix store at all.** See the note above on why callers read
    /// this before the operations rather than inside them.
    fn has_prefix_store(&self) -> bool {
        false
    }

    /// **The narrowest chunk this engine's prefill can start, in tokens — or zero for "does not
    /// say".**
    ///
    /// Not a prefix-store operation, and it was counted as one. `HEAD_TOKENS` is the dense engine's
    /// clamp in [`DenseEngine::prefill_span`]; the mixed engine's prefill lives in
    /// `kernels/schedule.rs` and was never measured against that grid, so it answers zero.
    /// Answering `128` for it, as a merged executor did for one commit, moved the reuse grid a live
    /// Qwen seat is rounded to from the configured chunk (`256`) to `128` — on a serving process,
    /// undeclared, and found by a critic.
    fn minimum_prefill_chunk(&self) -> usize {
        0
    }

    /// Park the live prefix under `handle`. `Ok(false)` is *kept nothing*.
    fn park_prefix(&mut self, _positions: usize, _handle: u64) -> io::Result<bool> {
        Ok(false)
    }

    /// Restore a parked prefix. `Ok(None)` is *nothing was kept under that handle*.
    fn unpark_prefix(&mut self, _handle: u64) -> io::Result<Option<usize>> {
        Ok(None)
    }

    /// Forget a parked prefix. `false` is *there was nothing to forget*.
    fn drop_parked_prefix(&mut self, _handle: u64) -> bool {
        false
    }

    /// Read a parked prefix without restoring it.
    fn read_parked_prefix(&self, _handle: u64) -> io::Result<Option<(usize, Vec<u8>)>> {
        Ok(None)
    }

    /// Admit bytes from another process as a parked prefix.
    fn admit_parked_prefix(
        &mut self,
        _handle: u64,
        _positions: usize,
        _bytes: &[u8],
    ) -> io::Result<bool> {
        Ok(false)
    }

    /// Write a prefix straight into the live seat.
    fn restore_prefix_bytes(&mut self, _positions: usize, _bytes: &[u8]) -> io::Result<bool> {
        Ok(false)
    }

    /// Graft a span of another prefix onto the live one.
    fn graft_span(
        &mut self,
        _was_at: usize,
        _at: usize,
        _positions: usize,
        _bytes: &[u8],
    ) -> io::Result<bool> {
        Ok(false)
    }

    /// How many bytes a prefix of `positions` occupies. Zero for an engine with no store.
    fn prefix_bytes(&self, _positions: usize) -> usize {
        0
    }

    /// The widest prefix this engine would ever keep, in bytes.
    fn widest_prefix_bytes(&self) -> usize {
        0
    }

    /// How many prefixes are parked, and how many bytes they hold.
    fn parked_prefixes(&self) -> (u64, u64) {
        (0, 0)
    }
}
